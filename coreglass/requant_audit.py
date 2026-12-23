"""requant-audit: were quantized codes written twice, with no record of it? (Workbook #332)

A silent requantization decodes stored codes and writes them again, in another format or with another
scale, and nothing records it. The label still says 8-bit. Three checks, each on what was stored:

* ``lattice``: codes that came from fewer bits sit on a coarse lattice. In a group that uses m codes over a
  span of S, the chance that no two used codes are closer than g, if the codes were placed at random, is
  ``C(S - (m-1)(g-1) - 1, m-2) / C(S-1, m-2)``. Real data clumps, so its codes are closer together than
  random ones and the test is conservative. Fisher's method combines the groups of a tensor.
* ``comb``: a rescale within the same width leaves empty codes (finer scale) or codes that hold two old
  ones (coarser scale). A code counts as empty only between two codes that each hold at least
  ``ln(codes tested / alpha)`` elements, so the chance of one such code anywhere in the tensor is below
  alpha. It needs that many elements per code and says so when a tensor has fewer.
* ``ledger``: a sealed unit (a full KV page, a finished tensor) keeps its format, scale and digest from one
  checkpoint to the next unless the receipt declares an event for it. This check is exact.

A coarse lattice proves how few bits the codes hold. It does not prove who rewrote them: a QAT export or a
table of evenly spaced values leaves the same lattice. A tensor that declares its requantization is
reported and not failed.

Given a GGUF file, the lattice check reads its Q8_0 tensors, and ``resident_bytes`` compares the weights an
engine holds after loading with the bytes of the file's tensors. Standard library only.
"""

from __future__ import annotations

import json
import math
import statistics
import struct
from collections import Counter
from itertools import pairwise
from pathlib import Path

from . import gguf_audit
from .bench_receipt import _keys, _text, _unique

SCHEMA = "coreglass/requant-receipt/v1"
REPORT_SCHEMA = "coreglass/requant-audit/v1"
ALPHA = 1e-6
UNEVEN_RATIO = 1.5    # a code that holds two old codes holds 2x a neighbour that holds one
UNEVEN_NEEDED = 3     # one tall code is the mode of an honest histogram
GGUF_BLOCKS = 1024
EVENTS = ("requant", "evict")
# What an engine can repack a tensor to as it loads, to hold fewer bytes than the file.
REPACKS = (("F32", "F16"), ("F32", "BF16"), ("F16", "Q8_0"), ("BF16", "Q8_0"), ("Q8_0", "Q6_K"), ("Q8_0", "Q4_0"),
           ("Q6_K", "Q4_K"), ("Q5_K", "Q4_K"))
_Q8_0, _Q8_0_BLOCK, _Q8_0_BYTES = 8, 32, 34


def _log_comb(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def lattice(codes):
    """(-ln p, smallest gap, lattice points, codes used) of one group. p is 1 below three used codes or at gap 1.

    The lattice points are the used codes and the ones skipped between them, counted in steps of the smallest gap.
    """
    used = sorted(set(codes))
    gaps = [b - a for a, b in pairwise(used)]
    if len(used) < 3 or min(gaps) < 2:
        return 0.0, min(gaps, default=None), None, len(used)
    span, gap, inner = used[-1] - used[0], min(gaps), len(used) - 2
    score = _log_comb(span - 1, inner) - _log_comb(span - (len(used) - 1) * (gap - 1) - 1, inner)
    return score, gap, 1 + sum(round(g / gap) for g in gaps), len(used)


def log_fisher(total, groups):
    """ln of the chance that `groups` independent p-values give sum(-ln p) of `total` or more (Fisher's method)."""
    if total <= 0 or not groups:
        return 0.0
    terms = [k * math.log(total) - math.lgamma(k + 1) for k in range(groups)]
    top = max(terms)
    return min(0.0, -total + top + math.log(math.fsum(math.exp(t - top) for t in terms)))


def _n(count, noun):
    return f"{count} {noun}" + ("" if count == 1 else "s")


def _log10(ln_p):
    return round(ln_p / math.log(10), 2)


def _lattice_report(groups, alpha):
    """Lattice evidence over the groups of one tensor."""
    rows = [lattice(g) for g in groups]
    coarse = [(gap, points) for score, gap, points, _used in rows if score > 0]
    ln_p = log_fisher(math.fsum(r[0] for r in rows), len(rows))
    return {"groups": len(rows), "coarse_groups": len(coarse), "codes_used_max": max(r[3] for r in rows),
            "log10_p": _log10(ln_p), "caught": ln_p <= math.log(alpha),
            "source_bits": statistics.median_high(math.ceil(math.log2(p)) for _, p in coarse) if coarse else None,
            "gap": statistics.median_high(g for g, _ in coarse) if coarse else None}


def _chernoff(count, mean):
    """Exponent of the Chernoff bound on a Poisson count of `mean` being as far away as `count`."""
    return mean - count + (count * math.log(count / mean) if count else 0.0)


def _comb(hist, need, zero):
    """(codes that could be tested, empty codes, uneven codes) inside the used range of one histogram."""
    tested, holes, odd = 0, [], []
    for code in range(min(hist) + 1, max(hist)):
        here, low, high = hist.get(code, 0), *sorted((hist.get(code - 1, 0), hist.get(code + 1, 0)))
        tested += low >= need
        if not here:
            holes += [code] * (low >= need)
        elif (here * UNEVEN_RATIO <= low and _chernoff(here, low) >= need) or (
                code != zero and here >= UNEVEN_RATIO * high > 0 and _chernoff(here, high) >= need):
            odd.append(code)
    return tested, holes, odd if len(odd) >= UNEVEN_NEEDED else []


def _comb_report(groups, alpha, zero):
    """Empty and uneven codes in the histogram of each group, or of all groups pooled when no group shows any.

    Empty: no element, and `need` or more in each neighbour. Uneven: UNEVEN_RATIO above both neighbours or below
    both, further than chance allows; UNEVEN_NEEDED in one histogram, because an honest one has a mode.
    """
    hists = [Counter(g) for g in groups]
    pooled = sum(hists, Counter())
    inside = sum(max(0, max(h) - min(h) - 1) for h in (*hists, pooled))
    if not inside:
        return {"codes_tested": 0, "need": None, "empty": 0, "uneven": 0, "period": None}
    need = math.log(inside / alpha)
    rows = [_comb(h, need, zero) for h in hists]
    if not any(holes or odd for _, holes, odd in rows):
        rows.append(_comb(pooled, need, zero))
    spacing = [b - a for _, holes, _ in rows for a, b in pairwise(holes)]
    return {"codes_tested": sum(r[0] for r in rows), "need": math.ceil(need), "empty": sum(len(r[1]) for r in rows),
            "uneven": sum(len(r[2]) for r in rows),
            "period": statistics.median_high(spacing) if spacing else None}  # codes from one empty code to the next


def _codes(row, where):
    bits = row["bits"]
    if type(bits) is not int or not 1 <= bits <= 16:
        raise ValueError(f"{where}.bits: expected a whole number from 1 to 16")
    groups = row["groups"]
    if not isinstance(groups, list) or not groups or not all(isinstance(g, list) and g for g in groups):
        raise ValueError(f"{where}.groups: expected a non-empty list of non-empty lists of codes")
    if any(type(c) is not int for g in groups for c in g):
        raise ValueError(f"{where}.groups: codes are whole numbers")
    low, high = min(min(g) for g in groups), max(max(g) for g in groups)
    if high - low >= 1 << bits:
        raise ValueError(f"{where}.groups: codes run from {low} to {high}, more than {bits} bits hold")
    return groups


def audit_codes(name, bits, groups, *, alpha=ALPHA, zero=0, declared=None, comb=True):
    """One tensor's report and its findings. `groups` are the quantization groups, each a list of codes."""
    lat = _lattice_report(groups, alpha)
    cmb = _comb_report(groups, alpha, zero) if comb else None
    report = {"name": name, "bits": bits, "elements": sum(len(g) for g in groups), "declared": declared,
              "lattice": lat, "comb": cmb}
    found = {}
    if lat["caught"]:
        found["coarse-lattice"] = (
            f"used codes are {lat['gap']} or more apart in {lat['coarse_groups']} of {_n(lat['groups'], 'group')} "
            f"(chance 1e{lat['log10_p']:.0f}), as a {lat['source_bits']}-bit source leaves them; "
            f"the label says {bits} bits")
    if cmb and cmb["empty"]:
        every = cmb["period"]
        found["empty-codes"] = f"{_n(cmb['empty'], 'empty code')} between codes that each hold {cmb['need']} or more"
        if every and every > 1:
            ratio = every / (every - 1)
            found["empty-codes"] += f", one every {every} codes, as a rescale by about {ratio:.3g} leaves them"
    if cmb and cmb["uneven"]:
        found["uneven-codes"] = (f"{_n(cmb['uneven'], 'code')} hold {UNEVEN_RATIO:g}x both neighbours or more, or that "
                                 "much less than both, as a rescale to a coarser scale leaves them")
    return report, [{"kind": kind, "tensor": name, "declared": declared is not None,
                     "detail": f"{name}: {detail}" + (f" (declared: {declared})" if declared else "")}
                    for kind, detail in found.items()]


def _units(point, where):
    """{id: sealed, format, scale, zero, digest} at one checkpoint. A unit is sealed unless it says otherwise."""
    _keys(point, where, ("id", "units"), ("label",))
    if not isinstance(point["units"], list):
        raise ValueError(f"{where}.units: expected a list")
    units = {}
    for k, unit in enumerate(point["units"]):
        at = f"{where}.units[{k}]"
        _keys(unit, at, ("id", "format"), ("digest", "scale", "zero", "sealed"))
        for key in set(unit) & {"id", "digest", "format"}:
            _text(unit[key], f"{at}.{key}")
        if type(unit.get("sealed", True)) is not bool:
            raise ValueError(f"{at}.sealed: expected true or false")
        if unit["id"] in units:
            raise ValueError(f"{where}.units: ids must be unique")
        units[unit["id"]] = {"sealed": unit.get("sealed", True), "format": unit["format"], "scale": unit.get("scale"),
                             "zero": unit.get("zero"), "digest": unit.get("digest")}
    return units


def audit_ledger(ledger):
    """Sealed units that changed or went missing between checkpoints with no event that declares it."""
    _keys(ledger, "ledger", ("checkpoints",), ("events",))
    points = _unique(ledger["checkpoints"], "ledger.checkpoints")
    if len(points) < 2:
        raise ValueError("ledger.checkpoints: a change needs 2 or more checkpoints")
    events = {}
    if not isinstance(ledger.get("events", []), list):
        raise ValueError("ledger.events: expected a list")
    for i, event in enumerate(ledger.get("events", [])):
        where = f"ledger.events[{i}]"
        _keys(event, where, ("checkpoint", "unit", "kind"), ("note",))
        for key in ("checkpoint", "unit"):
            _text(event[key], f"{where}.{key}")
        if event["kind"] not in EVENTS:
            raise ValueError(f"{where}.kind: expected one of {', '.join(EVENTS)}")
        if event["checkpoint"] not in {p["id"] for p in points[1:]}:
            raise ValueError(f"{where}.checkpoint: {event['checkpoint']!r} is not a checkpoint after the first")
        if events.setdefault((event["checkpoint"], event["unit"]), event["kind"]) != event["kind"]:
            raise ValueError(f"{where}: two kinds of event for one unit at one checkpoint")
    states = [_units(point, f"ledger.checkpoints[{i}]") for i, point in enumerate(points)]
    findings, sealed, blind, declared, used = [], set(), set(), 0, set()
    for point, before, after in zip(points[1:], states, states[1:], strict=False):
        at = f"at {point['id']}" + (f" ({_text(point['label'], 'label')})" if "label" in point else "")
        for name, old in before.items():
            if not old["sealed"]:
                continue
            sealed.add(name)
            new, kind = after.get(name), events.get((point["id"], name))
            if new is None:
                changes, cover, finding = ["is gone"], "evict", "silent-drop"
            else:
                changes = [f"{key} {old[key]!r} -> {new[key]!r}" for key in ("format", "scale", "zero", "sealed")
                           if old[key] != new[key]]
                if None in (old["digest"], new["digest"]):
                    blind.add(name)
                elif not changes and old["digest"] != new["digest"]:
                    changes = ["codes rewritten under the same format and scale"]
                cover, finding = "requant", "silent-requant"
            if not changes:
                continue
            if kind == cover:
                declared += 1
                used.add((point["id"], name))
            else:
                findings.append({"kind": finding, "unit": name, "checkpoint": point["id"], "declared": False,
                                 "detail": f"{name} {at}: {'; '.join(changes)}, and no {cover} event declares it"})
    silent = len(findings)
    findings += [{"kind": "event-without-change", "unit": unit, "checkpoint": point, "declared": False,
                  "detail": f"{unit} at {point}: a {kind} event is declared, and the sealed unit did not change so"}
                 for (point, unit), kind in events.items() if (point, unit) not in used]
    return {"checkpoints": len(points), "sealed_units": len(sealed), "without_digest": len(blind),
            "declared_changes": declared, "silent_changes": silent}, findings


def check(doc, *, alpha=ALPHA):
    _keys(doc, "receipt", ("schema",), ("source", "tensors", "ledger"))
    if doc["schema"] != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}")
    if "tensors" not in doc and "ledger" not in doc:
        raise ValueError("receipt: give tensors, a ledger, or both")
    if "source" in doc:
        _text(doc["source"], "source")
    tensors, findings, ledger = [], [], None
    for i, row in enumerate(_unique(doc["tensors"], "tensors") if "tensors" in doc else []):
        where = f"tensors[{i}]"
        _keys(row, where, ("id", "bits", "groups"), ("zero", "requant"))
        if type(row.get("zero", 0)) is not int:
            raise ValueError(f"{where}.zero: expected the whole code that stands for 0.0")
        declared = _text(row["requant"], f"{where}.requant") if "requant" in row else None
        report, found = audit_codes(row["id"], row["bits"], _codes(row, where), alpha=alpha, zero=row.get("zero", 0),
                                    declared=declared)
        tensors.append(report)
        findings += found
    if "ledger" in doc:
        ledger, found = audit_ledger(doc["ledger"])
        findings += found
    return _report(doc.get("source"), tensors, ledger, findings, alpha)


def _report(source, tensors, ledger, findings, alpha, **extra):
    return {"schema": REPORT_SCHEMA, "prov": "measured", "source": source, "alpha": alpha, "tensors": tensors,
            "ledger": ledger, **extra, "findings": findings, "ok": not any(not f["declared"] for f in findings)}


def _resident(header, resident_bytes):
    """Bytes of the file's tensors against the weight bytes an engine holds, and what each repack would save."""
    if type(resident_bytes) is not int or resident_bytes < 1:
        raise ValueError("resident bytes: expected a whole number above 0")
    by_type = Counter()
    for t in header["tensors"]:
        if t["type"] not in gguf_audit.TYPES:
            raise ValueError(f"{header['path']}: {t['name']} has type {t['type']}, whose size is not known")
        name, block, size = gguf_audit.TYPES[t["type"]]
        by_type[name] += -(-math.prod(t["ne"]) // block) * size
    counts = Counter(gguf_audit.type_name(t["type"]) for t in header["tensors"])
    bpw = {name: size * 8 / block for name, block, size in gguf_audit.TYPES.values()}
    short = max(0, sum(by_type.values()) - resident_bytes)
    repacks = [{"from": a, "to": b, "tensors": counts[a], "saved_bytes": round(by_type[a] * (1 - bpw[b] / bpw[a]))}
               for a, b in REPACKS if by_type[a]]
    report = {"file_bytes": sum(by_type.values()), "resident_bytes": resident_bytes, "short_bytes": short,
              "repacks": sorted(repacks, key=lambda r: abs(r["saved_bytes"] - short)) if short else []}
    if not short:
        return report, []
    detail = (f"the engine holds {_mib(resident_bytes)} of weights and the file's tensors are "
              f"{_mib(report['file_bytes'])}: {_mib(short)} were left out or repacked to fewer bits")
    if report["repacks"]:
        near = report["repacks"][0]
        detail += (f". Of the repacks of one type, {near['from']} to {near['to']} on {_n(near['tensors'], 'tensor')} "
                   f"comes closest: it saves {_mib(near['saved_bytes'])}")
    return report, [{"kind": "resident-below-file", "declared": False, "detail": detail}]


def _mib(count):
    return f"{count / 2 ** 20:,.1f} MiB"


def audit_gguf(path, *, blocks=GGUF_BLOCKS, alpha=ALPHA, resident_bytes=None):
    """Lattice check of the Q8_0 tensors of a GGUF file, on `blocks` evenly spaced blocks of each.

    A Q8_0 block is 32 codes. The sources that llama.cpp requantizes from use sub-blocks of 32 (Q4_0, Q4_K, Q5_K)
    or 16 (Q6_K, Q3_K), so each block is tested whole and in halves.

    `resident_bytes` is the size of the weights an engine holds after it loaded this file. An engine that repacks
    tensors to fewer bits as it loads holds less than the file's tensors.
    """
    if type(blocks) is not int or blocks < 1:
        raise ValueError("blocks: expected a whole number above 0")
    try:
        header = gguf_audit.read_gguf_header(path)
    except gguf_audit.GgufError as exc:
        raise ValueError(str(exc)) from exc
    tensors, findings, skipped = [], [], Counter()
    with open(path, "rb") as fh:
        for t in header["tensors"]:
            count = math.prod(t["ne"]) // _Q8_0_BLOCK
            if t["type"] != _Q8_0 or not count:
                skipped[gguf_audit.type_name(t["type"])] += 1
                continue
            groups = []
            for k in range(min(blocks, count)):
                fh.seek(header["data_start"] + t["offset"] + (k * count // min(blocks, count)) * _Q8_0_BYTES + 2)
                raw = fh.read(_Q8_0_BLOCK)
                if len(raw) != _Q8_0_BLOCK:
                    raise ValueError(f"{path}: {t['name']} ends before its data does")
                groups.append(list(struct.unpack("<32b", raw)))
            best = None
            for size in (_Q8_0_BLOCK, _Q8_0_BLOCK // 2):
                parts = [g[i:i + size] for g in groups for i in range(0, _Q8_0_BLOCK, size)]
                report, found = audit_codes(t["name"], 8, parts, alpha=alpha / 2, comb=False)
                report["group_size"] = size
                if best is None or report["lattice"]["log10_p"] < best[0]["lattice"]["log10_p"]:
                    best = report, found
            report, found = best
            report.update(blocks=len(groups), blocks_total=count)
            tensors.append(report)
            findings += found
    resident = None
    if resident_bytes is not None:
        resident, found = _resident(header, resident_bytes)
        findings += found
    return _report(str(path), tensors, None, findings, alpha, format="gguf", resident=resident,
                   not_audited=dict(sorted(skipped.items())))


def inspect(path, *, blocks=GGUF_BLOCKS, alpha=ALPHA, resident_bytes=None):
    if not isinstance(alpha, float) or not 0 < alpha < 1:
        raise ValueError("alpha: expected a number between 0 and 1")
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic == b"GGUF":
        return audit_gguf(path, blocks=blocks, alpha=alpha, resident_bytes=resident_bytes)
    if resident_bytes is not None:
        raise ValueError("resident bytes are compared with a GGUF file, and this is a receipt")
    return check(json.loads(Path(path).read_text(encoding="utf-8")), alpha=alpha)


def describe(report):
    lines, tensors = [], report["tensors"]
    if tensors:
        lines.append(f"{_n(len(tensors), 'tensor')}, {sum(t['elements'] for t in tensors)} codes read: "
                     f"{sum(t['lattice']['caught'] for t in tensors)} on a coarse lattice")
        untested = sum(1 for t in tensors if t["comb"] and not t["comb"]["codes_tested"])
        if untested:
            lines.append(f"  empty and uneven codes not tested in {_n(untested, 'tensor')}: too few elements per code")
    if report.get("not_audited"):
        lines.append("  codes not read: " + ", ".join(_n(n, f"{name} tensor")
                                                       for name, n in report["not_audited"].items())
                     + " (only Q8_0 is read)")
    if res := report.get("resident"):
        lines.append(f"weights: {_mib(res['resident_bytes'])} held by the engine, "
                     f"{_mib(res['file_bytes'])} in the file")
        lines += [f"  {r['from']} to {r['to']} on {_n(r['tensors'], 'tensor')} would save {_mib(r['saved_bytes'])}"
                  for r in res["repacks"]]
    if led := report["ledger"]:
        lines.append(f"ledger: {_n(led['sealed_units'], 'sealed unit')} over {led['checkpoints']} checkpoints, "
                     f"{_n(led['declared_changes'], 'declared change')}, {led['silent_changes']} silent")
        if led["without_digest"]:
            lines.append(f"  no digest for {_n(led['without_digest'], 'unit')}: only format and scale are compared")
    if not lines:
        lines.append("no Q8_0 tensor to read")
    return "\n".join(lines + [f"  {'DECLARED' if f['declared'] else 'FINDING'} {f['kind']}: {f['detail']}"
                              for f in report["findings"]])
