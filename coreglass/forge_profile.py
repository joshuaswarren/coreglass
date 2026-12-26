"""Forge profile ingest, comparison tables, and thermal-stability verdicts (Workbook #304).

Ingests privacy-sanitized ANEMLL Forge Mac GPU profiles — the machine-readable
``profile_results.json`` blocks posted to Anemll/anemll-forge#26 (Apple M2 Max,
96 GB) and #27 (Apple M5 Max, 128 GB) — and emits decode tok/s, prefill scaling
across the 4K/16K/64K prompts, MTP step latency, and per-run thermal stability.

Pure stdlib; every number is read from the profile JSON, never invented.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

SCHEMA_MIN = 1

# Well-known case-name prefixes -> nominal prompt size, for the scaling table.
PROMPT_SCALE_ORDER = ("4k", "16k", "64k")

_THERMAL_ORDER = {"nominal": 0, "fair": 1, "moderate": 2, "serious": 3, "critical": 4}


class ProfileError(ValueError):
    """Raised when a profile JSON is missing required sections or fields."""


def _finite_tok_s(row, key):
    """A tok/s measurement is a finite number or absent; anything else refuses.

    json.loads accepts bare NaN/Infinity and json.dumps writes them, so a
    corrupt run can ship "decode_tok_s": NaN — which then renders a "nanx"
    speedup or wins the prefill "best" comparison on inf. A non-finite or
    non-numeric measurement is a corrupt receipt, not a slower run.
    """
    v = row.get(key)
    try:
        bad = v is not None and (isinstance(v, bool)
                                 or not isinstance(v, (int, float))
                                 or not math.isfinite(v))
    except OverflowError:
        # a JSON whole number past the float range overflows isfinite itself
        # (#328/#333): it is a corrupt measurement, not a slower run
        bad = True
    if bad:
        raise ProfileError(
            f"{key}={v!r} is not a finite number (case {row.get('case')!r})")
    return v


def _require(mapping, key, where):
    if not isinstance(mapping, dict) or key not in mapping:
        raise ProfileError(f"{where}: missing {key!r}")
    return mapping[key]


def parse_profile(text_or_path):
    """Load a profile from JSON text or a path to a ``profile_results.json``."""
    p = Path(text_or_path)
    if p.suffix == ".json" and p.exists():
        data = json.loads(p.read_text())
    else:
        data = json.loads(text_or_path)
    return validate(data)


def load(path):
    """Read a ``profile_results.json`` or a posted summary with a ```json block."""
    text = Path(path).read_text(encoding="utf-8")
    if text.lstrip().startswith("{"):
        return validate(json.loads(text))
    return extract_from_markdown(text)


def extract_from_markdown(md_text):
    """Pull the first ```json fenced block out of a posted SUMMARY.md."""
    m = re.search(r"```json\s*(\{.*?\})\s*```", md_text, re.DOTALL)
    if not m:
        raise ProfileError("no ```json fenced block found in markdown")
    return validate(json.loads(m.group(1)))


def validate(data):
    if not isinstance(data, dict):
        raise ProfileError("profile must be a JSON object")
    for section in ("schema_version", "system", "build", "decode", "prefill"):
        _require(data, section, "profile")
    for section in ("system", "build"):
        if not isinstance(data[section], dict):
            raise ProfileError(f"{section}: must be an object")
    if int(data["schema_version"]) < SCHEMA_MIN:
        raise ProfileError(f"schema_version {data['schema_version']} < supported {SCHEMA_MIN}")
    for section in ("decode", "prefill"):
        rows = data[section]
        if not isinstance(rows, list) or not rows:
            raise ProfileError(f"{section}: must be a non-empty list")
        if not all(isinstance(row, dict) for row in rows):
            raise ProfileError(f"{section}: every row must be an object")
    return data


def system_line(data):
    """One human line naming chip, RAM, macOS, and repo commit.

    Accepts both the forge schema (chip_brand/os_version/git_sha) and the
    earlier draft names (chip/macos/repo_commit).
    """
    system, build = data.get("system") or {}, data.get("build") or {}
    chip = system.get("chip") or system.get("chip_brand") or system.get("gpu_name") or "?"
    ram = system.get("ram_gb") or "?"
    macos = system.get("macos") or system.get("os_version") or "?"
    commit = build.get("repo_commit") or build.get("git_sha") or "?"
    return f"{chip} ({ram} GB), macOS {macos}, repo {commit}"


def _tag_sort(row):
    tag = str(row.get("tag", ""))
    return (0 if tag.startswith("RUN2") else 1, tag)


def _decode_key(row):
    return row.get("case"), row.get("kv_fmt"), row.get("mtp")


def decode_table(data):
    """Best decode rows: tok/s, median cycle, MTP ms/cycle, acceptance, thermal."""
    rows = sorted(data["decode"], key=_tag_sort)
    seen, out = set(), []
    for r in rows:
        key = _decode_key(r)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "case": key[0],
            "kv_fmt": key[1],
            "mtp": key[2],
            "decode_tok_s": _finite_tok_s(r, "decode_tok_s"),
            "med_cyc_ms": r.get("med_cyc_ms"),
            "mtp_ms_per_cyc": r.get("mtp_ms_per_cyc"),
            "accept_pct": r.get("accept_pct"),
            "committed_tok_per_cyc": r.get("committed_tok_per_cyc"),
            "thermal": r.get("thermal"),
        })
    return out


def _prompt_bucket(case):
    name = str(case).lower()
    # Longest scale first: "prefill64k..." contains "4k", so order matters.
    for i, prefix in reversed(list(enumerate(PROMPT_SCALE_ORDER))):
        if prefix in name:
            return (i, prefix)
    return (len(PROMPT_SCALE_ORDER), None)


def prefill_scaling(data):
    """Per prompt-size bucket (4K/16K/64K): best warm tok/s plus its thermal."""
    rows = sorted(data["prefill"], key=_tag_sort)
    best = {}
    for r in rows:
        bucket = _prompt_bucket(r.get("case"))
        tok_s = _finite_tok_s(r, "prefill_tok_s")
        if bucket[1] is None or tok_s is None:
            continue
        if bucket not in best or tok_s > best[bucket]["prefill_tok_s"]:
            best[bucket] = {
                "prompt_size": bucket[1].upper(),
                "case": r.get("case"),
                "prompt_tokens": r.get("prompt_tokens"),
                "prefill_tok_s": tok_s,
                "post_prefill_decode_tok_s": r.get("post_prefill_decode_tok_s"),
                "passkey": r.get("passkey"),
                "thermal": r.get("thermal"),
            }
    return [best[k] for k in sorted(best)]


def mtp_step_latency(data):
    """MTP stage latencies (us) per stage, from gpu_profiles if present.

    Posted profiles use ``mtp_1step_us.stages``; ``mtp_stages`` is the draft name.
    """
    prof = data.get("gpu_profiles")
    if not isinstance(prof, dict):
        return None
    step = prof.get("mtp_1step_us")
    stages = step.get("stages") if isinstance(step, dict) else prof.get("mtp_stages")
    if not isinstance(stages, dict):
        return None
    out = {}
    for name, entry in stages.items():
        us = entry.get("us") if isinstance(entry, dict) else entry
        out[name] = us
    return out or None


def thermal_stability(data):
    """Thermal transitions across every run row, worst-first, plus a verdict.

    ``stable``  : every row nominal
    ``drift``   : nominal -> fair (chassis warming under sustained load)
    ``throttle``: moderate or worse anywhere
    """
    events = []
    for section in ("decode", "prefill"):
        for r in data[section]:
            t = r.get("thermal")
            if t:
                events.append((section, r.get("tag"), r.get("case"), t))
    worst = max((_THERMAL_ORDER.get(t, len(_THERMAL_ORDER)) for _, _, _, t in events), default=0)
    verdict = "stable" if worst == 0 else ("throttle" if worst >= 2 else "drift")
    return {"verdict": verdict, "events": events}


def compare(profile_a, profile_b):
    """Side-by-side of two parsed profiles: a=baseline, b=candidate."""
    ta, tb = decode_table(profile_a), decode_table(profile_b)
    pa, pb = {r["prompt_size"]: r for r in prefill_scaling(profile_a)}, {r["prompt_size"]: r for r in prefill_scaling(profile_b)}
    rows = []
    for bucket in PROMPT_SCALE_ORDER:
        name = bucket.upper()
        ra, rb = pa.get(name), pb.get(name)
        rows.append({
            "prompt_size": name,
            "a_tok_s": ra and ra["prefill_tok_s"],
            "b_tok_s": rb and rb["prefill_tok_s"],
            "speedup": (rb["prefill_tok_s"] / ra["prefill_tok_s"]) if ra and rb and ra["prefill_tok_s"] else None,
            "a_thermal": ra and ra["thermal"],
            "b_thermal": rb and rb["thermal"],
        })
    da = {_decode_key(r): r for r in ta}
    db = {_decode_key(r): r for r in tb}
    # Keep unmatched variants visible without reporting a cross-config speedup.
    keys = sorted(dict.fromkeys((*da, *db)),
                  key=lambda key: tuple("" if part is None else str(part) for part in key))
    decode_rows = []
    for key in keys:
        case, kv_fmt, mtp = key
        ra, rb = da.get(key), db.get(key)
        decode_rows.append({
            "case": case,
            "kv_fmt": kv_fmt,
            "mtp": mtp,
            "a_tok_s": ra and ra["decode_tok_s"],
            "b_tok_s": rb and rb["decode_tok_s"],
            "speedup": (rb["decode_tok_s"] / ra["decode_tok_s"]
                        if ra and rb and ra["decode_tok_s"] and rb["decode_tok_s"] is not None else None),
            "a_mtp_ms": ra and ra["mtp_ms_per_cyc"],
            "b_mtp_ms": rb and rb["mtp_ms_per_cyc"],
        })
    return {
        "a_system": system_line(profile_a),
        "b_system": system_line(profile_b),
        "prefill": rows,
        "decode": decode_rows,
        "thermal": {
            "a": thermal_stability(profile_a)["verdict"],
            "b": thermal_stability(profile_b)["verdict"],
        },
    }


def summarize(data):
    """One parsed profile as the report :func:`render_summary` prints."""
    return {
        "system": system_line(data),
        "thermal": thermal_stability(data)["verdict"],
        "prefill": prefill_scaling(data),
        "decode": decode_table(data),
        "mtp_stages_us": mtp_step_latency(data),
    }


def render_summary(report):
    """Human tables for one profile from :func:`summarize` output."""
    lines = [
        "# Forge profile",
        f"- {report['system']} — thermal {report['thermal']}",
        "",
        "| Prompt | tok/s | therm |",
        "|---|---|---|",
    ]
    for r in report["prefill"]:
        lines.append(f"| {r['prompt_size']} | {_fmt(r['prefill_tok_s'])} | {r['thermal'] or '?'} |")
    lines += ["", "| Decode case | tok/s | cycle ms | MTP ms | accept % |", "|---|---|---|---|---|"]
    for r in report["decode"]:
        lines.append(f"| {r['case']} | {_fmt(r['decode_tok_s'])} | {_fmt(r['med_cyc_ms'])} | "
                     f"{_fmt(r['mtp_ms_per_cyc'])} | {_fmt(r['accept_pct'])} |")
    if report["mtp_stages_us"]:
        lines += ["", "| MTP stage | us |", "|---|---|"]
        lines += [f"| {name} | {_fmt(us)} |" for name, us in report["mtp_stages_us"].items()]
    return "\n".join(lines)


def render_markdown(report):
    """Human comparison table from :func:`compare` output."""
    lines = [
        "# Forge profile comparison",
        f"- A: {report['a_system']} — thermal {report['thermal']['a']}",
        f"- B: {report['b_system']} — thermal {report['thermal']['b']}",
        "",
        "| Prompt | A tok/s | B tok/s | speedup | A therm | B therm |",
        "|---|---|---|---|---|---|",
    ]
    for r in report["prefill"]:
        sp = f"{r['speedup']:.2f}x" if r["speedup"] else "?"
        lines.append(f"| {r['prompt_size']} | {_fmt(r['a_tok_s'])} | {_fmt(r['b_tok_s'])} | {sp} | "
                     f"{r['a_thermal'] or '?'} | {r['b_thermal'] or '?'} |")
    lines += ["", "| Decode case | A tok/s | B tok/s | speedup | A MTP ms | B MTP ms | KV format | MTP depth |",
              "|---|---|---|---|---|---|---|---|"]
    for r in report["decode"]:
        sp = f"{r['speedup']:.2f}x" if r["speedup"] else "?"
        depth = r["mtp"] if r["mtp"] is not None else "?"
        lines.append(f"| {r['case']} | {_fmt(r['a_tok_s'])} | {_fmt(r['b_tok_s'])} | {sp} | "
                     f"{_fmt(r['a_mtp_ms'])} | {_fmt(r['b_mtp_ms'])} | {r['kv_fmt'] or '?'} | {depth} |")
    return "\n".join(lines)


def _fmt(v):
    return f"{v:,.2f}" if isinstance(v, (int, float)) else "?"
