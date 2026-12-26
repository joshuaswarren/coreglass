"""Streaming BF16/F16 bit audit + bundle Merkle (`coreglass xray
--stream-float-audit [--include-configs]`).

Port of SelfHostedSI/ModelReceipt (Apache-2.0,
github.com/SelfHostedSI/ModelReceipt): the `--float-audit` bit
classification of `src/float_audit.c` and the structure-aware
`--include-configs` Merkle bundle of `src/modelreceipt.c`. Every 16-bit
value is classified from raw bits — no floating-point operation is needed,
so counts cannot depend on flush-to-zero mode, rounding mode or
-ffast-math.

Classes per element (BF16 1/8/7 bias 127; F16 1/5/10 bias 15):
``zero_pos``/``zero_neg`` (e==0,m==0), ``sub_pos``/``sub_neg`` (e==0,m!=0,
``sub_min`` the m==1 subset), ``normal`` (0<e<emax, ``high`` the top
binades: BF16 e>=253, F16 e==30), ``inf`` (e==emax,m==0), ``nan``
(e==emax,m!=0). The invariant ``zero+sub+normal+inf+nan == elements``
holds per tensor; violation is a finding.

Row cluster: in a 2-D ``[rows, cols]`` tensor a row is *flagged* when it
carries at least one subnormal, no normal/inf/nan, and
``nonzero * 100 < cols`` — the sparse-subnormal signature ModelReceipt was
written to detect (upstream's own caveat applies: a static bit finding,
not proof of a backdoor). Flagged rows list row index, nonzero count,
smallest-subnormal count and longest subnormal run (64-entry cap, all
rows still counted).

``--include-configs`` (directory input) additionally hashes the standard
companion files, flags weight-ish files next to the shards, and folds the
tensor leaves (``mr-leaf-v1``) plus config leaves (``mr-config-v1``) into
``bundle_merkle_root_sha256`` with the ``mr-node-v1`` rule:

  leaf   = SHA256("mr-leaf-v1" 00 shard 00 tensor 00 dtype 00 shape_csv 00 digest)
  node   = SHA256("mr-node-v1" 00 left32 right32)   (odd last pairs with itself)
  root   = top node | the single leaf | SHA256("mr-empty-v1")
  config = SHA256("mr-config-v1" 00 name 00 config_sha256_raw32)

Report schema: ``coreglass/stream-float-audit/v1``. Exit 1 on findings.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

AUDIT_SCHEMA = "coreglass/stream-float-audit/v1"

DENSITY_PCT = 1          # row cluster: nonzero share below this percent
LIST_MAX = 64            # flagged rows listed per tensor (all are counted)
CHUNK_BYTES = 8 << 20    # streamed read size, always even
MAX_HEADER = 100 << 20   # safetensors JSON header bound

CONFIG_NAMES = (
    "added_tokens.json", "chat_template.jinja", "config.json",
    "generation_config.json", "merges.txt",
    "model.safetensors.index.json", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json")
WEIGHT_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle",
                   ".gguf")

_TREE_LEAF = b"mr-leaf-v1\x00"
_TREE_NODE = b"mr-node-v1\x00"
_TREE_EMPTY = b"mr-empty-v1"
_TREE_CONFIG = b"mr-config-v1\x00"

_COUNTS = ("zero_pos", "zero_neg", "sub_pos", "sub_neg", "sub_min",
           "normal", "high", "inf", "nan")
_COUNT_IDX = {k: i for i, k in enumerate(_COUNTS)}


class AuditError(Exception):
    pass


# Slots are finer than the reported classes so every count is one ``bytes.count``:
# ``high`` is a subset of ``normal`` and ``sub_min`` a signed subset of the
# subnormals, so they get their own slots and are folded back at the end.
_SLOT_ZERO_POS, _SLOT_ZERO_NEG, _SLOT_SUB_POS, _SLOT_SUB_NEG = 0, 1, 2, 3
_SLOT_NORMAL, _SLOT_HIGH, _SLOT_INF, _SLOT_NAN = 4, 5, 6, 7
_SLOT_SUB_MIN_POS, _SLOT_SUB_MIN_NEG = 8, 9
_N_SLOTS = 10
_CLASS_LUT = {}    # f16 -> bytes, class slot per raw 16-bit value
_SUB_TRANS = {}    # f16 -> translate table, subnormal slot -> 1, everything else -> 0


def _luts(f16):
    """Precomputed per-value class and subnormal tables for one element format.

    The class table maps each raw value to its slot, so one C-level ``map`` turns
    a chunk into class bytes that ``bytes.count`` can tally and
    ``bytes.translate`` can turn into the subnormal mask used for run lengths.
    """
    if f16 not in _CLASS_LUT:
        classes = bytearray(1 << 16)
        trans = bytearray(256)
        for b in range(1 << 16):
            s = b >> 15
            if f16:
                e, m = (b >> 10) & 0x1F, b & 0x3FF
            else:
                e, m = (b >> 7) & 0xFF, b & 0x7F
            if e == 0:
                if m == 0:
                    classes[b] = _SLOT_ZERO_NEG if s else _SLOT_ZERO_POS
                elif m == 1:
                    classes[b] = _SLOT_SUB_MIN_NEG if s else _SLOT_SUB_MIN_POS
                else:
                    classes[b] = _SLOT_SUB_NEG if s else _SLOT_SUB_POS
                if m:
                    trans[classes[b]] = 1
            elif e == (0x1F if f16 else 0xFF):
                classes[b] = _SLOT_NAN if m else _SLOT_INF
            else:
                classes[b] = _SLOT_HIGH if (e == 30 if f16 else e >= 253) else _SLOT_NORMAL
        _CLASS_LUT[f16] = bytes(classes)
        _SUB_TRANS[f16] = bytes(trans)
    return _CLASS_LUT[f16], _SUB_TRANS[f16]


def _class_bytes(f16, elems):
    """One class slot per element, fetched at C level."""
    lut, _trans = _luts(f16)
    return bytes(map(lut.__getitem__, elems))


def _slot_counts(f16, cb):
    """Reported class counts folded out of the per-slot ``bytes.count`` tallies."""
    n = [cb.count(i) for i in range(_N_SLOTS)]
    return {"zero_pos": n[_SLOT_ZERO_POS], "zero_neg": n[_SLOT_ZERO_NEG],
            "sub_pos": n[_SLOT_SUB_POS] + n[_SLOT_SUB_MIN_POS],
            "sub_neg": n[_SLOT_SUB_NEG] + n[_SLOT_SUB_MIN_NEG],
            "sub_min": n[_SLOT_SUB_MIN_POS] + n[_SLOT_SUB_MIN_NEG],
            "normal": n[_SLOT_NORMAL] + n[_SLOT_HIGH], "high": n[_SLOT_HIGH],
            "inf": n[_SLOT_INF], "nan": n[_SLOT_NAN]}


def _classify_counts(f16, elems):
    """Integer-only class counts over an iterable of 16-bit values.

    Classification is a pure function of the raw value, so the counts are C-level
    ``bytes.count`` calls over the class slots instead of a per-element ladder.
    """
    return _slot_counts(f16, _class_bytes(f16, elems))


_RUN_RE = re.compile(b"\x01+")


def _sub_runs(cb, f16):
    """``(prefix, suffix, longest run)`` of subnormal elements in one chunk."""
    _lut, trans = _luts(f16)
    mask = cb.translate(trans)
    return mask.index(0), mask[::-1].index(0), \
        max((m.end() - m.start() for m in _RUN_RE.finditer(mask)), default=0)


def _is_sub(f16, b):
    if f16:
        return (b & 0x7C00) == 0 and (b & 0x3FF) != 0
    return (b & 0x7F80) == 0 and (b & 0x7F) != 0


def _new_row():
    return {"sub": 0, "sub_min": 0, "normal": 0, "high": 0, "inf": 0,
            "nan": 0, "nonzero": 0, "len": 0, "pre": 0, "suf": 0, "run": 0}


def _row_join(a, b):
    """Merge adjacent row pieces (upstream `fa_row_join`)."""
    run = max(a["run"], b["run"], a["suf"] + b["pre"])
    pre = a["len"] + b["pre"] if a["pre"] == a["len"] else a["pre"]
    suf = b["len"] + a["suf"] if b["suf"] == b["len"] else b["suf"]
    for k in ("sub", "sub_min", "normal", "high", "inf", "nan", "nonzero",
              "len"):
        a[k] += b[k]
    a["pre"], a["suf"], a["run"] = pre, suf, run


def _audit_segment(f16, elems, counts):
    """One contiguous piece of one row: class counts + subnormal runs."""
    seg = _new_row()
    cb = _class_bytes(f16, elems)
    c = _slot_counts(f16, cb)
    for k in _COUNTS:
        counts[k] += c[k]
    seg["sub"] = c["sub_pos"] + c["sub_neg"]
    seg["sub_min"] = c["sub_min"]
    seg["normal"], seg["high"] = c["normal"], c["high"]
    seg["inf"], seg["nan"] = c["inf"], c["nan"]
    seg["len"] = len(elems)
    seg["nonzero"] = seg["len"] - c["zero_pos"] - c["zero_neg"]
    if seg["sub"] == seg["len"]:
        seg["pre"] = seg["suf"] = seg["run"] = seg["len"]
    elif seg["sub"]:
        # sub < len here, so a non-subnormal exists on each side to anchor the runs
        seg["pre"], seg["suf"], seg["run"] = _sub_runs(cb, f16)
    return seg


def _row_close(cols, row_idx, r, out):
    out["rows_done"] += 1
    if not r["sub"]:
        return
    out["rows_with_sub"] += 1
    lim = cols * DENSITY_PCT
    if r["normal"] or r["inf"] or r["nan"] or r["nonzero"] > (lim - 1) // 100:
        return
    out["flagged"] += 1
    if len(out["hits"]) < LIST_MAX:
        out["hits"].append({"row": row_idx, "nonzero": r["nonzero"],
                            "sub_min": r["sub_min"], "run": r["run"]})


def _elems_of(buf):
    """16-bit little-endian element view of an even-length buffer."""
    return struct.unpack(f"<{len(buf) // 2}H", buf)


def _audit_tensor_data(f16, cols, elem_iter):
    """Stream [rows, cols] element chunks -> counts + flagged rows.

    ``cols == 0`` disables the row cluster (non-2-D tensor): only the
    global class counts are accumulated.
    """
    counts = {k: 0 for k in _COUNTS}
    out = {"rows_with_sub": 0, "flagged": 0, "rows_done": 0, "hits": []}
    pos = 0
    cur = _new_row()
    cur_open = False
    for elems in elem_iter:
        n = len(elems)
        i = 0
        while i < n:
            if not cols:
                _audit_segment(f16, elems[i:n], counts)
                pos += n - i
                i = n
                continue
            row = pos // cols
            off = pos % cols
            k = min(cols - off, n - i)
            if not cur_open:
                cur_open, cur_row = True, row
                cur = _new_row()
            seg = _audit_segment(f16, elems[i:i + k], counts)
            _row_join(cur, seg)
            pos += k
            i += k
            if off + k == cols:
                _row_close(cols, row, cur, out)
                cur_open = False
    if cur_open:
        # a tensor whose last row is incomplete would have failed shape
        # validation upstream; here it means a truncated read
        raise AuditError("truncated tensor data (row left open)")
    return counts, out


def safetensors_header(path):
    """name -> {dtype, shape, data_offsets} for one .safetensors file."""
    p = Path(path)
    with p.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise AuditError(f"{p.name}: shorter than the 8-byte header")
        (hlen,) = struct.unpack("<Q", raw)
        if hlen > MAX_HEADER:
            raise AuditError(f"{p.name}: header {hlen} B over the "
                             f"{MAX_HEADER} B bound")
        try:
            meta = json.loads(f.read(hlen))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise AuditError(f"{p.name}: bad JSON header: {exc}")
    if not isinstance(meta, dict):
        raise AuditError(f"{p.name}: the header is not a JSON object")
    tensors = {}
    for name, e in meta.items():
        if name == "__metadata__":
            continue
        if not isinstance(e, dict) or "dtype" not in e or \
                "shape" not in e or "data_offsets" not in e:
            raise AuditError(f"{p.name}: tensor {name!r} is malformed")
        tensors[name] = {"dtype": e["dtype"], "shape": e["shape"],
                         "data_offsets": e["data_offsets"]}
    return 8 + hlen, tensors


def _dtype_elems_bytes(dtype):
    if dtype in ("BF16", "F16"):
        return 2
    return None


def _iter_elems(f, begin, end):
    """Yield element tuples over the byte range, even-aligned chunks."""
    f.seek(begin)
    left = end - begin
    while left > 0:
        n = min(left, CHUNK_BYTES)
        buf = f.read(n)
        if len(buf) != n:
            raise AuditError("short read inside tensor data")
        yield _elems_of(buf)
        left -= n


def _sha_stream(f, begin, end):
    h = hashlib.sha256()
    f.seek(begin)
    left = end - begin
    while left > 0:
        n = min(left, CHUNK_BYTES)
        buf = f.read(n)
        if len(buf) != n:
            raise AuditError("short read inside tensor data")
        h.update(buf)
        left -= n
    return h.digest()


def _tree_leaf(shard, name, dtype, shape_csv, digest):
    h = hashlib.sha256(_TREE_LEAF)
    for part in (shard, name, dtype, shape_csv):
        h.update(part.encode())
        h.update(b"\x00")
    h.update(digest)
    return h.digest()


def _config_leaf(name, digest):
    h = hashlib.sha256(_TREE_CONFIG)
    h.update(name.encode())
    h.update(b"\x00")
    h.update(digest)
    return h.digest()


def _tree_root(leaves):
    if not leaves:
        return hashlib.sha256(_TREE_EMPTY).hexdigest()
    level = list(leaves)
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            a = level[i]
            b = level[i + 1] if i + 1 < len(level) else a
            nxt.append(hashlib.sha256(_TREE_NODE + a + b).digest())
        level = nxt
    return level[0].hex()


def _pair_status(tensors_all, name, dtype, shape):
    """gate_proj <-> down_proj pairing (upstream `mr_fa_pair`)."""
    for suf in (".weight", ".scales", ".biases"):
        if name.endswith(suf):
            stem = name[:-len(suf)]
            break
    else:
        stem = name
    if stem.count("gate_proj") != 1:
        return {"pair": "not_applicable"}
    partner_name = stem.replace("gate_proj", "down_proj", 1) + \
        name[len(stem):]
    for sh, pn, pt in tensors_all:
        if pn != partner_name:
            continue
        if pt["dtype"] not in ("BF16", "F16"):
            return {"pair": "quant"}
        if len(pt["shape"]) != 2 or \
                pt["shape"][0] != shape[1] or pt["shape"][1] != shape[0]:
            return {"pair": "shape"}
        return {"pair": "ok", "partner": f"{sh}:{pn}"}
    return {"pair": "none"}


def audit(path, include_configs=False):
    """`coreglass/stream-float-audit/v1` over a shard or model directory."""
    p = Path(path)
    if p.is_dir():
        shards = sorted(x for x in p.iterdir()
                        if x.suffix == ".safetensors")
        if not shards:
            raise AuditError(f"no .safetensors files in {p}")
    elif p.is_file() and p.suffix == ".safetensors":
        shards = [p]
    else:
        raise AuditError(f"need a .safetensors file or model directory: {p}")

    findings, tensors, leaves = [], [], []
    total_elems = 0
    tensors_all = []
    shard_metas = {}
    for sh in shards:
        data_start, meta = safetensors_header(sh)
        shard_metas[sh.name] = (data_start, meta)
        for name, t in meta.items():
            tensors_all.append((sh.name, name, t))
    for sh in shards:
        data_start, meta = shard_metas[sh.name]
        with sh.open("rb") as f:
            for name in sorted(meta):
                t = meta[name]
                shape = t["shape"]
                dtype = t["dtype"]
                begin, end = t["data_offsets"]
                begin += data_start
                end += data_start
                elems = 1
                for d in shape:
                    elems *= d
                bpb = _dtype_elems_bytes(dtype)
                entry = {"name": name, "shard": sh.name, "dtype": dtype,
                         "shape": shape, "elems": elems}
                digest = _sha_stream(f, begin, end)
                entry["sha256"] = digest.hex()
                shape_csv = ",".join(str(d) for d in shape)
                leaves.append(_tree_leaf(sh.name, name, dtype, shape_csv,
                                         digest))
                if bpb is None:
                    entry["audited"] = False
                    tensors.append(entry)
                    continue
                f16 = dtype == "F16"
                cols = shape[1] if len(shape) == 2 else 0
                counts, rows = _audit_tensor_data(
                    f16, cols, _iter_elems(f, begin, end))
                if end - begin != elems * 2:
                    raise AuditError(f"{sh.name}:{name}: data_offsets "
                                     f"length {end - begin} != "
                                     f"{elems} x 2 bytes")
                sub = counts["sub_pos"] + counts["sub_neg"]
                if (counts["zero_pos"] + counts["zero_neg"] + sub +
                        counts["normal"] + counts["inf"] +
                        counts["nan"]) != elems or \
                        counts["sub_min"] > sub or \
                        counts["high"] > counts["normal"]:
                    findings.append({"kind": "float-audit-invariant",
                                     "tensor": f"{sh.name}:{name}",
                                     "detail": "class counts do not sum to "
                                               "the element count"})
                entry.update({"audited": True, "counts": counts,
                              "rows_with_sub": rows["rows_with_sub"],
                              "flagged_rows": rows["flagged"],
                              "hits": rows["hits"]})
                total_elems += elems
                if counts["nan"]:
                    findings.append({"kind": "float-nan",
                                     "tensor": f"{sh.name}:{name}",
                                     "count": counts["nan"]})
                if counts["inf"]:
                    findings.append({"kind": "float-inf",
                                     "tensor": f"{sh.name}:{name}",
                                     "count": counts["inf"]})
                if rows["flagged"]:
                    findings.append({"kind": "float-subnormal-row",
                                     "tensor": f"{sh.name}:{name}",
                                     "flagged_rows": rows["flagged"],
                                     "hits": rows["hits"][:8]})
                if len(shape) == 2:
                    entry["pair"] = _pair_status(tensors_all, name, dtype,
                                                 shape)
                tensors.append(entry)

    report = {"schema": AUDIT_SCHEMA,
              "files": [s.name for s in shards],
              "ok": True, "tensors": tensors,
              "audited_elements": total_elems,
              "findings": findings,
              "merkle_scheme": "mr-leaf-v1",
              "merkle_root_sha256": _tree_root(leaves),
              "merkle_leaf_count": len(leaves)}

    if include_configs:
        if not p.is_dir():
            raise AuditError("--include-configs needs a model directory")
        configs, cleaves = [], []
        for name in sorted(x.name for x in p.iterdir()):
            if name in CONFIG_NAMES:
                dig = hashlib.sha256((p / name).read_bytes()).digest()
                configs.append({"file": name, "sha256": dig.hex()})
                cleaves.append(_config_leaf(name, dig))
            elif name.lower().endswith(WEIGHT_SUFFIXES):
                findings.append({"kind": "unexpected-weight-file",
                                 "file": name,
                                 "detail": "weight-capable companion file "
                                           "next to the safetensors shards"})
        report["config_files"] = configs
        report["bundle_merkle_scheme"] = "mr-leaf-v1+mr-config-v1"
        report["bundle_merkle_root_sha256"] = _tree_root(leaves + cleaves)
        report["bundle_merkle_leaf_count"] = len(leaves) + len(cleaves)

    report["ok"] = not findings
    return report


def _ppm(a, d):
    return a * 1000000 // d if d else 0


def audit_text(report):
    lines = [f"stream float audit: {len(report['files'])} shard(s), "
             f"{len(report['tensors'])} tensors, "
             f"{report['audited_elements']} audited elements"]
    lines.append(f"  tensor merkle root: {report['merkle_root_sha256'][:16]}…"
                 f" ({report['merkle_leaf_count']} leaves)")
    if report.get("bundle_merkle_root_sha256"):
        lines.append(f"  bundle merkle root: "
                     f"{report['bundle_merkle_root_sha256'][:16]}…"
                     f" ({report['bundle_merkle_leaf_count']} leaves, "
                     f"{len(report.get('config_files', []))} configs)")
    for t in report["tensors"]:
        if not t["audited"]:
            lines.append(f"    {t['name']} [{t['dtype']}] — skipped "
                         f"(not BF16/F16)")
            continue
        c = t["counts"]
        sub = c["sub_pos"] + c["sub_neg"]
        extra = ""
        if t.get("pair") and t["pair"]["pair"] != "not_applicable":
            extra = f" pair={t['pair']['pair']}"
        lines.append(f"    {t['name']} [{t['dtype']} "
                     f"{'x'.join(map(str, t['shape']))}] "
                     f"sub={sub} ({_ppm(sub, t['elems'])}ppm) "
                     f"high={c['high']} inf={c['inf']} nan={c['nan']} "
                     f"flagged_rows={t['flagged_rows']}{extra}")
    if report["findings"]:
        lines.append(f"  FINDINGS: {len(report['findings'])}")
        for f in report["findings"][:15]:
            if f["kind"] == "unexpected-weight-file":
                lines.append(f"    {f['file']}: {f['detail']}")
            elif f["kind"] == "float-subnormal-row":
                lines.append(f"    {f['tensor']}: {f['flagged_rows']} "
                             f"sparse-subnormal rows")
            else:
                lines.append(f"    {f['tensor']}: {f['kind']} "
                             f"x{f.get('count', '')}")
    else:
        lines.append("  no findings")
    return "\n".join(lines)
