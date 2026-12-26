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
import struct
from functools import cache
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


class AuditError(Exception):
    pass


def _classify_counts(f16, elems):
    """Integer-only class counts over an iterable of 16-bit values."""
    c = {k: 0 for k in _COUNTS}
    for b in elems:
        s = b >> 15
        if f16:
            e, m = (b >> 10) & 0x1F, b & 0x3FF
        else:
            e, m = (b >> 7) & 0xFF, b & 0x7F
        if e == 0:
            if m == 0:
                c["zero_neg" if s else "zero_pos"] += 1
            else:
                c["sub_neg" if s else "sub_pos"] += 1
                if m == 1:
                    c["sub_min"] += 1
        elif e == (0x1F if f16 else 0xFF):
            c["nan" if m else "inf"] += 1
        else:
            c["normal"] += 1
            if e == 30 if f16 else e >= 253:
                c["high"] += 1
    return c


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


# One class id per element. The id is a function of a few classes of the
# element's high byte and a few classes of its low byte, so a whole chunk
# is classified with byte translations instead of a loop over elements.
(_NORMAL, _HIGH, _ZERO_POS, _ZERO_NEG, _SUB_POS, _SUB_NEG, _SUB_POS_MIN,
 _SUB_NEG_MIN, _INF, _NAN) = (bytes([i]) for i in range(10))
_RARE = (_HIGH, _ZERO_POS, _ZERO_NEG, _SUB_POS, _SUB_NEG, _SUB_POS_MIN,
         _SUB_NEG_MIN, _INF, _NAN)
_SUB_MARK = bytes(int(bytes([i]) in (_SUB_POS, _SUB_NEG, _SUB_POS_MIN,
                                     _SUB_NEG_MIN)) for i in range(256))
_ONE = b"\x01"


def _byte_codes(f16):
    """(high byte -> code in bits 0..3, low byte -> code in bits 4..6).

    A high byte that settles its element alone gets that element's class
    id as its code (0 normal, 1 normal in the top binade); the codes from
    2 up are the high bytes that need the low byte.
    """
    hi, lo = bytearray(256), bytearray(256)
    for v in range(256):
        s = v >> 7
        if f16:     # s eeeee mm | mmmmmmmm
            e, mm = (v >> 2) & 0x1F, 1 if v & 3 else 0
            hi[v] = 2 + s + 2 * mm if e == 0 else \
                6 + s + 2 * mm if e == 0x1F else 1 if e == 30 else 0
            lo[v] = min(v, 2) << 4
        else:       # s eeeeeee | e mmmmmmm
            h7 = v & 0x7F
            hi[v] = 2 + s if h7 == 0 else 4 if h7 == 0x7E else \
                6 if h7 == 0x7F else 0
            lo[v] = (v if v < 2 else 2 if v < 0x80 else
                     3 if v == 0x80 else 4) << 4
    return bytes(hi), bytes(lo)


def _class_id(f16, b):
    c = _classify_counts(f16, (b,))
    if c["normal"]:
        return _HIGH if c["high"] else _NORMAL
    if c["sub_pos"]:
        return _SUB_POS_MIN if c["sub_min"] else _SUB_POS
    if c["sub_neg"]:
        return _SUB_NEG_MIN if c["sub_min"] else _SUB_NEG
    for key, cid in (("zero_pos", _ZERO_POS), ("zero_neg", _ZERO_NEG),
                     ("inf", _INF), ("nan", _NAN)):
        if c[key]:
            return cid


@cache
def _class_tables(f16):
    """Byte codes, the (high code | low code) -> class id table read off
    `_classify_counts` for one element of every code pair, and the high
    byte codes that need the low byte."""
    hi, lo = _byte_codes(f16)
    ids = bytearray(256)
    for hb in {hi[v]: v for v in range(256)}.values():
        for lb in {lo[v]: v for v in range(256)}.values():
            ids[hi[hb] | lo[lb]] = _class_id(f16, hb << 8 | lb)[0]
    unsettled = tuple(bytes([c]) for c in sorted(set(hi)) if c > 1)
    return hi, lo, bytes(ids), unsettled


def _classes_of(f16, buf):
    """Class id of every 16-bit little-endian element of ``buf``."""
    hi, lo, ids, unsettled = _class_tables(f16)
    codes = buf[1::2].translate(hi)
    if not any(c in codes for c in unsettled):
        return codes    # every high byte settles its element
    mixed = int.from_bytes(codes, "little") | \
        int.from_bytes(buf[0::2].translate(lo), "little")
    return mixed.to_bytes(len(codes), "little").translate(ids)


def _tally(cls):
    """(class id -> count for every class but plain normal, plain normals)."""
    rest = cls.translate(None, _NORMAL)     # the usual class goes in one pass
    return {cid: rest.count(cid) for cid in _RARE}, len(cls) - len(rest)


def _count_classes(cls, counts):
    """Fold one chunk of class ids into the per-tensor class counts.
    Returns how many of the chunk's elements are subnormal."""
    n, plain = _tally(cls)
    sub_pos = n[_SUB_POS] + n[_SUB_POS_MIN]
    sub_neg = n[_SUB_NEG] + n[_SUB_NEG_MIN]
    counts["zero_pos"] += n[_ZERO_POS]
    counts["zero_neg"] += n[_ZERO_NEG]
    counts["sub_pos"] += sub_pos
    counts["sub_neg"] += sub_neg
    counts["sub_min"] += n[_SUB_POS_MIN] + n[_SUB_NEG_MIN]
    counts["normal"] += plain + n[_HIGH]
    counts["high"] += n[_HIGH]
    counts["inf"] += n[_INF]
    counts["nan"] += n[_NAN]
    return sub_pos + sub_neg


def _row_piece(cls, subs, a, b):
    """Elements ``[a, b)`` of one chunk, a contiguous piece of one row:
    class counts + subnormal runs."""
    seg = _new_row()
    size = b - a
    n, plain = _tally(cls[a:b])
    seg["sub_min"] = n[_SUB_POS_MIN] + n[_SUB_NEG_MIN]
    seg["sub"] = sub = n[_SUB_POS] + n[_SUB_NEG] + seg["sub_min"]
    seg["normal"], seg["high"] = plain + n[_HIGH], n[_HIGH]
    seg["inf"], seg["nan"] = n[_INF], n[_NAN]
    seg["len"] = size
    seg["nonzero"] = size - n[_ZERO_POS] - n[_ZERO_NEG]
    if sub == size:
        seg["pre"] = seg["suf"] = seg["run"] = size
    elif sub * 8 < size:    # few subnormals: walk them
        cur, prev = 0, -2
        j = subs.find(_ONE, a, b)
        while j >= 0:
            cur = cur + 1 if j == prev + 1 else 1
            if seg["pre"] == j - a:     # still in the run that starts the piece
                seg["pre"] += 1
            if cur > seg["run"]:
                seg["run"] = cur
            prev = j
            j = subs.find(_ONE, j + 1, b)
        seg["suf"] = cur if prev == b - 1 else 0
    else:                   # many: measure the runs between the gaps
        piece = subs[a:b]
        seg["pre"] = size - len(piece.lstrip(_ONE))
        seg["suf"] = size - len(piece.rstrip(_ONE))
        seg["run"] = max(map(len, piece.split(b"\x00")))
    return seg


def _audit_tensor_data(f16, cols, chunks):
    """Stream [rows, cols] byte chunks -> counts + flagged rows.

    ``cols == 0`` disables the row cluster (non-2-D tensor): only the
    global class counts are accumulated.
    """
    counts = {k: 0 for k in _COUNTS}
    out = {"rows_with_sub": 0, "flagged": 0, "rows_done": 0, "hits": []}
    pos = 0
    cur = None
    for buf in chunks:
        cls = _classes_of(f16, buf)
        n_sub = _count_classes(cls, counts)
        n = len(cls)
        if not cols:
            pos += n
            continue
        subs = cls.translate(_SUB_MARK) if n_sub else bytes(n)
        i = 0
        while i < n:
            row = pos // cols
            off = pos % cols
            if not off:
                # whole rows without a subnormal: none of them is flagged
                j = subs.find(_ONE, i)
                clean = ((j if j >= 0 else n) - i) // cols
                if clean:
                    out["rows_done"] += clean
                    pos += clean * cols
                    i += clean * cols
                    continue
            k = min(cols - off, n - i)
            piece = _row_piece(cls, subs, i, i + k)
            if cur is None:
                cur = piece
            else:
                _row_join(cur, piece)
            pos += k
            i += k
            if off + k == cols:
                _row_close(cols, row, cur, out)
                cur = None
    if cur is not None:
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


def _iter_chunks(f, begin, end):
    """Yield the byte range in even-aligned chunks."""
    f.seek(begin)
    left = end - begin
    while left > 0:
        n = min(left, CHUNK_BYTES)
        buf = f.read(n)
        if len(buf) != n:
            raise AuditError("short read inside tensor data")
        if n & 1:
            _elems_of(buf)  # an odd byte range fails as the decode did
        yield buf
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
                    f16, cols, _iter_chunks(f, begin, end))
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
