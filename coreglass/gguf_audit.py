"""Zero-GPU GGUF header intake + quantization audits (`coreglass xray --audit-gguf`).

Clean-room implementation: standard library only, no third-party code. The
GGUF v2/v3 container header is parsed directly — magic, version, the
metadata KV table and the tensor-info section (name, dimensions ne[], type,
offset) — so every check runs without torch, gguf-py, or loading weight
data.

Three audits, over one or more files. A model that gguf-split wrote in parts is
read whole, whichever part is named:

1. Quant fallback (Workbook #180). K-quant destination types and the i-quants
   all block on 256-element rows; a tensor whose innermost dimension
   ``ne[0]`` is not a multiple of 256 cannot take them without a runtime
   fallback (the row-tail path that silently rewrites the effective type).
   Every tensor with ``ne[0] % 256 != 0`` is flagged with its kind, so a
   manifest reader can pin it before a quant recipe is planned.

2. Cross-budget monotonicity (Workbook #183, ISTA GSQ-RCO). Given several
   GGUF files of the same model at different average bits-per-weight, every
   shared tensor must be monotone non-decreasing in per-weight bits as the
   file's budget rises. An inversion — a tensor quantized LOWER in the
   higher-budget file — is exactly the IQ3_XXS 26.2% prompt-injection
   regression class: a quality upgrade silently demoting one tensor.
   Files are ordered by their measured average bpw (exact type-size
   arithmetic, never filename guessing).

3. Sub-4-bit KV warning (Workbook #183). K/V projection tensors
   (attn_k, attn_v, attn_kv, attn_qkv, k_proj, v_proj, kv_proj) quantized
   below ~4 bpw are warned — the attention-state quality cliff where a
   cheap KV tensor quietly degrades long-context fidelity.

Report schema: ``coreglass/gguf-audit/v1``.
"""

from __future__ import annotations

import json
import os
import stat
import struct
from pathlib import Path

from . import model_stats

AUDIT_SCHEMA = "coreglass/gguf-audit/v1"

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_MAX_VERSION = 3
GGUF_MAX_TENSORS = 1 << 24          # sanity bounds so a corrupt file
GGUF_MAX_KV = 1 << 20               # refuses honestly instead of OOMing
GGUF_MAX_STRING = 1 << 24

# value_type enum (gguf_metadata_value_type)
_VT_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_VT_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
_VT_STRUCT = {k: struct.Struct(v) for k, v in _VT_FMT.items()}
_VT_CODE = {k: v[1] for k, v in _VT_FMT.items()}
_VT_STRING, _VT_ARRAY = 8, 9
_BUF_CHUNK = 1 << 20
_HEADER_TAIL = struct.Struct("<IQQ")
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_ARRAY_HEAD = struct.Struct("<IQ")
_NE_STRUCT = {nd: struct.Struct(f"<{nd}Q") for nd in (1, 2, 3, 4)}
_TENSOR_TAIL = struct.Struct("<IQ")
_AUDIT_KV_KEYS = frozenset({"general.alignment", "split.count", "split.no"})

# ggml_type enum -> (name, block_size, type_size_bytes). bits-per-weight is
# type_size*8/block_size, computed — never a rounded constant.
TYPES = {
    0:  ("F32", 1, 4), 1:  ("F16", 1, 2), 2:  ("Q4_0", 32, 18),
    3:  ("Q4_1", 32, 20), 6:  ("Q5_0", 32, 22), 7:  ("Q5_1", 32, 24),
    8:  ("Q8_0", 32, 34), 9:  ("Q8_1", 32, 40), 10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    31: ("Q4_0_4_4", 32, 18), 32: ("Q4_0_4_8", 32, 18), 33: ("Q4_0_8_8", 32, 18),
    34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    36: ("IQ4_NL_4_4", 32, 18), 37: ("IQ4_NL_4_8", 32, 18),
    38: ("IQ4_NL_8_8", 32, 18), 39: ("MXFP4", 32, 17),
    # NVFP4: 32 bytes of codes and one scale byte for each 16 weights
    40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1), 143: ("PTQ1_0", 128, 28),
}

# tensor-name substrings that carry the attention K/V state — quality of
# these bounds long-context fidelity, so sub-4-bit is a warned placement.
KV_NAME_PARTS = ("attn_k", "attn_v", "attn_kv", "attn_qkv", "k_proj", "v_proj",
                 "kv_proj", "ffn_k", "attn.k", "attn.v")

FALLBACK_BLOCK = 256                  # K-quant / i-quant row block
DEFAULT_KV_MIN_BPW = 4.0


class GgufError(Exception):
    """Malformed GGUF header, or a check that could not run honestly."""


def type_bpw(type_id):
    """Exact bits per weight for a ggml_type id, or None when unknown."""
    t = TYPES.get(type_id)
    return t[2] * 8 / t[1] if t else None


def type_name(type_id):
    t = TYPES.get(type_id)
    return t[0] if t else f"type#{type_id}"


# ---------------------------------------------------------------------------
# header parsing
# ---------------------------------------------------------------------------

class _Reader:
    """Chunk-buffered GGUF header reader.

    Refills in 1 MiB blocks instead of one `fh.read()` per scalar or string,
    unpacks scalar arrays in a single C `struct.unpack_from`, and verifies
    truncation against file length even when skipping large unused KV arrays.
    """

    def __init__(self, fh, path):
        self.fh, self.path = fh, path
        self._buf = b""
        self._pos = 0
        self._end = 0
        self._base_off = 0
        try:
            st = os.fstat(fh.fileno())
            self._file_size = st.st_size if stat.S_ISREG(st.st_mode) else None
        except (OSError, AttributeError, ValueError):
            self._file_size = None

    @property
    def off(self):
        return self._base_off + self._pos

    def _fill(self, n, what):
        tail = self._buf[self._pos:self._end]
        self._base_off += self._pos
        self._pos = 0
        chunks = [tail] if tail else []
        got = len(tail)
        while got < n:
            want = max(_BUF_CHUNK, n - got)
            chunk = self.fh.read(want)
            if not chunk:
                raise GgufError(f"{self.path}: truncated header reading {what}")
            chunks.append(chunk)
            got += len(chunk)
        self._buf = chunks[0] if len(chunks) == 1 else b"".join(chunks)
        self._end = len(self._buf)

    def _ensure(self, n, what):
        if self._pos + n > self._end:
            self._fill(n, what)

    def take(self, n, what):
        self._ensure(n, what)
        pos = self._pos
        self._pos = pos + n
        return self._buf[pos:pos + n]

    def unpack(self, fmt, what):
        st = struct.Struct(fmt)
        self._ensure(st.size, what)
        pos = self._pos
        self._pos = pos + st.size
        return st.unpack_from(self._buf, pos)[0]

    def u32(self, what):
        self._ensure(4, what)
        pos = self._pos
        self._pos = pos + 4
        return _U32.unpack_from(self._buf, pos)[0]

    def u64(self, what):
        self._ensure(8, what)
        pos = self._pos
        self._pos = pos + 8
        return _U64.unpack_from(self._buf, pos)[0]

    def string(self, what):
        n = self.u64(f"{what} length")
        if n > GGUF_MAX_STRING:
            raise GgufError(f"{self.path}: {what} length {n} is implausible")
        if n == 0:
            return ""
        self._ensure(n, what)
        pos = self._pos
        self._pos = pos + n
        return self._buf[pos:pos + n].decode("utf-8", "replace")

    def skip(self, n, what):
        if n <= 0:
            return
        if self._pos + n <= self._end:
            self._pos += n
            return
        target = self._base_off + self._pos + n
        if self._file_size is not None:
            if target > self._file_size:
                raise GgufError(f"{self.path}: truncated header reading {what}")
            self.fh.seek(target)
            self._buf = b""
            self._pos = 0
            self._end = 0
            self._base_off = target
            return
        rem = n - (self._end - self._pos)
        self._base_off += self._end
        self._buf = b""
        self._pos = 0
        self._end = 0
        while rem > 0:
            chunk = self.fh.read(min(_BUF_CHUNK, rem))
            if not chunk:
                raise GgufError(f"{self.path}: truncated header reading {what}")
            rem -= len(chunk)
            self._base_off += len(chunk)

    def string_array(self, n, what):
        out = []
        append = out.append
        decode = bytes.decode
        u64_from = _U64.unpack_from
        max_s = GGUF_MAX_STRING
        buf, pos, end = self._buf, self._pos, self._end
        end8 = end - 8
        for i in range(n):
            if pos <= end8:
                slen, = u64_from(buf, pos)
                start = pos + 8
                nxt = start + slen
                if nxt <= end and slen <= max_s:
                    append(decode(buf[start:nxt], "utf-8", "replace"))
                    pos = nxt
                    continue
            self._pos = pos
            if pos > end8:
                self._fill(8, f"{what}[{i}] length")
                buf, pos, end = self._buf, self._pos, self._end
                end8 = end - 8
            slen, = u64_from(buf, pos)
            pos += 8
            if slen > max_s:
                self._pos = pos
                raise GgufError(f"{self.path}: {what}[{i}] length {slen} is implausible")
            if pos + slen > end:
                self._pos = pos
                self._fill(slen, f"{what}[{i}]")
                buf, pos, end = self._buf, self._pos, self._end
                end8 = end - 8
            append(decode(buf[pos:pos + slen], "utf-8", "replace"))
            pos += slen
        self._pos = pos
        return out

    def skip_string_array(self, n, what):
        u64_from = _U64.unpack_from
        max_s = GGUF_MAX_STRING
        buf, pos, end = self._buf, self._pos, self._end
        end8 = end - 8
        for i in range(n):
            if pos <= end8:
                slen, = u64_from(buf, pos)
                nxt = pos + 8 + slen
                if nxt <= end and slen <= max_s:
                    pos = nxt
                    continue
            self._pos = pos
            if pos > end8:
                self._fill(8, f"{what}[{i}] length")
                buf, pos, end = self._buf, self._pos, self._end
                end8 = end - 8
            slen, = u64_from(buf, pos)
            pos += 8
            if slen > max_s:
                self._pos = pos
                raise GgufError(f"{self.path}: {what}[{i}] length {slen} is implausible")
            if pos + slen <= end:
                pos += slen
            else:
                self._pos = pos
                self.skip(slen, f"{what}[{i}]")
                buf, pos, end = self._buf, self._pos, self._end
                end8 = end - 8
        self._pos = pos

    def scalar_array(self, sub, n, what):
        code = _VT_CODE.get(sub)
        if code is None:
            raise GgufError(f"{self.path}: {what} array subtype {sub} unsupported")
        if n == 0:
            return []
        total = n * _VT_SIZES[sub]
        self._ensure(total, what)
        pos = self._pos
        self._pos = pos + total
        return list(struct.unpack_from(f"<{n}{code}", self._buf, pos))


def _read_value(r, vt, what):
    if vt == _VT_STRING:
        return r.string(what)
    if vt == _VT_ARRAY:
        r._ensure(12, f"{what} array header")
        pos = r._pos
        r._pos = pos + 12
        sub, n = _ARRAY_HEAD.unpack_from(r._buf, pos)
        if n > GGUF_MAX_TENSORS:
            raise GgufError(f"{r.path}: {what} array length {n} is implausible")
        if sub == _VT_STRING:
            return r.string_array(n, what)
        return r.scalar_array(sub, n, what)
    st = _VT_STRUCT.get(vt)
    if st is None:
        raise GgufError(f"{r.path}: {what} value type {vt} unsupported")
    r._ensure(st.size, what)
    pos = r._pos
    r._pos = pos + st.size
    return st.unpack_from(r._buf, pos)[0]


def _skip_value(r, vt, what):
    """Validate and advance past a metadata value without decoding unused objects."""
    if vt == _VT_STRING:
        n = r.u64(f"{what} length")
        if n > GGUF_MAX_STRING:
            raise GgufError(f"{r.path}: {what} length {n} is implausible")
        r.skip(n, what)
        return
    if vt == _VT_ARRAY:
        r._ensure(12, f"{what} array header")
        pos = r._pos
        r._pos = pos + 12
        sub, n = _ARRAY_HEAD.unpack_from(r._buf, pos)
        if n > GGUF_MAX_TENSORS:
            raise GgufError(f"{r.path}: {what} array length {n} is implausible")
        if sub == _VT_STRING:
            r.skip_string_array(n, what)
            return
        size = _VT_SIZES.get(sub)
        if size is None:
            raise GgufError(f"{r.path}: {what} array subtype {sub} unsupported")
        r.skip(n * size, what)
        return
    size = _VT_SIZES.get(vt)
    if size is None:
        raise GgufError(f"{r.path}: {what} value type {vt} unsupported")
    r.skip(size, what)


def _read_gguf_header(path, *, keep_kv=None):
    """Parse a GGUF v2/v3 header. When `keep_kv` is a set of key names, other KV values
    are validated and skipped without allocating unused Python objects (e.g. tokenizer vocab)."""
    path = str(path)
    try:
        fh = open(path, "rb")
    except OSError as e:
        raise GgufError(f"{path}: {e}")
    with fh:
        r = _Reader(fh, path)
        if r.u32("magic") != GGUF_MAGIC:
            raise GgufError(f"{path}: not a GGUF file (bad magic)")
        r._ensure(20, "header")
        version, n_tensors, n_kv = _HEADER_TAIL.unpack_from(r._buf, r._pos)
        r._pos += 20
        if not 2 <= version <= GGUF_MAX_VERSION:
            raise GgufError(f"{path}: GGUF version {version} unsupported")
        if n_tensors > GGUF_MAX_TENSORS or n_kv > GGUF_MAX_KV:
            raise GgufError(f"{path}: implausible counts "
                            f"({n_tensors} tensors, {n_kv} kv)")
        kv = {}
        for i in range(n_kv):
            key = r.string(f"kv[{i}] key")
            vt = r.u32(f"kv[{i}] type")
            if keep_kv is None or key in keep_kv:
                kv[key] = _read_value(r, vt, f"kv[{i}]")
            else:
                _skip_value(r, vt, f"kv[{i}]")
        tensors = [None] * n_tensors
        u32_from = _U32.unpack_from
        tail_from = _TENSOR_TAIL.unpack_from
        ne_structs = _NE_STRUCT
        for i in range(n_tensors):
            name = r.string(f"tensor[{i}] name")
            if r._pos + 4 > r._end:
                r._fill(4, f"tensor[{i}] n_dims")
            nd = u32_from(r._buf, r._pos)[0]
            r._pos += 4
            if not 0 < nd <= 4:
                raise GgufError(f"{path}: tensor[{i}] {name}: n_dims {nd}")
            need = 8 * nd + 12
            if r._pos + need > r._end:
                r._fill(need, f"tensor[{i}] info")
            pos = r._pos
            ne = list(ne_structs[nd].unpack_from(r._buf, pos))
            tid, offset = tail_from(r._buf, pos + 8 * nd)
            r._pos = pos + need
            tensors[i] = {"name": name, "ne": ne, "type": tid, "offset": offset}
        align = kv.get("general.alignment", 32)
        if type(align) is not int or align < 1:
            raise GgufError(f"{path}: general.alignment {align!r} is not a whole number above 0")
        data_start = -(-r.off // align) * align
    return {"path": path, "version": version, "kv": kv, "tensors": tensors, "data_start": data_start}


def read_gguf_header(path):
    """{path, version, kv, tensors:[{name, ne, type, offset}], data_start} — header only.

    A tensor's bytes start at data_start + offset. data_start is the end of the header, rounded up to
    general.alignment (32 when the file does not set it).
    """
    return _read_gguf_header(path)


def _read_gguf_model(path, *, keep_kv=None):
    header = _read_gguf_header(path, keep_kv=keep_kv)
    try:
        files = model_stats.gguf_files(path, header["kv"])
    except model_stats.StatsError as exc:
        raise GgufError(str(exc)) from exc
    return [header if f.name == Path(path).name else _read_gguf_header(f, keep_kv=keep_kv) for f in files]


def read_gguf_model(path):
    """The header of each file of a model: one, or every part when gguf-split wrote it in parts."""
    return _read_gguf_model(path)


def _numel(ne):
    n = 1
    for d in ne:
        n *= d
    return n


def file_bpw(header):
    """(mean bits per weight, total weight count) over known-type tensors."""
    bits = elems = 0.0
    for t in header["tensors"]:
        b = type_bpw(t["type"])
        if b is None:
            continue
        n = _numel(t["ne"])
        bits += n * b
        elems += n
    return (bits / elems if elems else 0.0), int(elems)


def unknown_types(header):
    """{type name: tensors} of the types that TYPES lacks: their bits are in no average."""
    found = {}
    for t in header["tensors"]:
        if t["type"] not in TYPES:
            found[type_name(t["type"])] = found.get(type_name(t["type"]), 0) + 1
    return found


# ---------------------------------------------------------------------------
# audits
# ---------------------------------------------------------------------------

def quant_fallback_audit(header, *, block=FALLBACK_BLOCK):
    """Workbook #180: tensors whose ne[0] is not a multiple of the 256-wide
    K-quant block — they can only run at a reduced/fallback type."""
    rows = []
    for t in header["tensors"]:
        ne0 = t["ne"][0]
        rows.append({"name": t["name"],
                     "ne": t["ne"], "type": type_name(t["type"]),
                     "type_id": t["type"], "ne0": ne0,
                     "aligned": ne0 % block == 0})
    flagged = [r for r in rows if not r["aligned"]]
    return {"check": "quant-fallback", "block": block,
            "tensors": len(rows), "unaligned": flagged}


def kv_quant_warnings(header, *, min_bpw=DEFAULT_KV_MIN_BPW):
    """Workbook #183: K/V projection tensors below ~4 bpw — the attention-state
    quality cliff."""
    out = []
    for t in header["tensors"]:
        name_l = t["name"].lower()
        if not any(p in name_l for p in KV_NAME_PARTS):
            continue
        bpw = type_bpw(t["type"])
        if bpw is None:
            out.append({"name": t["name"], "type": type_name(t["type"]),
                        "warning": "unknown type; bpw unverifiable"})
        elif bpw < min_bpw:
            out.append({"name": t["name"], "type": type_name(t["type"]),
                        "bpw": round(bpw, 4),
                        "warning": f"K/V tensor below {min_bpw} bpw"})
    return {"check": "sub4bit-kv", "min_bpw": min_bpw, "warnings": out}


def monotonicity_audit(headers):
    """Workbook #183: across files of the same model ordered by measured bpw,
    every shared tensor must be non-decreasing in per-weight bits. A file with
    a tensor of unknown type has no measured bpw, so it has no place in the order."""
    ranked = sorted(((file_bpw(h)[0], h) for h in headers if not unknown_types(h)),
                    key=lambda x: x[0])
    by_name = {}
    for bpw, h in ranked:
        for t in h["tensors"]:
            by_name.setdefault(t["name"], []).append(
                (bpw, h["path"], t["type"]))
    inversions = []
    for name, seen in sorted(by_name.items()):
        if len(seen) < 2:
            continue
        for (lo_bpw, lo_file, lo_t), (hi_bpw, hi_file, hi_t) in zip(seen, seen[1:]):
            lb, hb = type_bpw(lo_t), type_bpw(hi_t)
            if lb is not None and hb is not None and hb < lb - 1e-9:
                inversions.append({
                    "tensor": name,
                    "lower_budget": {"file": lo_file, "bpw": round(lo_bpw, 4),
                                     "type": type_name(lo_t)},
                    "higher_budget": {"file": hi_file, "bpw": round(hi_bpw, 4),
                                      "type": type_name(hi_t)},
                })
    return {"check": "cross-budget-monotonicity",
            "files": [{"file": h["path"], "bpw": round(b, 4)}
                      for b, h in ranked],
            "not_ranked": [h["path"] for h in headers if unknown_types(h)],
            "inversions": inversions}


def audit(paths, *, kv_min_bpw=DEFAULT_KV_MIN_BPW):
    """Full gguf audit over 1..N models of one or more budgets. Parts of one model count once, as the whole of it."""
    models = {}
    for path in paths:
        parts = _read_gguf_model(path, keep_kv=_AUDIT_KV_KEYS)
        models[parts[0]["path"]] = {**parts[0], "tensors": [t for h in parts for t in h["tensors"]], "parts": len(parts)}
    headers = list(models.values())
    file_rows = []
    for h in headers:
        bpw_val, elems = file_bpw(h)
        file_rows.append({"file": h["path"],
                          "bpw": round(bpw_val, 4) if elems else None,
                          "tensors": len(h["tensors"]), "parts": h["parts"],
                          "unknown_types": unknown_types(h)})
    report = {"schema": AUDIT_SCHEMA, "files": file_rows, "checks": []}
    for h in headers:
        q = quant_fallback_audit(h)
        q["file"] = h["path"]
        report["checks"].append(q)
        k = kv_quant_warnings(h, min_bpw=kv_min_bpw)
        k["file"] = h["path"]
        report["checks"].append(k)
    if len(headers) > 1:
        report["checks"].append(monotonicity_audit(headers))
    report["ok"] = not any(
        c.get("unaligned") or c.get("warnings") or c.get("inversions")
        for c in report["checks"]) and not any(f["unknown_types"] for f in report["files"])
    return report


def audit_text(report):
    lines = [f"gguf audit: {'OK' if report['ok'] else 'FINDINGS'}"]
    for f in report["files"]:
        bpw = "bpw not known" if f["bpw"] is None else f"{f['bpw']} bpw"
        parts = f" in {f['parts']} parts" if f["parts"] > 1 else ""
        lines.append(f"  {f['file']}: {f['tensors']} tensors{parts}, {bpw}")
        for name, count in sorted(f["unknown_types"].items()):
            lines.append(f"  WARN {f['file']}: {count} tensors of unknown {name} are not in the bpw")
    for c in report["checks"]:
        where = c.get("file", "cross-file")
        for path in c.get("not_ranked") or []:
            lines.append(f"  WARN {path}: not compared with the other files, its bpw is not known")
        for r in c.get("unaligned") or []:
            lines.append(f"  FAIL {where} {r['name']}: ne[0]={r['ne0']} not a "
                         f"multiple of {c['block']} ({r['type']})")
        for r in c.get("warnings") or []:
            lines.append(f"  WARN {where} {r['name']}: {r['warning']}")
        for r in c.get("inversions") or []:
            lines.append(f"  FAIL {r['tensor']}: {r['higher_budget']['type']}@"
                         f"{r['higher_budget']['bpw']}bpw inverts "
                         f"{r['lower_budget']['type']}@"
                         f"{r['lower_budget']['bpw']}bpw")
    return "\n".join(lines)


def load_report_json(report):
    return json.dumps(report, indent=1)


def run(paths, *, kv_min_bpw=DEFAULT_KV_MIN_BPW):
    """Core entry for __main__: audit paths, return (report, text)."""
    report = audit(paths, kv_min_bpw=kv_min_bpw)
    return report, audit_text(report)
