"""Pre-bench kernel gate (Workbook #142 / #14950): Kerrish Agarwalla's ~3 s
offline verifier, as `coreglass gate CASE.json`.

Before a kernel benchmark run, a producer captures a small gate-case JSON and
the gate certifies five cheap checks without touching a GPU:

  1. static      — LOCAL:0 zero spill plus a per-kernel SMEM/threadgroup
                   ceiling, from cuobjdump --dump-resource-usage, ptxas -v,
                   cuobjdump --dump-sass, or a metal-xray analyze /
                   dispatch-profile receipt
  2. accuracy    — candidate vs reference outputs within `tolerance_ulp` ULPs
  3. determinism — every captured run of one input is bitwise identical
  4. kl          — top-`top_k` logprob forward KL of candidate vs the BF16
                   reference, plus the KL of the probability that each gives
                   to all other tokens together, per row, must stay under
                   `kl_max`
  5. batch       — the c=1 output equals its row inside a c=N batch run

Case file schema "coreglass/gate-case/1" (all sections required unless
`checks` narrows the run). Every check fails closed: a selected check with no
data fails, and the static check fails per kernel when the dump never
measured spill or SMEM/threadgroup bytes — an absent counter is unmeasured,
never zero.

  {
    "schema": "coreglass/gate-case/1",
    "name": "my-kernel",
    "checks": ["static", "accuracy", "determinism", "kl", "batch"],
    "tolerance_ulp": 1,      # accuracy and batch-invariance bound (default 1)
    "smem_budget": 49152,    # per-kernel SMEM/threadgroup bytes (default 48 KiB)
    "kl_max": 0.01,          # forward-KL ceiling in nats (default 0.01)
    "kl_top_k": 20,          # logprob support size (default 20)
    "static": {
      "resources": "<cuobjdump/ptxas/SASS text, or a JSON receipt string>",
      "resources_file": "relative/path.txt",   # resolved against the case file
      "receipt": { ... }                        # already-parsed JSON receipt
    },
    "accuracy":  {"candidate": TENSOR, "reference": TENSOR},
    "determinism": [TENSOR, ...],               # >= 2 runs of the same input
    "kl": {"candidate": TENSOR, "reference": TENSOR, "top_k": 20},
    "batch": {"single": TENSOR, "batched": TENSOR, "row": 0}
  }

TENSOR = {"dtype": "f32" | "f16" | "bf16", "shape": [dims...], "data": [flat
row-major numbers]}. JSON cannot carry NaN payloads, so "bitwise" means the
stored dtype bits: NaN compares equal to NaN, payload differences are already
lost at the producer.

`batch.batched` must have a leading batch dimension; the row at `row`
(default 0) is compared element-wise against `single`. `kl` tensors are
logits; any float dtype is accepted and rows are the leading-dimension
slabs. The gate report schema is "coreglass/gate/v1".
"""

import json
import math
import re
import struct
from pathlib import Path

from . import bench_gates

# xray is imported lazily inside _resource_rows: xray.py imports this module
# for the gate-report receipt kind, and a top-level import here would cycle.

CASE_SCHEMA = "coreglass/gate-case/1"
SCHEMA = "coreglass/gate/v1"
CHECKS = ("static", "accuracy", "determinism", "kl", "batch")
DEFAULT_SMEM_BUDGET = 48 * 1024
DEFAULT_TOLERANCE_ULP = 1
DEFAULT_KL_MAX = 0.01
DEFAULT_KL_TOP_K = 20
DTYPES = ("f32", "f16", "bf16")
_TENSOR_BLOCK = 1024


# ---------------------------------------------------------------------------
# tensors and ULP distance
# ---------------------------------------------------------------------------

def _tensor(obj, where):
    if not isinstance(obj, dict):
        raise ValueError(f"{where}: tensor must be an object")
    dtype = obj.get("dtype")
    if dtype not in DTYPES:
        raise ValueError(f"{where}: dtype must be one of {DTYPES}")
    shape = obj.get("shape")
    if not isinstance(shape, list) or not shape or any(
            not isinstance(d, int) or isinstance(d, bool) or d < 1 for d in shape):
        raise ValueError(f"{where}: shape must be a non-empty list of positive ints")
    data = obj.get("data")
    if not isinstance(data, list):
        raise ValueError(f"{where}: data must be a flat list of numbers")
    nelems = 1
    for d in shape:
        nelems *= d
    if len(data) != nelems:
        raise ValueError(f"{where}: data has {len(data)} elements, shape {shape} needs {nelems}")
    out = []
    for i, v in enumerate(data):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{where}: data[{i}] is not a number")
        try:
            out.append(float(v))
        except OverflowError:
            raise ValueError(f"{where}: data[{i}] = {v} does not fit a float") from None
    return {"dtype": dtype, "shape": list(shape), "data": out}


def _bits(value, dtype):
    """Storage bits of a JSON-level float in the tensor's dtype."""
    if dtype == "f32":
        return struct.unpack(">I", struct.pack(">f", value))[0]
    if dtype == "f16":
        return struct.unpack(">H", struct.pack(">e", value))[0]
    # bf16: a genuine bf16 value is an f32 with the low 16 mantissa bits clear;
    # pack to f32 then keep the high half (truncation of non-bf16 inputs).
    return struct.unpack(">I", struct.pack(">f", value))[0] >> 16


def _ordered(bits, width):
    sign = 1 << (width - 1)
    return (bits ^ sign) if not (bits & sign) else (bits ^ ((1 << width) - 1))


def _ulp(a, b, dtype):
    """ULP distance between two same-dtype values; math.inf on category mismatch."""
    if math.isnan(a) or math.isnan(b):
        return 0 if (math.isnan(a) and math.isnan(b)) else math.inf
    if math.isinf(a) or math.isinf(b):
        return 0 if a == b else math.inf
    width = 32 if dtype == "f32" else 16
    return abs(_ordered(_bits(a, dtype), width) - _ordered(_bits(b, dtype), width))


def _same_bits(a, b, dtype):
    return _bits(a, dtype) == _bits(b, dtype) or (math.isnan(a) and math.isnan(b))


def _different_blocks(left, right, dtype):
    """Skip equal storage in bulk; leave nonidentical blocks to scalar checks."""
    code = "e" if dtype == "f16" else "f"
    for start in range(0, len(left), _TENSOR_BLOCK):
        a, b = left[start:start + _TENSOR_BLOCK], right[start:start + _TENSOR_BLOCK]
        fmt = f">{len(a)}{code}"
        # Identical f32 storage is also identical after bf16 truncation.
        # Nonidentical f32 bits may still truncate to the same bf16 value.
        try:
            if struct.pack(fmt, *a) == struct.pack(fmt, *b):
                continue
        except OverflowError:
            # Keep the original scalar evaluation order for out-of-range
            # storage: a prior mismatch or a category check can take precedence.
            pass
        yield start, a, b


def _max_ulp(left, right, dtype):
    max_ulp, argmax = 0, -1
    for start, a_block, b_block in _different_blocks(left, right, dtype):
        for i, (a, b) in enumerate(zip(a_block, b_block), start):
            d = _ulp(a, b, dtype)
            if d > max_ulp:
                max_ulp, argmax = d, i
    return max_ulp, argmax


def _rows(t):
    """Leading-dimension slabs of a tensor as lists of floats."""
    shape, data = t["shape"], t["data"]
    if len(shape) <= 1:
        return [list(data)]
    row = 1
    for d in shape[1:]:
        row *= d
    return [data[i:i + row] for i in range(0, len(data), row)]


# ---------------------------------------------------------------------------
# check 1: static — LOCAL:0 zero spill + SMEM ceiling
# ---------------------------------------------------------------------------

_CUOBJ_FIELD = re.compile(r"\b(REG|LOCAL|SHARED|STACK)\s*:\s*(\d+)")


def _cuobjdump_rows(text):
    """cuobjdump resource rows, including named kernels with missing fields."""
    rows = {}
    for _, scope, line in bench_gates.cuobjdump_resource_lines(text):
        if scope is None:
            continue
        if line is None:
            rows[scope] = {"name": scope[1]}
            continue
        row = rows[scope]
        for field, num in _CUOBJ_FIELD.findall(line):
            key = {"REG": "registers", "LOCAL": "local", "SHARED": "smem",
                   "STACK": "stack"}[field]
            row[key] = max(row.get(key, 0), int(num))
    return list(rows.values())


def _metal_analyze_row(d):
    est = d.get("cost_estimate") or {}
    air = d.get("air_profile") or {}
    name = est.get("function_name") or air.get("function_name") or "?"
    tg = (air.get("disjoint_tg_peak_bytes") or air.get("static_tg_bytes")
          or air.get("pso_static_tg_bytes"))
    return {"name": str(name), "kind": "metal",
            "tg_bytes": tg if isinstance(tg, (int, float)) else None,
            "smem_reported": tg is not None,
            "alloca_bytes": air.get("private_alloca_bytes")
            if isinstance(air.get("private_alloca_bytes"), (int, float)) else None,
            "spill_reported": air.get("private_alloca_bytes") is not None}


def _metal_dispatch_rows(d):
    from coreglass import xray

    rows = []
    for k in xray._dicts(d.get("kernels")):
        tg = k.get("static_tg_bytes")
        rows.append({"name": str(k.get("name") or "?"), "kind": "metal",
                     "tg_bytes": tg if isinstance(tg, (int, float)) else None,
                     "smem_reported": isinstance(tg, (int, float)),
                     "alloca_bytes": None, "spill_reported": False})
    return rows


def _resource_rows(spec, base):
    """Normalize a `static` spec into per-kernel resource rows.

    Returns (rows, source_label). Raises ValueError on unusable input."""
    from coreglass import xray

    texts = []
    if isinstance(spec.get("resources"), str):
        texts.append(spec["resources"])
    rf = spec.get("resources_file")
    if rf:
        texts.append((base / rf).read_text())
    receipt = spec.get("receipt")
    if receipt is not None:
        texts.append(json.dumps(receipt))
    if not texts:
        raise ValueError("static: give resources, resources_file, or receipt")

    rows, sources = [], []
    for text in texts:
        stripped = text.strip()
        if stripped.startswith("{"):
            try:
                d = json.loads(stripped)
            except ValueError:
                d = None
            if isinstance(d, dict):
                if d.get("schema_version") == "metal_xray.dispatch_profile.v1":
                    rows.extend(_metal_dispatch_rows(d))
                    sources.append("metal-xray dispatch-profile")
                elif "cost_estimate" in d or "air_profile" in d:
                    rows.append(_metal_analyze_row(d))
                    sources.append("metal-xray analyze")
                else:
                    raise ValueError("static: unrecognized JSON receipt")
                continue
        kernels = xray.cuda_resources(text)
        if kernels:
            for (name, arch), k in kernels.items():
                label = f"{name} [{arch}]" if arch else name
                # spill is measured when the dump actually reported a spill/local
                # counter: ptxas "bytes spill/lmem" lines, a cuobjdump LOCAL
                # field, or a parsed SASS section (sass_instrs > 0 means LDL/STL
                # were counted, zero included). A ptxas -v resource block always
                # carries the full register/spill/smem triple, so a block with
                # registers or compile_ms but no spill lines is a measured zero;
                # anything less is unmeasured, never assumed zero.
                ptxas_sourced = (k.get("registers") is not None
                                 or k.get("compile_ms") is not None)
                spill_reported = (
                    ptxas_sourced
                    or k.get("spill_stores") is not None
                    or k.get("spill_loads") is not None
                    or k.get("lmem") is not None
                    or k.get("sass_instrs", 0) > 0)
                rows.append({"name": label, "kind": "cuda",
                             "registers": k.get("registers"),
                             "smem": (k.get("smem") if k.get("smem") is not None
                                      else (0 if ptxas_sourced else None)),
                             "lmem": k.get("lmem"),
                             "spill_stores": k.get("spill_stores"),
                             "spill_loads": k.get("spill_loads"),
                             "local_ops": k.get("sass_local_ops"),
                             "stack": k.get("stack_frame"),
                             "spill_reported": spill_reported,
                             "smem_reported": k.get("smem") is not None or ptxas_sourced})
            sources.append("cuda ptxas/SASS")
            continue
        cu = _cuobjdump_rows(text)
        if cu:
            rows.extend(dict(r, kind="cuda",
                             spill_reported="local" in r,
                             smem_reported="smem" in r) for r in cu)
            sources.append("cuobjdump resource-usage")
            continue
        raise ValueError("static: no ptxas/SASS, cuobjdump resource table, "
                         "or metal-xray receipt found in resources")
    return rows, "+".join(sources)


def static_check(case, base):
    spec = case.get("static")
    if not isinstance(spec, dict):
        return {"ok": False, "detail": "no static section"}
    budget = case.get("smem_budget", DEFAULT_SMEM_BUDGET)
    try:
        rows, source = _resource_rows(spec, base)
    except (ValueError, OSError) as exc:
        return {"ok": False, "detail": str(exc)}
    violations, unmeasured = [], []
    for r in rows:
        name = r["name"]
        spill_bits = []
        if r.get("local"):
            spill_bits.append(f"LOCAL={r['local']}")
        spill_b = (r.get("spill_stores") or 0) + (r.get("spill_loads") or 0)
        if spill_b:
            spill_bits.append(f"spill stores+loads={spill_b} B")
        if r.get("lmem"):
            spill_bits.append(f"lmem={r['lmem']} B")
        if r.get("local_ops"):
            spill_bits.append(f"LDL/STL ops={r['local_ops']}")
        if r.get("alloca_bytes"):
            spill_bits.append(f"private alloca={r['alloca_bytes']} B")
        if spill_bits:
            violations.append(f"{name}: spill ({'; '.join(spill_bits)})")
        elif not r.get("spill_reported"):
            unmeasured.append(f"{name} spill")
        smem = r.get("smem") if r.get("smem") is not None else r.get("tg_bytes")
        if smem is not None and smem > budget:
            violations.append(f"{name}: smem/threadgroup {smem} B > budget {budget} B")
        elif smem is None or not r.get("smem_reported"):
            unmeasured.append(f"{name} smem")
    detail = f"{len(rows)} kernel(s) from {source}; budget {budget} B smem"
    if unmeasured:
        detail += f"; unmeasured: {', '.join(unmeasured)}"
        violations.extend(f"{u} unmeasured — cannot certify LOCAL:0/ceiling"
                          for u in unmeasured)
    return {"ok": not violations, "detail": detail,
            "violations": violations, "kernels": len(rows), "source": source,
            "smem_budget": budget}


# ---------------------------------------------------------------------------
# checks 2-5: numerical probes
# ---------------------------------------------------------------------------

def _ulp_sweep(cand, ref, where, bound):
    if cand["dtype"] != ref["dtype"]:
        raise ValueError(f"{where}: dtype mismatch {cand['dtype']} vs {ref['dtype']}")
    if cand["shape"] != ref["shape"]:
        raise ValueError(f"{where}: shape mismatch {cand['shape']} vs {ref['shape']}")
    max_ulp, argmax = _max_ulp(cand["data"], ref["data"], cand["dtype"])
    ok = max_ulp <= bound
    return {"ok": ok, "max_ulp": max_ulp if max_ulp != math.inf else "inf",
            "argmax": argmax, "elements": len(cand["data"]),
            "bound": bound,
            "detail": (f"max {max_ulp} ULP at flat index {argmax} "
                       f"(bound {bound})" if max_ulp != math.inf else
                       f"category mismatch (NaN/inf) at flat index {argmax}")}


def accuracy_check(case):
    spec = case.get("accuracy")
    if not isinstance(spec, dict):
        return {"ok": False, "detail": "no accuracy section"}
    try:
        cand = _tensor(spec.get("candidate"), "accuracy.candidate")
        ref = _tensor(spec.get("reference"), "accuracy.reference")
    except ValueError as exc:
        return {"ok": False, "detail": str(exc)}
    bound = case.get("tolerance_ulp", DEFAULT_TOLERANCE_ULP)
    try:
        out = _ulp_sweep(cand, ref, "accuracy", bound)
    except ValueError as exc:
        return {"ok": False, "detail": str(exc)}
    out["check"] = "accuracy"
    return out


def determinism_check(case):
    runs = case.get("determinism")
    if not isinstance(runs, list) or len(runs) < 2:
        return {"ok": False, "detail": "determinism needs >= 2 captured runs"}
    try:
        tensors = [_tensor(r, f"determinism[{i}]") for i, r in enumerate(runs)]
    except ValueError as exc:
        return {"ok": False, "detail": str(exc)}
    base = tensors[0]
    mismatched = []
    for i, t in enumerate(tensors[1:], 1):
        if t["dtype"] != base["dtype"] or t["shape"] != base["shape"]:
            mismatched.append(i)
            continue
        if any(not _same_bits(a, b, base["dtype"])
               for _, a_block, b_block in _different_blocks(base["data"], t["data"], base["dtype"])
               for a, b in zip(a_block, b_block)):
            mismatched.append(i)
    ok = not mismatched
    return {"ok": ok, "runs": len(tensors), "mismatched_runs": mismatched,
            "elements": len(base["data"]),
            "detail": (f"{len(tensors)} runs bitwise identical"
                       if ok else f"runs {mismatched} differ from run 0")}


def _center_logits(values):
    peak = max(values)
    return [v - peak for v in values]


def _log_softmax(values):
    # Adding the peak back to log Z can round away the entire normalization term.
    shifted = _center_logits(values)
    log_z = math.log(sum(math.exp(v) for v in shifted))
    return [v - log_z for v in shifted]


def _forward_kl(cand_row, ref_row, top_k):
    """D_KL(p_cand || p_ref) over the top_k reference-logit support."""
    k = min(top_k, len(ref_row))
    idx = sorted(range(len(ref_row)), key=lambda i: ref_row[i], reverse=True)[:k]
    log_pc = _log_softmax([cand_row[i] for i in idx])
    log_qr = _log_softmax([ref_row[i] for i in idx])
    kl = 0.0
    for log_p, log_q in zip(log_pc, log_qr):
        p = math.exp(log_p)
        if p != 0.0:
            kl += p * (log_p - log_q)
    return kl


def _logsumexp(values):
    m = max(values)
    return m if m == -math.inf else m + math.log(sum(math.exp(v - m) for v in values))


def _outside_kl(cand_row, ref_row, top_k):
    """Forward KL of how each side splits its probability between the top_k reference tokens and all others.

    _forward_kl scales both sides to 1 inside the top_k, so on its own it is 0 for a candidate that agrees there and
    puts nearly everything on another token. How the rest is spread among the other tokens counts in neither."""
    idx = sorted(range(len(ref_row)), key=lambda i: ref_row[i], reverse=True)
    if top_k >= len(idx):
        return 0.0
    # Each partition and its full-row normalizer must use the same shifted logits.
    cand_row, ref_row = _center_logits(cand_row), _center_logits(ref_row)
    total_c, total_r = _logsumexp(cand_row), _logsumexp(ref_row)
    kl = 0.0
    for part in (idx[:top_k], idx[top_k:]):
        log_p = _logsumexp([cand_row[i] for i in part]) - total_c
        log_q = _logsumexp([ref_row[i] for i in part]) - total_r
        p = math.exp(log_p)
        if p != 0.0:
            kl += p * (log_p - log_q)
    return kl


def kl_check(case):
    spec = case.get("kl")
    if not isinstance(spec, dict):
        return {"ok": False, "detail": "no kl section"}
    try:
        cand = _tensor(spec.get("candidate"), "kl.candidate")
        ref = _tensor(spec.get("reference"), "kl.reference")
    except ValueError as exc:
        return {"ok": False, "detail": str(exc)}
    if cand["shape"] != ref["shape"]:
        return {"ok": False, "detail": f"kl: shape mismatch {cand['shape']} vs {ref['shape']}"}
    k = spec.get("top_k", case.get("kl_top_k", DEFAULT_KL_TOP_K))
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        return {"ok": False, "detail": "kl.top_k must be a positive int"}
    bound = case.get("kl_max", DEFAULT_KL_MAX)
    cr, rr = _rows(cand), _rows(ref)
    kls = []
    for c_row, r_row in zip(cr, rr):
        if len(c_row) != len(r_row):
            return {"ok": False, "detail": "kl: ragged rows"}
        kls.append(_forward_kl(c_row, r_row, k) + _outside_kl(c_row, r_row, k))
    # max() keeps a NaN only when it comes first
    max_kl = math.nan if any(map(math.isnan, kls)) else max(kls, default=math.inf)
    mean_kl = sum(kls) / len(kls) if kls else math.inf
    ok = max_kl <= bound
    return {"ok": ok, "check": "kl", "top_k": k, "rows": len(kls),
            "max_kl": max_kl if math.isfinite(max_kl) else str(max_kl),
            "mean_kl": mean_kl if math.isfinite(mean_kl) else str(mean_kl),
            "bound": bound,
            "detail": (f"max forward-KL {max_kl:.6g} over top-{k} "
                       f"({len(kls)} rows, bound {bound})")}


def batch_check(case):
    spec = case.get("batch")
    if not isinstance(spec, dict):
        return {"ok": False, "detail": "no batch section"}
    try:
        single = _tensor(spec.get("single"), "batch.single")
        batched = _tensor(spec.get("batched"), "batch.batched")
    except ValueError as exc:
        return {"ok": False, "detail": str(exc)}
    row_i = spec.get("row", 0)
    if not isinstance(row_i, int) or isinstance(row_i, bool) or row_i < 0:
        return {"ok": False, "detail": "batch.row must be a non-negative int"}
    if len(batched["shape"]) < 2 or row_i >= batched["shape"][0]:
        return {"ok": False, "detail": "batch: row outside batched leading dim"}
    inner = 1
    for d in batched["shape"][1:]:
        inner *= d
    if single["dtype"] != batched["dtype"]:
        return {"ok": False, "detail": "batch: dtype mismatch"}
    if len(single["data"]) != inner:
        return {"ok": False,
                "detail": f"batch: single has {len(single['data'])} elements, "
                          f"batched row has {inner}"}
    if single["shape"] != batched["shape"][1:]:
        return {"ok": False,
                "detail": f"batch: shape mismatch {single['shape']} vs {batched['shape'][1:]}"}
    offset = row_i * inner
    cand_row = batched["data"][offset:offset + inner]
    bound = case.get("tolerance_ulp", DEFAULT_TOLERANCE_ULP)
    max_ulp, argmax = _max_ulp(single["data"], cand_row, single["dtype"])
    ok = max_ulp <= bound
    return {"ok": ok, "check": "batch", "row": row_i, "batch_size": batched["shape"][0],
            "max_ulp": max_ulp if max_ulp != math.inf else "inf", "argmax": argmax,
            "elements": inner, "bound": bound,
            "detail": (f"c=1 vs c={batched['shape'][0]} row {row_i}: "
                       f"max {max_ulp} ULP (bound {bound})"
                       if max_ulp != math.inf else
                       f"c=1 vs c={batched['shape'][0]} row {row_i}: category mismatch")}


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def _readable(t):
    """A checked copy of a tensor, or None. The check of its section says what is wrong with it."""
    try:
        return _tensor(t, "reference")
    except ValueError:
        return None


def null_calibration(case, base=None):
    """The gate run on synthesized null arms (candidate := reference).

    A producer's end-to-end self-check (Workbook #203): every comparative
    check evaluates identical arms, so the gate must report ``ok``. A FAIL
    here means the case file or harness is miscalibrated, not that a kernel
    regressed. ``static`` runs unchanged (it certifies the dump, not an arm
    difference) and ``determinism`` keeps its captured runs — it is already
    the null-arm check. Report schema ``coreglass/gate-null/v1``.
    """
    if not isinstance(case, dict):
        raise ValueError("gate case must be a JSON object")
    case = dict(case)
    synthesized = []
    for name in ("accuracy", "kl"):
        sec = case.get(name)
        reference = _readable(sec.get("reference")) if isinstance(sec, dict) else None
        if reference:
            case[name] = {**sec, "candidate": reference}
            synthesized.append(name)
    bsec = case.get("batch")
    batched = _readable(bsec.get("batched")) if isinstance(bsec, dict) else None
    if batched and isinstance(bsec.get("row", 0), int):
        row, shape, data = bsec.get("row", 0), batched["shape"], batched["data"]
        rowlen = len(data) // shape[0]
        if row * rowlen + rowlen <= len(data):
            bsec = dict(bsec)
            bsec["single"] = {"dtype": batched["dtype"], "shape": shape[1:],
                              "data": list(data[row * rowlen:(row + 1) * rowlen])}
            case["batch"] = bsec
            synthesized.append("batch")
    report = gate(case, base)
    report["schema"] = "coreglass/gate-null/v1"
    report["null_calibration"] = {"synthesized_arms": synthesized}
    return report


def null_calibration_run(path):
    case = json.loads(Path(path).read_text())
    return null_calibration(case, base=Path(path).resolve().parent)


def gate(case, base=None):
    """Run the gate over a parsed gate-case dict; `base` resolves resources_file."""
    if not isinstance(case, dict):
        raise ValueError("gate case must be a JSON object")
    schema = case.get("schema")
    if schema is not None and schema != CASE_SCHEMA:
        raise ValueError(f"gate case schema {schema!r}, expected {CASE_SCHEMA!r}")
    wanted = case.get("checks", CHECKS)
    if (not isinstance(wanted, (list, tuple)) or not wanted
            or any(c not in CHECKS for c in wanted)):
        raise ValueError(f"checks must be a non-empty subset of {CHECKS}")
    base = Path(base) if base else Path(".")
    runners = {"static": lambda: static_check(case, base),
               "accuracy": lambda: accuracy_check(case),
               "determinism": lambda: determinism_check(case),
               "kl": lambda: kl_check(case),
               "batch": lambda: batch_check(case)}
    checks = {name: runners[name]() for name in CHECKS if name in wanted}
    return {"schema": SCHEMA, "name": case.get("name") or "?",
            "ok": all(c["ok"] for c in checks.values()), "checks": checks}


def describe(report):
    null = report.get("null_calibration")
    title = "coreglass gate null-calibration" if null else "coreglass gate"
    lines = [f"{title}: {report['name']} — "
             + ("PASS" if report["ok"] else "FAIL")]
    if null:
        lines.append(f"  synthesized null arms: {', '.join(null['synthesized_arms']) or 'none'}")
    for name, c in report["checks"].items():
        mark = "ok " if c["ok"] else "FAIL"
        lines.append(f"  [{mark}] {name}: {c.get('detail', '')}")
        for v in c.get("violations", []):
            lines.append(f"        - {v}")
    return "\n".join(lines)


def run(path):
    case = json.loads(Path(path).read_text())
    return gate(case, base=Path(path).resolve().parent)
