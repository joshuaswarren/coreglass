"""Automated Vulkan decode bottleneck breakdown & Trace-vs-Physical-Bound report
comparing omarchy-mlx against SandRunes (llama.cpp Vulkan) and TensorFold (vulkan_tf).

Zero-compile, standard-library-only X-ray analysis: reads already-captured
traces, profiler streams, benchmark tables, and pipeline statistics from:

  - omarchy-mlx: `MLX_OMARCHY_GPU_PROFILE` NDJSON, `analysis-*.json` op-census,
    and `decode_steady.py` token-AB logs.
  - SandRunes: `SANDRUNE_PROF=1` / `GGML_VK_PERF_LOGGER=1` Vulkan timings,
    `GGML_VK_PIPELINE_STATS` compiler blocks, and `sandrune bench` /
    `llama-bench` markdown or JSON outputs.
  - TensorFold (`engines/vulkan_tf`): GPU-timestamped microbench logs (GEMV,
    GQA decode, Day0/CLI decode lines, `printOneIsa` pipeline stats),
    `server_parallel` / OpenAI usage JSON, and `vulkan-trace/1` / Chrome traces.

Every raw timing, count, or rate carries `prov: "measured"` (or `"replay"` /
`"demo"` when declared by the input). Every derived floor, bus utilization,
cross-engine delta, and modeled lever carries `prov: "modeled"` with its rule
stated. Missing inputs remain `None` / "not captured" and are recorded under
`evidence.unknowns` — never filled with plausible stand-ins.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from . import ggml_timings, matmul_rate, model_stats, pipeline_stats, roofline, token_ab, vulkan_stats

SCHEMA = "coreglass/vk-decode-xray-input/v1"
REPORT_SCHEMA = "coreglass/vk-decode-xray/v1"

ENGINES = ("omarchy-mlx", "sandrunes", "tensorfold")
_ENGINE_ALIASES = {
    "omarchy-mlx": "omarchy-mlx",
    "omarchy_mlx": "omarchy-mlx",
    "mlx": "omarchy-mlx",
    "mlx-vulkan": "omarchy-mlx",
    "mlx_vulkan": "omarchy-mlx",
    "sandrunes": "sandrunes",
    "sandrune": "sandrunes",
    "llama.cpp": "sandrunes",
    "llama-cpp": "sandrunes",
    "llamacpp": "sandrunes",
    "ggml-vulkan": "sandrunes",
    "ggml_vulkan": "sandrunes",
    "tensorfold": "tensorfold",
    "vulkan-tf": "tensorfold",
    "vulkan_tf": "tensorfold",
    "tf": "tensorfold",
    "tf-vulkan": "tensorfold",
}

STAGES = (
    "weight_gemv",
    "attention_sdpa",
    "recurrent_state",
    "norm_activation",
    "kv_cache_rope",
    "moe_routing",
    "sampling_head",
    "copy_layout",
    "other",
)

STAGE_LABELS = {
    "weight_gemv": "Weight GEMV / QMM",
    "attention_sdpa": "Attention / SDPA / GQA",
    "recurrent_state": "Recurrent / GDN / SSM",
    "norm_activation": "Norms & Activations",
    "kv_cache_rope": "KV Cache & RoPE",
    "moe_routing": "MoE Router / Top-K",
    "sampling_head": "Logits / ArgMax / Head",
    "copy_layout": "Copy / Pack / Layout",
    "other": "Other / Unclassified",
}

# Thresholds for physics anomalies and bottleneck diagnosis.
BELOW_BOUND_RATIO = 0.98
ABOVE_ROOF_RATIO = 1.02
HOST_BUBBLE_MIN_GPU_BUSY_PCT = 70.0
SUB_ROOF_DRAM_UTIL_PCT = 65.0
NON_GEMV_MIN_SHARE_PCT = 55.0
LAUNCH_TAX_SHARE_PCT = 20.0
UNTIMED_DISPATCH_ERR_PCT = 10.0

# Sustained DRAM bandwidth (bytes/s) and GPU core counts for Apple Silicon targets
# not yet represented in coreglass/profiles/*.json (replay receipts from Coreglass
# ledger and Sandrune G13S/G14C measurements). Peak FLOP/s and launch latency tau
# are omitted where not calibrated so compute/launch floors are never fabricated.
_APPLE_REPLAY_ROOFS = {
    "m1": {"name": "Apple M1", "vendor": "apple", "BW": 58e9, "gpu_cores": 8,
           "prov": "replay", "calibration": "Sustained UMA read proxy on M1 (68.25 GB/s spec)."},
    "m1-pro": {"name": "Apple M1 Pro", "vendor": "apple", "BW": 168.6e9, "gpu_cores": 16,
               "prov": "replay", "calibration": "Measured sustained UMA streaming read on G13S C0 (200 GB/s spec)."},
    "m1-max": {"name": "Apple M1 Max", "vendor": "apple", "BW": 340e9, "gpu_cores": 32,
               "prov": "replay", "calibration": "Sustained UMA read on M1 Max (400 GB/s spec)."},
    "m2": {"name": "Apple M2", "vendor": "apple", "BW": 85e9, "gpu_cores": 10,
           "prov": "replay", "calibration": "Sustained UMA read on M2 (100 GB/s spec)."},
    "m2-pro": {"name": "Apple M2 Pro", "vendor": "apple", "BW": 170e9, "gpu_cores": 19,
               "prov": "replay", "calibration": "Sustained UMA read on M2 Pro (200 GB/s spec)."},
    "m2-max": {"name": "Apple M2 Max", "vendor": "apple", "BW": 340e9, "gpu_cores": 38,
               "prov": "replay", "calibration": "Sustained UMA read on M2 Max G14C (400 GB/s spec)."},
    "m2-ultra": {"name": "Apple M2 Ultra", "vendor": "apple", "BW": 680e9, "gpu_cores": 76,
                 "prov": "replay", "calibration": "Sustained UMA read on M2 Ultra (800 GB/s spec)."},
    "m3": {"name": "Apple M3", "vendor": "apple", "BW": 85e9, "gpu_cores": 10,
           "prov": "replay", "calibration": "Sustained UMA read on M3 (100 GB/s spec)."},
    "m3-pro": {"name": "Apple M3 Pro", "vendor": "apple", "BW": 127.5e9, "gpu_cores": 18,
               "prov": "replay", "calibration": "Sustained UMA read on M3 Pro (150 GB/s spec)."},
    "m3-max": {"name": "Apple M3 Max", "vendor": "apple", "BW": 340e9, "gpu_cores": 40,
               "prov": "replay", "calibration": "Sustained UMA read on M3 Max (400 GB/s spec)."},
    "m4": {"name": "Apple M4", "vendor": "apple", "BW": 102e9, "gpu_cores": 10,
           "prov": "replay", "calibration": "Sustained UMA read on M4 (120 GB/s spec)."},
    "m4-pro": {"name": "Apple M4 Pro", "vendor": "apple", "BW": 232e9, "gpu_cores": 20,
               "prov": "replay", "calibration": "Sustained UMA read on M4 Pro (273 GB/s spec)."},
    "m4-max": {"name": "Apple M4 Max", "vendor": "apple", "BW": 464e9, "gpu_cores": 40,
               "prov": "replay", "calibration": "Sustained UMA read on M4 Max (546 GB/s spec)."},
}

_DEVICE_HINTS = (
    (re.compile(r"\bm5\s*max\b|\bg17c\b|\bg18c\b", re.I), "m5-max"),
    (re.compile(r"\bm4\s*max\b", re.I), "m4-max"),
    (re.compile(r"\bm4\s*pro\b", re.I), "m4-pro"),
    (re.compile(r"\bm4\b", re.I), "m4"),
    (re.compile(r"\bm3\s*max\b", re.I), "m3-max"),
    (re.compile(r"\bm3\s*pro\b", re.I), "m3-pro"),
    (re.compile(r"\bm3\b", re.I), "m3"),
    (re.compile(r"\bm2\s*ultra\b|\bg14d\b", re.I), "m2-ultra"),
    (re.compile(r"\bm2\s*max\b|\bg14c\b", re.I), "m2-max"),
    (re.compile(r"\bm2\s*pro\b|\bg14s\b", re.I), "m2-pro"),
    (re.compile(r"\bm2\b|\bg14g\b", re.I), "m2"),
    (re.compile(r"\bm1\s*ultra\b|\bg13d\b", re.I), "m1-ultra"),
    (re.compile(r"\bm1\s*max\b|\bg13c\b", re.I), "m1-max"),
    (re.compile(r"\bm1\s*pro\b|\bg13s\b", re.I), "m1-pro"),
    (re.compile(r"\bm1\b|\bg13g\b", re.I), "m1"),
    (re.compile(r"\brx\s*9070\b|\bgfx1201\b", re.I), "rx9070"),
    (re.compile(r"\brtx\s*3090\b", re.I), "rtx3090"),
    (re.compile(r"\barc\s*pro\s*b60\b|\bb60\b", re.I), "b60"),
    (re.compile(r"\bgb10\b|\bdgx\s*spark\b", re.I), "gb10"),
)

# Ordered canonical stage classification patterns across omarchy-mlx, SandRunes/ggml-vulkan,
# and TensorFold/vulkan_tf kernels. More specific patterns precede broader ones.
_STAGE_RULES = (
    ("sampling_head", re.compile(
        r"(?:^|[^a-z0-9])(argmax|argreduce|sample|topp|lm_head|vocab_tail|logits)|ArgMax|ArgReduce|BuildArgmax|tf_.*argmax|dspark_logits",
        re.I)),
    ("moe_routing", re.compile(
        r"(?:^|[^a-z0-9])(argsort|moe_route|route_gate|topk|router)|TopK|Router|MoeBucket|tf_.*route|tf_.*topk|tf_.*select|GatherQmm|MUL_MAT_ID",
        re.I)),
    ("recurrent_state", re.compile(
        r"(?:^|[^a-z0-9])(ssm_conv|ssm_scan|gated_delta|shortconv|mamba|conv1d|recur)|GatedDelta|ShortConv|SsmConv|tf_.*gdn|ConvNorm",
        re.I)),
    ("attention_sdpa", re.compile(
        r"(?:^|[^a-z0-9])(flash_attn|sdpa|attention|gqa|mqa|mla|paged_attn)|Sdpa|FlashAttn|GQA\s*Decode|tf_.*attn|nc_dsa|window_attention",
        re.I)),
    ("kv_cache_rope", re.compile(
        r"(?:^|[^a-z0-9])(rope|set_rows|kv_cache|kv_write|kv_quant|kv_dequant|k_cache|v_cache)|RoPE|Rope|KvCache|KvQuant|tf_.*rope",
        re.I)),
    ("weight_gemv", re.compile(
        r"(?:^|[^a-z0-9])(mul_mat_vec|mul_mat|gemv|gemm|matvec|matmul|qmm|qmv|linear|exl3|wmma|coopmat)|"
        r"QmmVec|Qmm|QuantizedMatmul|Affine.*GEMV|QK4.*GEMV|Q4.*GEMV|Exl3|tf_.*matmul|tf_.*gemv|tf_.*linear",
        re.I)),
    ("norm_activation", re.compile(
        r"(?:^|[^a-z0-9])(rms_norm|add_rms_norm|layer_norm|norm|swiglu|silu|gelu|relu|soft_max|softmax|unary|binary|add|mul|scale|clamp|sigmoid)|"
        r"RmsNorm|LayerNorm|SwiGlu|SiLU|GeLU|ResNorm|tf_.*norm|tf_.*act|tf_.*tail|AddNorm",
        re.I)),
    ("copy_layout", re.compile(
        r"(?:^|[^a-z0-9])(cpy|copy|cont|contiguous|transpose|permute|cast|fill|memset|quantize|dequantize|pack|unpack|concat|slice|get_rows|reshape|pad)|"
        r"Copy|Contiguous|Transpose|Quantize|Dequant|Pack|Cast|Fill|Memset",
        re.I)),
)

# Text patterns for SandRunes (llama-bench / sandrune bench) and TensorFold (vulkan_tf).
_SANDRUNE_HEADER = re.compile(
    r"---\s*(SANDRUNE\b[^-\n]*?)\s*\(([^)]+)\)\s*---", re.I)
_LLAMA_BENCH_ROW = re.compile(
    r"^\|\s*([^|]+?)\s*\|\s*([0-9.]+\s*[GMK]i?B)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*"
    r"(?:[^|]*\|\s*)*?(tg\d+|pp\d+)\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*(?:±\s*([0-9]+(?:\.[0-9]+)?))?\s*\|",
    re.I)
_LLAMA_BENCH_TG_SIMPLE = re.compile(
    r"\|\s*(tg(\d+))\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*(?:±\s*([0-9]+(?:\.[0-9]+)?))?\s*\|", re.I)
_SANDRUNE_TG_BW = re.compile(r"tg_bw~([0-9]+(?:\.[0-9]+)?)\s*GB/s", re.I)
_SANDRUNE_FILE_GIB = re.compile(r"file=([0-9]+(?:\.[0-9]+)?)\s*GiB", re.I)

_TF_CLI_LINE = re.compile(
    r"\[vulkan_tf\s*\|\s*TensorFold\]\s*(\d+)\s+tokens\s+in\s+([0-9]+(?:\.[0-9]+)?)s\s*"
    r"\(([0-9]+(?:\.[0-9]+)?)\s*tok/s\)(?:\s+on\s+(.+))?", re.I)
_TF_DAY0_LINE = re.compile(
    r"Day0\s+Prefill:\s*(\d+)\s+tok\s*\(([0-9]+(?:\.[0-9]+)?)\s*ms\)\s*\|\s*"
    r"Decode:\s*(\d+)\s+tok\s*\(([0-9]+(?:\.[0-9]+)?)\s*tok/s\)", re.I)
_TF_BENCH_LINE = re.compile(
    r"^\s*(?:\[[0-9a-zA-Z]+\]\s*)?([A-Za-z0-9_./ -]+?)\s*(?:\(([^)]+)\))?\s*:\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s*ms\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*GB/s\s*([A-Za-z0-9_-]*)",
    re.I)
_TF_DEVICE_LINE = re.compile(r"Vulkan\s+Device(?:\s*\[\d+\])?\s*[:=]\s*(.+)", re.I)
_AGX_SHADERDB_LINE = re.compile(
    r"^(CS|VS|FS)\s+shader:\s*(\d+)\s+instrs.*?(?:(\d+)\s+gprs).*?(?:(\d+):(\d+)\s+spills:fills)",
    re.I)

_WORKLOAD_KEYS = ("model", "quantization", "device", "context", "tokens")
_VALID_PROV = ("measured", "replay", "demo")


# ---------------------------------------------------------------------------
# Numeric & schema validation helpers (anti-NaN / anti-OverflowError)
# ---------------------------------------------------------------------------

def _finite(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _pos(v):
    f = _finite(v)
    return f if f is not None and f > 0 else None


def _nonneg(v):
    f = _finite(v)
    return f if f is not None and f >= 0 else None


def _int_pos(v):
    if type(v) is int and v > 0:
        if _finite(v) is not None:
            return v
    return None


def _int_nonneg(v):
    if type(v) is int and v >= 0:
        if _finite(v) is not None:
            return v
    return None


def _r(v, digits=3):
    f = _finite(v)
    return round(f, digits) if f is not None else None


def normalize_engine(name: str | None) -> str:
    if not isinstance(name, str) or not name.strip():
        return "unknown"
    key = name.strip().lower().replace(" ", "-")
    return _ENGINE_ALIASES.get(key, key)


def classify_stage(kernel_name: str) -> str:
    """Map a Vulkan kernel or GGML op name into one of the 9 canonical decode stages."""
    if not isinstance(kernel_name, str) or not kernel_name.strip():
        return "other"
    for stage, pattern in _STAGE_RULES:
        if pattern.search(kernel_name):
            return stage
    return "other"


def _union_intervals(intervals):
    if not intervals:
        return 0
    ordered = sorted(intervals)
    total = 0
    cur_s, cur_e = ordered[0]
    for s, e in ordered[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)


def _unwrap_ticks(ticks, valid_bits):
    if not ticks:
        return []
    if not valid_bits or valid_bits >= 64:
        return list(ticks)
    mod = 1 << valid_bits
    half = mod >> 1
    out = [ticks[0]]
    delta = 0
    for prev, cur in zip(ticks, ticks[1:]):
        diff = (cur - prev) % mod
        if diff > half:
            diff -= mod
        delta += diff
        out.append(ticks[0] + delta)
    return out


# ---------------------------------------------------------------------------
# Hardware roof & model active-bytes resolution
# ---------------------------------------------------------------------------

def resolve_hardware(gpu=None, *, device_hints=(), bw_gbs=None, peak_tflops=None,
                     tau_us=None, gpu_cores=None):
    """Resolve hardware physical ceilings from a Coreglass profile, built-in Apple Silicon
    replay table, device string hints, and/or explicit CLI overrides.

    Never fabricates missing ceilings: omitted F or tau_us stay None."""
    hw = {
        "name": None,
        "profile_key": None,
        "vendor": None,
        "bw_bytes_per_s": None,
        "bw_gbs": None,
        "peak_flops_per_s": None,
        "peak_tflops": None,
        "tau_us": None,
        "gpu_cores": None,
        "prov": None,
        "calibration": None,
        "sources": [],
    }
    chosen_key = gpu
    if chosen_key is None:
        for hint in device_hints:
            if not isinstance(hint, str) or not hint.strip():
                continue
            for pat, slug in _DEVICE_HINTS:
                if pat.search(hint):
                    chosen_key = slug
                    break
            if chosen_key:
                break

    if chosen_key is not None:
        key_str = str(chosen_key).strip()
        slug = key_str.lower().replace("_", "-").replace(" ", "-")
        loaded = None
        if key_str.endswith(".json") or slug in roofline.profiles() or slug.replace("-", "") in {
                p.replace("-", "") for p in roofline.profiles()}:
            loaded = roofline.load_profile(key_str)
            hw["profile_key"] = Path(key_str).stem if key_str.endswith(".json") else slug
        elif slug in _APPLE_REPLAY_ROOFS:
            loaded = dict(_APPLE_REPLAY_ROOFS[slug])
            hw["profile_key"] = slug
        else:
            # Check hint patterns against arbitrary strings like "Apple M2 Max"
            matched = next((s for pat, s in _DEVICE_HINTS if pat.search(key_str)), None)
            if matched and matched in roofline.profiles():
                loaded = roofline.load_profile(matched)
                hw["profile_key"] = matched
            elif matched and matched in _APPLE_REPLAY_ROOFS:
                loaded = dict(_APPLE_REPLAY_ROOFS[matched])
                hw["profile_key"] = matched
            else:
                known = sorted(set(roofline.profiles()) | set(_APPLE_REPLAY_ROOFS))
                raise ValueError(f"unknown GPU {chosen_key!r}; use {', '.join(known)} or a .json profile path")

        if loaded:
            hw["name"] = loaded.get("name") or loaded.get("device_name") or hw["profile_key"]
            hw["vendor"] = loaded.get("vendor")
            if (bw := _pos(loaded.get("BW"))) is not None:
                hw["bw_bytes_per_s"] = bw
                hw["bw_gbs"] = _r(bw / 1e9, 2)
            if (peak := _pos(loaded.get("F"))) is not None:
                hw["peak_flops_per_s"] = peak
                hw["peak_tflops"] = _r(peak / 1e12, 3)
            if (tau := _pos(loaded.get("tau_graph"))) is not None:
                hw["tau_us"] = _r(tau * 1e6, 3)
            if (cores := _int_pos(loaded.get("gpu_cores"))) is not None:
                hw["gpu_cores"] = cores
            hw["prov"] = loaded.get("prov") or "replay"
            hw["calibration"] = loaded.get("calibration")
            hw["sources"] = list(loaded.get("sources") or [])

    if hw["profile_key"] == "m5-max" and hw["gpu_cores"] is None:
        hw["gpu_cores"] = 40
    elif hw["profile_key"] == "m1-ultra" and hw["gpu_cores"] is None:
        hw["gpu_cores"] = 64

    if bw_gbs is not None:
        val = _pos(bw_gbs)
        if val is None:
            raise ValueError("bw_gbs must be a finite positive number")
        hw["bw_gbs"] = _r(val, 2)
        hw["bw_bytes_per_s"] = val * 1e9
        hw["name"] = hw["name"] or "custom"
        hw["prov"] = "measured"
    if peak_tflops is not None:
        val = _pos(peak_tflops)
        if val is None:
            raise ValueError("peak_tflops must be a finite positive number")
        hw["peak_tflops"] = _r(val, 3)
        hw["peak_flops_per_s"] = val * 1e12
        hw["name"] = hw["name"] or "custom"
        hw["prov"] = hw["prov"] or "measured"
    if tau_us is not None:
        val = _pos(tau_us)
        if val is None:
            raise ValueError("tau_us must be a finite positive number")
        hw["tau_us"] = _r(val, 3)
    if gpu_cores is not None:
        val = _int_pos(gpu_cores)
        if val is None:
            raise ValueError("gpu_cores must be a positive integer")
        hw["gpu_cores"] = val

    return hw


def resolve_model_traffic(model_path=None, *, context=None, active_bytes_gb=None,
                          active_bytes=None, decode_flops=None):
    """Resolve per-token decode byte traffic and FLOPs from a GGUF/safetensors header
    or explicit overrides. Returns dict with bytes, flops, source, prov, and notes."""
    out = {
        "active_bytes": None,
        "decode_flops": None,
        "model_name": None,
        "context": _int_pos(context),
        "bytes_source": None,
        "prov": None,
        "notes": [],
    }
    if model_path is not None:
        ctx = _int_pos(context) or roofline.DEFAULT_CONTEXT
        stats = model_stats.model_stats(Path(model_path))
        pt_bytes = float(stats["per_token_bytes"])
        pt_params = float(stats["per_token_params"])
        kv_read = float(model_stats.kv_read_bytes(stats, ctx))
        state = float((stats.get("recurrent") or {}).get("state_bytes") or 0)
        out["active_bytes"] = pt_bytes + kv_read + 2.0 * state
        out["decode_flops"] = 2.0 * pt_params + float(model_stats.attention_flops(stats, ctx))
        out["model_name"] = stats.get("model") or Path(model_path).name
        out["context"] = ctx
        out["bytes_source"] = f"model-header:{Path(model_path).name}@ctx{ctx}"
        out["prov"] = "modeled"
        out["notes"].append(
            f"per-token traffic from header: {pt_bytes / 1e9:.3f} GB active weights + "
            f"{kv_read / 1e6:.2f} MB KV read + {2 * state / 1e6:.2f} MB recurrent state")

    if active_bytes is not None:
        val = _pos(active_bytes)
        if val is None:
            raise ValueError("active_bytes must be a finite positive number")
        out["active_bytes"] = val
        out["bytes_source"] = "explicit-active-bytes"
        out["prov"] = "modeled"
    elif active_bytes_gb is not None:
        val = _pos(active_bytes_gb)
        if val is None:
            raise ValueError("active_bytes_gb must be a finite positive number")
        out["active_bytes"] = val * 1e9
        out["bytes_source"] = "explicit-active-bytes-gb"
        out["prov"] = "modeled"

    if decode_flops is not None:
        val = _pos(decode_flops)
        if val is None:
            raise ValueError("decode_flops must be a finite positive number")
        out["decode_flops"] = val

    return out


# ---------------------------------------------------------------------------
# Shader compiler statistics intake (for any engine arm)
# ---------------------------------------------------------------------------

def parse_compiler_stats(text: str) -> dict | None:
    """Parse Vulkan pipeline stats (GGML_VK_PIPELINE_STATS / Fossilize CSV), RADV/Xe
    shaderstats, AGX shaderdb lines, or TensorFold vulkan_tf printOneIsa blocks."""
    rows = []
    flags = []
    source = None

    ps = pipeline_stats.parse(text)
    if ps and ps.get("rows"):
        source = ps["source"]
        flags.extend(ps.get("flags") or [])
        for r in ps["rows"]:
            f = r.get("fields") if isinstance(r.get("fields"), dict) else r
            rows.append({
                "name": r.get("name") or r.get("stage") or "unknown",
                "isa": r.get("isa"),
                "gprs": f.get("gprs") or f.get("vgprs") or f.get("grf"),
                "spills": int(f.get("spills") or f.get("spilled_vgprs") or f.get("spilled_sgprs") or 0),
                "fills": int(f.get("fills") or 0),
                "scratch": int(f.get("scratch") or 0),
                "threads": f.get("threads") or f.get("max_waves"),
                "instrs": f.get("instrs"),
            })

    if not rows:
        vs = vulkan_stats.parse_shaderstats(text)
        if vs:
            source = "shaderstats"
            for r in vs:
                spilled = (int(r.get("spilled") or 0) + int(r.get("spilled_vgprs") or 0)
                           + int(r.get("spilled_sgprs") or 0))
                rows.append({
                    "name": r.get("stage") or "unknown",
                    "isa": r.get("isa") or ("amd" if r.get("vgprs") is not None else None),
                    "gprs": r.get("vgprs") or r.get("grf"),
                    "spills": spilled,
                    "fills": int(r.get("fills") or 0),
                    "scratch": int(r.get("scratch") or 0),
                    "threads": r.get("max_waves") or r.get("waves_per_cu"),
                    "instrs": r.get("instrs"),
                })

    if not rows:
        for idx, line in enumerate(text.splitlines()):
            m = _AGX_SHADERDB_LINE.match(line.strip())
            if m:
                source = "agx-shaderdb"
                rows.append({
                    "name": f"{m.group(1)}#{idx + 1}",
                    "isa": "agx",
                    "gprs": int(m.group(3)),
                    "spills": int(m.group(4)),
                    "fills": int(m.group(5)),
                    "scratch": 0,
                    "threads": None,
                    "instrs": int(m.group(2)),
                })

    if not rows:
        return None
    spilling = [r for r in rows if (r["spills"] or 0) > 0 or (r["scratch"] or 0) > 0]
    gprs_vals = [r["gprs"] for r in rows if _finite(r.get("gprs")) is not None]
    return {
        "source": source,
        "pipelines": len(rows),
        "spilling_pipelines": len(spilling),
        "total_spills": sum(int(r["spills"] or 0) for r in rows),
        "max_scratch_bytes": max((int(r["scratch"] or 0) for r in rows), default=0),
        "max_gprs": max(gprs_vals) if gprs_vals else None,
        "spilling_names": [r["name"] for r in spilling[:8]],
        "flags": flags,
    }


# ---------------------------------------------------------------------------
# Engine-specific arm parsers
# ---------------------------------------------------------------------------

def _empty_arm(engine, label, src, format_kind, prov="measured"):
    return {
        "engine": normalize_engine(engine),
        "label": label or normalize_engine(engine),
        "source": str(src),
        "format": format_kind,
        "prov": prov if prov in _VALID_PROV else "measured",
        "device": None,
        "workload": {},
        "tokens": None,
        "decode_tok_s": None,
        "wall_ms_per_tok": None,
        "wall_window_ms": None,
        "gpu_active_ms_per_tok": None,
        "gpu_window_ms": None,
        "gpu_sum_ms": None,
        "host_overhead_ms_per_tok": None,
        "host_breakdown_ms": {},
        "gpu_busy_pct": None,
        "dispatches": None,
        "dispatches_per_tok": None,
        "submissions": None,
        "submissions_per_tok": None,
        "barriers": None,
        "barriers_skipped": None,
        "dropped_dispatches": 0,
        "untimed_dispatches": 0,
        "timing_lost_ms": 0.0,
        "small_grid_gpu_share_pct": None,
        "measured_bw_gbs": None,
        "measured_bw_range_gbs": None,
        "measured_bw_basis": None,
        "observed_matrix_bytes": None,
        "stages": {},            # stage -> {"ms": window_or_per_tok_ms, "ms_per_tok": ..., "share_pct": ..., "calls": ...}
        "top_kernels": [],       # [{"name", "stage", "ms", "ms_per_tok", "share_pct", "calls"}]
        "unclassified_kernels": [],
        "compiler_stats": None,
        "caveats": [],
    }


def _finalize_stages(arm, stage_ms, stage_calls, kernel_ms, kernel_calls, *, tokens=None, per_token_input=False):
    total_ms = sum(v for v in stage_ms.values() if v > 0)
    stages_out = {}
    for stage in STAGES:
        ms = stage_ms.get(stage, 0.0)
        calls = stage_calls.get(stage, 0)
        if ms <= 0 and calls <= 0:
            continue
        ms_tok = ms if per_token_input else (ms / tokens if tokens else None)
        share = (100.0 * ms / total_ms) if total_ms > 0 else None
        stages_out[stage] = {
            "label": STAGE_LABELS[stage],
            "ms": _r(ms, 4),
            "ms_per_tok": _r(ms_tok, 4) if ms_tok is not None else None,
            "share_pct": _r(share, 2) if share is not None else None,
            "calls": int(calls),
        }
    arm["stages"] = stages_out

    top = []
    unclassified = []
    for kname, kms in sorted(kernel_ms.items(), key=lambda kv: (-kv[1], kv[0])):
        st = classify_stage(kname)
        if st == "other":
            unclassified.append(kname)
        if len(top) < 12:
            ms_tok = kms if per_token_input else (kms / tokens if tokens else None)
            top.append({
                "name": kname,
                "stage": st,
                "ms": _r(kms, 4),
                "ms_per_tok": _r(ms_tok, 4) if ms_tok is not None else None,
                "share_pct": _r(100.0 * kms / total_ms, 2) if total_ms > 0 else None,
                "calls": int(kernel_calls.get(kname, 0)),
            })
    arm["top_kernels"] = top
    arm["unclassified_kernels"] = unclassified[:16]


def _parse_mlx_gpu_profile(records, bad, src, label, tokens_override, gpu_cores=None, prov="measured"):
    arm = _empty_arm("omarchy-mlx", label, src, "mlx-gpu-profile", prov=prov)
    meta = next((r for r in records if r.get("k") == "meta"), {})
    names = next((r.get("names") for r in records if r.get("k") == "kn"), None) or []
    end = next((r for r in reversed(records) if r.get("k") == "end"), {})
    cal = next((r for r in records if r.get("k") == "cal"), {})

    arm["device"] = meta.get("device")
    if meta.get("device"):
        arm["workload"]["device"] = str(meta["device"])
    if meta.get("label"):
        arm["workload"]["profile_label"] = str(meta["label"])

    period_ns = _pos(meta.get("period_ns"))
    valid_bits = _int_nonneg(meta.get("valid_bits")) or 64

    host_wall_ns = None
    if _finite(end.get("t")) is not None and _finite(meta.get("host_t0")) is not None:
        diff = end["t"] - meta["host_t0"]
        if diff > 0:
            host_wall_ns = diff

    # Unwrap GPU timestamps per dispatch and handle Honeykrisp dt1 mode when t0 == t1.
    timed_recs = [r for r in records if r.get("k") == "d"
                  and _finite(r.get("t0")) is not None and _finite(r.get("t1")) is not None]
    tickless_recs = [r for r in records if r.get("k") == "d"
                     and not (_finite(r.get("t0")) is not None and _finite(r.get("t1")) is not None)]

    raw_ticks = []
    for r in timed_recs:
        raw_ticks.append(int(r["t0"]))
        raw_ticks.append(int(r["t1"]))
    unwrapped = _unwrap_ticks(raw_ticks, valid_bits) if raw_ticks else []

    gpu_intervals = []
    stage_ms = defaultdict(float)
    stage_calls = defaultdict(int)
    kernel_ms = defaultdict(float)
    kernel_calls = defaultdict(int)
    dispatches_for_bw = []
    small_grid_ms = 0.0
    gpu_sum_ns = 0.0
    prev_end_by_sub = {}
    prev_sub_end = None

    if period_ns and timed_recs:
        # Detect Honeykrisp single-timestamp mode where t0 == t1 across dispatches.
        equal_count = sum(1 for i in range(len(timed_recs))
                          if unwrapped[2 * i] == unwrapped[2 * i + 1])
        use_dt1 = equal_count > len(timed_recs) // 2 and len(timed_recs) > 1
        for i, r in enumerate(timed_recs):
            t0_u = unwrapped[2 * i]
            t1_u = unwrapped[2 * i + 1]
            sub_id = r.get("s")
            if use_dt1:
                prev_t1 = prev_end_by_sub.get(sub_id)
                dur_ticks = (t1_u - prev_t1) if (prev_t1 is not None and t1_u >= prev_t1) else max(0, t1_u - t0_u)
                start_ns = (prev_t1 if prev_t1 is not None else t0_u) * period_ns
                end_ns = t1_u * period_ns
            else:
                dur_ticks = max(0, t1_u - t0_u)
                start_ns = t0_u * period_ns
                end_ns = t1_u * period_ns
            dur_ns = dur_ticks * period_ns
            prev_end_by_sub[sub_id] = t1_u
            if end_ns > start_ns:
                gpu_intervals.append((start_ns, end_ns))
            kid = r.get("ki")
            if isinstance(r.get("kn"), str) and r["kn"].strip():
                kname = r["kn"].strip()
            elif type(kid) is int and 0 <= kid < len(names):
                kname = str(names[kid])
            else:
                kname = f"kernel_{kid}" if kid is not None else "unknown_kernel"

            dur_ms = dur_ns / 1e6
            gpu_sum_ns += dur_ns
            st = classify_stage(kname)
            stage_ms[st] += dur_ms
            stage_calls[st] += 1
            kernel_ms[kname] += dur_ms
            kernel_calls[kname] += 1

            groups = r.get("g")
            if gpu_cores and isinstance(groups, (list, tuple)) and groups:
                total_wg = 1
                for gdim in groups:
                    if type(gdim) is int and gdim > 0:
                        total_wg *= gdim
                if total_wg < gpu_cores:
                    small_grid_ms += dur_ms

            binds = r.get("b") or ()
            n_elem = r.get("n")
            if (isinstance(binds, list) and type(n_elem) is int and n_elem > 0
                    and isinstance(groups, list) and len(groups) >= 2 and dur_ns > 0):
                gap = None
                if sub_id is not None and prev_sub_end is not None and prev_sub_end != sub_id:
                    gap = 0
                dispatches_for_bw.append(matmul_rate.Dispatch(
                    kname, n_elem, tuple(groups[:2]), tuple(tuple(b) for b in binds if isinstance(b, list) and len(b) >= 3),
                    dur_ns, gap))
                prev_sub_end = sub_id

    for r in tickless_recs:
        kid = r.get("ki")
        kname = (r["kn"].strip() if isinstance(r.get("kn"), str) and r["kn"].strip()
                 else (str(names[kid]) if type(kid) is int and 0 <= kid < len(names) else "unknown_kernel"))
        st = classify_stage(kname)
        stage_calls[st] += 1
        kernel_calls[kname] += 1

    # Host costs: command buffer begin ("b"), submit ("s"), join wait ("j"), dispatch record ("d"["h"])
    host_costs = defaultdict(float)
    host_rec_ns = []
    sub_count = 0
    for r in records:
        k = r.get("k")
        if k == "s":
            sub_count += 1
            if (v := _nonneg(r.get("d"))) is not None:
                host_costs["submit_ms"] += v / 1e6
        elif k == "j":
            if (v := _nonneg(r.get("d"))) is not None:
                host_costs["join_wait_ms"] += v / 1e6
        elif k == "b":
            if (v := _nonneg(r.get("d"))) is not None:
                host_costs["cmdbuf_begin_ms"] += v / 1e6
        elif k == "d":
            if (v := _nonneg(r.get("h"))) is not None:
                host_rec_ns.append(v)

    if host_rec_ns:
        host_costs["dispatch_record_median_us"] = _r(statistics.median(host_rec_ns) / 1e3, 2)
    arm["host_breakdown_ms"] = {k: _r(v, 3) for k, v in host_costs.items()}

    gpu_active_ns = _union_intervals(gpu_intervals) if gpu_intervals else 0
    gpu_span_wall_ns = (max(e for _, e in gpu_intervals) - min(s for s, _ in gpu_intervals)) if gpu_intervals else 0
    wall_ns = host_wall_ns or gpu_span_wall_ns or None

    total_dispatches = _int_nonneg(end.get("dispatches"))
    if total_dispatches is None:
        total_dispatches = len(timed_recs) + len(tickless_recs)
    total_submissions = _int_nonneg(end.get("submissions"))
    if total_submissions is None and sub_count > 0:
        total_submissions = sub_count

    arm["dispatches"] = total_dispatches
    arm["submissions"] = total_submissions
    arm["barriers"] = _int_nonneg(end.get("barriers"))
    arm["barriers_skipped"] = _int_nonneg(end.get("barriers_skipped"))
    arm["dropped_dispatches"] = _int_nonneg(end.get("dropped")) or 0
    arm["untimed_dispatches"] = len(tickless_recs)

    if wall_ns:
        arm["wall_window_ms"] = _r(wall_ns / 1e6, 4)
    if gpu_active_ns > 0:
        arm["gpu_window_ms"] = _r(gpu_active_ns / 1e6, 4)
    if gpu_sum_ns > 0:
        arm["gpu_sum_ms"] = _r(gpu_sum_ns / 1e6, 4)
    if wall_ns and gpu_active_ns > 0:
        arm["gpu_busy_pct"] = _r(100.0 * gpu_active_ns / wall_ns, 2)
    if gpu_sum_ns > 0 and gpu_cores:
        arm["small_grid_gpu_share_pct"] = _r(100.0 * small_grid_ms / (gpu_sum_ns / 1e6), 2)

    # Decode matvec bandwidth from buffer sizes via matmul_rate.
    if dispatches_for_bw:
        bw_rows, _left = matmul_rate.decode(dispatches_for_bw)
        if bw_rows:
            tot_lo_b = sum(r["bytes"][0] for r in bw_rows)
            tot_hi_b = sum(r["bytes"][1] for r in bw_rows)
            tot_ns = sum(r["ns"] for r in bw_rows)
            if tot_ns > 0:
                lo_gbs = tot_lo_b / tot_ns
                hi_gbs = tot_hi_b / tot_ns
                arm["measured_bw_gbs"] = _r(lo_gbs, 2)
                arm["measured_bw_range_gbs"] = [_r(lo_gbs, 2), _r(hi_gbs, 2)]
                arm["measured_bw_basis"] = "mlx-qmmvec-buffer-bounds"
                arm["observed_matrix_bytes"] = int(tot_lo_b)

    tokens = _int_pos(tokens_override) or _int_pos(meta.get("tokens")) or _int_pos(end.get("tokens"))
    if tokens:
        arm["tokens"] = tokens
        arm["workload"]["tokens"] = tokens
        if wall_ns:
            ms_tok = (wall_ns / 1e6) / tokens
            arm["wall_ms_per_tok"] = _r(ms_tok, 4)
            arm["decode_tok_s"] = _r(1000.0 / ms_tok, 3)
        if gpu_active_ns > 0:
            arm["gpu_active_ms_per_tok"] = _r((gpu_active_ns / 1e6) / tokens, 4)
        if arm["wall_ms_per_tok"] is not None and arm["gpu_active_ms_per_tok"] is not None:
            arm["host_overhead_ms_per_tok"] = _r(arm["wall_ms_per_tok"] - arm["gpu_active_ms_per_tok"], 4)
        if total_dispatches is not None:
            arm["dispatches_per_tok"] = _r(total_dispatches / tokens, 2)
        if total_submissions is not None:
            arm["submissions_per_tok"] = _r(total_submissions / tokens, 2)
    else:
        arm["caveats"].append("token count not in GPU profile; supply --tokens or manifest workload.tokens for per-token metrics")

    if timed_recs:
        arm["caveats"].append("MLX_OMARCHY_GPU_PROFILE adds per-dispatch timestamps/barriers; wall time reflects profiled overhead")
    if cal and _pos(cal.get("floor_ns")):
        arm["host_breakdown_ms"]["cal_submit_floor_us"] = _r(cal["floor_ns"] / 1e3, 2)
    if bad:
        arm["caveats"].append(f"{bad} unreadable JSONL line(s) skipped")
    if not end:
        arm["caveats"].append("missing end record; trace may be truncated")

    _finalize_stages(arm, stage_ms, stage_calls, kernel_ms, kernel_calls, tokens=tokens)
    return arm


def _parse_omarchy_census(d, src, label, tokens_override, prov="measured"):
    arm = _empty_arm("omarchy-mlx", label, src, "omarchy-census", prov=prov)
    steady = d.get("steady") if isinstance(d.get("steady"), dict) else {}
    arm["device"] = d.get("device") or steady.get("device")
    if arm["device"]:
        arm["workload"]["device"] = str(arm["device"])
    if d.get("model"):
        arm["workload"]["model"] = str(d["model"])

    wall_tok = _pos(steady.get("wall_ms_per_tok") or steady.get("ms_per_tok") or steady.get("ms_per_token"))
    tok_s = _pos(steady.get("decode_tok_s") or steady.get("tok_s"))
    if wall_tok is None and tok_s is not None:
        wall_tok = 1000.0 / tok_s
    elif tok_s is None and wall_tok is not None:
        tok_s = 1000.0 / wall_tok

    gpu_tok = _pos(steady.get("gpu_ms_per_tok"))
    busy_frac = _pos(steady.get("gpu_busy_frac") or steady.get("gpu_busy"))
    if busy_frac is not None and busy_frac > 1.0:
        busy_frac = busy_frac / 100.0
    if gpu_tok is None and wall_tok is not None and busy_frac is not None:
        gpu_tok = wall_tok * busy_frac
    if busy_frac is None and gpu_tok is not None and wall_tok is not None:
        busy_frac = gpu_tok / wall_tok

    arm["wall_ms_per_tok"] = _r(wall_tok, 4)
    arm["decode_tok_s"] = _r(tok_s, 3)
    arm["gpu_active_ms_per_tok"] = _r(gpu_tok, 4)
    if wall_tok is not None and gpu_tok is not None:
        arm["host_overhead_ms_per_tok"] = _r(wall_tok - gpu_tok, 4)
    if busy_frac is not None:
        arm["gpu_busy_pct"] = _r(busy_frac * 100.0, 2)

    if (dp := _pos(steady.get("dispatches_per_tok"))) is not None:
        arm["dispatches_per_tok"] = _r(dp, 2)
    if (sp := _pos(steady.get("submissions_per_tok"))) is not None:
        arm["submissions_per_tok"] = _r(sp, 2)
    tokens = _int_pos(tokens_override) or _int_pos(steady.get("tokens") or d.get("tokens"))
    if tokens:
        arm["tokens"] = tokens
        arm["workload"]["tokens"] = tokens

    stage_ms = defaultdict(float)
    stage_calls = defaultdict(int)
    kernel_ms = defaultdict(float)
    kernel_calls = defaultdict(int)
    per_tok_kernels = False
    for row in d.get("top_kernels_by_gpu_ms") or []:
        if not isinstance(row, dict):
            continue
        kname = str(row.get("kernel") or row.get("name") or "").strip()
        if not kname:
            continue
        kms = _pos(row.get("gpu_ms_per_tok"))
        if kms is not None:
            per_tok_kernels = True
        else:
            kms = _pos(row.get("gpu_ms") or row.get("ms"))
        if kms is None:
            continue
        calls = _int_nonneg(row.get("calls") or row.get("dispatches")) or 0
        st = classify_stage(kname)
        stage_ms[st] += kms
        stage_calls[st] += calls
        kernel_ms[kname] += kms
        kernel_calls[kname] += calls

    _finalize_stages(arm, stage_ms, stage_calls, kernel_ms, kernel_calls,
                     tokens=tokens, per_token_input=per_tok_kernels)
    return arm


def _parse_decode_ab(text, src, label, tokens_override, prov="measured"):
    runs = token_ab.parse(text)
    if not runs:
        return None
    arm = _empty_arm("omarchy-mlx", label, src, "decode-steady-log", prov=prov)
    grouped = token_ab.arms(runs)
    # Pick the first group and arm A (or sole arm).
    first_group = next(iter(grouped.values()))
    arm_name, members = next(iter(first_group.items()))
    prompts = token_ab.prompts(members)
    if prompts:
        times = [ms for ms, _ in token_ab.times(members, prompts[0])]
        if times:
            best_ms = min(times)
            med_ms = statistics.median(times)
            arm["wall_ms_per_tok"] = _r(med_ms, 4)
            arm["decode_tok_s"] = _r(1000.0 / med_ms, 3)
            if len(times) > 1 and med_ms > best_ms * token_ab.SLOWED:
                arm["caveats"].append(f"decode_steady arm {arm_name}: median {med_ms:.3f} ms exceeds fastest {best_ms:.3f} ms")
    for run, letter in members:
        if letter in run.trace:
            disp, subs = run.trace[letter]
            arm["dispatches_per_tok"] = _r(disp, 2)
            if subs is not None:
                arm["submissions_per_tok"] = _r(subs, 2)
            break
    if tokens_override:
        arm["tokens"] = _int_pos(tokens_override)
    arm["caveats"].append("decode_steady log has wall ms/tok and dispatch counts only (no per-kernel GPU timestamps)")
    return arm


def _parse_sandrunes_text(text, src, label, tokens_override, prov="measured"):
    """Parse SandRunes / llama.cpp Vulkan outputs: SANDRUNE_PROF=1 / GGML_VK_PERF_LOGGER=1,
    optional GGML_VK_PIPELINE_STATS, and optional sandrune bench / llama-bench markdown tables."""
    timings = ggml_timings.parse(text)
    cstats = parse_compiler_stats(text)

    # Check for llama-bench / sandrune bench markdown rows.
    tg_rates = []
    tg_tokens = None
    bench_model = None
    bench_size_bytes = None
    sandrune_bw = None

    for line in text.splitlines():
        if m := _SANDRUNE_HEADER.search(line):
            meta_str = m.group(2)
            if bw_m := _SANDRUNE_TG_BW.search(meta_str):
                sandrune_bw = _pos(float(bw_m.group(1)))
            if sz_m := _SANDRUNE_FILE_GIB.search(meta_str):
                bench_size_bytes = float(sz_m.group(1)) * (1024.0 ** 3)
        if m := _LLAMA_BENCH_ROW.match(line.strip()):
            test_name = m.group(5).lower()
            if test_name.startswith("tg"):
                bench_model = bench_model or m.group(1).strip()
                tg_tokens = tg_tokens or int(test_name[2:])
                if (rate := _pos(float(m.group(6)))) is not None:
                    tg_rates.append(rate)
        elif m := _LLAMA_BENCH_TG_SIMPLE.search(line):
            tg_tokens = tg_tokens or int(m.group(2))
            if (rate := _pos(float(m.group(3)))) is not None:
                tg_rates.append(rate)

    if not timings and not tg_rates:
        return None

    arm = _empty_arm("sandrunes", label, src,
                     "sandrune-prof" if timings else "sandrune-bench", prov=prov)
    if bench_model:
        arm["workload"]["model"] = bench_model
    if cstats:
        arm["compiler_stats"] = cstats

    tokens = _int_pos(tokens_override) or tg_tokens
    if tokens:
        arm["tokens"] = tokens
        arm["workload"]["tokens"] = tokens

    if tg_rates:
        med_tps = statistics.median(tg_rates)
        arm["decode_tok_s"] = _r(med_tps, 3)
        arm["wall_ms_per_tok"] = _r(1000.0 / med_tps, 4)
        if sandrune_bw is not None:
            arm["measured_bw_gbs"] = _r(sandrune_bw, 2)
            arm["measured_bw_basis"] = "sandrune-bench-file-size"
        if bench_size_bytes is not None:
            arm["observed_matrix_bytes"] = int(bench_size_bytes)

    if timings:
        if timings.get("devices"):
            arm["device"] = timings["devices"][0]
            arm["workload"]["device"] = timings["devices"][0]
        reports = timings["reports"]
        ops = ggml_timings.merged(reports)
        lost_us = ggml_timings.lost(reports)
        if abs(lost_us) > 0:
            arm["timing_lost_ms"] = _r(abs(lost_us) / 1e3, 4)

        stage_ms = defaultdict(float)
        stage_calls = defaultdict(int)
        kernel_ms = defaultdict(float)
        kernel_calls = defaultdict(int)
        total_gpu_us = 0.0
        total_calls = 0
        matvec_bytes = 0.0
        matvec_us = 0.0
        concurrent_ops = 0

        for op in ops:
            ms = op.us / 1e3
            total_gpu_us += op.us
            total_calls += op.calls
            members = ggml_timings.members(op)
            if len(members) > 1:
                concurrent_ops += 1
            kind = ggml_timings.kind(op)
            st = classify_stage(op.name if len(members) == 1 else members[0])
            stage_ms[st] += ms
            stage_calls[st] += op.calls
            kernel_ms[kind] += ms
            kernel_calls[kind] += op.calls

            shape = ggml_timings.matmul(op)
            if shape is not None:
                mbytes = ggml_timings.matrix_bytes(shape)
                if mbytes is not None and op.us > 0:
                    matvec_bytes += mbytes * op.calls
                    matvec_us += op.us

        arm["gpu_window_ms"] = _r(total_gpu_us / 1e3, 4)
        arm["gpu_sum_ms"] = _r(total_gpu_us / 1e3, 4)
        arm["dispatches"] = total_calls
        if concurrent_ops:
            arm["caveats"].append(
                f"{concurrent_ops} concurrent fused GGML_VK_PERF_LOGGER_CONCURRENT timing line(s); "
                "stage assigned by leading op")

        if matvec_bytes > 0 and matvec_us > 0:
            # Per-call average matrix bytes gives achieved decode matvec bandwidth.
            matvec_gbs = matvec_bytes / (matvec_us * 1e3)
            arm["measured_bw_gbs"] = _r(matvec_gbs, 2)
            arm["measured_bw_basis"] = "ggml-vk-matvec-exact-bytes"
            if tokens:
                arm["observed_matrix_bytes"] = int(matvec_bytes / tokens)
            elif len(reports) > 0:
                arm["observed_matrix_bytes"] = int(matvec_bytes / max(1, len(reports)))

        if tokens:
            gpu_tok = (total_gpu_us / 1e3) / tokens
            arm["gpu_active_ms_per_tok"] = _r(gpu_tok, 4)
            arm["dispatches_per_tok"] = _r(total_calls / tokens, 2)
            if arm["wall_ms_per_tok"] is not None:
                arm["host_overhead_ms_per_tok"] = _r(arm["wall_ms_per_tok"] - gpu_tok, 4)
                arm["gpu_busy_pct"] = _r(100.0 * gpu_tok / arm["wall_ms_per_tok"], 2)
            else:
                arm["caveats"].append("GGML_VK_PERF_LOGGER records GPU op time only; add llama-bench tg rate for wall/host split")
        else:
            arm["caveats"].append("token count not captured; supply --tokens (or include llama-bench tg row) for per-token metrics")

        _finalize_stages(arm, stage_ms, stage_calls, kernel_ms, kernel_calls, tokens=tokens)
    else:
        arm["caveats"].append("sandrune bench table has end-to-end tg tok/s only (no per-op GPU timestamps)")

    return arm


def _parse_llama_bench_json(rows, src, label, tokens_override, prov="measured"):
    """Parse `llama-bench -o json` array of benchmark result objects."""
    tg_rows = [r for r in rows if isinstance(r, dict) and _int_pos(r.get("n_gen"))
               and (_int_nonneg(r.get("n_prompt")) in (None, 0)) and _pos(r.get("avg_ts"))]
    if not tg_rows:
        return None
    arm = _empty_arm("sandrunes", label, src, "llama-bench-json", prov=prov)
    first = tg_rows[0]
    if first.get("gpu_info"):
        arm["device"] = str(first["gpu_info"])
        arm["workload"]["device"] = arm["device"]
    if first.get("model_type"):
        arm["workload"]["model"] = str(first["model_type"])
    rates = [float(r["avg_ts"]) for r in tg_rows]
    med_tps = statistics.median(rates)
    arm["decode_tok_s"] = _r(med_tps, 3)
    arm["wall_ms_per_tok"] = _r(1000.0 / med_tps, 4)
    tokens = _int_pos(tokens_override) or _int_pos(first.get("n_gen"))
    if tokens:
        arm["tokens"] = tokens
        arm["workload"]["tokens"] = tokens
    if (msz := _pos(first.get("model_size"))) is not None:
        arm["observed_matrix_bytes"] = int(msz)
        arm["measured_bw_gbs"] = _r(med_tps * msz / 1e9, 2)
        arm["measured_bw_basis"] = "llama-bench-model-size"
    arm["caveats"].append("llama-bench JSON has end-to-end decode tok/s only (no per-op GPU timestamps)")
    return arm


def _parse_tensorfold_text(text, src, label, tokens_override, prov="measured"):
    """Parse TensorFold `engines/vulkan_tf` CLI output, Day0 bench lines, GPU-timestamped
    kernel microbenches (`bench_01..06.zig`), and optional `printOneIsa` pipeline stats."""
    cli_m = _TF_CLI_LINE.search(text)
    day0_m = _TF_DAY0_LINE.search(text)
    bench_rows = []
    device = None
    for line in text.splitlines():
        if dm := _TF_DEVICE_LINE.search(line):
            device = device or dm.group(1).strip()
        if bm := _TF_BENCH_LINE.match(line):
            name = bm.group(1).strip()
            dims = (bm.group(2) or "").strip()
            ms = _pos(float(bm.group(3)))
            gbs = _pos(float(bm.group(4)))
            unit_tag = (bm.group(5) or "").strip()
            if ms is not None and gbs is not None:
                bench_rows.append((name, dims, ms, gbs, unit_tag))

    if not cli_m and not day0_m and not bench_rows:
        return None

    arm = _empty_arm("tensorfold", label, src,
                     "vulkan-tf-bench" if bench_rows and not (cli_m or day0_m) else "vulkan-tf-decode",
                     prov=prov)
    cstats = parse_compiler_stats(text)
    if cstats:
        arm["compiler_stats"] = cstats

    if cli_m:
        tokens = _int_pos(tokens_override) or int(cli_m.group(1))
        dt_s = _pos(float(cli_m.group(2)))
        tps = _pos(float(cli_m.group(3)))
        if cli_m.group(4):
            device = cli_m.group(4).strip()
        arm["tokens"] = tokens
        arm["workload"]["tokens"] = tokens
        if tps is not None:
            arm["decode_tok_s"] = _r(tps, 3)
            arm["wall_ms_per_tok"] = _r(1000.0 / tps, 4)
        if dt_s is not None:
            arm["wall_window_ms"] = _r(dt_s * 1e3, 4)
    elif day0_m:
        tokens = _int_pos(tokens_override) or int(day0_m.group(3))
        tps = _pos(float(day0_m.group(4)))
        arm["tokens"] = tokens
        arm["workload"]["tokens"] = tokens
        if tps is not None:
            arm["decode_tok_s"] = _r(tps, 3)
            arm["wall_ms_per_tok"] = _r(1000.0 / tps, 4)
    elif tokens_override:
        arm["tokens"] = _int_pos(tokens_override)

    if device:
        arm["device"] = device
        arm["workload"]["device"] = device

    if bench_rows:
        stage_ms = defaultdict(float)
        stage_calls = defaultdict(int)
        kernel_ms = defaultdict(float)
        kernel_calls = defaultdict(int)
        gemv_bws = []
        for name, dims, ms, gbs, _tag in bench_rows:
            full_name = f"{name} ({dims})" if dims else name
            st = classify_stage(name)
            stage_ms[st] += ms
            stage_calls[st] += 1
            kernel_ms[full_name] += ms
            kernel_calls[full_name] += 1
            if st == "weight_gemv":
                gemv_bws.append(gbs)
        tot_ms = sum(stage_ms.values())
        arm["gpu_sum_ms"] = _r(tot_ms, 4)
        arm["gpu_window_ms"] = _r(tot_ms, 4)
        if arm["wall_ms_per_tok"] is None and not (cli_m or day0_m):
            arm["caveats"].append("vulkan_tf kernel microbench log: per-kernel GPU ms/GB/s without full-model decode tok/s")
        if gemv_bws:
            arm["measured_bw_gbs"] = _r(statistics.median(gemv_bws), 2)
            arm["measured_bw_basis"] = "vulkan-tf-gemv-timestamp-bw"
        _finalize_stages(arm, stage_ms, stage_calls, kernel_ms, kernel_calls,
                         tokens=None, per_token_input=True)
    else:
        arm["caveats"].append("vulkan_tf decode summary has end-to-end tok/s only (attach vulkan-trace/1 or bench log for stage split)")

    return arm


def _parse_tensorfold_json(d, src, label, tokens_override, prov="measured"):
    """Parse TensorFold server_parallel usage JSON or bench_long_decode JSON."""
    usage = d.get("usage") if isinstance(d.get("usage"), dict) else d
    decode_ms = _pos(usage.get("decode_ms"))
    tps = _pos(usage.get("tok_per_sec") or usage.get("decode_tok_s"))
    tokens = _int_pos(tokens_override) or _int_pos(usage.get("total_generated") or usage.get("generated_tokens") or usage.get("tokens"))
    if decode_ms is None and tps is None:
        return None
    if tps is None and decode_ms is not None and tokens:
        tps = tokens * 1000.0 / decode_ms
    arm = _empty_arm("tensorfold", label, src, "vulkan-tf-json", prov=prov)
    if d.get("device"):
        arm["device"] = str(d["device"])
        arm["workload"]["device"] = arm["device"]
    if d.get("model"):
        arm["workload"]["model"] = str(d["model"])
    if tokens:
        arm["tokens"] = tokens
        arm["workload"]["tokens"] = tokens
    if decode_ms is not None:
        arm["wall_window_ms"] = _r(decode_ms, 4)
    if tps is not None:
        arm["decode_tok_s"] = _r(tps, 3)
        arm["wall_ms_per_tok"] = _r(1000.0 / tps, 4)
    if isinstance(d.get("stages"), dict):
        stage_ms = defaultdict(float)
        stage_calls = defaultdict(int)
        for st_name, val in d["stages"].items():
            st = st_name if st_name in STAGES else classify_stage(st_name)
            ms = _pos(val.get("ms_per_tok") if isinstance(val, dict) else val)
            if ms is not None:
                stage_ms[st] += ms
                stage_calls[st] += int((val.get("calls") if isinstance(val, dict) else 0) or 0)
        if stage_ms:
            gpu_tok = sum(stage_ms.values())
            arm["gpu_active_ms_per_tok"] = _r(gpu_tok, 4)
            if arm["wall_ms_per_tok"] is not None:
                arm["host_overhead_ms_per_tok"] = _r(arm["wall_ms_per_tok"] - gpu_tok, 4)
                arm["gpu_busy_pct"] = _r(100.0 * gpu_tok / arm["wall_ms_per_tok"], 2)
            _finalize_stages(arm, stage_ms, stage_calls, {}, {}, per_token_input=True)
    return arm


def _sniff_engine_from_kernels(names):
    scores = {"omarchy-mlx": 0, "sandrunes": 0, "tensorfold": 0}
    for n in names:
        if re.search(r"QmmVec|GatedDelta|SdpaDecode|RmsNorm|omarchy", n):
            scores["omarchy-mlx"] += 1
        if re.search(r"MUL_MAT|FLASH_ATTN|RMS_NORM|ggml_|sandrune", n):
            scores["sandrunes"] += 1
        if re.search(r"tf_|vulkan_tf|qk4_|gqa_decode|dspark|nemochonk", n, re.I):
            scores["tensorfold"] += 1
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "unknown"


def _parse_vulkan_trace_json(d, src, engine_hint, label, tokens_override, prov="measured"):
    """Parse a `vulkan-trace/1` or Chrome traceEvents JSON into a decode arm."""
    is_chrome = isinstance(d.get("traceEvents"), list)
    spans = d.get("traceEvents") if is_chrome else d.get("spans")
    if not isinstance(spans, list):
        return None

    gpu_intervals = []
    all_intervals = []
    stage_ms = defaultdict(float)
    stage_calls = defaultdict(int)
    kernel_ms = defaultdict(float)
    kernel_calls = defaultdict(int)
    host_ms = 0.0
    dropped = _int_nonneg(d.get("dropped_spans")) or 0

    for row in spans:
        if not isinstance(row, dict):
            continue
        if is_chrome:
            if row.get("ph") != "X":
                continue
            ts = _nonneg(row.get("ts"))
            dur = _pos(row.get("dur"))
            if ts is None or dur is None:
                continue
            ts_ns, dur_ns = ts * 1e3, dur * 1e3
            name = str(row.get("name") or "unknown")
            cat = str(row.get("cat") or row.get("pid") or "").lower()
            track = "gpu" if ("gpu" in cat or "vk" in cat or "dispatch" in name.lower() or "kernel" in cat) else "host"
        else:
            ts_ns = _nonneg(row.get("ts_ns"))
            dur_ns = _pos(row.get("dur_ns"))
            if ts_ns is None or dur_ns is None:
                continue
            name = str(row.get("name") or "unknown")
            track = str(row.get("track") or "gpu").lower()

        all_intervals.append((ts_ns, ts_ns + dur_ns))
        if track == "gpu":
            gpu_intervals.append((ts_ns, ts_ns + dur_ns))
            ms = dur_ns / 1e6
            st = classify_stage(name)
            stage_ms[st] += ms
            stage_calls[st] += 1
            kernel_ms[name] += ms
            kernel_calls[name] += 1
        else:
            host_ms += dur_ns / 1e6

    if not gpu_intervals and not all_intervals:
        return None

    engine = normalize_engine(engine_hint or d.get("engine") or _sniff_engine_from_kernels(kernel_ms.keys()))
    arm = _empty_arm(engine, label, src, "chrome-trace" if is_chrome else "vulkan-trace", prov=prov)
    if d.get("device"):
        arm["device"] = str(d["device"])
        arm["workload"]["device"] = arm["device"]
    if isinstance(d.get("workload"), dict):
        arm["workload"].update({k: v for k, v in d["workload"].items() if v is not None})

    arm["dropped_dispatches"] = dropped
    arm["dispatches"] = sum(stage_calls.values())

    gpu_active_ns = _union_intervals(gpu_intervals) if gpu_intervals else 0
    gpu_sum_ms = sum(stage_ms.values())
    window_start = _nonneg(d.get("window_start_ns"))
    window_end = _nonneg(d.get("window_end_ns"))
    if window_start is not None and window_end is not None and window_end > window_start:
        wall_ns = window_end - window_start
    else:
        wall_ns = max(e for _, e in all_intervals) - min(s for s, _ in all_intervals)

    if wall_ns > 0:
        arm["wall_window_ms"] = _r(wall_ns / 1e6, 4)
    if gpu_active_ns > 0:
        arm["gpu_window_ms"] = _r(gpu_active_ns / 1e6, 4)
    if gpu_sum_ms > 0:
        arm["gpu_sum_ms"] = _r(gpu_sum_ms, 4)
    if wall_ns > 0 and gpu_active_ns > 0:
        arm["gpu_busy_pct"] = _r(100.0 * gpu_active_ns / wall_ns, 2)
    if host_ms > 0:
        arm["host_breakdown_ms"]["traced_host_ms"] = _r(host_ms, 3)

    tokens = _int_pos(tokens_override) or _int_pos(d.get("tokens") or arm["workload"].get("tokens"))
    if tokens:
        arm["tokens"] = tokens
        arm["workload"]["tokens"] = tokens
        if wall_ns > 0:
            ms_tok = (wall_ns / 1e6) / tokens
            arm["wall_ms_per_tok"] = _r(ms_tok, 4)
            arm["decode_tok_s"] = _r(1000.0 / ms_tok, 3)
        if gpu_active_ns > 0:
            arm["gpu_active_ms_per_tok"] = _r((gpu_active_ns / 1e6) / tokens, 4)
        if arm["wall_ms_per_tok"] is not None and arm["gpu_active_ms_per_tok"] is not None:
            arm["host_overhead_ms_per_tok"] = _r(arm["wall_ms_per_tok"] - arm["gpu_active_ms_per_tok"], 4)
        arm["dispatches_per_tok"] = _r(arm["dispatches"] / tokens, 2)
    else:
        arm["caveats"].append("token count not in trace; supply --tokens for per-token metrics")

    _finalize_stages(arm, stage_ms, stage_calls, kernel_ms, kernel_calls, tokens=tokens)
    return arm


def _req_pos(d, key, where):
    if key not in d or d[key] is None:
        return None
    val = _pos(d[key])
    if val is None:
        raise ValueError(f"{where}.{key}: expected a finite positive number")
    return val


def _req_int_pos(d, key, where):
    if key not in d or d[key] is None:
        return None
    val = _int_pos(d[key])
    if val is None:
        raise ValueError(f"{where}.{key}: expected a positive integer")
    return val


def _req_int_nonneg(d, key, where):
    if key not in d or d[key] is None:
        return None
    val = _int_nonneg(d[key])
    if val is None:
        raise ValueError(f"{where}.{key}: expected a non-negative integer")
    return val


def _parse_structured_arm(spec, base_dir: Path | None, tokens_override=None, gpu_cores=None):
    """Parse one arm dictionary from a `coreglass/vk-decode-xray-input/v1` manifest."""
    if not isinstance(spec, dict):
        raise ValueError("each arm must be a JSON object")
    engine = normalize_engine(spec.get("engine"))
    label = str(spec.get("label") or engine)
    prov = spec.get("prov") or "measured"
    if prov not in _VALID_PROV:
        raise ValueError(f"arm {label!r}: prov must be one of {_VALID_PROV}")
    where = f"arm[{label}]"
    arm_tokens = _req_int_pos(spec, "tokens", where) or _int_pos(tokens_override)

    # 1. File path reference or inline raw text/trace
    if "path" in spec and spec["path"] is not None:
        raw_p = Path(str(spec["path"]))
        path = raw_p if raw_p.is_absolute() or base_dir is None else (base_dir / raw_p)
        arm = parse_arm_file(path, engine=spec.get("engine"), label=label,
                             tokens=arm_tokens, gpu_cores=gpu_cores, prov=prov)
    elif isinstance(spec.get("content"), str):
        arm = parse_arm_text(spec["content"], src=f"inline:{label}", engine=spec.get("engine"),
                             label=label, tokens=arm_tokens, gpu_cores=gpu_cores, prov=prov)
    elif isinstance(spec.get("trace"), dict):
        trace = spec["trace"]
        arm = _parse_arm_json_obj(trace, src=f"inline:{label}", engine=spec.get("engine"),
                                  label=label, tokens=arm_tokens, prov=prov)
        if arm is None:
            raise ValueError(f"arm {label!r}: unrecognized inline trace JSON")
    else:
        # 2. Direct structured metrics arm
        arm = _empty_arm(engine, label, spec.get("source") or f"manifest:{label}", "structured-arm", prov=prov)
        if arm_tokens:
            arm["tokens"] = arm_tokens
            arm["workload"]["tokens"] = arm_tokens

    # Merge explicit structured overrides/supplements cleanly (validating finite numbers).
    if isinstance(spec.get("device"), str) and spec["device"].strip():
        arm["device"] = spec["device"].strip()
        arm["workload"]["device"] = arm["device"]
    if isinstance(spec.get("workload"), dict):
        for k, v in spec["workload"].items():
            if v is not None:
                arm["workload"][k] = v
    if isinstance(spec.get("source"), str) and spec["source"].strip():
        arm["source"] = spec["source"].strip()

    metrics = spec.get("metrics") if isinstance(spec.get("metrics"), dict) else spec
    if (tps := _req_pos(metrics, "decode_tok_s", where)) is not None:
        arm["decode_tok_s"] = _r(tps, 3)
        if arm["wall_ms_per_tok"] is None:
            arm["wall_ms_per_tok"] = _r(1000.0 / tps, 4)
    if (wms := _req_pos(metrics, "wall_ms_per_tok", where)) is not None:
        arm["wall_ms_per_tok"] = _r(wms, 4)
        if arm["decode_tok_s"] is None:
            arm["decode_tok_s"] = _r(1000.0 / wms, 3)
    if (gms := _req_pos(metrics, "gpu_active_ms_per_tok", where)) is not None:
        arm["gpu_active_ms_per_tok"] = _r(gms, 4)
    if arm["wall_ms_per_tok"] is not None and arm["gpu_active_ms_per_tok"] is not None:
        arm["host_overhead_ms_per_tok"] = _r(arm["wall_ms_per_tok"] - arm["gpu_active_ms_per_tok"], 4)
        arm["gpu_busy_pct"] = _r(100.0 * arm["gpu_active_ms_per_tok"] / arm["wall_ms_per_tok"], 2)
    elif (busy := _req_pos(metrics, "gpu_busy_pct", where)) is not None:
        arm["gpu_busy_pct"] = _r(busy, 2)
        if arm["wall_ms_per_tok"] is not None and arm["gpu_active_ms_per_tok"] is None:
            arm["gpu_active_ms_per_tok"] = _r(arm["wall_ms_per_tok"] * busy / 100.0, 4)
            arm["host_overhead_ms_per_tok"] = _r(arm["wall_ms_per_tok"] - arm["gpu_active_ms_per_tok"], 4)

    if (dp := _req_pos(metrics, "dispatches_per_tok", where)) is not None:
        arm["dispatches_per_tok"] = _r(dp, 2)
    if (sp := _req_pos(metrics, "submissions_per_tok", where)) is not None:
        arm["submissions_per_tok"] = _r(sp, 2)
    if (bw := _req_pos(metrics, "measured_bw_gbs", where)) is not None:
        arm["measured_bw_gbs"] = _r(bw, 2)
        arm["measured_bw_basis"] = str(metrics.get("measured_bw_basis") or "arm-reported")
    if (ab := _req_pos(metrics, "active_bytes", where)) is not None:
        arm["observed_matrix_bytes"] = int(ab)
    if (dropped := _req_int_nonneg(metrics, "dropped_dispatches", where)) is not None:
        arm["dropped_dispatches"] = dropped
    if (untimed := _req_int_nonneg(metrics, "untimed_dispatches", where)) is not None:
        arm["untimed_dispatches"] = untimed

    if isinstance(metrics.get("stages_ms_per_tok"), dict) and not arm["stages"]:
        stage_ms = defaultdict(float)
        stage_calls = defaultdict(int)
        for st_k, val in metrics["stages_ms_per_tok"].items():
            st = st_k if st_k in STAGES else classify_stage(st_k)
            ms = _pos(val)
            if ms is not None:
                stage_ms[st] += ms
        if isinstance(metrics.get("stage_calls"), dict):
            for st_k, cval in metrics["stage_calls"].items():
                st = st_k if st_k in STAGES else classify_stage(st_k)
                if (ci := _int_nonneg(cval)) is not None:
                    stage_calls[st] += ci
        if stage_ms:
            _finalize_stages(arm, stage_ms, stage_calls, {}, {}, per_token_input=True)

    if isinstance(metrics.get("kernels"), list) and not arm["top_kernels"]:
        stage_ms = defaultdict(float)
        stage_calls = defaultdict(int)
        kernel_ms = defaultdict(float)
        kernel_calls = defaultdict(int)
        for row in metrics["kernels"]:
            if not isinstance(row, dict):
                continue
            kname = str(row.get("name") or "").strip()
            ms = _pos(row.get("ms_per_tok") or row.get("ms"))
            if not kname or ms is None:
                continue
            calls = _int_nonneg(row.get("calls")) or 0
            st = classify_stage(kname)
            stage_ms[st] += ms
            stage_calls[st] += calls
            kernel_ms[kname] += ms
            kernel_calls[kname] += calls
        if kernel_ms:
            _finalize_stages(arm, stage_ms, stage_calls, kernel_ms, kernel_calls, per_token_input=True)

    # Companion pipeline stats file or inline text/dict.
    if spec.get("pipeline_stats_path"):
        ps_p = Path(str(spec["pipeline_stats_path"]))
        ps_path = ps_p if ps_p.is_absolute() or base_dir is None else (base_dir / ps_p)
        cstats = parse_compiler_stats(ps_path.read_text(encoding="utf-8", errors="replace"))
        if cstats:
            arm["compiler_stats"] = cstats
    elif isinstance(spec.get("pipeline_stats_text"), str):
        cstats = parse_compiler_stats(spec["pipeline_stats_text"])
        if cstats:
            arm["compiler_stats"] = cstats
    elif isinstance(spec.get("compiler_stats"), dict):
        cs = spec["compiler_stats"]
        arm["compiler_stats"] = {
            "source": str(cs.get("source") or "manifest"),
            "pipelines": _int_nonneg(cs.get("pipelines")) or 0,
            "spilling_pipelines": _int_nonneg(cs.get("spilling_pipelines")) or 0,
            "total_spills": _int_nonneg(cs.get("total_spills")) or 0,
            "max_scratch_bytes": _int_nonneg(cs.get("max_scratch_bytes")) or 0,
            "max_gprs": _int_nonneg(cs.get("max_gprs")),
            "spilling_names": list(cs.get("spilling_names") or []),
            "flags": list(cs.get("flags") or []),
        }

    # Verify the arm carries at least one measurable signal.
    if (arm["wall_ms_per_tok"] is None and arm["gpu_active_ms_per_tok"] is None
            and arm["gpu_window_ms"] is None and not arm["stages"]):
        raise ValueError(f"arm {label!r}: no usable decode timing or stage data found")

    if spec.get("role") in ("baseline", "reference"):
        arm["role"] = spec["role"]
    return arm


def _parse_arm_json_obj(d, *, src, engine=None, label=None, tokens=None, prov="measured"):
    if isinstance(d, list):
        if any(isinstance(e, dict) and "ph" in e for e in d):
            return _parse_vulkan_trace_json({"traceEvents": d}, src, engine, label, tokens, prov=prov)
        return _parse_llama_bench_json(d, src, label, tokens, prov=prov)
    if not isinstance(d, dict):
        return None
    if "steady" in d and "top_kernels_by_gpu_ms" in d:
        return _parse_omarchy_census(d, src, label, tokens, prov=prov)
    if d.get("schema") == "vulkan-trace/1" or isinstance(d.get("traceEvents"), list):
        return _parse_vulkan_trace_json(d, src, engine, label, tokens, prov=prov)
    if "usage" in d or "decode_ms" in d or "decode_tok_s" in d or "tok_per_sec" in d:
        arm = _parse_tensorfold_json(d, src, label, tokens, prov=prov)
        if arm and engine:
            arm["engine"] = normalize_engine(engine)
            arm["label"] = label or arm["engine"]
        return arm
    return None


def parse_arm_text(text: str, *, src="<inline>", engine=None, label=None,
                   tokens=None, gpu_cores=None, prov="measured") -> dict:
    """Auto-detect and parse raw text/JSON/NDJSON from omarchy-mlx, SandRunes, or TensorFold."""
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        nonfinite = []
        try:
            doc = json.loads(text, parse_constant=nonfinite.append)
        except json.JSONDecodeError:
            doc = None
        if doc is not None:
            arm = _parse_arm_json_obj(doc, src=src, engine=engine, label=label, tokens=tokens, prov=prov)
            if arm is not None:
                if nonfinite:
                    arm["caveats"].append(f"{len(nonfinite)} non-finite JSON value(s) treated as not captured")
                if engine:
                    arm["engine"] = normalize_engine(engine)
                    arm["label"] = label or arm["engine"]
                return arm
        else:
            # NDJSON (omarchy-mlx MLX_OMARCHY_GPU_PROFILE or llama-bench jsonl)
            records, bad = [], 0
            for raw in text.splitlines():
                s = raw.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s, parse_constant=lambda _c: None)
                except json.JSONDecodeError:
                    bad += 1
                    continue
                if isinstance(rec, dict):
                    records.append(rec)
                else:
                    bad += 1
            if records and records[0].get("k") == "meta" and ("period_ns" in records[0] or "valid_bits" in records[0]):
                return _parse_mlx_gpu_profile(records, bad, src, label, tokens, gpu_cores=gpu_cores, prov=prov)
            if records and any("avg_ts" in r and "n_gen" in r for r in records[:20]):
                arm = _parse_llama_bench_json(records, src, label, tokens, prov=prov)
                if arm:
                    if engine:
                        arm["engine"] = normalize_engine(engine)
                        arm["label"] = label or arm["engine"]
                    return arm

    # Text parsers: SandRunes (GGML_VK_PERF_LOGGER / llama-bench), TensorFold (vulkan_tf), omarchy-mlx (decode_steady)
    eng = normalize_engine(engine) if engine else None
    order = (
        [_parse_sandrunes_text, _parse_tensorfold_text, _parse_decode_ab]
        if eng != "tensorfold"
        else [_parse_tensorfold_text, _parse_sandrunes_text, _parse_decode_ab]
    )
    for fn in order:
        arm = fn(text, src, label, tokens, prov=prov)
        if arm is not None:
            if eng and eng != "unknown":
                arm["engine"] = eng
                arm["label"] = label or eng
            return arm

    raise ValueError(f"{src}: unrecognized Vulkan decode trace or benchmark format")


def parse_arm_file(path: Path, *, engine=None, label=None, tokens=None,
                   gpu_cores=None, prov="measured") -> dict:
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    return parse_arm_text(text, src=str(p), engine=engine, label=label,
                          tokens=tokens, gpu_cores=gpu_cores, prov=prov)


# ---------------------------------------------------------------------------
# Trace-vs-Physical-Bound evaluation & anomaly gate
# ---------------------------------------------------------------------------

def _evaluate_physical_bounds(arm, hw, model_traffic):
    """Compare one arm's measured decode trace against DRAM, compute, and launch physical floors."""
    findings = []
    unknowns = []

    bw_bps = hw.get("bw_bytes_per_s")
    bw_gbs = hw.get("bw_gbs")
    peak_flops = hw.get("peak_flops_per_s")
    tau_us = hw.get("tau_us")

    # Active bytes per token: prefer model header / explicit bytes, else arm-observed matrix bytes.
    active_bytes = model_traffic.get("active_bytes")
    bytes_source = model_traffic.get("bytes_source")
    if active_bytes is None and _pos(arm.get("observed_matrix_bytes")) is not None:
        active_bytes = float(arm["observed_matrix_bytes"])
        bytes_source = f"trace-observed:{arm.get('measured_bw_basis') or 'matrix-bytes'}"

    decode_flops = model_traffic.get("decode_flops")

    dram_floor_ms = None
    if active_bytes and bw_bps:
        dram_floor_ms = (active_bytes / bw_bps) * 1e3
    else:
        missing = []
        if not active_bytes:
            missing.append("active decode bytes (--model or --active-bytes-gb)")
        if not bw_bps:
            missing.append("hardware DRAM bandwidth roof (--gpu or --bw-gbs)")
        unknowns.append(f"{arm['label']}: DRAM byte floor not computed (missing {', '.join(missing)})")

    compute_floor_ms = None
    if decode_flops and peak_flops:
        compute_floor_ms = (decode_flops / peak_flops) * 1e3
    elif decode_flops is None or peak_flops is None:
        unknowns.append(f"{arm['label']}: compute floor not computed (missing model FLOPs or hardware peak FLOP/s)")

    launch_floor_ms = None
    if arm.get("dispatches_per_tok") is not None and tau_us is not None:
        launch_floor_ms = (arm["dispatches_per_tok"] * tau_us) / 1e3
    elif arm.get("dispatches_per_tok") is not None and tau_us is None:
        unknowns.append(f"{arm['label']}: launch floor not computed (missing per-dispatch tau_us calibration)")

    floors = {k: v for k, v in (
        ("memory", dram_floor_ms),
        ("compute", compute_floor_ms),
        ("launch", launch_floor_ms),
    ) if v is not None and v > 0}

    physical_floor_ms = max(floors.values()) if floors else None
    dominant_limit = None
    if physical_floor_ms is not None:
        top_keys = [k for k, v in floors.items() if math.isclose(v, physical_floor_ms, rel_tol=1e-9)]
        dominant_limit = top_keys[0] if len(top_keys) == 1 else "balanced"

    tps_ceiling = (1000.0 / physical_floor_ms) if physical_floor_ms else None

    wall_tok = arm.get("wall_ms_per_tok")
    gpu_tok = arm.get("gpu_active_ms_per_tok")

    trace_over_floor = (wall_tok / physical_floor_ms) if (wall_tok and physical_floor_ms) else None
    gpu_over_floor = (gpu_tok / physical_floor_ms) if (gpu_tok and physical_floor_ms) else None

    # Effective end-to-end DRAM bandwidth (active_bytes / wall_tok), or trace-measured matvec BW.
    effective_bw_gbs = None
    effective_bw_basis = None
    if active_bytes and wall_tok:
        effective_bw_gbs = (active_bytes / 1e9) / (wall_tok / 1e3)
        effective_bw_basis = f"e2e-wall({bytes_source})"
    elif arm.get("measured_bw_gbs") is not None:
        effective_bw_gbs = arm["measured_bw_gbs"]
        effective_bw_basis = arm.get("measured_bw_basis") or "trace-measured"

    dram_util_pct = (100.0 * effective_bw_gbs / bw_gbs) if (effective_bw_gbs and bw_gbs) else None
    gpu_bw_gbs = ((active_bytes / 1e9) / (gpu_tok / 1e3)) if (active_bytes and gpu_tok) else None
    gpu_dram_util_pct = (100.0 * gpu_bw_gbs / bw_gbs) if (gpu_bw_gbs and bw_gbs) else None

    # --- Physics sanity & bottleneck anomaly rules ---
    if trace_over_floor is not None and trace_over_floor < BELOW_BOUND_RATIO:
        findings.append({
            "code": "below-physical-bound",
            "severity": "error",
            "engine": arm["label"],
            "detail": (f"wall {wall_tok:.3f} ms/tok is {trace_over_floor:.2f}x of physical floor "
                       f"{physical_floor_ms:.3f} ms/tok ({dominant_limit}); check active bytes, "
                       "SLC/L2 cache residency, MoE active params, or token/timestamp scope"),
            "measured": _r(wall_tok, 4),
            "bound": _r(physical_floor_ms, 4),
        })
    elif gpu_over_floor is not None and gpu_over_floor < BELOW_BOUND_RATIO:
        findings.append({
            "code": "below-physical-bound",
            "severity": "error",
            "engine": arm["label"],
            "detail": (f"GPU active {gpu_tok:.3f} ms/tok is {gpu_over_floor:.2f}x of physical floor "
                       f"{physical_floor_ms:.3f} ms/tok ({dominant_limit}); check byte model or cache aliasing"),
            "measured": _r(gpu_tok, 4),
            "bound": _r(physical_floor_ms, 4),
        })
    elif effective_bw_gbs is not None and bw_gbs is not None and effective_bw_gbs > bw_gbs * ABOVE_ROOF_RATIO:
        findings.append({
            "code": "below-physical-bound",
            "severity": "error",
            "engine": arm["label"],
            "detail": (f"effective bandwidth {effective_bw_gbs:.1f} GB/s exceeds hardware DRAM roof "
                       f"{bw_gbs:.1f} GB/s ({effective_bw_gbs / bw_gbs * 100:.1f}%); check working-set "
                       "cache residency (SLC/L2) or active byte count"),
            "measured": _r(effective_bw_gbs, 2),
            "bound": _r(bw_gbs, 2),
        })

    # Timing integrity checks
    if arm.get("timing_lost_ms") and arm["timing_lost_ms"] > 0:
        findings.append({
            "code": "timing-integrity-gap",
            "severity": "error",
            "engine": arm["label"],
            "detail": f"Vulkan timing report lost {arm['timing_lost_ms']:.3f} ms between op rows and printed Total time",
            "measured": arm["timing_lost_ms"],
            "bound": 0.0,
        })
    if arm.get("dropped_dispatches") and arm["dropped_dispatches"] > 0:
        findings.append({
            "code": "timing-integrity-gap",
            "severity": "error",
            "engine": arm["label"],
            "detail": f"{arm['dropped_dispatches']} dispatch record(s) dropped; per-kernel totals undercount",
            "measured": arm["dropped_dispatches"],
            "bound": 0,
        })
    if arm.get("gpu_busy_pct") is not None and arm["gpu_busy_pct"] > 102.0:
        findings.append({
            "code": "timing-integrity-gap",
            "severity": "error",
            "engine": arm["label"],
            "detail": f"GPU active time ({arm['gpu_busy_pct']:.1f}%) exceeds wall window; timestamps are misaligned",
            "measured": arm["gpu_busy_pct"],
            "bound": 100.0,
        })
    if arm.get("dispatches") and arm.get("untimed_dispatches"):
        untimed_pct = 100.0 * arm["untimed_dispatches"] / arm["dispatches"]
        if untimed_pct >= UNTIMED_DISPATCH_ERR_PCT:
            findings.append({
                "code": "timing-integrity-gap",
                "severity": "error",
                "engine": arm["label"],
                "detail": f"{arm['untimed_dispatches']}/{arm['dispatches']} ({untimed_pct:.1f}%) dispatches had no GPU timestamps",
                "measured": _r(untimed_pct, 1),
                "bound": UNTIMED_DISPATCH_ERR_PCT,
            })

    # Compiler spill check
    cstats = arm.get("compiler_stats")
    if cstats and (cstats.get("spilling_pipelines", 0) > 0 or cstats.get("max_scratch_bytes", 0) > 0):
        names = ", ".join(cstats.get("spilling_names") or []) or "unnamed"
        findings.append({
            "code": "shader-spill",
            "severity": "error",
            "engine": arm["label"],
            "detail": (f"{cstats['spilling_pipelines']} pipeline(s) spill registers "
                       f"(total spills={cstats['total_spills']}, max scratch={cstats['max_scratch_bytes']} B): {names}"),
            "measured": cstats["total_spills"],
            "bound": 0,
        })

    # Bottleneck regime warnings
    if arm.get("gpu_busy_pct") is not None and arm["gpu_busy_pct"] < HOST_BUBBLE_MIN_GPU_BUSY_PCT:
        bubble_pct = 100.0 - arm["gpu_busy_pct"]
        findings.append({
            "code": "host-bubble-dominated",
            "severity": "warn",
            "engine": arm["label"],
            "detail": (f"GPU busy is only {arm['gpu_busy_pct']:.1f}% ({bubble_pct:.1f}% wall time spent in "
                       "host record/submit, queue waits, or inter-submission gaps)"),
            "measured": arm["gpu_busy_pct"],
            "bound": HOST_BUBBLE_MIN_GPU_BUSY_PCT,
        })

    if launch_floor_ms is not None:
        launch_share = (100.0 * launch_floor_ms / wall_tok) if wall_tok else None
        if (dram_floor_ms is not None and launch_floor_ms > dram_floor_ms) or (
                launch_share is not None and launch_share >= LAUNCH_TAX_SHARE_PCT):
            findings.append({
                "code": "launch-tax-dominated",
                "severity": "warn",
                "engine": arm["label"],
                "detail": (f"launch floor {launch_floor_ms:.3f} ms/tok ({arm['dispatches_per_tok']:.0f} dispatches × "
                           f"{tau_us:.1f} us) is material relative to decode latency"),
                "measured": _r(launch_floor_ms, 4),
                "bound": _r(dram_floor_ms, 4) if dram_floor_ms is not None else LAUNCH_TAX_SHARE_PCT,
            })

    if dram_util_pct is not None and dram_util_pct < SUB_ROOF_DRAM_UTIL_PCT:
        if arm.get("gpu_busy_pct") is None or arm["gpu_busy_pct"] >= HOST_BUBBLE_MIN_GPU_BUSY_PCT:
            findings.append({
                "code": "sub-roof-dram-bandwidth",
                "severity": "warn",
                "engine": arm["label"],
                "detail": (f"achieved DRAM utilization is {dram_util_pct:.1f}% ({effective_bw_gbs:.1f} / "
                           f"{bw_gbs:.1f} GB/s roof), leaving {100.0 - dram_util_pct:.1f}% bus headroom"),
                "measured": _r(dram_util_pct, 1),
                "bound": SUB_ROOF_DRAM_UTIL_PCT,
            })

    gemv_stage = (arm.get("stages") or {}).get("weight_gemv")
    if gemv_stage and gemv_stage.get("share_pct") is not None and gemv_stage["share_pct"] < NON_GEMV_MIN_SHARE_PCT:
        # Find the biggest non-GEMV stage
        non_gemv = [(st, info["share_pct"]) for st, info in arm["stages"].items()
                    if st != "weight_gemv" and info.get("share_pct") is not None]
        top_non = max(non_gemv, key=lambda kv: kv[1]) if non_gemv else None
        culprit = f" (led by {STAGE_LABELS.get(top_non[0], top_non[0])} at {top_non[1]:.1f}%)" if top_non else ""
        findings.append({
            "code": "non-gemv-tax",
            "severity": "warn",
            "engine": arm["label"],
            "detail": f"weight GEMV accounts for only {gemv_stage['share_pct']:.1f}% of GPU decode time{culprit}",
            "measured": gemv_stage["share_pct"],
            "bound": NON_GEMV_MIN_SHARE_PCT,
        })

    bounds = {
        "prov": "modeled",
        "active_bytes": int(active_bytes) if active_bytes is not None else None,
        "bytes_source": bytes_source,
        "decode_flops": decode_flops,
        "dram_floor_ms": _r(dram_floor_ms, 4),
        "compute_floor_ms": _r(compute_floor_ms, 4),
        "launch_floor_ms": _r(launch_floor_ms, 4),
        "physical_floor_ms": _r(physical_floor_ms, 4),
        "dominant_physical_limit": dominant_limit,
        "tps_physical_ceiling": _r(tps_ceiling, 2),
        "trace_over_physical_floor": _r(trace_over_floor, 3),
        "gpu_over_physical_floor": _r(gpu_over_floor, 3),
        "effective_bw_gbs": _r(effective_bw_gbs, 2),
        "effective_bw_basis": effective_bw_basis,
        "dram_bus_utilization_pct": _r(dram_util_pct, 1),
        "gpu_bw_gbs": _r(gpu_bw_gbs, 2),
        "gpu_dram_utilization_pct": _r(gpu_dram_util_pct, 1),
    }
    return bounds, findings, unknowns


# ---------------------------------------------------------------------------
# Cross-engine delta attribution & ranked tuning levers
# ---------------------------------------------------------------------------

def _compare_pair(base, ref, hw):
    """Compare baseline arm (typically omarchy-mlx) against reference arm (SandRunes / TensorFold)."""
    mismatches = []
    unrecorded = []
    bw_work, rw_work = base.get("workload") or {}, ref.get("workload") or {}
    for k in _WORKLOAD_KEYS:
        bv, rv = bw_work.get(k), rw_work.get(k)
        if bv is None or rv is None:
            unrecorded.append(k)
        elif str(bv).strip().lower() != str(rv).strip().lower():
            mismatches.append(f"{k}: {bv} vs {rv}")

    wall_delta_ms = None
    speedup = None
    if base.get("wall_ms_per_tok") and ref.get("wall_ms_per_tok"):
        wall_delta_ms = base["wall_ms_per_tok"] - ref["wall_ms_per_tok"]
        speedup = base["wall_ms_per_tok"] / ref["wall_ms_per_tok"]  # == ref_tok_s / base_tok_s

    gpu_delta_ms = None
    host_delta_ms = None
    if base.get("gpu_active_ms_per_tok") is not None and ref.get("gpu_active_ms_per_tok") is not None:
        gpu_delta_ms = base["gpu_active_ms_per_tok"] - ref["gpu_active_ms_per_tok"]
        if base.get("host_overhead_ms_per_tok") is not None and ref.get("host_overhead_ms_per_tok") is not None:
            host_delta_ms = base["host_overhead_ms_per_tok"] - ref["host_overhead_ms_per_tok"]

    # Stage-by-stage delta (positive = baseline spends more ms/token than reference)
    stage_deltas = []
    b_stages, r_stages = base.get("stages") or {}, ref.get("stages") or {}
    for stage in STAGES:
        bs, rs = b_stages.get(stage), r_stages.get(stage)
        if not bs and not rs:
            continue
        b_ms = bs.get("ms_per_tok") if bs else None
        r_ms = rs.get("ms_per_tok") if rs else None
        # If both arms have per-token stage breakdown, treat absent stage as 0.0 ms.
        both_have_per_tok = (
            any(v.get("ms_per_tok") is not None for v in b_stages.values())
            and any(v.get("ms_per_tok") is not None for v in r_stages.values())
        )
        if both_have_per_tok:
            b_val = b_ms if b_ms is not None else 0.0
            r_val = r_ms if r_ms is not None else 0.0
            delta = b_val - r_val
        else:
            b_val, r_val, delta = b_ms, r_ms, None

        share_of_gpu_delta = None
        if delta is not None and gpu_delta_ms is not None and abs(gpu_delta_ms) > 1e-6:
            share_of_gpu_delta = 100.0 * delta / gpu_delta_ms

        stage_deltas.append({
            "stage": stage,
            "label": STAGE_LABELS[stage],
            "baseline_ms_per_tok": _r(b_val, 4),
            "reference_ms_per_tok": _r(r_val, 4),
            "delta_ms_per_tok": _r(delta, 4),
            "baseline_share_pct": bs.get("share_pct") if bs else 0.0 if both_have_per_tok else None,
            "reference_share_pct": rs.get("share_pct") if rs else 0.0 if both_have_per_tok else None,
            "share_of_gpu_delta_pct": _r(share_of_gpu_delta, 1),
            "baseline_top_kernels": [k["name"] for k in base.get("top_kernels") or [] if k["stage"] == stage][:3],
            "reference_top_kernels": [k["name"] for k in ref.get("top_kernels") or [] if k["stage"] == stage][:3],
        })
    stage_deltas.sort(key=lambda r: -(abs(r["delta_ms_per_tok"]) if r["delta_ms_per_tok"] is not None else -1.0))

    dispatch_delta = None
    modeled_launch_delta_ms = None
    if base.get("dispatches_per_tok") is not None and ref.get("dispatches_per_tok") is not None:
        dispatch_delta = base["dispatches_per_tok"] - ref["dispatches_per_tok"]
        if hw.get("tau_us") is not None:
            modeled_launch_delta_ms = (dispatch_delta * hw["tau_us"]) / 1e3

    bw_delta = None
    b_bw = (base.get("physical_bounds") or {}).get("effective_bw_gbs")
    r_bw = (ref.get("physical_bounds") or {}).get("effective_bw_gbs")
    if b_bw is not None and r_bw is not None:
        bw_delta = b_bw - r_bw

    # Determine primary gap driver only from measured components.
    primary_driver = "undetermined"
    if wall_delta_ms is not None and abs(wall_delta_ms) > 1e-6:
        candidates = []
        if host_delta_ms is not None and (host_delta_ms * wall_delta_ms > 0):
            candidates.append(("host-or-sync-bubble", abs(host_delta_ms)))
        for sd in stage_deltas:
            d_ms = sd.get("delta_ms_per_tok")
            if d_ms is not None and (d_ms * wall_delta_ms > 0):
                candidates.append((sd["stage"], abs(d_ms)))
        if not candidates and gpu_delta_ms is not None and (gpu_delta_ms * wall_delta_ms > 0):
            candidates.append(("gpu-active-compute", abs(gpu_delta_ms)))
        if candidates:
            primary_driver = max(candidates, key=lambda kv: kv[1])[0]

    return {
        "prov": "modeled",
        "baseline": base["label"],
        "baseline_engine": base["engine"],
        "reference": ref["label"],
        "reference_engine": ref["engine"],
        "baseline_tok_s": base.get("decode_tok_s"),
        "reference_tok_s": ref.get("decode_tok_s"),
        "speedup_ref_over_base": _r(speedup, 3),
        "wall_delta_ms_per_tok": _r(wall_delta_ms, 4),
        "gpu_active_delta_ms_per_tok": _r(gpu_delta_ms, 4),
        "host_or_bubble_delta_ms_per_tok": _r(host_delta_ms, 4),
        "dispatch_delta_per_tok": _r(dispatch_delta, 2),
        "modeled_launch_delta_ms_per_tok": _r(modeled_launch_delta_ms, 4),
        "effective_bw_delta_gbs": _r(bw_delta, 2),
        "primary_gap_driver": primary_driver,
        "workload_parity": {
            "matched": not mismatches and not unrecorded,
            "mismatches": mismatches,
            "unrecorded": unrecorded,
        },
        "stage_deltas": stage_deltas,
    }


def _rank_levers(arms, comparisons, hw):
    """Build ranked, evidence-backed optimization levers across arms and cross-engine gaps."""
    levers = []
    bw_gbs = hw.get("bw_gbs")

    for arm in arms:
        pb = arm.get("physical_bounds") or {}
        wall = arm.get("wall_ms_per_tok")
        gpu = arm.get("gpu_active_ms_per_tok")
        floor_ms = pb.get("physical_floor_ms")

        # 1. Host / sync bubble lever
        if arm.get("gpu_busy_pct") is not None and arm["gpu_busy_pct"] < HOST_BUBBLE_MIN_GPU_BUSY_PCT and wall and gpu:
            # Target 85% GPU busy (leaving 15% host margin) rather than impossible 100%.
            target_wall = gpu / 0.85
            recoverable = max(0.0, wall - target_wall)
            if recoverable > 0:
                levers.append({
                    "engine": arm["label"],
                    "category": "host-or-sync-bubble",
                    "recoverable_ms_per_tok": _r(recoverable, 4),
                    "headroom_factor": _r(wall / target_wall, 2),
                    "projected_tok_s": _r(1000.0 / target_wall, 2),
                    "prov": "modeled",
                    "action": (f"Cut host/queue bubble ({100 - arm['gpu_busy_pct']:.1f}% idle): batch submissions, "
                               "eliminate redundant barriers/joins, or pipeline command buffer recording."),
                })

        # 2. DRAM bandwidth closure lever (modeled to 80% hardware roof)
        util = pb.get("dram_bus_utilization_pct")
        if util is not None and util < SUB_ROOF_DRAM_UTIL_PCT and bw_gbs and wall and floor_ms:
            target_ms = pb["dram_floor_ms"] / 0.80 if pb.get("dram_floor_ms") else None
            if target_ms and wall > target_ms:
                recoverable = wall - target_ms
                top_gemv = [k["name"] for k in arm.get("top_kernels") or [] if k["stage"] == "weight_gemv"][:2]
                k_hint = f" ({', '.join(top_gemv)})" if top_gemv else ""
                levers.append({
                    "engine": arm["label"],
                    "category": "dram-bandwidth",
                    "recoverable_ms_per_tok": _r(recoverable, 4),
                    "headroom_factor": _r(wall / target_ms, 2),
                    "projected_tok_s": _r(1000.0 / target_ms, 2),
                    "prov": "modeled",
                    "action": (f"Close DRAM bus gap ({util:.1f}% -> 80% of {bw_gbs:.0f} GB/s roof): vectorize 128-bit "
                               f"loads, widen subgroup/workgroup occupancy on hot GEMV kernels{k_hint}."),
                })

        # 3. Shader spill lever
        cs = arm.get("compiler_stats")
        if cs and cs.get("spilling_pipelines", 0) > 0:
            levers.append({
                "engine": arm["label"],
                "category": "shader-spill",
                "recoverable_ms_per_tok": None,
                "headroom_factor": None,
                "projected_tok_s": None,
                "prov": "measured",
                "action": (f"Eliminate register spills in {cs['spilling_pipelines']} pipeline(s) "
                           f"({', '.join(cs.get('spilling_names') or [])[:80]})."),
            })

    # 4. Cross-engine stage gap levers (where baseline loses to reference)
    for cmp in comparisons:
        for sd in cmp.get("stage_deltas") or []:
            delta = sd.get("delta_ms_per_tok")
            if delta is not None and delta > 0.05:
                b_top = ", ".join(sd.get("baseline_top_kernels") or [])
                r_top = ", ".join(sd.get("reference_top_kernels") or [])
                detail = f" ({b_top} vs {r_top})" if b_top and r_top else (f" ({b_top})" if b_top else "")
                levers.append({
                    "engine": cmp["baseline"],
                    "category": f"stage-gap:{sd['stage']}",
                    "recoverable_ms_per_tok": _r(delta, 4),
                    "headroom_factor": _r(
                        (cmp["baseline_tok_s"] and (1000.0 / (1000.0 / cmp["baseline_tok_s"] - delta)) / cmp["baseline_tok_s"])
                        if cmp.get("baseline_tok_s") and (1000.0 / cmp["baseline_tok_s"] > delta) else None, 2),
                    "projected_tok_s": _r(
                        1000.0 / (1000.0 / cmp["baseline_tok_s"] - delta)
                        if cmp.get("baseline_tok_s") and (1000.0 / cmp["baseline_tok_s"] > delta) else None, 2),
                    "prov": "modeled",
                    "action": (f"Match {cmp['reference']} on {sd['label']}: recover {delta:.3f} ms/tok{detail}."),
                })

    levers.sort(key=lambda l: (
        0 if l["recoverable_ms_per_tok"] is not None else 1,
        -(l["recoverable_ms_per_tok"] or 0.0),
        l["engine"],
        l["category"],
    ))
    return levers[:12]


# ---------------------------------------------------------------------------
# Public inspection entrypoint
# ---------------------------------------------------------------------------

def _split_engine_spec(raw: str):
    """Parse `ENGINE=PATH` or bare `PATH` into (engine_or_None, Path)."""
    if "=" in raw:
        head, _, tail = raw.partition("=")
        if head.strip() and tail.strip() and not Path(raw).exists():
            return head.strip(), Path(tail.strip())
    return None, Path(raw)


def inspect_manifest(path: Path, *, gpu=None, bw_gbs=None, peak_tflops=None, tau_us=None,
                     model_path=None, context=None, active_bytes_gb=None, tokens=None) -> dict:
    """Inspect a `coreglass/vk-decode-xray-input/v1` manifest JSON."""
    p = Path(path)
    nonfinite = []
    doc = json.loads(p.read_text(encoding="utf-8"), parse_constant=nonfinite.append)
    if not isinstance(doc, dict):
        raise ValueError(f"{p}: expected a JSON object")
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{p}: expected schema {SCHEMA!r}, got {doc.get('schema')!r}")
    if nonfinite:
        raise ValueError(f"{p}: manifest contains {len(nonfinite)} NaN/Infinity value(s)")

    hw_cfg = doc.get("hardware") if isinstance(doc.get("hardware"), dict) else {}
    wl_cfg = doc.get("workload") if isinstance(doc.get("workload"), dict) else {}

    raw_arms = []
    if isinstance(doc.get("arms"), list):
        raw_arms.extend(doc["arms"])
    else:
        if isinstance(doc.get("baseline"), dict):
            raw_arms.append({**doc["baseline"], "role": "baseline"})
        for ref in doc.get("references") or []:
            if isinstance(ref, dict):
                raw_arms.append({**ref, "role": "reference"})
    if not raw_arms:
        raise ValueError(f"{p}: manifest requires at least one arm under 'arms' or 'baseline'")

    if tokens is not None and _int_pos(tokens) is None:
        raise ValueError("tokens must be a positive integer")
    if context is not None and _int_pos(context) is None:
        raise ValueError("context must be a positive integer")
    resolved_gpu = gpu or hw_cfg.get("gpu")
    resolved_bw = bw_gbs if bw_gbs is not None else hw_cfg.get("bw_gbs")
    resolved_flops = peak_tflops if peak_tflops is not None else hw_cfg.get("peak_tflops")
    resolved_tau = tau_us if tau_us is not None else hw_cfg.get("tau_us")
    resolved_cores = hw_cfg.get("gpu_cores")
    resolved_tokens = _int_pos(tokens) or _req_int_pos(wl_cfg, "tokens", "workload")
    resolved_context = _int_pos(context) or _req_int_pos(wl_cfg, "context", "workload")

    # Pre-resolve hardware cores if known, so omarchy-mlx small-grid analysis can use it.
    pre_hw = resolve_hardware(
        resolved_gpu, bw_gbs=resolved_bw, peak_tflops=resolved_flops,
        tau_us=resolved_tau, gpu_cores=resolved_cores,
    ) if (resolved_gpu or resolved_bw or resolved_flops or resolved_cores) else None

    arms = []
    for idx, spec in enumerate(raw_arms):
        arm = _parse_structured_arm(
            spec, base_dir=p.parent, tokens_override=resolved_tokens,
            gpu_cores=(pre_hw or {}).get("gpu_cores"),
        )
        # Inherit shared manifest workload fields only when the arm did not declare its own.
        for k in ("model", "quantization", "context"):
            if k in wl_cfg and wl_cfg[k] is not None and k not in arm["workload"]:
                arm["workload"][k] = wl_cfg[k]
        arm["role"] = arm.get("role") or ("baseline" if idx == 0 else "reference")
        arms.append(arm)

    return analyze_arms(
        arms,
        gpu=resolved_gpu,
        bw_gbs=resolved_bw,
        peak_tflops=resolved_flops,
        tau_us=resolved_tau,
        gpu_cores=resolved_cores,
        model_path=model_path or wl_cfg.get("model_path"),
        context=resolved_context,
        active_bytes_gb=active_bytes_gb if active_bytes_gb is not None else wl_cfg.get("active_bytes_gb"),
        active_bytes=wl_cfg.get("active_bytes"),
        decode_flops=wl_cfg.get("decode_flops"),
    )


def inspect_inputs(inputs=(), *, baseline=None, references=(), gpu=None, bw_gbs=None,
                   peak_tflops=None, tau_us=None, model_path=None, context=None,
                   active_bytes_gb=None, tokens=None) -> dict:
    """Unified entrypoint for CLI and Python callers.

    Accepts either:
      - one `coreglass/vk-decode-xray-input/v1` manifest JSON (positional), OR
      - `--baseline ENGINE=PATH` + `--reference ENGINE=PATH` (repeatable), OR
      - positional `ENGINE=PATH` / `PATH` files (first is baseline, rest are references).
    """
    if tokens is not None and _int_pos(tokens) is None:
        raise ValueError("tokens must be a positive integer")
    if context is not None and _int_pos(context) is None:
        raise ValueError("context must be a positive integer")
    pos_list = list(inputs or ())
    ref_list = list(references or ())

    # Single manifest JSON path?
    if len(pos_list) == 1 and baseline is None and not ref_list:
        eng_hint, p = _split_engine_spec(str(pos_list[0]))
        if eng_hint is None and p.suffix.lower() == ".json":
            try:
                head = json.loads(p.read_text(encoding="utf-8"), parse_constant=lambda _c: None)
            except (OSError, json.JSONDecodeError):
                head = None
            if isinstance(head, dict) and head.get("schema") == SCHEMA:
                return inspect_manifest(
                    p, gpu=gpu, bw_gbs=bw_gbs, peak_tflops=peak_tflops, tau_us=tau_us,
                    model_path=model_path, context=context,
                    active_bytes_gb=active_bytes_gb, tokens=tokens,
                )

    specs = []
    if baseline is not None:
        eng, p = _split_engine_spec(str(baseline))
        specs.append(("baseline", eng, p))
    for item in pos_list:
        eng, p = _split_engine_spec(str(item))
        role = "baseline" if not specs else "reference"
        specs.append((role, eng, p))
    for item in ref_list:
        eng, p = _split_engine_spec(str(item))
        specs.append(("reference", eng, p))

    if not specs:
        raise ValueError("supply a manifest JSON, positional ENGINE=PATH files, or --baseline / --reference")

    pre_hw = resolve_hardware(gpu, bw_gbs=bw_gbs, peak_tflops=peak_tflops, tau_us=tau_us) if (
        gpu or bw_gbs or peak_tflops) else None

    arms = []
    for role, eng, p in specs:
        arm = parse_arm_file(p, engine=eng, tokens=tokens, gpu_cores=(pre_hw or {}).get("gpu_cores"))
        arm["role"] = role
        arms.append(arm)

    return analyze_arms(
        arms, gpu=gpu, bw_gbs=bw_gbs, peak_tflops=peak_tflops, tau_us=tau_us,
        model_path=model_path, context=context, active_bytes_gb=active_bytes_gb,
    )


def analyze_arms(arms: list[dict], *, gpu=None, bw_gbs=None, peak_tflops=None, tau_us=None,
                 gpu_cores=None, model_path=None, context=None, active_bytes_gb=None,
                 active_bytes=None, decode_flops=None) -> dict:
    """Run Trace-vs-Physical-Bound checks and cross-engine decode comparisons on parsed arms."""
    if not arms:
        raise ValueError("at least one engine arm is required")

    device_hints = [a["device"] for a in arms if a.get("device")]
    hw = resolve_hardware(gpu, device_hints=device_hints, bw_gbs=bw_gbs,
                          peak_tflops=peak_tflops, tau_us=tau_us, gpu_cores=gpu_cores)
    model_traffic = resolve_model_traffic(
        model_path=model_path, context=context, active_bytes_gb=active_bytes_gb,
        active_bytes=active_bytes, decode_flops=decode_flops,
    )

    findings = []
    unknowns = []
    limitations = []

    if hw["bw_bytes_per_s"] is None:
        unknowns.append("hardware DRAM bandwidth roof not captured; pass --gpu or --bw-gbs to enable physical-bound gating")

    # Ensure unique readable labels if two arms share the same engine name.
    seen_labels = defaultdict(int)
    for arm in arms:
        base_lbl = arm["label"]
        seen_labels[base_lbl] += 1
        if seen_labels[base_lbl] > 1:
            arm["label"] = f"{base_lbl}#{seen_labels[base_lbl]}"

    for arm in arms:
        bounds, arm_findings, arm_unknowns = _evaluate_physical_bounds(arm, hw, model_traffic)
        arm["physical_bounds"] = bounds
        findings.extend(arm_findings)
        unknowns.extend(arm_unknowns)
        for c in arm.get("caveats") or []:
            limitations.append(f"{arm['label']}: {c}")

    baselines = [a for a in arms if a.get("role") == "baseline"]
    baseline_arm = baselines[0] if baselines else arms[0]
    reference_arms = [a for a in arms if a is not baseline_arm]

    comparisons = []
    for ref in reference_arms:
        cmp = _compare_pair(baseline_arm, ref, hw)
        comparisons.append(cmp)
        if cmp["workload_parity"]["mismatches"]:
            findings.append({
                "code": "workload-mismatch",
                "severity": "warn",
                "engine": f"{baseline_arm['label']} vs {ref['label']}",
                "detail": "workload mismatch: " + "; ".join(cmp["workload_parity"]["mismatches"]),
                "measured": None,
                "bound": None,
            })
        elif cmp["workload_parity"]["unrecorded"]:
            limitations.append(
                f"{baseline_arm['label']} vs {ref['label']}: unrecorded workload fields "
                f"({', '.join(cmp['workload_parity']['unrecorded'])}) — matched workload not fully established")

    levers = _rank_levers(arms, comparisons, hw)
    errors = [f for f in findings if f["severity"] == "error"]
    warnings = [f for f in findings if f["severity"] == "warn"]

    observations = []
    for arm in arms:
        obs = f"{arm['label']} ({arm['engine']}, {arm['format']})"
        if arm.get("decode_tok_s") is not None:
            obs += f": {arm['decode_tok_s']:.2f} tok/s ({arm['wall_ms_per_tok']:.3f} ms/tok)"
        if arm.get("gpu_busy_pct") is not None:
            obs += f", GPU busy {arm['gpu_busy_pct']:.1f}%"
        observations.append(obs)

    inferences = []
    for arm in arms:
        pb = arm["physical_bounds"]
        if pb.get("physical_floor_ms") is not None:
            inferences.append(
                f"{arm['label']}: physical floor {pb['physical_floor_ms']:.3f} ms/tok "
                f"({pb['dominant_physical_limit']}-bound, ceiling {pb['tps_physical_ceiling']:.1f} tok/s)"
                + (f", trace/floor {pb['trace_over_physical_floor']:.2f}x"
                   if pb.get("trace_over_physical_floor") is not None else ""))

    # Keep report["ok"] aligned with Coreglass's receipt-gate convention:
    # ok is True only when there are zero findings (errors or warnings).
    report = {
        "schema": REPORT_SCHEMA,
        "prov": "modeled",
        "ok": len(findings) == 0,
        "summary": {
            "arms": len(arms),
            "baseline": baseline_arm["label"],
            "references": [r["label"] for r in reference_arms],
            "errors": len(errors),
            "warnings": len(warnings),
            "findings": len(findings),
            "hardware": hw.get("name") or "unspecified",
            "bw_gbs": hw.get("bw_gbs"),
        },
        "hardware": hw,
        "model_traffic": model_traffic,
        "arms": arms,
        "comparisons": comparisons,
        "levers": levers,
        "findings": findings,
        "evidence": {
            "observations": observations,
            "inferences": inferences,
            "unknowns": list(dict.fromkeys(unknowns)),
            "limitations": list(dict.fromkeys(limitations)),
        },
    }
    return report


# ---------------------------------------------------------------------------
# Terminal & Markdown renderers
# ---------------------------------------------------------------------------

def _fmt_opt(val, suffix="", digits=2):
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}{suffix}"


def describe(report: dict) -> str:
    """Concise terminal report of Vulkan decode bottlenecks and Trace-vs-Physical-Bound status."""
    s = report["summary"]
    hw = report["hardware"]
    lines = [
        f"vk-decode-xray ({s['hardware']}"
        + (f", {hw['bw_gbs']:.1f} GB/s DRAM roof" if hw.get("bw_gbs") else ", no DRAM roof")
        + f"): {s['arms']} arm(s), {s['errors']} error(s), {s['warnings']} warning(s)",
    ]

    for arm in report["arms"]:
        pb = arm["physical_bounds"]
        parts = [f"  [{arm['role']}] {arm['label']} ({arm['engine']}, {arm['format']})"]
        if arm.get("decode_tok_s") is not None:
            parts.append(f"{arm['decode_tok_s']:.2f} tok/s ({arm['wall_ms_per_tok']:.3f} ms/tok)")
        if arm.get("gpu_active_ms_per_tok") is not None:
            parts.append(f"GPU {arm['gpu_active_ms_per_tok']:.3f} ms/tok")
        if arm.get("gpu_busy_pct") is not None:
            parts.append(f"busy {arm['gpu_busy_pct']:.1f}%")
        if pb.get("effective_bw_gbs") is not None:
            util_s = f" ({pb['dram_bus_utilization_pct']:.1f}% roof)" if pb.get("dram_bus_utilization_pct") is not None else ""
            parts.append(f"BW {pb['effective_bw_gbs']:.1f} GB/s{util_s}")
        if pb.get("physical_floor_ms") is not None:
            ratio_s = f", trace/floor {pb['trace_over_physical_floor']:.2f}x" if pb.get("trace_over_physical_floor") is not None else ""
            parts.append(f"floor {pb['physical_floor_ms']:.3f} ms ({pb['dominant_physical_limit']}{ratio_s})")
        lines.append(" | ".join(parts))

    for cmp in report["comparisons"]:
        gap_s = (f"{cmp['wall_delta_ms_per_tok']:+.3f} ms/tok ({cmp['speedup_ref_over_base']:.2f}x)"
                 if cmp.get("wall_delta_ms_per_tok") is not None and cmp.get("speedup_ref_over_base") is not None
                 else "n/a")
        split = []
        if cmp.get("gpu_active_delta_ms_per_tok") is not None:
            split.append(f"GPU {cmp['gpu_active_delta_ms_per_tok']:+.3f} ms")
        if cmp.get("host_or_bubble_delta_ms_per_tok") is not None:
            split.append(f"host/bubble {cmp['host_or_bubble_delta_ms_per_tok']:+.3f} ms")
        if cmp.get("dispatch_delta_per_tok") is not None:
            split.append(f"dispatches {cmp['dispatch_delta_per_tok']:+.1f}/tok")
        split_s = (" | " + ", ".join(split)) if split else ""
        lines.append(
            f"  compare {cmp['baseline']} vs {cmp['reference']}: wall delta {gap_s}{split_s} "
            f"[primary: {cmp['primary_gap_driver']}]")
        for sd in (cmp.get("stage_deltas") or [])[:4]:
            if sd.get("delta_ms_per_tok") is not None:
                lines.append(
                    f"    stage {sd['label']}: {sd['baseline_ms_per_tok']:.3f} vs {sd['reference_ms_per_tok']:.3f} "
                    f"ms/tok ({sd['delta_ms_per_tok']:+.3f} ms)")

    if report["findings"]:
        lines.append("Findings:")
        for f in report["findings"]:
            lines.append(f"  [{f['severity'].upper()}] {f['engine']} · {f['code']}: {f['detail']}")

    if report["levers"]:
        lines.append("Top levers:")
        for lv in report["levers"][:5]:
            rec = f" (~{lv['recoverable_ms_per_tok']:.3f} ms/tok -> {lv['projected_tok_s']:.1f} tok/s)" if (
                lv.get("recoverable_ms_per_tok") is not None and lv.get("projected_tok_s") is not None) else ""
            lines.append(f"  - {lv['engine']} [{lv['category']}]{rec}: {lv['action']}")

    return "\n".join(lines)


def render_markdown(report: dict) -> str:
    """Shareable Markdown report for PR comments, lab notes, and LLM consumers."""
    hw = report["hardware"]
    s = report["summary"]
    lines = [
        "# Vulkan Decode X-Ray: Bottleneck Breakdown & Trace-vs-Physical-Bound",
        "",
        f"**Hardware:** {s['hardware']}"
        + (f" · DRAM roof `{hw['bw_gbs']:.1f} GB/s`" if hw.get("bw_gbs") else " · DRAM roof `not captured`")
        + (f" · Peak compute `{hw['peak_tflops']:.2f} TFLOP/s`" if hw.get("peak_tflops") else "")
        + (f" · Launch tau `{hw['tau_us']:.2f} us`" if hw.get("tau_us") else ""),
        f"**Status:** `{'CLEAN' if report['ok'] else 'FINDINGS'}` "
        f"({s['errors']} error(s), {s['warnings']} warning(s))",
        "",
        "## Trace vs Physical Bound",
        "",
        "| Role | Engine | Format | Decode tok/s | Wall ms/tok | GPU ms/tok | GPU busy % | Eff. BW (GB/s) | DRAM bus % | Physical floor ms | Trace / Floor | Limit |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm in report["arms"]:
        pb = arm["physical_bounds"]
        lines.append(
            f"| {arm['role']} | {arm['label']} (`{arm['engine']}`) | `{arm['format']}` "
            f"| {_fmt_opt(arm.get('decode_tok_s'), '', 2)} "
            f"| {_fmt_opt(arm.get('wall_ms_per_tok'), '', 3)} "
            f"| {_fmt_opt(arm.get('gpu_active_ms_per_tok'), '', 3)} "
            f"| {_fmt_opt(arm.get('gpu_busy_pct'), '%', 1)} "
            f"| {_fmt_opt(pb.get('effective_bw_gbs'), '', 1)} "
            f"| {_fmt_opt(pb.get('dram_bus_utilization_pct'), '%', 1)} "
            f"| {_fmt_opt(pb.get('physical_floor_ms'), '', 3)} "
            f"| {_fmt_opt(pb.get('trace_over_physical_floor'), 'x', 2)} "
            f"| {pb.get('dominant_physical_limit') or 'n/a'} |"
        )
    lines.append("")

    for cmp in report["comparisons"]:
        lines.append(f"## Bottleneck Delta: {cmp['baseline']} vs {cmp['reference']}")
        lines.append("")
        lines.append(
            f"- **Wall delta:** `{_fmt_opt(cmp.get('wall_delta_ms_per_tok'), ' ms/tok', 3)}` "
            f"(ref/base speedup `{_fmt_opt(cmp.get('speedup_ref_over_base'), 'x', 2)}`) · "
            f"**Primary driver:** `{cmp['primary_gap_driver']}`"
        )
        lines.append(
            f"- **GPU active delta:** `{_fmt_opt(cmp.get('gpu_active_delta_ms_per_tok'), ' ms/tok', 3)}` · "
            f"**Host / sync bubble delta:** `{_fmt_opt(cmp.get('host_or_bubble_delta_ms_per_tok'), ' ms/tok', 3)}` · "
            f"**Dispatch delta:** `{_fmt_opt(cmp.get('dispatch_delta_per_tok'), '/tok', 1)}`"
        )
        wp = cmp["workload_parity"]
        if not wp["matched"]:
            notes = wp["mismatches"] + ([f"unrecorded: {', '.join(wp['unrecorded'])}"] if wp["unrecorded"] else [])
            lines.append(f"- **Workload parity caution:** {'; '.join(notes)}")
        lines.append("")
        if cmp["stage_deltas"]:
            lines.append("| Stage | Baseline ms/tok | Reference ms/tok | Delta ms/tok | Base % | Ref % | Top baseline kernels |")
            lines.append("|---|---:|---:|---:|---:|---:|---|")
            for sd in cmp["stage_deltas"]:
                top_k = ", ".join(sd.get("baseline_top_kernels") or []) or "–"
                lines.append(
                    f"| {sd['label']} "
                    f"| {_fmt_opt(sd.get('baseline_ms_per_tok'), '', 3)} "
                    f"| {_fmt_opt(sd.get('reference_ms_per_tok'), '', 3)} "
                    f"| {_fmt_opt(sd.get('delta_ms_per_tok'), '', 3)} "
                    f"| {_fmt_opt(sd.get('baseline_share_pct'), '%', 1)} "
                    f"| {_fmt_opt(sd.get('reference_share_pct'), '%', 1)} "
                    f"| `{top_k}` |"
                )
            lines.append("")

    if report["findings"]:
        lines.append("## Physics & Bottleneck Findings")
        lines.append("")
        for f in report["findings"]:
            lines.append(f"- **[{f['severity'].upper()}] {f['engine']} · `{f['code']}`:** {f['detail']}")
        lines.append("")

    if report["levers"]:
        lines.append("## Ranked Tuning Levers")
        lines.append("")
        for i, lv in enumerate(report["levers"], 1):
            rec = (f" — recoverable `{lv['recoverable_ms_per_tok']:.3f} ms/tok` "
                   f"(modeled `{lv['projected_tok_s']:.1f} tok/s`)"
                   if lv.get("recoverable_ms_per_tok") is not None and lv.get("projected_tok_s") is not None
                   else "")
            lines.append(f"{i}. **{lv['engine']}** (`{lv['category']}`{rec}): {lv['action']}")
        lines.append("")

    ev = report["evidence"]
    if ev["unknowns"] or ev["limitations"]:
        lines.append("## Provenance & Evidence Envelope")
        lines.append("")
        for u in ev["unknowns"]:
            lines.append(f"- **Unknown:** {u}")
        for lim in ev["limitations"]:
            lines.append(f"- **Limitation:** {lim}")
        lines.append("")

    return "\n".join(lines)
