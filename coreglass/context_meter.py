"""`coreglass xray --context-meter MODEL`: do the weights plus a KV cache of N tokens fit in memory?

Weight bytes are read from the model file. KV bytes per token are modeled from its dimensions (coreglass/model_stats.py),
so the bar is modeled. A looped layer (GLM-5.4) stores its weights once, but every cycle has its own KV cache; the report
lists each bank. The memory the GPU holds right now is measured on macOS and printed beside the bar, never added
to it: a running server may already hold this very model.
"""

import ctypes
import math
import os
import subprocess

from . import model_stats, sampler

SCHEMA = "coreglass/context-meter/v1"
GIB = 2**30


def _ram():
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _metal_limit():
    """What macOS lets the GPU use, from the Metal device. None without one."""
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    except OSError:
        return None
    # without these types ctypes cuts pointers to 32 bits and the call crashes
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    device = metal.MTLCreateSystemDefaultDevice()
    if not device:
        return None
    send = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    return send(device, objc.sel_registerName(b"recommendedMaxWorkingSetSize")) or None


def local_memory():
    """(bytes a model can use on this machine, where that number comes from)."""
    if sampler.DARWIN:
        try:
            p = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True, timeout=5,
                               check=False)
            if (mb := int(p.stdout.strip() or 0)) > 0:
                return mb * 2**20, "iogpu.wired_limit_mb"
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        if limit := _metal_limit():
            return limit, "Metal recommendedMaxWorkingSetSize"
    return _ram(), "total RAM; the default macOS GPU limit is lower" if sampler.DARWIN else "total RAM"


def _largest_context(spare, per_token, windows):
    """Tokens whose KV cache fits in ``spare`` bytes, or None if all windows fit and no bank keeps growing."""
    if spare < 0:
        return 0
    # Past the largest window every bank is capped: the KV bytes stop growing, so a
    # spare that covers all banks at their full windows means the context is unbounded.
    # The loop below cannot express this (its per-token rate starts at the base and
    # only accumulates, so the None branch inside is unreachable) and used to report
    # a finite token cap derived from a growth rate the banks no longer have.
    if windows and spare >= sum(w["bytes_per_token"] * w["window"] for w in windows):
        return None
    for b in sorted(windows, key=lambda b: b["window"], reverse=True):
        extra = spare - sum(w["bytes_per_token"] * w["window"] for w in windows)
        if not per_token:
            if extra >= 0:
                return None
        elif (beyond := extra // per_token) >= b["window"]:
            return beyond
        # below this window the bank grows with the context like any other
        per_token += b["bytes_per_token"]
        windows = [w for w in windows if w is not b]
    return spare // per_token if per_token else None


def meter(path, context, memory_gb=None):
    # The bar is a share of the limit. Less than a byte is a limit of 0, and more than a float holds is no number.
    if memory_gb and not 1 <= memory_gb * GIB < math.inf:
        raise ValueError(f"--memory-gb {memory_gb:g}: expected a size from one byte up")
    stats = model_stats.model_stats(path)
    limit, limit_src = (int(memory_gb * GIB), "--memory-gb") if memory_gb else local_memory()
    weights, per_token = stats["weight_bytes"], stats["kv_bytes_per_token"]
    kv = model_stats.kv_bytes(stats, context) if per_token is not None else None
    windows = [b for b in stats.get("kv_banks") or [] if "window" in b]
    most = stats.get("max_positions")
    in_use = [g["vram_used_gb"] for g in sampler.darwin_gpus().values() if "vram_used_gb" in g]
    limits = [n for n in (most, _largest_context(limit - weights, per_token, windows) if kv is not None else None)
              if n is not None]
    fits = weights + (kv or 0) <= limit
    known = kv is not None and not stats["unmodeled"]  # a partial total can prove a miss, never a fit
    return {"schema": SCHEMA, "prov": "modeled", "model": stats["model"], "src": stats["file"], "context": context,
            "limit_bytes": limit, "limit_src": limit_src, "weight_bytes": weights, "kv_bytes_per_token": per_token,
            "kv_bytes": kv, "used_pct": round(100 * (weights + (kv or 0)) / limit, 1),
            "max_context": min(limits, default=None) if known else None,
            "max_positions": most,
            "ok": fits if known or not fits else None,
            "gpu_in_use_gib": sum(in_use) if in_use else None,
            "loop": stats.get("loop"),
            "kv_banks": [{**b, "bytes": b["bytes_per_token"] * min(context, b.get("window", context))}
                         for b in stats.get("kv_banks") or []],
            "kv_bytes_without_window": sum(b["bytes_per_token"] * context for b in stats["kv_banks"]) if windows else None,
            "assumptions": stats["assumptions"], "unmodeled": stats["unmodeled"]}


def _size(n):
    return f"{n / GIB:8.2f} GiB" if n >= GIB / 100 else f"{n / 2**20:8.2f} MiB"


def _loop_text(r):
    loop = r["loop"]
    first, last = loop["prelude"], loop["prelude"] + loop["layers"] - 1
    yield (f"  loop       {loop['stored_layers']} stored layers, {loop['layer_passes']} layer passes for each token: "
           f"layers {first}-{last} run {loop['cycles']} times on one copy of their weights")


def _bank_text(r):
    for b in r["kv_banks"]:
        window = f", last {b['window']} tokens only" if "window" in b else ""
        yield f"      {_size(b['bytes'])}  {b['bank']}, {b['layers']} layers{window}"
    if (r["kv_bytes_without_window"] or 0) > r["kv_bytes"]:
        yield (f"      {_size(r['kv_bytes_without_window'])}  in total if the runtime keeps every token"
               + (" of every cycle" if r.get("loop") else ""))


def text(r, width=48):
    def cells(n):
        return min(width, round(width * n / r["limit_bytes"]))

    weights = cells(r["weight_bytes"])
    kv = cells(r["weight_bytes"] + (r["kv_bytes"] or 0)) - weights
    state = {True: "fits", False: "OVER the limit", None: "or more: cannot tell"}[r["ok"]]
    rate = r["kv_bytes_per_token"]
    kv_note = ("modeled, bounded by the listed windows" if rate == 0 and r.get("kv_banks") else
               f"{rate / 1024:,.1f} KiB/token, modeled" if rate is not None else "")
    lines = [f"context meter: {r['model'] or r['src']} at {r['context']:,} tokens",
             f"[{'█' * weights}{'▒' * kv}{'·' * (width - weights - kv)}] {r['used_pct']}% {state}",
             f"  █ weights  {r['weight_bytes'] / GIB:8.2f} GiB",
             f"  ▒ KV cache {r['kv_bytes'] / GIB:8.2f} GiB  ({kv_note})"
             if r["kv_bytes"] is not None else "  ▒ KV cache not captured: the model file does not name its layer and head sizes",
             f"  limit      {r['limit_bytes'] / GIB:8.2f} GiB  ({r['limit_src']})"]
    if r["kv_bytes"] is not None and r.get("kv_banks"):
        lines[4:4] = _bank_text(r)
    if r.get("loop"):
        lines[3:3] = _loop_text(r)
    if r["gpu_in_use_gib"] is not None:
        lines.append(f"  in use now {r['gpu_in_use_gib']:8.2f} GiB  (measured, all GPU clients; not added to the bar)")
    if r["max_context"] is not None:
        reason = "the most this model takes" if r["max_context"] == r.get("max_positions") else \
            "before runtime buffers and other apps"
        lines.append(f"largest context that fits in memory: {r['max_context']:,} tokens ({reason})")
    if r.get("max_positions") and r["context"] > r["max_positions"]:
        lines.append(f"the model takes {r['max_positions']:,} tokens at most, fewer than --context")
    lines += [f"assumes: {a}" for a in r["assumptions"]]
    if r["unmodeled"]:
        lines.append(f"weights undercount: {len(r['unmodeled'])} tensors of unknown type" if not r.get("kv_banks") else
                     f"not certain: {'; '.join(r['unmodeled'])}")
    return "\n".join(lines)
