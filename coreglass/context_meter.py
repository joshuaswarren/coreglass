"""`coreglass xray --context-meter MODEL`: do the weights plus a KV cache of N tokens fit in memory?

Weight bytes are read from the model file. KV bytes per token are modeled from its dimensions (coreglass/model_stats.py),
so the bar is modeled. The memory the GPU holds right now is measured on macOS and printed beside the bar, never added
to it: a running server may already hold this very model.
"""

import ctypes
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


def meter(path, context, memory_gb=None):
    stats = model_stats.model_stats(path)
    limit, limit_src = (int(memory_gb * GIB), "--memory-gb") if memory_gb else local_memory()
    weights, per_token = stats["weight_bytes"], stats["kv_bytes_per_token"]
    kv = per_token * context if per_token else None
    in_use = [g["vram_used_gb"] for g in sampler.darwin_gpus().values() if "vram_used_gb" in g]
    fits = weights + (kv or 0) <= limit
    known = per_token and not stats["unmodeled"]  # a partial total can prove a miss, never a fit
    return {"schema": SCHEMA, "prov": "modeled", "model": stats["model"], "src": stats["file"], "context": context,
            "limit_bytes": limit, "limit_src": limit_src, "weight_bytes": weights, "kv_bytes_per_token": per_token,
            "kv_bytes": kv, "used_pct": round(100 * (weights + (kv or 0)) / limit, 1),
            "max_context": max(0, (limit - weights) // per_token) if known else None,
            "ok": fits if known or not fits else None,
            "gpu_in_use_gib": sum(in_use) if in_use else None,
            "assumptions": stats["assumptions"], "unmodeled": stats["unmodeled"]}


def text(r, width=48):
    def cells(n):
        return min(width, round(width * n / r["limit_bytes"]))

    weights = cells(r["weight_bytes"])
    kv = cells(r["weight_bytes"] + (r["kv_bytes"] or 0)) - weights
    state = {True: "fits", False: "OVER the limit", None: "or more: cannot tell"}[r["ok"]]
    lines = [f"context meter: {r['model'] or r['src']} at {r['context']:,} tokens",
             f"[{'█' * weights}{'▒' * kv}{'·' * (width - weights - kv)}] {r['used_pct']}% {state}",
             f"  █ weights  {r['weight_bytes'] / GIB:8.2f} GiB",
             f"  ▒ KV cache {r['kv_bytes'] / GIB:8.2f} GiB  ({r['kv_bytes_per_token'] / 1024:,.1f} KiB/token, modeled)"
             if r["kv_bytes"] else "  ▒ KV cache not captured: the model file does not name its layer and head sizes",
             f"  limit      {r['limit_bytes'] / GIB:8.2f} GiB  ({r['limit_src']})"]
    if r["gpu_in_use_gib"] is not None:
        lines.append(f"  in use now {r['gpu_in_use_gib']:8.2f} GiB  (measured, all GPU clients; not added to the bar)")
    if r["max_context"] is not None:
        lines.append(f"largest context that fits in memory: {r['max_context']:,} tokens (before runtime buffers and other apps)")
    lines += [f"assumes: {a}" for a in r["assumptions"]]
    if r["unmodeled"]:
        lines.append(f"weights undercount: {len(r['unmodeled'])} tensors of unknown type")
    return "\n".join(lines)
