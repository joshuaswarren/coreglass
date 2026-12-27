#!/usr/bin/env python3
"""ABBA benchmark: indexed per-gpu timelines vs the retired all-samples scan.

A = `LegacyBlock` — the pre-index `GpuBlock`: every `gpu.sample`/`gpu.summary`
call filtered `self.samples` (every sample row of the capture) to find one
gpu's rows in a window. B = the shipped block, which keeps a per-gpu
(times, readings) timeline and bisects it.

The corpus is a long campaign capture — tens of thousands of samples across
several GPUs and engine counters, the shape `coreglass run`/`live` write over
hours. The workload is the analysis session the block exists for: windowed
`gpu.summary` sweeps plus point `gpu.sample` lookups, issued through the real
JSON-RPC `handle` path. Rounds run A B B A so cache warmth and clock drift
land on both sides evenly. Every round asserts identical replies — a win that
answers different rows is not a win.

Usage: tools/bench_gpu_rpc_index.py [samples = 60000] [queries = 256] [rounds = 4]
"""
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import gpu_rpc


class LegacyBlock(gpu_rpc.GpuBlock):
    """The pre-index GpuBlock: `_of` and the gpu.sample row lookup verbatim."""

    def _of(self, gpu, start=-math.inf, end=math.inf):
        if gpu not in self.gpus:
            raise gpu_rpc.RpcError(gpu_rpc.INVALID_PARAMS,
                                   f"gpu: no {gpu!r} in this capture; gpu.list names the ones it has")
        rows = [(t, gpus[gpu]) for t, gpus in self.samples if start <= t <= end and gpu in gpus]
        if not rows:
            raise gpu_rpc.RpcError(gpu_rpc.INVALID_PARAMS, f"{gpu} has no sample in that time range")
        return rows

    def _call(self, method, args):
        if method == "block.inspect":
            return {"contract": gpu_rpc.CONTRACT, "read_only": True,
                    "methods": [{"name": name, **spec} for name, spec in gpu_rpc.METHODS.items()]}
        if method == "gpu.list":
            return {"gpus": [{**g, "readings": [k for k in gpu_rpc.UNITS if k in g["readings"]]}
                             for g in self.gpus.values()]}
        gpu = args["gpu"]
        if method == "gpu.sample":
            t, readings = self._of(gpu, end=args.get("t", math.inf))[-1]
            return {"gpu": gpu, "t": t, "readings": {
                k: {"value": readings[k], "unit": unit, "prov": "measured"} if k in readings else
                {"value": None, "unit": unit, "prov": None, "note": "not captured"}
                for k, unit in gpu_rpc.UNITS.items()}}
        rows = self._of(gpu, args.get("start", -math.inf), args.get("end", math.inf))
        out = {}
        for key, unit in gpu_rpc.UNITS.items():
            values = [readings[key] for _, readings in rows if key in readings]
            out[key] = {"n": len(values), "mean": statistics.fmean(values), "min": min(values),
                        "max": max(values), "unit": unit, "prov": "measured"} if values else {
                "n": 0, "mean": None, "min": None, "max": None, "unit": unit, "prov": None,
                "note": "not captured"}
        return {"gpu": gpu, "samples": len(rows), "readings": out}


def _gen_capture(rng, samples):
    """One long capture: two GPUs plus an AGX engine, ~5 samples/s for hours."""
    lines = [json.dumps({"meta": {"host": "bench", "kernel": "bench"}})]
    for i in range(samples):
        row = {"t": i * 0.2, "cpu": [rng.random() for _ in range(8)],
               "gpu": {"gpu0": {"driver": "agx", "busy_pct": rng.random() * 100,
                                "power_w": 5 + 20 * rng.random(), "temp_c": 40 + 25 * rng.random()},
                       "gpu1": {"driver": "agx", "busy_pct": rng.random() * 100,
                                "vram_used_gb": 4 + 8 * rng.random()}}}
        if i % 3:
            row["eng"] = {"gpu0": {"busy": rng.random(), "jobs_s": rng.random() * 60}}
        if i % 977 == 0:
            lines.append(json.dumps({"mark": f"phase-{i // 977}"}))
        lines.append(json.dumps(row))
    return "\n".join(lines) + "\n"


def _workload(rng, queries, span):
    """Windowed summaries across the campaign plus point lookups — per phase, per gpu."""
    gpus = ("gpu0", "gpu1", "engine:gpu0")
    calls = []
    for _ in range(queries):
        width = rng.choice([span / 200, span / 50, span / 8])
        start = rng.uniform(0, span - width)
        calls.append({"jsonrpc": "2.0", "id": 1, "method": "gpu.summary",
                      "params": {"gpu": rng.choice(gpus), "start": start, "end": start + width}})
        calls.append({"jsonrpc": "2.0", "id": 1, "method": "gpu.sample",
                      "params": {"gpu": rng.choice(gpus), "t": rng.uniform(0, span)}})
    return calls


def _session(block, calls):
    return [block.handle(c) for c in calls]


def main():
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 60_000
    queries = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    rng = random.Random(7)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "capture.jsonl"
        path.write_text(_gen_capture(rng, samples))
        t0 = time.perf_counter()
        ref, new = LegacyBlock(path), gpu_rpc.GpuBlock(path)
        load_s = time.perf_counter() - t0
    calls = _workload(rng, queries, samples * 0.2)
    print(f"corpus: {samples:,} samples, {len(calls):,} rpc calls "
          f"(block load+index: {load_s * 1e3:.0f} ms)", flush=True)
    sides = {"scan": [], "index": []}
    expected = None
    for _ in range(rounds):
        for arm in ("scan", "index", "index", "scan"):  # ABBA
            t0 = time.perf_counter()
            got = _session(ref if arm == "scan" else new, calls)
            sides[arm].append(time.perf_counter() - t0)
            if expected is None:
                expected = got
            assert got == expected, f"{arm} replies diverged from reference"
    a, b = statistics.median(sides["scan"]), statistics.median(sides["index"])
    print(f"scan     : {a * 1e3:8.1f} ms median ({a / len(calls) * 1e3:.2f} ms/call)")
    print(f"indexed  : {b * 1e3:8.1f} ms median ({b / len(calls) * 1e3:.2f} ms/call)")
    print(f"speedup  : {a / b:.2f}x")
    if b == 0 or a / b < 3.0:
        print("BELOW the >=3x target", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
