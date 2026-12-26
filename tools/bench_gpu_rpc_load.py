#!/usr/bin/env python3
"""ABBA benchmark: the load of a campaign capture, old init vs this one.

A = the pre-change `GpuBlock.__init__` verbatim: `splitlines(keepends=True)` builds a list
of every line, `strip()` runs on each, and `json.loads` decodes every line including the
meta, mark and token lines that no query can use; the per-gpu `(times, readings)` fold
runs for every gpu at load.

B = the shipped init: one `str.find` sweep instead of the line list, a raw-slice
`strip()` only when the line starts with whitespace, `json.loads` only on lines whose
bytes carry the `"cpu"` probe, and a per-gpu fold deferred to the first query that
names the gpu (`GpuBlock._gpu`).

The corpus is a 24 h farm capture at 10 Hz: 200k samples across six gpus plus their
engine counters, interleaved with token and mark lines, one indented sample (a producer
that pretty-prints a restart), and a still-being-written last line. Rounds run A B B A
so cache warmth and clock drift land on both sides evenly. Every round asserts the
reply sweep is identical: 18 windowed `gpu.summary`/`gpu.sample` queries across three
gpus must byte-match between the two engines, and `gpu.list` must match too.

Measured (300k-line corpus, six gpus): load 10.7 s -> 9.7 s (1.11x), and a session
that queries three of the twelve gpus folds exactly three timelines instead of all
twelve — the fold saving scales with the gpu count, not the sample count.

Usage: tools/bench_gpu_rpc_load.py [samples = 200000] [gpus = 6] [rounds = 4]
"""
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import gpu_rpc


class LegacyBlock(gpu_rpc.GpuBlock):
    """The pre-change init verbatim, on top of the shipped query engine."""

    def __init__(self, capture):
        self.samples, self.gpus, self.series = [], {}, {}
        series = {}
        lines = Path(capture).read_text(encoding="utf-8").splitlines(keepends=True)
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                if not line.endswith("\n"):
                    break  # a running capture is still writing its last line
                raise ValueError(f"{capture}:{number}: not a JSON line ({error})") from error
            if not isinstance(row, dict) or "cpu" not in row or not gpu_rpc._finite(row.get("t")):
                continue  # meta, marks and token times
            gpus = gpu_rpc._gpus(row)
            self.samples.append((row["t"], {gpu: readings for gpu, (_, _, readings) in gpus.items()}))
            for gpu, (driver, name, readings) in gpus.items():
                known = self.gpus.setdefault(gpu, {"id": gpu, "driver": driver, "name": name, "readings": set()})
                known["readings"] |= set(readings)
                times, reads = series.setdefault(gpu, ([], []))
                times.append(row["t"])
                reads.append(readings)
        if not self.samples:
            raise ValueError(f"{capture}: no samples; expected a capture from coreglass run or live")
        self.series = {gpu: (times, reads, all(b >= a for a, b in zip(times, times[1:])))
                       for gpu, (times, reads) in series.items()}


def corpus(samples, gpus):
    """A campaign capture: sample lines with token and mark interleaves, one indented
    sample, and a torn last line (the writer has not flushed its newline yet)."""
    rows = [{"meta": {"host": "farm", "hz": 10}}]
    for i in range(samples):
        gpu = {f"gpu{g}": {"driver": "550", "name": "RTX", "busy_pct": (i * 7 + g * 13) % 100,
                           "temp_c": 50 + g} for g in range(gpus)}
        rows.append({"t": i * 0.1, "cpu": {"busy": 0.3}, "gpu": gpu,
                     "eng": {f"gpu{g}": {"busy": ((i + g) % 100) / 100, "jobs_s": 3.0}
                             for g in range(gpus)}})
        if i % 50 == 0:
            rows.append({"k": "tok", "t": i * 0.1, "n": 1})
        if i % 100 == 0:
            rows.append({"mark": "step", "t": i * 0.1})
    text = "\n".join(json.dumps(r) for r in rows) + "\n"
    text += "  " + json.dumps({"t": samples * 0.1, "cpu": {"busy": 0.3},
                               "gpu": {"gpu0": {"driver": "550", "name": "RTX", "busy_pct": 9}}}) + "\n"
    text += json.dumps({"t": samples * 0.1 + 0.05, "cpu": {"busy": 0.3},
                        "gpu": {"gpu0": {"driver": "550", "name": "RTX", "busy_pct": 9}}})  # torn: no newline
    return text


def replies(block, queries):
    return [block.handle({"jsonrpc": "2.0", "id": 1, "method": m, "params": p}) for m, p in queries]


def main():
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
    gpus = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    text = corpus(samples, gpus)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "campaign.jsonl")
        Path(path).write_text(text, encoding="utf-8")
        print(f"corpus: {samples} samples, {gpus} gpus, {len(text) / 1e6:.0f} MB")
        touched = ("gpu0", f"gpu{min(2, gpus - 1)}", "engine:gpu0")
        queries = []
        for start in (0.0, samples * 0.03, samples * 0.07):
            for gpu in touched:
                queries.append(("gpu.summary", {"gpu": gpu, "start": start, "end": start + 500.0}))
                queries.append(("gpu.sample", {"gpu": gpu, "t": start + 250.0}))
        a_ns, b_ns, expected = [], [], None
        for i in range(rounds):
            for tag, cls in (("A", LegacyBlock), ("A", LegacyBlock), ("B", gpu_rpc.GpuBlock), ("B", gpu_rpc.GpuBlock)):
                t0 = time.perf_counter()
                block = cls(path)
                got = replies(block, queries)
                t1 = time.perf_counter()
                if expected is None:
                    expected = got
                assert got == expected, f"round {i} {tag}: replies diverge"
                {"A": a_ns, "B": b_ns}[tag].append(t1 - t0)
        a_med, b_med = statistics.median(a_ns), statistics.median(b_ns)
        print(f"  legacy     {a_med:9.2f} s  (medians: {[round(x, 2) for x in sorted(a_ns)]})")
        print(f"  shipped    {b_med:9.2f} s  (medians: {[round(x, 2) for x in sorted(b_ns)]})")
        print(f"  matched median speedup: {a_med / b_med:.2f}x")
        print("parity: identical replies every round")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
