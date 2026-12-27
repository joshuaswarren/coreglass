#!/usr/bin/env python3
"""ABBA benchmark: streaming single-pass timeline bottleneck finder vs the
multi-pass `_spans_record` shape.

A = `NaiveBottleneck` — the four-pass pipeline the xray timeline handlers
run today (coverage collect + merge -> pass split -> track accumulate ->
waterfall collect), with the isinstance-heavy field checks and the
sort-every-list finish. B = `StreamingBottleneck` — one feed pass, deferred
pass splitting, memoized name checks, online interval unions.

The corpus is a long metal-xray `sushi.timeline.v1` decode-session capture:
several lanes of repeated kernel dispatches — a few hundred distinct names
repeated tens of thousands of times — interleaved with `gpu.wait*`/`gpu.idle`
records and `gpu.pass` envelopes that enclose their dispatches, the exact
nesting that forces the baseline's extra passes. Rounds run A B B A so
interpreter warmth and clock drift land on both sides evenly, and every
round asserts the two reports are identical — a win that answers different
rows is not a win.

Usage: tools/bench_timeline_bottleneck.py [spans = 500000] [rounds = 5]
"""
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass.timeline_bottleneck import NaiveBottleneck, StreamingBottleneck

KERNELS = ([f"gemm_{s}_{t}" for s in ("q4", "q8", "f16") for t in ("a", "b")] +
           [f"attn_{v}_{d}" for v in ("sdpa", "fa2") for d in (64, 128)] +
           [f"moe_{p}" for p in ("route", "gather", "expert0", "expert1", "combine")] +
           ["rmsnorm", "silu_mul", "quant_gather", "kv_append", "dequant_q4k",
            "embed_lookup", "rope_apply", "rope_cache", "kv_page_scratch",
            "sampling_topk", "detok_step"])
TRACKS = ("gpu0", "gpu0", "gpu0", "gpu0", "gpu0", "gpu0", "ane", "host", "xfer")


def corpus(spans, seed=20261229):
    """A realistic dispatch timeline: gpu.pass envelopes around dispatch
    bursts on the same lane, wait/idle spans between bursts, repeated
    kernel names across four gpu lanes."""
    rng = random.Random(seed)
    out = []
    ts = 1_000_000
    while len(out) < spans:
        track = rng.choice(TRACKS)
        burst = rng.randint(24, 160)
        pass_start = ts
        for _ in range(burst):
            if len(out) >= spans:
                break
            dur = rng.randint(300, 9000)
            out.append((track, rng.choice(KERNELS), ts, dur))
            ts += dur + rng.randint(0, 200)
        if track.startswith("gpu"):
            out.append((track, "gpu.pass", pass_start, ts - pass_start))
        if rng.random() < 0.5:
            out.append((track, "gpu.wait fence", ts, rng.randint(400, 3000)))
            ts += 3000
        if rng.random() < 0.3:
            out.append((track, "gpu.idle", ts, rng.randint(200, 2000)))
            ts += 2000
    return out


def run(cls, spans):
    f = cls()
    t0 = time.perf_counter_ns()
    f.feed_many(spans)
    report = f.finish()
    timed = time.perf_counter_ns() - t0
    wf = f.waterfall()  # on-demand surface: parity-checked, untimed
    return timed, report, wf


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500000
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    spans = corpus(n)
    print(f"corpus: {len(spans)} spans, {len(set(s[0] for s in spans))} tracks, "
          f"{len(set(s[1] for s in spans))} distinct names, "
          f"{sum(1 for s in spans if s[1] == 'gpu.pass')} pass records")

    a_ns, b_ns = [], []
    ref = ref_wf = None
    for i in range(rounds):
        order = (("A", NaiveBottleneck), ("B", StreamingBottleneck)) if i % 2 == 0 \
            else (("B", StreamingBottleneck), ("A", NaiveBottleneck))
        for tag, cls in order:
            ns, report, wf = run(cls, spans)
            (a_ns if tag == "A" else b_ns).append(ns)
            if ref is None:
                ref, ref_wf = report, wf
            else:
                assert report == ref, f"round {i} {tag}: report diverges"
                assert wf == ref_wf, f"round {i} {tag}: waterfall diverges"
    a_med, b_med = statistics.median(a_ns), statistics.median(b_ns)
    print(f"  naive      {a_med / 1e6:9.2f} ms  (medians: {[round(x / 1e6, 2) for x in sorted(a_ns)]})")
    print(f"  streaming  {b_med / 1e6:9.2f} ms  (medians: {[round(x / 1e6, 2) for x in sorted(b_ns)]})")
    print(f"  matched median speedup: {a_med / b_med:.2f}x  "
          f"(reduction {100.0 * (1 - b_med / a_med):.1f}%)")
    print("parity: identical report every round")


if __name__ == "__main__":
    main()
