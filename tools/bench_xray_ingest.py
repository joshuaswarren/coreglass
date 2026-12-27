#!/usr/bin/env python3
"""Matched ABBA timings for the xray text-receipt ingest battery.

  git worktree add --detach /tmp/coreglass-base HEAD^
  python tools/bench_xray_ingest.py --baseline /tmp/coreglass-base

Each pair parses the same generated unclaimed receipt — a large text no
parser claims, so it pays every text scan in the battery — through both
`xray.parse` implementations. Measures receipt ingestion, not profiler
collection, input generation, disk I/O, or rendering.
"""

import argparse
import importlib.util
import statistics
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import coreglass
from coreglass import xray


def _load_module(checkout, name):
    spec = importlib.util.spec_from_file_location(
        f"coreglass.{name}", checkout / "coreglass" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def baseline_parse(checkout):
    """Baseline xray bound to the baseline token_ab/ggml_timings: its absolute
    `from coreglass import ...` resolves through the live package, so the
    changed siblings are swapped in for the load."""
    kept = {}
    for name in ("token_ab", "ggml_timings"):
        kept[name] = sys.modules.get(f"coreglass.{name}"), getattr(coreglass, name)
        module = _load_module(checkout, name)
        sys.modules[f"coreglass.{name}"] = module
        setattr(coreglass, name, module)
    try:
        return _load_module(checkout, "xray").parse
    finally:
        for name, (mod, attr) in kept.items():
            if mod is None:
                del sys.modules[f"coreglass.{name}"]
            else:
                sys.modules[f"coreglass.{name}"] = mod
            setattr(coreglass, name, attr)


def unclaimed(lines):
    """A SASS-flavoured dump that claims nothing: no marker token of any text
    parser, so every scan in the battery runs over it."""
    ops = ("mov.l32.u64", "ld.global.u64", "fma.rn.f32", "add.u32", "bar.sync")
    return "\n".join(
        f"        {i}  0x{4 * i:08x}  {ops[i % len(ops)]} %r{i % 64}, [%rd{i % 16}+0x{i % 64:02x}];"
        for i in range(lines))


def measure(before, path, blocks):
    expected = before(path)
    if xray.parse(path) != expected:
        raise SystemExit("warm-up parity failed")
    arms = (("baseline", before), ("candidate", xray.parse))
    samples = {name: [] for name, _ in arms}
    ratios = []
    for block in range(1, blocks + 1):
        times = {name: [] for name, _ in arms}
        for name, parse in (*arms, *reversed(arms)):
            start = perf_counter_ns()
            result = parse(path)
            elapsed = perf_counter_ns() - start
            if result != expected:
                raise SystemExit(f"block {block}, {name}: parse parity failed")
            times[name].append(elapsed)
            samples[name].append(elapsed)
        ratios.append(sum(times["baseline"]) / sum(times["candidate"]))
    return statistics.median(samples["baseline"]) / 1e6, \
        statistics.median(samples["candidate"]) / 1e6, ratios


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, required=True, help="checkout of the unoptimized ingest")
    cli.add_argument("--lines", type=int, default=400_000, help="lines in the generated receipt")
    cli.add_argument("--blocks", type=int, default=7, help="matched ABBA blocks")
    args = cli.parse_args()
    if min(args.lines, args.blocks) < 1:
        cli.error("lines and blocks must be positive")
    before = baseline_parse(args.baseline)
    text = unclaimed(args.lines)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text)
        path = Path(f.name)
    a, b, ratios = measure(before, path, args.blocks)
    print(f"unclaimed receipt: {args.lines:,} lines, {len(text.encode()):,} bytes, "
          f"{args.blocks} ABBA blocks")
    print(f"baseline {a:.2f} ms, candidate {b:.2f} ms, matched speedup {statistics.median(ratios):.2f}x")
    print("block ratios: " + ", ".join(f"{ratio:.2f}x" for ratio in ratios))
    print("identical parse result on every run")


if __name__ == "__main__":
    main()
