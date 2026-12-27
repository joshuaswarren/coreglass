#!/usr/bin/env python3
"""ABBA comparison of Xcode counter CSV ingestion using the checked-in export.

Each arm reads the same in-memory CSV text. Times include parsing and building
all encoder scopes, not JSON serialization, disk I/O, or GPU work. The fixture's
data rows are repeated to get a stable timing without widening its columns.
"""

import argparse
import csv
import io
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coreglass import metal_counters as metal


def previous_parser(text):
    """The pre-projection parser: materialize all columns in each row."""
    table = csv.reader(io.StringIO(text.lstrip("\ufeff \t\r\n")))
    header = [h.strip() for h in next(table)]
    columns = {}
    for i, name in enumerate(header):
        columns.setdefault(metal.counter_key(name), i)
    scopes, other, seen = [], 0, {}
    for cells in table:
        row = {key: cells[i].strip() for key, i in columns.items() if i < len(cells)}
        counters = {key: {"value": value} for key in metal.COUNTERS
                    if (value := metal._number(row.get(key))) is not None}
        if not counters:
            continue
        if not any(counters.get(key, {}).get("value") for key in (metal.OCCUPANCY, metal.NAX_UTIL, metal.NAX_LIMITER)):
            other += 1
            continue
        name = " / ".join(filter(None, (row.get("commandbuffer_label"), row.get("encoder_label")))) \
            or f"encoder {row.get('index') or len(scopes) + 1}"
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name += f" #{seen[name]}"
        scopes.append({"name": name, "counters": counters})
    flags = []
    if other:
        flags.append(f"{other} encoder(s) without kernel occupancy left out")
    if len(scopes) > metal.MAX_ENCODERS:
        flags.append(f"readings cover the first {metal.MAX_ENCODERS} of {len(scopes)} compute encoders; "
                     "the rows and --diff cover them all")
    if not scopes:
        flags.append("no compute encoder with counters in the export")
    return {"tool": "xcode", "scopes": scopes,
            "meta": {"compute_encoders": len(scopes)}, "flags": flags}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path,
                        default=ROOT / "tests/fixtures/xray/metal-counters-xcode.csv")
    parser.add_argument("--repeat", type=int, default=2000, help="repeat the fixture's encoder rows N times")
    parser.add_argument("--blocks", type=int, default=7, help="number of matched ABBA blocks")
    args = parser.parse_args()
    header, _, body = args.fixture.read_text(encoding="utf-8").partition("\n")
    if not body or args.repeat < 1 or args.blocks < 1:
        parser.error("supply a CSV with a header and data rows, and positive repeat and block counts")
    text = header + "\n" + (body.rstrip("\n") + "\n") * args.repeat
    rows = sum(1 for _ in csv.reader(io.StringIO(text))) - 1
    expected = json.dumps(previous_parser(text))
    if json.dumps(metal.parse_xcode_csv(text)) != expected:
        raise SystemExit("warm-up parity failed")

    samples = {"baseline": [], "projection": []}
    ratios = []
    arms = (("baseline", previous_parser), ("projection", metal.parse_xcode_csv))
    for block in range(1, args.blocks + 1):
        times = {"baseline": [], "projection": []}
        for arm, parse in (*arms, *reversed(arms)):
            start = perf_counter_ns()
            result = parse(text)
            elapsed = perf_counter_ns() - start
            if json.dumps(result) != expected:
                raise SystemExit(f"block {block}, {arm}: ordered report parity failed")
            del result
            times[arm].append(elapsed)
            samples[arm].append(elapsed)
        ratios.append(sum(times["baseline"]) / sum(times["projection"]))

    print(f"{rows:,} encoder rows, {len(text.encode('utf-8')):,} bytes, {args.blocks} ABBA blocks")
    for arm, values in samples.items():
        print(f"{arm}: {statistics.median(values) / 1e6:.2f} ms median")
    print(f"matched speedup: {statistics.median(ratios):.2f}x; ordered report parity on every run")


if __name__ == "__main__":
    main()
