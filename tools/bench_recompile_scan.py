#!/usr/bin/env python3
"""ABBA benchmark: gated dynamo recompile-log scan vs the retired triple pass.

A = the pre-change `guard recompiles` path, verbatim below: `recompile_records`
scanned every line with `_GUARD_REASON` + `_RECOMPILE_LINE`, and
`recompile_storm` then scanned the same log twice more — three passes plus a
`not in` dedup scan per guard line. B = the shipped path: one `line.lower()`
per line feeding exact substring gates (`"recompil"`, `"self"` are literal
prefixes every accepted line carries), a set-keyed dedup, and `recompile_storm`
taking the caller's already-parsed `records` — one pass total.

The workload is a realistic TORCH_LOGS=recompiles capture: guard-eval noise
lines dominate, a minority of recompile-limit and guard-failure lines. Rounds
run A B B A; process_time is recorded as the contention-immune metric. Every
round asserts identical records and identical storm output.

Usage: tools/bench_recompile_scan.py [lines = 200000] [rounds = 4]
"""
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import guards

# --- the retired scan, verbatim ---
_REF_RECOMPILE = re.compile(r"recompil", re.IGNORECASE)


def _ref_records(text):
    by_name = {}
    for line in text.splitlines():
        attr = guards.int_guard_attr(line)
        is_recompile = _REF_RECOMPILE.search(line)
        if not attr and not is_recompile:
            continue
        fn = guards._FUNC_NAME.search(line)
        name = fn.group(1) if fn else "?"
        rec = by_name.setdefault(
            name, {"name": name, "recompiles": 0, "guard_failures": []})
        if is_recompile:
            rec["recompiles"] += 1
        if attr and line.strip() not in rec["guard_failures"]:
            rec["guard_failures"].append(line.strip())
    return list(by_name.values())


def _ref_storm(text, limit=guards.DEFAULT_RECOMPILE_LIMIT):
    reasons = []
    for rec in _ref_records(text):
        if rec["recompiles"] >= limit:
            reasons.append(
                f"{rec['name']}: {rec['recompiles']} recompiles at limit "
                f"{limit} — cache-limit storm, the graph runs eager past "
                "the budget")
    attrs = {guards.int_guard_attr(g) for r in _ref_records(text)
             for g in r["guard_failures"]}
    for attr in sorted(a for a in attrs if a):
        reasons.append(
            f"guard on integer attribute self.{attr} — specialize once as a "
            "boolean flag instead of recompiling per int value")
    return not reasons, reasons
# --- end retired code ---


def _cli_ref(text):
    """What `guard recompiles` ran per log: records once, storm (2 more scans)."""
    return _ref_records(text), _ref_storm(text)


def _cli_new(text):
    records = guards.recompile_records(text)
    return records, guards.recompile_storm(text, records=records)


def _build_log(n_lines, seed=1):
    import random
    rng = random.Random(seed)
    names = [f"model.layers.{i}.forward" for i in range(20)]
    lines = []
    for i in range(n_lines):
        r = rng.random()
        if r < 0.60:
            lines.append(f"torch._dynamo.guards: [ Guards ] checking "
                         f"L['x'].shape[{i % 7}] == {i % 41} -> True")
        elif r < 0.85:
            lines.append(f"DEBUG eval frame code object {names[i % 20]} "
                         f"ran {i % 3} guards ok")
        elif r < 0.95:
            lines.append(f"torch._dynamo hit recompile limit on function "
                         f"`{names[i % 20]}`; recompiles += 1")
        else:
            lines.append(f"guard failure L['self'].layer_idx == {i % 5} "
                         f"on function `{names[i % 20]}`")
    return "\n".join(lines)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    log = _build_log(n)
    print(f"log: {len(log) / 1e6:.1f} MB, {n} lines")

    want = _cli_ref(log)
    assert _cli_new(log) == want, "parity failed on warmup"

    wall = {"ref": [], "new": []}
    cpu = {"ref": [], "new": []}
    for r in range(rounds):
        for arm in (("ref", "new") if r % 2 == 0 else ("new", "ref")):
            fn = _cli_ref if arm == "ref" else _cli_new
            w, c = time.perf_counter(), time.process_time()
            out = fn(log)
            cpu[arm].append(time.process_time() - c)
            wall[arm].append(time.perf_counter() - w)
            assert out == want, f"{arm} diverged"

    med_ref, med_new = statistics.median(cpu["ref"]), statistics.median(cpu["new"])
    print(f"process cpu/round: ref {med_ref:.3f}s  new {med_new:.3f}s  "
          f"({med_ref / med_new:.2f}x)")
    print(f"  cpu samples: ref {['%.3f' % s for s in cpu['ref']]}")
    print(f"               new {['%.3f' % s for s in cpu['new']]}")
    wr, wn = statistics.median(wall["ref"]), statistics.median(wall["new"])
    print(f"wall median/round: ref {wr:.3f}s  new {wn:.3f}s ({wr / wn:.2f}x)")


if __name__ == "__main__":
    main()
