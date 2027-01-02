#!/usr/bin/env python3
"""Measure the roofline of one CPU thread, put it through `coreglass roofline` and `coreglass xray`, and write a receipt (G12).

    git worktree add --detach /tmp/tested COMMIT
    python3 tools/bench_xray_roofline.py --checkout /tmp/tested -o receipts/xray-roofline/receipt.json

1. tools/bench_xray_roofline.c times the two roofs (register-only FMA, and the fastest of three streaming loops) and
   two kernels, one on each side of the ridge. The roofs are the best round; the kernels are the median round.
2. Each kernel runs through `coreglass roofline --measured-ms --emit`, and the receipt it writes through `coreglass xray`.
   Both run in the app and in a shell, and must end with the same exit code, text, error and file. A receipt with its
   bandwidth removed must end 2 in both.
3. The G12 suites run with pytest, and `tools.ci.skip_gate --zero-skips` reads the result.

All of Coreglass that runs here is the checkout's. The receipt names its commit, and a checkout with changes is refused.
Bytes are counted from the array sizes, not read from a DRAM counter. The pytest run needs pytest and numpy.

Exit 0: the receipt is ok. Exit 1: a check failed; the receipt lists it. Exit 2: the benchmark could not run.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import shlex
import statistics
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).with_suffix(".c")
PARITY = Path(__file__).with_name("bench_xray_roofline_parity.py")
SCHEMA = "coreglass/xray-roofline-bench/v1"
CFLAGS = ("-O3", "-mavx2", "-mfma")
ROOFS = ("read_one", "read_two", "triad")
KERNELS = ("dot", "horner32")
# The command and paths of the g12-parity-zero-skips job in .github/workflows/python-tests.yml.
PYTEST = ("-m", "pytest", "-q", "--strict-markers", "--strict", "-rsxX", "-o", "xfail_strict=true",
          "-W", "error::pytest.PytestUnhandledThreadExceptionWarning",
          "-W", "error::pytest.PytestUnraisableExceptionWarning")
SUITES = ("tests/xray/", "tests/roofline/", "tests/receipt/", "tests/test_app_cli_runs.py", "tests/test_app_xray_cost.py",
          "tests/test_xray_diff_json_parity.py", "tests/test_xray_kind_parity_gate.py", "tests/test_suite_is_unittest.py",
          "tests/test_skip_gate.py")


class BenchError(Exception):
    """The benchmark could not run."""


def run(command, **options):
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=False, **options)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise BenchError(f"{command[0]}: {error}") from error
    if done.returncode:
        raise BenchError(f"{command[0]} ended {done.returncode}: {done.stderr.strip()[-2000:]}")
    return done.stdout


def quantity(value, unit):
    return {"value": value, "unit": unit}


def parse(text):
    """{probe: (flops, bytes, [seconds, ...])} of the C program's lines."""
    found = {}
    for line in text.splitlines():
        name, flops, size, seconds = line.split()
        row = found.setdefault(name, (float(flops), float(size), []))
        if row[:2] != (float(flops), float(size)) or float(seconds) <= 0:
            raise BenchError(f"unexpected timing line: {line}")
        row[2].append(float(seconds))
    if set(found) != {"fma_peak", *ROOFS, *KERNELS}:
        raise BenchError(f"the probes that ran are {sorted(found)}")
    return found


def profile_of(timings, cpu):
    """The calibration that `coreglass roofline --gpu FILE` reads. F is FLOP/s and BW is bytes/s."""
    flops, _, seconds = timings["fma_peak"]
    rates = {name: timings[name][1] / min(timings[name][2]) for name in ROOFS}
    best = max(rates, key=rates.get)
    return {"name": f"{cpu}, 1 thread", "F": flops / min(seconds), "BW": rates[best], "prov": "measured",
            "calibration": f"fp64, one pinned thread. F: AVX2 FMA on registers, best of {len(seconds)} rounds. "
                           f"BW: {best}, the fastest of {', '.join(ROOFS)}, best round; bytes counted from array sizes."}


def measurement(name, timing, receipt):
    """One kernel against its roof, each number with its unit."""
    flops, size, seconds = timing
    median = statistics.median(seconds)
    return {"name": name, "prov": "measured", "rounds": len(seconds),
            "work": quantity(flops, "FLOP"), "traffic": quantity(size, "bytes"),
            "intensity": quantity(receipt["arithmetic_intensity"], "FLOP/byte"),
            "median_time": quantity(median * 1e3, "ms"), "best_time": quantity(min(seconds) * 1e3, "ms"),
            "worst_time": quantity(max(seconds) * 1e3, "ms"),
            "achieved": quantity(flops / median / 1e9, "GFLOP/s"),
            "roof": quantity(receipt["ceiling_tflops"] * 1e3, "GFLOP/s"),
            "bound": receipt["bound"], "floor_time": quantity(receipt["floor_ms"], "ms"),
            "roof_utilization": quantity(100 * receipt["floor_ms"] / receipt["measured_ms"], "%"),
            "roofline_receipt": receipt}


def counts(junit):
    """Failures, errors and skips, counted from the test cases and their subtests."""
    cases = list(junit.iter("testcase"))
    found = {tag: sum(1 for case in cases for _ in case.iter(tag)) for tag in ("failure", "error", "skipped")}
    return {"testcases": len(cases), "failures": found["failure"], "errors": found["error"], "skipped": found["skipped"]}


def verdict(receipt):
    """Each reason why the receipt does not show a good run."""
    bad = []
    if receipt["tested_commit"]["modified"]:
        bad.append("the checkout has changes")
    for row in receipt["exit_parity"]:
        if not (row["app_exit"] == row["shell_exit"] == row["expected_exit"] and row["same_output"]):
            bad.append(f"parity: {row['name']}: app {row['app_exit']}, shell {row['shell_exit']}, "
                       f"expected {row['expected_exit']}, same output: {row['same_output']}")
    for row in receipt["measurements"]:
        if row["floor_time"]["value"] > row["median_time"]["value"]:
            bad.append(f"{row['name']} beats the modeled floor")
    tests = receipt["pytest"]
    if not tests["testcases"] or any(tests[key] for key in ("exit", "skip_gate_exit", "failures", "errors", "skipped")):
        bad.append("pytest: " + ", ".join(f"{key} {value}" for key, value in tests.items() if key != "command"))
    return bad


def cpu_name():
    try:
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise BenchError(str(error)) from error
    for line in lines:
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    raise BenchError("/proc/cpuinfo has no model name")


def measure(folder, cc, mib, rounds):
    program = str(folder / "probe")
    run([cc, *CFLAGS, str(SOURCE), "-o", program])
    core = max(os.sched_getaffinity(0))
    before = os.getloadavg()[0]
    text = run([program, str(mib), str(rounds)], timeout=1800, preexec_fn=lambda: os.sched_setaffinity(0, {core}))
    return parse(text), [round(before, 2), round(os.getloadavg()[0], 2)]


def parity(checkout, python, cases):
    """Each (name, files, command, values, expected exit) from the app and from a shell of the checkout."""
    paths = os.pathsep.join((str(checkout), str(checkout / "tests")))
    answer = run([python, str(PARITY)], cwd=checkout, env={**os.environ, "PYTHONPATH": paths}, timeout=900,
                 input=json.dumps([case[:4] for case in cases]))
    return [{**row, "expected_exit": case[4]} for row, case in zip(json.loads(answer), cases, strict=True)]


def run_suites(checkout, python, folder):
    xml = folder / "pytest.xml"
    # PYTEST_ADDOPTS could deselect tests, and a deselected test is not a skip.
    env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "PYTEST_ADDOPTS")}
    options = {"cwd": checkout, "env": env, "capture_output": True, "text": True}
    done = subprocess.run([python, *PYTEST, f"--junitxml={xml}", *SUITES], check=False, **options)
    if not xml.exists():
        raise BenchError(f"pytest wrote no result: {(done.stderr or done.stdout).strip()[-2000:]}")
    gate = subprocess.run([python, "-m", "tools.ci.skip_gate", "--zero-skips", str(xml)], check=False, **options)
    if done.returncode or gate.returncode:
        print(done.stdout[-6000:], gate.stdout, gate.stderr, sep="\n", file=sys.stderr)
    return {"command": shlex.join(["python3", *PYTEST, *SUITES]), "exit": done.returncode,
            **counts(ET.parse(xml).getroot()), "skip_gate_exit": gate.returncode}


def bench(args):
    checkout = args.checkout.resolve()
    git = ["git", "-C", str(checkout)]
    commit = run([*git, "rev-parse", "HEAD"]).strip()
    if run([*git, "status", "--porcelain"]).strip():
        raise BenchError(f"{checkout} has changes, so no commit names what runs there")
    cpu = cpu_name()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        timings, load = measure(folder, args.cc, args.mib, args.rounds)
        profile = profile_of(timings, cpu)
        files = {"cpu.json": json.dumps(profile)}
        model = parity(checkout, args.python, [
            (f"roofline {name}", files, "roofline",
             {"--gpu": "cpu.json", "--flops": repr(timings[name][0]), "--bytes": repr(timings[name][1]),
              "--measured-ms": repr(statistics.median(timings[name][2]) * 1e3), "--emit": "out.json"}, 0)
            for name in KERNELS])
        for row in model:
            if not row["emitted"]:
                raise BenchError(f"{row['name']} ended {row['shell_exit']} without a receipt: {row['stderr']}")
        receipts = [json.loads(row["emitted"]) for row in model]
        broken = {**receipts[0], "profile": {k: v for k, v in receipts[0]["profile"].items() if k != "BW"}}
        read = parity(checkout, args.python, [
            *((f"xray {name}", {"r.json": row["emitted"]}, "xray", {"paths": ["r.json"]}, 0)
              for name, row in zip(KERNELS, model, strict=True)),
            ("xray without BW", {"r.json": json.dumps(broken)}, "xray", {"paths": ["r.json"]}, 2)])
        tests = run_suites(checkout, args.python, folder)
    if (now := run([*git, "rev-parse", "HEAD"]).strip()) != commit:
        raise BenchError(f"{checkout} moved from {commit} to {now} during the run")
    keep = ("name", "command", "expected_exit", "app_exit", "shell_exit", "same_output")
    receipt = {
        "schema": SCHEMA, "timestamp": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "tested_commit": {"repository": "joshuaswarren/coreglass", "commit": commit,
                          "modified": bool(run([*git, "status", "--porcelain"]).strip())},
        "probe_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (Path(__file__), PARITY, SOURCE)},
        "machine": {"cpu": cpu, "system": platform.system(), "arch": platform.machine(),
                    "compiler": run([args.cc, "--version"]).splitlines()[0], "cflags": " ".join(CFLAGS),
                    "threads": 1, "load_average_1min_before_after": load},
        "array_size": quantity(args.mib, "MiB"),
        "roofs": {"prov": "measured", "compute": quantity(profile["F"] / 1e9, "GFLOP/s"),
                  "memory": quantity(profile["BW"] / 1e9, "GB/s"),
                  "ridge": quantity(profile["F"] / profile["BW"], "FLOP/byte"), "how": profile["calibration"]},
        "measurements": [measurement(name, timings[name], doc) for name, doc in zip(KERNELS, receipts, strict=True)],
        "exit_parity": [{key: row[key] for key in keep} for row in (*model, *read)],
        "pytest": tests}
    receipt["failed"] = verdict(receipt)
    receipt["ok"] = not receipt["failed"]
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkout", type=Path, default=ROOT, help="the clean Coreglass checkout to test (default: this one)")
    parser.add_argument("--python", default=sys.executable, help="a Python with pytest and numpy")
    parser.add_argument("--cc", default="cc", help="the C compiler")
    parser.add_argument("--mib", type=int, default=128, help="size of each of the three arrays; keep it well above the L3")
    parser.add_argument("--rounds", type=int, default=30, help="timed rounds of each probe")
    parser.add_argument("-o", type=Path, default=ROOT / "out" / "xray-roofline.json", help="where the receipt goes")
    args = parser.parse_args(argv)
    if args.mib < 64:
        parser.error("--mib: at least 64, or the memory roof is that of a cache")
    try:
        receipt = bench(args)
    except BenchError as error:
        print(f"bench_xray_roofline: {error}", file=sys.stderr)
        return 2
    args.o.parent.mkdir(parents=True, exist_ok=True)
    args.o.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    roofs = receipt["roofs"]
    print(f"{receipt['tested_commit']['commit'][:12]} on {receipt['machine']['cpu']}, 1 thread: "
          f"{roofs['compute']['value']:.2f} GFLOP/s, {roofs['memory']['value']:.2f} GB/s")
    for row in receipt["measurements"]:
        print(f"{row['name']}: {row['achieved']['value']:.2f} of {row['roof']['value']:.2f} GFLOP/s "
              f"({row['roof_utilization']['value']:.1f}%, {row['bound']} limit)")
    print(f"pytest: {receipt['pytest']['testcases']} test cases, {receipt['pytest']['skipped']} skipped")
    for line in receipt["failed"]:
        print(f"FAILED: {line}")
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
