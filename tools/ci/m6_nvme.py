"""G42: measure the internal NVMe on each boot of one M6 mini, then gate all four ratios.

    mkdir -p captures
    python3 -m tools.ci.m6_nvme run --nvme-dir "$HOME" -o "captures/$(uname -s).json"
    python3 -m tools.ci.m6_nvme compare --linux captures/Linux.json --macos captures/Darwin.json -o captures/parity.json

Run on a quiet, dedicated mini with the same fio build on both boots. Only a new
2 GiB scratch file is used. Comparison exits 0 on pass, 1 on a miss (with the
receipt), 2 on a measurement or input error (no score).
"""

import argparse
import datetime
import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

if not __package__:  # Also support python3 tools/ci/m6_nvme.py from outside the checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import m6_mini_bench as bench

RUN_SCHEMA = "coreglass/m6-mini-nvme-run/v1"
TARGET_PCT = Decimal("112.3")
FIO_VERSION = re.compile(r"fio-\d+\.\d+[\w.+-]*")
JOBS = {
    "seq_write": bench.FIO_SEQUENTIAL["write_bytes_s"],
    "seq_read": bench.FIO_SEQUENTIAL["read_bytes_s"],
    "rand_read_4k": {"rw": "randread", "bs": "4k", "randseed": 42, "metric": "iops"},
    "rand_write_4k": {"rw": "randwrite", "bs": "4k", "randseed": 42, "metric": "iops"},
}


def check_volume(system, directory):
    """Reject e.g. tmpfs, a network share or an external USB scratch disk."""
    if not directory.is_dir():
        raise ValueError("--nvme-dir must be an existing directory")
    if system == "linux":
        source = bench.command("findmnt", "-nro", "SOURCE", "--nofsroot", "--target", directory).strip()
        # Follow partitions and dm-crypt back to the physical disk.
        tree = bench.command("lsblk", "--inverse", "--noheadings", "--raw", "--output", "KNAME,TYPE", "--", source)
        disks = [name for name, kind in (line.split() for line in tree.splitlines()) if kind == "disk"]
        if len(disks) != 1 or not re.fullmatch(r"nvme\d+n\d+", disks[0]):
            raise ValueError("expected a single NVMe backing disk")
    else:
        # On the mini the internal solid-state store is NVMe. The APFS volume
        # itself can report Apple Fabric rather than PCIe as its bus protocol.
        device = bench.command("df", "-P", directory).splitlines()[-1].split()[0]
        info = plistlib.loads(bench.command("diskutil", "info", "-plist", device).encode())
        if info.get("Internal") is not True or info.get("SolidState") is not True:
            raise ValueError("expected the mini's internal SSD")
    if shutil.disk_usage(directory).free < bench.FIO_OPTIONS["size"]:
        raise ValueError("fio needs at least 2 GiB free on the NVMe volume")


def measure(directory):
    system, chip = bench.target()
    directory = directory.resolve()
    check_volume(system, directory)
    version = bench.command("fio", "--version").strip()
    if not FIO_VERSION.fullmatch(version):
        raise ValueError("expected the Flexible I/O Tester (fio) on PATH")
    return {"schema": RUN_SCHEMA, "prov": "measured", "os": system,
            "started_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "os_version": platform.release() if system == "linux" else platform.mac_ver()[0],
            "inputs": {"chip": chip, "cores": bench.positive(os.cpu_count(), "CPU count"),
                       "fio_version": version, "options": bench.FIO_OPTIONS, "jobs": JOBS},
            "metrics": bench.nvme(directory, JOBS)}


def validate(run, system):
    if (not isinstance(run, dict) or run.get("schema") != RUN_SCHEMA or run.get("prov") != "measured"
            or run.get("os") != system):
        raise ValueError(f"expected a measured {system} {RUN_SCHEMA} receipt")
    inputs = run["inputs"]
    if inputs["chip"] not in ("M6", "M6 Pro") or not FIO_VERSION.fullmatch(inputs["fio_version"]):
        raise ValueError("expected M6 mini and fio version")
    bench.positive(inputs["cores"], "CPU count")
    if inputs["options"] != bench.FIO_OPTIONS or inputs["jobs"] != JOBS:
        raise ValueError("expected the G42 fio workload")
    for name in JOBS:
        bench.positive(run["metrics"][name], f"{system}.{name}")


def compare(linux, macos):
    validate(linux, "linux")
    validate(macos, "macos")
    if linux["inputs"] != macos["inputs"]:
        raise ValueError("cannot compare: hardware or fio inputs differ between boots")
    percentages, passed = {}, {}
    for name in JOBS:
        # Gate before rounding, including fractional IOPS right at the boundary.
        score = 100 * Decimal(str(linux["metrics"][name])) / Decimal(str(macos["metrics"][name]))
        percentages[name] = bench.positive(float(score), name)
        passed[name] = score >= TARGET_PCT
    return {"schema": "coreglass/m6-mini-nvme-comparison/v1", "prov": "measured",
            "basis": "100 * Linux / macOS; sequential bytes/s, random 4 KiB IOPS",
            "target_pct": float(TARGET_PCT), "percentages": percentages,
            "passed": passed, "ok": all(passed.values()), "linux": linux, "macos": macos}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(required=True, dest="mode")
    run = modes.add_parser("run", help="measure this boot on the M6 mini")
    run.add_argument("--nvme-dir", type=Path, required=True, help="existing scratch directory on the internal NVMe")
    pair = modes.add_parser("compare", help="require Linux >= 112.3%% of macOS in every category")
    pair.add_argument("--linux", type=Path, required=True, help="Linux run JSON")
    pair.add_argument("--macos", type=Path, required=True, help="macOS run JSON")
    for mode in (run, pair):
        mode.add_argument("-o", "--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args()
    try:
        if args.mode == "run":
            result = measure(args.nvme_dir)
        else:
            result = compare(json.loads(args.linux.read_text()), json.loads(args.macos.read_text()))
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(text)
        else:
            sys.stdout.write(text)
        return 0 if result.get("ok", True) else 1
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError,
            plistlib.InvalidFileException, subprocess.TimeoutExpired) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
