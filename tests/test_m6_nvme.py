"""Exercise G42's two boots, file safety and CI gate without an M6 or 2 GiB writes."""

import json
import os
import plistlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.ci import m6_nvme as suite


class NvmeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.object(suite.shutil, "disk_usage", return_value=mock.Mock(free=2**33)))

    def capture(self, system):
        linux = system == "linux"
        output = self.root / f"{system}.json"
        calls = []
        scratch = set()

        def command(tool, *args, **kwargs):
            if tool == "system_profiler":
                return json.dumps({"SPHardwareDataType": [{"machine_name": "Mac mini", "chip_type": "Apple M6"}]})
            if tool == "findmnt":
                return "/dev/mapper/crypt\n"
            if tool == "lsblk":
                self.assertIn("--inverse", args)
                self.assertEqual(args[-1], "/dev/mapper/crypt")
                return "dm-0 crypt\nnvme0n1p3 part\nnvme0n1 disk\n"
            if tool == "df":
                return "Filesystem ...\n/dev/disk3s1s1 100 30 70 30% /\n"
            if tool == "diskutil":
                self.assertEqual(args[-1], "/dev/disk3s1s1")
                return plistlib.dumps({"Internal": True, "SolidState": True}).decode()
            self.assertEqual(tool, "fio")
            if args == ("--version",):
                return "fio-3.39\n"
            directory = Path(kwargs["cwd"])
            scratch.add(directory)
            self.assertEqual(directory.parent, self.root)
            self.assertTrue(directory.is_dir())
            for flag in ("--filename=data", "--size=2147483648", "--ioengine=psync", "--direct=1",
                         "--iodepth=1", "--numjobs=1", "--output-format=json"):
                self.assertIn(flag, args)
            op, = (arg.split("=")[1] for arg in args if arg.startswith("--rw="))
            calls.append(op)
            direction = op.removeprefix("rand")
            self.assertEqual("--readonly" in args, direction == "read")
            self.assertEqual("--end_fsync=1" in args, direction == "write")
            self.assertEqual("--allow_file_create=0" in args, op != "write")
            self.assertIn("--bs=4k" if op.startswith("rand") else "--bs=1M", args)
            if op.startswith("rand"):
                self.assertIn("--randseed=42", args)
            # The two statistics deliberately differ. Pick bytes/s only for sequential I/O.
            stats = {"io_bytes": 2**31, "bw_bytes": 1_000_000, "iops": 10_000}
            if linux:
                stats["bw_bytes"] = 1_123_000 if op == "read" else 1_300_000
                stats["iops"] = 11_230 if op == "randread" else 12_345.6
            return json.dumps({"jobs": [{"error": 0, direction: stats}]})

        argv = ["m6_nvme", "run", "--nvme-dir", str(self.root), "-o", str(output)]
        with (mock.patch.object(sys, "argv", argv), mock.patch.object(sys, "platform", "linux" if linux else "darwin"),
              mock.patch.object(suite.platform, "machine", return_value="aarch64" if linux else "arm64"),
              mock.patch.object(suite.platform, "mac_ver", return_value=("26.2", "", "")),
              mock.patch.object(os, "cpu_count", return_value=10), mock.patch.object(suite.bench, "Path") as path,
              mock.patch.object(suite.bench, "command", command)):
            path.return_value.read_text.return_value = "Apple Mac mini (M6)\0"
            self.assertEqual(suite.main(), 0)
        self.assertEqual(calls, ["write", "read", "randread", "randwrite"])
        self.assertEqual(len(scratch), 1)
        self.assertFalse(scratch.pop().exists())
        self.assertNotIn(str(self.root), output.read_text())
        return json.loads(output.read_text())

    def compare_cli(self, *extra):
        return subprocess.run([sys.executable, suite.__file__, "compare", "--linux", "linux.json",
                               "--macos", "macos.json", *extra], cwd=self.root, check=False, capture_output=True, text=True)

    def test_four_scores_and_inclusive_gate(self):
        linux, macos = self.capture("linux"), self.capture("macos")
        proc = self.compare_cli()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        receipt = json.loads(proc.stdout)
        self.assertEqual(receipt["linux"], linux)
        self.assertEqual(receipt["macos"], macos)
        self.assertEqual(receipt["target_pct"], 112.3)
        self.assertEqual(receipt["percentages"], {"seq_read": 112.3, "seq_write": 130,
                                                  "rand_read_4k": 112.3, "rand_write_4k": 123.456})
        self.assertTrue(receipt["ok"])

    def test_no_averaging_or_rounding_up_and_failed_receipt_is_saved(self):
        linux, macos = self.capture("linux"), self.capture("macos")
        for name, baseline in macos["metrics"].items():
            with self.subTest(name=name):
                metrics = linux["metrics"] | {name: baseline * 1.122999}
                receipt = suite.compare(linux | {"metrics": metrics}, macos)
                self.assertFalse(receipt["ok"])
                self.assertEqual([k for k, ok in receipt["passed"].items() if not ok], [name])
        linux["metrics"]["rand_write_4k"] = 9000
        (self.root / "linux.json").write_text(json.dumps(linux))
        proc = self.compare_cli("-o", "receipt.json")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertEqual(json.loads((self.root / "receipt.json").read_text())["percentages"]["rand_write_4k"], 90)

    def test_no_partial_unmeasured_or_mismatched_scores(self):
        linux, macos = self.capture("linux"), self.capture("macos")
        for bad in (0, -1, True, "1", float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                suite.compare(linux | {"metrics": linux["metrics"] | {"seq_read": bad}}, macos)
        for change in ({"fio_version": "fio-3.33"}, {"cores": 8}, {"chip": "M6 Pro"}, {"jobs": {}}, {"options": {}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                suite.compare(linux | {"inputs": linux["inputs"] | change}, macos)
        for bad in (macos, linux | {"prov": "demo"}, linux | {"schema": "other"}):
            with self.assertRaises(ValueError):
                suite.compare(bad, macos)
        del linux["metrics"]["rand_read_4k"]
        (self.root / "linux.json").write_text(json.dumps(linux))
        proc = self.compare_cli()
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, "")
        self.assertIn("rand_read_4k", proc.stderr)

    def test_fio_errors_and_short_io_clean_up(self):
        for error, size, rate in ((5, 2**31, 10), (0, 2**30, 10), (0, 2**31, 0)):
            raw = json.dumps({"jobs": [{"error": error, "write": {"io_bytes": size, "bw_bytes": rate}}]})
            with mock.patch.object(suite.bench, "command", return_value=raw), self.assertRaises(ValueError):
                suite.bench.nvme(self.root, suite.JOBS)
            self.assertEqual(list(self.root.iterdir()), [])

    def test_reject_wrong_disk_and_insufficient_space_before_fio(self):
        external = plistlib.dumps({"Internal": False, "SolidState": True}).decode()
        for system, responses in (("linux", ["/dev/sda1", "sda disk"]), ("macos", ["/dev/disk2", external]),
                                  ("linux", ["/dev/nvme0n1p1", "nvme0n1 disk"])):
            with (mock.patch.object(suite.bench, "target", return_value=(system, "M6")),
                  mock.patch.object(suite.bench, "command", side_effect=responses),
                  mock.patch.object(suite.shutil, "disk_usage", return_value=mock.Mock(free=1)),
                  self.assertRaises(ValueError)):
                suite.measure(self.root)
