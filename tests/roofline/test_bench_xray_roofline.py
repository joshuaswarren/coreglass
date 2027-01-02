"""The committed xray roofline benchmark receipt (G12) holds, and a bad run cannot give a receipt that says ok."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

from coreglass import roofline, xray
from tools import bench_xray_roofline as bench

RECEIPT = bench.ROOT / "receipts/xray-roofline/receipt.json"
WORKFLOW = bench.ROOT / ".github/workflows/python-tests.yml"


def committed():
    return json.loads(RECEIPT.read_text(encoding="utf-8"))


class CommittedReceipt(unittest.TestCase):
    def test_it_names_a_clean_commit_and_passed(self):
        receipt = committed()
        self.assertEqual(receipt["schema"], bench.SCHEMA)
        self.assertRegex(receipt["tested_commit"]["commit"], r"\A[0-9a-f]{40}\Z")
        self.assertIs(receipt["tested_commit"]["modified"], False)
        self.assertEqual((receipt["ok"], receipt["failed"], bench.verdict(receipt)), (True, [], []))

    def test_it_comes_from_the_probes_in_the_tree(self):
        # A changed FLOP or byte count needs a new measurement.
        self.assertEqual(committed()["probe_sha256"][bench.SOURCE.name], hashlib.sha256(bench.SOURCE.read_bytes()).hexdigest())

    def test_the_numbers_have_units_and_follow_from_the_saved_inputs(self):
        receipt = committed()
        roofs = receipt["roofs"]
        self.assertEqual([roofs[key]["unit"] for key in ("compute", "memory", "ridge")], ["GFLOP/s", "GB/s", "FLOP/byte"])
        self.assertEqual([row["bound"] for row in receipt["measurements"]], ["memory", "compute"])
        for row in receipt["measurements"]:
            with self.subTest(kernel=row["name"]):
                saved = row["roofline_receipt"]
                again = roofline.from_receipt(saved)
                self.assertEqual(again, saved)
                self.assertAlmostEqual(saved["profile"]["F"] / 1e9, roofs["compute"]["value"])
                self.assertAlmostEqual(saved["profile"]["BW"] / 1e9, roofs["memory"]["value"])
                self.assertEqual((row["median_time"], row["floor_time"]),
                                 (bench.quantity(saved["measured_ms"], "ms"), bench.quantity(saved["floor_ms"], "ms")))
                self.assertEqual(row["achieved"]["unit"], "GFLOP/s")
                self.assertAlmostEqual(row["achieved"]["value"], saved["flops"] / saved["measured_ms"] / 1e6)
                self.assertAlmostEqual(row["roof_utilization"]["value"], 100 * again["floor_ms"] / saved["measured_ms"])

    def test_xray_reads_each_roofline_receipt_in_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            for row in committed()["measurements"]:
                path = Path(tmp) / f"{row['name']}.json"
                path.write_text(json.dumps(row["roofline_receipt"]))
                report = xray.ingest([path])
                self.assertEqual((len(report["attribution"]), report["skipped"], report["flags"]), (1, [], []))

    def test_parity_covers_both_commands_and_a_refusal(self):
        rows = committed()["exit_parity"]
        self.assertEqual([(row["command"], row["app_exit"], row["shell_exit"]) for row in rows],
                         [("roofline", 0, 0)] * 2 + [("xray", 0, 0)] * 2 + [("xray", 2, 2)])

    def test_the_suites_are_those_of_the_ci_gate(self):
        job = WORKFLOW.read_text(encoding="utf-8").split("\n  g12-parity-zero-skips:\n")[1].split("--junitxml=out/g12-parity.xml")[1]
        listed = job.split("- name:")[0].replace("\\", " ").split()
        self.assertEqual(tuple(listed), bench.SUITES)
        for path in bench.SUITES:
            self.assertIn(path, committed()["pytest"]["command"].split())


class BadRuns(unittest.TestCase):
    def test_each_bad_result_is_a_reason(self):
        def change(path, value):
            receipt = copy.deepcopy(committed())
            place = receipt
            for key in path[:-1]:
                place = place[key]
            place[path[-1]] = value
            return bench.verdict(receipt)

        for path, value in ((("tested_commit", "modified"), True), (("exit_parity", 4, "app_exit"), 0),
                            (("exit_parity", 0, "same_output"), False), (("measurements", 0, "median_time", "value"), 1e-6),
                            (("pytest", "skipped"), 1), (("pytest", "failures"), 1), (("pytest", "testcases"), 0),
                            (("pytest", "exit"), 1), (("pytest", "skip_gate_exit"), 1)):
            with self.subTest(path=path):
                self.assertEqual(len(change(path, value)), 1)

    def test_a_skipped_subtest_is_counted(self):
        junit = ET.fromstring('<testsuites><testsuite><testcase name="a"><skipped/></testcase><testcase name="b"/>'
                              "</testsuite></testsuites>")
        self.assertEqual(bench.counts(junit), {"testcases": 2, "failures": 0, "errors": 0, "skipped": 1})

    def test_a_missing_probe_is_refused(self):
        with self.assertRaises(bench.BenchError):
            bench.parse("dot 2 16 0.5\n")

    def test_a_cache_sized_array_is_refused(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ended:
            bench.main(["--mib", "1"])
        self.assertEqual(ended.exception.code, 2)

    def refused(self, tmp):
        """What the benchmark says when it does not run to a receipt."""
        out, errors = Path(tmp) / "r.json", io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertEqual(bench.main(["--checkout", tmp, "-o", str(out)]), 2)
        self.assertFalse(out.exists())
        return errors.getvalue()

    def test_a_checkout_that_changes_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            git = ["git", "-C", tmp, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
            commit = [*git, "commit", "-q", "--allow-empty", "-m", "x"]
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run(commit, check=True)
            timings = {name: (2.0, 16.0, [1.0]) for name in ("fma_peak", *bench.ROOFS, *bench.KERNELS)}
            emitted = json.dumps(committed()["measurements"][0]["roofline_receipt"])

            def suites(*_):
                subprocess.run([*commit, "--amend", "-m", "moved"], check=True)

            with mock.patch.multiple(bench, cpu_name=lambda: "CPU", measure=lambda *_: (timings, [0, 0]), run_suites=suites,
                                     parity=lambda _, __, cases: [{"emitted": emitted} for _ in cases]):
                self.assertIn("moved from", self.refused(tmp))
            (Path(tmp) / "new.py").write_text("")
            self.assertIn("has changes", self.refused(tmp))


if __name__ == "__main__":
    unittest.main()
