"""G12: negative tests proving the xray SASS L2 roofline analyzer fails closed on truncated SASS and missing SASS fields."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui

from coreglass import kernel_roofline, sass_l2
from coreglass.__main__ import build_parser

ROOT = app_runs.ROOT
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "cuda-l2"
FIXTURE_FILES = {path.name: path.read_bytes() for path in sorted(FIXTURE_DIR.iterdir())}
SOURCE = FIXTURE_FILES["source.csv"].decode("utf-8")
HGT_SOURCE = (ROOT / "tests" / "fixtures" / "receipts" / "ncu-source-hgt.csv").read_text(encoding="utf-8")
LINES = SOURCE.strip().splitlines()
LAST = LINES[-1]


def _with_source(source_text: str) -> dict[str, bytes]:
    return {**FIXTURE_FILES, "source.csv": source_text.encode("utf-8")}


def _run_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "coreglass", *args],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


class test_truncated_sass_fails(unittest.TestCase):
    """Truncated SASS tables and missing SASS fields must fail closed and exit non-zero."""

    def test_intact_sass_fixture_succeeds_as_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            app_runs.put(work, FIXTURE_FILES)
            out_path = work / "report.json"
            proc = _run_cli("kernel-roofline", str(work / "capture.json"), "--emit", str(out_path), cwd=ROOT)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out_path.is_file())
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertGreater(report["dispatches"][0]["l2"]["achieved_gbps"], 0)
            self.assertGreater(report["dispatches"][0]["l2"]["intensity_flops_per_byte"], 0)

            xray_proc = _run_cli("xray", str(out_path), "--json", cwd=ROOT)
            self.assertEqual(xray_proc.returncode, 0, xray_proc.stderr)
            xray_report = json.loads(xray_proc.stdout)
            self.assertEqual(xray_report["skipped"], [])
            self.assertEqual(xray_report["tools"], ["coreglass:kernel-roofline"])

    def test_missing_sass_fields_and_truncated_rows_fail_analyzer_and_exit_nonzero(self):
        hgt_lines = HGT_SOURCE.strip().splitlines()
        hgt_kernel = hgt_lines[0].split('","', 1)[1].split('"', 1)[0]
        hgt_details = FIXTURE_FILES["details.csv"].decode("utf-8").replace(
            "void axpy_rows<float>(float*, const float*, float)", hgt_kernel
        )
        # Cut off the last row of a 66-column export after the L2 Global column (missing trailing fields).
        hgt_truncated_row = "\n".join(hgt_lines[:-1] + [",".join(hgt_lines[-1].split(",")[:25])]) + "\n"

        cases = (
            ("missing Source header column", SOURCE.replace('"Source"', '"Other"'), FIXTURE_FILES,
             "has no 'Source' column"),
            ("missing Predicated-On Thread Instructions column",
             SOURCE.replace('"Predicated-On Thread Instructions Executed"', '"Other"'), FIXTURE_FILES,
             "no 'predicated-on thread instructions executed' column"),
            ("missing L2 Theoretical Sectors Global column",
             SOURCE.replace('"L2 Theoretical Sectors Global"', '"Other"'), FIXTURE_FILES,
             "no 'L2 Theoretical Sectors Global' column"),
            ("truncated row missing instruction and counts",
             "\n".join([*LINES[:-1], '"0x70"']) + "\n", FIXTURE_FILES,
             "expected a SASS address and instruction"),
            ("missing SASS instruction text",
             "\n".join([*LINES[:-1], '"0x70","","1,048,576","1,048,576","131,072","131,072","0","0"']) + "\n",
             FIXTURE_FILES, "expected a SASS address and instruction"),
            ("missing SASS address",
             "\n".join([*LINES[:-1], '"","STG.E [R4.64], R9","1,048,576","1,048,576","131,072","131,072","0","0"']) + "\n",
             FIXTURE_FILES, "expected a SASS address and instruction"),
            ("truncated mid-row missing count fields",
             "\n".join([*LINES[:-1], '"0x70","STG.E [R4.64], R9","1,048,576"']) + "\n", FIXTURE_FILES,
             "is not a count"),
            ("empty global L2 sector count field",
             SOURCE.replace('"0x70","STG.E [R4.64], R9","1,048,576","1,048,576","131,072"',
                            '"0x70","STG.E [R4.64], R9","1,048,576","1,048,576",""'),
             FIXTURE_FILES, "'L2 Theoretical Sectors Global' is not a count"),
            ("empty predicated thread count field",
             SOURCE.replace('"0x40","FFMA R9, R8, R7, R9","1,048,576","1,048,576"',
                            '"0x40","FFMA R9, R8, R7, R9","1,048,576",""'),
             FIXTURE_FILES, "'predicated-on thread instructions executed' is not a count"),
            ("unclosed quote at EOF on last SASS field",
             SOURCE.rstrip("\n")[:-1], FIXTURE_FILES,
             "not a Nsight Compute CSV"),
            ("trailing lone quote on new line at EOF",
             SOURCE.rstrip("\n") + '\n"', FIXTURE_FILES,
             "not a Nsight Compute CSV"),
            ("truncated before any SASS rows (header only)",
             "\n".join(LINES[:3]) + "\n", FIXTURE_FILES,
             "expected a named kernel with SASS rows"),
            ("truncated before table header (kernel banner only)",
             "\n".join(LINES[:2]) + "\n", FIXTURE_FILES,
             "expected a named kernel with SASS rows"),
            ("empty SASS source page", "", FIXTURE_FILES,
             "expected a named kernel with SASS rows"),
            ("truncated trailing fields after L2 Global on 66-column export",
             hgt_truncated_row, {**FIXTURE_FILES, "details.csv": hgt_details.encode("utf-8")},
             "expected 66 fields in SASS row, got 24"),
            ("column-shifted SASS row from unquoted comma in instruction",
             SOURCE.replace('"STG.E [R4.64], R9"', 'STG.E [R4.64], R9'), FIXTURE_FILES,
             "expected 8 fields in SASS row, got 9"),
        )

        for label, bad_source, base_files, expected_error in cases:
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, expected_error):
                    sass_l2.launch_work(bad_source)

                with tempfile.TemporaryDirectory() as tmp:
                    work = Path(tmp)
                    app_runs.put(work, {**base_files, "source.csv": bad_source.encode("utf-8")})
                    with self.assertRaisesRegex(ValueError, expected_error):
                        kernel_roofline.inspect(work / "capture.json")

                    out_path = work / "out.json"
                    proc = _run_cli("kernel-roofline", str(work / "capture.json"), "--emit", str(out_path), cwd=ROOT)
                    self.assertNotEqual(proc.returncode, 0, f"{label}: CLI unexpectedly exited 0")
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertIn(expected_error, proc.stderr)
                    self.assertFalse(out_path.exists(), f"{label}: partial receipt should not be emitted")

    def test_xray_cli_and_app_exit_nonzero_on_truncated_sass_and_missing_fields(self):
        truncated_capture = _with_source("\n".join([*LINES[:-1], LAST[:30]]) + "\n")
        missing_col_capture = _with_source(SOURCE.replace('"L2 Theoretical Sectors Global"', '"Other"'))

        parser = build_parser()
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            # kernel-roofline app/shell parity on truncated SASS and missing SASS column
            for label, files, reason in (
                ("truncated SASS row", truncated_capture, "is not a count"),
                ("missing L2 Global column", missing_col_capture, "no 'L2 Theoretical Sectors Global' column"),
            ):
                with self.subTest(command="kernel-roofline", case=label):
                    in_app, in_shell = app_runs.both(
                        app, port, parser, Path(tmp), files, "kernel-roofline",
                        {"path": "capture.json", "--emit": "out.json"},
                    )
                    self.assertEqual((in_app[0], in_shell[0]), (2, 2), in_shell[2])
                    self.assertEqual(in_app, in_shell)
                    self.assertIn(reason, in_shell[2])
                    self.assertIsNone(in_shell[3])

            # xray directly on truncated standalone SASS Source CSVs (header only, cut-off row, missing fields)
            xray_bad_sources = {
                "header-only.csv": ("\n".join(LINES[:3]) + "\n").encode("utf-8"),
                "cut-off-row.csv": ("\n".join(LINES[:3]) + '\n"0x10","LDG.E R8').encode("utf-8"),
                "missing-counts.csv": ("\n".join(LINES[:3]) + '\n"0x10","LDG.E R8, [R2.64]","",""').encode("utf-8"),
            }
            for name, payload in xray_bad_sources.items():
                with self.subTest(command="xray", case=name):
                    in_app, in_shell = app_runs.both(
                        app, port, parser, Path(tmp), {name: payload}, "xray",
                        {"paths": [name], "--json": True},
                    )
                    self.assertEqual((in_app[0], in_shell[0]), (2, 2), in_shell[2])
                    self.assertEqual(in_app, in_shell)
                    report = json.loads(in_shell[1])
                    self.assertEqual(report["attribution"], [])
                    self.assertEqual(len(report["skipped"]), 1)
                    self.assertIn("unrecognized receipt format", report["skipped"][0]["error"])

            # xray on a kernel-roofline receipt with missing or malformed SASS-derived fields
            base_receipt = kernel_roofline.inspect(FIXTURE_DIR / "capture.json")["capture"]
            bad_missing_flops = json.loads(json.dumps(base_receipt))
            del bad_missing_flops["dispatches"][0]["work_flops"]
            bad_null_sectors = json.loads(json.dumps(base_receipt))
            bad_null_sectors["dispatches"][0]["l2_theoretical_sectors"] = None
            bad_unresolved = json.loads(json.dumps(base_receipt))
            bad_unresolved["dispatches"][0]["ncu_source_csv"] = "source.csv"

            for name, doc, expected_error in (
                ("missing-work-flops.json", bad_missing_flops, "work_flops: expected a nonnegative finite number"),
                ("null-l2-sectors.json", bad_null_sectors, "l2_theoretical_sectors: expected a nonnegative finite number"),
                ("unresolved-source-csv.json", bad_unresolved, "resolve native counter inputs"),
            ):
                with self.subTest(command="xray", case=name):
                    in_app, in_shell = app_runs.both(
                        app, port, parser, Path(tmp), {name: json.dumps(doc).encode("utf-8")}, "xray",
                        {"paths": [name], "--json": True},
                    )
                    self.assertEqual((in_app[0], in_shell[0]), (2, 2), in_shell[2])
                    self.assertEqual(in_app, in_shell)
                    report = json.loads(in_shell[1])
                    self.assertEqual(report["attribution"], [])
                    self.assertEqual(len(report["skipped"]), 1)
                    self.assertIn(expected_error, report["skipped"][0]["error"])


if __name__ == "__main__":
    unittest.main()
