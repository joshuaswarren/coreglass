"""G12: the L2 roofline of a CUDA launch, from its SASS table and its measured time, and the receipt of it.

The run writes out/g12-cuda-l2-roofline.json: the report of `coreglass kernel-roofline`, with the commit that was tested. The
capture in tests/fixtures/cuda-l2 is an example made by hand, so the receipt says `demo` and is no measurement of a GPU. The
numbers below are worked out from its tables and not read from the code.
"""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui

from coreglass import kernel_roofline, sass_l2, xray
from coreglass.__main__ import build_parser

ROOT = app_runs.ROOT
FOLDER = ROOT / "tests" / "fixtures" / "cuda-l2"
FILES = {path.name: path.read_bytes() for path in sorted(FOLDER.iterdir())}
SOURCE = FILES["source.csv"].decode()
RECEIPT = ROOT / "out" / "g12-cuda-l2-roofline.json"
FLOPS = 2 * 1_048_576 + 524_288  # an FFMA is two, and the FMUL ran on half of the threads
SECTORS = 3 * 131_072 + 8_192  # two loads and a store, and the spill
BYTES = SECTORS * 32
US = 16


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=60, check=True).stdout.strip()


def edited(old, new, name="source.csv"):
    text = FILES[name].decode()
    if text.count(old) < 1:
        raise AssertionError(f"{old!r} is not in {name}")
    return {**FILES, name: text.replace(old, new).encode()}


class CudaL2RooflineReceipt(unittest.TestCase):
    def both(self, files, command, values, code):
        """What the shell gave, after a check that the app ends with the same code, text, error and file."""
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            in_app, in_shell = app_runs.both(app, port, build_parser(), Path(tmp), files, command, values)
        self.assertEqual((in_app[0], in_shell[0]), (code, code), in_shell[2])
        self.assertEqual(in_app, in_shell)
        return in_shell

    def test_the_receipt_has_the_intensity_the_bandwidth_and_the_tested_commit(self):
        RECEIPT.unlink(missing_ok=True)  # so that one of an earlier run cannot stand for this one
        # new files count too, but not those beside the code, such as the .venv of a CI job
        commit, modified = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--", "coreglass", "tests"))
        _, _, _, emitted = self.both(FILES, "kernel-roofline", {"path": "capture.json", "--emit": "out.json"}, 0)
        RECEIPT.parent.mkdir(exist_ok=True)
        RECEIPT.write_text(json.dumps({**json.loads(emitted), "commit": commit, "modified": modified}, indent=1) + "\n",
                           encoding="utf-8")

        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertRegex(receipt["commit"], r"\A[0-9a-f]{40}\Z")
        self.assertEqual(receipt["capture"]["prov"], "demo")
        row, = receipt["dispatches"]
        self.assertEqual((row["gpu_us"], row["l2_theoretical_sectors"], row["l2"]["bytes"]), (US, SECTORS, BYTES))
        self.assertAlmostEqual(row["l2"]["intensity_flops_per_byte"], FLOPS / BYTES)
        self.assertAlmostEqual(row["l2"]["achieved_gbps"], BYTES / US / 1000)
        self.assertAlmostEqual(row["achieved_gflops"], FLOPS / US / 1000)
        # 2000 GB/s of L2 allow less than the 1000 GFLOP/s peak at this intensity
        self.assertEqual(row["l2"]["ideal_roof"], "l2")
        self.assertAlmostEqual(row["l2"]["roof_gflops"], 2000 * FLOPS / BYTES)
        self.assertAlmostEqual(row["l2"]["roof_utilization_pct"], 100 * BYTES / US / 1000 / 2000)

        # xray reads the receipt that was written, commit and all
        _, out, error, _ = self.both({RECEIPT.name: RECEIPT.read_bytes()}, "xray", {"paths": [RECEIPT.name], "--json": True}, 0)
        report = json.loads(out)
        self.assertEqual((error, report["skipped"], report["tools"]), ("", [], ["coreglass:kernel-roofline"]))
        rows = {item["label"]: item for item in report["attribution"]}
        self.assertAlmostEqual(rows["axpy · L2 bandwidth"]["value"], BYTES / US / 1000)
        self.assertAlmostEqual(rows["axpy · L2 arithmetic intensity"]["value"], FLOPS / BYTES)
        self.assertEqual({item["prov"] for item in rows.values()}, {"demo"})

    def test_a_capture_that_cannot_be_counted_ends_with_2_and_the_reason(self):
        last = SOURCE.strip().splitlines()[-1]
        cases = (
            (edited("axpy_rows<float>", "axpy_rows<double>"), "and the timed launch is of"),
            (edited('"L2 Theoretical Sectors Global"', '"Other"'), "no 'L2 Theoretical Sectors Global' column"),
            (edited('"Predicated-On Thread Instructions Executed"', '"Other"'), "no 'predicated-on thread"),
            (edited('"8,192"', '"N/A"'), "'L2 Theoretical Sectors Local' is not a count"),
            (edited(last, last[:30]), "is not a count"),
            (edited('"0x70"', '"0x60"'), "0x60 is repeated"),
            (edited('"0x70"', '"line 7"'), "expected a SASS address"),
            (edited("FFMA R9", "HFMA2 R9"), "the FLOPs of HFMA2 are not known; give work_flops"),
            (edited("FFMA R9", "FFMA\0 R9"), "has a NUL byte"),
            (edited(SOURCE, SOURCE + SOURCE), "expected one kernel"),
            (edited(SOURCE, SOURCE + "\n".join(SOURCE.splitlines()[2:])), "expected one SASS table"),
            (edited(SOURCE, SOURCE + "x" * 200_000), "not a Nsight Compute CSV"),
            (edited(SOURCE, "\n".join(SOURCE.splitlines()[:3])), "with SASS rows"),
            (edited('"ncu_csv": "details.csv", ', "", "capture.json"), "ncu_source_csv needs the ncu_csv"),
            (edited('"l2_gbps": 2000', '"l2_gbps": 0', "capture.json"), "l2_gbps: expected a positive finite number"),
            (edited("gpu__time_duration.sum", "other", "details.csv"), "gpu_us: expected a positive finite number"),
        )
        for files, reason in cases:
            with self.subTest(reason=reason):
                _, _, error, emitted = self.both(files, "kernel-roofline", {"path": "capture.json", "--emit": "out.json"}, 2)
                self.assertIn(reason, error)
                self.assertIsNone(emitted)

    def test_flops_that_the_capture_gives_stand_for_operations_with_no_count(self):
        files = edited("FFMA R9", "HFMA2 R9")
        files["capture.json"] = files["capture.json"].replace(b'"ncu_csv"', b'"work_flops": 1000, "ncu_csv"')
        with tempfile.TemporaryDirectory() as tmp:
            app_runs.put(Path(tmp), files)
            row, = kernel_roofline.inspect(Path(tmp) / "capture.json")["dispatches"]
        self.assertEqual((row["l2"]["bytes"], row["l2"]["intensity_flops_per_byte"]), (BYTES, 1000 / BYTES))

    def test_double_precision_and_immediate_forms_count_as_ncu_counts_them(self):
        for opcode, flops in (("DFMA", 2), ("DADD", 1), ("DMUL.RP", 1), ("FADD32I", 1), ("FFMA.FTZ", 2),
                              ("IMAD", 0), ("FSETP.GT", 0), ("IMMA", 0), ("BMMA", 0), ("MUFU.RCP", 0), ("RED.E.ADD.F32", 0)):
            with self.subTest(opcode=opcode):
                work = sass_l2.launch_work(SOURCE.replace("FFMA R9", f"{opcode} R9"))
                self.assertEqual(work["work_flops"], flops * 1_048_576 + 524_288)

    def test_arithmetic_with_no_known_count_is_refused_and_not_counted_as_0(self):
        for opcode in ("HMMA.16816.F32", "DMMA.844", "HADD2_32I", "HMUL2.F32", "FFMA2", "FMUL2", "FADD2", "UFADD", "UFMUL",
                       "UFFMA", "FSWZADD", "HGMMA.64x256x16.F32", "QGMMA", "UTCHMMA", "FHADD", "FHFMA2", "FHMUL2"):
            with self.subTest(opcode=opcode):
                text = SOURCE.replace("FFMA R9", f"{opcode} R9")
                with self.assertRaisesRegex(ValueError, f"FLOPs of {opcode.split('.')[0]} are not known"):
                    sass_l2.launch_work(text)
                self.assertNotIn("work_flops", sass_l2.launch_work(text, count_flops=False))
        never_ran = SOURCE.replace('FMUL.FTZ R9, R9, R6","1,048,576","524,288"', 'HMMA.16816 R9, R9, R6","1,048,576","0"')
        self.assertNotEqual(never_ran, SOURCE)
        self.assertEqual(sass_l2.launch_work(never_ran)["work_flops"], 2 * 1_048_576)

    def test_what_ncu_and_the_compiler_write_is_read(self):
        whole = sass_l2.launch_work(SOURCE)
        for old, new in (("S2R R0, SR_TID.X", "@!PT LDS.B RZ, [RZ]"), (SOURCE, SOURCE + "==PROF== Report: x.ncu-rep\n"),
                         ('"0x40"', '==PROF== a,"b\n"0x40"')):
            with self.subTest(new=new[-30:]):
                self.assertEqual(sass_l2.launch_work(SOURCE.replace(old, new)), whole)
        self.assertTrue(sass_l2.same_kernel("void f<float>(float *, int)", "void f<float>(float*,int)"))
        self.assertFalse(sass_l2.same_kernel("void f(float*)", "void g(float*)"))

    def test_a_native_export_with_no_local_column_says_so(self):
        # public output of Nsight Compute, cited in tests/fixtures/ncu-source-hgt-NOTICE.txt
        hgt = (FOLDER.parent / "receipts" / "ncu-source-hgt.csv").read_text(encoding="utf-8")
        self.assertEqual(sass_l2.launch_work(hgt)["l2_scope"], "global only, local not captured")
        with tempfile.TemporaryDirectory() as tmp:
            app_runs.put(Path(tmp), edited('"L2 Theoretical Sectors Local"', '"Other"'))
            report = kernel_roofline.inspect(Path(tmp) / "capture.json")
        self.assertEqual(report["dispatches"][0]["l2"]["bytes"], BYTES - 8_192 * 32)
        self.assertIn("(global only, local not captured)", kernel_roofline.describe(report))

    def test_the_l2_numbers_of_a_measured_capture_are_modeled(self):
        report = kernel_roofline.inspect(FOLDER / "capture.json")
        capture = report["capture"]
        for prov, calibration, expected in (("measured", "measured", "modeled"), ("replay", "measured", "replay"),
                                            ("measured", "demo", "demo")):
            with self.subTest(prov=prov, calibration=calibration), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "capture.json"
                path.write_text(json.dumps({**capture, "prov": prov,
                                            "calibration": {**capture["calibration"], "prov": calibration}}), encoding="utf-8")
                self.assertEqual(kernel_roofline.inspect(path)["dispatches"][0]["l2"]["prov"], expected)
                rows = [row for row in xray.load_report(path)["attribution"] if "L2" in row["label"]]
                self.assertEqual([row["prov"] for row in rows], [expected] * 2)

    def test_a_capture_with_an_unread_source_page_is_no_report(self):
        row = {"name": "a", "workload": "a", "source": "a", "work_flops": 1, "gpu_us": 1, "ncu_source_csv": "source.csv"}
        with self.assertRaisesRegex(ValueError, "resolve native counter inputs"):
            kernel_roofline.analyze({**json.loads(FILES["capture.json"]), "dispatches": [row]})

    def test_more_than_the_l2_roof_points_to_l1(self):
        doc = kernel_roofline.inspect(FOLDER / "capture.json")["capture"]
        doc["calibration"]["l2_gbps"] = 100
        self.assertIn("% of ideal); L1 may serve some of these sectors", kernel_roofline.describe(kernel_roofline.analyze(doc)))

    def test_a_launch_with_no_l2_traffic_has_a_bandwidth_of_0_and_no_intensity(self):
        text = SOURCE.replace("131,072", "0").replace("8,192", "0")
        with tempfile.TemporaryDirectory() as tmp:
            app_runs.put(Path(tmp), {**FILES, "source.csv": text.encode()})
            report = kernel_roofline.inspect(Path(tmp) / "capture.json")
        point = report["dispatches"][0]["l2"]
        self.assertEqual((point["achieved_gbps"], point["intensity_flops_per_byte"], point["ideal_roof"]), (0, None, "compute"))
        self.assertIn("0 GB/s, compute roof", kernel_roofline.describe(report))

    def test_the_l2_roof_is_no_physical_bound_to_gate_on(self):
        report = kernel_roofline.inspect(FOLDER / "capture.json")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            seen = xray.load_report(path)
        self.assertEqual([row["label"] for row in seen["headroom"]], ["axpy · dram roof"])


if __name__ == "__main__":
    unittest.main()
