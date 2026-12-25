"""ane-energy: engine energy from the IOReport counters of macOS, read without root (Workbook #334)."""

import contextlib
import copy
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import test_app_checks as tac
import test_gui_parity as gui

from coreglass import ane_energy, app_energy, app_tools, remote
from coreglass.__main__ import build_parser, main

# Channel names, units and changes of an M1 Ultra in a 4 s window. The ANE did not run.
ULTRA = [
    ("DIE_0_EACC_CPU0", "mJ", 268), ("DIE_0_EACC_CPU1", "mJ", 247), ("DIE_0_EACC_CPM", "mJ", 257), ("DIE_0_EACC_CPU", "mJ", 772),
    ("DIE_0_PACC0_CPU", "mJ", 14778), ("DIE_0_PACC1_CPU", "mJ", 5259), ("DIE_0_CPU Energy", "mJ", 20808),
    ("DIE_1_CPU Energy", "mJ", 1806), ("PCPUDTL0e", "mJ", 3771), ("GPU0_0", "mJ", 195519), ("GPU SRAM0_0", "mJ", 0),
    ("ANE0_0", "mJ", 0), ("DRAM0_0", "mJ", 20333), ("ANE0_1", "mJ", 0), ("DRAM0_1", "mJ", 20311),
    ("PCIe Port 0 Energy", "uJ", 0), ("GPU Energy", "nJ", 196065949580),
]


def receipt(channels=ULTRA, **extra):
    return {"schema": ane_energy.SCHEMA, "chip": "Apple M1 Ultra", "macos": "26.6.2", "euid": 501, "seconds": 4.0, "run": None,
            "channels": [{"name": n, "unit": u, "change": c} for n, u, c in channels], **extra}


def ran(ane0=2807, ane1=1, **extra):
    """The same Mac with work on the ANE: the change of `ANE0_0` and `ANE0_1`."""
    changes = {"ANE0_0": ane0, "ANE0_1": ane1}
    return receipt([(n, u, changes.get(n, c)) for n, u, c in ULTRA], **extra)


class Report(unittest.TestCase):
    def test_each_engine_is_counted_once(self):
        report = ane_energy.check(ran())
        joules = {k: round(e["joules"], 3) for k, e in report["engines"].items()}
        self.assertEqual(joules, {"ane": 2.808, "cpu": 22.614, "gpu": 196.066, "dram": 40.644})
        self.assertAlmostEqual(report["engines"]["ane"]["watts"], 0.702)
        self.assertEqual([c["name"] for c in report["engines"]["gpu"]["channels"]], ["GPU Energy"])
        self.assertEqual((report["ok"], report["root"]), (True, False))

    def test_the_gpu_channel_in_mj_is_used_when_it_is_the_only_one(self):
        report = ane_energy.check(receipt([row for row in ULTRA if row[0] != "GPU Energy"]))
        self.assertAlmostEqual(report["engines"]["gpu"]["joules"], 195.519)

    def test_a_summary_that_is_there_twice_in_mj_and_nj_is_used_once(self):
        """Select the more precise reading, whichever unit comes first."""
        rest = [row for row in ULTRA if row[0] != "GPU Energy"]
        gpu_rows = [("GPU Energy", "mJ", 196_066), ("GPU Energy", "nJ", 196_065_949_580)]
        for ordered in (gpu_rows, gpu_rows[::-1]):
            gpu = ane_energy.check(receipt(rest + ordered))["engines"]["gpu"]
            self.assertAlmostEqual(gpu["joules"], 196.06594958)
            self.assertEqual(gpu["step_joules"], 1e-9)
            self.assertEqual(len(gpu["channels"]), 1)

    def test_a_chip_with_one_die(self):
        report = ane_energy.check(receipt([("CPU Energy", "mJ", 10), ("GPU Energy", "nJ", 5_000_000), ("ANE", "mJ", 7), ("DRAM", "mJ", 3)]))
        self.assertEqual([round(e["joules"], 6) for e in report["engines"].values()], [0.007, 0.01, 0.005, 0.003])

    def test_a_total_is_not_added_to_its_parts(self):
        rows = [(f"{name}{part}", "mJ", joules) for name in ("ANE", "DRAM") for part, joules in (("", 3), ("0", 1), ("1", 2))]
        report = ane_energy.check(receipt([*rows, ("CPU Energy", "mJ", 3), ("DIE_0_CPU Energy", "mJ", 3)]))
        self.assertEqual([report["engines"][k]["joules"] for k in ("ane", "dram", "cpu")], [0.003] * 3)

    def test_an_engine_without_a_channel_is_not_captured_and_not_0(self):
        report = ane_energy.check(receipt([("CPU Energy", "mJ", 10)]))
        self.assertEqual([f["kind"] for f in report["findings"]], ["ane-not-captured"])
        self.assertIsNone(report["engines"]["ane"]["joules"])
        self.assertIn("ANE  not captured", ane_energy.describe(report))

    def test_an_idle_ane_is_a_finding_only_when_the_work_was_meant_for_it(self):
        self.assertTrue(ane_energy.check(receipt())["ok"])
        self.assertIn("ANE  below one step of the counter (0.001 J)", ane_energy.describe(ane_energy.check(receipt())))
        self.assertEqual([f["kind"] for f in ane_energy.check(receipt(), expect_ane=True)["findings"]], ["ane-idle"])
        self.assertTrue(ane_energy.check(ran(), expect_ane=True)["ok"])

    def test_a_counter_that_went_back_gives_no_energy(self):
        report = ane_energy.check(ran(ane0=-5), expect_ane=True)
        self.assertEqual([f["kind"] for f in report["findings"]], ["counter-went-back"])
        self.assertIsNone(report["engines"]["ane"]["joules"])

    def test_a_command_that_failed_is_a_finding_and_a_script_is_shown_by_its_first_line(self):
        report = ane_energy.check(ran(run={"command": "swift - <<EOF\nlet x = 1\nEOF", "status": 1}))
        self.assertEqual([f["kind"] for f in report["findings"]], ["run-failed"])
        self.assertIn("  command: swift - <<EOF …\n", ane_energy.describe(report))

    def test_bad_input_is_refused(self):
        for edit in (lambda d: d.update(schema="x"), lambda d: d.update(seconds=0), lambda d: d.update(seconds=float("nan")),
                     lambda d: d.update(euid=True), lambda d: d.update(channels=[]), lambda d: d.update(channels={}),
                     lambda d: d.update(run={"command": "x"}), lambda d: d.update(run={"command": "x", "status": "0"}),
                     lambda d: d["channels"][0].update(change=1.5), lambda d: d["channels"][0].pop("unit"),
                     lambda d: d["channels"][0].update(unit=[]),
                     lambda d: [c.update(unit="cal") for c in d["channels"] if c["name"] == "ANE0_0"]):
            doc = copy.deepcopy(ran())
            edit(doc)
            with self.subTest(str(doc)[:160]), self.assertRaises(ValueError):
                ane_energy.check(doc)


class Capture(unittest.TestCase):
    def capture(self, *args, code=0, out="", err=""):
        with mock.patch.object(remote, "ssh", return_value=subprocess.CompletedProcess([], code, out, err)) as ssh:
            return ane_energy.capture(*args), ssh

    def test_the_command_reaches_the_mac_as_one_argument(self):
        doc, ssh = self.capture("some-mac", 2, "echo 'a b'; true", out=json.dumps(ran()))
        self.assertEqual(doc, ran())
        self.assertEqual(ssh.call_args.args, ({"name": "some-mac", "ssh": "some-mac"}, """python3 - 2 'echo '"'"'a b'"'"'; true'""",
                                              ane_energy.PROBE))
        self.assertIsNone(ssh.call_args.kwargs["timeout"])  # the command takes as long as it takes

    def test_a_probe_that_failed_is_an_error_and_not_an_empty_receipt(self):
        for code, out, err, message in ((1, "", "x\nno IOReport on this machine", "no IOReport"), (0, "", "", "status 0"),
                                        (0, "Welcome!", "", "some-mac: the answer is not a receipt: 'Welcome!'")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.capture("some-mac", 2, code=code, out=out, err=err)
        with (mock.patch.object(remote, "ssh", side_effect=subprocess.TimeoutExpired("ssh", 62)),
              self.assertRaisesRegex(ValueError, "some-mac: no answer in 62 s")):
            ane_energy.capture("some-mac", 2)

    def test_a_window_out_of_range_is_refused(self):
        for seconds in (0, -1, 3601, float("nan")):
            with self.subTest(seconds), self.assertRaises(ValueError):
                self.capture("some-mac", seconds)

    @unittest.skipIf(sys.platform == "darwin", "this machine has IOReport")
    def test_the_probe_names_what_is_missing_on_a_machine_without_ioreport(self):
        done = subprocess.run([sys.executable, "-", "0.1"], input=ane_energy.PROBE, capture_output=True, text=True,
                              timeout=60, check=False)
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn("no IOReport on this machine", done.stderr)


class Command(unittest.TestCase):
    def run_cli(self, *args):
        out, err, code = io.StringIO(), io.StringIO(), 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                main(["ane-energy", *map(str, args)])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_a_saved_receipt_reads_as_the_capture_did(self):
        done = subprocess.CompletedProcess([], 0, json.dumps(ran()), "")
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(remote, "ssh", return_value=done):
            path = Path(folder) / "r.json"
            live = self.run_cli("--host", "some-mac", "--save", path, "--json")
            self.assertEqual((live[0], json.loads(path.read_text())), (0, ran()))
            self.assertEqual(self.run_cli(path, "--json"), live)
            path.write_text(json.dumps(receipt()))
            self.assertEqual([self.run_cli(path)[0], self.run_cli(path, "--expect-ane")[0]], [0, 1])

    def test_options_that_do_not_go_together_exit_2(self):
        for args in ((), ("r.json", "--host", "x"), ("r.json", "--seconds", 1), ("r.json", "--run", "x"), ("r.json", "--save", "y"),
                     ("--host", "x", "--save", "/no/such/folder/r.json"), ("no-such.json",)):
            with self.subTest(args):
                self.assertEqual(self.run_cli(*args)[0], 2)


class App(unittest.TestCase):
    finish, run_form = gui.Runner.finish, tac.Form.run_form

    def test_no_option_is_folded_away_and_the_form_gives_the_report_of_the_command(self):
        (card,) = app_energy.SCREENS[0]["cards"]
        self.assertEqual(set(card["fields"]), set(app_tools.options(dict(app_tools.leaves(build_parser()))["ane-energy"])))
        done = self.run_form("ane-energy", tac.Form.doc(receipt()), **{"--json": True, "--expect-ane": True})
        self.assertEqual((done["code"], done["errors"], done["json"]),
                         (1, "", tac.json_copy(ane_energy.check(receipt(), expect_ane=True))))

    @unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
    def test_the_view_shows_the_ane_first_and_never_a_0_for_what_was_not_measured(self):
        reports = [tac.json_copy(r) for r in (
            ane_energy.check(ran(run={"command": tac.BAD, "status": 0})), ane_energy.check(receipt(), expect_ane=True),
            ane_energy.check(receipt([("CPU Energy", "mJ", 10)])))]
        busy, idle, missing = gui.rendered(reports)
        tac.View.assert_calm(self, busy)
        self.assertEqual(tac.tiles(busy)[0], ("2.808 J", "Neural Engine · 0.702 W", False))
        self.assertNotIn(tac.BAD, busy)
        tac.View.assert_whole(self, reports[1], idle)
        self.assertEqual(tac.tiles(idle)[0], ("below 0.001 J", "Neural Engine", True))
        self.assertEqual(tac.tiles(missing)[0], ("not captured", "Neural Engine", True))


class Traffic(unittest.TestCase):
    """What the ANE read and wrote, from the group "AMC Stats"."""

    @staticmethod
    def traffic(*rows):
        return ane_energy.check(receipt(traffic=[{"name": n, "unit": u, "change": c} for n, u, c in rows]))["ane_traffic"]

    def test_both_families_of_names(self):
        ultra = self.traffic(("ANE0 DCS RD", "B", 5), ("ANE1 DCS RD", "B", 2), ("ANE0 DCS WR", "B", 3), ("ANE0 RD", "B", 9), ("ANE1 WR", "B", 4))
        self.assertEqual([ultra[k] for k in ("dram_read", "dram_written", "fabric_read", "fabric_written")], [7, 3, 9, 4])
        single = self.traffic(("ANE DCS RD", "B", 5), ("ANE DCS WR", "B", 3), ("ANE NRT AF RD", "B", 9), ("ANE NRT AF WR", "B", 4))
        self.assertEqual([single[k] for k in ("dram_read", "dram_written", "fabric_read", "fabric_written")], [5, 3, 9, 4])

    def test_other_counters_are_left_out_and_a_missing_one_is_not_0(self):
        found = self.traffic(("ANE DCS RD", "events", 5), ("ANE DCS RD+WR", "B", 5), ("GFX DCS RD", "B", 5), ("ANE DCS WR", "B", 0))
        self.assertEqual((found["dram_read"], found["dram_written"], found["fabric_read"]), (None, 0, None))

    def test_a_receipt_without_the_counters_stays_valid(self):
        report = ane_energy.check(receipt())
        self.assertTrue(report["ok"])
        self.assertIn("ANE in DRAM: read not captured, written not captured", ane_energy.describe(report))

    def test_a_counter_that_went_back(self):
        report = ane_energy.check(receipt(traffic=[{"name": "ANE DCS RD", "unit": "B", "change": -1}]))
        self.assertEqual([f["kind"] for f in report["findings"]], ["counter-went-back"])
        self.assertIsNone(report["ane_traffic"]["dram_read"])

    def test_a_reset_discards_only_its_direction_across_all_dies(self):
        rows = [("ANE0 DCS RD", -1), ("ANE1 DCS RD", 3_000_000),
                ("ANE0 DCS WR", 5_000_000), ("ANE0 RD", 7_000_000), ("ANE1 WR", 9_000_000)]
        report = ane_energy.check(receipt(traffic=[{"name": n, "unit": "B", "change": v} for n, v in rows]))
        traffic = report["ane_traffic"]
        self.assertEqual([traffic[k] for k in ("dram_read", "dram_written", "fabric_read", "fabric_written")],
                         [None, 5_000_000, 7_000_000, 9_000_000])
        self.assertEqual([f["kind"] for f in report["findings"]], ["counter-went-back"])
        self.assertFalse(report["ok"])
        self.assertIn("ANE in DRAM: read not captured, written 5 MB", ane_energy.describe(report))
        self.assertIn("ANE on the fabric: read 7 MB, written 9 MB", ane_energy.describe(report))
        if shutil.which("node"):
            page, = gui.rendered([report])
            cells = tac.cells(page)
            at = cells.index("fabric") - 3
            self.assertEqual(cells[at:at + 6], ["DRAM", "not captured", "5 MB", "fabric", "7 MB", "9 MB"])


    def test_damaged_rows_are_refused(self):
        for bad in ({}, None, [1], [{"name": "ANE DCS RD", "unit": "B"}], [{"name": "ANE DCS RD", "unit": "B", "change": 1.5}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ane_energy.check(receipt(traffic=bad))

    def test_a_measured_run_from_the_receipt_to_the_page(self):
        report = ane_energy.inspect(Path(__file__).parent / "fixtures/ane/energy-m1-ultra.json", expect_ane=True)
        self.assertTrue(report["ok"])
        self.assertAlmostEqual(report["engines"]["ane"]["joules"], 0.376)
        self.assertEqual(len(report["ane_traffic"]["channels"]), 8)
        self.assertIn("ANE in DRAM: read 2,475 MB, written 549.9 MB", ane_energy.describe(report))
        if shutil.which("node"):
            (page,) = gui.rendered([report])
            self.assertIn("memory traffic of the Neural Engine", page)
            self.assertIn("2475 MB", page)


if __name__ == "__main__":
    unittest.main()


class ChangeRange(unittest.TestCase):
    def test_a_change_past_the_float_range_is_refused_by_name(self):
        # a whole number past float conversion raises OverflowError inside the
        # engine sum, not a named answer; the intake refuses it instead
        for change in (10 ** 400, -(10 ** 400), 2 ** 53, -(2 ** 53)):
            with self.assertRaises(ValueError) as seen:
                ane_energy.check({"schema": ane_energy.SCHEMA, "chip": "m6", "macos": "26.2",
                                  "euid": 501, "seconds": 1.0,
                                  "channels": [{"name": "ANE", "unit": "mJ", "change": change}]})
            self.assertIn("past the float range", str(seen.exception))

    def test_the_largest_legal_change_is_accepted_and_converts_exactly(self):
        report = ane_energy.check({"schema": ane_energy.SCHEMA, "chip": "m6", "macos": "26.2",
                                   "euid": 501, "seconds": 1.0,
                                   "channels": [{"name": "ANE", "unit": "mJ", "change": 2 ** 53 - 1}]})
        self.assertEqual(report["engines"]["ane"]["joules"], (2 ** 53 - 1) * 1e-3)
