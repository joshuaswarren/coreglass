"""split_crossover: the ANE-prefill vs GPU-decode narrow-vs-wide crossover, joined from two roofline receipts (Workbook #5 / combination 11)."""
import argparse
import json
import os
import tempfile
import unittest

from coreglass import split_crossover as sc


def calib(name, F, BW):
    return {"name": name, "F": F, "BW": BW}


def model_receipt(name, F, BW):
    """A model-roofline receipt as `roofline --model --json --emit` writes it, with the
    per-phase flops/bytes the report carries."""
    return {"schema": "coreglass/model-roofline/v1",
            "profile": calib(name, F, BW),
            "prefill": {"flops": 2 * 100e6 * 8192, "bytes": 200e6 + 1e9},
            "decode": {"flops": 2 * 100e6, "bytes": 200e6 + 1e6}}


ANE = model_receipt("Apple ANE (neural)", 9.0e12, 60e9)
GPU = model_receipt("Apple M5 Max GPU", 65e12, 560e9)


class Crossover(unittest.TestCase):
    def test_prefill_and_decode_favor_different_engines(self):
        """Wide phase (prefill): the high-FLOP/s GPU wins. Narrow phase (decode): the ANE keeps
        the KV plane in its own resident surfaces (the #709 zero-copy map), so the ANE side's
        decode receipt counts the bytes it actually moves -- and at that working set its floor
        beats the GPU's whole-cache read."""
        ane_resident = dict(ANE, decode={"flops": ANE["decode"]["flops"], "bytes": 8e6})
        r = sc.crossover(ane_resident, GPU)
        self.assertEqual(r["floors"]["prefill"]["winner"], "Apple M5 Max GPU")
        self.assertEqual(r["floors"]["decode"]["winner"], "Apple ANE (neural)")
        self.assertEqual(r["crossover_engine"], "Apple ANE (neural)")
        kinds = [f["kind"] for f in r["findings"]]
        self.assertIn("split-favored", kinds)
        self.assertIn("modeled-only", kinds)
        self.assertEqual(r["prov"], "modeled")

    def test_same_shape_both_won_by_one_engine_is_no_split(self):
        """A big-context prefill is compute-bound everywhere: one engine wins both phases and the
        report says a split buys nothing instead of inventing one."""
        wide = model_receipt("Apple ANE (neural)", 9.0e12, 60e9)
        wide["prefill"]["bytes"] = 1e12  # enormous traffic: both phases memory-bound on the same side
        r = sc.crossover(wide, GPU)
        self.assertIn("no-split", [f["kind"] for f in r["findings"]])
        self.assertEqual(r["floors"]["prefill"]["winner"], "Apple M5 Max GPU")
        self.assertEqual(r["floors"]["decode"]["winner"], "Apple M5 Max GPU")
        self.assertEqual(r["crossover_engine"], "Apple M5 Max GPU")
        # No measured legs and a no-split finding: the modeled placement promises nothing, so ok is False.
        self.assertIs(r["ok"], False)
        self.assertEqual(r["prov"], "modeled")

    def test_identical_engine_names_refuse(self):
        with self.assertRaises(sc.CrossoverError) as raised:
            sc.crossover(ANE, model_receipt("Apple ANE (neural)", 9.0e12, 60e9))
        self.assertIn("compares two engines", str(raised.exception))

    def test_missing_phases_leave_the_report_honest(self):
        """A side whose receipt carries no decode rows cannot produce a floor; the phase is
        absent, not guessed."""
        half = {"schema": "coreglass/model-roofline/v1", "profile": calib("Apple ANE (neural)", 9e12, 60e9),
                "prefill": ANE["prefill"], "decode": ANE["decode"]}
        r = sc.crossover(half, GPU)
        self.assertIn("prefill", r["floors"])
        self.assertIn("decode", r["floors"])

    def test_measured_legs_are_the_referee(self):
        """With real run legs the report names the measured winner and flags disagreement with
        the modeled pick; the split leg vs the best solo sum decides the speedup claim."""
        ane_resident = dict(ANE, decode={"flops": ANE["decode"]["flops"], "bytes": 8e6})
        measured = {"prefill_ms": {"Apple M5 Max GPU": 120.0, "Apple ANE (neural)": 340.0},
                    "decode_ms": {"Apple M5 Max GPU": 22.0, "Apple ANE (neural)": 9.0},
                    "_split_ms": 134.0}
        r = sc.crossover(ane_resident, GPU, measured=measured)
        kinds = [f["kind"] for f in r["findings"]]
        self.assertIn("measured-prefill", kinds)
        self.assertIn("measured-decode", kinds)
        self.assertEqual(r["prov"], "measured+modeled")
        # The cross-engine 129 ms is not a solo baseline; GPU wins at 142 ms.
        (win,) = [f for f in r["findings"] if f["kind"] == "split-measured-win"]
        self.assertIn("single-engine sum 142 ms (1.060x)", win["detail"])
        self.assertIs(r["ok"], True)
        for elapsed in (142.0, 143.0):
            with self.subTest(elapsed=elapsed):
                report = sc.crossover(ane_resident, GPU, measured=dict(measured, _split_ms=elapsed))
                self.assertNotIn("split-measured-win", [f["kind"] for f in report["findings"]])

    def test_measured_split_needs_both_phases_on_the_same_engine(self):
        measured = {"prefill_ms": {"ANE": 20}, "decode_ms": {"GPU": 5}, "_split_ms": 1}
        report = sc.crossover(ANE, GPU, measured=measured)
        self.assertNotIn("split-measured-win", [f["kind"] for f in report["findings"]])

        # A valid measured baseline does not depend on having modeled floors.
        measured["decode_ms"]["ANE"] = 40
        report = sc.crossover({"profile": ANE["profile"]}, GPU, measured=measured)
        self.assertFalse(report["floors"])
        (win,) = [f for f in report["findings"] if f["kind"] == "split-measured-win"]
        self.assertIn("single-engine sum 60 ms", win["detail"])

    def test_invalid_measured_timings_name_the_bad_field(self):
        for bad_time in (True, False, 0, -1, float("nan"), float("inf"), "1", None):
            with self.subTest(bad_time=bad_time):
                with self.assertRaisesRegex(sc.CrossoverError, r"measured\._split_ms"):
                    sc.crossover(ANE, GPU, measured={"_split_ms": bad_time})
                with self.assertRaisesRegex(sc.CrossoverError, r"measured.prefill_ms.ANE"):
                    sc.crossover(ANE, GPU, measured={"prefill_ms": {"ANE": bad_time}})

    def test_bad_measured_leg_refuses_by_name(self):
        with self.assertRaises(sc.CrossoverError) as raised:
            sc.crossover(ANE, GPU, measured={"step_ms": {"x": 1.0}})
        self.assertIn("measured", str(raised.exception))

    def test_broken_receipts_refuse_with_the_path(self):
        with self.assertRaises(sc.CrossoverError) as raised:
            sc._side("not json", "x")
        self.assertIn("expected a receipt object", str(raised.exception))

    def test_describe_names_both_sides_and_the_findings(self):
        """The text names both engines, both phase floors with their winners, and the findings."""
        ane_resident = dict(ANE, decode={"flops": ANE["decode"]["flops"], "bytes": 8e6})
        text = sc.describe(sc.crossover(ane_resident, GPU))
        self.assertIn("split crossover: ANE Apple ANE (neural) vs GPU Apple M5 Max GPU", text)
        self.assertIn("prefill", text)
        self.assertIn("decode", text)
        self.assertIn("split decode onto Apple ANE (neural)", text)
        self.assertIn("FINDING split-favored", text)
        self.assertIn("FINDING modeled-only", text)

    def test_report_carries_its_inputs_so_a_reader_recomputes(self):
        """The report embeds the side receipts and the measured legs it read, the way a roofline
        receipt does: `coreglass xray` derives its floors from them again, and the report stays
        inspectable in place of the input."""
        ane_resident = dict(ANE, decode={"flops": ANE["decode"]["flops"], "bytes": 8e6})
        measured = {"prefill_ms": {"Apple M5 Max GPU": 120.0, "Apple ANE (neural)": 340.0},
                    "decode_ms": {"Apple M5 Max GPU": 22.0, "Apple ANE (neural)": 9.0}}
        r = sc.crossover(ane_resident, GPU, measured=measured)
        self.assertEqual(r["ane"], ane_resident)
        self.assertEqual(r["gpu"], GPU)
        self.assertEqual(r["measured"], measured)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(r, fh)
            name = fh.name
        self.addCleanup(os.unlink, name)
        again = sc.inspect(name)  # the report reads back like the input receipt does
        self.assertEqual(again["floors"], r["floors"])
        self.assertEqual(again["findings"], r["findings"])

    def test_inspect_reads_a_saved_receipt(self):
        ane_resident = dict(ANE, decode={"flops": ANE["decode"]["flops"], "bytes": 8e6})
        doc = {"ane": ane_resident, "gpu": GPU, "measured": {"prefill_ms": {"Apple M5 Max GPU": 120.0, "Apple ANE (neural)": 340.0},
                                                    "decode_ms": {"Apple M5 Max GPU": 22.0, "Apple ANE (neural)": 9.0}}}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(doc, fh)
            name = fh.name
        self.addCleanup(os.unlink, name)
        r = sc.inspect(name)
        self.assertEqual(r["crossover_engine"], "Apple ANE (neural)")

    def test_the_cli_parser_keeps_the_command(self):
        """Regression for the `coreglass/__main__.py` merge: the parser builds with both branches
        of the import conflict kept, and `split-crossover` still has its receipt switches."""
        from coreglass.__main__ import build_parser
        parser = build_parser()
        (sub,) = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        xov = sub.choices["split-crossover"]
        flags = {spelling for action in xov._actions if not isinstance(action, argparse._HelpAction)
                 for spelling in action.option_strings}
        self.assertLessEqual({"--json", "--emit"}, flags)


if __name__ == "__main__":
    unittest.main()
