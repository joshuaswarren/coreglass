import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from coreglass import app as appmod
from coreglass import hawkeye, xray


@contextmanager
def fixture_app(tmp):
    data = Path(tmp) / "data"
    prefs = Path(tmp) / "prefs" / "app.json"
    with mock.patch.object(appmod, "DATA", data), mock.patch.object(appmod, "PREFS", prefs):
        yield appmod.App(), data, prefs


CELL = "nvidia-sm120"
STRAT = "mma-unit"


def receipt(**kw):
    r = {"schema": "coreglass/hawkeye-check/v1", "chip": CELL, "strategy": STRAT,
         "workload": "gemm_bf16_128x128x64", "naive_us": 800.0, "optimized_us": 400.0,
         "metrics": {"sm__inst_executed_pipe_tensor": 0.4,
                     "sm__inst_executed_pipe_fma": 0.2,
                     "sm__warps_active.avg.pct_of_peak_sustained_active": 0.3},
         "naive_metrics": {}}
    r.update(kw)
    return r


class Matrix(unittest.TestCase):
    def test_every_chip_has_every_strategy_and_all_cells_validate(self):
        ms = hawkeye.matrix_summary()
        self.assertEqual(sorted(ms["chips"]), sorted(hawkeye.CHIPS))
        self.assertEqual(len(hawkeye.strategy_ids()), 10)
        for chip in hawkeye.CHIPS:
            self.assertEqual(sorted(ms["cells"].get(chip, {})),
                             sorted(hawkeye.strategy_ids()), chip)
        self.assertEqual(ms["problems"], [])

    def test_each_cell_carries_the_full_contract(self):
        for chip, strat, d, cfg, probs in hawkeye.iter_cells():
            self.assertFalse(probs, f"{chip}/{strat}")
            self.assertIsNotNone(cfg)
            for side in ("naive", "optimized"):
                self.assertTrue((d / cfg[side]["file"]).is_file(),
                                f"{chip}/{strat}/{side}")
            self.assertTrue((d / "guide.md").is_file())
            self.assertGreaterEqual(
                cfg["check"]["expected_gain"]["min"], 1.0)

    def test_validate_cell_rejects_bad_configs(self):
        _d, cfg, _p = hawkeye._load_cell(CELL, STRAT)
        bad = json.loads(json.dumps(cfg))
        bad["schema"] = "wrong/v9"
        self.assertTrue(any("schema" in p for p in
                            hawkeye.validate_cell(CELL, STRAT, bad)))
        bad = json.loads(json.dumps(cfg))
        bad["check"]["metrics"] = [{"name": "not_a_real_metric", "op": ">=",
                                    "value": 1, "backend": "ncu"}]
        self.assertTrue(any("not reported" in p for p in
                            hawkeye.validate_cell(CELL, STRAT, bad)))
        bad = json.loads(json.dumps(cfg))
        bad["check"]["metrics"] = [{"name": "sm__warps_active.avg.pct_of_peak_sustained_active",
                                    "op": "~=", "value": 1, "backend": "ncu"}]
        self.assertTrue(any("op must be" in p for p in
                            hawkeye.validate_cell(CELL, STRAT, bad)))
        bad = json.loads(json.dumps(cfg))
        bad["optimized"]["file"] = "missing.cu"
        self.assertTrue(any("not found" in p for p in
                            hawkeye.validate_cell(CELL, STRAT, bad)))


class Evaluate(unittest.TestCase):
    def _cfg(self):
        return hawkeye._load_cell(CELL, STRAT)[1]

    def test_passing_receipt(self):
        r = hawkeye.evaluate_check(self._cfg(), receipt())
        self.assertEqual(r["verdict"], "pass")
        self.assertAlmostEqual(r["speedup"], 2.0)
        self.assertTrue(all(c["ok"] for c in r["checks"]))
        self.assertEqual(r["problems"], [])

    def test_failing_metric_and_gain(self):
        r = hawkeye.evaluate_check(self._cfg(), receipt(
            optimized_us=790.0,  # 1.01x, below the 1.5x floor
            metrics={"sm__inst_executed_pipe_tensor": 0.05,
                     "sm__inst_executed_pipe_fma": 0.9,
                     "sm__warps_active.avg.pct_of_peak_sustained_active": 0.1}))
        self.assertEqual(r["verdict"], "fail")
        self.assertTrue(any("below expected" in p for p in r["problems"]))
        self.assertTrue(any(not c["ok"] for c in r["checks"]))

    def test_wrong_chip_is_a_problem_not_a_crash(self):
        r = hawkeye.evaluate_check(self._cfg(), receipt(chip="amd-rx9070-rdna4"))
        self.assertEqual(r["verdict"], "fail")
        self.assertTrue(any("chip" in p for p in r["problems"]))

    def test_absent_metric_fails(self):
        r = hawkeye.evaluate_check(self._cfg(), receipt(metrics={}))
        self.assertEqual(r["verdict"], "fail")
        self.assertTrue(any("absent" in p for p in r["problems"]))

    def test_naive_side_metric_table(self):
        cfg = self._cfg()
        m = cfg["check"]["metrics"][0]
        r = hawkeye.evaluate_check(cfg, receipt(metrics={},
                                                 naive_metrics={m["name"]: 0.9}))
        self.assertEqual(r["checks"][0]["got"], 0.9)

    def test_non_numeric_metric_fails_cleanly(self):
        for bad in ("lots", True, None, float("nan"), float("inf"), [0.4]):
            r = hawkeye.evaluate_check(self._cfg(), receipt(
                metrics={"sm__inst_executed_pipe_tensor": bad,
                         "sm__inst_executed_pipe_fma": 0.2,
                         "sm__warps_active.avg.pct_of_peak_sustained_active": 0.3}))
            self.assertEqual(r["verdict"], "fail", bad)
            self.assertTrue(any("finite number" in p or "absent" in p
                                for p in r["problems"]), bad)

    def test_non_string_chip_strategy_do_not_crash(self):
        for bad in (["x"], 5, {"chip": "x"}):
            _d, cfg, probs = hawkeye._load_cell(bad, STRAT)
            self.assertIsNone(cfg, bad)
            self.assertTrue(probs, bad)
            _d, cfg, probs = hawkeye._load_cell(CELL, bad)
            self.assertIsNone(cfg, bad)
            self.assertTrue(probs, bad)


class CliAndXray(unittest.TestCase):
    def test_check_cmd_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.json"
            good.write_text(json.dumps(receipt()))
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps(receipt(optimized_us=790.0)))
            self.assertEqual(hawkeye.check_cmd(CELL, STRAT, good), 0)
            self.assertEqual(hawkeye.check_cmd(CELL, STRAT, bad), 1)
            with self.assertRaises(SystemExit):
                hawkeye.check_cmd(CELL, "no-such-strategy", good)
            malformed = Path(tmp) / "malformed.json"
            malformed.write_text(json.dumps(receipt(
                metrics={"sm__inst_executed_pipe_tensor": "lots",
                         "sm__inst_executed_pipe_fma": 0.2,
                         "sm__warps_active.avg.pct_of_peak_sustained_active": 0.3})))
            self.assertEqual(hawkeye.check_cmd(CELL, STRAT, malformed), 1)

    def test_xray_malformed_receipt_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "check.json"
            p.write_text(json.dumps(receipt(
                chip=["x"], strategy=5,
                metrics={"sm__inst_executed_pipe_tensor": "lots"})))
            rec = xray.parse(p)
            self.assertIsNotNone(rec)
            self.assertEqual(rec["kind"], "check")

    def test_xray_ingests_hawkeye_check_and_recomputes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "check.json"
            # receipt claims pass but the numbers fail: ingest must not trust flags
            p.write_text(json.dumps(receipt(
                verdict="pass",
                metrics={"sm__inst_executed_pipe_tensor": 0.01,
                         "sm__inst_executed_pipe_fma": 0.9,
                         "sm__warps_active.avg.pct_of_peak_sustained_active": 0.05})))
            rec = xray.parse(p)
            self.assertIsNotNone(rec)
            self.assertEqual(rec["tool"], "hawkeye")
            self.assertEqual(rec["kind"], "check")
            self.assertEqual(rec["meta"]["verdict"], "fail")
            self.assertAlmostEqual(rec["meta"]["speedup"], 2.0)
            self.assertTrue(rec["headroom"])

    def test_xray_unknown_cell_falls_back_to_receipt_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "check.json"
            p.write_text(json.dumps(receipt(chip="no-such-chip", verdict="pass",
                                            speedup=1.7)))
            rec = xray.parse(p)
            self.assertEqual(rec["meta"]["verdict"], "pass")
            self.assertTrue(any("no matrix cell" in f for f in rec["flags"]))


class AppEndpoints(unittest.TestCase):
    def test_matrix_cell_and_check_methods(self):
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, data, _):
            ms = a.hawkeye_matrix()
            self.assertEqual(ms["schema"], "coreglass/hawkeye-matrix/v1")
            self.assertEqual(len(ms["chips"]), 5)
            cell = a.hawkeye_cell(CELL, STRAT)
            self.assertEqual(cell["config"]["chip"], CELL)
            self.assertIn("guide", cell)
            with self.assertRaises(SystemExit):
                a.hawkeye_cell("../../etc", STRAT)
            with self.assertRaises(SystemExit):
                a.hawkeye_cell(CELL, "bogus")
            receipt_path = Path(tmp) / "r.json"
            receipt_path.write_text(json.dumps(receipt()))
            r = a.hawkeye_check(CELL, STRAT, receipt_path)
            self.assertEqual(r["verdict"], "pass")
            with self.assertRaises(SystemExit):
                a.hawkeye_check(CELL, STRAT, Path(tmp) / "missing.json")
            malformed = Path(tmp) / "malformed.json"
            malformed.write_text(json.dumps(receipt(
                metrics={"sm__inst_executed_pipe_tensor": "lots"})))
            r = a.hawkeye_check(CELL, STRAT, malformed)
            self.assertEqual(r["verdict"], "fail")
            self.assertTrue(any("finite number" in p for p in r["problems"]))
            with self.assertRaises(SystemExit):
                a.hawkeye_check(["x"], STRAT, receipt_path)
            with self.assertRaises(SystemExit):
                a.hawkeye_check(CELL, 5, receipt_path)


if __name__ == "__main__":
    unittest.main()
