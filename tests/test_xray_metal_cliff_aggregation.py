"""Metal compile-shape alarms cannot use the sum of several captures."""
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import xray


class MetalCliffAggregation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def report(self, side, captures):
        paths = []
        for i, (name, air) in enumerate(captures):
            path = self.root / f"{side}-{i}.json"
            path.write_text(json.dumps({
                "backend": "metal", "chip": "m2",
                "cost_estimate": {"function_name": name, "family": "gemm"},
                "air_profile": {"function_name": name, **air},
            }), encoding="utf-8")
            paths.append(path)
        report = xray.ingest(paths)
        self.assertEqual(report["skipped"], [])
        return report

    def compare(self, before, after):
        # Exercise the saved report path too; identity must not rely on reparsing sources.
        return xray.diff(*(json.loads(json.dumps(self.report(side, captures)))
                           for side, captures in (("before", before), ("after", after))))

    def test_more_unchanged_captures_do_not_create_a_cliff(self):
        capture = ("matmul", {"static_tg_bytes": 4096, "pso_static_tg_bytes": 4096,
                              "code_size_bytes": 16_384, "spill_bytes": 32})
        d = self.compare([capture], [capture] * 4)
        self.assertFalse(d.get("alarms"))
        self.assertIsNone(xray.diff_gate(d))
        shape = {r["label"]: r for r in d["deltas"]}
        self.assertEqual((shape["static threadgroup"]["before"], shape["static threadgroup"]["after"]),
                         (4096, 16_384))
        self.assertIn("4 same-key rows summed", shape["static threadgroup"]["note"])
        self.assertTrue(all(r["direction"] == "changed" for r in shape.values()))
        self.assertEqual(len(d["flags"]), 4)
        self.assertTrue(all("[matmul]" in flag and "1 before, 4 after" in flag for flag in d["flags"]))
        self.assertIn("static threadgroup [matmul]", xray.diff_markdown(d))

    def test_fewer_unchanged_captures_do_not_look_like_a_pso_cap_drop(self):
        capture = ("matmul", {"pso_max_threads_per_tg": 512})
        d = self.compare([capture, capture], [capture])
        self.assertFalse(d.get("alarms"))
        self.assertIsNone(xray.diff_gate(d))
        self.assertEqual(d["deltas"][0]["direction"], "changed")

    def test_equal_capture_counts_cannot_turn_between_kernel_sums_into_residency(self):
        d = self.compare(
            [("a", {"static_tg_bytes": 4096}), ("b", {"static_tg_bytes": 4096})],
            [("a", {"static_tg_bytes": 8192}), ("b", {"static_tg_bytes": 8192})],
        )
        # Neither kernel exits the 4-TG tier, even though the sum crosses two tiers.
        self.assertFalse(d.get("alarms"))
        self.assertFalse(d.get("flags"))
        self.assertEqual({r["kernel"] for r in d["deltas"]}, {"a", "b"})
        self.assertIsNone(xray.diff_gate(d))

    def test_a_real_cliff_survives_a_different_kernels_offsetting_change(self):
        for field, label, before, after, kind, pct in (
            ("static_tg_bytes", "static threadgroup", 8192, 12_288, "tg_residency_cliff", 50),
            ("pso_max_threads_per_tg", "PSO max threads/TG", 1024, 256, "register_spill", 75),
            ("spill_bytes", "register spill", 32, 4096, "register_spill", 12_700),
            ("code_size_bytes", "shader code size", 8192, 65_536, "code_size_cliff", 700),
        ):
            with self.subTest(field=field):
                d = self.compare(
                    [("first", {field: before}), ("other", {field: after})],
                    [("other", {field: before}), ("first", {field: after})],
                )
                self.assertFalse(d.get("flags"))
                self.assertEqual([(a["kernel"], a["label"], a["alarm"]) for a in d["alarms"]],
                                 [("first", label, kind)])
                actual, worst = xray.diff_gate(d)
                self.assertEqual((actual, worst["kernel"], worst["before"], worst["after"]),
                                 (pct, "first", before, after))
                self.assertIn(f"{label} [first]", xray.diff_markdown(d))

    def test_warning_on_one_kernel_does_not_hide_another_kernels_cliff(self):
        helper = ("helper", {"static_tg_bytes": 4096})
        d = self.compare([("matmul", {"static_tg_bytes": 8192}), helper, helper],
                         [helper, ("matmul", {"static_tg_bytes": 12_288}), helper])
        self.assertEqual([(a["alarm"], a["kernel"]) for a in d["alarms"]], [("tg_residency_cliff", "matmul")])
        self.assertEqual(xray.diff_gate(d)[1]["kernel"], "matmul")
        self.assertEqual(len(d["flags"]), 1)
        self.assertIn("static threadgroup [helper]", d["flags"][0])

    def test_missing_kernel_identity_is_reported_not_guessed(self):
        before = self.report("before", [("matmul", {"static_tg_bytes": 8192})])
        after = self.report("after", [("matmul", {"static_tg_bytes": 12_288})])
        for report in (before, after):
            for row in report["attribution"]:
                row.pop("kernel", None)  # old saved reports did not carry a row's kernel
        d = xray.diff(before, after)
        self.assertFalse(d.get("alarms"))
        self.assertIsNone(xray.diff_gate(d))
        self.assertIn("static threadgroup — missing kernel name", d["flags"][0])
        self.assertIn("Comparison caveats", xray.diff_markdown(d))

    def test_different_kernel_name_has_no_matched_spill_baseline(self):
        d = self.compare([("old", {"spill_bytes": 1})], [("new", {"spill_bytes": 100})])
        self.assertEqual([(alarm["direction"], alarm["kernel"]) for alarm in d["alarms"]], [("new", "new")])
        self.assertIsNone(xray.diff_gate(d))

    def test_new_spill_rows_need_a_single_measurement_for_an_advisory(self):
        before = [("matmul", {"static_tg_bytes": 4096})]
        after = [("matmul", {"static_tg_bytes": 4096, "spill_bytes": 32})]
        ambiguous = self.compare(before, after * 2)
        self.assertFalse(ambiguous.get("alarms"))
        self.assertIsNone(xray.diff_gate(ambiguous))
        self.assertEqual(next(r for r in ambiguous["new"] if r["label"] == "register spill")["after"], 64)
        singleton = self.compare(before, after)
        self.assertEqual([(r["alarm"], r["direction"], r["after"]) for r in singleton["alarms"]],
                         [("register_spill", "new", 32)])
        self.assertIsNone(xray.diff_gate(singleton))

    def test_single_capture_cliff_still_reaches_gate_despite_unrelated_aggregate(self):
        extra = [("helper", {"code_size_bytes": 8192})] * 2
        d = self.compare([("matmul", {"static_tg_bytes": 8192}), *extra],
                         [("matmul", {"static_tg_bytes": 12_288}), *extra])
        self.assertEqual([r["alarm"] for r in d["alarms"]], ["tg_residency_cliff"])
        self.assertIn("4 -> 2 TGs/core", d["alarms"][0]["note"])
        pct, worst = xray.diff_gate(d)
        self.assertEqual((pct, worst["label"], worst["direction"]), (50, "static threadgroup", "regression"))
