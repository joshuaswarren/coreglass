import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import optimizer_facts, xray


FIXTURE = Path(__file__).parent / "fixtures" / "receipts" / "optimizer-facts.json"
CAPTURE = json.loads(FIXTURE.read_text(encoding="utf-8"))
EMPTY = {**CAPTURE, "refusals": []}


class OptimizerFactsTest(unittest.TestCase):
    def test_matched_clang_capture_removal_is_not_an_applied_transformation(self):
        # Clang 14, -O3 and loop-vectorize remarks:
        # for (int i = 0; i < n; ++i) out[i] = __builtin_sqrtf(in[i]);
        # The only flag changed was -fmath-errno (before) to -fno-math-errno (after).
        blocker = {
            "kernel": "roots", "pass": "vectorization", "site": "roots.loop",
            "reason": "library-call-not-vectorizable",
            "detail": "loop not vectorized: library call cannot be vectorized",
        }
        snapshot = {"schema": optimizer_facts.SCHEMA, "producer": "clang-14", "prov": "replay"}
        with tempfile.TemporaryDirectory() as tmp:
            before, facts, report = (Path(tmp) / name for name in ("before.json", "facts.json", "report.json"))
            before.write_text(json.dumps({**snapshot, "refusals": [blocker]}), encoding="utf-8")
            facts.write_text(json.dumps({**snapshot, "refusals": []}), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "coreglass", "optimizer-facts", f"--facts={facts}",
                 f"--baseline={before}", f"--emit={report}"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("no longer reported roots / vectorization / roots.loop", proc.stdout)
            self.assertNotIn("applied", proc.stdout)
            saved = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(saved["changes"], [{"kind": "removed", "before": blocker, "after": None}])
            self.assertIn(blocker["detail"], "\n".join(xray.parse(report)["flags"]))

    def test_canonical_order_and_explanations_for_each_pass(self):
        report = optimizer_facts.analyze(CAPTURE)
        source_rows = CAPTURE["refusals"]
        reordered = optimizer_facts.analyze({**CAPTURE, "refusals": source_rows[::-1]})
        self.assertEqual(json.dumps(report), json.dumps(reordered))
        self.assertEqual([r["pass"] for r in report["refusals"]], ["swizzle", "tiling", "fusion", "vectorization"])
        self.assertTrue(report["ok"])
        self.assertNotIn("changes", report)
        for row in source_rows:
            self.assertIn(f"{row['pass']} / {row['site']} — {row['reason']}: {row['detail']}",
                          optimizer_facts.describe(report))

    def test_new_removed_and_changed_blockers_keep_the_site_identity(self):
        fusion, vector, swizzle, tiling = CAPTURE["refusals"]
        old_fusion = {**fusion, "reason": "different-iteration-space", "detail": "Iteration bounds differ"}
        old_tiling = {**tiling, "detail": "Tile needs 65536 bytes; available budget is 32768 bytes"}
        gone = {**vector, "kernel": "fused_decode"}
        before = {**CAPTURE, "refusals": [old_tiling, gone, vector, old_fusion]}
        report = optimizer_facts.analyze(CAPTURE, baseline=before)
        self.assertEqual(report["changes"], [
            {"kind": "added", "before": None, "after": swizzle},
            {"kind": "changed", "before": old_tiling, "after": tiling},
            {"kind": "changed", "before": old_fusion, "after": fusion},
            {"kind": "removed", "before": gone, "after": None},
        ])
        text = optimizer_facts.describe(report)
        self.assertIn("no longer reported fused_decode / vectorization / load-k", text)
        self.assertIn(old_tiling["detail"], text)
        self.assertIn(tiling["detail"], text)
        self.assertEqual(optimizer_facts.analyze({**report, "changes": []}), report)
        # A reusable export captures current facts, not the changes of an earlier run.
        self.assertEqual(optimizer_facts.analyze(EMPTY, baseline=report)["baseline"],
                         {k: report[k] for k in ("schema", "producer", "prov", "refusals")})

    def test_empty_capture_and_unchanged_comparison_are_valid(self):
        report = optimizer_facts.analyze(EMPTY, baseline=EMPTY)
        self.assertTrue(report["ok"])
        self.assertEqual(report["changes"], [])
        self.assertIn("0 refusal(s) recorded", optimizer_facts.describe(report))
        self.assertIn("0 changed site(s)", optimizer_facts.describe(report))

    def test_rejects_ambiguous_keys_and_unrelated_producer_baseline(self):
        row = CAPTURE["refusals"][0]
        conflicting = {**row, "reason": "second-blocker"}
        with self.assertRaisesRegex(ValueError, r"duplicate kernel/pass/site"):
            optimizer_facts.analyze({**CAPTURE, "refusals": [row, conflicting]})
        with self.assertRaisesRegex(ValueError, r"baseline\.producer"):
            optimizer_facts.analyze(CAPTURE, baseline={**EMPTY, "producer": "other-compiler"})
        with self.assertRaisesRegex(ValueError, r"facts\.refusals\[0\]\.detail"):
            optimizer_facts.analyze({**CAPTURE, "refusals": [{**row, "detail": ""}]})

    def test_equals_style_flag_writes_reusable_xray_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, out = Path(tmp) / "before.json", Path(tmp) / "diff.json"
            baseline.write_text(json.dumps(EMPTY), encoding="utf-8")
            args = ["optimizer-facts", f"--facts={FIXTURE}", f"--baseline={baseline}", "--json", f"--emit={out}"]
            with contextlib.redirect_stdout(io.StringIO()) as stdout, self.assertRaises(SystemExit) as exit_:
                cli.main(args)
            self.assertEqual(exit_.exception.code, 0)
            saved = out.read_text(encoding="utf-8")
            self.assertEqual(saved, stdout.getvalue())
            self.assertEqual([r["kind"] for r in json.loads(saved)["changes"]], ["added"] * 4)
            rec = xray.parse(out)
            self.assertEqual(rec["kind"], "optimizer-facts")
            self.assertEqual(rec["attribution"][0]["prov"], "demo")
            self.assertIn("vs baseline (demo): 4 changed site(s)", rec["flags"])
