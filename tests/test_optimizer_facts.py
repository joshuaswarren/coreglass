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


def ftlc_summary(**updates):
    block = {
        "version": 1,
        "opt": 2,
        "include_runtime": False,
        "functions_analyzed": 1,
        "runtime_functions_skipped": 0,
        "inlined_calls": 1,
        "refused_calls": 0,
        "vectorized_loops": 1,
        "refused_loops": 0,
        "effect_barriers": 0,
        "spill_functions": 0,
        "total_spill_slots": 0,
        "total_code_bytes": 128,
        "total_ir_before": None,
        "total_ir_after": 64,
    }
    block.update(updates)
    return block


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

    def test_coreglass_ftlc_block_is_validated_before_use(self):
        ftlc = ftlc_summary()
        report = optimizer_facts.analyze({**EMPTY, "ftlc": ftlc})
        self.assertEqual(report["ftlc"], ftlc)
        with self.assertRaisesRegex(ValueError, r"facts\.ftlc\."):
            optimizer_facts.analyze({**EMPTY, "ftlc": {"opt": 2}})
        for key, value in (("inlined_calls", -5), ("refused_calls", "many")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, rf"facts\.ftlc\.{key}"):
                optimizer_facts.analyze({**EMPTY, "ftlc": {**ftlc, key: value}})

    def test_xray_validate_rejects_negative_coreglass_ftlc_counts(self):
        ftlc = ftlc_summary(inlined_calls=-5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "facts.json"
            path.write_text(json.dumps({**EMPTY, "ftlc": ftlc}), encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exit_:
                cli.main(["xray", "--validate", str(path)])
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("facts.ftlc.inlined_calls", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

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


class NativeFtlcFactsTest(unittest.TestCase):
    FTLC_FIXTURE = Path(__file__).parent / "fixtures" / "receipts" / "ftlc-facts.json"
    FTLC_DOC = json.loads(FTLC_FIXTURE.read_text(encoding="utf-8"))

    def test_parses_native_ftlc_refusals_effects_spills_and_skips_runtime_by_default(self):
        report = optimizer_facts.analyze(self.FTLC_DOC)
        self.assertEqual(report["schema"], optimizer_facts.SCHEMA)
        self.assertEqual(report["producer"], "ftlc")
        self.assertEqual(report["prov"], "demo")
        self.assertTrue(report["ok"])
        ftlc = report["ftlc"]
        self.assertEqual(ftlc["opt"], 3)
        self.assertEqual(ftlc["functions_analyzed"], 1)
        self.assertEqual(ftlc["runtime_functions_skipped"], 1)
        self.assertEqual(ftlc["inlined_calls"], 1)
        self.assertEqual(ftlc["refused_calls"], 2)
        self.assertEqual(ftlc["vectorized_loops"], 1)
        self.assertEqual(ftlc["refused_loops"], 1)
        self.assertEqual(ftlc["effect_barriers"], 1)
        self.assertEqual(ftlc["spill_functions"], 1)
        self.assertEqual(ftlc["total_spill_slots"], 2)

        by_pass = {}
        for row in report["refusals"]:
            by_pass.setdefault(row["pass"], []).append(row)
        self.assertEqual(sorted(by_pass), ["effects", "inlining", "regalloc", "vectorization"])
        self.assertEqual([r["reason"] for r in by_pass["inlining"]], ["indirect-call", "callee-too-large"])
        self.assertEqual(by_pass["inlining"][0]["site"], "<indirect>@kernels/qkv.c:35")
        self.assertEqual(by_pass["vectorization"][0]["reason"], "fp-reduction-order")
        self.assertIn("float lanes: loop-carried fp sum (fadd @kernels/qkv.c:43)",
                      by_pass["vectorization"][0]["detail"])
        self.assertEqual(by_pass["effects"][0]["reason"], "allocates")
        self.assertEqual(by_pass["regalloc"][0]["reason"], "register-spill")

        text = optimizer_facts.describe(report)
        self.assertIn("FTLC -O3: 1 function(s) (1 runtime skipped)", text)
        self.assertIn("1 vectorized / 1 refused loop(s)", text)

        with_rt = optimizer_facts.analyze(self.FTLC_DOC, include_runtime=True)
        self.assertEqual(with_rt["ftlc"]["functions_analyzed"], 2)
        self.assertEqual(with_rt["ftlc"]["runtime_functions_skipped"], 0)
        self.assertTrue(any(r["kernel"] == "__ftlc_memcpy" for r in with_rt["refusals"]))

    def test_diffs_ftlc_opt_levels_and_reopens_in_xray(self):
        before = json.loads(json.dumps(self.FTLC_DOC))
        before["opt"] = 0
        before["functions"][0]["loops"][0] = {
            "vectorized": False,
            "why": "not a counted loop (no counter compared with a bound set before the loop)",
            "at": "kernels/qkv.c:21",
        }
        before["functions"][0]["spill_slots"] = 5
        report = optimizer_facts.analyze(self.FTLC_DOC, baseline=before)
        kinds = {(c["before"] or c["after"])["site"]: c["kind"] for c in report["changes"]}
        self.assertEqual(kinds["loop@kernels/qkv.c:21"], "removed")
        self.assertEqual(kinds["frame@kernels/qkv.c:18"], "changed")
        text = optimizer_facts.describe(report)
        self.assertIn("no longer reported decode_qkv_f32 / vectorization / loop@kernels/qkv.c:21", text)
        self.assertIn("5 spill slot(s)", text)
        self.assertIn("2 spill slot(s)", text)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ftlc-report.json"
            args = ["optimizer-facts", f"--facts={self.FTLC_FIXTURE}", "--json", f"--emit={out}"]
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as exit_:
                cli.main(args)
            self.assertEqual(exit_.exception.code, 0)
            direct_rec = xray.parse(self.FTLC_FIXTURE)
            emitted_rec = xray.parse(out)
            self.assertEqual(direct_rec["kind"], "optimizer-facts")
            self.assertEqual(emitted_rec["kind"], "optimizer-facts")
            self.assertEqual(direct_rec["attribution"][0]["value"], 5)
            self.assertIn("inlining×2", direct_rec["attribution"][0]["note"])
            self.assertTrue(any(c["label"] == "vectorized loops" and c["value"] == 1
                                for c in direct_rec.get("compile", [])))
            self.assertEqual(len(emitted_rec.get("compile", [])), len(direct_rec.get("compile", [])))

    def test_xray_cli_facts_flag_attaches_ftlc_capture(self):
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            cli.main(["xray", f"--facts={self.FTLC_FIXTURE}", "--json"])
        doc = json.loads(stdout.getvalue())
        self.assertEqual(doc["tools"], ["coreglass:optimizer-facts"])
        self.assertEqual(doc["attribution"][0]["value"], 5)
        self.assertTrue(any(c["label"] == "spill slots" and c["value"] == 2 for c in doc["compile"]))

    def test_rejects_malformed_ftlc_captures(self):
        for bad, pattern in (
            ({**self.FTLC_DOC, "ftlc_facts": 2}, r"ftlc_facts"),
            ({**self.FTLC_DOC, "opt": True}, r"facts\.opt"),
            ({**self.FTLC_DOC, "functions": [{"name": "f", "loops": [{"vectorized": "yes"}]}]}, r"vectorized"),
            ({**self.FTLC_DOC, "functions": [{"name": "f", "allocates": {}}]}, r"callee or what"),
            ({**self.FTLC_DOC, "functions": [{"name": "f"}, {"name": "f"}]}, r"duplicate function"),
        ):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                optimizer_facts.analyze(bad)
