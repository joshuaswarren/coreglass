"""The structured schema contract (`coreglass/xray_schema.py`, `coreglass/xray-schema/v1`).

`xray.py` has always had a *documented* record shape (its module docstring) and a
markdown renderer that assumes that shape. Nothing machine-checked it, so a parser
could drop a required key, emit a share of 1250%, or write an `evidence.inferences`
row the report itself does not mark `prov: modeled`, and the only symptom was a
nonsense ranking downstream. These tests pin the validator's behavior on both sides:
a clean report passes, and each defect class it exists to catch is caught.

Every case here builds a small report by hand so the violation is the only
difference from the clean baseline — no fixture drift can hide a regression.
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import xray, xray_schema

FIXTURES = sorted((Path(__file__).parent / "fixtures" / "xray").iterdir())


def clean_report():
    """A minimal well-formed coreglass/xray-report/v2 document."""
    src = "receipt.json"
    return {
        "schema": xray.REPORT_SCHEMA,
        "tools": ["cuda-xray:analyze"],
        "sources": [src],
        "attribution": [
            {"component": "gpu", "label": "fa", "value": 52, "unit": "spill-ops",
             "prov": "measured", "src": src, "share": 0.5,
             "tool": "cuda-xray:analyze", "tool_name": "cuda-xray",
             "tool_kind": "cuda-xray:analyze", "note": "168 regs"},
        ],
        "headroom": [
            {"label": "GPU busy", "value": 85.0, "ceiling": 100.0, "unit": "%",
             "prov": "measured", "src": src, "headroom_pct": 15.0, "factor": 1.176,
             "tool": "cuda-xray:analyze", "tool_name": "cuda-xray",
             "tool_kind": "cuda-xray:analyze"},
        ],
        "timeline": [
            {"track": "gpu", "label": None, "spans": 3, "busy_ms": 0.5, "wall_ms": 1.0,
             "busy_pct": 50.0, "median_us": 100.0, "p99_us": 200.0, "prov": "measured",
             "src": src, "tool": "cuda-xray:analyze", "tool_name": "cuda-xray",
             "tool_kind": "cuda-xray:analyze"},
        ],
        "compile": [
            {"target": "gpu", "label": "kernel count", "value": 2, "unit": "kernels",
             "prov": "measured", "src": src, "tool": "cuda-xray:analyze",
             "tool_name": "cuda-xray", "tool_kind": "cuda-xray:analyze"},
        ],
        "flags": [],
        "skipped": [],
        "evidence": {"observations": [], "inferences": [], "unknowns": [],
                     "limitations": []},
    }


def findings_for(report):
    return xray_schema.report_findings(report)


def errors(report):
    return [f for f in findings_for(report) if f["severity"] == xray_schema.ERROR]


def messages(report):
    return " | ".join(f["message"] for f in findings_for(report))


class CleanBaseline(unittest.TestCase):
    def test_clean_report_has_no_findings(self):
        fs = findings_for(clean_report())
        self.assertEqual(fs, [], xray_schema.text(fs))
        self.assertFalse(xray_schema.has_errors(fs))

    def test_bounds_gate_block_validates_clean_and_catches_errors(self):
        good = clean_report()
        good["bounds_gate"] = {
            "schema": "coreglass/bounds-gate/v1", "prov": "modeled", "ok": False,
            "gap_threshold": 5.0, "checks_evaluated": 1,
            "anomalies": [{"kind": "trace-exceeds-bound", "severity": "error", "label": "ring",
                           "src": "receipt.json", "ratio": 30.0, "threshold": 5.0, "detail": "30x floor"}],
        }
        self.assertEqual(errors(good), [], xray_schema.text(errors(good)))
        bad = copy.deepcopy(good)
        bad["bounds_gate"]["gap_threshold"] = 1.0
        bad["bounds_gate"]["prov"] = "measured"
        self.assertIn("gap_threshold", messages(bad))
        self.assertIn("prov", messages(bad))

    def test_workloads_block_validates_decode_join_identity(self):
        good = clean_report()
        good["workloads"] = {"receipt.json": {"model": "demo-7b", "context": 1, "device": "Test GPU"}}
        self.assertEqual(errors(good), [], xray_schema.text(errors(good)))
        bad = copy.deepcopy(good)
        bad["workloads"]["receipt.json"].update({"context": 0, "device": "", "arm": "baseline"})
        self.assertIn("positive finite number", messages(bad))
        self.assertIn("non-empty string", messages(bad))
        self.assertIn("unknown workload key", messages(bad))
        bad["workloads"][1] = bad["workloads"].pop("receipt.json")
        self.assertIn("source path key", messages(bad))
        empty_source = copy.deepcopy(good)
        empty_source["workloads"] = {"": {"model": "demo-7b", "context": 1, "device": "Test GPU"}}
        self.assertIn("source path key", messages(empty_source))
        missing_source = copy.deepcopy(good)
        missing_source["sources"] = []
        self.assertIn("not listed in sources", messages(missing_source))

    def test_the_committed_fixture_report_has_no_errors(self):
        """The repo's own fixture corpus must satisfy the contract it advertises."""
        report = xray.ingest([str(p) for p in FIXTURES])
        fs = findings_for(report)
        self.assertEqual([f for f in fs if f["severity"] == xray_schema.ERROR], [],
                         xray_schema.text(fs))

    def test_every_receipt_record_satisfies_the_record_contract(self):
        for path in FIXTURES:
            rec = xray.parse(path)
            if rec is None:
                continue  # the deliberately unrecognized prose file
            fs = xray_schema.receipt_findings(rec)
            self.assertEqual([f for f in fs if f["severity"] == xray_schema.ERROR], [],
                             f"{path.name}: {xray_schema.text(fs)}")


class ReportStructure(unittest.TestCase):
    def test_wrong_schema_is_an_error(self):
        bad = clean_report()
        bad["schema"] = "coreglass/xray-report/v1"
        self.assertIn("is not 'coreglass/xray-report/v2'", messages(bad))

    def test_missing_section_is_an_error(self):
        for key in ("tools", "sources", "attribution", "headroom", "timeline",
                    "compile", "flags", "skipped", "evidence"):
            bad = clean_report()
            del bad[key]
            with self.subTest(missing=key):
                self.assertTrue(any(f"missing required key {key!r}" in f["message"]
                                    for f in errors(bad)))

    def test_section_wrong_type_is_an_error(self):
        bad = clean_report()
        bad["attribution"] = {"not": "a list"}
        self.assertTrue(any("expected a list" in f["message"] for f in errors(bad)))

    def test_empty_tools_is_a_warning_not_an_error(self):
        bad = clean_report()
        bad["tools"] = []
        bad["attribution"], bad["headroom"], bad["timeline"], bad["compile"] = [], [], [], []
        fs = findings_for(bad)
        self.assertFalse(xray_schema.has_errors(fs))
        self.assertTrue(any("lists no tools" in f["message"] for f in fs))


class ProvenanceAndDomains(unittest.TestCase):
    def test_prov_outside_the_enum_is_an_error(self):
        bad = clean_report()
        bad["attribution"][0]["prov"] = "guessed"
        self.assertIn("'guessed' is not one of", messages(bad))

    def test_reflection_is_a_legal_prov(self):
        """metal-xray PSO threadgroup reflection is driver-reported, not a model."""
        ok = clean_report()
        ok["attribution"][0]["prov"] = "reflection"
        self.assertEqual(errors(ok), [])

    def test_share_above_one_is_an_error(self):
        """The omarchy-mlx host-share defect: a 1250% share skewed the ranking."""
        bad = clean_report()
        bad["attribution"][0]["share"] = 1250.0
        self.assertIn("outside [0, 1.0]", messages(bad))

    def test_negative_share_is_an_error(self):
        bad = clean_report()
        bad["attribution"][0]["share"] = -0.1
        self.assertIn("outside [0, 1.0]", messages(bad))

    def test_id_attribution_requires_text_but_counters_still_require_numbers(self):
        report = clean_report()
        row = report["attribution"][0]
        row.update(unit="id", value="GPU-example")
        self.assertEqual(errors(report), [])
        row["value"] = 123
        self.assertIn("expected a non-empty string", messages(report))
        row.update(unit="spill-ops", value="52")
        self.assertIn("expected a finite number", messages(report))

    def test_bool_is_not_a_number(self):
        """`True` is an int in Python; a JSON boolean is never a counter value."""
        bad = clean_report()
        bad["attribution"][0]["value"] = True
        self.assertIn("expected a finite number", messages(bad))

    def test_nan_and_infinity_are_not_json_numbers(self):
        for value in (float("nan"), float("inf")):
            bad = clean_report()
            bad["attribution"][0]["value"] = value
            with self.subTest(value=value):
                self.assertIn("expected a finite number", messages(bad))

    def test_component_outside_the_device_enum_is_an_error(self):
        bad = clean_report()
        bad["attribution"][0]["component"] = "tensor-core"
        self.assertIn("is not one of gpu, cpu", messages(bad))

    def test_tool_kind_must_extend_tool_name(self):
        bad = clean_report()
        bad["attribution"][0]["tool_kind"] = "metal-xray:analyze"
        self.assertIn("does not start with tool_name", messages(bad))

    def test_factor_without_a_ceiling_is_an_error(self):
        bad = clean_report()
        del bad["headroom"][0]["ceiling"]
        self.assertIn("factor present without a ceiling", messages(bad))

    def test_headroom_pct_over_100_is_an_error(self):
        """100 * (ceiling - value) / ceiling cannot pass 100 for a non-negative value."""
        bad = clean_report()
        bad["headroom"][0]["headroom_pct"] = 140.0
        self.assertIn("exceeds 100", messages(bad))

    def test_negative_headroom_is_legitimate_over_budget(self):
        """A value past its ceiling is negative headroom, not a schema error.

        The ANEC package parser reports surfaces allocated 32x their logical bytes
        against a 1x ceiling: headroom_pct -3100.0, factor 0.031. Bounding the field
        at 0 would reject that row, so only the upper bound is enforced.
        """
        over = clean_report()
        over["headroom"][0].update({"value": 32.0, "ceiling": 1.0, "unit": "x logical",
                                   "headroom_pct": -3100.0, "factor": 0.031})
        self.assertEqual(errors(over), [])


class CrossSectionInvariants(unittest.TestCase):
    def test_row_src_must_appear_in_sources(self):
        bad = clean_report()
        bad["attribution"][0]["src"] = "somewhere/else.json"
        self.assertIn("is missing from $.sources", messages(bad))

    def test_inference_must_be_a_modeled_row(self):
        bad = clean_report()
        bad["evidence"]["inferences"] = [
            {"tool": "cuda-xray:analyze", "label": "fa", "value": 52, "unit": "spill-ops"}]
        # the row it points at is prov=measured
        self.assertIn("is not a prov=modeled row", messages(bad))
        # marking it modeled satisfies the invariant
        ok = copy.deepcopy(bad)
        ok["attribution"][0]["prov"] = "modeled"
        self.assertNotIn("is not a prov=modeled row", messages(ok))

    def test_duplicate_attribution_key_from_one_receipt_warns(self):
        warn = clean_report()
        warn["attribution"].append(copy.deepcopy(warn["attribution"][0]))
        fs = findings_for(warn)
        self.assertFalse(xray_schema.has_errors(fs))
        self.assertTrue(any("duplicate attribution key" in f["message"]
                            and f["severity"] == xray_schema.WARNING for f in fs))

    def test_same_key_from_two_receipts_is_legitimate(self):
        """Two perf-stat repeats of one event are two sources agreeing, not a bug."""
        ok = clean_report()
        second = copy.deepcopy(ok["attribution"][0])
        second["src"] = "repeat.json"
        ok["sources"].append("repeat.json")
        ok["attribution"].append(second)
        self.assertNotIn("duplicate attribution key", messages(ok))

    def test_busy_time_past_the_window_is_an_error(self):
        """Overlapping spans must count once; busy > wall means the union ran twice."""
        bad = clean_report()
        bad["timeline"][0]["busy_ms"] = 2.0
        bad["timeline"][0]["wall_ms"] = 1.0
        self.assertIn("exceeds the window", messages(bad))

    def test_busy_within_rounding_of_the_window_is_fine(self):
        ok = clean_report()
        ok["timeline"][0]["busy_ms"] = 1.0005
        ok["timeline"][0]["wall_ms"] = 1.0
        self.assertNotIn("exceeds the window", messages(ok))


class EvidenceEnvelope(unittest.TestCase):
    def test_unknown_evidence_key_warns(self):
        warn = clean_report()
        warn["evidence"]["guessing"] = []
        fs = findings_for(warn)
        self.assertFalse(xray_schema.has_errors(fs))
        self.assertIn("unknown evidence key", " | ".join(f["message"] for f in fs))

    def test_evidence_entries_must_be_strings_or_objects(self):
        bad = clean_report()
        bad["evidence"]["unknowns"] = [42]
        self.assertIn("expected a string or object", messages(bad))

    def test_observations_and_unknowns_are_accepted_as_objects(self):
        ok = clean_report()
        ok["evidence"]["unknowns"] = [{"what": "register count", "kernel": "k",
                                       "values": ["unmeasured"]}]
        ok["evidence"]["limitations"] = ["opcode model reads LDL/STL and BAR only"]
        self.assertEqual(errors(ok), [])


class ReceiptContract(unittest.TestCase):
    def test_receipt_requires_tool_kind_and_sections(self):
        for key in ("tool", "kind", "attribution", "headroom", "flags"):
            rec = {"tool": "cuda-xray", "kind": "analyze", "attribution": [],
                   "headroom": [], "flags": []}
            del rec[key]
            with self.subTest(missing=key):
                fs = xray_schema.receipt_findings(rec)
                self.assertTrue(any(f"missing required key {key!r}" in f["message"]
                                    for f in fs))

    def test_receipt_optional_sections_are_validated_when_present(self):
        rec = {"tool": "cuda-xray", "kind": "analyze", "attribution": [], "headroom": [],
               "flags": [], "timeline": [{"track": "gpu"}]}  # no busy_ms/src/prov
        fs = xray_schema.receipt_findings(rec)
        self.assertTrue(any("missing required key 'src'" in f["message"] for f in fs))

    def test_non_dict_record_is_an_error_not_a_crash(self):
        fs = xray_schema.receipt_findings(["not", "a", "record"])
        self.assertTrue(xray_schema.has_errors(fs))


class VerdictHelpers(unittest.TestCase):
    def test_summarize_counts_and_ok(self):
        bad = clean_report()
        bad["attribution"][0]["share"] = 2.0
        s = xray_schema.summarize(findings_for(bad))
        self.assertEqual(s["schema"], "coreglass/xray-schema/v1")
        self.assertFalse(s["ok"])
        self.assertEqual(s["counts"]["error"], 1)
        self.assertEqual(len(s["findings"]), 1)

    def test_text_renders_one_line_per_finding_then_a_verdict(self):
        bad = clean_report()
        bad["attribution"][0]["share"] = 2.0
        text = xray_schema.text(findings_for(bad))
        self.assertIn("error: $.attribution[0].share:", text)
        self.assertIn("1 error(s), 0 warning(s)", text)

    def test_clean_text_says_ok(self):
        self.assertIn("no findings", xray_schema.text([]))


class ValidateCli(unittest.TestCase):
    def _run(self, argv):
        import contextlib
        import io
        buf = io.StringIO()
        code = 0
        with contextlib.redirect_stdout(buf):
            try:
                cli.main(argv)
            except SystemExit as exc:
                code = exc.code or 0
        return code, buf.getvalue()

    def test_saved_report_validates_clean_and_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            report.write_text(json.dumps(xray.ingest([str(FIXTURES[0])])))
            code, out = self._run(["xray", "--validate", str(report)])
        self.assertEqual(code, 0, out)
        self.assertIn("no findings", out)

    def test_a_broken_report_exits_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = clean_report()
            bad["attribution"][0]["share"] = 5.0
            report = Path(tmp) / "bad.json"
            report.write_text(json.dumps(bad))
            code, out = self._run(["xray", "--validate", str(report)])
        self.assertEqual(code, 1)
        self.assertIn("outside [0, 1.0]", out)

    def test_json_mode_emits_the_machine_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            report.write_text(json.dumps(xray.ingest([str(FIXTURES[0])])))
            code, out = self._run(["xray", "--validate", str(report), "--json"])
        self.assertEqual(code, 0)
        verdict = json.loads(out)
        self.assertEqual(verdict["schema"], "coreglass/xray-schema/v1")
        self.assertTrue(verdict["ok"])

    def test_a_bare_receipt_validates_through_the_record_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "analyze.json"
            receipt.write_text(json.dumps({
                "schema": "cuda-xray-analyze/1", "arch": "sm_89", "chip": "c",
                "kernel_count": 1,
                "kernels": [{"short_name": "k", "registers": 40, "spill_stores": 0,
                             "spill_loads": 0, "local_mem_bytes": 0,
                             "occupancy": {"theoretical_occupancy_pct": 100.0},
                             "heuristics": []}]}))
            code, out = self._run(["xray", "--validate", str(receipt)])
        self.assertEqual(code, 0, out)

    def test_validate_rejects_receipt_paths_and_diff(self):
        parser_errors = []
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            report.write_text(json.dumps(clean_report()))
            for argv in (["xray", "--validate", str(report), "extra.json"],
                         ["xray", "--validate", str(report), "--diff", str(report), str(report)],
                         ["xray", "--validate", str(report), "--summary"]):
                import contextlib
                import io
                err = io.StringIO()
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    try:
                        cli.main(argv)
                    except SystemExit as exc:
                        parser_errors.append((exc.code, err.getvalue()))
        self.assertEqual(len(parser_errors), 3)
        for code, msg in parser_errors:
            self.assertEqual(code, 2)
            self.assertIn("--validate", msg)

    def test_missing_file_is_a_parser_error(self):
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                cli.main(["xray", "--validate", "/nonexistent/report.json"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("--validate:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
