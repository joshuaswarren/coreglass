"""Coreglass spec bundle v1 JSON Schema (spec/spec-bundle-v1.schema.json) and sample bundle tests.

Verifies the machine-parseable Draft 2020-12 JSON Schema covering the kernel, numerics, and
spill/occupancy bundles, validates spec/sample-bundle-v1.json against it, and proves malformed
bundles fail closed. Runs offline with the standard library only; also exercises `jsonschema`
when installed (as in the CI `spec-bundle-schema` job).
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import gate
from tools.ci import validate_spec_bundle as validator

ROOT = Path(__file__).resolve().parents[1]
SPEC_DIR = ROOT / "spec"
SCHEMA_PATH = SPEC_DIR / "spec-bundle-v1.schema.json"
SAMPLE_PATH = SPEC_DIR / "sample-bundle-v1.json"
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "python-tests.yml"
GPU_SPEC_PATH = ROOT / "specs" / "gpu-registers.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class SpecBundleSchemaTest(unittest.TestCase):
    def setUp(self):
        self.schema = _load(SCHEMA_PATH)
        self.sample = _load(SAMPLE_PATH)

    def test_schema_is_draft_2020_12_and_defines_three_bundles(self):
        self.assertEqual(self.schema.get("$schema"), "https://json-schema.org/draft/2020-12/schema")
        self.assertEqual(self.schema.get("type"), "object")
        self.assertIs(self.schema.get("additionalProperties"), False)
        required = set(self.schema.get("required", []))
        self.assertTrue({"schema", "bundle_id", "prov", "kernel", "numerics", "spill_occupancy"} <= required)
        defs = self.schema.get("$defs", {})
        for name in ("kernel_bundle", "numerics_bundle", "spill_occupancy_bundle"):
            self.assertIn(name, defs, f"missing $defs.{name}")
        self.assertEqual(validator.check_schema(self.schema), [])

    def test_sample_bundle_validates_against_schema(self):
        self.assertEqual(validator.validate_bundle(self.schema, self.sample), [])
        self.assertEqual(self.sample["schema"], "coreglass/spec-bundle/v1")
        self.assertEqual(self.sample["prov"], "demo")

    def test_sample_bundle_matches_coreglass_defaults_and_gpu_spec(self):
        self.assertEqual(self.sample["kernel"]["smem_budget_bytes"], gate.DEFAULT_SMEM_BUDGET)
        self.assertEqual(self.sample["numerics"]["tolerance_ulp"], gate.DEFAULT_TOLERANCE_ULP)
        self.assertEqual(self.sample["numerics"]["batch_tolerance_ulp"], gate.DEFAULT_TOLERANCE_ULP)
        self.assertEqual(self.sample["numerics"]["kl_top_k"]["max_nats"], gate.DEFAULT_KL_MAX)
        self.assertEqual(self.sample["numerics"]["kl_top_k"]["top_k"], gate.DEFAULT_KL_TOP_K)

        gpu_pack = _load(GPU_SPEC_PATH)
        nv = next(inv for inv in gpu_pack["invariants"] if inv["id"] == "GPU-OCC-NVIDIA")
        occ = self.sample["spill_occupancy"]["occupancy"]
        self.assertEqual(occ["mode"], "table")
        self.assertEqual(occ["register_file"], nv["register_file"])
        self.assertEqual(occ["grain"], nv["grain"])
        self.assertEqual(occ["threads_per_unit"], nv["threads_per_unit"])
        self.assertEqual(occ["resident_cap"], nv["caps"]["120"])
        self.assertEqual(occ["full_occupancy_registers"], nv["full_occupancy_registers"]["120"])

    def test_apple_agx_no_ceiling_bundle_validates_and_forbids_fabricated_cap(self):
        agx = copy.deepcopy(self.sample)
        agx["bundle_id"] = "sample-agx-gemv-v1"
        agx["kernel"]["backend"] = "agx"
        agx["kernel"]["arch"] = "apple9"
        agx["spill_occupancy"] = {
            "spill": {"max_spills": 0, "max_fills": 0, "max_scratch_bytes": 0},
            "occupancy": {"mode": "no-ceiling", "reason": "no public occupancy table for AGX"},
            "smem_max_bytes": 49152,
            "invariants": ["GPU-SPILL-APPLE", "GPU-OCC-APPLE", "GPU-SMEM-BUDGET"],
        }
        self.assertEqual(validator.validate_bundle(self.schema, agx), [])

        fabricated = copy.deepcopy(agx)
        fabricated["spill_occupancy"]["occupancy"]["resident_cap"] = 32
        self.assertTrue(validator.validate_bundle(self.schema, fabricated))

    def test_negative_controls_fail_closed(self):
        cases = []

        for key in ("schema", "bundle_id", "prov", "kernel", "numerics", "spill_occupancy"):
            doc = copy.deepcopy(self.sample)
            del doc[key]
            cases.append((f"missing top-level {key}", doc))

        doc = copy.deepcopy(self.sample)
        doc["schema"] = "coreglass/spec-bundle/v2"
        cases.append(("wrong schema version", doc))

        doc = copy.deepcopy(self.sample)
        doc["unexpected_key"] = True
        cases.append(("unknown top-level property", doc))

        doc = copy.deepcopy(self.sample)
        doc["kernel"]["backend"] = "tpu"
        cases.append(("invalid backend", doc))

        doc = copy.deepcopy(self.sample)
        doc["kernel"]["source_sha256"] = "not-a-sha256"
        cases.append(("malformed source_sha256", doc))

        doc = copy.deepcopy(self.sample)
        doc["kernel"]["smem_budget_bytes"] = -1
        cases.append(("negative smem_budget_bytes", doc))

        doc = copy.deepcopy(self.sample)
        doc["numerics"]["dtypes"] = ["f16", "f16"]
        cases.append(("duplicate dtypes", doc))

        doc = copy.deepcopy(self.sample)
        doc["numerics"]["tolerance_ulp"] = -1
        cases.append(("negative tolerance_ulp", doc))

        doc = copy.deepcopy(self.sample)
        doc["numerics"]["bitwise_determinism"] = "yes"
        cases.append(("non-boolean bitwise_determinism", doc))

        doc = copy.deepcopy(self.sample)
        doc["numerics"]["rounding"]["vectors"][0]["input"] = "1.5"
        cases.append(("non-hex-float rounding vector", doc))

        doc = copy.deepcopy(self.sample)
        doc["spill_occupancy"]["spill"] = {}
        cases.append(("empty spill ceilings", doc))

        doc = copy.deepcopy(self.sample)
        doc["spill_occupancy"]["spill"]["max_spills"] = -1
        cases.append(("negative max_spills", doc))

        doc = copy.deepcopy(self.sample)
        doc["spill_occupancy"]["spill"]["max_spils"] = 0
        cases.append(("misspelt spill field", doc))

        doc = copy.deepcopy(self.sample)
        del doc["spill_occupancy"]["occupancy"]["resident_cap"]
        cases.append(("missing table occupancy resident_cap", doc))

        doc = copy.deepcopy(self.sample)
        doc["spill_occupancy"]["occupancy"]["mode"] = "unknown"
        cases.append(("unknown occupancy mode", doc))

        doc = copy.deepcopy(self.sample)
        doc["numerics"]["tolerance_ulp"] = True
        cases.append(("boolean treated as integer", doc))

        doc = copy.deepcopy(self.sample)
        doc["refreshed"] = "٢٠٢٧-٠١-٠١"
        cases.append(("unicode digits in refreshed", doc))

        doc = copy.deepcopy(self.sample)
        doc["refreshed"] = "2027-99-99"
        cases.append(("out-of-range calendar date in refreshed", doc))

        doc = copy.deepcopy(self.sample)
        doc["bundle_id"] = "sample-cuda-sm120-gemm-v1\n"
        cases.append(("trailing newline in bundle_id", doc))

        doc = copy.deepcopy(self.sample)
        doc["kernel"]["source_sha256"] = self.sample["kernel"]["source_sha256"] + "\n"
        cases.append(("trailing newline in source_sha256", doc))

        doc = copy.deepcopy(self.sample)
        doc["spec_pack_refs"] = {"a/../b.json": self.sample["kernel"]["source_sha256"]}
        cases.append(("path traversal in spec_pack_refs", doc))

        doc = copy.deepcopy(self.sample)
        doc["numerics"]["ane_accumulator"] = {
            "b_min": -1, "b_max": 31, "overflow_exponent": 31, "product_unit_exponent": 48,
        }
        cases.append(("negative ane_accumulator bound", doc))

        for label, bad in cases:
            with self.subTest(case=label):
                errors = validator.validate_bundle(self.schema, bad)
                self.assertTrue(errors, f"expected validation errors for: {label}")

    def test_optional_spec_pack_refs_and_ane_accumulator_validate(self):
        doc = copy.deepcopy(self.sample)
        doc["spec_pack_refs"] = {
            "numerics.json": self.sample["kernel"]["source_sha256"],
            "bundles/ane-safety.json": self.sample["kernel"]["source_sha256"],
        }
        doc["numerics"]["ane_accumulator"] = {
            "b_min": 4, "b_max": 31, "overflow_exponent": 31, "product_unit_exponent": 48,
        }
        self.assertEqual(validator.validate_bundle(self.schema, doc), [])

    def test_validator_handles_ref_siblings_chains_and_non_finite_schema_bounds(self):
        schema_with_sibling = {
            "$schema": validator.DRAFT_2020_12,
            "$defs": {"base": {"type": "integer", "minimum": 0}, "alias": {"$ref": "#/$defs/base"}},
            "$ref": "#/$defs/alias",
            "minimum": 10,
        }
        self.assertEqual(validator.check_schema(schema_with_sibling), [])
        self.assertEqual(validator.validate_bundle(schema_with_sibling, 12), [])
        self.assertTrue(validator.validate_bundle(schema_with_sibling, 5))
        self.assertTrue(validator.validate_bundle(schema_with_sibling, "bad"))

        nan_schema = {"$schema": validator.DRAFT_2020_12, "type": "number", "minimum": math.nan}
        self.assertTrue(validator.check_schema(nan_schema))

    def test_cli_rejects_non_standard_json_constants_and_missing_jsonschema(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            nan_path = Path(tmpdir) / "nan.json"
            nan_path.write_text('{"schema": "coreglass/spec-bundle/v1", "x": NaN}', encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = validator.main(["--schema", str(SCHEMA_PATH), "--bundle", str(nan_path)])
            self.assertEqual(code, 2)
            self.assertIn("NaN", err.getvalue())

        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(validator, "_load_jsonschema", return_value=(None, None)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = validator.main(["--require-jsonschema", "--schema", str(SCHEMA_PATH), "--bundle", str(SAMPLE_PATH)])
        self.assertEqual(code, 2)
        self.assertIn("jsonschema", err.getvalue())

    def test_cli_exit_codes(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = validator.main(["--schema", str(SCHEMA_PATH), "--bundle", str(SAMPLE_PATH)])
        self.assertEqual((code, err.getvalue()), (0, ""))
        self.assertIn("ok", out.getvalue())

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad.json"
            bad = copy.deepcopy(self.sample)
            del bad["numerics"]
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = validator.main(["--schema", str(SCHEMA_PATH), "--bundle", str(bad_path)])
            self.assertEqual(code, 1)
            self.assertIn("numerics", err.getvalue())

            missing = Path(tmpdir) / "missing.json"
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = validator.main(["--schema", str(SCHEMA_PATH), "--bundle", str(missing)])
            self.assertEqual(code, 2)
            self.assertTrue(err.getvalue())

    def test_ci_workflow_validates_spec_bundle_schema(self):
        text = WORKFLOW_PATH.read_text(encoding="utf-8")
        self.assertIn("spec-bundle-schema:", text)
        self.assertIn("tools.ci.validate_spec_bundle --require-jsonschema", text)
        self.assertIn("tests.test_spec_bundle_schema", text)


if __name__ == "__main__":
    unittest.main()
