"""spec/: the v1 kernel/numerics/spill-occupancy bundle schema and sample.

The schema is a machine contract, not documentation by convention: the same
stdlib validator CI runs must accept the shipped sample and reject edits that
remove one of the three bundles, weaken a numeric ceiling, or add a misspelt
field. Offline; no GPU, no network.
"""
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "spec" / "kernel-spec-bundle-v1.schema.json"
SAMPLE_PATH = ROOT / "spec" / "kernel-spec-bundle-v1.sample.json"
VALIDATOR_PATH = ROOT / "tools" / "ci" / "validate_spec_bundle.py"

loader_spec = importlib.util.spec_from_file_location("validate_spec_bundle", VALIDATOR_PATH)
validator = importlib.util.module_from_spec(loader_spec)
loader_spec.loader.exec_module(validator)

SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
SAMPLE = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))


def validation_errors(document):
    return validator.validate(document, SCHEMA, root_schema=SCHEMA)


class KernelSpecBundleSchemaTest(unittest.TestCase):
    def test_schema_is_machine_parseable_json_schema_with_the_three_bundle_defs(self):
        assert SCHEMA["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert SCHEMA["$id"] == "urn:coreglass:spec:kernel-spec-bundle:v1"
        assert SCHEMA["properties"]["schema"]["const"] == "coreglass/kernel-spec-bundle/v1"
        for key in ("kernel", "numerics", "spill_occupancy"):
            assert key in SCHEMA["required"]
            assert key in SCHEMA["properties"]
        for definition in ("kernelBundle", "numericsBundle", "spillOccupancyBundle"):
            assert definition in SCHEMA["$defs"]
        validator.check_schema(SCHEMA)

    def test_sample_bundle_validates_against_the_schema(self):
        assert validation_errors(SAMPLE) == []

    def test_validator_fails_closed_on_a_schema_keyword_it_does_not_evaluate(self):
        stricter = copy.deepcopy(SCHEMA)
        stricter["dependentRequired"] = {"kernel": ["numerics"]}
        with self.assertRaisesRegex(validator.SchemaError, "unsupported keywords"):
            validator.check_schema(stricter)

    def test_each_top_level_bundle_is_required(self):
        for key in ("kernel", "numerics", "spill_occupancy"):
            broken = copy.deepcopy(SAMPLE)
            del broken[key]
            messages = " | ".join(e["message"] for e in validation_errors(broken))
            assert f"missing required property '{key}'" in messages

    def test_an_unspecified_numeric_softening_or_unknown_field_fails(self):
        broken = copy.deepcopy(SAMPLE)
        broken["numerics"]["tolerances"]["accuracy_ulp"] = -1
        paths = [e["path"] for e in validation_errors(broken)]
        assert "$.numerics.tolerances.accuracy_ulp" in paths

        broken = copy.deepcopy(SAMPLE)
        broken["spill_occupancy"]["limits"]["spill_stores_bytes_typo"] = 0
        messages = " | ".join(e["message"] for e in validation_errors(broken))
        assert "additional property 'spill_stores_bytes_typo' is not allowed" in messages

    def test_zero_spill_ceilings_are_explicit_and_cannot_go_negative(self):
        assert SAMPLE["spill_occupancy"]["limits"]["spill_stores_bytes"] == 0
        assert SAMPLE["spill_occupancy"]["limits"]["spill_loads_bytes"] == 0
        broken = copy.deepcopy(SAMPLE)
        broken["spill_occupancy"]["limits"]["spill_stores_bytes"] = -1
        paths = [e["path"] for e in validation_errors(broken)]
        assert "$.spill_occupancy.limits.spill_stores_bytes" in paths

    def test_limits_cannot_omit_every_spill_representation(self):
        broken = copy.deepcopy(SAMPLE)
        broken["spill_occupancy"]["limits"] = {
            "registers_per_thread": 40,
            "shared_memory_bytes": 49152,
            "local_memory_bytes": 0,
        }
        messages = " | ".join(e["message"] for e in validation_errors(broken))
        assert "does not match any anyOf branch" in messages

    def test_occupancy_must_match_exactly_one_mode(self):
        broken = copy.deepcopy(SAMPLE)
        broken["spill_occupancy"]["occupancy"] = {"mode": "full-residency"}
        messages = " | ".join(e["message"] for e in validation_errors(broken))
        assert "oneOf" in messages

        no_ceiling = copy.deepcopy(SAMPLE)
        no_ceiling["kernel"]["target"] = {"backend": "metal", "arch": "apple9"}
        no_ceiling["spill_occupancy"]["unit"] = "simdgroup"
        no_ceiling["spill_occupancy"]["occupancy"] = {
            "mode": "no-public-ceiling",
            "reason": "no public occupancy table for AGX",
        }
        del no_ceiling["spill_occupancy"]["register_file"]
        no_ceiling["spill_occupancy"]["limits"] = {
            "spill_count": 0,
            "fill_count": 0,
            "scratch_bytes": 0,
            "shared_memory_bytes": 49152,
        }
        assert validation_errors(no_ceiling) == []

    def test_a_residency_floor_requires_register_geometry_and_a_per_thread_ceiling(self):
        broken = copy.deepcopy(SAMPLE)
        del broken["spill_occupancy"]["register_file"]
        messages = " | ".join(e["message"] for e in validation_errors(broken))
        assert "missing required property 'register_file'" in messages

        broken = copy.deepcopy(SAMPLE)
        del broken["spill_occupancy"]["limits"]["registers_per_thread"]
        messages = " | ".join(e["message"] for e in validation_errors(broken))
        assert "missing required property 'registers_per_thread'" in messages

    def test_json_schema_numeric_and_pattern_edges_match_the_draft(self):
        integral_float = copy.deepcopy(SAMPLE)
        integral_float["spill_occupancy"]["register_file"]["registers"] = 65536.0
        assert validation_errors(integral_float) == []

        assert validator.validate([1, 1.0], {"uniqueItems": True})
        assert validator.validate([0, -0.0], {"uniqueItems": True})

        broken = copy.deepcopy(SAMPLE)
        broken["created_at"] = "٢٠٢٧-01-01T00:00:00Z"
        assert validation_errors(broken)
        broken["created_at"] = "2027-01-01T00:00:00Z\n"
        assert validation_errors(broken)

    def test_cli_validates_the_shipped_sample(self):
        proc = subprocess.run(
            [sys.executable, str(VALIDATOR_PATH)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "valid coreglass/kernel-spec-bundle/v1" in proc.stdout

    def test_cli_rejects_a_mutated_copy_and_names_the_schema_path(self):
        broken = copy.deepcopy(SAMPLE)
        del broken["spill_occupancy"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.json"
            path.write_text(json.dumps(broken), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(VALIDATOR_PATH), str(path), "--schema", str(SCHEMA_PATH)],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
        assert proc.returncode == 1
        assert "$: missing required property 'spill_occupancy'" in proc.stderr

    def test_ci_workflow_validates_the_sample_before_the_whole_suite(self):
        workflow = (ROOT / ".github" / "workflows" / "python-tests.yml").read_text(encoding="utf-8")
        assert "spec-bundle-schema:" in workflow
        assert "python3 tools/ci/validate_spec_bundle.py" in workflow
        assert "needs: spec-bundle-schema" in workflow
        assert workflow.index("spec-bundle-schema:") < workflow.index("pytest:")


if __name__ == "__main__":
    unittest.main()
