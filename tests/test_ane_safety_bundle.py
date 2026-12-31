"""The ANE safety spec bundle, specs/bundles/ane-safety.json, is present, fresh and the only truth.

The bundle is the digest-pinned copy of the ANE safety spec that omarchy-mlx vendors. The CI job
`ane-safety-bundle` runs tools.ci.ane_safety_bundle --check, so a pull request that deletes the
bundle, corrupts it, edits it by hand, or changes specs/ane-safety.json without regenerating it
fails with a message that names the bundle. Offline: standard library only.
`python3 -m unittest tests.test_ane_safety_bundle`
"""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tools.ci import ane_safety_bundle as tool

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "specs" / "ane-safety.json"
BUNDLE = ROOT / "specs" / "bundles" / "ane-safety.json"
RECEIPT = ROOT / "specs" / "receipts" / "spec-v1.json"
WORKFLOW = ROOT / ".github" / "workflows" / "python-tests.yml"


class Written(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.tmp = Path(self.folder.name)

    def bundle(self, text=None, doc=None):
        path = self.tmp / "ane-safety.json"
        if doc is not None:
            text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
        if text is not None:
            path.write_text(text, encoding="utf-8")
        return path

    def changed_source(self):
        """The spec with one bound loosened, as a pull request that edits the pack leaves it."""
        doc = json.loads(SOURCE.read_text(encoding="utf-8"))
        doc["invariants"][0]["metrics"]["tm_timeout_ms"]["max"] = 20000
        path = self.tmp / "ane-safety-changed.json"
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    def run_check(self, bundle, source=SOURCE):
        return tool.check(bundle, source)

    def assert_finding(self, result, bundle, *fragments):
        """One finding, naming the bundle it judged, holding each fragment."""
        findings, fresh = result
        self.assertEqual(len(findings), 1, findings)
        self.assertEqual(fresh, "")
        self.assertTrue(findings[0].startswith(tool._rel(bundle) + ":"), findings[0])
        for fragment in fragments:
            self.assertIn(fragment, findings[0])
        return findings[0]

    def test_the_committed_bundle_is_fresh(self):
        findings, fresh = tool.check(BUNDLE, SOURCE)
        self.assertEqual(findings, [])
        self.assertIn("fresh", fresh)
        self.assertIn(str(len(json.loads(BUNDLE.read_text(encoding="utf-8"))["invariants"])), fresh)

    def test_the_bundle_holds_the_spec_verbatim_and_its_digest(self):
        doc = json.loads(BUNDLE.read_text(encoding="utf-8"))
        spec = json.loads(SOURCE.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "coreglass/ane-safety-bundle/v1")
        self.assertEqual(doc["pack"], "ane-safety")
        self.assertEqual(doc["title"], spec["title"])
        self.assertEqual(doc["source"], "specs/ane-safety.json")
        self.assertEqual(doc["source_sha256"], hashlib.sha256(SOURCE.read_bytes()).hexdigest())
        self.assertEqual(doc["invariants"], spec["invariants"])

    def test_write_regenerates_the_committed_bundle_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "ane-safety.json"
            tool.write(copy, SOURCE)
            self.assertEqual(copy.read_bytes(), BUNDLE.read_bytes())

    def test_a_missing_bundle_fails_naming_it(self):
        absent = self.tmp / "absent" / "ane-safety.json"
        finding = self.assert_finding(self.run_check(absent), absent, "is missing")
        self.assertIn("--write", finding)

    def test_a_corrupt_bundle_fails_naming_it(self):
        for text, fragment in (('{"schema": "coreglass/ane-safety-bund', "not JSON"),
                               ("[]", "expected an object"),
                               (json.dumps({"schema": "coreglass/spec-pack/v1"}),
                                "coreglass/ane-safety-bundle/v1")):
            with self.subTest(text=text):
                corrupt = self.bundle(text)
                self.assert_finding(self.run_check(corrupt), corrupt, "is corrupt", fragment)

    def test_a_stale_bundle_fails_naming_it(self):
        self.assert_finding(self.run_check(BUNDLE, self.changed_source()), BUNDLE,
                            "is stale", "sha256", "regenerate")

    def test_a_hand_edited_bundle_fails_naming_it(self):
        # the digest is kept, as it is when a bundle is edited after it was generated: the content
        # comparison has to catch what the digest alone does not
        doc = json.loads(BUNDLE.read_text(encoding="utf-8"))
        doc["invariants"][1]["max_ratio"] = 900
        edited = self.bundle(doc=doc)
        self.assert_finding(self.run_check(edited), edited, "does not match", "invariants")
        doc = json.loads(BUNDLE.read_text(encoding="utf-8"))
        doc["source"] = "specs/elsewhere.json"  # same digest, different provenance
        edited = self.bundle(doc=doc)
        self.assert_finding(self.run_check(edited), edited, "does not match", "source")
        doc = json.loads(BUNDLE.read_text(encoding="utf-8"))
        del doc["source_sha256"]
        edited = self.bundle(doc=doc)
        self.assert_finding(self.run_check(edited), edited, "is stale", "regenerate")

    def test_a_reformatted_bundle_fails(self):
        doc = json.loads(BUNDLE.read_text(encoding="utf-8"))
        reformatted = self.bundle(json.dumps(doc, indent=4) + "\n")
        finding = self.assert_finding(self.run_check(reformatted), reformatted,
                                      "edited by hand", "regenerate")
        self.assertNotIn("is corrupt", finding)

    def main(self, *argv):
        """The exit code of the command line, and what it wrote to stderr."""
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = tool.main([str(a) for a in argv])
        return code, err.getvalue()

    def test_the_receipt_pins_the_committed_bundle(self):
        findings, line = tool.check_receipt(BUNDLE, RECEIPT)
        self.assertEqual(findings, [])
        self.assertIn(hashlib.sha256(BUNDLE.read_bytes()).hexdigest(), line)
        self.assertEqual(self.main("--check"), (0, ""))

    def test_a_loosened_bound_with_a_regenerated_bundle_fails_the_receipt(self):
        source, bundle = self.changed_source(), self.tmp / "bundle.json"
        before = RECEIPT.read_bytes()
        self.assertEqual(self.main("--write", "--source", source, "--bundle", bundle)[0], 0)
        self.assertEqual(RECEIPT.read_bytes(), before)
        self.assertEqual(tool.check(bundle, source)[0], [])  # fresh: only the receipt can fail it
        code, err = self.main("--check", "--source", source, "--bundle", bundle)
        self.assertEqual(code, 1)
        self.assertIn("does not match the pinned Coreglass spec v1 receipt", err)

    def test_a_missing_or_corrupt_receipt_fails_naming_it(self):
        receipt = self.tmp / "spec-v1.json"
        schema = "coreglass/spec-receipt/v1"
        for text, fragment in ((None, "is missing"), ("{", "cannot be read"), ("[]", "is corrupt"),
                               (json.dumps({"schema": "other"}), "is corrupt"),
                               (json.dumps({"schema": schema}), "pins no sha256"),
                               (json.dumps({"schema": schema, "bundles": {}}), "pins no sha256")):
            with self.subTest(text=text):
                if text is not None:
                    receipt.write_text(text, encoding="utf-8")
                code, err = self.main("--check", "--receipt", receipt)
                self.assertEqual(code, 1)
                self.assertIn(f"{tool._rel(receipt)}: the Coreglass spec v1 receipt {fragment}", err)

    def test_a_failing_source_is_exit_2_not_a_bundle_finding(self):
        for broken in (self.tmp / "nope.json", self.bundle("not json"),
                       self.bundle(json.dumps({"schema": "coreglass/spec-pack/v1", "pack": "numerics",
                                               "title": "x", "invariants": [1]}))):
            with self.subTest(source=str(broken)):
                with self.assertRaises(tool.SourceError):
                    tool.check(BUNDLE, broken)
                with self.assertRaises(tool.SourceError):
                    tool.write(self.tmp / "out.json", broken)

    def test_the_workflow_checks_the_bundle_in_a_job_of_its_own(self):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        self.assertEqual(workflow.count("\n  ane-safety-bundle:\n"), 1)
        job = workflow.split("\n  ane-safety-bundle:\n", 1)[1].split("\n  coreglass-spec-gate:\n", 1)[0]
        self.assertIn("run: python3 -m tools.ci.ane_safety_bundle --check\n", job)
        self.assertNotIn("continue-on-error", job)
        # the check runs before, and the deleted-bundle control has to exit 1 naming the bundle
        self.assertIn("the ANE safety spec bundle is missing", job)
        self.assertIn('if [ "$code" -ne 1 ]', job)
        self.assertIn("does not match the pinned Coreglass spec v1 receipt", job)
        # every pull request: no branch or path filter below the trigger, no condition on the job
        self.assertIn("\n  pull_request:\n\n", workflow)
        self.assertNotIn("\n    if:", job)
        self.assertLess(job.index("ane_safety_bundle --check\n"), job.index("negative control"))

    def test_the_bundle_lives_below_specs_so_the_pack_globs_do_not_see_it(self):
        # check-specs and the workflow's spec-pack version step read specs/*.json, one level deep;
        # a bundle there would be judged as a pack and fail both.
        self.assertEqual(sorted(p.name for p in (ROOT / "specs").glob("*.json")),
                         ["ane-hardware.json", "ane-safety.json", "gpu-registers.json",
                          "numerics.json", "proof-coding.json"])
        self.assertEqual(BUNDLE.parent, ROOT / "specs" / "bundles")


if __name__ == "__main__":
    unittest.main()
