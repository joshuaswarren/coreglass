"""The spec pin currency checker: what it accepts, and every way it must refuse (G14).

Offline: the workflows and pinned trees come from the fakes below, never the network. The live
check runs as its own CI step (`spec-pin-currency` in ``python-tests.yml``).
"""

import contextlib
import io
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError

import yaml

from tools.ci import check_spec_pin_currency as checker
from tools.ci.check_spec_gate_coverage import PIN_VARS

CURRENT_SHA = "a" * 40
STALE_SHA = "b" * 40
OTHER_SHA = "c" * 40
ANE = "joshuaswarren/omarchy-ane"
MLX = "joshuaswarren/omarchy-mlx"
NEURALSPLICE = "joshuaswarren/neuralsplice"
SPARK = "joshuaswarren/spark-pubmed-navigator"

ENV_WORKFLOW = """\
on: [pull_request, push]
env:
  {var}: {sha}
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - run: python3 -m coreglass check-specs --specs specs specs/evidence/ci.json
"""

CHECKOUT_WORKFLOW = """\
on: [pull_request]
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          repository: joshuaswarren/coreglass
          ref: {sha}
      - run: check-specs
"""

UNPINNED_WORKFLOW = """\
on: [pull_request]
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: check-specs
"""

BUNDLE = {"numerics.json": '{"schema": "coreglass/spec-pack/v1", "pack": "numerics"}\n',
          "evidence/ci.json": '{"schema": "coreglass/spec-evidence/v1"}\n'}


def write_specs(root: Path, files: dict[str, str]) -> Path:
    """A specs directory from {relative path: text}; audit receipts and the README ride along."""
    for name, text in files.items():
        path = root / "specs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    (root / "specs" / "receipts").mkdir(parents=True, exist_ok=True)
    (root / "specs" / "receipts" / "audit.json").write_text("{}\n", encoding="utf-8")
    (root / "specs" / "README.md").write_text("# spec pack\n", encoding="utf-8")
    return root / "specs"


def workflow(source: str, sha: str = CURRENT_SHA) -> str:
    template = CHECKOUT_WORKFLOW if source == "checkout" else ENV_WORKFLOW
    return template.format(var=source, sha=sha)


class Fixture(unittest.TestCase):
    """One current bundle, fakes for the two fetches, and the CLI run over them."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.specs = write_specs(self.dir, dict(BUNDLE))
        self.current = checker.bundle_files(self.specs)
        self.trees = {CURRENT_SHA: dict(self.current)}
        self.workflows = {}
        for repo, gates in checker.GATES.items():
            for path, source in gates:
                self.workflows[(repo, path)] = workflow(source)
        self.out = self.dir / "out" / "receipt.json"

    def pin(self, repo, source, sha=CURRENT_SHA):
        for path, _source in checker.GATES[repo]:
            self.workflows[(repo, path)] = workflow(_source, sha)

    def fake_workflow(self, repo, path):
        if (repo, path) not in self.workflows:
            raise FileNotFoundError(path)
        return self.workflows[(repo, path)]

    def fake_tree(self, repo, sha):
        # A pin names a Coreglass commit: the tree lookup always targets Coreglass.
        self.assertEqual(repo, checker.COREGLASS)
        if sha not in self.trees:
            raise HTTPError(f"https://api.github.com/{repo}", 404, "Not Found", {}, None)
        return self.trees[sha]

    def cli(self, specs=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = checker.main(["--specs", str(specs or self.specs), "--out", str(self.out)],
                                  load_workflow=self.fake_workflow, load_tree=self.fake_tree)
        report = json.loads(self.out.read_text(encoding="utf-8")) if self.out.exists() else None
        return status, out.getvalue(), err.getvalue(), report


class IdentityTest(Fixture):
    def test_blob_sha1_is_git_content_hash(self):
        known = {"": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"}
        for name, sha in known.items():
            self.assertEqual(checker.blob_sha1(name.encode()), sha)
        for data in (b"{}", b"a\nb\n", "éµ✓\n".encode(), b"\x00blob"):
            hashed = subprocess.run(["git", "hash-object", "--stdin"], input=data,
                                    capture_output=True, check=True).stdout.decode().strip()
            self.assertEqual(checker.blob_sha1(data), hashed, data)

    def test_bundle_is_packs_evidence_and_derived_copies_not_receipts(self):
        specs = write_specs(self.dir, dict(BUNDLE, **{"bundles/numerics.json": "{}\n"}))
        self.assertEqual(sorted(checker.bundle_files(specs)),
                         ["bundles/numerics.json", "evidence/ci.json", "numerics.json"])

    def test_identity_moves_with_bytes_not_with_receipts(self):
        before = checker.bundle_digest(self.current)
        moved = dict(BUNDLE)
        moved["numerics.json"] = moved["numerics.json"].replace("numerics", "numerics ")
        self.assertNotEqual(checker.bundle_digest(checker.bundle_files(write_specs(self.dir, moved))), before)
        receipts = dict(BUNDLE, **{"receipts/new-audit.json": "{}\n"})
        self.assertEqual(checker.bundle_digest(checker.bundle_files(write_specs(self.dir, receipts))), before)

    def test_no_specs_or_empty_specs_is_exit_2(self):
        status, _, err, _ = self.cli(specs=self.dir / "nothing")
        self.assertEqual(status, 2)
        self.assertIn("cannot be computed", err)
        empty = self.dir / "empty"
        empty.mkdir()
        (empty / "specs").mkdir()
        status, _, err, _ = self.cli(specs=empty / "specs")
        self.assertEqual(status, 2)


class TreeWalkTest(unittest.TestCase):
    def test_read_tree_walks_specs_and_skips_receipts(self):
        def listings(repo, reference):
            data = {
                "root": {"tree": [{"path": "coreglass", "type": "tree", "sha": "x"},
                                  {"path": "specs", "type": "tree", "sha": "specs-tree"}]},
                "specs-tree": {"tree": [
                    {"path": "numerics.json", "type": "blob", "sha": "blob-numerics"},
                    {"path": "README.md", "type": "blob", "sha": "blob-readme"},
                    {"path": "receipts", "type": "tree", "sha": "receipts-tree"},
                    {"path": "bundles", "type": "tree", "sha": "bundles-tree"}]},
                "bundles-tree": {"tree": [{"path": "numerics.json", "type": "blob", "sha": "blob-derived"}]},
            }
            return data[reference]

        self.assertEqual(_walk(listings, MLX, "root"),
                         {"numerics.json": "blob-numerics", "bundles/numerics.json": "blob-derived"})

    def test_read_tree_without_specs_is_empty_and_truncation_raises(self):
        def no_specs(repo, reference):
            return {"tree": [{"path": "README.md", "type": "blob", "sha": "x"}]}

        self.assertEqual(_walk(no_specs, MLX, "root"), {})

        def truncated(repo, reference):
            return {"tree": [], "truncated": True}

        with self.assertRaises(checker.TreeTruncated):
            _walk(truncated, MLX, "root")


class ExtractTest(unittest.TestCase):
    def test_env_pin_at_workflow_job_and_step_level(self):
        text = """\
on: [pull_request]
env:
  COREGLASS_PIN_SHA: {sha}
jobs:
  gate:
    env:
      COREGLASS_PIN_SHA: {sha}
    steps:
      - run: check-specs
  other:
    steps:
      - env:
          COREGLASS_PIN_SHA: {sha}
        run: check-specs
""".format(sha=CURRENT_SHA)
        self.assertEqual(checker.extract_pins(_yaml(text), "COREGLASS_PIN_SHA"),
                         [CURRENT_SHA] * 3)

    def test_checkout_ref_only_for_coreglass_with_a_full_sha(self):
        text = """\
on: [pull_request]
jobs:
  gate:
    steps:
      - uses: actions/checkout@v4
        with:
          repository: joshuaswarren/coreglass
          ref: {sha}
      - uses: actions/checkout@v4
        with:
          repository: joshuaswarren/other
          ref: {sha}
      - uses: actions/checkout@v4
        with:
          repository: joshuaswarren/coreglass
      - run: git fetch origin {sha}
""".format(sha=CURRENT_SHA)
        self.assertEqual(checker.extract_pins(_yaml(text), "checkout"), [CURRENT_SHA])

    def test_no_pin_and_foreign_content(self):
        self.assertEqual(checker.extract_pins(_yaml(UNPINNED_WORKFLOW), "COREGLASS_PIN"), [])
        self.assertEqual(checker.extract_pins({"jobs": {}}, "checkout"), [])


class JudgeTest(Fixture):
    def test_current_pins_agree_across_gate_styles(self):
        self.pin(ANE, "COREGLASS_PIN")
        self.pin(MLX, "checkout")
        self.pin(NEURALSPLICE, "COREGLASS_PIN_SHA")
        self.pin(SPARK, "COREGLASS_PIN")
        status, out, err, report = self.cli()
        self.assertEqual((status, err), (0, ""))
        self.assertEqual(report["verdict"], "pass")
        for repo in (ANE, MLX, NEURALSPLICE, SPARK):
            self.assertEqual(report["repos"][repo]["verdict"], "current")
            self.assertEqual(report["repos"][repo]["pins"], [CURRENT_SHA])

    def test_coreglass_is_current_without_a_fetch(self):
        def absent(repo, path):
            raise AssertionError(f"coreglass must not be fetched: {repo} {path}")

        row = checker.judge(checker.COREGLASS, (), self.current, absent, absent)
        self.assertEqual(row["verdict"], "current")
        self.assertEqual(row["bundle_digest"], checker.bundle_digest(self.current))

    def test_stale_pin_names_what_moved(self):
        self.pin(MLX, "checkout", STALE_SHA)
        self.trees[STALE_SHA] = {"numerics.json": checker.blob_sha1(b"old bytes\n")}
        status, _, err, report = self.cli()
        self.assertEqual(status, 1)
        self.assertEqual(report["verdict"], "fail")
        row = report["repos"][MLX]
        self.assertEqual(row["verdict"], "stale")
        self.assertIn("new since the pin: evidence/ci.json", row["detail"])
        self.assertIn(MLX, err)
        self.assertIn("FAIL — 1 repo(s)", err)

    def test_stale_when_a_spec_file_changed_bytes(self):
        self.pin(ANE, "COREGLASS_PIN", STALE_SHA)
        changed = dict(self.current)
        changed["numerics.json"] = checker.blob_sha1(b'{"pack": "numerics", "max_ulp": 9}\n')
        self.trees[STALE_SHA] = changed
        status, _, _, report = self.cli()
        row = report["repos"][ANE]
        self.assertEqual((status, row["verdict"]), (1, "stale"))
        self.assertIn("changed: numerics.json", row["detail"])

    def test_current_and_stale_pins_report_the_bundle_digest(self):
        self.pin(MLX, "checkout", STALE_SHA)
        moved = dict(self.current)
        moved["numerics.json"] = checker.blob_sha1(b'{"pack": "numerics"}\n')
        self.trees[STALE_SHA] = moved
        _, _, _, report = self.cli()
        self.assertEqual(report["repos"][MLX]["bundle_digest"],
                         checker.bundle_digest(moved))
        self.assertNotEqual(report["repos"][MLX]["bundle_digest"],
                            report["current_bundle"]["digest"])
        self.assertEqual(report["repos"][ANE]["bundle_digest"],
                         report["current_bundle"]["digest"])

    def test_missing_pin_is_the_spark_case(self):
        self.workflows[(SPARK, ".github/workflows/ci.yml")] = UNPINNED_WORKFLOW
        status, _, err, report = self.cli()
        self.assertEqual(status, 1)
        row = report["repos"][SPARK]
        self.assertEqual(row["verdict"], "missing")
        self.assertIn("expected COREGLASS_PIN in .github/workflows/ci.yml", row["detail"])

    def test_divergent_gates_fail(self):
        gates = ((".github/workflows/one.yml", "COREGLASS_PIN"),
                 (".github/workflows/two.yml", "COREGLASS_PIN"))
        self.workflows[(MLX, ".github/workflows/one.yml")] = workflow("COREGLASS_PIN", CURRENT_SHA)
        self.workflows[(MLX, ".github/workflows/two.yml")] = workflow("COREGLASS_PIN", OTHER_SHA)
        row = checker.judge(MLX, gates, self.current, self.fake_workflow, self.fake_tree)
        self.assertEqual(row["verdict"], "divergent")
        self.assertEqual(row["pins"], sorted([CURRENT_SHA, OTHER_SHA]))

    def test_unknown_pins_and_unresolvable_commits(self):
        self.workflows[(SPARK, ".github/workflows/ci.yml")] = workflow("COREGLASS_PIN").replace(
            CURRENT_SHA, "main")
        row = checker.judge(SPARK, checker.GATES[SPARK], self.current, self.fake_workflow, self.fake_tree)
        self.assertEqual(row["verdict"], "unknown")
        self.assertIn("not a 40-hex commit", row["detail"])

        self.pin(NEURALSPLICE, "COREGLASS_PIN_SHA", OTHER_SHA)  # OTHER_SHA is absent from trees
        status, _, err, report = self.cli()
        self.assertEqual((status, report["repos"][NEURALSPLICE]["verdict"]), (1, "unknown"))
        self.assertIn("not on GitHub", err)

    def test_rate_limit_and_truncated_trees_are_unknown(self):
        def limited(repo, sha):
            raise HTTPError("https://api.github.com", 403, "rate limit", {}, None)

        self.pin(SPARK, "COREGLASS_PIN")
        row = checker.judge(SPARK, checker.GATES[SPARK], self.current, self.fake_workflow, limited)
        self.assertEqual(row["verdict"], "unknown")
        self.assertIn("GITHUB_TOKEN", row["detail"])

        def truncated(repo, sha):
            raise checker.TreeTruncated("truncated listing")

        self.pin(MLX, "checkout")
        row = checker.judge(MLX, checker.GATES[MLX], self.current, self.fake_workflow, truncated)
        self.assertEqual((row["verdict"], row["pins"]), ("unknown", [CURRENT_SHA]))

    def test_absent_workflow_is_unknown_not_missing(self):
        self.workflows.clear()
        status, _, err, report = self.cli()
        self.assertEqual(status, 1)
        for repo in checker.GATES:
            self.assertEqual(report["repos"][repo]["verdict"], "unknown")
            self.assertIn("the workflow is absent", report["repos"][repo]["detail"])

    def test_receipt_is_written_before_the_failure_exit(self):
        self.pin(SPARK, "COREGLASS_PIN", STALE_SHA)
        self.trees[STALE_SHA] = {"gone": "not equal"}
        status, _, _, report = self.cli()
        self.assertEqual(status, 1)
        self.assertEqual(report["schema"], checker.SCHEMA)
        self.assertEqual(report["current_bundle"]["files"], len(self.current))
        self.assertEqual(report["repos"][SPARK]["verdict"], "stale")


class WiringTest(unittest.TestCase):
    ROOT = Path(checker.ROOT)

    def test_gates_name_every_repo_goal_g14_lists(self):
        self.assertEqual(checker.REPOS, (checker.COREGLASS, ANE, MLX, NEURALSPLICE, SPARK))
        self.assertEqual(set(checker.GATES), set(checker.REPOS) - {checker.COREGLASS})
        for gates in checker.GATES.values():
            for _, source in gates:
                self.assertIn(source, PIN_VARS | {"checkout"})

    def test_pull_requests_get_the_offline_tests_only(self):
        text = (self.ROOT / ".github/workflows/python-tests.yml").read_text(encoding="utf-8")
        found = re.search(r"  spec-pin-currency:\n(.*?)\n  \S", text, re.DOTALL)
        self.assertTrue(found, "the spec-pin-currency job is missing from python-tests.yml")
        job = found.group(1)
        self.assertIn("python3 -m unittest -v tools.ci.test_spec_pin_currency", job)
        # The live check's result does not depend on the pull request: a failing pin must not
        # red every PR here. It runs from spec-pin-currency.yml instead.
        self.assertNotIn("check_spec_pin_currency --specs", job)
        self.assertNotIn("ref: main", job)

    def test_the_live_check_runs_off_pull_requests_with_a_daily_net(self):
        text = (self.ROOT / ".github/workflows/spec-pin-currency.yml").read_text(encoding="utf-8")
        self.assertNotIn("pull_request", text)
        head = text.split("jobs:", 1)[0]
        self.assertIn("branches: [main]", head)
        self.assertIn("schedule", head)
        self.assertIn("workflow_dispatch", head)
        self.assertIn("ref: main", text)
        self.assertIn("path: main-checkout", text)
        self.assertIn("python3 -m tools.ci.check_spec_pin_currency --specs main-checkout/specs", text)
        self.assertIn("if: always()", text)
        self.assertIn("spec-pin-currency-", text)


def _yaml(text):
    return yaml.load(text, Loader=checker.WorkflowLoader)


def _walk(listings, repo, sha):
    """read_tree with the HTTP listing swapped for `listings`."""
    original = checker.tree_request
    checker.tree_request = listings
    try:
        return checker.read_tree(repo, sha)
    finally:
        checker.tree_request = original
