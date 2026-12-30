"""G26: gate the ANE-offloaded vision decode latency receipt and its offline CI verification."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import ane_vision_decode as avd
from coreglass.__main__ import main
from tools.ci import ane_vision_decode_receipt as verify_ci

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "ane" / "vision-decode-m1-vm.json"
WORKFLOW = ROOT / ".github" / "workflows" / "python-tests.yml"


def fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def kinds(report):
    return sorted(f["kind"] for f in report["findings"])


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            main([*(str(a) for a in argv)])
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return code, out.getvalue(), err.getvalue()


class Fixture(unittest.TestCase):
    def test_the_m1_vm_vision_decode_receipt_passes_the_gate(self):
        doc = fixture()
        self.assertEqual(doc["schema"], avd.SCHEMA)
        self.assertEqual(doc["prov"], "measured")
        report = avd.check(doc)
        self.assertEqual(report["schema"], avd.REPORT_SCHEMA)
        self.assertTrue(report["ok"], report["findings"])
        self.assertEqual(report["findings"], [])
        self.assertLess(report["mean_ms"], 200.0)
        self.assertLess(report["max_sample_ms"], 200.0)
        self.assertEqual(report["cpu_fallbacks"], 0)
        self.assertEqual(report["path"], "ane")
        self.assertEqual(report["configured_memory_bytes"], 8 * 1024 ** 3)
        self.assertTrue(all(report["checks"].values()), report["checks"])
        text = avd.describe(report)
        self.assertIn("Apple M1", text)
        self.assertIn("0 CPU fallbacks", text)
        self.assertIn("PASS latency_under_budget", text)
        self.assertNotIn("FINDING", text)

    def test_the_mean_matches_the_listed_executions(self):
        doc = fixture()
        samples = doc["latency"]["samples_ms"]
        self.assertEqual(len(samples), doc["execution"]["executions"])
        self.assertAlmostEqual(sum(samples) / len(samples), doc["latency"]["mean_ms"], delta=0.05)


class Findings(unittest.TestCase):
    def assertFinding(self, doc, kind, *, budget_ms=None):
        report = avd.check(doc, budget_ms=budget_ms)
        self.assertFalse(report["ok"])
        self.assertIn(kind, kinds(report), report["findings"])
        self.assertIn(f"FINDING {kind}:", avd.describe(report))
        return report

    def test_a_cpu_path_is_not_the_ane_path(self):
        doc = fixture()
        doc["execution"]["path"] = "cpu"
        self.assertFinding(doc, "not-ane-path")

    def test_the_step_backend_counts_as_the_path(self):
        doc = fixture()
        del doc["execution"]["path"]
        doc["step"]["backend"] = "Apple Neural Engine"
        self.assertTrue(avd.check(doc)["ok"])
        doc["step"]["backend"] = "ANE"
        doc["execution"]["path"] = "cpu"
        with self.assertRaisesRegex(ValueError, "disagrees"):
            avd.check(doc)

    def test_any_cpu_fallback_fails_the_zero_fallback_gate(self):
        doc = fixture()
        doc["execution"]["cpu_fallbacks"] = 1
        doc["execution"]["fallback_events"] = ["execution 7: shape fallback"]
        report = self.assertFinding(doc, "cpu-fallback")
        self.assertFalse(report["checks"]["zero_cpu_fallback"])
        self.assertTrue(report["checks"]["ane_path"])

    def test_cpu_fallback_time_is_also_a_fallback(self):
        doc = fixture()
        doc["execution"]["cpu_fallback_ms"] = 0.5
        self.assertFinding(doc, "cpu-fallback")

    def test_the_mean_must_be_strictly_below_the_budget(self):
        doc = fixture()
        doc["latency"]["mean_ms"] = 200.0
        doc["latency"]["samples_ms"] = [200.0] * len(doc["latency"]["samples_ms"])
        report = self.assertFinding(doc, "latency-over-budget")
        self.assertFalse(report["checks"]["latency_under_budget"])

    def test_one_slow_execution_fails_even_with_a_low_mean(self):
        doc = fixture()
        doc["latency"]["samples_ms"][3] = 200.1
        doc["latency"]["mean_ms"] = round(sum(doc["latency"]["samples_ms"]) / len(doc["latency"]["samples_ms"]), 2)
        self.assertFinding(doc, "execution-over-budget")

    def test_the_cli_budget_overrides_the_receipt(self):
        report = avd.check(fixture(), budget_ms=150.0)
        self.assertFalse(report["ok"])
        self.assertEqual(kinds(report), ["execution-over-budget", "latency-over-budget"])
        self.assertEqual(report["budget_ms"], 150.0)

    def test_only_the_m1_plain_chip_is_accepted(self):
        for chip in ("Apple M1 Max", "Apple M1 Pro", "Apple M1 Ultra", "Apple M2", "Apple T6001"):
            with self.subTest(chip=chip):
                doc = fixture()
                doc["machine"]["chip"] = chip
                self.assertFinding(doc, "not-m1")

    def test_the_vm_must_be_8_gib(self):
        doc = fixture()
        doc["machine"]["configured_memory_bytes"] = 4 * 1024 ** 3
        report = self.assertFinding(doc, "memory-not-8gib")
        self.assertFalse(report["checks"]["memory_8gib"])

    def test_a_bare_metal_or_empty_vm_is_not_the_vm(self):
        doc = fixture()
        doc["machine"]["vm"] = False
        self.assertFinding(doc, "not-vm")
        doc["machine"]["vm"] = ""
        self.assertFinding(doc, "not-vm")

    def test_the_step_must_be_a_vision_decode(self):
        doc = fixture()
        doc["step"]["name"] = "text-decode"
        self.assertFinding(doc, "not-vision-decode")

    def test_only_a_measured_receipt_counts(self):
        doc = fixture()
        doc["prov"] = "modeled"
        report = self.assertFinding(doc, "not-measured")
        self.assertFalse(report["checks"]["measured"])


class Integrity(unittest.TestCase):
    def test_a_mean_that_does_not_match_the_samples_is_refused(self):
        doc = fixture()
        doc["latency"]["mean_ms"] = 120.0
        with self.assertRaisesRegex(ValueError, "averages"):
            avd.check(doc)

    def test_fallback_counts_must_agree_with_the_events(self):
        doc = fixture()
        doc["execution"]["fallback_events"] = ["execution 2: fallback"]
        with self.assertRaisesRegex(ValueError, "fallback_events"):
            avd.check(doc)

    def test_the_execution_count_must_match_the_samples(self):
        doc = fixture()
        doc["execution"]["executions"] = 3
        with self.assertRaisesRegex(ValueError, "executions"):
            avd.check(doc)

    def test_a_wrong_schema_is_refused(self):
        doc = fixture()
        doc["schema"] = "coreglass/other/v1"
        with self.assertRaisesRegex(ValueError, "schema"):
            avd.check(doc)


class CommandLine(unittest.TestCase):
    def test_the_fixture_passes_and_prints_json_when_asked(self):
        code, out, err = run_cli("ane-vision-decode", FIXTURE, "--json")
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertEqual(report["schema"], avd.REPORT_SCHEMA)
        self.assertTrue(report["ok"])

    def test_the_text_ends_like_the_json(self):
        code, out, _ = run_cli("ane-vision-decode", FIXTURE)
        self.assertEqual(code, 0)
        self.assertIn("PASS zero_cpu_fallback", out)

    def test_a_tight_budget_exits_one(self):
        code, out, _ = run_cli("ane-vision-decode", FIXTURE, "--budget-ms", "100", "--json")
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(out)["ok"])

    def test_a_malformed_receipt_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text('{"schema": "coreglass/ane-vision-decode/v1"}', encoding="utf-8")
            code, _, err = run_cli("ane-vision-decode", path)
        self.assertEqual(code, 2)
        self.assertIn("missing", err)


def report_json(doc=None, **kwargs):
    return json.dumps(avd.check(doc or fixture(), **kwargs), indent=1)


def runner(report, *, returncode=0, attempts=()):
    def run(python, receipt, budget_ms):
        return {"returncode": returncode, "stdout": report, "stderr": "",
                "attempts": None if attempts is None else list(attempts)}
    return run


class OfflineVerification(unittest.TestCase):
    def test_the_offline_verdict_records_every_gate(self):
        verdict = verify_ci.verify(FIXTURE, seen=["lo"], run=runner(report_json(), attempts=()))
        self.assertEqual(verdict["schema"], verify_ci.SCHEMA)
        self.assertTrue(verdict["ok"], verdict["checks"])
        self.assertEqual(verdict["receipt"]["path"], "tests/fixtures/ane/vision-decode-m1-vm.json")
        self.assertEqual(len(verdict["receipt"]["sha256"]), 64)
        self.assertEqual(verdict["offline"], {"isolated_network": True, "interfaces": ["lo"], "external_calls": 0,
                                             "trace": "injected runner"})
        self.assertTrue(all(verdict["checks"].values()))

    def test_an_outbound_attempt_fails_the_offline_verdict(self):
        verdict = verify_ci.verify(FIXTURE, seen=["lo"], run=runner(
            report_json(), attempts=["123 socket(AF_INET, SOCK_STREAM, IPPROTO_TCP) = -1 ENETUNREACH"]))
        self.assertFalse(verdict["ok"])
        self.assertFalse(verdict["checks"]["no_outbound_calls"])
        self.assertEqual(verdict["offline"]["external_calls"], 1)

    def test_an_untraced_run_does_not_read_as_offline(self):
        verdict = verify_ci.verify(FIXTURE, seen=["lo"], run=runner(report_json(), attempts=None))
        self.assertFalse(verdict["ok"])
        self.assertFalse(verdict["checks"]["traced"])
        self.assertIsNone(verdict["offline"]["external_calls"])

    def test_a_space_with_another_interface_is_not_isolated(self):
        verdict = verify_ci.verify(FIXTURE, seen=["eth0", "lo"], run=runner(report_json(), attempts=()))
        self.assertFalse(verdict["ok"])
        self.assertFalse(verdict["checks"]["offline_namespace"])

    def test_a_failing_checker_fails_the_verdict(self):
        doc = fixture()
        doc["execution"]["path"] = "cpu"
        verdict = verify_ci.verify(FIXTURE, seen=["lo"], run=runner(report_json(doc), returncode=1, attempts=()))
        self.assertFalse(verdict["ok"])
        self.assertFalse(verdict["checks"]["ane_path"])
        self.assertFalse(verdict["checks"]["exit_zero"])

    def test_only_ip_family_trace_lines_count_as_outbound(self):
        log = ("100 socket(AF_UNIX, SOCK_STREAM|SOCK_CLOEXEC, 0) = 3\n"
               "100 connect(3, {sa_family=AF_UNIX, sun_path=\"/tmp/x\"}, 110) = -1 ENETUNREACH\n"
               "100 socket(AF_NETLINK, SOCK_RAW, NETLINK_ROUTE) = 4\n"
               "100 socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP) = -1 ENETUNREACH\n"
               "100 connect(5, {sa_family=AF_INET6, sin6_port=htons(443)}, 28) = -1 ENETUNREACH\n")
        self.assertEqual(len(verify_ci._attempts(log)), 2)

    def test_main_refuses_without_an_isolated_namespace(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(verify_ci, "interfaces", return_value=["eth0", "lo"]):
                code = verify_ci.main(["--require-isolated-network", "--out", tmp])
            self.assertEqual(code, 2)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_main_writes_the_verdict_receipt_and_exits_zero(self):
        saved = list(verify_ci.REPO.iterdir())
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(verify_ci, "interfaces", return_value=["lo"]), \
                    mock.patch.object(verify_ci, "default_child",
                                      return_value=(runner(report_json(), attempts=()), "injected runner")):
                code = verify_ci.main(["--require-isolated-network", "--out", tmp])
            self.assertEqual(code, 0)
            verdict = json.loads((Path(tmp) / verify_ci.OUT_NAME).read_text(encoding="utf-8"))
            self.assertTrue(verdict["ok"])
            self.assertEqual(verdict["offline"]["interfaces"], ["lo"])
        self.assertEqual(list(verify_ci.REPO.iterdir()), saved)

    def test_the_audit_hook_traces_the_checker_with_no_outbound_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            result = verify_ci.child_hooked(sys.executable, FIXTURE, 200.0, trace)
        self.assertEqual(result["returncode"], 0, result["stderr"][-300:])
        self.assertEqual(result["attempts"], [])
        self.assertTrue(json.loads(result["stdout"])["ok"])

    def test_the_audit_hook_sees_an_outbound_attempt(self):
        # Negative control: an egress attempt the hook cannot see would prove nothing.
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            env = {k: v for k, v in os.environ.items() if k != "COREGLASS_AIR_GAPPED"}
            subprocess.run([sys.executable, "-c", verify_ci.HOOK_TRACER, str(trace), "xray", "--audit-hf",
                            "org/model", "--json"], cwd=verify_ci.REPO, env=env, capture_output=True,
                           text=True, timeout=60, check=False)
            attempts = verify_ci._hook_attempts(trace.read_text(encoding="utf-8"))
        self.assertTrue(attempts)
        self.assertIn("huggingface.co", attempts[0])

    def test_ci_runs_the_verification_in_an_empty_namespace(self):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("  ane-vision-decode-receipt:", workflow)
        self.assertIn("-m tools.ci.ane_vision_decode_receipt", workflow)
        self.assertIn("--require-isolated-network", workflow)
        self.assertIn("unshare --net", workflow)
        self.assertIn("out/ane-vision-decode/", workflow)
        self.assertIn("if-no-files-found: error", workflow)


if __name__ == "__main__":
    unittest.main()
