"""The egress audit receipt: air-gapped mode makes no external call, and an attempt fails the audit."""

import ast
import inspect
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.ci import airgap_audit as audit

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/python-tests.yml"


class Receipt(unittest.TestCase):
    def test_the_receipt_lists_no_external_call_and_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "receipt.json"
            receipt = audit.audit(out)
            written = json.loads(out.read_text())
        self.assertEqual(written, receipt)
        self.assertEqual(receipt["schema"], "coreglass/airgap-audit-receipt/v1")
        self.assertEqual(receipt["job"], "airgap_audit_coreglass")
        self.assertEqual(receipt["external_calls"], 0)
        self.assertEqual(receipt["external_call_list"], [])
        self.assertEqual(receipt["verdict"], "pass")
        self.assertEqual(receipt["failures"], [])
        self.assertEqual(audit.exit_code(receipt), 0)
        self.assertIn("network namespace is the backstop", receipt["scope"])
        self.assertIn("external_calls counts the scenarios only", receipt["scope"])
        self.assertTrue(receipt["detector_control"]["events"], "the control's own trace is not published")
        self.assertEqual([record["name"] for record in receipt["scenarios"]], list(audit.SCENARIOS))
        for record in receipt["scenarios"]:
            self.assertTrue(record["refused"], f"{record['name']}: {record['outcome']} {record['message']}")
            self.assertIn("air-gapped", record["message"])
            self.assertEqual(record["external_calls"], [])
            self.assertEqual(record["untraceable"], [])
            self.assertEqual(record["events"], [], f"{record['name']} opened a socket")

    def test_the_receipt_names_the_tested_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)

            def git(*args):
                # Some hosts' git guard refuses a commit by any other identity (see test_ledger_commit).
                return subprocess.run(["git", "-c", "user.name=Joshua Warren",
                                       "-c", "user.email=816217+joshuaswarren@users.noreply.github.com",
                                       "-c", "commit.gpgsign=false", *args],
                                      cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

            with mock.patch.object(audit, "REPO", repo):
                git("init", "-q")
                self.assertIsNone(audit._checkout()["commit"])  # no commit yet
                (repo / "a").write_text("1")
                git("add", "a")
                git("commit", "-qm", "a")
                head = git("rev-parse", "HEAD")
                self.assertEqual(audit._checkout(), {"commit": head, "modified": False})
                (repo / "a").write_text("22")
                self.assertEqual(audit._checkout(), {"commit": head, "modified": True})
        checkout = {"commit": "a" * 40, "modified": False}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(audit, "_checkout", return_value=checkout):
            out = Path(tmp) / "receipt.json"
            audit.audit(out)
            written = json.loads(out.read_text())
        self.assertEqual({key: written[key] for key in checkout}, checkout)

    def test_a_checkout_that_git_cannot_describe_is_not_called_unmodified(self):
        failed = subprocess.CompletedProcess(["git"], 128, stdout="", stderr="fatal")
        for result in ({"return_value": failed}, {"side_effect": OSError("no git")}):
            with self.subTest(result), mock.patch.object(audit.subprocess, "run", **result):
                self.assertEqual(audit._checkout(), {"commit": None, "modified": None})

    def test_an_interrupted_audit_leaves_no_earlier_receipt(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(audit, "_spawn", side_effect=KeyboardInterrupt):
            out = Path(tmp) / "receipt.json"
            out.write_text("an earlier pass")
            with self.assertRaises(KeyboardInterrupt):
                audit.audit(out)
            self.assertFalse(out.exists())

    def test_the_control_proves_the_audit_can_see_egress(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt = audit.audit(Path(tmp) / "receipt.json")
        control = receipt["detector_control"]
        self.assertTrue(control["ok"])
        self.assertEqual(sorted(control["detected"]), sorted(control["attempts"]))

    def test_an_external_call_fails_the_receipt(self):
        # The guard off: every scenario then reaches for the network, the hook records and aborts
        # the attempt in place, and the receipt must report it and fail.
        with tempfile.TemporaryDirectory() as tmp:
            receipt = audit.audit(Path(tmp) / "receipt.json", air_gapped=False)
        self.assertEqual(receipt["verdict"], "fail")
        self.assertGreater(receipt["external_calls"], 0)
        self.assertEqual(len(receipt["external_call_list"]), receipt["external_calls"])
        self.assertEqual(audit.exit_code(receipt), 1)
        for record in receipt["scenarios"]:
            self.assertFalse(record["refused"], record["name"])
            self.assertTrue(record["external_calls"], record["name"])


class Judge(unittest.TestCase):
    @staticmethod
    def record(name, refused=True, external=(), untraceable=(), interfaces=("lo",)):
        return {"name": name, "refused": refused, "outcome": "refused" if refused else "not-refused",
                "message": "outbound HTTP request refused in air-gapped mode", "detail": {},
                "external_calls": list(external), "ip_sockets_opened": 0, "events": [],
                "untraceable": list(untraceable), "interfaces": list(interfaces)}

    @staticmethod
    def control(detected=("connect", "getaddrinfo", "urlopen"), outcome="returned", interfaces=("lo",)):
        attempts = ["connect", "getaddrinfo", "urlopen"]
        return {"name": audit.CONTROL, "outcome": outcome,
                "detail": {"attempts": attempts, "detected": list(detected)},
                "external_calls": [], "events": [], "untraceable": [], "interfaces": list(interfaces)}

    def test_a_clean_run_passes(self):
        receipt = audit._receipt([self.record("a")], self.control(), ["lo"], False, True)
        self.assertEqual(receipt["verdict"], "pass")
        self.assertEqual(audit.exit_code(receipt), 0)

    def test_one_external_call_in_one_scenario_fails(self):
        entry = {"event": "socket.getaddrinfo", "target": "huggingface.co", "external": True}
        receipt = audit._receipt([self.record("a"), self.record("b", external=[entry])],
                                 self.control(), ["lo"], False, True)
        self.assertEqual(receipt["verdict"], "fail")
        self.assertEqual(receipt["external_calls"], 1)
        self.assertEqual(receipt["external_call_list"], [{"scenario": "b", **entry}])
        self.assertEqual(audit.exit_code(receipt), 1)

    def test_a_scenario_the_guard_let_through_fails(self):
        receipt = audit._receipt([self.record("a", refused=False)], self.control(), ["lo"], False, True)
        self.assertEqual(receipt["verdict"], "fail")
        self.assertEqual(receipt["external_calls"], 0)
        self.assertEqual(audit.exit_code(receipt), 1)

    def test_a_blind_detector_is_not_a_pass(self):
        receipt = audit._receipt([self.record("a")], self.control(detected=["connect"]), ["lo"], False, True)
        self.assertEqual(receipt["verdict"], "fail")
        self.assertFalse(receipt["detector_control"]["ok"])
        self.assertEqual(audit.exit_code(receipt), 2)

    def test_the_required_network_namespace_is_checked(self):
        receipt = audit._receipt([self.record("a")], self.control(), ["eth0", "lo"], True, True)
        self.assertEqual(receipt["verdict"], "fail")
        self.assertFalse(receipt["isolation"]["only_loopback"])
        self.assertEqual(audit.exit_code(receipt), 2)

    def test_a_child_that_left_the_namespace_fails_the_required_isolation(self):
        receipt = audit._receipt([self.record("a", interfaces=["eth0", "lo"])], self.control(), ["lo"], True, True)
        self.assertEqual(receipt["verdict"], "fail")
        self.assertFalse(receipt["isolation"]["children_only_loopback"])
        self.assertEqual(audit.exit_code(receipt), 2)

    def test_a_control_without_evidence_is_not_a_pass(self):
        # A control child that died before its attempts, or that saw none, proves nothing.
        for control in (self.control(detected=(), outcome="child-failed"),
                        {"name": audit.CONTROL, "outcome": "returned", "detail": {},
                         "external_calls": [], "events": [], "untraceable": [], "interfaces": ["lo"]}):
            receipt = audit._receipt([self.record("a")], control, ["lo"], False, True)
            self.assertEqual(receipt["verdict"], "fail")
            self.assertFalse(receipt["detector_control"]["ok"])
            self.assertEqual(audit.exit_code(receipt), 2)

    def test_a_blind_detector_outranks_the_egress_it_saw(self):
        # The receipt proves nothing when it cannot see egress, whatever else it recorded.
        entry = {"event": "socket.getaddrinfo", "target": "huggingface.co", "external": True}
        receipt = audit._receipt([self.record("a", external=[entry])], self.control(detected=["connect"]),
                                 ["lo"], False, True)
        self.assertEqual(receipt["external_calls"], 1)
        self.assertEqual(audit.exit_code(receipt), 2)

    def test_a_process_the_audit_cannot_trace_fails_the_scenario(self):
        spawn = {"event": "subprocess.Popen", "target": "ssh"}
        receipt = audit._receipt([self.record("a", untraceable=[spawn])], self.control(), ["lo"], False, True)
        self.assertEqual(receipt["verdict"], "fail")
        self.assertIn("cannot trace", receipt["failures"][0])
        self.assertEqual(audit.exit_code(receipt), 1)

    def test_a_child_that_hangs_is_a_failed_scenario_and_the_receipt_is_still_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(audit.subprocess, "run", side_effect=audit.subprocess.TimeoutExpired("py", 180)):
                record = audit._spawn("hf_forensics.audit", Path(tmp) / "hung.json", air_gapped=True)
        self.assertEqual(record["outcome"], "child-failed")
        self.assertIn("180 s", record["message"])
        receipt = audit._receipt([record], self.control(), ["lo"], False, True)
        self.assertEqual(receipt["verdict"], "fail")
        self.assertEqual(audit.exit_code(receipt), 1)

    def test_a_child_that_wrote_no_record_is_a_failed_scenario(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = audit._spawn("no such scenario", Path(tmp) / "missing.json", air_gapped=True)
        self.assertEqual(record["outcome"], "child-failed")
        self.assertFalse(record["refused"])
        receipt = audit._receipt([record], self.control(), ["lo"], False, True)
        self.assertEqual(receipt["verdict"], "fail")
        self.assertEqual(audit.exit_code(receipt), 1)


class Hook(unittest.TestCase):
    def test_an_external_address_is_recorded_and_aborted(self):
        tracer = audit.Tracer()
        for event, args in (("socket.connect", (None, ("198.51.100.7", 80))),
                            ("socket.sendto", (None, ("huggingface.co", 443))),
                            ("socket.getaddrinfo", ("huggingface.co", 443, 0, 0, 0)),
                            ("socket.gethostbyname", ("gpu-box.example",))):
            with self.assertRaises(audit.EgressDetected):
                tracer.hook(event, args)
        self.assertEqual(len(tracer.external), 4)
        self.assertTrue(all(entry["external"] for entry in tracer.events))

    def test_bytes_hosts_and_sendmsg_are_read_too(self):
        tracer = audit.Tracer()
        for event, args in (("socket.connect", (None, (b"198.51.100.7", 80))),
                            ("socket.sendmsg", (None, ("198.51.100.7", 80))),
                            ("socket.getaddrinfo", (b"huggingface.co", 443, 0, 0, 0)),
                            ("socket.gethostbyname", (b"gpu-box.example",))):
            with self.assertRaises(audit.EgressDetected):
                tracer.hook(event, args)
        self.assertEqual([entry["target"] for entry in tracer.external],
                         ["198.51.100.7", "198.51.100.7", "huggingface.co", "gpu-box.example"])

    def test_a_reverse_lookup_is_an_external_call_too(self):
        tracer = audit.Tracer()
        with self.assertRaises(audit.EgressDetected):
            tracer.hook("socket.getnameinfo", (("198.51.100.7", 80),))
        tracer.hook("socket.getnameinfo", (("127.0.0.1", 8777),))
        self.assertEqual([entry["target"] for entry in tracer.external], ["198.51.100.7"])

    def test_a_process_a_scenario_spawns_is_refused_and_recorded(self):
        tracer = audit.Tracer()
        with self.assertRaises(audit.Untraceable):
            tracer.hook("subprocess.Popen", ("ssh", ["ssh", "gpu-box"], None, None))
        self.assertEqual(tracer.untraceable, [{"event": "subprocess.Popen", "target": "ssh"}])
        self.assertEqual(tracer.external, [])

    def test_loopback_and_unix_addresses_are_not_external_calls(self):
        tracer = audit.Tracer()
        for event, args in (("socket.connect", (None, ("127.0.0.1", 8777))),
                            ("socket.connect", (None, ("::1", 8777))),
                            ("socket.connect", (None, "/run/nscd/socket")),
                            ("socket.getaddrinfo", ("localhost", 8777, 0, 0, 0)),
                            ("socket.getaddrinfo", (None, 0, 0, 0, 0)),
                            ("socket.__new__", (None, 2, 1, 0))):
            tracer.hook(event, args)
        self.assertEqual(tracer.external, [])
        self.assertEqual(len(tracer.ip_sockets), 1)  # an unconnected IP socket is not a call


class Coverage(unittest.TestCase):
    @staticmethod
    def guarded_modules():
        """Every coreglass module that calls airgap.guard, however it imported the module."""
        modules = set()
        for path in sorted((ROOT / "coreglass").rglob("*.py")):
            tree = ast.parse(path.read_text())
            aliases = set()
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias for alias in node.names if alias.name.split(".")[-1] == "airgap"]
                    aliases |= {alias.asname or alias.name.split(".")[-1] for alias in names}
                elif isinstance(node, ast.ImportFrom):
                    names = [alias for alias in node.names if alias.name == "airgap"]
                    aliases |= {alias.asname or "airgap" for alias in names}
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "guard"):
                    continue
                parts = []
                value = node.func.value
                while isinstance(value, ast.Attribute):
                    parts.append(value.attr)
                    value = value.value
                if isinstance(value, ast.Name):
                    parts.append(value.id)
                if parts and parts[0] in aliases:
                    modules.add(path.stem)
        return modules

    def test_every_module_that_guards_an_outbound_call_has_a_scenario(self):
        # A fetch site that grows a guard, or appears without one, must not slip past the audit:
        # the receipt only covers what a scenario drives.
        guarded = self.guarded_modules()
        self.assertEqual(guarded, {"export", "hf_forensics", "mtp_audit", "range_health", "tensor_xray"})
        driven = "\n".join(inspect.getsource(scenario) for scenario in audit.SCENARIOS.values())
        for module in sorted(guarded):
            self.assertIn(f"from coreglass import {module}", driven,
                          f"coreglass/{module}.py guards an outbound call that no scenario drives")


class Job(unittest.TestCase):
    def test_ci_runs_the_audit_and_publishes_the_receipt(self):
        workflow = WORKFLOW.read_text()
        self.assertIn("  airgap_audit_coreglass:", workflow)
        self.assertIn("-m tools.ci.airgap_audit", workflow)
        self.assertIn("--require-isolated-network", workflow)
        self.assertIn("out/airgap-audit-receipt.json", workflow)
        # the negative control: the same audit with the guard off has to fail the job
        self.assertIn("--guard-off", workflow)
        self.assertIn('if [ "$code" -ne 1 ]', workflow)
        # exit 1 alone is not evidence: a child that never ran ends there too
        self.assertIn('sys.exit("the guard-off receipt lists no external call"', workflow)


if __name__ == "__main__":
    unittest.main()
