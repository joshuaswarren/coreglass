"""The egress audit receipt: air-gapped mode makes no external call, and an attempt fails the audit."""

import json
import tempfile
import unittest
from pathlib import Path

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
        self.assertEqual([record["name"] for record in receipt["scenarios"]], list(audit.SCENARIOS))
        for record in receipt["scenarios"]:
            self.assertTrue(record["refused"], f"{record['name']}: {record['outcome']} {record['message']}")
            self.assertIn("air-gapped", record["message"])
            self.assertEqual(record["external_calls"], [])
            self.assertEqual(record["events"], [], f"{record['name']} opened a socket")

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
    def record(name, refused=True, external=()):
        return {"name": name, "refused": refused, "outcome": "refused" if refused else "not-refused",
                "message": "outbound HTTP request refused in air-gapped mode", "detail": {},
                "external_calls": list(external), "ip_sockets_opened": 0, "events": []}

    @staticmethod
    def control(detected=("connect", "getaddrinfo", "urlopen")):
        attempts = ["connect", "getaddrinfo", "urlopen"]
        return {"name": audit.CONTROL, "detail": {"attempts": attempts, "detected": list(detected)},
                "external_calls": [], "events": []}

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


if __name__ == "__main__":
    unittest.main()
