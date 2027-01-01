"""G26: the gate of the five-action browser workflow. The `browser-workflow` CI job runs the browser."""

import contextlib
import copy
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from coreglass import action_loop
from tools.ci import browser_workflow as wf

GIB = 1024 ** 3


def receipt(rounds=30, ms=200.0):
    return {"schema": wf.SCHEMA, "prov": "measured", "interfaces": ["lo"], "peak_rss_bytes": GIB,
            "machine": {"cpus": 4.0, "memory_bytes": 8 * GIB},
            "rounds": [{"n": n, "total_ms": 5 * ms,
                        "actions": [{"action": action, "total_ms": ms, "rss_bytes": GIB, "confirmed": True}
                                    for action in wf.ACTIONS]} for n in range(rounds)]}


class Gate(unittest.TestCase):
    def broken(self, change, message, **budget):
        doc = copy.deepcopy(receipt())
        change(doc)
        gate = wf.analyze(doc, **budget)
        self.assertFalse(gate["ok"])
        self.assertIn(message, " / ".join(gate["findings"]))

    def test_a_run_under_every_budget_passes(self):
        gate = wf.analyze(receipt())
        self.assertEqual((gate["ok"], gate["findings"]), (True, []))
        self.assertEqual(gate["action_p95_ms"], dict.fromkeys(wf.ACTIONS, 200.0))
        self.assertEqual((gate["workflow"]["p95_ms"], gate["peak_rss_bytes"]), (1000.0, GIB))

    def test_one_slow_action_is_not_hidden_by_the_four_fast_ones(self):
        def slow(doc):
            for entry in doc["rounds"][:2]:  # 2 of 30 rounds are past the 95th percentile
                entry["actions"][2]["total_ms"] = 1500
        self.broken(slow, "select p95 is 1500 ms")

    def test_five_fast_actions_can_still_be_a_slow_workflow(self):
        self.broken(lambda doc: [e.update(total_ms=1500) for e in doc["rounds"][:2]], "workflow p95 is 1500 ms")

    def test_peak_rss_counts_every_action_and_the_time_between_them(self):
        self.broken(lambda doc: doc["rounds"][7]["actions"][4].update(rss_bytes=4 * GIB), "peak RSS")
        self.broken(lambda doc: doc.update(peak_rss_bytes=4 * GIB), "peak RSS")

    def test_a_missing_reordered_failed_or_unconfirmed_action_breaks_the_run(self):
        self.broken(lambda doc: doc["rounds"][3]["actions"].pop(), "round 3: ran navigate, type, select, click,")
        self.broken(lambda doc: doc["rounds"][3]["actions"].reverse(), "not the five actions in order")
        self.broken(lambda doc: doc["rounds"][3]["actions"][1].update(error="no OCR word"), "type: no OCR word")
        self.broken(lambda doc: doc["rounds"][3]["actions"][1].pop("confirmed"), "type: not confirmed")

    def test_the_machine_the_network_and_the_sample_are_gated(self):
        self.broken(lambda doc: doc["machine"].update(cpus=8), "ran on 8 CPUs")
        self.broken(lambda doc: doc["machine"].update(memory_bytes=16 * GIB), "16.00 GiB")
        self.broken(lambda doc: doc.update(interfaces=["eth0", "lo"]), "not offline")
        self.broken(lambda doc: doc.update(prov="demo"), "not measured")
        self.broken(lambda doc: doc["rounds"].__delitem__(slice(19, None)), "19 rounds")

    def test_a_receipt_that_measures_nothing_is_refused(self):
        for change in ({"rounds": []}, {"schema": "x"}, {"peak_rss_bytes": float("nan")}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                wf.analyze(receipt() | change)


class Confirm(unittest.TestCase):
    def test_waits_through_a_navigation_and_then_for_the_wanted_state(self):
        browser = mock.Mock()
        browser.evaluate.side_effect = [action_loop.ActionLoopError("no context"), {"name": "Al"}, {"name": "Alice"}]
        wf.confirm(browser, {"name": "Alice"})
        self.assertEqual(browser.evaluate.call_count, 3)

    def test_a_page_that_never_gets_there_is_an_error(self):
        browser = mock.Mock()
        browser.evaluate.return_value = {"name": "", "trusted": True}
        with self.assertRaisesRegex(action_loop.ActionLoopError, "did not confirm"):
            wf.confirm(browser, {"name": "Alice"}, timeout=0)


class Run(unittest.TestCase):
    def test_a_failed_action_ends_its_round_and_the_exit_code_follows_the_gate(self):
        def act(_browser, _sampler, _screen, action, text, _do):
            time.sleep(0.001)  # a round of 0.0 ms is refused
            row = {"action": action, "text": text, "total_ms": 1.0, "rss_bytes": 1}
            return row | ({"error": "lost"} if failing and action == "select" else {"confirmed": True})

        browser = mock.MagicMock()
        browser.return_value.__enter__.return_value.call.return_value = {"product": "Fake/1"}
        machine = {"cpus": 4.0, "memory_bytes": 8 * GIB}
        for failing in (False, True):
            with self.subTest(failing=failing), tempfile.TemporaryDirectory() as out, \
                    mock.patch.object(wf.browser_action_loop, "Browser", browser), \
                    mock.patch.object(wf, "act", act), mock.patch.object(wf, "adopt_orphans"), \
                    mock.patch.object(wf.action_loop_budget, "machine", return_value=machine), \
                    mock.patch.object(wf.socket, "if_nameindex", return_value=[(1, "lo")]), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = wf.main(["--browser", "x", "-o", out, "--rounds", "20"])
                doc = json.loads((Path(out) / "receipt.json").read_text())
                self.assertEqual((code, doc["gate"]["ok"], doc["target"]), (int(failing), not failing, "hosted"))
                self.assertEqual([row["action"] for row in doc["rounds"][0]["actions"]],
                                 list(wf.ACTIONS[:3] if failing else wf.ACTIONS))


class Workflow(unittest.TestCase):
    def test_the_vm_runs_only_a_dispatch_on_main_and_both_jobs_are_offline(self):
        text = (Path(__file__).resolve().parents[1] / ".github/workflows/action-loop.yml").read_text()
        hosted, vm = text.split("  browser-workflow:\n")[1].split("  m1-browser-workflow:\n")
        vm = vm.split("\n  m1-desktop:")[0]
        self.assertIn("--network none --cpus=4 --memory=8g --memory-swap=8g", hosted)
        self.assertIn("if: github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main'", vm)
        # The guest's image lacks the key that signs its packages: one pinned key, checks left on.
        self.assertRegex(vm, r"key=[0-9A-F]{40}\n")
        self.assertIn('pacman-key --lsign-key "$key"', vm)
        self.assertNotIn("SigLevel", vm)
        # An installed Chromium that does not start is repaired, not skipped.
        self.assertIn("if ! chromium --version; then", vm)
        self.assertIn("chromium libatomic\n", vm)
        self.assertIn("unshare --net", vm)
        self.assertIn("--m1", vm)


if __name__ == "__main__":
    unittest.main()
