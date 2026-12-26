"""mas-fault: matched-task multi-level MAS fault attribution (Workbook #378)."""

import json
import tempfile
import unittest
from pathlib import Path

from coreglass import mas_fault
from coreglass.__main__ import build_parser


def doc(steps=(), edges=(), final=None, task_final=None, tools=None):
    return {"task": {"agents": ["planner", "coder", "reviewer"],
                     "handoffs": [dict(e) for e in edges],
                     **({"tools": [dict(t) for t in tools]} if tools is not None else {}),
                     **({"final": dict(task_final)} if task_final else {})},
            "trace": {"steps": [dict(s) for s in steps],
                      **({"final": dict(final)} if final else {})}}


def kinds(report):
    return [(f["kind"], f["layer"]) for f in report["findings"]]


class ChannelsTest(unittest.TestCase):
    def test_a_clean_run_attributes_nothing(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "planner", "output": "plan",
                    "handoff": {"to": "coder", "context": {"spec": "x", "constraints": "y"}}},
                   {"agent": "coder", "output": "code"}],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec", "constraints"]}],
            final={"agent": "coder", "output": "the answer", "ok": True}))
        self.assertTrue(report["ok"])
        self.assertIsNone(report["attribution"])
        self.assertEqual(report["edges"][0]["d_miss"], 0.0)

    def test_missing_context_is_protocol(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "planner", "output": "plan",
                    "handoff": {"to": "coder", "context": {"spec": "x"}}},
                   {"agent": "coder", "output": "code"}],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec", "constraints"]}]))
        self.assertEqual(report["attribution"], "P")
        self.assertAlmostEqual(report["edges"][0]["d_miss"], 0.5)
        self.assertEqual(report["primary"]["kind"], "missing-context")

    def test_the_miss_floor_is_exact(self):
        document = doc(
            steps=[{"agent": "planner", "output": "x",
                    "handoff": {"to": "coder", "context": {f"k{i}": 1 for i in range(17)}}}],
            edges=[{"from": "planner", "to": "coder", "requires": [f"k{i}" for i in range(20)]}])
        # 3/20 is exactly the 0.15 floor: it fires there, and only below it passes
        self.assertEqual(mas_fault.analyze(document)["attribution"], "P")
        self.assertTrue(mas_fault.analyze(document, miss=0.16)["ok"])
        document["task"]["handoffs"][0]["requires"].pop()  # 3/19: above every floor below 0.158
        document["trace"]["steps"][0]["handoff"]["context"] = {f"k{i}": 1 for i in range(16)}
        self.assertTrue(mas_fault.analyze(document, miss=0.16)["ok"])

    def test_an_edge_that_never_fired_misses_everything(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "planner", "output": "plan"}, {"agent": "reviewer", "output": "done"}],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec"]}]))
        self.assertEqual(report["attribution"], "P")
        self.assertEqual(report["primary"]["pos"], 0)
        self.assertEqual(report["edges"][0]["d_miss"], 1.0)
        self.assertIn("never fired", report["primary"]["detail"])

    def test_the_last_delivery_on_an_edge_is_the_one_that_counts(self):
        document = doc(
            steps=[{"agent": "planner", "output": "a",
                    "handoff": {"to": "coder", "context": {}}},
                   {"agent": "planner", "output": "retry",
                    "handoff": {"to": "coder", "context": {"spec": "x"}}}],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec"]}])
        self.assertTrue(mas_fault.analyze(document)["ok"])
        self.assertEqual(mas_fault.analyze(document)["edges"][0]["deliveries"], 2)

    def test_a_handoff_on_an_undeclared_edge_is_compatibility(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "planner", "output": "x",
                    "handoff": {"to": "reviewer", "context": {"spec": "s"}}}]))
        self.assertEqual(report["attribution"], "X")
        self.assertEqual(report["primary"]["kind"], "undeclared-edge")

    def test_a_malformed_call_is_compatibility(self):
        for call in ({"name": "unknown-tool", "args": {}, "ok": True},
                     {"name": "search", "args": {"bad": 1}, "ok": True}):
            report = mas_fault.analyze(doc(
                steps=[{"agent": "coder", "output": "x", "tools": [call]}],
                tools=[{"name": "search", "required_args": ["q"]}]))
            self.assertEqual(report["attribution"], "X")
            self.assertEqual(report["primary"]["kind"], "malformed-call")

    def test_an_admitted_call_that_errored_is_the_agent(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "coder", "output": "x",
                    "tools": [{"name": "search", "args": {"q": "y"}, "ok": False, "error": "404"}]}],
            tools=[{"name": "search", "required_args": ["q"]}]))
        self.assertEqual(report["attribution"], "A")
        self.assertEqual(report["primary"]["kind"], "tool-error")

    def test_a_steps_own_contract_and_flag_are_agent(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "coder", "output": "draft", "expect": "final"}]))
        self.assertEqual(report["attribution"], "A")
        self.assertEqual(report["primary"]["kind"], "step-contract")
        report = mas_fault.analyze(doc(steps=[{"agent": "coder", "output": "x", "ok": False}]))
        self.assertEqual(report["primary"]["kind"], "step-failed")

    def test_the_final_against_the_task_expectation(self):
        document = doc(
            steps=[{"agent": "reviewer", "output": "x"}],
            task_final={"agent": "reviewer", "expect": "answer: 42"},
            final={"agent": "reviewer", "output": "answer: 41"})
        self.assertEqual(mas_fault.analyze(document)["attribution"], "A")
        document["trace"]["final"]["output"] = "answer: 42"
        self.assertTrue(mas_fault.analyze(document)["ok"])

    def test_a_failed_final_without_an_expectation_is_the_agent(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "reviewer", "output": "x"}],
            final={"agent": "reviewer", "output": "x", "ok": False}))
        self.assertEqual(report["attribution"], "A")
        self.assertEqual(report["primary"]["kind"], "final-failed")

    def test_a_run_without_a_final_is_a_fault(self):
        for trace_final in (None, "null"):
            document = doc(steps=[{"agent": "reviewer", "output": "x"}],
                           task_final={"agent": "reviewer", "expect": "answer"})
            if trace_final == "null":
                document["trace"]["final"] = None
            report = mas_fault.analyze(document)
            self.assertFalse(report["ok"], trace_final)
            self.assertTrue(report["failed"], trace_final)
            self.assertEqual(report["primary"]["kind"], "final-missing", trace_final)
            self.assertEqual(report["attribution"], "A", trace_final)

    def test_an_error_text_counts_as_a_failed_call(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "coder", "output": "x",
                    "tools": [{"name": "search", "args": {"q": "y"}, "error": "timeout"}]}],
            tools=[{"name": "search", "required_args": ["q"]}]))
        self.assertEqual(report["attribution"], "A")
        self.assertEqual(report["primary"]["kind"], "tool-error")

    def test_a_never_fired_edge_is_a_fault_without_required_keys(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "planner", "output": "plan"}],
            edges=[{"from": "planner", "to": "coder"}]))
        self.assertEqual(report["attribution"], "P")
        self.assertEqual(report["primary"]["kind"], "missing-context")
        self.assertIn("never fired", report["primary"]["detail"])

    def test_a_sender_that_never_ran_is_still_the_protocol(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "coder", "output": "x", "ok": False}],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec"]}]))
        self.assertEqual(report["attribution"], "P")
        self.assertEqual(report["primary"]["kind"], "missing-context")
        self.assertEqual([c["kind"] for c in report["suppressed"]], ["step-failed"])

    def test_an_empty_tool_contract_admits_no_calls(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "coder", "output": "x",
                    "tools": [{"name": "rm", "args": {}, "ok": True}]}],
            tools=[]))
        self.assertEqual(report["attribution"], "X")
        self.assertEqual(report["primary"]["kind"], "malformed-call")

    def test_the_final_must_come_from_the_named_agent(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "coder", "output": "x"}],
            task_final={"agent": "reviewer", "expect": "answer"},
            final={"agent": "coder", "output": "answer", "ok": True}))
        self.assertEqual(report["attribution"], "X")
        self.assertEqual(report["primary"]["kind"], "wrong-answerer")

    def test_a_null_required_key_is_missing(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "planner", "output": "plan",
                    "handoff": {"to": "coder", "context": {"spec": None}}}],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec"]}]))
        self.assertEqual(report["attribution"], "P")


class SafeguardsTest(unittest.TestCase):
    def test_identical_signals_merge(self):
        bad = {"name": "unknown", "args": {}, "ok": True}
        report = mas_fault.analyze(doc(
            steps=[{"agent": "coder", "output": "x", "tools": [bad, bad]}],
            tools=[{"name": "search", "required_args": ["q"]}]))
        self.assertEqual(len(report["channels"]["F"]), 1)

    def test_a_step_downstream_of_missing_context_is_suppressed(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "planner", "output": "plan",
                    "handoff": {"to": "coder", "context": {}}},
                   {"agent": "coder", "output": "x", "ok": False}],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec"]}]))
        self.assertEqual(report["attribution"], "P")
        self.assertEqual([c["kind"] for c in report["suppressed"]], ["step-failed"])

    def test_a_late_sender_cannot_move_a_missing_handoff_after_its_symptoms(self):
        for sender_started_early in (False, True):
            with self.subTest(sender_started_early=sender_started_early):
                prefix = [{"agent": "planner", "output": "plan"}] if sender_started_early else []
                report = mas_fault.analyze(doc(
                    steps=prefix + [
                        {"agent": "coder", "ok": False,
                         "tools": [{"name": "search", "args": {"q": "draft"}, "ok": False}]},
                        {"agent": "reviewer", "ok": False},
                        {"agent": "planner", "output": "cleanup"},
                    ],
                    edges=[{"from": "planner", "to": "coder", "requires": ["spec"]}],
                    tools=[{"name": "search", "required_args": ["q"]}]))
                pos = len(prefix)
                self.assertEqual(report["attribution"], "P")
                self.assertEqual(report["primary"]["kind"], "missing-context")
                self.assertEqual(report["primary"]["pos"], pos)
                self.assertEqual([(c["kind"], c["pos"]) for c in report["suppressed"]],
                                 [("tool-error", pos), ("step-failed", pos)])
                self.assertEqual([c["pos"] for c in report["channels"]["Ym"]], [pos + 1])

    def test_a_failed_retry_cannot_move_missing_context_after_receiver_symptoms(self):
        report = mas_fault.analyze(doc(
            steps=[
                {"agent": "planner", "output": "plan",
                 "handoff": {"to": "coder", "context": {}}},
                {"agent": "coder", "ok": False,
                 "tools": [{"name": "search", "args": {"q": "draft"}, "ok": False}]},
                {"agent": "planner", "output": "retry",
                 "handoff": {"to": "coder", "context": {}}},
            ],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec"]}],
            tools=[{"name": "search", "required_args": ["q"]}]))
        self.assertEqual(report["attribution"], "P")
        self.assertEqual(report["primary"]["kind"], "missing-context")
        self.assertEqual(report["primary"]["pos"], 0)
        self.assertEqual(report["edges"][0]["deliveries"], 2)
        self.assertEqual([(c["kind"], c["pos"]) for c in report["suppressed"]],
                         [("tool-error", 1), ("step-failed", 1)])
        self.assertEqual(report["channels"]["F"], [])
        self.assertEqual(report["channels"]["Ym"], [])

    def test_a_late_bad_delivery_does_not_retroactively_blame_the_protocol(self):
        """A delivered-but-bad handoff is the sender's fault however late it lands; the
        receiver's earlier failure stays the primary - protocol missing-context is for
        edges that never fired at all."""
        report = mas_fault.analyze(doc(
            steps=[
                {"agent": "coder", "ok": False},
                {"agent": "planner", "output": "late",
                 "handoff": {"to": "coder", "context": {}}},
            ],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec"]}]))
        self.assertEqual(report["attribution"], "A")
        self.assertEqual(report["primary"]["kind"], "step-failed")
        self.assertEqual(report["primary"]["pos"], 0)
        self.assertEqual([(c["kind"], c["pos"]) for c in report["suppressed"]],
                         [])

    def test_the_onset_walk_stops_at_a_good_delivery_and_restarts_after_it(self):
        """[bad, good, bad] with the failure after the second bad: the fault dates
        to the second bad handoff - the first delivery of the still-unresolved
        streak - never to the first-ever bad handoff across the recovery (w13)."""
        report = mas_fault.analyze(doc(
            steps=[
                {"agent": "planner", "output": "v0",
                 "handoff": {"to": "coder", "context": {}}},
                {"agent": "coder", "output": "ok", "ok": True},
                {"agent": "planner", "output": "v1",
                 "handoff": {"to": "coder", "context": {"spec": "x"}}},
                {"agent": "planner", "output": "v2",
                 "handoff": {"to": "coder", "context": {}}},
                {"agent": "coder", "ok": False},
            ],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec"]}]))
        self.assertEqual([(c["kind"], c["pos"]) for c in report["channels"]["K"]],
                         [("missing-context", 3)])

    def test_a_repaired_handoff_yields_step_failed_not_missing_context(self):
        """w71's trace: planner forgets at 0, coder works, planner repairs at 2,
        coder fails at 3, planner forgets again at 4. The failure at 3 is the
        coder's own step failure (main's answer); the late bad delivery at 4
        keeps its K row without becoming the primary or hiding the failure."""
        report = mas_fault.analyze(doc(
            steps=[
                {"agent": "planner", "output": "v0",
                 "handoff": {"to": "coder", "context": {}}},
                {"agent": "coder", "output": "ok", "ok": True},
                {"agent": "planner", "output": "v1",
                 "handoff": {"to": "coder", "context": {"spec": "x"}}},
                {"agent": "coder", "ok": False},
                {"agent": "planner", "output": "v2",
                 "handoff": {"to": "coder", "context": {}}},
            ],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec"]}]))
        self.assertEqual(report["attribution"], "A")
        self.assertEqual(report["primary"]["kind"], "step-failed")
        self.assertEqual(report["primary"]["pos"], 3)
        self.assertEqual([(c["kind"], c["pos"]) for c in report["channels"]["K"]],
                         [("missing-context", 4)])

    def test_a_review_loop_blames_the_agent_that_broke_the_repair(self):
        """w71's loop: planner hands the spec to coder, coder fails its step,
        reviewer answers without the required notes, coder retries and fails
        again. The reviewer's own missing-context is an agent fault dated to
        the reviewer's step - not to the planner, and not to the protocol."""
        report = mas_fault.analyze(doc(
            steps=[
                {"agent": "planner", "output": "plan",
                 "handoff": {"to": "coder", "context": {"spec": "x"}}},
                {"agent": "coder", "output": "draft", "ok": False,
                 "handoff": {"to": "reviewer", "context": {"draft": "d"}}},
                {"agent": "reviewer", "output": "notes",
                 "handoff": {"to": "coder", "context": {}}},
                {"agent": "coder", "ok": False},
            ],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec"]},
                   {"from": "coder", "to": "reviewer", "requires": ["draft"]},
                   {"from": "reviewer", "to": "coder", "requires": ["notes"]}]))
        self.assertEqual(report["attribution"], "A")
        self.assertEqual([(c["kind"], c["pos"]) for c in report["channels"]["K"]],
                         [("missing-context", 2)])

    def test_a_later_bad_delivery_does_not_suppress_a_failure_after_a_good_delivery(self):
        report = mas_fault.analyze(doc(
            steps=[
                {"agent": "planner", "output": "plan",
                 "handoff": {"to": "coder", "context": {"spec": "v1"}}},
                {"agent": "coder", "ok": False},
                {"agent": "planner", "output": "drop",
                 "handoff": {"to": "coder", "context": {}}},
                {"agent": "coder", "ok": False},
                {"agent": "planner", "output": "still-dropped",
                 "handoff": {"to": "coder", "context": {}}},
            ],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec"]}]))
        self.assertEqual(report["attribution"], "A")
        self.assertEqual(report["primary"]["kind"], "step-failed")
        self.assertEqual(report["primary"]["pos"], 1)
        self.assertEqual([c["pos"] for c in report["channels"]["K"]], [2])
        self.assertEqual([(c["kind"], c["pos"]) for c in report["suppressed"]],
                         [("step-failed", 3)])

    def test_the_final_is_a_symptom_of_an_earlier_fault(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "planner", "output": "p",
                    "handoff": {"to": "coder", "context": {}}}],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec"]}],
            final={"agent": "coder", "output": "x", "ok": False}))
        self.assertEqual(report["attribution"], "P")
        self.assertEqual([c["layer"] for c in report["suppressed"]], ["Y"])
        self.assertTrue(report["failed"])

    def test_the_earliest_layer_wins(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "planner", "output": "plan",
                    "handoff": {"to": "coder", "context": {"spec": "s"}}},
                   {"agent": "coder", "output": "x",
                    "tools": [{"name": "unknown", "args": {}, "ok": True}]}],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec", "constraints"]}],
            tools=[{"name": "search", "required_args": ["q"]}]))
        # the handoff fault at step 0 precedes the malformed call at step 1
        self.assertEqual(report["primary"]["kind"], "missing-context")
        self.assertEqual(report["attribution"], "P")
        self.assertEqual([c["kind"] for c in report["channels"]["F"]], ["malformed-call"])
        # and an agent's own earlier fault precedes a later handoff fault
        report = mas_fault.analyze(doc(
            steps=[{"agent": "planner", "output": "bad", "expect": "good"},
                   {"agent": "coder", "output": "x",
                    "handoff": {"to": "reviewer", "context": {}}}],
            edges=[{"from": "coder", "to": "reviewer", "requires": ["draft"]}]))
        self.assertEqual(report["primary"]["kind"], "step-contract")
        self.assertEqual(report["attribution"], "A")


class JudgmentTest(unittest.TestCase):
    def test_a_flag_on_the_fault_step_corroborates(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "coder", "output": "x", "ok": False,
                    "judgments": [{"source": "verifier", "ok": False}]}]))
        self.assertTrue(report["judgments"]["corroborated"])

    def test_a_flag_with_no_channel_evidence_abstains(self):
        report = mas_fault.analyze(doc(
            steps=[{"agent": "coder", "output": "x",
                    "judgments": [{"source": "verifier", "ok": False}]}],
            final={"agent": "reviewer", "output": "done", "ok": True}))
        self.assertEqual(report["attribution"], "U")
        self.assertEqual(kinds(report), [("unexplained-flag", "J")])

    def test_a_failed_final_that_met_its_expectation_is_a_conflict(self):
        report = mas_fault.analyze(doc(
            task_final={"agent": "reviewer", "expect": "ok"},
            final={"agent": "reviewer", "output": "ok", "ok": False}))
        self.assertEqual(report["attribution"], "U")
        self.assertIn("conflict", {k for k, _ in kinds(report)})


class InputTest(unittest.TestCase):
    def test_malformed_documents_refuse(self):
        for bad in ({}, {"task": {}}, {"task": {"agents": []}, "trace": {}},
                    {"task": {"agents": ["a"], "handoffs": [{"from": "a", "to": "b"}]}, "trace": {"steps": []}},
                    {"task": {"agents": ["a"]}, "trace": {"steps": [{"agent": "b"}]}},
                    {"task": {"agents": ["a"]}, "trace": {"steps": [{"agent": "a", "expect": {"bad": 1}}]}},
                    {"task": {"agents": ["a"]}, "trace": {"steps": [{"agent": "a", "handoff": {"to": "a"}}]}},
                    {"task": {"agents": ["a"]}, "trace": {"steps": [{"agent": "a", "judgments": [{"ok": False}]}]}},
                    {"task": {"agents": ["a"]}, "trace": {"steps": [{"agent": "a", "tools": [{"name": "x", "args": []}]}]}}):
            with self.assertRaises(ValueError, msg=bad):
                mas_fault.analyze(bad)

    def test_the_floor_refuses_bad_values(self):
        document = doc(steps=[{"agent": "planner", "output": "x"}])
        for bad in (0, -0.1, 1.5, "x", float("nan"), True):
            with self.assertRaises(ValueError, msg=bad):
                mas_fault.analyze(document, miss=bad)


class CliTest(unittest.TestCase):
    def test_inspect_and_describe(self):
        document = doc(
            steps=[{"agent": "planner", "output": "x",
                    "handoff": {"to": "coder", "context": {}}}],
            edges=[{"from": "planner", "to": "coder", "requires": ["spec"]}])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            report = mas_fault.inspect(path)
        self.assertEqual(report["schema"], "coreglass/mas-fault/v1")
        self.assertEqual(report["prov"], "measured")
        text = mas_fault.describe(report)
        self.assertIn("attribution: P (protocol)", text)
        self.assertIn("d_miss 1.000", text)

    def test_the_command_is_wired(self):
        parser = build_parser()
        args = parser.parse_args(["mas-fault", "trace.json", "--miss", "0.2"])
        self.assertAlmostEqual(args.miss, 0.2)
        self.assertTrue(callable(args.fn))


if __name__ == "__main__":
    unittest.main()
