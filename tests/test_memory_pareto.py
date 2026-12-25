"""memory-pareto: questions that need no memory, and QA against serialized memory tokens (Workbook #357)."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import memory_pareto

THREE = (("full", 1000), ("compact", 400), ("bulky", 1500))


def doc(*questions, systems=THREE, **extra):
    """Questions of (score with an empty memory, then the score of each system)."""
    names = [name for name, _ in systems]
    return {"systems": [{"system": name, "tokens": tokens} for name, tokens in systems],
            "questions": [{"question": f"q{i}", "empty": empty, "scores": dict(zip(names, scores))}
                          for i, (empty, *scores) in enumerate(questions)], **extra}


# q2 needs no memory. With it, all three systems have a QA of 2/3 and only the cheapest one is on the frontier.
LEAKY = doc((0, 1, 1, 1), (0, 1, 0, 0), (1, 0, 1, 1))
LEAKY_TEXT = """\
QA over 2 of 3 questions. Left out: 1 with credit for an empty memory, 0 not tried with one, 0 without a score for each system
  full     1,000 tokens  QA 100.0% (66.7% before the check)  on the frontier
  compact    400 tokens  QA  50.0% (66.7% before the check)  on the frontier
  bulky    1,500 tokens  QA  50.0% (66.7% before the check)  dominated by full, compact
empty-memory-leak: credit with an empty memory on 1 of 3 questions, 0 allowed: q2. Such a question tests what the answer \
model knows and not the memory, and is left out of the QA
dominated: bulky gets a QA of 50.0% for 1,500 tokens, and full gets 100.0% for 1,000"""
ODD_NUMBERS = (float("nan"), float("inf"), float("-inf"), 10 ** 400, -(10 ** 400), True, "1", [1])


def kinds(report):
    return [(f["kind"], f["system"]) for f in report["findings"]]


def row(report, name):
    return next(r for r in report["systems"] if r["system"] == name)


def two(first, second, tokens=(400, 400)):
    """Two systems, and the scores of each on every question."""
    return doc(*[(0, a, b) for a, b in zip(first, second)], systems=tuple(zip(("a", "b"), tokens)))


class PaperTest(unittest.TestCase):
    """The writers of MemoraX W1 (arXiv:2612.37536): mean offline QA, and tokens in percent of the Quality Writer."""
    WRITERS = (("SFT", 32.2), ("Efficient", 47.9), ("Quality", 100))

    def test_each_writer_buys_its_score_with_tokens(self):
        report = memory_pareto.analyze(doc((0, 0.7668, 0.8936, 0.9249), systems=self.WRITERS))
        self.assertEqual((report["frontier"], report["ok"]), (["SFT", "Efficient", "Quality"], True))

    def test_a_writer_below_the_curve_is_dominated(self):
        report = memory_pareto.analyze(doc((0, 0.7668, 0.8936, 0.9249, 0.88), systems=(*self.WRITERS, ("other", 60))))
        self.assertEqual(kinds(report), [("dominated", "other")])
        self.assertEqual(row(report, "other")["dominated_by"], ["Efficient"])


class LeakTest(unittest.TestCase):
    def test_a_question_that_needs_no_memory_is_a_finding_and_is_in_no_mean(self):
        report = memory_pareto.analyze(LEAKY, candidate="compact")
        self.assertEqual(kinds(report), [("empty-memory-leak", None)])
        self.assertEqual((report["leaks"], report["questions"], report["counted"], report["ok"]), (["q2"], 3, 2, False))
        self.assertEqual([row(report, name)["qa"] for name, _ in THREE], [1.0, 0.5, 0.5])

    def test_the_leak_changes_which_systems_are_on_the_frontier(self):
        self.assertEqual(memory_pareto.analyze(LEAKY)["frontier"], ["compact", "full"])
        hidden = doc((0, 1, 1, 1), (0, 1, 0, 0), (0, 0, 1, 1))  # the same scores, with a harness that saw no leak
        self.assertEqual(memory_pareto.analyze(hidden)["frontier"], ["compact"])

    def test_any_credit_is_a_leak(self):
        for empty in (5e-324, 0.01, 1):
            with self.subTest(empty):
                self.assertEqual(memory_pareto.analyze(doc((0, 1, 1, 1), (empty, 1, 1, 1)))["leaks"], ["q1"])
        self.assertEqual(memory_pareto.analyze(doc((0, 1, 1, 1), (0.0, 1, 1, 1)))["leaks"], [])

    def test_more_leaks_than_allowed_is_a_regression(self):
        questions = [(0, 1, 0.5, 1), (1, 1, 1, 1), (0.5, 1, 1, 1)]
        for allowed, found in ((0, True), (1, True), (2, False), (3, False)):
            with self.subTest(allowed):
                report = memory_pareto.analyze(doc(*questions), candidate="full", max_leaks=allowed)
                self.assertEqual((kinds(report), report["ok"]), ([("empty-memory-leak", None)] if found else [], not found))
                self.assertEqual(report["counted"], 1)  # an allowed leak is in no mean either

    def test_a_question_that_was_not_tried_with_an_empty_memory_is_no_pass(self):
        absent = doc((0, 1, 0.5, 1), (0, 1, 1, 1))
        del absent["questions"][1]["empty"]
        for document in (absent, doc((0, 1, 0.5, 1), (None, 1, 1, 1))):
            report = memory_pareto.analyze(document, candidate="full", max_leaks=9)
            self.assertEqual((kinds(report), report["unchecked"], report["counted"]), ([("leak-not-checked", None)], ["q1"], 1))

    def test_a_finding_names_five_questions_and_the_report_names_all(self):
        report = memory_pareto.analyze(doc((0, 1, 0.5, 1), *[(1, 1, 1, 1)] * 7), candidate="full")
        self.assertIn("on 7 of 8 questions, 0 allowed: q1, q2, q3, q4, q5 and 2 more.", report["findings"][0]["detail"])
        self.assertEqual(len(report["leaks"]), 7)


class ScoreTest(unittest.TestCase):
    def test_a_question_without_every_score_is_left_out_for_all(self):
        report = memory_pareto.analyze(doc((0, 1, 0.5, 1), (0, 0, None, 1), (0, 0, 0)), candidate="full")
        self.assertEqual((kinds(report), report["unscored"], report["counted"]), ([("not-scored", None)], ["q1", "q2"], 1))
        self.assertIn("on 2 of 3 questions: q1 (compact), q2 (bulky).", report["findings"][0]["detail"])
        self.assertEqual((row(report, "full")["qa"], row(report, "full")["qa_before_check"]), (1.0, 1.0))

    def test_no_question_left_is_no_pass(self):
        for questions in ([(1, 1, 1, 1)], [(None, 1, 1, 1)], [(0, 1, 1, None)]):
            with self.subTest(questions):
                report = memory_pareto.analyze(doc(*questions), max_leaks=9)
                self.assertIn(("nothing-counted", None), kinds(report))
                self.assertEqual((report["ok"], report["frontier"]), (False, []))
                self.assertEqual({(r["qa"], r["on_frontier"]) for r in report["systems"]}, {(None, None)})
                self.assertIn("QA unknown", memory_pareto.describe(report))


class FrontierTest(unittest.TestCase):
    def test_more_tokens_for_the_same_score_is_dominated(self):
        report = memory_pareto.analyze(two([1, 0], [0, 1], tokens=(400, 401)))
        self.assertEqual((kinds(report), report["frontier"]), ([("dominated", "b")], ["a"]))

    def test_a_lower_score_for_the_same_tokens_is_dominated(self):
        report = memory_pareto.analyze(two([1, 0], [1, 0.5]))
        self.assertEqual((kinds(report), report["frontier"]), ([("dominated", "a")], ["b"]))

    def test_two_equal_systems_do_not_dominate_each_other(self):
        self.assertEqual(memory_pareto.analyze(two([1, 0], [0, 1]))["frontier"], ["a", "b"])

    def test_equal_means_are_equal_whatever_their_binary_sums_are(self):
        self.assertGreater(0.1 + 0.2, 0.3)
        self.assertEqual(memory_pareto.analyze(two([0.1, 0.2], [0.3, 0]))["frontier"], ["a", "b"])
        self.assertEqual(memory_pareto.analyze(two([0.1, 0.2], [0.3, 0.001]))["frontier"], ["b"])

    def test_the_order_of_the_systems_does_not_matter(self):
        for systems in (THREE, THREE[::-1]):
            scores = {"full": 1, "compact": 0.5, "bulky": 0.5}
            report = memory_pareto.analyze(doc((0, *[scores[name] for name, _ in systems]), systems=systems))
            self.assertEqual((report["frontier"], row(report, "bulky")["dominated_by"]), (["compact", "full"], ["full", "compact"]))

    def test_only_a_named_candidate_must_be_on_the_frontier(self):
        questions = ((0, 1, 1, 1), (0, 1, 0, 0))
        self.assertEqual(kinds(memory_pareto.analyze(doc(*questions))), [("dominated", "bulky")])
        self.assertEqual(kinds(memory_pareto.analyze(doc(*questions), candidate="full")), [])
        self.assertEqual(kinds(memory_pareto.analyze(doc(*questions, candidate="full"))), [])
        self.assertEqual(kinds(memory_pareto.analyze(doc(*questions, candidate="full"), candidate="bulky")), [("dominated", "bulky")])

    def test_a_system_without_a_token_count_is_no_pass(self):
        report = memory_pareto.analyze(two([1, 0], [1, 1], tokens=(400, None)), candidate="a")
        self.assertEqual((kinds(report), report["frontier"]), ([("no-token-count", "b")], ["a"]))
        self.assertIsNone(row(report, "b")["on_frontier"])
        self.assertIn("no token count", memory_pareto.describe(report))
        self.assertEqual(kinds(memory_pareto.analyze(two([1, 0], [1, 1], tokens=(400, None)), candidate="b")), [("no-token-count", "b")])


class InputTest(unittest.TestCase):
    def test_a_number_that_is_not_finite_or_too_large_is_refused(self):
        # A NaN is not above 0, so a plain comparison would take it for "no credit with an empty memory".
        for odd in ODD_NUMBERS:
            for place, document in (("empty", doc((0, 1, 1, 1), (odd, 1, 1, 1))), ("compact", doc((0, 1, 1, 1), (0, 1, odd, 1))),
                                    ("tokens", two([1], [1], tokens=(400, odd)))):
                with self.subTest(place=place, value=str(odd)[:12]), self.assertRaises(ValueError) as caught:
                    memory_pareto.analyze(document)
                self.assertIn(place, str(caught.exception))

    def test_the_largest_numbers_that_are_finite_are_fine(self):
        report = memory_pareto.analyze(two([1, 0], [1, 1], tokens=(5e-324, 1.7e308)))
        self.assertEqual((report["frontier"], report["ok"]), (["a", "b"], True))
        json.dumps(report, allow_nan=False)
        self.assertIn("1.7e+308 tokens", memory_pareto.describe(report))

    def test_refused(self):
        good = doc((0, 1, 1, 1))
        question = good["questions"][0]
        cases = {
            "expected {": {}, "questions[0]: expected {": {**good, "questions": [{"question": "q0", "empty": 0}]},
            "systems[0]: expected {": {**good, "systems": ["full", "compact"]},
            "two or more": doc((0, 1), systems=(("full", 1000),)),
            "system 'full' is listed twice": doc((0, 1), systems=(("full", 1000), ("full", 400))),
            "systems[0] system: expected a name": doc((0, 1, 1), systems=(("", 1000), ("compact", 400))),
            "tokens: must be more than 0": doc((0, 1, 1), systems=(("full", 0), ("compact", 400))),
            "question 'q0' is listed twice": {**good, "questions": [question, question]},
            "question: expected a name": {**good, "questions": [{**question, "question": 7}]},
            "system 'mem' is not in": {**good, "questions": [{**question, "scores": {"mem": 1}}]},
            "from 0 to 1, got 92.5": doc((0, 92.5, 1, 1)), "from 0 to 1, got -0.1": doc((-0.1, 1, 1, 1)),
            "candidate: system 'mem' is not in": {**good, "candidate": "mem"}, "candidate: expected a name": {**good, "candidate": []},
        }
        for message, document in cases.items():
            with self.subTest(message), self.assertRaises(ValueError) as caught:
                memory_pareto.analyze(document)
            self.assertIn(message, str(caught.exception))
        for allowed in (-1, 1.5, True):
            with self.subTest(allowed), self.assertRaises(ValueError):
                memory_pareto.analyze(good, max_leaks=allowed)


class CliTest(unittest.TestCase):
    def run_cli(self, content, *argv):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eval.json"
            path.write_text(content if isinstance(content, str) else json.dumps(content))
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), self.assertRaises(SystemExit) as stop:
                cli.main(["memory-pareto", str(path), *argv])
        return stop.exception.code, out.getvalue()

    def test_findings_end_with_1(self):
        self.assertEqual(self.run_cli(LEAKY), (1, LEAKY_TEXT + "\n"))

    def test_a_clean_candidate_ends_with_0(self):
        code, out = self.run_cli(LEAKY, "--candidate", "compact", "--max-leaks", "1", "--json")
        self.assertEqual((code, json.loads(out)["schema"], json.loads(out)["findings"]), (0, "coreglass/memory-pareto/v1", []))
        code, out = self.run_cli(LEAKY, "--candidate", "compact", "--max-leaks", "1")
        self.assertIn("  compact    400 tokens  QA  50.0% (66.7% before the check)  on the frontier  <- candidate\n", out)

    def test_a_file_with_a_number_that_is_not_finite_ends_with_2(self):
        text = json.dumps(doc((0, 1, 1, 1), (0.25, 1, 1, 1)))
        for odd in ("NaN", "Infinity", "-Infinity", "1e999", "1" + "0" * 400, "1" + "0" * 5000):
            with self.subTest(odd[:12]):
                code, out = self.run_cli(text.replace("0.25", odd), "--max-leaks", "9")
                self.assertEqual(code, 2, out)
                self.assertIn("coreglass memory-pareto: error: ", out)

    def test_an_unknown_candidate_ends_with_2(self):
        self.assertEqual(self.run_cli(LEAKY, "--candidate", "mem")[0], 2)


if __name__ == "__main__":
    unittest.main()
