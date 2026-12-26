"""budget-cdf: attempts solved within a token budget and the subset sign-flip guard (Workbook #331)."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import budget_cdf

ARMS = ["base", "adapter"]
UNGRADED = "ungraded"


def rows(setting, task, base, adapter):
    """Attempts of one task: a number is a solved attempt's tokens, None a failed attempt."""
    out = []
    for arm, attempts in (("base", base), ("adapter", adapter)):
        for tokens in attempts:
            row = {"setting": setting, "task": task, "arm": arm}
            if tokens == UNGRADED:
                row["solved"] = None
            elif tokens is None:
                row["solved"] = False
            else:
                row.update(solved=True, tokens=tokens)
            out.append(row)
    return out


def doc(*groups, **extra):
    return {"arms": ARMS, "attempts": [row for group in groups for row in group], **extra}


def pick(report, budget, task_set, setting=0):
    return next(r for r in report["settings"][setting]["rows"] if r["budget"] == budget and r["set"] == task_set)


def kinds(report):
    return [f["kind"] for f in report["findings"]]


# The adapter leads by 50 points on the two complete tasks. The third task lost one sandbox, so the curve
# leaves it out, and on it the adapter solves nothing: over all three tasks the base leads.
FLIP = doc(rows("high", "a", [100, None], [50, 60]), rows("high", "b", [100, None], [50, 60]),
           rows("high", "c", [100, 100], [None, UNGRADED]), rows("high", "d", [100, 100], [None, UNGRADED]))


class CurveTest(unittest.TestCase):
    def setUp(self):
        self.report = budget_cdf.analyze(
            doc(rows("high", "a", [10, 30], [10, 20]), rows("high", "b", [40, None], [20, None])), budgets=[20, 30])

    def test_the_curve_counts_attempts_solved_within_each_cost(self):
        curves = self.report["settings"][0]["curves"]
        self.assertEqual(curves["base"], [[10, 0.25], [30, 0.5], [40, 0.75]])
        self.assertEqual(curves["adapter"], [[10, 0.25], [20, 0.75]])  # two attempts at 20 are one step

    def test_a_budget_includes_an_attempt_that_costs_exactly_that_much(self):
        row = pick(self.report, 20, "complete")
        self.assertEqual((row["base"], row["candidate"], row["delta"]), (0.25, 0.75, 0.5))
        self.assertEqual(pick(self.report, 30, "complete")["base"], 0.5)

    def test_no_limit_is_the_plain_solve_rate(self):
        row = pick(self.report, None, "all-graded")
        self.assertEqual((row["base"], row["candidate"], row["delta"]), (0.75, 0.75, 0.0))

    def test_the_curve_agrees_with_the_rows(self):
        for arm, field in zip(ARMS, ("base", "candidate")):
            for budget in (20, 30, None):
                steps = [s for t, s in self.report["settings"][0]["curves"][arm] if budget is None or t <= budget]
                self.assertEqual(steps[-1], pick(self.report, budget, "complete")[field])

    def test_median_and_tokens_per_solved_attempt(self):
        setting = self.report["settings"][0]
        self.assertEqual(setting["median_solved"], {"base": 30, "adapter": 20})
        cost = setting["tokens_per_solved"]["both-solve"]
        self.assertEqual(cost["tasks"], 2)
        self.assertAlmostEqual(cost["ratio"], (50 / 3) / (80 / 3))

    def test_the_interval_is_paired_by_task(self):
        # per-task differences at 20 tokens: 0.5 and 0.5, so there is no spread between the tasks
        self.assertEqual(pick(self.report, 20, "complete")["ci95"], [0.5, 0.5])
        # at 30: 0 and 0.5. mean 0.25, sd 0.35355, t(1) = 12.706
        low, high = pick(self.report, 30, "complete")["ci95"]
        self.assertAlmostEqual(low, 0.25 - 12.706 * 0.25)
        self.assertAlmostEqual(high, 0.25 + 12.706 * 0.25)

    def test_one_task_has_no_interval(self):
        report = budget_cdf.analyze(doc(rows("high", "a", [10], [20])))
        self.assertIsNone(pick(report, None, "complete")["ci95"])

    def test_default_budgets_are_the_quartiles_of_solved_attempts(self):
        report = budget_cdf.analyze(doc(rows("high", "a", [10, 20], [30, None]), rows("high", "b", [40, 50], [None, None])))
        self.assertEqual([r["budget"] for r in report["settings"][0]["rows"] if r["set"] == "complete"], [20, 30, 40, None])

    def test_nothing_solved_still_reports(self):
        report = budget_cdf.analyze(doc(rows("high", "a", [None], [None])))
        self.assertEqual(report["settings"][0]["curves"], {"base": [], "adapter": []})
        self.assertIsNone(report["settings"][0]["tokens_per_solved"]["both-solve"])
        self.assertIn("0.0% -> 0.0%", budget_cdf.describe(report))


class TaskSetTest(unittest.TestCase):
    def test_an_ungraded_attempt_is_not_a_failure(self):
        report = budget_cdf.analyze(doc(rows("high", "a", [10, UNGRADED], [10, 10]), rows("high", "b", [10, 10], [10, 10])))
        self.assertEqual(pick(report, None, "all-graded")["base"], 1.0)
        self.assertEqual(report["settings"][0]["left_out"], ["a"])

    def test_complete_means_complete_in_every_setting(self):
        report = budget_cdf.analyze(doc(
            rows("low", "a", [10], [10]), rows("low", "b", [10], [10]),
            rows("high", "a", [10], [10]), rows("high", "b", [10], [UNGRADED])))
        self.assertEqual([s["left_out"] for s in report["settings"]], [["b"], []])  # b is not graded for both at high
        self.assertEqual([pick(report, None, "complete", i)["tasks"] for i in (0, 1)], [1, 1])

    def test_a_task_missing_from_one_setting_is_not_complete(self):
        report = budget_cdf.analyze(doc(rows("low", "a", [10], [10]), rows("low", "b", [10], [10]),
                                        rows("high", "a", [10], [10])))
        self.assertEqual(report["settings"][0]["left_out"], ["b"])

    def test_full_named_subset_matches_all_graded_without_changing_partial_sets(self):
        report = budget_cdf.analyze(doc(
            rows("low", "z", [10, None], [10, 15]), rows("low", "a", [10, 20], [12, None]),
            rows("high", "a", [10, None], [20, 30]),
            rows("high", "z", [10, None], [UNGRADED, UNGRADED]),
            subsets={"named": ["z", "a"], "partial": ["a"]}, budgets=[15],
        ))
        for i, setting in enumerate(report["settings"]):
            for budget in (15, None):
                whole = pick(report, budget, "all-graded", i)
                named = pick(report, budget, "named", i)
                self.assertEqual(named, {**whole, "set": "named"})
                if whole["ci95"] is not None:
                    self.assertIsNot(named["ci95"], whole["ci95"])
                self.assertEqual(pick(report, budget, "partial", i)["tasks"], 1)
            self.assertEqual(pick(report, None, "complete", i)["tasks"], 1)
        self.assertEqual(report["settings"][0]["left_out"], ["z"])
        self.assertEqual(report["settings"][1]["one_arm_only"], {"base": ["z"], "adapter": []})

    def test_attempts_per_task_can_expect_more_than_the_file_lists(self):
        report = budget_cdf.analyze(doc(rows("high", "a", [10], [10]), attempts_per_task=3))
        self.assertEqual(kinds(report), ["empty-subset"])
        self.assertFalse(report["ok"])

    def test_every_task_weighs_the_same_when_attempts_differ(self):
        report = budget_cdf.analyze(doc(rows("high", "a", [10, 10, 10], [10, 10, 10]),
                                        rows("high", "b", [None, UNGRADED, UNGRADED], [None, None, None])))
        self.assertEqual(pick(report, None, "all-graded")["base"], 0.5)  # not 3 of 4 attempts


class OneArmTest(unittest.TestCase):
    """A task that only one arm was graded on is in no comparison, so the report must name it."""

    GROUPS = [rows("high", t, [10], [10]) for t in ("a", "b")] + [rows("high", f"h{i}", [10], [UNGRADED]) for i in range(8)]

    def test_tasks_that_one_arm_lost_are_a_finding(self):
        report = budget_cdf.analyze(doc(*self.GROUPS))
        lost = [f"h{i}" for i in range(8)]
        self.assertEqual(report["settings"][0]["one_arm_only"], {"base": lost, "adapter": []})
        self.assertEqual([(f["kind"], f["arm"], f["tasks"]) for f in report["findings"]], [("one-arm-only", "base", lost)])
        self.assertFalse(report["ok"])
        self.assertIn("8 of 10 tasks are graded for base only and are in no comparison; base solves 100.0% there: "
                      "h0, h1, h2, h3, h4 and 3 more", budget_cdf.describe(report))
        self.assertEqual(pick(report, None, "all-graded")["tasks"], 2)

    def test_an_arm_with_no_row_at_all_counts_the_same(self):
        only = [row for row in rows("high", "c", [10], [None]) if row["arm"] == "adapter"]
        report = budget_cdf.analyze(doc(rows("high", "a", [10], [10]), only))
        self.assertEqual([(f["arm"], f["tasks"]) for f in report["findings"]], [("adapter", ["c"])])
        self.assertIn("adapter solves 0.0% there", report["findings"][0]["detail"])

    def test_a_task_lost_for_both_arms_is_counted_but_favours_nobody(self):
        report = budget_cdf.analyze(doc(rows("high", "a", [10], [10]), rows("high", "b", [UNGRADED], [UNGRADED])))
        self.assertEqual(report["settings"][0]["never_graded"], ["b"])
        self.assertEqual(report["findings"], [])
        self.assertIn("1 tasks graded for both; 1 never graded", budget_cdf.describe(report))

    def test_every_task_of_the_file_is_accounted_for(self):
        setting = budget_cdf.analyze(doc(*self.GROUPS, rows("high", "n", [UNGRADED], [UNGRADED]),
                                         rows("high", "p", [10, 10], [10, UNGRADED])))["settings"][0]
        lost = sum(len(tasks) for tasks in setting["one_arm_only"].values())
        self.assertEqual((setting["rows"][0]["tasks"], lost, len(setting["never_graded"])), (3, 8, 1))


class PublishedFlipTest(unittest.TestCase):
    """The card of the OpenCode adapter, Terminal-Bench 2.1 at `xhigh`: 72.6% -> 75.0% on the 82 tasks of its table,
    78.1% -> 76.7% on the 73 complete tasks of its chart.

    The attempts are rebuilt from those four numbers: 171 and 168 of 219 solved on the complete tasks, 5 and 11 of 18
    on the nine others. The real attempts are not published."""

    @staticmethod
    def tasks(prefix, count, graded, base, adapter, lost):
        def attempts(solved, i):
            return [1000 if k < solved else None for k in range(i, count * graded, count)] + [UNGRADED] * lost
        return [rows("xhigh", f"{prefix}{i}", attempts(base, i), attempts(adapter, i)) for i in range(count)]

    def test_the_published_end_points_flip(self):
        report = budget_cdf.analyze(doc(*self.tasks("c", 73, 3, 171, 168, 0), *self.tasks("p", 9, 2, 5, 11, 1)))
        table, curve = pick(report, None, "all-graded"), pick(report, None, "complete")
        self.assertEqual([(r["tasks"], round(100 * r["base"], 1), round(100 * r["candidate"], 1)) for r in (table, curve)],
                         [(82, 72.6, 75.0), (73, 78.1, 76.7)])
        self.assertTrue(curve["sign_flip"])
        self.assertIn(("sign-flip", None), [(f["kind"], f["budget"]) for f in report["findings"]])


class SignFlipTest(unittest.TestCase):
    def test_the_complete_subset_changes_who_leads(self):
        report = budget_cdf.analyze(FLIP, budgets=[1000])
        self.assertEqual(pick(report, None, "complete")["delta"], 0.5)
        self.assertEqual(pick(report, None, "all-graded")["delta"], -0.25)
        self.assertTrue(pick(report, None, "complete")["sign_flip"])
        self.assertFalse(report["ok"])
        flips = [(f["metric"], f["budget"], f["subset"]) for f in report["findings"]]
        self.assertEqual(flips, [("solved", 1000, "complete"), ("solved", None, "complete")])
        self.assertIn("+50.0 points against base on the 2 complete tasks but -25.0 on all 4", report["findings"][0]["detail"])

    def test_a_flip_at_one_budget_only(self):
        # within 60 tokens the base solves nothing on any set, so only the budgets above it flip
        report = budget_cdf.analyze(FLIP, budgets=[60, 100])
        self.assertEqual([f["budget"] for f in report["findings"]], [100, None])

    def test_the_same_sign_on_both_sets_passes(self):
        report = budget_cdf.analyze(doc(rows("high", "a", [100, None], [50, 60]), rows("high", "b", [100, 100], [50, UNGRADED])))
        self.assertGreater(pick(report, None, "all-graded")["delta"], 0)
        self.assertEqual(report["findings"], [])
        self.assertTrue(report["ok"])

    def test_a_tie_on_one_set_is_not_a_flip(self):
        report = budget_cdf.analyze(doc(rows("high", "a", [100, None], [50, 60]), rows("high", "b", [100, 100], [None, None]),
                                        rows("high", "c", [None, None], [50, UNGRADED]), rows("high", "d", [100, 100], [100, None])))
        self.assertEqual(pick(report, None, "all-graded")["delta"], 0.0)
        self.assertLess(pick(report, None, "complete")["delta"], 0)
        self.assertNotIn("sign-flip", kinds(report))

    def test_thirds_that_cancel_are_exactly_zero(self):
        # +1/3 +1/3 -2/3 is 1e-17 or so in floats, which would give this tie a sign
        report = budget_cdf.analyze(doc(
            rows("high", "a", [10, None, None], [10, 10, None]), rows("high", "b", [None, None, None], [10, None, None]),
            rows("high", "c", [10, 10, 10], [10, None, None]), rows("high", "d", [None, None, None], [10, UNGRADED, None])))
        self.assertEqual(pick(report, None, "complete")["delta"], 0.0)
        self.assertNotIn("sign-flip", kinds(report))

    def test_a_named_subset_is_guarded_too(self):
        groups = [rows("high", "a", [10], [None]), rows("high", "b", [None], [10]), rows("high", "c", [None], [10])]
        report = budget_cdf.analyze(doc(*groups, subsets={"hard": ["a"]}))
        self.assertEqual(pick(report, None, "hard")["delta"], -1.0)
        self.assertEqual({f["subset"] for f in report["findings"]}, {"hard"})

    def test_tokens_per_solved_attempt_can_flip_on_the_tasks_both_solve(self):
        # cheaper on the shared task, but the tasks that only the adapter solves are expensive
        report = budget_cdf.analyze(doc(rows("high", "a", [100], [50]), rows("high", "b", [None], [900])), budgets=[1000])
        cost = report["settings"][0]["tokens_per_solved"]
        self.assertEqual((cost["both-solve"]["ratio"], cost["all-graded"]["ratio"]), (0.5, 4.75))
        self.assertEqual([(f["kind"], f["metric"], f["subset"]) for f in report["findings"]],
                         [("sign-flip", "tokens", "both-solve")])


class SignFlipEdgeTest(unittest.TestCase):
    """Where the guard must stay quiet, and where a small or one-sided difference must still count."""

    # The adapter fails "a" and solves "b" and "c", so it leads overall and trails on "a" alone.
    SPLIT = [rows("high", "a", [10], [None]), rows("high", "b", [None], [10]), rows("high", "c", [None], [10])]

    @staticmethod
    def flips(document, **kwargs):
        return [(f["metric"], f["budget"], f["subset"]) for f in budget_cdf.analyze(document, **kwargs)["findings"]
                if f["kind"] == "sign-flip"]

    @staticmethod
    def shared_task(base, adapter):
        """One task that both arms solve at these costs, and one that only the base solves, at a high cost."""
        return doc(rows("high", "a", base, adapter), rows("high", "b", [9e9] * len(base), [None] * len(adapter)))

    def test_equal_token_costs_are_a_tie_however_they_are_written(self):
        # (0.1 + 0.7) / 2 is 0.39999999999999997 in floats, which made the adapter look 1.0000000000000002x as expensive
        for base, adapter in (([0.1, 0.7], [0.4, 0.4]), ([1.1, 2.2, 3.3], [2.2] * 3), ([10, 20, 30], [20] * 3)):
            with self.subTest(base=base):
                document = self.shared_task(base, adapter)
                self.assertEqual(self.flips(document), [])
                cost = budget_cdf.analyze(document)["settings"][0]["tokens_per_solved"]
                self.assertEqual(cost["both-solve"]["ratio"], 1.0)
                self.assertLess(cost["all-graded"]["ratio"], 1)

    def test_one_token_in_a_billion_is_still_a_difference(self):
        self.assertEqual(self.flips(self.shared_task([10**9], [10**9 + 1])), [("tokens", None, "both-solve")])
        self.assertEqual(self.flips(self.shared_task([10**9], [10**9])), [])

    def test_an_arm_that_solves_nothing_has_no_token_cost_to_flip(self):
        report = budget_cdf.analyze(doc(rows("high", "a", [10], [None]), rows("high", "b", [20], [None])))
        self.assertEqual(report["settings"][0]["tokens_per_solved"], {"both-solve": None, "all-graded": None})
        self.assertEqual(report["findings"], [])

    def test_exchanging_the_arms_gives_the_same_flips(self):
        for document in (FLIP, doc(*self.SPLIT, subsets={"x": ["a"]}), self.shared_task([100], [101])):
            found = self.flips(document)
            self.assertTrue(found)
            self.assertEqual(self.flips({**document, "arms": ARMS[::-1]}), found)

    def test_the_order_of_the_attempts_does_not_matter(self):
        self.assertEqual(budget_cdf.analyze({**FLIP, "attempts": FLIP["attempts"][::-1]}), budget_cdf.analyze(FLIP))

    def test_a_flip_starts_at_exactly_the_budget_that_pays_for_it(self):
        groups = [rows("high", "a", [50], [None]), rows("high", "b", [None], [50]), rows("high", "c", [None], [50])]
        document = doc(*groups, subsets={"x": ["a"]})
        self.assertEqual(self.flips(document, budgets=[49, 50]), [("solved", 50, "x"), ("solved", None, "x")])

    def test_a_flip_that_closes_again_is_seen_at_its_own_budget_only(self):
        # every task is solved by both in the end, and the quartiles of the costs lie above the crossing
        groups = [rows("high", f"t{i}", [100], [100]) for i in range(8)]
        groups += [rows("high", "p", [60], [40]), rows("high", "q", [40], [60]), rows("high", "r", [40], [60])]
        document = doc(*groups, subsets={"x": ["p"]})
        self.assertEqual(self.flips(document, budgets=[39, 40, 59, 60]), [("solved", 40, "x"), ("solved", 59, "x")])
        self.assertEqual(self.flips(document), [])

    def test_two_subsets_that_disagree_do_not_flip_a_tie(self):
        # each subset is compared with all graded tasks, where nobody leads
        report = budget_cdf.analyze(doc(*self.SPLIT[:2], subsets={"x": ["a"], "y": ["b"]}))
        self.assertEqual([pick(report, None, name)["delta"] for name in ("all-graded", "x", "y")], [0.0, -1.0, 1.0])
        self.assertEqual(report["findings"], [])

    def test_a_subset_of_every_task_never_flips(self):
        self.assertEqual(self.flips(doc(*self.SPLIT, subsets={"x": ["c", "b", "a", "a"]})), [])

    def test_a_task_graded_for_one_arm_only_takes_no_side_in_a_subset(self):
        # "d" is an adapter win that no comparison may use: with it, "x" would tie and hide the flip
        only_adapter = rows("high", "d", [UNGRADED], [10])
        report = budget_cdf.analyze(doc(*self.SPLIT, only_adapter, subsets={"x": ["a", "d"]}))
        self.assertEqual((pick(report, None, "x")["tasks"], pick(report, None, "x")["delta"]), (1, -1.0))
        self.assertEqual(set(kinds(report)), {"one-arm-only", "sign-flip"})

    def test_a_flip_names_the_one_setting_it_is_in(self):
        low = [rows("low", task, [10], [10]) for task in "abc"]
        report = budget_cdf.analyze(doc(*low, *self.SPLIT, subsets={"x": ["a"]}))
        self.assertEqual({f["setting"] for f in report["findings"]}, {"high"})


class InputTest(unittest.TestCase):
    def test_bad_input_is_refused(self):
        good = rows("high", "a", [10], [10])
        bad = {
            "no attempts": {"arms": ARMS, "attempts": []},
            "a list": [],
            "one arm": {"arms": ["base"], "attempts": good},
            "the same arm twice": {"arms": ["base", "base"], "attempts": good},
            "an arm that is not named": {"arms": ["base", "other"], "attempts": good},
            "a solved attempt without tokens": doc([{**good[0], "tokens": None}, good[1]]),
            "a solved attempt with no cost": doc([{**good[0], "tokens": 0}, good[1]]),
            "a boolean cost": doc([{**good[0], "tokens": True}, good[1]]),
            "a score instead of a verdict": doc([{**good[0], "solved": 1}, good[1]]),
            "no task name": doc([{**good[0], "task": ""}, good[1]]),
            "a row that is not an object": doc(["x"]),
            "more attempts than expected": doc(rows("high", "a", [10, 10], [10, 10]), attempts_per_task=1),
            "zero attempts expected": doc(good, attempts_per_task=0),
            "no task graded for both arms": doc(rows("high", "a", [10], [UNGRADED])),
            "a budget of zero": doc(good, budgets=[0]),
            "a budget that is not a list": doc(good, budgets=30000),
            "an unknown task in a subset": doc(good, subsets={"hard": ["zzz"]}),
            "an empty subset": doc(good, subsets={"hard": []}),
            "a reserved subset name": doc(good, subsets={"complete": ["a"]}),
            "a subset member that is a list": doc(good, subsets={"hard": [["a"]]}),
            "a subset member that is an object": doc(good, subsets={"hard": [{"task": "a"}]}),
            "a cost too large for a float": doc([{**good[0], "tokens": 10**400}, good[1]]),
            "a budget too large for a float": doc(good, budgets=[10**400]),
        }
        for name, document in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                budget_cdf.analyze(document)


class CommandTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def run_cli(self, document, *argv):
        path = self.dir / "attempts.json"
        path.write_text(json.dumps(document))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), self.assertRaises(SystemExit) as stop:
            cli.main(["budget-cdf", str(path), *argv])
        return stop.exception.code, out.getvalue()

    def test_a_flip_exits_1_and_says_so(self):
        code, out = self.run_cli(FLIP, "--budget", "1000")
        self.assertEqual(code, 1)
        self.assertIn("SIGN FLIP", out)
        self.assertIn("sign-flip: high: at 1,000 tokens", out)
        self.assertIn("4 tasks graded for both, 2 not complete and left out of the curve", out)

    def test_a_clean_file_exits_0_and_writes_the_receipt(self):
        receipt = self.dir / "receipt.json"
        code, out = self.run_cli(doc(rows("high", "a", [20], [10])), "--budget", "10", "--budget", "20", "--json",
                                 "--emit", str(receipt))
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["schema"], "coreglass/budget-cdf/v1")
        self.assertEqual(report, json.loads(receipt.read_text()))
        self.assertEqual([r["budget"] for r in report["settings"][0]["rows"] if r["set"] == "all-graded"], [10, 20, None])

    def test_the_command_line_replaces_the_budgets_of_the_file(self):
        document = doc(rows("high", "a", [20], [10]), budgets=[15])
        for argv, budget in ((["--json"], 15), (["--json", "--budget", "12"], 12)):
            self.assertEqual(json.loads(self.run_cli(document, *argv)[1])["settings"][0]["rows"][0]["budget"], budget)

    def test_bad_input_exits_2(self):
        # a traceback exits 1, which a script reads as a finding
        good = rows("high", "a", [10], [10])
        for document in ({"arms": ARMS}, doc(good, subsets={"hard": [["a"]]}), doc(good, budgets=[10**400])):
            self.assertEqual(self.run_cli(document)[0], 2)


if __name__ == "__main__":
    unittest.main()
