"""A/B logs of omarchy-mlx's decode_steady.py. The logs are written as the script and its runners print them."""
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import token_ab, xray

TABLE = "prompt | arm | median ms/token | B/A | tokens match arm A"


def process(number, arm, chat, *, load=1.5, die=78.0, extra=(), head=None):
    """One process of a run log: its arm has a name in the `==` line and is arm A in the table."""
    return "\n".join([head or f"== decode {number} arm {arm} load {load} 1.20 0.90; cool: waited 0 s; before: soc_die {die} C, max sensor {die} C",
                      "after: soc_die 90.1 C, max sensor 90.1 C", f"chat | A | {chat:.3f} | 1.0000 | True", *extra, "decode exit 0"])


def run_log(*runs):
    return "\n".join(process(i + 1, *r[:2], **(r[2] if len(r) > 2 else {})) for i, r in enumerate(runs)) + "\n== done load 1.0 1.0 1.0\n"


def record(text):
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "ab.log"
        p.write_text(text)
        return xray.parse(str(p))


def values(rec, unit):
    return {a["label"]: a["value"] for a in rec["attribution"] if a["unit"] == unit}


class DecodeAB(unittest.TestCase):
    def test_a_quiet_run_log_has_a_ratio_and_no_flag(self):
        rec = record(run_log(("f", 17.8), ("o", 18.1), ("o", 18.08), ("f", 17.82)))
        self.assertEqual((rec["tool"], rec["kind"], rec["flags"], rec["meta"]["runs"]), ("omarchy-mlx", "decode-ab", [], 4))
        self.assertEqual(values(rec, "ms/token"), {"decode chat, arm f": 17.81, "decode chat, arm o": 18.09})
        (row,) = rec["compile"]
        self.assertEqual((row["label"], row["value"]), ("decode chat, arm o / arm f", round(18.09 / 17.81, 4)))
        self.assertIn(f"{18.08 / 17.8:.4f} by the fastest runs; arm o is faster in 0 of 4 pairs", row["note"])

    def test_slowed_runs_take_the_winner_away(self):
        """The numbers of a real log: other work slowed two runs of arm f, which wins on a quiet host."""
        rec = record(run_log(("o", 18.063), ("f", 17.842), ("f", 17.881), ("o", 18.593), ("o", 18.060), ("f", 18.35),
                             ("f", 21.379, {"load": 8.42, "die": 110.9}), ("o", 18.015)))
        slowed = [f for f in rec["flags"] if "slowed:" in f]
        self.assertEqual(len(slowed), 3)
        self.assertIn("decode 7, arm f: slowed: chat took 21.379 ms per token, 19.8% over the fastest of its arm "
                      "(at the start: load 8.42, chip at 110.9 C)", slowed)
        self.assertTrue(any("no winner between arm o and arm f for chat" in f for f in rec["flags"]))

    def test_the_slowed_run_can_be_of_either_arm(self):
        for arms in ("fo", "of"):  # the first arm of the log is the base
            rec = record(run_log(*((arm, {"f": 18.0, "o": 18.1}[arm]) for arm in arms), ("f", 21.0), ("o", 18.1)))
            with self.subTest(first=arms[0]):
                self.assertEqual([("slowed:" in f, "no winner" in f) for f in rec["flags"]], [(True, False), (False, True)])

    def test_a_slowed_process_is_named_once_by_its_worst_prompt(self):
        rows = lambda code, eng: {"extra": (f"code | A | {code:.3f} | 1.0000 | True", f"eng | A | {eng:.3f} | 1.0000 | True")}
        rec = record(run_log(("f", 18.0, rows(18.0, 18.0)), ("f", 18.9, rows(21.6, 19.8))))
        self.assertEqual(len(rec["flags"]), 1)
        self.assertIn("decode 2, arm f: slowed: code took 21.6 ms per token, 20.0% over", rec["flags"][0])

    def test_equal_times_are_not_faster_and_a_time_of_0_has_no_ratio(self):
        self.assertIn("faster in 0 of 1 pairs", record(run_log(("f", 18.0), ("o", 18.0)))["compile"][0]["note"])
        self.assertEqual(record(run_log(("f", 0.0), ("o", 18.0), ("f", 18.0)))["compile"], [])

    def test_a_trace_without_times_is_read(self):
        rec = record("trace arm A: 1014.0 dispatches, 1.00 submissions per decode token\n")
        self.assertEqual((values(rec, "dispatches/token"), rec["flags"]), ({"decode, arm A": 1014.0}, []))

    def test_a_process_that_runs_two_arms_keeps_their_letters(self):
        rec = record(process(1, "x", 20.0, extra=("chat | B | 19.000 | 0.9500 | True",)))
        self.assertEqual(values(rec, "ms/token"), {"decode chat, arm A": 20.0, "decode chat, arm B": 19.0})

    def test_a_slowed_run_that_changes_no_winner_is_only_named(self):
        rec = record(run_log(("f", 15.0), ("o", 18.0), ("o", 18.0), ("f", 15.5)))
        self.assertEqual([("slowed:" in f, "no winner" in f) for f in rec["flags"]], [(True, False)])

    def test_a_tie_on_a_quiet_host_is_no_finding(self):
        """The fastest runs and the medians name different winners, by 0.1%. That is noise and no run was slowed."""
        rec = record(run_log(("f", 18.00), ("o", 18.01), ("o", 18.02), ("f", 18.04), ("f", 18.05), ("o", 18.03)))
        self.assertEqual(rec["flags"], [])

    def test_the_mean_alone_can_hide_the_winner(self):
        gap, = token_ab.gaps(*token_ab.arms(token_ab.parse(run_log(
            ("f", 18.0), ("o", 18.1), ("o", 18.1), ("f", 18.0), ("f", 21.4), ("o", 18.1))))["decode"].values())
        self.assertGreater(gap.median, 1)
        self.assertGreater(gap.fastest, 1)
        self.assertTrue(gap.unsettled)

    def test_one_process_with_two_arms_compares_its_rounds(self):
        rounds = [json.dumps({"round": r, "arm": a, "prompt": "chat", "ms_per_token": ms, "digest": "5b7c"})
                  for r, a, ms in ((1, "A", 20.0), (1, "B", 19.0), (2, "B", 19.1), (2, "A", 20.1), (3, "A", 23.0), (3, "B", 19.05))]
        rec = record("\n".join([json.dumps({"mlx": "0.32", "arms": {"A": {}, "B": {"X": "1"}}, "rounds": 3}), *rounds, TABLE,
                                "chat | A | 20.100 | 1.0000 | True", "chat | B | 19.050 | 0.9478 | False",
                                "trace arm A: 1142.0 dispatches, 3.00 submissions per decode token", "  kernel 819: 40.00 per token",
                                "trace arm B: 1020.5 dispatches per decode token"]))
        self.assertEqual(values(rec, "ms/token"), {"decode chat, arm A": 20.1, "decode chat, arm B": 19.05})
        self.assertIn("median of 3 rounds, 20 to 23", rec["attribution"][0]["note"])
        self.assertEqual(rec["compile"][0]["value"], round(19.05 / 20.1, 4))
        self.assertIn("arm B is faster in 9 of 9 pairs", rec["compile"][0]["note"])
        self.assertEqual(values(rec, "dispatches/token"), {"decode, arm A": 1142.0, "decode, arm B": 1020.5})
        self.assertEqual(values(rec, "submissions/token"), {"decode, arm A": 3.0})
        self.assertEqual(len(rec["flags"]), 2)
        self.assertIn("chat took 23 ms per token, 15.0% over the fastest of its arm", rec["flags"][0])
        self.assertNotIn("at the start", rec["flags"][0])
        self.assertIn("decode, arm B: other tokens than arm A for chat", rec["flags"][1])

    def test_the_names_that_the_runners_give_an_arm(self):
        for label, want in (("decode 3 arm f", ("decode", "f", "3")), ("decode 12 venv-pm", ("decode", "venv-pm", "12")),
                            ("decode org/Model-2-4bit 1 venv-x", ("decode org/Model-2-4bit", "venv-x", "1")),
                            ("decode q 2 arm L (ENV_A=0 ENV_B=1)", ("decode q", "L", "2")), ("leg 1 arm A (base)", ("leg", "A", "1")),
                            ("arm e", ("decode", "e", None)),
                            ("mtp_rounds (base)", ("mtp_rounds (base)", None, None)), ("decode icd /x/a.json", ("decode icd /x/a.json", None, None))):
            with self.subTest(label=label):
                run, = token_ab.parse(process(0, "", 18.0, head=f"== {label} load 1.0 1.0 1.0"))
                self.assertEqual((run.group, run.arm, run.number), want)

    def test_two_models_are_not_compared_with_each_other(self):
        heads = [f"== decode org/{m} {i} venv-{v} load 1.0 1.0 1.0" for i, (m, v) in enumerate((("M1", "a"), ("M1", "b"), ("M2", "a"), ("M2", "b")))]
        rec = record("\n".join(process(0, "", ms, head=h) for ms, h in zip((10.0, 11.0, 30.0, 27.0), heads)))
        self.assertEqual({c["label"]: c["value"] for c in rec["compile"]},
                         {"decode org/M1 chat, arm venv-b / arm venv-a": 1.1, "decode org/M2 chat, arm venv-b / arm venv-a": 0.9})

    def test_tables_that_follow_each_other_are_separate_processes(self):
        table = [TABLE, "chat | A | 20.0 | 1.0 | True", "chat | B | 19.0 | 0.95 | True"]
        rec = record("\n".join(["== decode load 1.0 1.0 1.0", *table, *(t.replace("20.0", "20.2") for t in table)]))
        self.assertEqual((rec["meta"]["runs"], values(rec, "ms/token")["decode chat, arm A"]), (2, 20.1))

    def test_a_failed_process_and_a_text_without_a_table(self):
        rec = record(process(2, "f", 18.0).replace("decode exit 0", "decode exit 124"))
        self.assertEqual(rec["flags"], ["decode 2, arm f: the process ended with exit 124"])
        for text in ("", "== decode 1 arm f load 1.0 1.0 1.0\ndecode exit 0\n", "a | b | c\n", "chat | A | fast | 1.0 | True\n", '{"round": 1}\n'):
            with self.subTest(text=text):
                self.assertIsNone(token_ab.parse(text))

    def test_a_round_line_that_was_cut_is_left_out(self):
        text = "\n".join(['{"round": 1, "arm": "A", "prompt": "chat", "ms_per_tok', '{"round": 2, "arm": "A"}',
                          '{"round": 3, "arm": "A", "prompt": "chat", "ms_per_token": null}', TABLE, "chat | A | 20.0 | 1.0 | True"])
        self.assertEqual(values(record(text), "ms/token"), {"decode chat, arm A": 20.0})

    def test_a_round_whose_time_is_not_a_measurement_is_left_out(self):
        """NaN, Infinity, a bool and a whole number past the float range are
        not ms-per-token measurements: they are left out like a truncated
        line, never counted in the median, the pairs or the crash."""
        rounds = [json.dumps({"round": r, "arm": a, "prompt": "chat", "ms_per_token": ms})
                  for r, a, ms in ((1, "A", 20.0), (1, "B", 19.0), (2, "B", 19.1), (2, "A", 20.1), (3, "A", 23.0), (3, "B", 19.05))]
        for bad in ('{"round": 9, "arm": "A", "prompt": "chat", "ms_per_token": NaN}',
                    '{"round": 9, "arm": "A", "prompt": "chat", "ms_per_token": Infinity}',
                    '{"round": 9, "arm": "A", "prompt": "chat", "ms_per_token": true}',
                    '{"round": 9, "arm": "A", "prompt": "chat", "ms_per_token": ' + "1" * 400 + '}'):
            with self.subTest(bad=bad[:80]):
                rec = record("\n".join([*rounds, bad, TABLE,
                                        "chat | A | 20.100 | 1.0000 | True", "chat | B | 19.050 | 0.9478 | False",
                                        "trace arm A: 1142.0 dispatches per decode token",
                                        "trace arm B: 1020.5 dispatches per decode token"]))
                self.assertIn("median of 3 rounds, 20 to 23", rec["attribution"][0]["note"])
                self.assertEqual(rec["compile"][0]["value"], round(19.05 / 20.1, 4))
                self.assertIn("arm B is faster in 9 of 9 pairs", rec["compile"][0]["note"])


    def test_a_non_finite_round_cannot_steal_the_comparison(self):
        """A round line is trusted as a float: "nan" used to poison the medians and 1e999 became inf, which made
        every ratio 0 and the other arm won on corrupt evidence. Non-finite rounds are left out like cut ones."""
        lines = [json.dumps({"round": r, "arm": a, "prompt": "chat", "ms_per_token": ms})
                 for r, a, ms in ((1, "A", "nan"), (1, "A", 20.0), (2, "A", 20.1),
                                  (1, "B", 1e999), (2, "B", 19.0), (3, "B", 19.1))]
        text = "\n".join([*lines, TABLE, "chat | A | 20.050 | 1.0 | True", "chat | B | 19.050 | 0.95 | True"])
        runs = token_ab.parse(text)
        (gap,) = token_ab.gaps(*token_ab.arms(runs)["decode"].values())
        self.assertAlmostEqual(gap.median, 19.05 / 20.05)
        self.assertFalse(gap.unsettled)

    def test_a_whole_number_past_the_float_range_in_a_json_line_reads_as_absent(self):
        """json.loads keeps a 400-digit whole number as an int, and float() of it raises
        OverflowError — not ValueError — which used to escape _finite as a traceback."""
        huge = 10 ** 400
        lines = [json.dumps({"round": 1, "arm": "A", "prompt": "chat", "ms_per_token": huge}),
                 TABLE, "chat | A | 20.0 | 1.0 | True", "chat | B | 19.0 | 0.95 | True"]
        run, = token_ab.parse("\n".join(lines))
        self.assertEqual(run.ms[("A", "chat")], 20.0)
        self.assertEqual(run.ms[("B", "chat")], 19.0)
        self.assertEqual(run.rounds, {})

    def test_a_non_finite_table_median_is_not_a_run_time(self):
        """A 400-digit median is past the float range; it used to be inf and win or lose the arm's comparison."""
        huge = "9" * 400
        text = "\n".join([TABLE, f"chat | A | {huge} | 1.0 | True", "chat | A | 20.0 | 1.0 | True",
                           "chat | B | 19.0 | 0.95 | True"])
        run, = token_ab.parse(text)
        self.assertEqual(run.ms[("A", "chat")], 20.0)
        self.assertEqual(run.ms[("B", "chat")], 19.0)

    def test_non_finite_load_die_and_trace_numbers_read_as_absent(self):
        text = ("== decode 1 arm f load " + "9" * 400 + " 1.0; before: soc_die " + "9" * 400 + " C\n"
                "chat | A | 20.0 | 1.0 | True\n"
                "trace arm A: " + "9" * 400 + " dispatches per decode token\n"
                "trace arm B: 1020.5 dispatches, " + "9" * 400 + " submissions per decode token\n")
        run, = token_ab.parse(text)
        self.assertIsNone(run.load)
        self.assertIsNone(run.die)
        self.assertEqual(run.trace, {"B": (1020.5, None)})


if __name__ == "__main__":
    unittest.main()
