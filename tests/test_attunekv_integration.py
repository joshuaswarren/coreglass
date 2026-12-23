"""AttuneKV across schemas: against neuralsplice's xkv.attune, through `coreglass xray`, and next to a GPU profile.

fixtures/attunekv/neuralsplice-331.json holds an event with 16-bit attention and what xkv.attune (neuralsplice#331)
returned for it. xkv numbers message tokens from 0; an event names the cache rows.
"""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import attunekv as akv
from coreglass import xray

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "attunekv" / "neuralsplice-331.json").read_text())


def run_cli(*argv):
    """(exit code, stdout, stderr)"""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            cli.main([str(a) for a in argv])
        except SystemExit as exc:
            return exc.code or 0, out.getvalue(), err.getvalue()
    return 0, out.getvalue(), err.getvalue()


def small_event(attention=(0.1, 0.2, 0.3, 0.4), **extra):
    return {"schema": akv.EVENT_SCHEMA, "message_positions": [1, 2],
            "layers": [{"kv_heads": [{"values": [[1.0], [2.0], [3.0], [4.0]]}],
                        "query_heads": [{"attention": list(attention)}]}], **extra}


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def save(self, name, *docs):
        path = self.tmp / name
        path.write_text("".join(json.dumps(d) + "\n" for d in docs))
        return path

    def report(self, *paths):
        return xray.ingest(paths)


class SameAsNeuralsplice(unittest.TestCase):
    event, theirs = GOLDEN["event"], GOLDEN["neuralsplice"]

    def test_the_attention_is_16_bit(self):
        rows = [q["attention"] for layer in self.event["layers"] for q in layer["query_heads"]]
        self.assertGreater(max(abs(sum(r) - 1) for r in rows), 1e-3)  # a limit of 1e-6 refuses this event

    def test_scores(self):
        got = akv.simulate(self.event)["scores"]
        self.assertEqual([s["position"] for s in got], self.event["message_positions"])
        for s, rec, ret in zip(got, self.theirs["recompute_score"], self.theirs["retention_score"], strict=True):
            self.assertAlmostEqual(s["rec"], rec, places=12)
            self.assertAlmostEqual(s["ret"], ret, places=12)

    def test_plans(self):
        first = self.event["message_positions"][0]
        self.assertGreater(first, 0)
        for plan in self.theirs["plans"]:
            budgets = {k: plan[k] for k in ("recompute_fraction", "retention_fraction")}
            with self.subTest(**budgets):
                got = akv.simulate(self.event, **budgets)
                for key in ("recompute", "retain", "evict"):
                    self.assertEqual([i - first for i in got[key]], plan[key], key)

    def test_moved_rotary_keys(self):
        case = self.theirs["relocate"]
        for layout, name in (("half", "split_half"), ("interleaved", "interleaved")):
            got = akv.rope_remap(case["key"], 100, 100 + case["delta"], layout=layout)
            for a, b in zip(got, case["moved"][name], strict=True):
                self.assertAlmostEqual(a, b, places=12)


class XrayReadsTheDecision(Files):
    def rows(self, report):
        return {r["label"]: r for r in report["attribution"] if r["component"] == "kv"}

    def test_an_emitted_receipt(self):
        path = self.tmp / "decision.json"
        self.assertEqual(run_cli("attunekv", "--demo", 3, "--emit", path)[0], 0)
        report = self.report(path)
        rows = self.rows(report)
        self.assertEqual(report["skipped"], [])
        self.assertEqual({k: (r["value"], r["unit"]) for k, r in rows.items() if r["unit"] != "L2 norm"}, {
            "handoff: message positions to recompute": (4, "positions"),
            "handoff: message KV to keep": (2048, "B"),
            "handoff: tokens forwarded before the first output": (18, "tokens")})
        decision = akv.simulate(akv.synthetic_event(3))
        self.assertEqual(rows["handoff: output change of the eviction, mean"]["value"], decision["removal"]["output_error_mean"])
        (cover,) = report["headroom"]
        self.assertAlmostEqual(cover["value"], 100 * decision["coverage"]["probe"])
        self.assertAlmostEqual(cover["ceiling"], 100 * decision["coverage"]["oracle"])
        self.assertEqual({r["prov"] for r in [*rows.values(), cover]}, {"demo"})
        self.assertTrue(any("toy cache" in f for f in report["flags"]))

    def test_the_event_gives_the_rows_of_its_receipt(self):
        event = akv.synthetic_event(5)
        of_event, of_receipt = (self.rows(self.report(self.save("a.json", d))) for d in (event, akv.simulate(event)))
        self.assertEqual({k: r["value"] for k, r in of_event.items()}, {k: r["value"] for k, r in of_receipt.items()})

    def test_what_the_event_does_not_hold_has_no_row(self):
        report = self.report(self.save("a.json", small_event()))
        self.assertEqual(len(self.rows(report)), 3)
        self.assertFalse(any("tokens" in label for label in self.rows(report)))
        self.assertEqual((report["headroom"], report["flags"]), ([], []))
        self.assertEqual({r["prov"] for r in report["attribution"]}, {"modeled"})

    def test_messages_without_later_attention_have_no_coverage(self):
        report = self.report(self.save("a.json", small_event(later_attention=[1, 0, 0, 0])))
        self.assertEqual((report["headroom"], report["flags"], report["skipped"]), ([], [], []))

    def test_a_finding_is_a_flag(self):
        report = self.report(self.save("a.json", small_event(later_attention=[0, 1, 0, 0])))  # the probe picks row 2
        self.assertTrue(any(akv.RULE_PROBE_BELOW_RANDOM in f for f in report["flags"]))

    def test_a_damaged_receipt_is_skipped_with_a_reason(self):
        for doc in ({"schema": akv.SCHEMA}, {"schema": akv.EVENT_SCHEMA, "layers": []}):
            (skipped,) = self.report(self.save("a.json", doc))["skipped"]
            self.assertIn("parser failed", skipped["error"])

    def test_another_budget_is_a_change_and_not_a_regression(self):
        event = akv.synthetic_event(3)
        a, b = (self.save(f"{rho}.json", akv.simulate(event, retention_fraction=rho)) for rho in (0.25, 1.0))
        for before, after in ((a, b), (b, a)):
            d = xray.diff(self.report(before), self.report(after))
            self.assertTrue(d["deltas"])
            self.assertEqual({r["direction"] for r in d["deltas"]}, {"changed"})
            self.assertIsNone(xray.diff_gate(d))


class NextToAGpuProfile(Files):
    """One report from an AttuneKV decision and an omarchy-mlx GPU profile of a 63-row matmul, 2560 in and 9728 out."""

    def profile(self, name, ns):
        kernel = "QmmPrefillCoopmatBF16Xbf16FullN"
        sizes = (323584, 12582912, 778240, 778240, 1310720)
        return self.save(name, {"k": "meta", "device": "AMD Radeon RX 9070 (RADV GFX1201)", "period_ns": 1.0, "valid_bits": 64},
                         {"k": "kn", "names": [kernel]},
                         {"k": "d", "s": 1, "e": 0, "n": 63 * 9728, "gx": 304, "gy": 2, "gz": 1, "t0": 1000, "t1": 1000 + ns,
                          "b": [[i, 0, size] for i, size in enumerate(sizes)]})

    def both(self, name, ns, retention):
        decision = akv.simulate(akv.synthetic_event(3), retention_fraction=retention)
        return self.report(self.save(f"{name}.json", decision), self.profile(f"{name}.ndjson", ns))

    def test_each_keeps_its_rows_and_tool(self):
        report = self.both("a", 1_000_000, 0.5)
        self.assertEqual(report["skipped"], [])
        tools = {r["component"]: r["tool_name"] for r in report["attribution"]}
        self.assertEqual((tools["kv"], tools["gpu"]), ("coreglass", "omarchy-mlx"))

    def test_only_the_slower_kernel_trips_the_gate(self):
        d = xray.diff(self.both("a", 1_000_000, 0.25), self.both("b", 1_500_000, 1.0))
        regressed = [r for r in d["deltas"] if r["direction"] == "regression"]
        self.assertTrue(regressed)
        self.assertEqual({r["component"] for r in regressed}, {"gpu"})
        self.assertEqual(xray.diff_gate(d)[1]["component"], "gpu")
        self.assertIsNone(xray.diff_gate(xray.diff(self.both("a", 1_000_000, 0.25), self.both("b", 1_000_000, 1.0))))

    @unittest.skipUnless(importlib.util.find_spec("coreglass.matmul_rate"), "needs the matmul rates of #154")
    def test_the_matmul_rate_stands_beside_the_decision(self):
        report = self.both("a", 1_000_000, 0.5)
        (rate,) = [r for r in report["attribution"] if r["unit"] == "GFLOP/s"]
        self.assertAlmostEqual(rate["value"], 2 * 63 * 2560 * 9728 / 1_000_000, delta=0.5)
        d = xray.diff(report, self.both("b", 1_500_000, 1.0))
        self.assertEqual([r["direction"] for r in d["deltas"] if r["unit"] == "GFLOP/s"], ["regression"])
        self.assertNotIn("GFLOP/s", d["value_totals"])
        self.assertIn("B", d["value_totals"])


class XrayReadsAMeasuredHandoff(Files):
    """The JSON lines of neuralsplice's tools/attune_hf.py."""

    @staticmethod
    def line(arm, case=1, kl=0.0, layout="question_last", same=True, gold=True, top1=1.0):
        return {"case": case, "layout": layout, "message": 100, "arm": arm, "kl": kl, "top1": top1, "gold": gold, "same": same}

    def test_one_row_for_each_arm(self):
        report = self.report(self.save("run.jsonl", *(self.line("full_prefill", c, gold=c == 1) for c in (1, 2, 3)),
                                       self.line("default", 1, 0.01, top1=0.85), self.line("default", 2, 0.03, same=False),
                                       self.line("default", 3, 0.02, gold=False),
                                       *(self.line("random_recompute", c, 0.05) for c in (1, 2, 3))))
        rows = {r["label"]: r for r in report["attribution"]}
        self.assertEqual(sorted(rows), ["handoff question_last, default: KL to a full prefill",
                                        "handoff question_last, random_recompute: KL to a full prefill"])
        row = rows["handoff question_last, default: KL to a full prefill"]
        self.assertAlmostEqual(row["value"], 0.02)
        self.assertEqual((row["unit"], row["prov"], row["tool_name"]), ("nats", "measured", "neuralsplice"))
        self.assertIn("mean of 3 cases; top-1 95.0%, 1 replies changed, 2 right (1 after a full prefill)", row["note"])
        self.assertEqual(report["flags"], [])

    def test_a_case_that_ran_twice_counts_once_with_its_last_line(self):
        arms, _ = akv.handoff_arms([self.line("reuse", 1, 9.0), self.line("reuse", 2, 0.2), self.line("reuse", 1, 0.4)])
        self.assertEqual(arms[0]["cases"], 2)
        self.assertAlmostEqual(arms[0]["kl"], 0.3)

    def test_an_arm_that_a_random_choice_matches(self):
        def findings(*lines):
            return akv.handoff_arms(lines)[1]

        for arm, control in akv.HANDOFF_CONTROLS.items():
            self.assertEqual(findings(self.line(arm, kl=0.1), self.line(control, kl=0.2)), [])
            for kl in (0.2, 0.3):
                (found,) = findings(self.line(arm, kl=kl), self.line(control, kl=0.2))
                self.assertIn("random choice", found)
        # case 2 has no control, so its large KL does not count; another layout is another comparison
        self.assertEqual(findings(self.line("default", 1, 0.1), self.line("default", 2, 9.0), self.line("random_recompute", 1, 0.2)), [])
        self.assertEqual(findings(self.line("default", kl=0.3), self.line("random_recompute", kl=0.2, layout="question_first")), [])

    def test_a_wrong_splice(self):
        self.assertEqual(akv.handoff_arms([self.line("recompute_all", kl=9e-12)])[1], [])
        (found,) = akv.handoff_arms([self.line("recompute_all", 1), self.line("recompute_all", 2, 0.004)])[1]
        self.assertIn("the splice is wrong", found)

    def test_missing_cases_and_a_torn_line(self):
        path = self.save("run.jsonl", self.line("full_prefill", 1), self.line("full_prefill", 2), self.line("reuse", 1, 0.1))
        path.write_text(path.read_text() + '{"case": 2, "layout": "quest')
        flags = " ".join(self.report(path)["flags"])
        self.assertIn("question_last, reuse: 1 of 2 cases are missing", flags)
        self.assertIn("1 unreadable lines skipped", flags)

    def test_values_that_are_no_measurement(self):
        for bad in ({"kl": None}, {"kl": True}, {"kl": float("nan")}, {"top1": "1"}, {"gold": 1}, {"same": None}):
            report = self.report(self.save("run.jsonl", self.line("reuse"), {**self.line("reuse", 2), **bad}))
            self.assertIn("line 2", report["skipped"][0]["error"], bad)


class EventEdges(Files):
    def test_the_sweep_follows_the_score(self):
        code, out, _ = run_cli("attunekv", "--demo", 3, "--score", "attention", "--sweep", "--json")
        report = json.loads(out)
        (row,) = [r for r in report["sweep"] if (r["recompute_fraction"], r["retention_fraction"]) == (0.1, 0.5)]
        self.assertEqual(code, 0)
        self.assertEqual(row["output_error_mean"], report["removal"]["output_error_mean"])
        by_removal = json.loads(run_cli("attunekv", "--demo", 3, "--sweep", "--json")[1])["sweep"]
        self.assertNotEqual(report["sweep"], by_removal)

    def test_the_sweep_follows_the_score_of_the_event(self):
        event = {**akv.synthetic_event(3), "retention_score": "attention"}
        self.assertEqual(akv.inspect(self.save("e.json", event), with_sweep=True)["sweep"],
                         akv.inspect(demo=3, with_sweep=True, retention_score="attention")["sweep"])

    def test_a_measured_row_may_miss_1_by_a_hundredth(self):
        akv.simulate(small_event((0.1, 0.2, 0.3, 0.409)))
        akv.simulate(small_event((0.1, 0.2, 0.3, 0.391)))
        for last in (0.411, 0.389):
            with self.assertRaisesRegex(akv.AttuneError, "sums to"):
                akv.simulate(small_event((0.1, 0.2, 0.3, last)))
        with self.assertRaisesRegex(akv.AttuneError, "sums to"):  # a distribution over tokens keeps its strict limit
            akv.jsd2([0.5, 0.501], [0.5, 0.5])

    def test_null_is_absent(self):
        absent, null = akv.simulate(small_event()), akv.simulate(small_event(tokens=None, later_attention=None, model=None))
        self.assertEqual(absent, null)

    def test_an_integer_beyond_a_float(self):
        event = small_event()
        event["layers"][0]["kv_heads"][0]["values"][0] = [10 ** 400]
        with self.assertRaisesRegex(akv.AttuneError, r"values\[0\]\[0\] must be finite") as caught:
            akv.simulate(event)
        self.assertLess(len(str(caught.exception)), 200)

    def test_keys_and_values_of_different_width(self):
        event = small_event()
        event["layers"][0]["kv_heads"][0]["keys"] = [[1.0, 0.0, 0.0]] * 4
        self.assertEqual(akv.simulate(event)["payload"]["bytes_per_position"], (3 + 1) * 2)
        self.assertEqual(akv.simulate(small_event())["payload"]["bytes_per_position"], (1 + 1) * 2)

    def test_json_lines_name_the_command_that_reads_them(self):
        path = self.save("run.jsonl", XrayReadsAMeasuredHandoff.line("reuse"), XrayReadsAMeasuredHandoff.line("reuse", 2))
        code, _, err = run_cli("attunekv", path)
        self.assertEqual(code, 2)
        self.assertIn("coreglass xray", err)


if __name__ == "__main__":
    unittest.main()
