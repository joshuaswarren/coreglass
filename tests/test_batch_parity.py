"""batch-parity: solo against mixed batch, and a toy engine whose fault both Workbook #332 gates must name."""

import hashlib
import io
import json
import math
import random
import struct
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import __main__ as cli
from coreglass import batch_parity as bp
from coreglass import requant_audit as ra


def solo(name, tokens, logprobs=None, **extra):
    return {"id": name, "tokens": list(tokens), **({} if logprobs is None else {"logprobs": list(logprobs)}), **extra}


def receipt(solos, *batches, **extra):
    return {"schema": bp.SCHEMA, "engine": "toy", "solo": solos,
            "batches": [{"id": f"b{i}", "streams": streams} for i, streams in enumerate(batches)], **extra}


def kinds(report):
    return [f["kind"] for f in report["findings"]]


A, B, C = range(100, 112), range(200, 206), range(300, 304)
SOLOS = [solo("a", A, [-1.0] * 12), solo("b", B, [-2.0] * 6), solo("c", C, [-3.0] * 4)]


def mixed(**changes):
    """a decodes steps 0-11, c joins at 2 and leaves after 5, b joins at 4 and leaves after 9."""
    rows = {"a": {"id": "a", "start": 0, "tokens": list(A), "logprobs": [-1.0] * 12},
            "b": {"id": "b", "start": 4, "tokens": list(B), "logprobs": [-2.0] * 6},
            "c": {"id": "c", "start": 2, "tokens": list(C), "logprobs": [-3.0] * 4}}
    for name, change in changes.items():
        rows[name].update(change)
    return list(rows.values())


class Places(unittest.TestCase):
    def test_each_token_is_at_a_boundary_steady_or_alone(self):
        spans = {"a": (0, 11), "b": (4, 9), "c": (2, 5)}
        places = bp.place("a", list(range(12)), spans)
        self.assertEqual([p[0] for p in places], ["alone", "alone", "boundary", "steady", "boundary", "steady",
                                                  "boundary", "steady", "steady", "steady", "boundary", "alone",
                                                  "alone"])
        self.assertEqual([(i, p[1], p[2]) for i, p in enumerate(places) if p[0] == "boundary"],
                         [(2, ["c"], []), (4, ["b"], []), (6, [], ["c"]), (10, [], ["b"])])
        self.assertEqual(bp.place("b", list(range(4, 10)), spans)[0], ("boundary", ["a", "c"], [], 2))
        together = {"a": (0, 3), "b": (0, 3)}
        # the last entry is the step after the stream's last token: there b is gone
        self.assertEqual([p[0] for p in bp.place("a", [0, 1, 2, 3], together)], ["steady"] * 4 + ["boundary"])

    def test_a_prompt_prefilled_among_decoders_is_a_join_when_its_prefill_starts(self):
        doc = receipt(SOLOS[:2], [{"id": "a", "start": 0, "tokens": list(A)},
                                  {"id": "b", "joined": 3, "start": 8, "tokens": list(B)[:3], "solo": "b"}])
        doc["solo"][1] = solo("b", list(B)[:3])
        report = bp.check(doc)
        self.assertEqual(report["batches"][0]["streams"][0]["crossings"]["join"], 1)
        self.assertEqual(report["crossings"]["from_alone"], 1)
        doc["batches"][0]["streams"][0]["tokens"][3] = -1
        self.assertIn("token 3 differs (solo 103, batch -1), at step 3, as b joined",
                      bp.check(doc)["findings"][0]["detail"])

    def test_steps_place_a_stream_that_makes_several_tokens_in_one_step(self):
        doc = receipt(SOLOS[:2], [{"id": "a", "steps": [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], "tokens": list(A)},
                                  {"id": "b", "steps": [2, 3, 4, 5, 6, 7], "tokens": list(B)}])
        report = bp.check(doc)
        self.assertEqual(report["batches"][0]["streams"][0]["crossings"]["join"], 1)
        self.assertEqual(report["batches"][0]["streams"][1]["crossings"], {"join": 0, "leave": 1, "entry": 1,
                                                                          "from_alone": 0, "to_alone": 1})


class Gate(unittest.TestCase):
    def test_a_mixed_batch_that_matches_passes(self):
        report = bp.check(receipt(SOLOS, mixed()))
        self.assertTrue(report["ok"])
        self.assertEqual((report["streams"], report["exact"], report["batch_sizes"]), (3, 3, [1, 2, 3]))
        self.assertEqual(report["crossings"], {"join": 3, "leave": 3, "entry": 2, "from_alone": 1, "to_alone": 1})
        self.assertEqual(report["drift"]["boundary"], {"tokens": 8, "max_abs": 0.0})
        text = bp.describe(report)
        self.assertIn("toy: 3 of 3 batched streams match their solo run", text)
        self.assertIn("across 3 joins and 3 leaves, in batches of 1, 2, 3; 2 entered a running batch", text)
        self.assertIn("not gated: no tolerance given", text)
        self.assertIn("no second solo run", text)

    def test_a_batch_that_never_changes_proves_nothing_about_boundaries(self):
        together = [{"id": "a", "start": 0, "tokens": list(A)}, {"id": "b", "start": 0, "tokens": list(B) * 2,
                                                                 "solo": "b2"}]
        report = bp.check(receipt([SOLOS[0], solo("b2", list(B) * 2)], together))
        self.assertEqual((report["exact"], kinds(report)), (2, ["no-join", "no-leave"]))
        together[0]["tokens"][5] = -7
        self.assertIn("token 5 differs (solo 105, batch -7), at step 5, in a batch whose members had not changed "
                      "since it started", bp.check(receipt([SOLOS[0], solo("b2", list(B) * 2)], together)
                                                   )["findings"][0]["detail"])
        staggered = [{"id": "a", "start": 0, "tokens": list(A)}, {"id": "b", "start": 6, "tokens": list(B)}]
        self.assertEqual(kinds(bp.check(receipt(SOLOS[:2], staggered))), ["no-leave"])

    def test_a_token_that_differs_is_placed(self):
        for stream, index, where in (
                ("a", 4, "at step 4, as b joined"),
                ("a", 6, "at step 6, as c left"),
                ("a", 8, "at step 8, 2 tokens after the batch last changed, at step 6"),
                ("a", 1, "at step 1, with no other stream in the batch: the two runs differ without batching"),
                ("a", 11, "at step 11, with no other stream in the batch"),
                ("b", 0, "at step 4, as it entered a running batch (a, c)"),
                ("c", 1, "at step 3, 1 token after the batch last changed, at step 2")):
            with self.subTest(stream=stream, index=index):
                tokens = list({"a": A, "b": B, "c": C}[stream])
                tokens[index] = -7
                report = bp.check(receipt(SOLOS, mixed(**{stream: {"tokens": tokens}})))
                self.assertEqual(kinds(report), ["token-mismatch"])
                self.assertIn(f"b0/{stream}: token {index} differs", report["findings"][0]["detail"])
                self.assertIn(where, report["findings"][0]["detail"])
                self.assertEqual(report["exact"], 2)

    def test_a_stream_that_stops_early_is_placed_at_the_step_after_its_last_token(self):
        report = bp.check(receipt(SOLOS, mixed(a={"tokens": list(A)[:10], "logprobs": [-1.0] * 10})))
        self.assertEqual(kinds(report), ["length-mismatch"])
        self.assertIn("b0/a: 10 tokens in the batch and 12 alone, the same up to there, at step 10, as b left",
                      report["findings"][0]["detail"])

    def test_logprobs_are_reported_by_place_and_gated_only_with_a_tolerance(self):
        moved = [-1.0] * 4 + [-1.02] + [-1.0005] * 7  # 0.02 nats as b joins, 0.0005 after
        doc = receipt(SOLOS, mixed(a={"logprobs": moved}))
        report = bp.check(doc)
        self.assertTrue(report["ok"])
        self.assertAlmostEqual(report["drift"]["boundary"]["max_abs"], 0.02)
        self.assertAlmostEqual(report["drift"]["steady"]["max_abs"], 0.0005)
        self.assertEqual(report["drift"]["alone"]["tokens"], 3)
        gated = bp.check(doc, tol=0.001)
        self.assertEqual(kinds(gated), ["logprob-mismatch"])
        self.assertIn("logprob of token 4 moves by 0.02 nats, at step 4, as b joined", gated["findings"][0]["detail"])
        self.assertAlmostEqual(gated["drift"]["steady"]["max_abs"], 0.0005)  # later tokens still count: same context
        self.assertEqual(kinds(bp.check({**doc, "tolerance_nats": 0.001})), ["logprob-mismatch"])
        self.assertTrue(bp.check({**doc, "tolerance_nats": 0.001}, tol=0.05)["ok"])

    def test_a_logprob_that_is_not_finite_is_a_finding_under_any_tolerance(self):
        doc = receipt(SOLOS, mixed(c={"logprobs": [-3.0, float("nan"), -3.0, -3.0]}))
        report = bp.check(doc, tol=100.0)
        self.assertEqual(kinds(report), ["logprob-mismatch"])
        self.assertIn("the logprob of token 1 is not a finite number", report["findings"][0]["detail"])
        json.dumps(report, allow_nan=False)

    def test_without_logprobs_the_report_says_so(self):
        bare = [{k: v for k, v in row.items() if k != "logprobs"} for row in mixed()]
        report = bp.check(receipt(SOLOS, bare))
        self.assertTrue(report["ok"])
        self.assertEqual(report["drift"]["boundary"], {"tokens": 0, "max_abs": None})
        self.assertIn("logprobs not captured: token ids only", bp.describe(report))

    def test_two_solo_runs_that_differ_are_the_finding(self):
        solos = [solo("a", A, [-1.0] * 12, again={"tokens": [*list(A)[:5], -1, *list(A)[6:]]}), *SOLOS[1:]]
        report = bp.check(receipt(solos, mixed()))
        self.assertEqual(kinds(report), ["solo-unstable"])
        self.assertIn("two solo runs differ at token 5 (token)", report["findings"][0]["detail"])
        solos[0]["again"] = {"tokens": list(A), "logprobs": [-1.0] * 12}
        steady = bp.check(receipt(solos, mixed()))
        self.assertTrue(steady["ok"])
        self.assertNotIn("no second solo run", bp.describe(steady))

    def test_mixed_sampling_modes_are_named(self):
        report = bp.check(receipt(SOLOS, mixed(a={"mode": "greedy"}, b={"mode": "card"})))
        self.assertIn("sampling modes mixed in one batch: b0 (card, greedy)", bp.describe(report))


class Cli(unittest.TestCase):
    def run_cli(self, doc, *argv):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            path.write_text(doc if isinstance(doc, str) else json.dumps(doc))
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                try:
                    cli.main(["batch-parity", str(path), *argv])
                    code = 0
                except SystemExit as exc:
                    code = exc.code or 0
        return code, out.getvalue() + err.getvalue()

    def test_exit_codes(self):
        good = receipt(SOLOS, mixed())
        self.assertEqual(self.run_cli(good)[0], 0)
        report = json.loads(self.run_cli(good, "--json")[1])
        self.assertEqual((report["schema"], report["prov"]), (bp.REPORT_SCHEMA, "measured"))
        moved = receipt(SOLOS, mixed(a={"logprobs": [-1.0] * 4 + [-1.5] * 8}))
        self.assertEqual(self.run_cli(moved)[0], 0)
        self.assertEqual(self.run_cli(moved, "--tol-nats", "0.01")[0], 1)

    def test_bad_receipts_exit_2(self):
        rows = mixed()
        for doc, message in (
                ("{", "Expecting"),
                ({"schema": "x", "engine": "e", "solo": [], "batches": []}, "schema must be"),
                (receipt(SOLOS[:2], mixed()), "no solo run 'c'"),
                (receipt(SOLOS, mixed(a={"steps": list(range(12))})), "give start, or steps"),
                (receipt(SOLOS, mixed(a={"start": -1})), "expected a whole start of 0 or more"),
                (receipt(SOLOS, mixed(b={"joined": 5})), "from 0 to the stream's first token"),
                (receipt(SOLOS, mixed(a={"logprobs": [-1.0]})), "one number for each token"),
                (receipt(SOLOS, mixed(a={"tokens": []})), "non-empty list of token ids"),
                (receipt(SOLOS, [rows[0], rows[0]]), "ids must be unique"),
                (receipt(SOLOS, mixed(), tolerance_nats=-1), "expected 0 or more")):
            code, out = self.run_cli(doc)
            self.assertEqual(code, 2, out)
            self.assertIn(message, out)


PAGE, WIDTH, VOCAB = 4, 32, 16  # rows in a KV page, values in a row, tokens to choose from


def to_codes(values, bits):
    top = (1 << (bits - 1)) - 1
    scale = (max(abs(v) for v in values) or 1.0) / top
    return [int(math.copysign(math.floor(abs(v) / scale + 0.5), v)) for v in values], scale


class ToyEngine:
    """A batched decoder that keeps each stream's history in int8 pages.

    `repack_bits` is the injected fault. When a stream joins, every sealed page of the streams that are already
    decoding is read back and written again through that many bits. The page still says int8. `declare` makes the
    engine record an event for each page it writes again. `repack_on="leave"` moves the fault to the step where a
    stream leaves: then the pages of the streams that stay are the ones written again.
    """

    def __init__(self, repack_bits=None, declare=False, repack_on="join"):
        self.repack_bits, self.declare, self.repack_on = repack_bits, declare, repack_on

    def run(self, plan):
        """plan: {stream: (first step, tokens)}. Returns the streams, the ledger and the sealed pages of each stream.

        The ledger has a checkpoint after every step, with the pages of the streams in the batch. The pages of a
        stream that finished are freed, and the engine records that.
        """
        pages, tails, out = {s: [] for s in plan}, {s: [] for s in plan}, {s: ([], []) for s in plan}
        points, events, before = [], [], set()
        for step in range(max(start + count for start, count in plan.values())):
            active = {s for s, (start, count) in plan.items() if start <= step < start + count}
            joined = sorted(active - before)
            if (joined if self.repack_on == "join" else before - active) and before & active:
                for name in sorted(before & active):
                    for k, (codes, scale) in enumerate(pages[name] if self.repack_bits else []):
                        low, low_scale = to_codes([c * scale for c in codes], self.repack_bits)
                        pages[name][k] = to_codes([c * low_scale for c in low], 8)
                        if self.declare and pages[name][k] != (codes, scale):  # a second pass changes nothing
                            events.append({"checkpoint": f"step{step}", "unit": f"{name}/page{k}", "kind": "requant"})
            for name in sorted(active):
                rng = random.Random(f"{name}/{step - plan[name][0]}")
                tails[name] += [rng.gauss(0, 1) for _ in range(WIDTH)]
                if len(tails[name]) == PAGE * WIDTH:
                    pages[name].append(to_codes(tails[name], 8))
                    tails[name] = []
                cache = [c * scale for codes, scale in pages[name] for c in codes] + tails[name]
                logits = [math.fsum(v * math.cos(0.37 * (k + 1) * (j + 1)) for k, v in enumerate(cache))
                          / math.sqrt(len(cache)) for j in range(VOCAB)]
                token = max(range(VOCAB), key=logits.__getitem__)
                out[name][0].append(token)
                out[name][1].append(logits[token] - math.log(math.fsum(math.exp(x) for x in logits)))
            changes = [f"{', '.join(names)} {verb}" for names, verb in ((joined, "joined"),
                                                                       (sorted(before - active), "left")) if names]
            units = [{"id": f"{name}/page{k}", "format": "int8", "scale": scale,
                      "digest": hashlib.sha256(struct.pack(f"<{len(codes)}b", *codes)).hexdigest()}
                     for name in sorted(active) for k, (codes, scale) in enumerate(pages[name])]
            label = {"label": " and ".join(changes)} if changes else {}
            points.append({"id": f"step{step}", "units": units, **label})
            evicted = [u["id"] for u in points[-2]["units"] if u["id"].split("/")[0] not in active] if step else []
            events += [{"checkpoint": f"step{step}", "unit": name, "kind": "evict"} for name in evicted]
            before = active
        streams = {s: {"id": s, "start": plan[s][0], "tokens": out[s][0], "logprobs": out[s][1]} for s in plan}
        return streams, {"checkpoints": points, "events": events}, {s: [codes for codes, _ in pages[s]] for s in plan}


PLAN = {"a": (0, 48), "b": (24, 16), "c": (30, 30)}  # a has 6 sealed pages when b joins


def run_toy(plan=PLAN, tolerance=0, **fault):
    """The solo runs of an engine, its mixed batch, and the two receipts it would write."""
    solos = [{k: v for k, v in ToyEngine(**fault).run({s: (0, count)})[0][s].items() if k != "start"}
             for s, (_, count) in plan.items()]
    streams, ledger, pages = ToyEngine(**fault).run(plan)
    parity = {"schema": bp.SCHEMA, "engine": "toy", "tolerance_nats": tolerance, "solo": solos,
              "batches": [{"id": "mixed", "streams": list(streams.values())}]}
    requant = {"schema": ra.SCHEMA, "ledger": ledger,
               "tensors": [{"id": f"{s}/kv", "bits": 8, "groups": groups} for s, groups in pages.items()]}
    return parity, requant


class InjectedFault(unittest.TestCase):
    def test_the_honest_engine_passes_both_gates(self):
        parity, requant = run_toy()
        report = bp.check(parity)
        self.assertTrue(report["ok"], report["findings"])
        self.assertEqual(report["drift"]["boundary"]["max_abs"], 0.0)
        self.assertGreaterEqual(min(report["crossings"]["join"], report["crossings"]["leave"]), 1)
        audit = ra.check(requant)
        self.assertTrue(audit["ok"], audit["findings"])
        self.assertGreater(audit["ledger"]["sealed_units"], 10)

    def test_a_silent_requantization_at_a_join_is_caught_by_both_gates(self):
        parity, requant = run_toy(repack_bits=4)
        report = bp.check(parity)
        first = report["batches"][0]["streams"][0]["difference"]  # a token or its logprob, whichever moved
        self.assertEqual((first["index"], first["step"], first["place"]), (24, 24, "boundary"))
        self.assertIn("at step 24, as b joined", report["findings"][0]["detail"])
        audit = ra.check(requant)
        silent = [f for f in audit["findings"] if f["kind"] == "silent-requant"]
        self.assertEqual([(f["unit"], f["checkpoint"]) for f in silent[:6]],
                         [(f"a/page{k}", "step24") for k in range(6)])
        self.assertIn("a/page0 at step24 (b joined): codes rewritten under the same format and scale",
                      silent[0]["detail"])
        self.assertIn("a/kv", [f["tensor"] for f in audit["findings"] if f["kind"] == "coarse-lattice"])
        self.assertEqual(audit["tensors"][0]["lattice"]["source_bits"], 4)

    def test_a_declared_requantization_passes_the_ledger_and_still_fails_parity(self):
        parity, requant = run_toy(repack_bits=4, declare=True)
        ledger = ra.check({"schema": ra.SCHEMA, "ledger": requant["ledger"]})
        self.assertTrue(ledger["ok"], ledger["findings"])
        self.assertGreaterEqual(ledger["ledger"]["declared_changes"], 6)
        self.assertFalse(bp.check(parity)["ok"])

    def test_the_fault_is_caught_at_every_width_below_8(self):
        for bits in (2, 3, 5, 6, 7):
            with self.subTest(bits=bits):
                parity, requant = run_toy(repack_bits=bits)
                self.assertFalse(bp.check(parity)["ok"])
                self.assertIn("silent-requant", kinds(ra.check(requant)))


# Schedules for the toy: {name: (plan, fault on join, fault on leave)}. Each fault gives the step and the change
# where every stream first differs from its solo run, and the steps where the ledger shows pages written again.
# A stream differs from the first join or leave it sits through with a sealed page (PAGE tokens) of its own.
SCHEDULES = {
    "staggered": (PLAN, ({"a": (24, "as b joined"), "b": (30, "as c joined")}, [24, 30]),
                  ({"a": (40, "as b left"), "c": (40, "as b left")}, [40, 48])),
    "two join in one step": ({"a": (0, 48), "b": (20, 12), "c": (20, 20)},
                             ({"a": (20, "as b, c joined")}, [20]),
                             ({"a": (32, "as b left"), "c": (32, "as b left")}, [32, 40])),
    "one joins as one leaves": ({"a": (0, 48), "b": (8, 16), "c": (24, 16)},
                                ({"a": (8, "as b joined")}, [8, 24]),
                                ({"a": (24, "as c joined and b left")}, [24, 40])),
    "alone again before the next join": ({"a": (0, 48), "b": (6, 8), "c": (30, 10)},
                                         ({"a": (6, "as b joined")}, [6, 30]), ({"a": (14, "as b left")}, [14, 40])),
    "a join on a page seam": ({"a": (0, 40), "b": (16, 16)},
                              ({"a": (16, "as b joined")}, [16]), ({"a": (32, "as b left")}, [32])),
    "a join in the middle of a page": ({"a": (0, 40), "b": (18, 16)},
                                       ({"a": (18, "as b joined")}, [18]), ({"a": (34, "as b left")}, [34])),
    # a has no sealed page when b joins at step 3: that join has nothing to write again
    "a join before a page is sealed": ({"a": (0, 40), "b": (3, 4), "c": (20, 8)},
                                       ({"a": (20, "as c joined")}, [20]), ({"a": (7, "as b left")}, [7, 28])),
    "four streams": ({"a": (0, 60), "b": (9, 30), "c": (17, 12), "d": (33, 20)},
                     ({"a": (9, "as b joined"), "b": (17, "as c joined")}, [9, 17, 33]),
                     ({"a": (29, "as c left"), "b": (29, "as c left"), "d": (39, "as b left")}, [29, 39, 53])),
}


class Schedules(unittest.TestCase):
    def test_the_honest_engine_passes_both_gates_on_every_schedule(self):
        for name, (plan, _join, _leave) in SCHEDULES.items():
            with self.subTest(schedule=name):
                parity, requant = run_toy(plan)
                report, audit = bp.check(parity), ra.check(requant)
                self.assertTrue(report["ok"], report["findings"])
                self.assertEqual((report["exact"], report["drift"]["boundary"]["max_abs"]), (len(plan), 0.0))
                self.assertGreaterEqual(min(report["crossings"]["join"], report["crossings"]["leave"]), 1)
                self.assertTrue(audit["ok"], audit["findings"])

    def test_a_requantization_at_a_join_or_at_a_leave_is_placed_on_every_schedule(self):
        for name, (plan, *faults) in SCHEDULES.items():
            for on, (differs, steps) in zip(("join", "leave"), faults, strict=True):
                with self.subTest(schedule=name, on=on):
                    parity, requant = run_toy(plan, repack_bits=4, repack_on=on)
                    report = bp.check(parity)
                    first = {s["id"]: s.get("difference") for s in report["batches"][0]["streams"]}
                    self.assertEqual({k: (d["step"], d["place"]) for k, d in first.items() if d},
                                     {k: (step, "boundary") for k, (step, _) in differs.items()})
                    for finding, (stream, (step, change)) in zip(report["findings"], sorted(differs.items()),
                                                                 strict=True):
                        self.assertIn(f"mixed/{stream}: ", finding["detail"])
                        self.assertTrue(finding["detail"].endswith(f"at step {step}, {change}"), finding["detail"])
                    audit = ra.check(requant)
                    silent = [f for f in audit["findings"] if f["kind"] == "silent-requant"]
                    self.assertEqual(sorted({int(f["checkpoint"][4:]) for f in silent}), steps)
                    self.assertEqual({f["unit"].split("/")[0] for f in silent if f["checkpoint"] == f"step{steps[0]}"},
                                     {k for k, (step, _) in differs.items() if step == steps[0]})
                    coarse = {f["tensor"] for f in audit["findings"] if f["kind"] == "coarse-lattice"}
                    self.assertIn("a/kv", coarse)  # a stream with one page written again is too few codes
                    self.assertLessEqual(coarse, {f"{k}/kv" for k in differs})

    def test_a_fault_inside_the_tolerance_passes_parity_and_the_ledger_still_names_it(self):
        for bits in (5, 6, 7):
            with self.subTest(bits=bits):
                parity, requant = run_toy(repack_bits=bits, tolerance=0.05)
                report = bp.check(parity)
                self.assertTrue(report["ok"], report["findings"])
                self.assertEqual(report["exact"], 3)  # every token is the same; only logprobs moved
                self.assertGreater(report["drift"]["boundary"]["max_abs"], 0.005)
                self.assertEqual(kinds(bp.check({**parity, "tolerance_nats": 0}))[0], "logprob-mismatch")
                audit = ra.check(requant)
                self.assertIn("silent-requant", kinds(audit))
                self.assertEqual(audit["tensors"][0]["lattice"]["source_bits"], bits)


if __name__ == "__main__":
    unittest.main()
