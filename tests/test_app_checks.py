"""attn-grad, batch-parity and requant-audit in the app: each option through its form, and a finding that a reader cannot
miss (Workbooks #332 and #335)."""

import html
import json
import random
import re
import shutil
import tempfile
import unittest
from pathlib import Path

import test_attn_grad as tag
import test_batch_parity as tbp
import test_gui_parity as gui
import test_requant_audit as tra

from coreglass import app_checks, app_screens, app_tools, attn_grad, batch_parity, requant_audit
from coreglass.__main__ import build_parser

COMMANDS = ["attn-grad", "batch-parity", "b-sweep", "requant-audit"]
BAD = "<img src=x onerror=alert(1)>"
BROKEN = ("NaN", "undefined", "Infinity", "null", "[object")


def words(page):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page))).strip()


def cells(page, cls=None):
    """The text of each table cell of a page, or of each cell that has the class."""
    found = re.findall(r'<td class="([^"]*)">(.*?)</td>', page, re.S)
    return [html.unescape(re.sub(r"<[^>]+>", "", text)) for kind, text in found if cls is None or kind == cls]


def tiles(page):
    """(number, label, marked) of each tile at the top of a page."""
    return [(n, label, kind == "res warn")
            for kind, n, label in re.findall(r'<div class="(res ?(?:warn)?)"><b>(.*?)</b><span>(.*?)</span></div>', page)]


def json_copy(report):
    """The report as the app gets it from the command."""
    return json.loads(json.dumps(report, allow_nan=False))


# -- reports of each command, clean and with each kind of finding ---------------------------------------------------------

def attn(sweeps=None, slices=None, **options):
    doc = tag.receipt(sweeps or [tag.toy_sweep()], slices or tag.toy_slices())
    return json_copy(attn_grad.check(doc, **options))


def parity(*batches, solos=tbp.SOLOS, **options):
    return json_copy(batch_parity.check(tbp.receipt(solos, *(batches or [tbp.mixed()])), **options))


def moved(tokens, index):
    return [*list(tokens)[:index], -7, *list(tokens)[index + 1:]]


def gauss(seed, count):
    return tra.draw(random.Random(seed), "gauss", count)


def from_4_bits(seed=10, **extra):
    """A tensor whose 8-bit codes came from 4 bits."""
    rng = random.Random(seed)
    return {"id": "kv", "bits": 8, "groups": [tra.requantize(tra.draw(rng, "gauss", 128), 4) for _ in range(16)], **extra}


def honest(seed=12):
    return tra.chunks(tra.quantize(gauss(seed, 32 * 64), 8)[0])


def requant(*tensors, **extra):
    return json_copy(requant_audit.check(tra.receipt(*tensors, **extra)))


def ledger(*checkpoints, events=()):
    return json_copy(requant_audit.check(tra.ledger(*checkpoints, events=events)))


class Screen(unittest.TestCase):
    def test_no_option_of_a_command_is_folded_away(self):
        (screen,) = app_checks.SCREENS
        self.assertEqual([c["command"] for c in screen["cards"]], COMMANDS)
        leaves = dict(app_tools.leaves(build_parser()))
        for card in screen["cards"]:
            with self.subTest(card["command"]):
                self.assertEqual(set(card["fields"]), set(app_tools.options(leaves[card["command"]])))

    def test_the_app_offers_the_screen_and_each_command_on_one_screen_only(self):
        with gui.served() as (_, port):
            screens = gui.call(port, "/api/tools")[1]["screens"]
        self.assertIn(("checks", COMMANDS), [(s["id"], [c["command"] for c in s["cards"]]) for s in screens])
        for command in COMMANDS:
            self.assertEqual([s["id"] for s in screens if command in [c["command"] for c in s["cards"]]], ["checks"])

    def test_each_report_of_the_three_commands_has_a_view(self):
        script = app_screens.scripts()
        for schema in (attn_grad.REPORT_SCHEMA, batch_parity.REPORT_SCHEMA, requant_audit.REPORT_SCHEMA):
            self.assertIn(f"RENDER['{schema.rsplit('/', 1)[0]}']=", script)


class Form(unittest.TestCase):
    """What the form sends reaches the command, and the answer is that of the command line."""

    finish = gui.Runner.finish

    def run_form(self, command, write, **values):
        """Run `command` on the file that `write(folder)` makes. Returns the finished job."""
        with gui.served() as (app, port):
            folder = app.tools.folder
            folder.mkdir(parents=True, exist_ok=True)
            path = write(folder)
            form = {"command": command, "values": {"path": path.name, **values}}
            code, job = gui.call(port, "/api/tools/run", form, {"X-Coreglass-Key": app.key})
            self.assertEqual(code, 200, job)
            return self.finish(app, job["id"])

    @staticmethod
    def doc(document):
        def write(folder):
            path = folder / "receipt.json"
            path.write_text(json.dumps(document))
            return path
        return write

    def test_a_score_matrix_and_a_slice_fault_reach_the_app_with_exit_1(self):
        doc = tag.receipt([tag.toy_sweep(fused=False)], tag.toy_slices(double_offset=True))
        done = self.run_form("attn-grad", self.doc(doc), **{"--json": True})
        self.assertEqual((done["code"], done["errors"]), (1, ""))
        self.assertEqual(done["json"], json_copy(attn_grad.check(doc)))
        self.assertLessEqual({"score-matrix", "slice-mismatch"}, {f["kind"] for f in done["json"]["findings"]})

    def test_the_tolerance_of_the_form_is_the_gate(self):
        near = tag.receipt([tag.SWEEP], [{**tag.SLICE, "grads": tag.grad([1.0, -2.0], [1.0, -2.0002])}])
        self.assertEqual(self.run_form("attn-grad", self.doc(near), **{"--json": True})["code"], 1)
        done = self.run_form("attn-grad", self.doc(near), **{"--json": True, "--tol": "0.001"})
        self.assertEqual((done["code"], done["json"]["tolerance"], done["json"]["findings"]), (0, 0.001, []))

    def test_a_token_that_differs_in_the_batch_reaches_the_app_with_exit_1(self):
        doc = tbp.receipt(tbp.SOLOS, tbp.mixed(a={"tokens": moved(tbp.A, 4)}))
        done = self.run_form("batch-parity", self.doc(doc), **{"--json": True})
        self.assertEqual((done["code"], done["errors"]), (1, ""))
        self.assertEqual(done["json"], json_copy(batch_parity.check(doc)))

    def test_logprobs_are_gated_only_with_the_tolerance_of_the_form(self):
        doc = tbp.receipt(tbp.SOLOS, tbp.mixed(a={"logprobs": [-1.0] * 4 + [-1.02] + [-1.0005] * 7}))
        done = self.run_form("batch-parity", self.doc(doc), **{"--json": True})
        self.assertEqual((done["code"], done["json"]["tolerance_nats"]), (0, None))
        done = self.run_form("batch-parity", self.doc(doc), **{"--json": True, "--tol-nats": "0.001"})
        self.assertEqual((done["code"], [f["kind"] for f in done["json"]["findings"]]), (1, ["logprob-mismatch"]))

    def test_codes_that_came_from_4_bits_reach_the_app_with_exit_1(self):
        doc = tra.receipt(from_4_bits())
        done = self.run_form("requant-audit", self.doc(doc), **{"--json": True})
        self.assertEqual((done["code"], done["errors"]), (1, ""))
        self.assertEqual(done["json"], json_copy(requant_audit.check(doc)))

    def test_every_option_of_requant_audit_reaches_a_model_file(self):
        def write(folder):
            tra.gguf_of(folder, "before.gguf", **{"blk.0.w": (tra.Q8_0, gauss(1, 32 * 8))})
            return tra.gguf_of(folder, **{"blk.0.w": (tra.Q8_0, gauss(2, 32 * 8))})

        done = self.run_form("requant-audit", write, **{"--json": True, "--before": "before.gguf", "--resident-bytes": "100",
                                                        "--blocks": "4"})
        report = done["json"]
        self.assertEqual((done["code"], done["errors"], report["format"]), (1, "", "gguf"))
        self.assertEqual({f["kind"] for f in report["findings"]}, {"resident-below-file", "silent-requant"})
        self.assertEqual((report["resident"]["resident_bytes"], report["ledger"]["silent_changes"]), (100, 1))
        self.assertEqual([(t["blocks"], t["blocks_total"]) for t in report["tensors"]], [(4, 8)])

    def test_without_json_the_app_shows_the_text_of_the_command(self):
        for command, module, doc in (
                ("attn-grad", attn_grad, tag.receipt([tag.toy_sweep(fused=False)], tag.toy_slices())),
                ("batch-parity", batch_parity, tbp.receipt(tbp.SOLOS, tbp.mixed(a={"tokens": moved(tbp.A, 4)}))),
                ("requant-audit", requant_audit, tra.receipt(from_4_bits()))):
            with self.subTest(command):
                done = self.run_form(command, self.doc(doc))
                self.assertEqual(done["text"].strip(), module.describe(module.check(doc)).strip())
                self.assertIn("FINDING", done["text"])
                self.assertNotIn("json", done)

    def test_a_receipt_of_another_command_is_exit_2_with_a_message_and_not_a_finding(self):
        doc = tbp.receipt(tbp.SOLOS, tbp.mixed())
        for command, values in (("attn-grad", {}), ("requant-audit", {}), ("batch-parity", {"--tol-nats": "-1"}),
                                ("batch-parity", {"path": "missing.json"})):
            with self.subTest(command=command, values=values):
                done = self.run_form(command, self.doc(doc), **{"--json": True, **values})
                self.assertEqual(done["code"], 2)
                self.assertTrue(done["errors"])
                self.assertNotIn("json", done)


@unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
class View(unittest.TestCase):
    def test_a_requant_probability_does_not_appear_to_exceed_its_threshold(self):
        # log10(p) is -2.37, so p is about 0.0043, below alpha=0.006.
        receipt = tra.receipt({"id": "quant", "bits": 8, "groups": [[0, 6, 12]] * 6})
        report = requant_audit.check(receipt, alpha=0.006)
        self.assertEqual(report["tensors"][0]["lattice"]["log10_p"], -2.37)
        self.assertFalse(report["ok"])
        self.assertIn("chance ≈ 4.3e-3", requant_audit.describe(report))
        (markup,) = gui.rendered([report])
        self.assertIn("chance ≈ 4.3e-3", words(markup))
        self.assertIn("4.3e-3", cells(markup))
        # Formatting in log space also represents a probability below the float range.
        report["tensors"][0]["lattice"]["log10_p"] = -400.25
        (markup,) = gui.rendered([report])
        self.assertIn("5.6e-401", cells(markup))

    def assert_calm(self, page):
        self.assertEqual([t for t in tiles(page) if t[2]], [])
        self.assertEqual(cells(page, "hot"), [])
        self.assertNotIn('class="why"', page)

    def assert_whole(self, report, page):
        """Every finding is on the page above the first table, in the words of the command, and nothing is broken."""
        shown = words(page)
        first_table = page.index("<table")
        for finding in report["findings"]:
            self.assertIn(finding["detail"], shown)
            self.assertLess(page.index(html.escape(finding["detail"], quote=False).replace('"', "&quot;")), first_table)
        for broken in BROKEN:
            self.assertNotIn(broken, shown)
        self.assertNotIn("–", shown)  # "not captured": none of these reports has a value of that kind

    # -- attn-grad -----------------------------------------------------------------------------------------------------

    def test_a_backward_pass_that_passes_raises_no_alarm(self):
        report = attn()
        (page,) = gui.rendered([report])
        self.assertEqual(tiles(page), [("1 of 1", "length sweeps show a backward pass that holds no score matrix", False),
                                       ("9 of 9", "gradients of a batch slice are those of the slice's copy", False),
                                       ("0", "findings", False)])
        self.assert_calm(page)
        self.assert_whole(report, page)
        self.assertIn("a view must give the same numbers as its copy", words(page))

    def test_a_score_matrix_is_shown_first_and_in_its_row(self):
        report = attn([tag.toy_sweep(), tag.toy_sweep(8, 32, fused=False)])
        self.assertEqual([s["verdict"] for s in report["sweeps"]], ["linear", "score-matrix"])
        (page,) = gui.rendered([report])
        self.assertEqual(tiles(page)[0], ("1 of 2", "length sweeps show a backward pass that holds no score matrix", True))
        self.assertEqual(tiles(page)[2], ("1", "finding", True))
        self.assertEqual(cells(page, "hot"), ["HOLDS A SCORE MATRIX"])
        self.assert_whole(report, page)
        row = cells(page)[10:20]
        held = report["sweeps"][1]
        self.assertEqual(row[:5], ["L8-32", "HOLDS A SCORE MATRIX", "8 x 8", "32 x 32", "4x"])
        self.assertEqual(row[9], str(float(f"{held['matrices']:.3g}")).removesuffix(".0"))

    def test_a_sweep_that_is_too_short_to_tell_is_marked_too(self):
        report = attn([tag.toy_sweep(8, 16)])
        self.assertEqual([f["kind"] for f in report["findings"]], ["too-short"])
        (page,) = gui.rendered([report])
        self.assertEqual(cells(page, "hot"), ["TOO SHORT TO TELL"])
        self.assertTrue(tiles(page)[0][2])
        self.assert_whole(report, page)

    def test_a_peak_that_grows_less_than_the_lengths_shows_the_numbers_of_the_report_and_not_a_zero(self):
        sweep = {**tag.SWEEP, "long": {**tag.SWEEP["long"], "peak_bytes": 300 * 2 ** 20}}  # overhead: less than 4x
        report = attn([sweep], [tag.SLICE])
        held = report["sweeps"][0]
        self.assertEqual(held["excess_bytes"], -100 * 2 ** 20)
        (page,) = gui.rendered([report])
        self.assertEqual(cells(page)[:10], ["s", "no score matrix", "4096 x 4096", "16384 x 16384", "4x", "100.0 MiB", "300.0 MiB",
                                            "4.0 GiB", "-100.0 MiB", f"{held['matrices']:.3g}"])
        self.assert_calm(page)

    def test_a_change_that_is_not_finite_is_counted_and_the_largest_change_is_named_as_the_finite_one(self):
        report = attn([tag.SWEEP], [{**tag.SLICE, "grads": tag.grad([1.0, 2.0], [float("inf"), 2.0])}])
        self.assertEqual(report["slices"][0]["grads"]["q"], {"values": 2, "outside": 1, "first": 0, "max_abs_change": 0.0, "equals": None})
        (page,) = gui.rendered([report])
        self.assertIn("<th>largest finite change</th>", page)
        self.assertNotIn("<th>largest change</th>", page)
        self.assertEqual((cells(page, "hot"), cells(page)[10:]), (["1 of 2"], ["b1", "24", "q", "1 of 2", "0", "0", "no other slice", "2"]))
        self.assert_whole(report, page)

    def test_each_gradient_that_differs_is_marked_with_the_slice_whose_gradient_it_is(self):
        report = attn(slices=tag.toy_slices(double_offset=True))
        wrong = [(s["id"], name, g) for s in report["slices"] for name, g in s["grads"].items() if g["outside"]]
        self.assertTrue(wrong)
        self.assertTrue(any(g["equals"] for *_, g in wrong))
        (page,) = gui.rendered([report])
        self.assertEqual(tiles(page)[1][::2], (f"{9 - len(wrong)} of 9", True))
        self.assertEqual(cells(page, "hot"), [f"{g['outside']} of {g['values']}" for *_, g in wrong])
        table = cells(page)[10:]
        rows = {(r[0], r[2]): r for r in (table[i:i + 8] for i in range(0, len(table), 8))}
        for slice_id, name, g in wrong:
            self.assertEqual(rows[slice_id, name][3:], [f"{g['outside']} of {g['values']}", str(g["first"]), f"{g['max_abs_change']:.3g}",
                                                        g["equals"] or "no other slice", str(g["values"])])
        for (slice_id, name), row in rows.items():
            if (slice_id, name) not in [w[:2] for w in wrong]:
                self.assertEqual(row[3:], ["none", "", "0", "", "24"])
        self.assert_whole(report, page)

    def test_a_tolerance_is_named_where_the_values_are_counted(self):
        near = [{**tag.SLICE, "grads": tag.grad([1.0, -2.0], [1.0, -2.0002])}]
        exact, within = gui.rendered([attn([tag.SWEEP], near), attn([tag.SWEEP], near, tol=0.001)])
        self.assertIn("<th>values that differ</th>", exact)
        self.assertEqual(cells(exact, "hot"), ["1 of 2"])
        self.assertIn("<th>values outside the tolerance</th>", within)
        self.assertIn("a view may differ from its copy by 0.001 of the copy's largest gradient", words(within))
        self.assert_calm(within)

    def test_the_control_is_named_and_so_is_its_absence(self):
        again = [{**tag.SLICE, "grads": tag.grad([1.0, -2.0], [1.0, -2.0], again=[1.0, -2.0])}]
        unstable = [{**tag.SLICE, "grads": tag.grad([1.0, -2.0], [1.0, -2.0], again=[1.0, -2.5])}]
        without, with_control, differs = gui.rendered([attn(), attn([tag.SWEEP], again), attn([tag.SWEEP], unstable)])
        self.assertIn("no second run of a copy: whether the engine repeats itself is not shown", words(without))
        self.assertIn("1 gradient of a copy ran twice, as the control", words(with_control))
        self.assertNotIn("no second run", words(with_control))
        self.assertIn("copy-unstable", words(differs))
        self.assertEqual(tiles(differs)[2], ("1", "finding", True))

    def test_a_finding_that_no_row_has_is_shown(self):
        report = attn([tag.SWEEP], [{**tag.SLICE, "offset": 0}])
        self.assertEqual([f["kind"] for f in report["findings"]], ["no-offset"])
        (page,) = gui.rendered([report])
        self.assertEqual(cells(page, "hot"), [])
        self.assertEqual(tiles(page)[2], ("1", "finding", True))
        self.assert_whole(report, page)

    # -- batch-parity --------------------------------------------------------------------------------------------------

    def test_a_batch_that_matches_raises_no_alarm(self):
        report = parity()
        (page,) = gui.rendered([report])
        self.assertEqual(tiles(page), [("3 of 3", "batched streams match their solo run", False),
                                       ("3", "times a stream kept decoding while another joined", False),
                                       ("3", "times a stream kept decoding while another left", False), ("0", "findings", False)])
        self.assert_calm(page)
        self.assert_whole(report, page)
        shown = words(page)
        crossings = ("batches of 1, 2, 3 · 2 streams entered a running batch · 1 went from decoding alone to sharing the "
                     "batch, 1 from sharing to alone")
        for text in ("token ids are gated; logprob changes are reported and not gated: no tolerance given", crossings,
                     "no second solo run: whether the engine repeats itself alone is not shown"):
            self.assertIn(text, shown)
        self.assertEqual(cells(page)[:9], ["at a boundary", "8", "0", "in a steady batch", "11", "0", "alone in the batch", "3", "0"])
        self.assertIn("largest finite logprob change in nats, up to the first token that differs", shown)

    def test_each_kind_of_difference_is_in_the_row_of_its_stream_with_its_place(self):
        cases = {
            "token": (parity(tbp.mixed(a={"tokens": moved(tbp.A, 4)})), "a",
                      "token 4 is -7 in the batch and 104 alone · step 4, at a boundary"),
            "steady": (parity(tbp.mixed(a={"tokens": moved(tbp.A, 8)})), "a",
                       "token 8 is -7 in the batch and 108 alone · step 8, in a steady batch"),
            "alone": (parity(tbp.mixed(a={"tokens": moved(tbp.A, 1)})), "a",
                      "token 1 is -7 in the batch and 101 alone · step 1, alone in the batch"),
            "length": (parity(tbp.mixed(a={"tokens": list(tbp.A)[:10], "logprobs": [-1.0] * 10})), "a",
                       "10 tokens in the batch and 12 alone, the same up to there · step 10, at a boundary"),
            "logprob": (parity(tbp.mixed(a={"logprobs": [-1.0] * 4 + [-1.02] + [-1.0005] * 7}), tol=0.001), "a",
                        "the logprob of token 4 moves by 0.02 nats · step 4, at a boundary"),
            "not finite": (parity(tbp.mixed(c={"logprobs": [-3.0, float("nan"), -3.0, -3.0]}), tol=100.0), "c",
                           "the logprob of token 1 is not a finite number · step 3, in a steady batch"),
        }
        for (name, (report, stream, text)), page in zip(cases.items(), gui.rendered([c[0] for c in cases.values()]), strict=True):
            with self.subTest(name):
                self.assertEqual(report["exact"], 2)
                self.assertEqual(tiles(page)[0], ("2 of 3", "batched streams match their solo run", True))
                self.assertEqual(cells(page, "hot"), [text])
                table = cells(page)[9:]
                rows = {r[1]: r for r in (table[i:i + 12] for i in range(0, len(table), 12))}
                self.assertEqual(rows[stream][2], text)
                self.assertEqual({r[2] for s, r in rows.items() if s != stream}, {"none"})
                self.assert_whole(report, page)

    def test_the_crossings_of_each_stream_are_those_of_the_report(self):
        report = parity()
        (page,) = gui.rendered([report])
        table = cells(page)[9:]
        for row, stream in zip((table[i:i + 12] for i in range(0, len(table), 12)), report["batches"][0]["streams"], strict=True):
            c = stream["crossings"]
            self.assertEqual(row, ["b0", stream["id"], "none", stream["solo"], str(stream["tokens_solo"]), str(stream["tokens_batch"]),
                                   str(c["join"]), str(c["leave"]), "yes" if c["entry"] else "no", str(c["from_alone"]),
                                   str(c["to_alone"]), "0"])

    def test_a_batch_that_never_changes_is_marked_where_the_joins_and_leaves_are_counted(self):
        together = [{"id": "a", "start": 0, "tokens": list(tbp.A)}, {"id": "b", "start": 0, "tokens": list(tbp.B) * 2, "solo": "b2"}]
        report = parity(together, solos=[tbp.SOLOS[0], tbp.solo("b2", list(tbp.B) * 2)])
        self.assertEqual([f["kind"] for f in report["findings"]], ["no-join", "no-leave"])
        (page,) = gui.rendered([report])
        self.assertEqual([t[::2] for t in tiles(page)], [("2 of 2", False), ("0", True), ("0", True), ("2", True)])
        self.assertEqual(cells(page, "hot"), [])
        self.assert_whole(report, page)

    def test_logprobs_that_were_not_given_are_not_shown_as_a_change_of_zero(self):
        bare = [{k: v for k, v in row.items() if k != "logprobs"} for row in tbp.mixed()]
        (page,) = gui.rendered([parity(bare)])
        self.assertEqual(cells(page)[:9], ["at a boundary", "0", "none compared", "in a steady batch", "0", "none compared",
                                           "alone in the batch", "0", "none compared"])
        self.assertEqual([r[11] for r in (cells(page)[9:][i:i + 12] for i in range(0, 36, 12))], ["none compared"] * 3)
        self.assert_calm(page)

    def test_the_tolerance_the_control_and_mixed_modes_are_named(self):
        solos = [tbp.solo("a", tbp.A, [-1.0] * 12, again={"tokens": list(tbp.A), "logprobs": [-1.0] * 12}), *tbp.SOLOS[1:]]
        report = parity(tbp.mixed(a={"mode": "greedy"}, b={"mode": "card"}), solos=solos, tol=0.5)
        (page,) = gui.rendered([report])
        shown = words(page)
        for text in ("token ids are gated, and logprobs at 0.5 nats", "1 stream ran alone twice, as the control",
                     "sampling modes mixed in one batch: b0 (card, greedy)"):
            self.assertIn(text, shown)
        self.assertNotIn("no second solo run", shown)
        self.assertEqual(cells(page)[9], "b0 (card, greedy)")
        self.assert_calm(page)

    # -- requant-audit -------------------------------------------------------------------------------------------------

    def test_honest_codes_raise_no_alarm(self):
        report = requant(honest())
        (page,) = gui.rendered([report])
        self.assertEqual(tiles(page), [("0", "findings", False), ("0 of 1", "tensors read are on a coarse lattice", False)])
        self.assert_calm(page)
        self.assert_whole(report, page)
        self.assertIn("no source named · receipt · chance limit of the lattice and comb tests 0.000001 · measured", words(page))

    def test_codes_from_fewer_bits_are_marked_and_a_declared_tensor_is_not(self):
        report = requant(honest(), from_4_bits(), {**from_4_bits(), "id": "said", "requant": "promoted from the 4-bit tier"})
        self.assertFalse(report["ok"])
        self.assertEqual([(f["tensor"], f["declared"]) for f in report["findings"]], [("kv", False), ("said", True)])
        (page,) = gui.rendered([report])
        self.assertEqual(tiles(page), [("1", "finding", True), ("1", "declared by the receipt: reported, not failed", False),
                                       ("2 of 3", "tensors read are on a coarse lattice", True)])
        self.assertEqual(cells(page, "hot"), ["YES"])
        self.assertEqual(page.count('class="why"'), 1)
        self.assertRegex(page, r'<div class="hx declared"><b>declared</b> · coarse-lattice · said: ')
        self.assert_whole(report, page)
        table = cells(page)
        rows = [table[i:i + 16] for i in range(0, len(table), 16)]
        self.assertEqual([(r[0], r[1], r[4]) for r in rows], [("kv", "YES", ""), ("said", "yes, declared", "promoted from the 4-bit tier"),
                                                             ("t0", "no", "")])
        lattice = report["tensors"][1]["lattice"]
        self.assertEqual(rows[0][5:13], ["8", f"{report['tensors'][1]['elements']:,}", str(lattice["groups"]),
                                         str(lattice["coarse_groups"]), str(lattice["codes_used_max"]),
                                         requant_audit._chance(lattice["log10_p"]), str(lattice["gap"]),
                                         str(lattice["source_bits"])])

    def test_a_report_with_declared_findings_only_passes_and_is_not_marked(self):
        report = requant({**from_4_bits(), "requant": "promoted from the 4-bit tier"})
        self.assertTrue(report["ok"])
        (page,) = gui.rendered([report])
        self.assertEqual(tiles(page)[0], ("0", "findings", False))
        self.assert_calm(page)
        self.assertIn("declared · coarse-lattice", words(page))

    def test_empty_codes_after_a_rescale_are_marked_and_tensors_too_small_to_test_are_named(self):
        small = [tra.rescale(gauss(8 + i, 16), 1.25) for i in range(4)]
        report = requant([tra.rescale(gauss(5, 65536), 1.25)], small)
        comb = report["tensors"][0]["comb"]
        self.assertEqual(([f["kind"] for f in report["findings"]], report["tensors"][1]["comb"]["codes_tested"]), (["empty-codes"], 0))
        (page,) = gui.rendered([report])
        self.assertEqual(cells(page, "hot"), [str(comb["empty"])])
        self.assertIn("empty and uneven codes not tested in 1 tensor: too few elements per code", words(page))
        table = cells(page)
        rows = [table[i:i + 16] for i in range(0, len(table), 16)]
        self.assertEqual(rows[0][2:4] + rows[0][13:], [str(comb["empty"]), str(comb["uneven"]), str(comb["codes_tested"]), str(comb["need"]),
                                                       str(comb["period"])])
        self.assertEqual((rows[1][2:4], rows[1][13]), (["not tested", "not tested"], "0"))  # not "0 empty codes"
        self.assert_whole(report, page)

    def test_a_sealed_unit_that_changed_with_no_event_is_marked_in_the_ledger(self):
        values = gauss(11, 128)
        codes, scale = tra.quantize(values, 8)
        page0, again = tra.unit("s0/page0", codes, scale=scale), tra.unit("s0/page0", tra.requantize(values, 4), scale=scale)
        event = {"checkpoint": "c1", "unit": "s0/page0", "kind": "requant", "note": "demoted under memory pressure"}
        silent, declared, blind = (ledger([page0], [again]), ledger([page0], [again], events=[event]),
                                   ledger([tra.unit("s0/page0", scale=scale)], [tra.unit("s0/page0", scale=scale)]))
        pages = gui.rendered([silent, declared, blind])
        self.assertEqual(tiles(pages[0]), [("1", "finding", True), ("1", "sealed units changed with no event that declares it", True)])
        self.assertEqual((cells(pages[0]), cells(pages[0], "hot")), (["2", "1", "0", "1", "0"], ["1"]))
        self.assert_whole(silent, pages[0])
        self.assertEqual(cells(pages[1]), ["2", "1", "1", "0", "0"])
        self.assert_calm(pages[1])
        self.assertEqual(cells(pages[2]), ["2", "1", "0", "0", "1"])
        self.assertIn("no digest for 1 unit: only format and scale are compared", words(pages[2]))
        for page in pages:
            self.assertIn("<div class=\"hx\">ledger of sealed units</div>", page)

    def test_a_gguf_file_shows_what_was_read_what_was_not_and_what_the_engine_holds(self):
        with tempfile.TemporaryDirectory() as tmp:
            tra.gguf_of(tmp, "before.gguf", **{"blk.0.w": (tra.Q8_0, gauss(1, 32 * 8))})
            path = tra.gguf_of(tmp, **{"blk.0.w": (tra.Q8_0, gauss(2, 32 * 8))})
            report = json_copy(requant_audit.inspect(path, blocks=4, resident_bytes=100, before=Path(tmp) / "before.gguf"))
            fits = json_copy(requant_audit.inspect(path, resident_bytes=10 ** 6))
        page, roomy = gui.rendered([report, fits])
        res = report["resident"]
        self.assertEqual(tiles(page), [("2", "findings", True), ("0 of 1", "tensors read are on a coarse lattice", False),
                                       ("1", "sealed units changed with no event that declares it", True),
                                       (f"{res['short_bytes']} bytes", "of the file is missing from the weights the engine holds", True)])
        self.assert_whole(report, page)
        shown = words(page)
        for text in ("· gguf ·", "each tensor against the earlier copy",
                     "tensors whose codes are not read, by type (Q8_0, Q4_K, IQ4_XS and IQ4_NL are read)",
                     "what a repack of one type would save, the closest to the missing bytes first"):
            self.assertIn(text, shown)
        table = cells(page)
        self.assertEqual(table[:8], ["blk.0.w", "Q8_0", "no", "", "8", "128", "4 of 8", str(report["tensors"][0]["group_size"])])
        self.assertEqual(sorted(cells(page, "hot")), sorted(["1", f"{res['short_bytes']} bytes"]))
        self.assertEqual(table[-2:], ["F32", "1"])
        repacks = [table[i:i + 3] for i in range(17, 17 + 4 * len(res["repacks"]), 4)]  # after the tensor and the weights
        self.assertEqual(repacks, [[p["from"], p["to"], str(p["tensors"])] for p in res["repacks"]])
        self.assertGreater(len(repacks), 1)
        self.assertEqual([t[::2] for t in tiles(roomy)][-1], ("nothing", False))
        self.assert_calm(roomy)

    def test_an_exl3_model_shows_the_bits_it_holds_against_its_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            said = tra.exl3_model(Path(tmp) / "said", tra.exl3_layers(4), relabel={tra.Exl3.Q: (64, 128, 5)}, bits=4, head_bits=6)
            report = json_copy(requant_audit.inspect(said))
            good = json_copy(requant_audit.inspect(tra.exl3_model(Path(tmp) / "good", tra.exl3_layers(4), bits=4, head_bits=6)))
            (Path(tmp) / "good" / "quantization_config.json").unlink()
            bare = json_copy(requant_audit.inspect(Path(tmp) / "good"))
            plain = tra.write_safetensors(Path(tmp) / "plain.safetensors", {"w": ("F16", [8, 64], bytes(1024))})
            none = json_copy(requant_audit.inspect(plain))
        self.assertEqual([f["kind"] for f in report["findings"]], ["bits-not-as-labelled"])
        page, clean, unlabelled, empty = gui.rendered([report, good, bare, none])
        self.assertEqual(tiles(page), [("1", "finding", True), ("5", "EXL3 tensors", False)])
        self.assert_whole(report, page)
        self.assertEqual(cells(page), ["5", "57,344", "4 at 4 bits, 1 at 6 bits", "5 of 5", "without the output layer", "4", "4",
                                       "in the output layer", "6", "6", "F16", "1"])
        self.assertIn("tensors that are not EXL3, by type", words(page))
        self.assert_calm(clean)
        self.assertEqual(cells(unlabelled)[3], "no such file")
        self.assertIn("no quantization_config.json beside the file: the bits of each tensor are not compared", words(unlabelled))
        self.assertIn("no EXL3 tensor in the file", words(empty))
        self.assertEqual(tiles(empty), [("0", "findings", False)])

    def test_an_exl3_model_with_part_of_its_labels_says_what_was_not_compared(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = tra.exl3_model(Path(tmp) / "m", tra.exl3_layers(4))  # no bits and no head_bits in the label
            said = json.loads((root / "quantization_config.json").read_text())
            del said["tensor_storage"][tra.Exl3.Q]
            (root / "quantization_config.json").write_text(json.dumps(said))
            report = json_copy(requant_audit.inspect(root))
        exl = report["exl3"]
        self.assertEqual((exl["tensors"], exl["tensors_labelled"], exl["bits_label"], exl["head_bits_label"], report["findings"]),
                         (5, 4, None, None, []))
        (page,) = gui.rendered([report])
        self.assertEqual(cells(page)[3:10], ["4 of 5", "without the output layer", "4", "no label", "in the output layer", "6", "no label"])
        self.assertIn("quantization_config.json lists 4 of them: the bits of the others are not compared", words(page))
        self.assert_calm(page)
        self.assert_whole(report, page)

    def test_a_tensor_with_a_finding_is_shown_however_many_tensors_the_file_has(self):
        report = requant(*([[1, 2, 3, 4, 5, 6, 7, 8]] for _ in range(520)), from_4_bits())
        self.assertEqual((len(report["tensors"]), report["tensors"][-1]["name"]), (521, "kv"))
        (page,) = gui.rendered([report])
        table = cells(page)
        self.assertEqual((len(table) // 16, table[0], cells(page, "hot")), (500, "kv", ["YES"]))
        self.assertIn("tensors whose codes were read, those with a finding first", words(page))
        self.assertIn("21 more tensors are not shown", words(page))

    # -- all three ---------------------------------------------------------------------------------------------------------

    def test_a_marked_cell_is_among_the_first_columns_where_a_wide_table_does_not_hide_it(self):
        # The tables scroll sideways, and the widest has 16 columns. A mark in the last one is off the page.
        values = gauss(11, 128)
        reports = [attn([tag.toy_sweep(8, 32, fused=False)], tag.toy_slices(double_offset=True)),
                   parity(tbp.mixed(a={"tokens": moved(tbp.A, 4)})),
                   requant([tra.rescale(gauss(5, 65536), 1.25)], from_4_bits()),
                   ledger([tra.unit("p", tra.quantize(values, 8)[0])], [tra.unit("p", tra.requantize(values, 4))])]
        for report, page in zip(reports, gui.rendered(reports), strict=True):
            marked = [re.findall(r'<td class="([^"]*)">', row).index("hot") for row in re.findall(r"<tr>(.*?)</tr>", page, re.S)
                      if 'class="hot"' in row]
            with self.subTest(report["schema"]):
                self.assertTrue(marked)
                self.assertLess(max(marked), 5)

    def test_names_from_the_receipt_are_text_and_not_markup(self):
        def named(doc):
            return json.loads(json.dumps(doc).replace('"toy"', json.dumps(BAD)).replace('"b1"', json.dumps(BAD))
                              .replace('"c"', json.dumps(BAD)).replace('"greedy"', json.dumps(BAD)).replace('"kv"', json.dumps(BAD)))

        values = gauss(11, 128)
        units = [tra.unit(BAD, tra.quantize(values, 8)[0])], [tra.unit(BAD, tra.requantize(values, 4))]
        reports = [
            json_copy(attn_grad.check(named(tag.receipt([tag.toy_sweep(fused=False)], tag.toy_slices(double_offset=True))))),
            json_copy(batch_parity.check(named(tbp.receipt(tbp.SOLOS, tbp.mixed(a={"mode": "greedy"}, b={"mode": "card"},
                                                                                c={"tokens": moved(tbp.C, 1)}))))),
            json_copy(requant_audit.check(named(tra.receipt({**from_4_bits(), "requant": BAD}, from_4_bits(id="other"), source=BAD)))),
            json_copy(requant_audit.check(tra.ledger(*units))),
        ]
        for report, page in zip(reports, gui.rendered(reports), strict=True):
            with self.subTest(report["schema"]):
                self.assertIn(BAD, json.dumps(report))
                self.assertNotIn("<img", page)
                self.assertIn("&lt;img src=x", page)

    def test_a_key_that_a_later_version_adds_is_shown_and_not_dropped(self):
        reports = [attn(), parity(), requant(honest())]
        for report in reports:
            report["added_later"] = "a new fact"
        for report, page in zip(reports, gui.rendered(reports), strict=True):
            with self.subTest(report["schema"]):
                self.assertIn("more from this report", page)
                self.assertIn("a new fact", page)

    def test_the_views_do_not_change_what_the_app_shows_for_other_reports(self):
        other = {"schema": "coreglass/new/v1", "ok": False, "findings": [{"kind": "k", "detail": "d"}], "rows": [{"name": "x"}]}
        (page,) = gui.rendered([other])
        self.assertNotIn('class="results"', page)
        self.assertNotIn('class="why"', page)


if __name__ == "__main__":
    unittest.main()
