"""How the receipt checks of Workbooks #332 to #335 end: 0 clean, 1 with a finding, 2 for input that they cannot read.

A gate in CI goes by the exit code, so a traceback, which is exit 1 too, would read as a finding. The app runs a command
with --json unless its user unticks it, so a finding that only the text can print would never reach the page. Everything
here is offline: the receipts are those of each command's own tests.
"""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import test_ane_binary_point as tab
import test_ane_energy as tae
import test_app_checks as tac
import test_attn_grad as tag
import test_b_sweep as tbs
import test_batch_parity as tbp
import test_gui_parity as gui
import test_hard_strata as ths
import test_mas_fault as tmf
import test_memory_pareto as tmpar
import test_moe_prune_audit as tmpa
import test_requant_audit as tra

from coreglass import __main__ as cli
from coreglass import b_sweep

MATMUL = {"reference": [1, 2], "runs": [{"b": 6, "out": [1, 3]}]}  # relative error 1 / sqrt(5) = 0.4472...
RECEIPTS = {
    "attn-grad": tag.receipt([tag.SWEEP], [{**tag.SLICE, "grads": tag.grad([1.0, -2.0], [1.0, -2.0], again=[1.0, -2.0])}],
                             tolerance=0.1),
    "batch-parity": tbp.receipt(tbp.SOLOS, tbp.mixed(), tolerance_nats=0.1),
    "b-sweep": tbs.receipt([{"b": 1, "out": [3]}, {"b": 2, "out": [3, 3]}]),
    "requant-audit": tra.receipt([[0, 3, -5, 7] * 8] * 2),
    "ane-energy": tae.ran(run={"command": "true", "status": 0}, traffic=[{"name": "ANE DCS RD", "unit": "B", "change": 64}]),
    "ane-vision-decode": json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "ane" /
                                     "vision-decode-m1-vm.json").read_text(encoding="utf-8")),
    "ane-binary-point": tab.receipt(*tab.means(), use=6, matmul=MATMUL, max_error=0.5),
    "hard-strata": ths.doc(("easy", 90, 88, {"samples": 50, "chance": 10}), ("hard", 50, 49, {"samples": 50})),
    "moe-prune-audit": tmpa.CLEAN,
    "memory-pareto": tmpar.doc((0, 1, 1), (0, 1, 0.5), systems=(("full", 1000), ("compact", 400)), candidate="full"),
    "mas-fault": tmf.doc(steps=[{"agent": "planner", "output": "plan",
                                 "handoff": {"to": "coder", "context": {"spec": "x", "constraints": "y"}}},
                                {"agent": "coder", "output": "code"}],
                         edges=[{"from": "planner", "to": "coder", "requires": ["spec", "constraints"]}],
                         final={"agent": "coder", "output": "the answer", "ok": True}),
}
# What a field may hold by mistake. json writes the last three as NaN and Infinity, and reads them again.
ODD = (None, True, -1, 0, 2 ** 63, 10 ** 400, 5e-324, 1.7e308, -1.7e308, "", [], {}, float("nan"), float("inf"), float("-inf"))


def places(value, at=()):
    """The path of each field, with the first two entries of each list."""
    if at:
        yield at
    if isinstance(value, (dict, list)):
        for key in value if isinstance(value, dict) else range(min(len(value), 2)):
            yield from places(value[key], (*at, key))


def changed(doc, at, value):
    doc = copy.deepcopy(doc)
    holder = doc
    for key in at[:-1]:
        holder = holder[key]
    holder[at[-1]] = value
    return doc


def no_constant(name):
    raise ValueError(f"{name} is not JSON, and a browser cannot read it")


class Ending(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.path = Path(folder.name) / "receipt.json"
        cls.enterClassContext(mock.patch.object(cli, "build_parser", return_value=cli.build_parser()))  # it is slow to build

    def end(self, command, content, *flags):
        """(exit code, standard output, standard error) of the command on a receipt. A traceback fails the test."""
        self.path.write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode())
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                cli.main([command, str(self.path), *flags])
            except SystemExit as stop:
                code = stop.code or 0
        return code, out.getvalue(), err.getvalue()


class Input(Ending):
    def test_the_text_and_the_json_end_alike_whatever_a_field_holds(self):
        for command, doc in RECEIPTS.items():
            with self.subTest(command=command):
                self.assertEqual((self.end(command, doc)[0], self.end(command, doc, "--json")[0]), (0, 0))
                refused = [self.differ(command, at, value) for at in places(doc) for value in ODD]
                self.assertIn(True, refused)
                self.assertIn(False, refused)

    def differ(self, command, at, value):
        """Run the receipt with another value in one field, as text and as JSON. Returns whether both refuse it."""
        doc, case = changed(RECEIPTS[command], at, value), f"{command}: {at} = {str(value)[:12]}"
        try:
            (code, text, error), (json_code, printed, json_error) = self.end(command, doc), self.end(command, doc, "--json")
        except Exception as exc:
            raise AssertionError(f"{case}: a traceback") from exc
        self.assertEqual(code, json_code, f"{case}: {error or json_error}")
        if code == 2:
            self.assertEqual((text, printed), ("", ""), case)
            self.assertIn(f"coreglass {command}: error: ", error, case)
        else:
            self.assertEqual(json.loads(printed, parse_constant=no_constant)["ok"], code == 0, case)
        return code == 2

    def test_a_file_that_is_no_receipt_is_exit_2_and_not_a_finding(self):
        for command in RECEIPTS:
            for content in (b"", b"{", b"null", b"[]", b"3", b'"x"', b"{}", b"\xef\xbb\xbf{}", b'{"schema": "\xff"}', bytes(range(256)),
                            b"[" * 200_000, b'{"a":' * 200_000):
                for flags in ((), ("--json",)):
                    with self.subTest(command=command, content=content[:12], flags=flags):
                        code, out, err = self.end(command, content, *flags)
                        self.assertEqual((code, out), (2, ""))
                        self.assertRegex(err, rf"coreglass {command}: error: \S")


class FarApart(Ending):
    """Two finite outputs of a matmul whose difference is not finite."""
    DOC = tbs.receipt([{"b": 1, "out": [-1.7e308]}, {"b": 2, "out": [-1.7e308, 1.7e308]}])

    def test_the_finding_is_in_the_text_and_in_the_json(self):
        for flags in ((), ("--json",)):
            code, out, _ = self.end("b-sweep", self.DOC, *flags)
            self.assertEqual(code, 1)
            self.assertIn("1 of 2 rows differ from B=1", out)

    def test_the_largest_change_is_the_largest_finite_one(self):
        self.assertEqual(b_sweep.check(self.DOC)["cases"][0]["sizes"][0]["max_abs_change"], 0)
        only = tbs.receipt([{"b": 1, "out": [-1.7e308]}, {"b": 2, "out": [1.7e308] * 2}])
        self.assertIsNone(b_sweep.check(only)["cases"][0]["sizes"][0]["max_abs_change"])

    # No guard for a machine without node: nothing in this directory may skip, so there this test fails.
    def test_the_page_names_a_change_that_is_not_finite(self):
        report = tac.json_copy(b_sweep.check(tbs.receipt([{"b": 1, "out": [-1.7e308]}, {"b": 2, "out": [1.7e308] * 2}])))
        (page,) = gui.rendered([report])
        self.assertIn("no finite number", tac.cells(page))
        self.assertIn("2 of 2", tac.cells(page, "hot"))


class Limits(Ending):
    """A value at the limit of an option passes, the next one does not, and an option replaces the limit in the receipt."""

    def ends(self, command, doc, *cases):
        for flags, code in cases:
            with self.subTest(command=command, flags=flags):
                self.assertEqual(self.end(command, doc, *flags)[0], code)

    def test_attn_grad_tol(self):
        doc = tag.receipt([tag.SWEEP], [{**tag.SLICE, "grads": tag.grad([1.0, -2.0], [1.0, -2.5])}])  # 0.25 of the largest
        self.ends("attn-grad", doc, ((), 1), (("--tol=0.25",), 0), (("--tol=0.2499",), 1), (("--tol=-0.1",), 2), (("--tol=nan",), 2))
        self.ends("attn-grad", {**doc, "tolerance": 0.25}, ((), 0), (("--tol=0",), 1))

    def test_batch_parity_tol_nats(self):
        doc = tbp.receipt(tbp.SOLOS, tbp.mixed(a={"logprobs": [-1.0] * 4 + [-1.5] + [-1.0] * 7}))
        self.ends("batch-parity", doc, ((), 0), (("--tol-nats=0.5",), 0), (("--tol-nats=0.4999",), 1), (("--tol-nats=0",), 1),
                  (("--tol-nats=-1",), 2), (("--tol-nats=inf",), 2))
        self.ends("batch-parity", {**doc, "tolerance_nats": 0.5}, ((), 0), (("--tol-nats=0",), 1))

    def test_ane_binary_point_use_and_max_error(self):
        doc = tab.receipt(*tab.means(), matmul=MATMUL)
        self.ends("ane-binary-point", doc, ((), 0), (("--use=6",), 0), (("--use=4",), 1), (("--use=31",), 1), (("--use=3",), 2),
                  (("--use=32",), 2), (("--use=6.0",), 2), (("--use=6", "--max-error=0.4473"), 0),
                  (("--use=6", "--max-error=0.4472"), 1), (("--use=6", "--max-error=-1"), 2),
                  (("--max-error=1",), 1))  # the compiler's choice was not run
        self.ends("ane-binary-point", {**doc, "use": 6, "max_error": 0.5}, ((), 0), (("--max-error=0",), 1), (("--use=4",), 1))
        self.ends("ane-binary-point", tab.receipt(*tab.means()), (("--max-error=1",), 2))  # no matmul to compare

    def test_ane_vision_decode_budget(self):
        doc = RECEIPTS["ane-vision-decode"]
        self.ends("ane-vision-decode", doc, ((), 0), (("--budget-ms=158",), 0), (("--budget-ms=157",), 1),
                  (("--budget-ms=154.78",), 1), (("--budget-ms=0",), 2), (("--budget-ms=nan",), 2))
        self.ends("ane-vision-decode", {**doc, "latency": {**doc["latency"], "budget_ms": 100.0}}, ((), 1), (("--budget-ms=158",), 0))

    def test_hard_strata_floor(self):
        doc = ths.doc(("easy", 80, 40), ("hard", 80, 40))
        self.ends("hard-strata", doc, ((), 1), (("--floor=0.5",), 0), (("--floor=0.5001",), 1), (("--floor=1",), 1),
                  (("--floor=1.01",), 2), (("--floor=0",), 2), (("--floor=nan",), 2))

    def test_moe_prune_audit_thresholds(self):
        self.ends("moe-prune-audit", tmpa.CLEAN, ((), 0), (("--loop-max=0.06",), 1), (("--loop-max=0",), 2),
                  (("--loop-max=1.01",), 2), (("--drop-min=12.4",), 1), (("--drop-min=-1",), 2),
                  (("--cal-gap=0",), 0), (("--cal-gap=-1",), 2), (("--cal-gap=nan",), 2))
        self.ends("moe-prune-audit", tmpa.CALE, ((), 1), (("--loop-max=0.9",), 1))

    def test_memory_pareto_max_leaks(self):
        self.ends("memory-pareto", tmpar.LEAKY, (("--candidate=full",), 1), (("--candidate=full", "--max-leaks=1"), 0),
                  (("--candidate=bulky", "--max-leaks=1"), 1), (("--max-leaks=1",), 1), (("--max-leaks=-1",), 2),
                  (("--max-leaks=nan",), 2), (("--candidate=mem",), 2))


if __name__ == "__main__":
    unittest.main()
