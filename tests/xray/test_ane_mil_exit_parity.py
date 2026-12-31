"""G12: `xray` on an ANE MIL receipt ends with the same exit code in the app as in a shell, and the
MIL fusion, SRAM and DMA numbers never decide that code.

tests/test_xray.py has the parser details of the mil-hwxc plans and packages. Here a fused chain, the
same chain with a reported DMA spill and SRAM over its budget, a split per-op plan, a chain that does
not report its task map, the anep package fixture and a torn file run from the form of the app and as
their own process. The text, the error and the written file must be the same too.
"""
import json
import tempfile
import unittest
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui

from coreglass.__main__ import build_parser

ANEP = (Path(__file__).parent.parent / "fixtures" / "receipts" / "anep-package.json").read_bytes()


def plan(**program):
    """A fused mil-hwxc chain: one program, its task map, scratch on the chain, a 64 KiB SRAM budget."""
    body = {"operation": "chain", "file": "net.mil", "encoder": "h13", "taskDescriptors": 6, "bytes": 20992,
            "constantBytes": 16384, "scratchBytes": 8192, "fused": ["add", "mul"], "fusedOps": ["add", "mul"],
            "inputs": [{"allocationBytes": 16384, "logicalBytes": 12288, "tensor": "x"}],
            "outputs": [{"allocationBytes": 16384, "logicalBytes": 12288, "tensor": "y"}], **program}
    return {"schema": "mil-hwxc.h13-linux-plan.v1", "schedule": "chain", "deviceCalls": False,
            "sramBudgetBytes": 65536, "scratch": {"bytes": 8192}, "programs": [body],
            "tasks": [{"index": i, "operation": op} for i, op in enumerate(["add", "mul", "add", "mul", "add", "gelu"])]}


SPLIT = {"schema": "mil-hwxc.h13-linux-plan.v1", "schedule": "per-op", "deviceCalls": False, "programs": [
    {"operation": "conv2d", "file": "conv.mil", "encoder": "h13", "taskDescriptors": 4,
     "inputs": [{"allocationBytes": 1024, "tensor": "a"}], "outputs": [{"allocationBytes": 4096, "tensor": "mid"}]},
    {"operation": "matmul", "file": "mm.mil", "encoder": "h13", "taskDescriptors": 2,
     "inputs": [{"allocationBytes": 4096, "tensor": "mid"}], "outputs": [{"allocationBytes": 8192, "tensor": "y"}]}]}

NOTASKS = plan()
del NOTASKS["tasks"]

FILES = {
    "base.json": json.dumps(plan()).encode(),
    # every fusion/SRAM/DMA number moves, and nothing that a gate reads does
    "spill.json": json.dumps(plan(dmaSpillBytes=4096, sramBytes=98304)).encode(),
    "split.json": json.dumps(SPLIT).encode(),
    "notasks.json": json.dumps(NOTASKS).encode(),
    "anep.json": ANEP,
    "torn.json": json.dumps(plan()).encode()[:700],
}
FORMS = ({}, {"--json": True}, {"--summary": True}, {"--term": True})
RECEIPTS = ("base.json", "spill.json", "split.json", "notasks.json", "anep.json")

BASE_LABELS = {"programs": 1, "task descriptors": 6, "program images": 20992, "constants": 16384,
               "scratch workspace": 8192, "surface bindings": 2, "bound surface allocation": 32768,
               "bound logical tensors": 24576, "program 0 (chain): MIL fused results": 2,
               "program 0 (chain): MIL fused ops": 2, "MIL chain: programs": 1,
               "MIL add: chain tasks": 3, "MIL mul: chain tasks": 2, "MIL gelu: chain tasks": 1}


def read(name, **form):
    return {"paths": [name], **form}


def diff(after, gate, percent="5"):
    return {"--diff": ["base.json", after], gate: percent, "--out": "out.json"}


# (what is typed into the form, exit code, part of the error)
READS = tuple((read(name, **form), 0, "") for form in FORMS for name in RECEIPTS) + (
    (read("torn.json"), 2, "nothing to report on. torn.json: unrecognized receipt format"),
    (read("torn.json", **{"--json": True}), 2, "nothing to report on. torn.json: unrecognized receipt format"),
    (read("missing.json"), 2, "nothing to report on. missing.json: parser failed: [Errno 2] No such file"),
)
# the gates have nothing to judge on ANE receipts: a diff of plans is a report, and a counter gate
# that checked nothing must say so instead of passing
PASSING = tuple((diff(after, "--ci-gate"), 0, "") for after in ("base.json", "spill.json", "split.json", "notasks.json"))
JUDGED = tuple((diff(after, "--counter-gate"), 3, "counter-gate: no kernel has counters on both sides")
               for after in ("base.json", "spill.json", "split.json", "notasks.json"))
REFUSED = tuple((diff(after, gate), 2, why) for gate in ("--ci-gate", "--counter-gate") for after, why in (
    ("torn.json", "--diff after: no attribution rows parsed"),
    ("missing.json", "--diff: no such file: missing.json"),
))
DIFFS = PASSING + JUDGED + REFUSED


class AneMilExitParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = build_parser()

    def alike(self, cases):
        """Run each case on both sides and compare the code, the text, the error and out.json. Return what the shell gave."""
        ends = []
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for values, code, reason in cases:
                with self.subTest(values=values):
                    in_app, in_shell = app_runs.both(app, port, self.parser, Path(tmp), FILES, "xray", values)
                    self.assertEqual(in_app, in_shell)
                    self.assertEqual((in_app[0], in_shell[0]), (code, code), in_shell[2])
                    if reason:
                        self.assertIn(reason, in_shell[2])
                    else:
                        self.assertEqual(in_shell[2], "")
                    if "--out" in values:
                        # a judged diff leaves its evidence, and a refused run leaves no file
                        self.assertEqual(in_shell[3] is not None, code != 2)
                    ends.append(in_shell)
        return ends

    def test_a_mil_receipt_ends_alike_in_each_form_of_the_output(self):
        self.alike(READS)

    def test_a_fused_chain_reports_its_fusion_and_its_tasks(self):
        base, = self.alike([(read("base.json", **{"--json": True}), 0, "")])
        report = json.loads(base[1])
        self.assertEqual({row["label"]: row["value"] for row in report["attribution"]}, BASE_LABELS)
        self.assertIn("[plan] 1 of 1 programs carry scratch workspace (8192 B)", report["flags"])
        self.assertEqual(report["evidence"]["unknowns"], [])
        compile, = report["compile"]
        self.assertEqual((compile["tool_kind"], compile["label"], compile["value"], compile["unit"], compile["note"]),
                         ("mil-hwxc:plan", "chain (net.mil)", 6, "TDs", "encoder h13, 1 in / 1 out, 32768 B surfaces"))

    def test_a_spill_reports_its_numbers_whatever_the_exit_code(self):
        spill, = self.alike([(read("spill.json", **{"--json": True}), 0, "")])
        report = json.loads(spill[1])
        labels = {row["label"]: row["value"] for row in report["attribution"]}
        self.assertEqual(labels["reported DMA spill"], 4096)
        self.assertEqual(labels["program 0 (chain): SRAM working set"], 98304)
        self.assertEqual(labels["program 0 (chain): SRAM over budget"], 32768)
        self.assertIn("[plan] program 0 (chain): 4096 B reported DMA spill", report["flags"])
        self.assertIn("[plan] program 0 (chain): 98304 B SRAM exceeds 65536 B budget; DMA spill risk", report["flags"])

    def test_a_split_plan_and_a_silent_task_map_say_what_they_do_not_know(self):
        split, notasks = self.alike([(read(name, **{"--json": True}), 0, "") for name in ("split.json", "notasks.json")])
        split_report, notasks_report = (json.loads(end[1]) for end in (split, notasks))
        labels = {row["label"]: row["value"] for row in split_report["attribution"]}
        self.assertEqual((labels["programs"], labels["intermediate bindings"]), (2, 8192))
        self.assertIn("[plan] inter-program tensors (1): mid; possible DMA traffic; check MIL fusion",
                      split_report["flags"])
        self.assertEqual(notasks_report["evidence"]["unknowns"],
                         [{"what": "incomplete MIL chain task map", "values": ["tasks"]}])

    def test_a_diff_of_two_mil_receipts_ends_alike(self):
        """A diff of two plans is a report: the CI gate passes, and the counter gate says it judged nothing."""
        ends = self.alike(DIFFS)
        for end, (values, code, _) in zip(ends, DIFFS):
            with self.subTest(values=values):
                if code == 0 and "--counter-gate" not in values:
                    self.assertEqual(json.loads(end[3])["gate_worst"], None)


if __name__ == "__main__":
    unittest.main()
