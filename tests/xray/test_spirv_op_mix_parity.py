"""G12: `xray` on a SPIR-V op mix ends with the same exit code in the app as in a shell, and the static
op-mix counters never decide that code.

tests/test_xray_spirv.py has the parser details. Here five op mixes of one kernel run from the form of
the app and as their own process: the fixture, more synchronization, one more subgroup op, values that
live longer across the barrier, and a plain kernel with nothing to mix. The text, the error and the
written file must be the same too.
"""
import json
import tempfile
import unittest
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui

from coreglass.__main__ import build_parser

ASM = (Path(__file__).parent.parent / "fixtures" / "receipts" / "reduce.spvasm").read_text()

SYNC = ASM.replace("OpControlBarrier %wg %wg %sem\n",
                   "OpControlBarrier %wg %wg %sem\nOpControlBarrier %sg %sg %sem\nOpControlBarrier %sg %wg %sem\n")
SYNC = SYNC.replace("OpMemoryBarrier %wg %sem\n", "OpMemoryBarrier %wg %sem\nOpMemoryBarrier %sg %sem\n")
OPS = ASM.replace("%sum = OpGroupNonUniformIAdd %uint %sg Reduce %i",
                  "%sum = OpGroupNonUniformIAdd %uint %sg Reduce %i\n"
                  "%extra = OpGroupNonUniformFAdd %float %sg Reduce %i")
LIVE = ASM.replace("%result = OpIAdd %uint %sum %i",
                   "%r1 = OpIAdd %uint %sum %i\n%r2 = OpIAdd %uint %r1 %i\n%r3 = OpISub %uint %r2 %i")
PLAIN = ASM.replace("%sum = OpGroupNonUniformIAdd %uint %sg Reduce %i", "%sum = OpIAdd %uint %i %i")
PLAIN = PLAIN.replace("OpControlBarrier %wg %wg %sem\n", "").replace("OpMemoryBarrier %wg %sem\n", "")

FILES = {
    "base.spvasm": ASM.encode(),
    "sync.spvasm": SYNC.encode(),
    "ops.spvasm": OPS.encode(),
    "live.spvasm": LIVE.encode(),
    "plain.spvasm": PLAIN.encode(),
    "torn.spvasm": ASM[:240].encode(),
}
FORMS = ({}, {"--json": True}, {"--summary": True}, {"--term": True})

# kernel -> counters, and the compile rows that show the op mix. A kernel without a control
# barrier reports an empty scope split as zeros, not as an unknown.
COMMON = {"workgroup 24×2×1": 48, "lane fill (if subgroup size 32, 2 subgroups/workgroup)": 75.0,
          "lane fill (if subgroup size 64, 1 subgroup/workgroup)": 75.0, "register pressure proxy": 2}
COUNTS = {
    "base.spvasm": {"subgroup_ops": 1, "barriers": 2, "control_barriers": 1, "memory_barriers": 1,
                    "workgroup_barriers": 1, "subgroup_barriers": 0},
    "sync.spvasm": {"subgroup_ops": 1, "barriers": 5, "control_barriers": 3, "memory_barriers": 2,
                    "workgroup_barriers": 1, "subgroup_barriers": 2},
    "ops.spvasm": {"subgroup_ops": 2, "barriers": 2, "control_barriers": 1, "memory_barriers": 1,
                   "workgroup_barriers": 1, "subgroup_barriers": 0},
    "live.spvasm": {"subgroup_ops": 1, "barriers": 2, "control_barriers": 1, "memory_barriers": 1,
                    "workgroup_barriers": 1, "subgroup_barriers": 0},
    "plain.spvasm": {"subgroup_ops": 0, "barriers": 0, "control_barriers": 0, "memory_barriers": 0,
                     "workgroup_barriers": 0, "subgroup_barriers": 0},
}
ROWS = {
    "base.spvasm": {**COMMON, "subgroup ops": 1, "control barriers (1 workgroup, 0 subgroup)": 1, "memory barriers": 1},
    "sync.spvasm": {**COMMON, "subgroup ops": 1, "control barriers (1 workgroup, 2 subgroup)": 3, "memory barriers": 2},
    "ops.spvasm": {**COMMON, "subgroup ops": 2, "control barriers (1 workgroup, 0 subgroup)": 1, "memory barriers": 1},
    "live.spvasm": {**COMMON, "subgroup ops": 1, "control barriers (1 workgroup, 0 subgroup)": 1, "memory barriers": 1},
    "plain.spvasm": {**COMMON, "subgroup ops": 0, "control barriers (0 workgroup, 0 subgroup)": 0,
                     "memory barriers": 0},
}

MIXES = ("base.spvasm", "sync.spvasm", "ops.spvasm", "live.spvasm", "plain.spvasm")


def read(name, **form):
    return {"paths": [name], **form}


def diff(after, gate, percent="5"):
    return {"--diff": ["base.spvasm", after], gate: percent, "--out": "out.json"}


# (what is typed into the form, exit code, part of the error)
READS = tuple((read(name, **form), 0, "") for form in FORMS for name in MIXES) + (
    (read("torn.spvasm"), 2, "nothing to report on. torn.spvasm: unrecognized receipt format"),
    (read("torn.spvasm", **{"--json": True}), 2, "nothing to report on. torn.spvasm: unrecognized receipt format"),
    (read("missing.spvasm"), 2, "nothing to report on. missing.spvasm: parser failed: [Errno 2] No such file"),
)
DIFFS = tuple((diff(after, gate), 0, "") for gate in ("--ci-gate", "--counter-gate") for after in MIXES) + tuple(
    (diff(after, gate), 2, why) for gate in ("--ci-gate", "--counter-gate") for after, why in (
        ("torn.spvasm", "--diff after: no attribution rows parsed"),
        ("missing.spvasm", "--diff: no such file: missing.spvasm"),
    ))


class SpirvOpMixExitParity(unittest.TestCase):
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
                        # a diff that was judged leaves its evidence, and a refused run leaves no file
                        self.assertEqual(in_shell[3] is not None, code != 2)
                    ends.append(in_shell)
        return ends

    def test_an_op_mix_ends_alike_in_each_form_of_the_output(self):
        """The code is about the receipt, so no form of the report may change it."""
        self.alike(READS)

    def test_the_op_mix_is_reported_whatever_its_size(self):
        ends = self.alike([(read(name, **{"--json": True}), 0, "") for name in MIXES])
        self.assertEqual(len(ends), len(MIXES))
        for name, end in zip(MIXES, ends):
            with self.subTest(kernel=name):
                report = json.loads(end[1])
                kernel, = report["kernels"]
                self.assertEqual(kernel["counters"], COUNTS[name])
                self.assertEqual({row["label"]: row["value"] for row in report["compile"]}, ROWS[name])
        base, plain = (json.loads(end[1]) for end in (ends[0], ends[-1]))
        self.assertEqual((base["kernels"][0]["register_pressure"]["peak_live_ids"],
                          base["kernels"][0]["register_pressure"]["live_across_barrier"]), (2, 2))
        self.assertEqual(base["kernels"][0]["warnings"], ["live-across-barrier"])
        self.assertEqual((plain["kernels"][0]["register_pressure"]["peak_live_ids"],
                          plain["kernels"][0]["register_pressure"]["live_across_barrier"]), (2, 0))
        self.assertNotIn("warnings", plain["kernels"][0])

    def test_an_op_mix_never_trips_a_diff_gate(self):
        """More barriers, more subgroup math or longer live ranges are a report, never a gate failure."""
        self.alike(DIFFS)

    def test_a_diff_reports_the_op_mix_it_compared(self):
        ends = self.alike([(diff(after, "--counter-gate"), 0, "") for after in
                           ("sync.spvasm", "ops.spvasm", "plain.spvasm")])
        sync, ops, plain = (json.loads(end[3]) for end in ends)
        self.assertEqual([(row["counter"], row["before"], row["after"], row["change"]) for row in sync["kernel_counters"]["rows"]],
                         [("barriers", 2, 5, "changed"), ("control_barriers", 1, 3, "changed"),
                          ("memory_barriers", 1, 2, "changed"), ("subgroup_barriers", 0, 2, "changed")])
        self.assertEqual([(row["counter"], row["before"], row["after"], row["change"]) for row in ops["kernel_counters"]["rows"]],
                         [("subgroup_ops", 1, 2, "changed")])
        self.assertEqual(sync["kernel_counters"]["gate_worst"], None)
        self.assertEqual(ops["kernel_counters"]["gate_worst"], None)
        self.assertEqual((plain["kernel_counters"]["compared"], plain["kernel_counters"]["gate_worst"]), (1, None))
        self.assertTrue(all(row["change"] == "changed" for row in plain["kernel_counters"]["rows"]))


if __name__ == "__main__":
    unittest.main()
