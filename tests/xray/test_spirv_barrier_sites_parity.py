"""G12: `xray` on the barrier sites of a SPIR-V compute module ends with the same exit code in the app as in a shell.

test_spirv_ops_exit_parity.py has the forms of the output and a module with one entry point. Here the module has two entry
points and a helper, so the sites must be counted per entry point: those of a helper once, however often it is called, and
none for an entry point that reaches no barrier. A barrier that cannot be read ends with 2, never with a lower count.
Exit 2 is also the code of a usage error, so each refusal must name its reason.
"""
import json
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui
from test_xray_spirv import ASM

from coreglass.__main__ import build_parser

CONTROL = "OpControlBarrier %wg %wg %sem"
MEMORY = "OpMemoryBarrier %wg %sem"
HELPER = "OpControlBarrier %sg %wg %sem"
SITES = ASM.replace("OpExecutionMode", 'OpEntryPoint GLCompute %other "copy"\nOpExecutionMode').replace(
    "OpReturn", "%a = OpFunctionCall %void %helper\n%b = OpFunctionCall %void %helper\nOpReturn") + f"""\
%other = OpFunction %void None %fn
%copy = OpLabel
OpReturn
OpFunctionEnd
%helper = OpFunction %void None %fn
%h = OpLabel
{HELPER}
OpReturn
OpFunctionEnd
"""


def edited(old, new):
    if SITES.count(old) != 1:
        raise AssertionError(f"{old!r} is not in the module exactly once")
    return SITES.replace(old, new).encode()


KEYS = ("control_barriers", "memory_barriers", "workgroup_barriers", "subgroup_barriers")
NONE = (0, 0, 0, 0)
# file -> (its bytes, the sites of `reduce` in the order of KEYS). `copy` has none in each of them.
VALID = {
    "sites.spvasm": (SITES.encode(), (2, 1, 1, 1)),
    "swapped.spvasm": (edited(CONTROL, HELPER), (2, 1, 0, 2)),  # the same total, another scope
    "more.spvasm": (edited(CONTROL, "\n".join([CONTROL] * 4)), (5, 1, 4, 1)),
    "text.spvasm": (edited(CONTROL, f"; {CONTROL}"), (1, 1, 0, 1)),  # a comment is no site
    "none.spvasm": (SITES.replace(CONTROL, "").replace(MEMORY, "").replace(HELPER, "").encode(), NONE),
    # the pipeline can override the scope, so the split is absent and not 0
    "spec.spvasm": (edited("%wg = OpConstant", "%wg = OpSpecConstant"), (2, 1, None, None)),
}
MALFORMED = {
    "no-scope.spvasm": edited(CONTROL, "OpControlBarrier"),
    "extra-operand.spvasm": edited(CONTROL, f"{CONTROL} %sem"),
    "no-semantics.spvasm": edited(MEMORY, "OpMemoryBarrier %wg"),
    "helper-barrier.spvasm": edited(HELPER, "OpControlBarrier %sg"),
    "no-helper.spvasm": edited("%helper = OpFunction", "%gone = OpFunction"),
    # a called function without a block says nothing about its barriers, so it is not a function with 0
    "declared-helper.spvasm": edited(f"%h = OpLabel\n{HELPER}\nOpReturn\n", "%p = OpFunctionParameter %uint\n"),
    "no-label.spvasm": edited("%h = OpLabel\n", ""),
    "no-memory-model.spvasm": edited("OpMemoryModel", "; OpMemoryModel"),
}
FILES = {**{name: data for name, (data, _) in VALID.items()}, **MALFORMED,
         "renamed.spvasm": SITES.replace('"reduce"', '"sum"').replace('"copy"', '"move"').encode()}
UNREADABLE = "unrecognized receipt format"
GATES = ("--counter-gate", "--ci-gate")


class SpirvBarrierSitesParity(unittest.TestCase):
    def alike(self, cases):
        """Run each (form values, exit code, part of the error) on both sides, check that code, text, error and out.json
        are the same, and return what the shell gave."""
        parser, ends = build_parser(), []
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for values, code, reason in cases:
                with self.subTest(values=values):
                    in_app, in_shell = app_runs.both(app, port, parser, Path(tmp), FILES, "xray", values)
                    self.assertEqual((in_app[0], in_shell[0]), (code, code), in_shell[2])
                    self.assertEqual(in_app, in_shell)
                    if reason:
                        self.assertIn(reason, in_shell[2])
                    else:
                        self.assertEqual(in_shell[2], "")
                    ends.append(in_shell)
        self.assertEqual(len(ends), len(cases))
        return ends

    def test_a_module_ends_with_0_and_the_sites_of_each_entry_point(self):
        ends = self.alike([({"paths": [name], "--json": True}, 0, "") for name in VALID])
        for (name, (_, sites)), end in zip(VALID.items(), ends):
            with self.subTest(module=name):
                report = json.loads(end[1])
                self.assertEqual((report["tools"], report["skipped"]), (["vulkan:spirv"], []))
                self.assertEqual([(k["kernel"], tuple(k["counters"].get(key) for key in KEYS)) for k in report["kernels"]],
                                 [("reduce", sites), ("copy", NONE)])

    def test_a_barrier_that_cannot_be_read_ends_with_2_and_no_count(self):
        ends = self.alike([({"paths": [name], "--json": True}, 2, f"nothing to report on. {name}: {UNREADABLE}")
                           for name in MALFORMED])
        for name, end in zip(MALFORMED, ends):
            with self.subTest(module=name):
                report = json.loads(end[1])
                self.assertEqual((report.get("kernels", []), len(report["skipped"])), ([], 1))

    def test_a_malformed_module_beside_a_valid_one_is_reported_as_skipped(self):
        end, = self.alike([({"paths": ["no-scope.spvasm", "sites.spvasm"], "--json": True}, 0, "")])
        report = json.loads(end[1])
        skipped, = report["skipped"]
        self.assertIn(UNREADABLE, skipped["error"])
        self.assertEqual([k["kernel"] for k in report["kernels"]], ["reduce", "copy"])

    def test_no_change_of_the_sites_trips_a_gate(self):
        # a site is a place to look at and not a cost, so not even four times as many fail a gate of 0%
        self.alike([({"--diff": ["sites.spvasm", name], gate: "0"}, 0, "") for gate in GATES for name in VALID])

    def test_a_diff_shows_a_barrier_that_moved_to_another_scope(self):
        end, = self.alike([({"--diff": ["sites.spvasm", "swapped.spvasm"], "--compare": True, "--out": "out.json"}, 0, "")])
        self.assertIn("| reduce | Workgroup control barriers | 1 | 0 |", end[3])
        self.assertIn("| reduce | Subgroup control barriers | 1 | 2 |", end[3])
        self.assertNotIn("| reduce | Control barriers |", end[3])

    def test_a_diff_that_compares_no_sites_does_not_pass_the_counter_gate(self):
        unlike = {"--diff": ["sites.spvasm", "renamed.spvasm"], "--counter-gate": "0"}
        self.alike([(unlike, 3, "no kernel has counters on both sides"),
                    *(({"--diff": pair, gate: "0"}, 2, f"--diff {side}: no attribution rows parsed ({UNREADABLE})")
                      for gate in GATES for name in MALFORMED
                      for side, pair in (("before", [name, "sites.spvasm"]), ("after", ["sites.spvasm", name])))])

    def test_the_ingest_endpoint_takes_a_module_only_when_the_shell_ends_with_0(self):
        # POST /api/xray/ingest has no exit code: 200 stands for 0, and 400 for a refusal
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            app_runs.put(Path(tmp), FILES)
            for name in (*VALID, *MALFORMED):
                with self.subTest(module=name):
                    code = 2 if name in MALFORMED else 0
                    path = Path(tmp) / name
                    shell = subprocess.run([sys.executable, "-m", "coreglass", "xray", str(path)], cwd=app_runs.ROOT,
                                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)
                    query = urllib.parse.urlencode({"path": path})
                    status, answer = gui.call(port, f"/api/xray/ingest?{query}", {}, {app_runs.KEY: app.key})
                    self.assertEqual((shell.returncode, status), (code, 400 if code else 200), answer)
            self.assertEqual({file["name"] for file in app.xray_receipts()["files"]}, set(VALID))


if __name__ == "__main__":
    unittest.main()
