"""G12: `xray` on the instruction counts of a plain SPIR-V compute shader ends with the same exit code in the app as in a shell.

This is the general reader (`vulkan:spirv`: subgroup ops, barriers, lane fill). test_spirv_coopmat_exit_parity.py has the
reader of cooperative matrices, and tests/test_xray_spirv.py has the numbers. Each shader runs from the form of the app
(POST /api/tools/run) and as its own process, and the text, the error and the written file must be the same too.

Only this reader needs `spirv-dis` for a binary. PATH is replaced here, so the runs do not depend on what is installed.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

import test_app_cli_runs as app_runs
import test_gui_parity as gui
from test_xray_coopmat import ASM as COOPMAT
from test_xray_spirv import ASM

from coreglass import xray
from coreglass.__main__ import build_parser

REPORT = "saved.json"
PIPELINE = {"stage": "compute", "module": "tile.spv", "compile_ms": 7, "spirv": ASM, "subgroup_size": 16}
FILES = {
    "ops.spvasm": ASM.encode(),
    # one more memory barrier and one subgroup barrier
    "busy.spvasm": ASM.replace("OpReturn", "OpMemoryBarrier %wg %sem\nOpControlBarrier %sg %wg %sem\nOpReturn").encode(),
    # findings are flags in the report, and no failed run
    "partial.spvasm": ASM.replace("OpDecorate", "OpExecutionMode %main SubgroupSize 128\nOpDecorate").encode(),
    "spec.spvasm": ASM.replace("%wg = OpConstant", "%wg = OpSpecConstant").encode(),
    "compile.json": json.dumps({"schema": "vulkan-compile-stats/1", "pipelines": [PIPELINE]}).encode(),
    "coopmat.spvasm": COOPMAT.encode(),
    "torn.spvasm": ASM.replace("OpFunctionEnd", "").encode(),
    "bad-barrier.spvasm": ASM.replace("OpControlBarrier %wg", "OpControlBarrier").encode(),
    "fragment.spvasm": ASM.replace("GLCompute", "Fragment").encode(),
    "ops.spv": b"\x03\x02\x23\x07" + bytes(16),  # the stand-in for spirv-dis answers with ASM
}
# receipt -> exit code of the plain read, without a spirv-dis
READS = {"ops.spvasm": 0, "busy.spvasm": 0, "partial.spvasm": 0, "spec.spvasm": 0, "compile.json": 0,
         "torn.spvasm": 2, "bad-barrier.spvasm": 2, "fragment.spvasm": 2, "ops.spv": 2}
FORMS = ({}, {"--json": True}, {"--summary": True}, {"--term": True}, {"--json": True, "--out": "out.json"})
# (what is typed into the form, exit code, part of the error)
OTHERS = (
    ({"paths": ["torn.spvasm", "ops.spvasm"]}, 0, ""),  # one good shader is enough
    ({"paths": ["ops.spvasm", "coopmat.spvasm"]}, 0, ""),
    ({"paths": ["torn.spvasm", "fragment.spvasm"]}, 2, "nothing to report on"),
    ({"paths": ["missing.spvasm"]}, 2, "missing.spvasm"),
    ({"paths": ["ops.spvasm"], "--matrix-shape": ["9", "17", "5"]}, 2, "requires one cooperative matrix SPIR-V shader"),
)
DIFFS = tuple(({"--diff": ["ops.spvasm", after], gate: "0", "--out": "out.json"}, code, reason)
              for gate, unlike, why in (
    ("--ci-gate", 0, ""),
    # the op mix of a cooperative matrix shader has no kernel counters to hold against these
    ("--counter-gate", 3, "no kernel has counters on both sides"),
) for after, code, reason in (
    ("ops.spvasm", 0, ""),
    ("busy.spvasm", 0, ""),  # more static sites are no regression, not even at 0%
    ("partial.spvasm", 0, ""),
    ("coopmat.spvasm", unlike, why),
    ("torn.spvasm", 2, "--diff after: no attribution rows parsed"),
    ("missing.spvasm", 2, "--diff: no such file: missing.spvasm"),
))


class SpirvOpsExitParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = build_parser()

    def setUp(self):
        self.disassembler(None)

    def disassembler(self, body):
        """Both sides see a PATH with this spirv-dis and nothing else, or with no spirv-dis."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        if body is not None:
            script = Path(tmp.name) / "spirv-dis"
            script.write_text(f"#!{sys.executable}\n{body}\n")
            script.chmod(0o755)
        path = mock.patch.dict(os.environ, {"PATH": tmp.name})
        path.start()
        self.addCleanup(path.stop)

    def alike(self, cases, files=FILES):
        """Run each case on both sides and compare the code, the text, the error and out.json. Return what the shell gave."""
        ends = []
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for values, code, reason in cases:
                with self.subTest(values=values):
                    in_app, in_shell = app_runs.both(app, port, self.parser, Path(tmp), files, "xray", values)
                    self.assertEqual((in_app[0], in_shell[0]), (code, code), in_shell[2])
                    self.assertEqual(in_app, in_shell)
                    self.assertIn(reason, in_shell[2])
                    if not reason:
                        self.assertEqual(in_shell[2], "")
                    ends.append(in_shell)
        self.assertEqual(len(ends), len(cases))
        return ends

    def test_each_shader_ends_alike_in_each_form_of_the_output(self):
        self.alike([({"paths": [name], **form}, code, "nothing to report on" if code else "")
                    for form in FORMS for name, code in READS.items()])

    def test_the_counts_are_in_the_report_that_ends_with_0(self):
        # without this the codes could be those of another reader
        counts = []
        for end in self.alike([({"paths": [name], "--json": True}, 0, "") for name in ("ops.spvasm", "busy.spvasm")]):
            report = json.loads(end[1])
            self.assertEqual(report["tools"], ["vulkan:spirv"])
            kernel, = report["kernels"]
            counts.append(tuple(kernel["counters"][key] for key in ("subgroup_ops", "control_barriers", "memory_barriers")))
        self.assertEqual(counts, [(1, 1, 1), (1, 2, 2)])

    def test_a_binary_ends_alike_with_a_disassembler_without_one_and_with_one_that_fails(self):
        read = {"paths": ["ops.spv"], "--json": True}
        self.alike([(read, 2, "binary SPIR-V needs spirv-dis on PATH")])
        self.disassembler("raise SystemExit(1)")
        self.alike([(read, 2, "spirv-dis failed")])
        self.disassembler(f"import sys\nsys.stdin.buffer.read()\nprint({ASM!r})")
        end, = self.alike([(read, 0, "")])
        kernel, = json.loads(end[1])["kernels"]
        self.assertEqual((kernel["kernel"], kernel["counters"]["barriers"]), ("reduce", 2))

    def test_several_shaders_a_missing_one_and_a_matrix_shape_end_alike(self):
        self.alike(OTHERS)

    def test_a_diff_of_two_shaders_ends_alike(self):
        self.alike(DIFFS)

    def test_a_saved_report_ends_alike_when_it_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            shader = Path(tmp) / "ops.spvasm"
            shader.write_text(ASM)
            report = xray.ingest([shader])
        good = json.dumps(report).encode()
        del report["compile"][0]["value"]
        self.alike([({"--validate": [REPORT]}, 0, "")], {REPORT: good})
        self.alike([({"--validate": [REPORT]}, 1, "")], {REPORT: json.dumps(report).encode()})

    def test_the_ingest_endpoint_takes_a_shader_only_when_the_shell_ends_with_0(self):
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            app_runs.put(Path(tmp), FILES)
            for name, code in READS.items():
                with self.subTest(shader=name):
                    path = Path(tmp) / name
                    shell = subprocess.run([sys.executable, "-m", "coreglass", "xray", str(path)], cwd=app_runs.ROOT,
                                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)
                    query = urllib.parse.urlencode({"path": path})
                    status, answer = gui.call(port, f"/api/xray/ingest?{query}", {}, {app_runs.KEY: app.key})
                    self.assertEqual((shell.returncode, status), (code, 400 if code else 200), answer)
            kept = {file["name"] for file in app.xray_receipts()["files"]}
            self.assertEqual(kept, {name for name, code in READS.items() if code == 0})


if __name__ == "__main__":
    unittest.main()
