"""G12: `xray` on the op mix of a SPIR-V cooperative matrix shader ends with the same exit code in the app as in a shell.

tests/test_xray_coopmat.py has the numbers. Here each shader runs from the form of the app (POST /api/tools/run) and as its
own process, and the text, the error and the written file must be the same too. POST /api/xray/ingest has no exit code: it
must take a shader when the shell ends with 0 and refuse it when the shell does not.
"""
import json
import re
import struct
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui
from test_xray_coopmat import ASM, MMA, binary

from coreglass import xray
from coreglass.__main__ import build_parser


def kernel(order):
    """The binary shader with the execution model of OpenCL. OpEntryPoint is its first instruction."""
    data = bytearray(binary(order))
    if struct.unpack_from(order + "2I", data, 20)[1] != 5:
        raise AssertionError("the shader does not start with OpEntryPoint GLCompute")
    struct.pack_into(order + "I", data, 24, 6)
    return bytes(data)


STORE = "OpCooperativeMatrixStoreKHR %pc %d %zero %n"
REPORT = "saved.json"
FILES = {
    "mix.spvasm": ASM.encode(),
    "little.spv": binary("<"),
    "big.spv": binary(">"),
    # a finding about the mix is a flag in the report, and no failed run
    "no-mma.spvasm": ASM.replace(MMA, "").replace(STORE, "").encode(),
    "no-tile.spvasm": ASM.replace("%k = OpConstant", "%k = OpSpecConstant").encode(),
    # five more MMA sites than mix.spvasm: a far larger share and six times the work
    "heavy.spvasm": ASM.replace(MMA, "\n".join([MMA, *(f"%e{i} = {MMA.split(' = ')[1]}" for i in range(5))])).encode(),
    "torn.spvasm": ASM.replace("OpFunctionEnd", "").encode(),
    "torn.spv": binary("<")[:-8],
    "swapped.spv": b"bad!" + binary("<")[4:],
    "empty.spvasm": b"",
    # Unsupported targets. The op mix is that of Vulkan compute with the KHR extension: not OpenCL, not the older NV extension.
    "kernel.spvasm": ASM.replace("OpEntryPoint GLCompute", "OpEntryPoint Kernel").encode(),
    "kernel-little.spv": kernel("<"),
    "kernel-big.spv": kernel(">"),
    "nv.spvasm": re.sub(r"(CooperativeMatrix\w*)KHR", r"\1NV", ASM).replace("SPV_KHR_", "SPV_NV_").encode(),
}
# shader -> exit code of the plain read
READS = {"mix.spvasm": 0, "little.spv": 0, "big.spv": 0, "no-mma.spvasm": 0, "no-tile.spvasm": 0, "heavy.spvasm": 0,
         "torn.spvasm": 2, "torn.spv": 2, "swapped.spv": 2, "empty.spvasm": 2,
         "kernel.spvasm": 2, "kernel-little.spv": 2, "kernel-big.spv": 2,
         "nv.spvasm": 0}  # the general SPIR-V reader takes it, without an op mix
FORMS = ({}, {"--json": True}, {"--summary": True}, {"--term": True}, {"--json": True, "--out": "out.json"})
SHAPE = {"--matrix-shape": ["9", "17", "5"]}
ONE_SHADER = "--matrix-shape requires one cooperative matrix SPIR-V shader"
# (what is typed into the form, exit code, part of the error)
SHAPES = (
    ({"paths": ["mix.spvasm"], **SHAPE}, 0, ""),
    ({"paths": ["little.spv"], **SHAPE}, 0, ""),
    ({"paths": ["no-mma.spvasm"], **SHAPE}, 0, ""),
    ({"paths": ["no-tile.spvasm"], **SHAPE}, 0, ""),
    ({"paths": ["mix.spvasm"], "--matrix-shape": ["9", "0", "5"]}, 2, "argument --matrix-shape"),
    ({"paths": ["mix.spvasm"], "--matrix-shape": ["9", "17", "4294967296"]}, 2, "three positive 32-bit dimensions"),
    ({"paths": ["mix.spvasm", "little.spv"], **SHAPE}, 2, ONE_SHADER),
    ({"paths": ["torn.spvasm"], **SHAPE}, 2, ONE_SHADER),
    ({"--diff": ["mix.spvasm", "heavy.spvasm"], **SHAPE}, 2, ONE_SHADER),
)
UNSUPPORTED = (
    *(({"paths": [name], **SHAPE}, 2, ONE_SHADER) for name in ("kernel.spvasm", "kernel-little.spv", "kernel-big.spv", "nv.spvasm")),
    ({"paths": ["kernel.spvasm", "mix.spvasm"]}, 0, ""),
    ({"paths": ["kernel.spvasm", "kernel-little.spv"]}, 2, "nothing to report on"),
    ({"--diff": ["mix.spvasm", "kernel.spvasm"]}, 2, "--diff after: no attribution rows parsed"),
    ({"--diff": ["kernel.spvasm", "mix.spvasm"]}, 2, "--diff before: no attribution rows parsed"),
)
MIXED = (
    ({"paths": ["torn.spv", "mix.spvasm"]}, 0, ""),  # one good shader is enough
    ({"paths": ["torn.spv", "torn.spvasm"]}, 2, "nothing to report on"),
    ({"paths": ["missing.spvasm"]}, 2, "missing.spvasm"),
)
DIFFS = tuple(({"--diff": ["mix.spvasm", after], gate: "0", "--out": "out.json"}, code or same, reason or why)
              for gate, same, why in (
    ("--ci-gate", 0, ""),  # static sites are no regression, not even at 0%
    # an op-mix report has no kernel counters, so this gate has nothing to check and fails closed
    ("--counter-gate", 3, "no kernel has counters on both sides"),
) for after, code, reason in (
    ("mix.spvasm", 0, ""),
    ("heavy.spvasm", 0, ""),
    ("no-mma.spvasm", 0, ""),
    ("torn.spvasm", 2, "--diff after: no attribution rows parsed"),
    ("missing.spvasm", 2, "--diff: no such file: missing.spvasm"),
))


class SpirvCoopmatExitParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = build_parser()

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

    def test_the_op_mix_is_in_the_report_that_ends_with_0(self):
        # without this the codes could be those of the general SPIR-V reader, which has no op mix
        names = ("mix.spvasm", "little.spv", "big.spv", "no-mma.spvasm", "heavy.spvasm")
        mixes = []
        for end in self.alike([({"paths": [name], "--json": True}, 0, "") for name in names]):
            report = json.loads(end[1])
            self.assertEqual(report["tools"], ["vulkan:spirv-coopmat"])
            rows = {row["counter"]: row["value"] for row in report["attribution"]}
            mixes.append(tuple(rows[f"coopmat_{op}"] for op in ("load", "store", "mul_add", "length", "mma_pct")))
        self.assertEqual(mixes, [(2, 1, 1, 1, 20), (2, 1, 1, 1, 20), (2, 1, 1, 1, 20), (2, 0, 0, 1, 0), (2, 1, 6, 1, 60)])

    def test_a_problem_shape_ends_alike(self):
        self.alike(SHAPES)

    def test_a_shader_for_an_unsupported_target_ends_alike(self):
        self.alike(UNSUPPORTED)
        # the NV shader ends with 0, so its report must not claim an op mix
        (_, out, *_), = self.alike([({"paths": ["nv.spvasm"], "--json": True}, 0, "")])
        report = json.loads(out)
        self.assertEqual(report["tools"], ["vulkan:spirv"])
        self.assertEqual([row for row in report["attribution"] if row["counter"].startswith("coopmat_")], [])

    def test_several_shaders_and_a_missing_one_end_alike(self):
        self.alike(MIXED)

    def test_a_diff_of_two_mixes_ends_alike(self):
        self.alike(DIFFS)

    def test_a_saved_report_ends_alike_when_it_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            shader = Path(tmp) / "mix.spvasm"
            shader.write_text(ASM)
            report = xray.ingest([shader])
        good = json.dumps(report).encode()
        del report["attribution"][0]["value"]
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
