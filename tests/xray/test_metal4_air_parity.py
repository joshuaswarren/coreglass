"""G12: `xray` on Metal 4 AIR ends with the same exit code in the app as in a shell, and its static metrics never decide the code.

tests/xray/test_metal_air_metrics.py has the numbers. Here both inputs run from the form of the app and as their own process:
textual AIR through --metal-air-cert, and a metal-xray profile as a receipt. The text, the error and the written file must be
the same too.
"""
import json
import tempfile
import unittest
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui
from xray.test_metal_air_metrics import AIR, MATRIX, PROFILE, RATIO, STALLS, TENSOR

from coreglass.__main__ import build_parser

KERNEL = "fixture_moe_gemm"
# metric -> value in base.json and in worse.json
METRICS = {MATRIX: (2.0, 0.0), TENSOR: (0.2857, 2.2857), STALLS: (7, 70), RATIO: (2.8889, 0.7302)}


def profile(**air):
    doc = json.loads(PROFILE.read_text())
    doc["air_profile"].update({"metal_std": "metal4.0", **air})
    return json.dumps(doc).encode()


FILES = {
    "kernel.ll": AIR.encode(),
    "stalled.ll": AIR.replace("  ret void", "  call void @air.wg.barrier(i32 2, i32 1)\n" * 50 + "  ret void").encode(),
    "fast.ll": AIR.replace("fadd ", "fadd fast ").encode(),
    # a second definition of @tile, so no count of it can be trusted
    "twice.ll": (AIR + "define void @tile(ptr %p) {\n  ret void\n}\n").encode(),
    "empty.ll": b"",
    "base.json": profile(),
    # each of the four metrics is far from base.json, and nothing that a gate reads is
    "worse.json": profile(metal4_tensor_ops=32, barriers_total=70, barriers_in_loop=60, loop_fp32_ops=0, loop_fp16_bf16_ops=24),
    "uncounted.json": profile(mma_ops=None, metal4_tensor_ops=None, barriers_total=None, loop_fp32_ops=None),
    "registers.json": profile(est_live_regs_32b=192),
    "torn.json": profile()[:900],
}
FORMS = ({}, {"--json": True}, {"--summary": True}, {"--term": True})


def cert(*files, **more):
    return {"--metal-air-cert": list(files), "--out": "out.json", **more}


def diff(after, gate, percent="5"):
    return {"--diff": ["base.json", after], gate: percent, "--out": "out.json"}


# (what is typed into the form, exit code, part of the error)
CERTS = (
    (cert("kernel.ll"), 0, ""),
    (cert("stalled.ll"), 0, ""),  # many potential stalls are no finding
    (cert("twice.ll"), 0, ""),
    (cert("fast.ll"), 1, ""),  # a finding is in the report, not in the error
    (cert("empty.ll"), 1, ""),
    (cert("kernel.ll", "fast.ll"), 1, ""),  # one bad file is enough
    (cert("missing.ll"), 2, "metal-air-cert: no such file: missing.ll"),
    (cert("fast.ll", "missing.ll"), 2, "metal-air-cert: no such file: missing.ll"),
    (cert("kernel.ll", **{"--ci-gate": "5"}), 2, "--metal-air-cert cannot be combined with"),
    (cert("kernel.ll", **{"--diff": ["base.json", "worse.json"]}), 2, "--metal-air-cert cannot be combined with"),
)
DIFFS = tuple((diff(after, gate), code, reason) for gate in ("--ci-gate", "--counter-gate") for after, code, reason in (
    ("base.json", 0, ""),
    ("worse.json", 0, ""),
    ("uncounted.json", 0, ""),
    ("torn.json", 2, "--diff after: no attribution rows parsed"),
    ("missing.json", 2, "--diff: no such file: missing.json"),
)) + (
    # the gates do work on these profiles: registers are a counter, and the metrics are not
    (diff("registers.json", "--counter-gate"), 3, f"counter-gate: '{KERNEL}' registers 96 -> 192"),
    (diff("registers.json", "--counter-gate", "150"), 0, ""),
)


class Metal4AIRExitParity(unittest.TestCase):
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
                        # a failed check leaves its evidence, and a refused run leaves no file
                        self.assertEqual(in_shell[3] is not None, code != 2)
                    ends.append(in_shell)
        return ends

    def test_a_certification_ends_alike(self):
        self.alike(CERTS)

    def test_a_certification_reports_the_metrics_whatever_its_code(self):
        names = ("kernel.ll", "stalled.ll", "fast.ll", "twice.ll")
        ends = self.alike([(cert(name, **{"--json": True}), int(name == "fast.ll"), "") for name in names])
        self.assertEqual(len(ends), len(names))
        kernel, stalled, fast, twice = (json.loads(end[3])["units"][0]["instruction_mix"] for end in ends)
        tile = kernel["tile"]
        self.assertEqual((tile["simdgroup_matrix_density"], tile["tensor_op_density"], tile["alu_to_memory_ratio"]),
                         (0.25, 0.25, 1.0))
        self.assertEqual(tile["threadgroup_barrier_stall_sites"], 2)
        self.assertEqual(stalled["tile"]["threadgroup_barrier_stall_sites"], 102)  # 50 more in tile, 50 more in its helper
        self.assertEqual(fast, kernel)
        self.assertEqual(twice, {})

    def test_a_profile_ends_alike_in_each_form_of_the_output(self):
        self.alike([({"paths": [name], **form}, code, reason) for form in FORMS for name, code, reason in (
            ("base.json", 0, ""), ("worse.json", 0, ""), ("uncounted.json", 0, ""),
            ("torn.json", 2, "nothing to report on. torn.json: "))])

    def test_a_profile_reports_the_metrics_on_both_sides(self):
        names = ("base.json", "worse.json", "uncounted.json")
        ends = self.alike([({"paths": [name], "--json": True}, 0, "") for name in names])
        self.assertEqual(len(ends), len(names))
        base, worse, uncounted = ({row["label"].removeprefix(f"{KERNEL}: "): row["value"]
                                   for row in json.loads(end[1])["compile"]} for end in ends)
        for metric, (before, after) in METRICS.items():
            with self.subTest(metric=metric):
                self.assertAlmostEqual(base[metric], before, places=4)
                self.assertAlmostEqual(worse[metric], after, places=4)
                self.assertNotIn(metric, uncounted)

    def test_a_diff_of_two_profiles_ends_alike(self):
        self.alike(DIFFS)


if __name__ == "__main__":
    unittest.main()
