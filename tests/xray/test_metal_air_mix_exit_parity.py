"""G12: the per-kernel Metal 4 AIR instruction mix ends with the same exit code in the app as in a shell.

`coreglass xray` reports the mix three ways: `units[].instruction_mix` for textual AIR given to `--metal-air-cert`, the sites
per kernel of textual AIR given as a receipt, and the simdgroup_matrix / Metal 4 tensor-op density, barrier-stall and
ALU-to-memory rows of a metal-xray profile. The numbers are in tests/xray/test_metal_air_metrics.py,
tests/xray/test_metal_air.py and tests/xray/test_metal4_air_parity.py. Here every run of each shape goes
out twice — from the form of the app (POST /api/tools/run) and as its own process — and the two must end with the same code,
the same text, the same error and the same file. The mix itself never decides the code: only a finding, an input that does
not parse, or a counter a gate reads does.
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
from xray.test_metal_air_metrics import AIR, PROFILE

from coreglass import xray
from coreglass.__main__ import build_parser

KERNEL = "fixture_moe_gemm"
# mix metric -> its value in a profile of a kernel that is half SIMD-group MMA, and in one whose compute path flipped
MIX = {
    "simdgroup_matrix density": (2.0, 2.2857142857142856),
    "Metal 4 tensor-op density": (4 / 14, 0.0),
    "potential threadgroup barrier stalls": (7, 7),
    "loop ALU-to-memory ratio": (2.888888888888889, 3.5555555555555554),
}
# the AIR-profile fields that `--counter-gate` reads as kernel counters, and that the mix does not
COUNTERS = ("est_live_regs_32b", "spill_bytes", "spill_stores", "spill_loads", "pso_max_threads_per_tg",
            "pso_static_tg_bytes", "static_tg_bytes", "private_alloca_bytes", "barriers_total",
            "disjoint_tg_peak_bytes")

MMA = "call void @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32()"
TENSOR = "call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32()"
BARRIER = "  call void @air.wg.barrier(i32 2, i32 1)\n"


def receipt(drop=(), **air):
    """A metal-xray analyze receipt with the fields `drop` taken out of its AIR profile and `air` set in it."""
    doc = json.loads(PROFILE.read_text())
    shape = doc["air_profile"]
    for key in drop:
        shape.pop(key, None)
    shape.update({"metal_std": "metal4.0", **air})
    return json.dumps(doc).encode()


def profile(**air):
    return receipt(**air)


def mix_rows(**air):
    """The same receipt with every counter stripped: the mix is reported and a gate has nothing of its own to read."""
    return receipt(COUNTERS, **{"mma_ops": 32, "metal4_tensor_ops": 4, "loop_fp32_ops": 40,
                                "loop_fp16_bf16_ops": 120, **air})


FILES = {
    # textual AIR: the mix per kernel, one state of the compute path at a time
    "simd.ll": AIR.encode(),
    "tensor.ll": AIR.replace(MMA, TENSOR, 1).encode(),
    "stalled.ll": AIR.replace("  ret void", BARRIER * 50 + "  ret void").encode(),
    "fast.ll": AIR.replace("fadd ", "fadd fast ").encode(),  # a finding, and the mix is still reported
    "torn.ll": AIR[:AIR.index("  store float %b")].encode(),
    "twice.ll": (AIR + "define void @tile(ptr %p) {\n  ret void\n}\n").encode(),  # no count of @tile is trusted
    "plain.ll": AIR.replace("!air.kernel = !{!0, !1}\n", "").encode(),
    "empty.ll": b"",
    # whole functions, and a kernel list that cannot be trusted: a kernel left out must not read as one without sites
    "gone.ll": AIR.replace("ptr @tile", "ptr @gone").encode(),
    "list.ll": AIR.replace("!{!0, !1}", "!{!0, null}").encode(),
    "bytes.ll": b"\xff\xfe!air.kernel\x00\x80",
    # metal-xray analyze: the mix rows a profile carries per kernel
    "simd.json": profile(),
    "flip.json": profile(mma_ops=32, metal4_tensor_ops=0, loop_fp32_ops=200, loop_fp16_bf16_ops=2),
    "regs.json": profile(est_live_regs_32b=192),  # a counter, not the mix
    # only the mix, and no counter for a gate to read
    "mix-before.json": mix_rows(),
    "mix-after.json": mix_rows(mma_ops=8, metal4_tensor_ops=8, loop_fp32_ops=400),
    "torn.json": profile()[:900],
}
# textual AIR that names no complete set of kernels: as a receipt, each is refused whole
MALFORMED = ("torn.ll", "twice.ll", "plain.ll", "empty.ll", "gone.ll", "list.ll", "bytes.ll")
UNREADABLE = "unrecognized receipt format"
FORMS = ({}, {"--json": True}, {"--term": True}, {"--json": True, "--out": "out.json"})


def cert(*files, **more):
    return {"--metal-air-cert": list(files), **more}


def diff(before, after, gate, percent="0"):
    return {"--diff": [before, after], gate: percent, "--out": "out.json"}


# (file, what is typed into the form in the plain form, exit code, part of the error, whether --out writes a file)
CERTS = (
    ("simd.ll", cert("simd.ll"), 0, "", True),
    ("tensor.ll", cert("tensor.ll"), 0, "", True),
    ("stalled.ll", cert("stalled.ll"), 0, "", True),  # 100 potential stall sites are no finding
    ("twice.ll", cert("twice.ll"), 0, "", True),
    ("plain.ll", cert("plain.ll"), 0, "", True),  # no kernel line, so no mix and nothing to fail
    ("fast.ll", cert("fast.ll"), 1, "", True),  # a finding, which is in the report and not in the error
    ("torn.ll", cert("torn.ll"), 1, "", True),
    ("empty.ll", cert("empty.ll"), 1, "", True),
    # a file that is not there is refused, so no run of it and no file written
    ("missing.ll", cert("missing.ll"), 2, "metal-air-cert: no such file: missing.ll", False),
)
# (what is typed into the form, exit code, part of the error, whether --out writes a file)
MORE = (
    (cert("simd.ll", "tensor.ll"), 0, "", True),  # one run, two kernels
    (cert("tensor.ll", "fast.ll"), 1, "", True),  # one bad file is enough
    (cert("missing.ll"), 2, "metal-air-cert: no such file: missing.ll", False),
    (cert("fast.ll", "missing.ll"), 2, "metal-air-cert: no such file: missing.ll", False),
    # a mix is a static report of its own: nothing else may be asked of the same run
    (cert("simd.ll", **{"--ci-gate": "0"}), 2, "--metal-air-cert cannot be combined with", False),
    (cert("simd.ll", **{"--summary": True}), 2, "--metal-air-cert cannot be combined with", False),
    (cert("simd.ll", **{"--compare": True}), 2, "--metal-air-cert cannot be combined with", False),
)
# (what is typed into the form, exit code, part of the error, whether --out writes a file)
READS = (
    ({"paths": ["simd.json"]}, 0, "", True),
    ({"paths": ["flip.json"]}, 0, "", True),
    ({"paths": ["regs.json"]}, 0, "", True),
    ({"paths": ["mix-before.json"]}, 0, "", True),
    # a read that reports nothing still leaves the empty report in its file
    ({"paths": ["torn.json"]}, 2, "nothing to report on. torn.json: ", True),
    ({"paths": ["missing.json"]}, 2, "nothing to report on. missing.json: ", True),
    # textual AIR is a receipt too: it is read for its sites, and only --metal-air-cert judges its fast math
    *(({"paths": [name]}, 0, "", True) for name in ("simd.ll", "tensor.ll", "stalled.ll", "fast.ll")),
    *(({"paths": [name]}, 2, f"nothing to report on. {name}: {UNREADABLE}", True) for name in MALFORMED),
    ({"paths": ["missing.ll"]}, 2, "nothing to report on. missing.ll: ", True),
    ({"paths": ["torn.ll", "simd.ll"]}, 0, "", True),  # one file reads, and the other is named as skipped
    ({"paths": ["torn.ll", "list.ll"]}, 2, "nothing to report on. ", True),
)
GATES = (
    (diff("simd.json", "flip.json", "--ci-gate"), 0, "", True),  # a flipped compute path is no regression
    (diff("mix-before.json", "mix-after.json", "--ci-gate"), 0, "", True),  # nor is a kernel body that changed
    # the mix is no kernel counter: a pair that differs only in it leaves this gate nothing to read, and it fails closed
    (diff("mix-before.json", "mix-after.json", "--counter-gate"), 3,
     "counter-gate: matched kernels have no shared numeric counters", True),
    # registers are a counter: the same kernel then fails the gate, and the mix never enters its sentence
    (diff("simd.json", "regs.json", "--counter-gate"), 3, f"counter-gate: '{KERNEL}' registers 96 -> 192", True),
    (diff("simd.json", "regs.json", "--counter-gate", "150"), 0, "", True),
    (diff("simd.json", "regs.json", "--ci-gate"), 0, "", True),  # a register proxy is no timed row either
    (diff("simd.json", "torn.json", "--ci-gate"), 2, "--diff after: no attribution rows parsed", False),
    ({"--diff": ["missing.json", "simd.json"]}, 2, "--diff: no such file: missing.json", False),
    # textual AIR: a kernel that moved from SIMD-group MMA to matmul2d has changed, and no gate calls that worse
    *((diff("simd.ll", "tensor.ll", gate), 0, "", True) for gate in ("--ci-gate", "--counter-gate")),
    # a side that does not read is refused by either gate, on whichever side it is
    *((diff("simd.ll", name, gate), 2, f"--diff after: no attribution rows parsed ({UNREADABLE})", False)
      for name in MALFORMED for gate in ("--ci-gate", "--counter-gate")),
    (diff("torn.ll", "simd.ll", "--counter-gate"), 2, f"--diff before: no attribution rows parsed ({UNREADABLE})", False),
    (diff("simd.ll", "missing.ll", "--counter-gate"), 2, "--diff: no such file: missing.ll", False),
)


class MetalAIRMixExitParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = build_parser()

    def alike(self, cases, files=FILES):
        """Run each case on both sides and compare the code, the text, the error and the file out.json.

        Each case is (what is typed into the form, exit code, part of the error, whether --out writes a file). Return what
        the shell gave."""
        ends = []
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for values, code, reason, out in cases:
                with self.subTest(values=values):
                    in_app, in_shell = app_runs.both(app, port, self.parser, Path(tmp), files, "xray", values)
                    self.assertEqual(in_app, in_shell, in_shell[2])
                    self.assertEqual((in_app[0], in_shell[0]), (code, code), in_shell[2])
                    self.assertIn(reason, in_shell[2])
                    if not reason:
                        self.assertEqual(in_shell[2], "")
                    if "--out" in values:
                        self.assertEqual(in_shell[3] is not None, out, in_shell[1])
                    ends.append(in_shell)
        self.assertEqual(len(ends), len(cases))
        return ends

    def test_an_air_file_ends_alike_in_each_form_of_the_output(self):
        self.assertEqual(len({name for name, *_ in CERTS}), len(CERTS))
        self.alike([({**values, **form}, code, reason, out)
                    for form in FORMS for _, values, code, reason, out in CERTS])

    def test_a_mix_that_is_refused_or_combined_ends_alike(self):
        self.alike(MORE)

    def test_the_mix_is_reported_once_per_kernel_on_both_sides(self):
        # without this the codes could be those of any reader that stops at the first function
        names = ("simd.ll", "tensor.ll", "stalled.ll", "twice.ll", "plain.ll")
        ends = self.alike([(cert(name, **{"--json": True, "--out": "out.json"}), 0, "", True) for name in names])
        mixes = []
        for end in ends:
            report = json.loads(end[3])
            self.assertEqual(report["schema"], "coreglass/metal-air-cert/v1")
            self.assertEqual(report, json.loads(end[1]))  # the file is the report that was printed
            mixes.append(report["units"][0]["instruction_mix"])
        simd, tensor, stalled, twice, plain = mixes
        self.assertEqual(set(simd), {"tile", "copy"})
        self.assertEqual({key: value for key, value in simd["tile"].items() if key != "prov"}, {
            "simdgroup_matrix_ops": 1, "tensor_ops": 1,
            "simdgroup_matrix_density": 0.25, "tensor_op_density": 0.25,
            "threadgroup_barrier_stall_sites": 2, "alu_ops": 2, "memory_ops": 2, "alu_to_memory_ratio": 1.0})
        self.assertEqual({key: value for key, value in simd["copy"].items() if key != "prov"}, {
            "simdgroup_matrix_ops": 0, "tensor_ops": 0,
            "simdgroup_matrix_density": None, "tensor_op_density": None,
            "threadgroup_barrier_stall_sites": 0, "alu_ops": 0, "memory_ops": 2, "alu_to_memory_ratio": 0.0})
        # the same kernel with one call swapped: the tensor sites and their density move, and nothing else does
        self.assertEqual(tensor["tile"]["simdgroup_matrix_ops"], 0)
        self.assertEqual(tensor["tile"]["tensor_ops"], 2)
        self.assertEqual(tensor["tile"]["tensor_op_density"], 0.5)
        moves = ("simdgroup_matrix_ops", "tensor_ops", "simdgroup_matrix_density", "tensor_op_density")
        self.assertEqual({key: value for key, value in tensor["tile"].items() if key not in moves},
                         {key: value for key, value in simd["tile"].items() if key not in moves})
        self.assertEqual(tensor["copy"], simd["copy"])
        # more barrier sites: a kernel that waits more often, and still no finding
        self.assertEqual((stalled["tile"]["threadgroup_barrier_stall_sites"],
                          stalled["copy"]["threadgroup_barrier_stall_sites"]), (102, 50))
        self.assertEqual(twice, {})  # a definition counted twice would be a made-up number
        self.assertEqual(plain, {})

    def test_a_finding_reports_the_mix_and_still_ends_with_1(self):
        ends = self.alike([(cert(name, **{"--json": True, "--out": "out.json"}), code, "", True)
                           for name, code in (("fast.ll", 1), ("simd.ll", 0))])
        fast, simd = (json.loads(end[3]) for end in ends)
        self.assertEqual([finding["kind"] for finding in fast["findings"]], ["fast_math_flag"])
        self.assertEqual(fast["units"][0]["instruction_mix"], simd["units"][0]["instruction_mix"])

    def test_a_mix_ends_alike_in_the_text_and_the_terminal(self):
        simd, tensor, stalled = (end[1] for end in self.alike(
            [(cert(name), 0, "", False) for name in ("simd.ll", "tensor.ll", "stalled.ll")]))
        for part in ("metal air cert: 1 file(s)", "simd.ll (pre-emitted IR)", "kernels=2",
                     "tile (static): simdgroup_matrix=25.0%, tensor=25.0% of compute sites",
                     "copy (static): simdgroup_matrix=not captured", "ALU/memory=1", "no findings"):
            self.assertIn(part, simd)
        self.assertIn("tile (static): simdgroup_matrix=0.0%, tensor=50.0% of compute sites", tensor)
        self.assertIn("102 potential threadgroup barrier stalls", stalled)

    def test_a_profile_of_the_mix_ends_alike_in_each_form_of_the_output(self):
        # every profile of FILES is read by a case of this suite, so none can quietly stop being covered
        read = {path for values, *_ in READS + GATES for path in values.get("paths") or values.get("--diff") or ()}
        self.assertEqual(sorted(name for name in FILES if name.endswith(".json")),
                         sorted(name for name in FILES if name.endswith(".json") and name in read))
        self.alike([({**values, **form}, code, reason, out) for form in FORMS
                    for values, code, reason, out in READS])

    def test_a_profile_reports_the_same_mix_twice(self):
        ends = self.alike([({"paths": [name], "--json": True, "--out": "out.json"}, 0, "", True)
                           for name in ("simd.json", "flip.json", "regs.json")])
        simd, flip, regs = ({row["label"].removeprefix(f"{KERNEL}: "): row["value"]
                             for row in json.loads(end[3])["compile"]} for end in ends)
        for metric, (before, after) in MIX.items():
            with self.subTest(metric=metric):
                self.assertAlmostEqual(simd[metric], before, places=6)
                self.assertAlmostEqual(flip[metric], after, places=6)
                self.assertAlmostEqual(regs[metric], before, places=6)  # a register count moved, the mix did not

    def test_a_textual_air_receipt_reports_the_same_sites_twice(self):
        # the codes alone would also hold for a reader that takes the file and counts nothing
        ends = self.alike([({"paths": [name], "--json": True, "--out": "out.json"}, 0, "", True)
                           for name in ("simd.ll", "tensor.ll")])
        for end, (mma, tensor) in zip(ends, ((1, 1), (0, 2))):
            report = json.loads(end[3])
            self.assertEqual((report["tools"], report["skipped"]), (["metal:air-mix"], []))
            kernels = {row["kernel"]: row["counters"] for row in report["kernels"]}
            self.assertEqual(kernels, {
                "tile": {"air_simd_mma": mma, "air_matmul2d": tensor, "air_multiply_adds": 1, "air_fp_ops": 1,
                         "air_loads": 1, "air_stores": 1},
                "copy": dict.fromkeys(("air_simd_mma", "air_matmul2d", "air_multiply_adds", "air_fp_ops", "air_loads",
                                       "air_stores"), 0)})

    def test_a_malformed_air_receipt_reports_no_kernel_and_names_itself(self):
        ends = self.alike([({"paths": [name], "--json": True}, 2, f"nothing to report on. {name}: {UNREADABLE}", False)
                           for name in MALFORMED])
        for name, end in zip(MALFORMED, ends):
            with self.subTest(receipt=name):
                report = json.loads(end[1])
                self.assertEqual((report["tools"], report["compile"], report.get("kernels") or []), ([], [], []))
                self.assertEqual([row["src"] for row in report["skipped"]], [name])

    def test_the_mix_never_decides_the_code_of_a_gate(self):
        # --term is the other form a gate takes; --json and --summary are refused beside --diff
        ends = self.alike([({**values, **form}, code, reason, out)
                           for form in ({}, {"--term": True}) for values, code, reason, out in GATES])
        ends = ends[:len(GATES)]  # the plain form of each case, in the order of GATES
        # the pair that differs only in the mix still reports both rows, and the gate that reads no counter is what fails
        self.assertIn("counter-gate: matched kernels have no shared numeric counters", ends[2][2])
        self.assertEqual(ends[0][0], 0)

    def test_the_mix_of_a_stripped_profile_is_still_reported(self):
        before, after = ({row["label"].removeprefix(f"{KERNEL}: "): row["value"]
                          for row in json.loads(end[3])["compile"]}
                         for end in self.alike([({"paths": [name], "--json": True, "--out": "out.json"}, 0, "", True)
                                                for name in ("mix-before.json", "mix-after.json")]))
        self.assertEqual((before["simdgroup_matrix density"], after["simdgroup_matrix density"]), (2.0, 0.0))
        self.assertAlmostEqual(before["Metal 4 tensor-op density"], 4 / 14, places=6)
        self.assertAlmostEqual(after["Metal 4 tensor-op density"], 8 / 14, places=6)

    def test_the_ingest_endpoint_takes_a_mix_receipt_only_when_the_shell_ends_with_0(self):
        # the shell's own code is the expectation, so a regression in both sides together still shows
        names = ("simd.json", "flip.json", "mix-after.json", "torn.json", "missing.json", "simd.ll",
                 "missing.ll", *MALFORMED)
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            app_runs.put(Path(tmp), FILES)
            codes = {}
            for name in names:
                with self.subTest(receipt=name):
                    path = Path(tmp) / name
                    shell = subprocess.run([sys.executable, "-m", "coreglass", "xray", str(path)],
                                           cwd=app_runs.ROOT, stdin=subprocess.DEVNULL,
                                           capture_output=True, text=True, timeout=120, check=False)
                    codes[name] = shell.returncode
                    query = urllib.parse.urlencode({"path": path})
                    status, answer = gui.call(port, f"/api/xray/ingest?{query}", {}, {app_runs.KEY: app.key})
                    self.assertEqual(status, 400 if shell.returncode else 200, answer)
            # the codes are the ones this suite holds the CLI and the app form to, and the mix profiles read
            self.assertEqual(codes, {"simd.json": 0, "flip.json": 0, "mix-after.json": 0,
                                     "torn.json": 2, "missing.json": 2, "simd.ll": 0, "missing.ll": 2,
                                     **dict.fromkeys(MALFORMED, 2)})
            # the receipts that read were kept, and no refused file was
            self.assertEqual(sorted(f["name"] for f in app.xray_receipts()["files"]),
                             ["flip.json", "mix-after.json", "simd.json", "simd.ll"])

    def test_a_saved_receipt_reads_the_same_mix_in_this_process(self):
        for name in ("simd.json", "mix-before.json"):
            with self.subTest(receipt=name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / name
                path.write_bytes(FILES[name])
                report = xray.ingest([path])
            self.assertEqual(report["tools"], ["metal-xray:analyze"])
            rows = {row["label"].removeprefix(f"{KERNEL}: "): row["value"] for row in report["compile"]}
            # the barrier-stall row needs a barrier count, which the stripped profile no longer carries
            self.assertEqual("potential threadgroup barrier stalls" in rows, name == "simd.json", name)
            for metric, (before, _) in MIX.items():
                if metric in rows:
                    with self.subTest(metric=metric):
                        self.assertAlmostEqual(rows[metric], before, places=6)


if __name__ == "__main__":
    unittest.main()
