"""Shader profiler tests: native-format excerpts plus explicit demo A/B comparisons."""

import csv
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import shader_profile, xray, xray_schema

FIXTURES = Path(__file__).parent / "fixtures"
# Published gfx1201 RX 9070 XT capture, MIT (see fixtures/shader-profile/LICENSE.txt):
# https://github.com/doplxyz/rdna4-gfx1201-tooling-verification/blob/e327cdbf9eee6029de8859dbbe0801452acb8f5b/logs/gl2c_724_profstd/sanity/r_counter_collection.csv
RADEON = FIXTURES / "shader-profile" / "gfx1201-rocprofv3.csv"
# Same benchmark, a separate PMC pass with the original zero-valued counter:
# https://github.com/doplxyz/rdna4-gfx1201-tooling-verification/blob/e327cdbf9eee6029de8859dbbe0801452acb8f5b/logs/gl2c_724_profstd/derived/r_counter_collection.csv
RADEON_FETCH = RADEON.with_name("gfx1201-fetch-zero.csv")
METAL = FIXTURES / "xray" / "metal-counters-gpudebug.json"
KERNEL = "read_f4(HIP_vector_type<float, 4u> const*, float*, unsigned long)"
# Representative llvm-objdump and Apple GPU disassembly excerpts. These are
# parser fixtures, not the machine code that generated the public counters.
AMD_ASM = '''0000000000000100 <read_f4>:
\tglobal_load_b128 v[4:7], v[0:1], off      // 000000000100: EE000000 047C0000
0000000000000108 <label_0001>:
\ts_wait_loadcnt 0x0                       // 000000000108: BFC00000
\tv_dual_add_f32 v0, v1, v2 :: v_dual_mul_f32 v4, v5, v6 // 00000000010C: C8000000
\ts_endpgm                                 // 000000000114: BFB00000
'''
APPLE_ASM = '''    a8: device_load        r6, u0_u1, r8, unsigned
    b0: threadgroup_store  r6, u0, r8, unsigned
    b8: wait               0
    c2: fmadd32            r1, r7, r6, r1
'''
# Real llvm-readelf --notes amdhsa metadata shape: every .args entry has its
# own .name, so only the kernel-level .name may match the symbol check.
AMD_META = '''amdhsa.kernels:
  - .args:
      - .address_space:  global
        .name:           data
        .offset:         0
        .size:           8
      - .address_space:  global
        .name:           out
        .offset:         8
        .size:           8
    .group_segment_fixed_size: 0
    .kernarg_segment_align:    8
    .name:                     read_f4
    .vgpr_spill_count:         {spills}
'''


def _document(folder, baseline, candidate, arch, **fields):
    manifest = folder / "shader-capture.json"
    manifest.write_text(json.dumps({"arch": arch, "baseline": baseline, "candidate": candidate, **fields}))
    return manifest


def _counter_csv(path, fields, *, occupancy, vgprs, elapsed, fetch, dispatch=2):
    head = ["Kernel_Name", "Dispatch_Id", "Agent_Id", "Counter_Name", "Counter_Value", "Start_Timestamp",
            "End_Timestamp", "VGPR_Count", "Scratch_Size"]
    start = 3_200_098_838_431_081
    with path.open("w", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(head)
        for name, value in {"OccupancyPercent": occupancy, "FETCH_SIZE": fetch, **fields}.items():
            writer.writerow((KERNEL, dispatch, "Agent 1", name, value, start, start + elapsed, vgprs, 64))


def make_capture(folder, *, cliff=False):
    """Deterministic stand-in used by app/CLI parity, including its explicit live runner."""
    before = {"kernel": KERNEL, "dispatch": 2, "disassembly": "before-gfx.asm", "counters": "before-gfx.csv",
              "metadata": "before-gfx.yaml", "symbol": "read_f4"}
    after = {"kernel": KERNEL, "dispatch": 2, "disassembly": "after-gfx.asm", "counters": "after-gfx.csv",
             "metadata": "entry-gfx.yaml", "symbol": "read_f4"}
    (folder / before["disassembly"]).write_text(AMD_ASM)
    (folder / before["metadata"]).write_text(AMD_META.format(spills=0))
    (folder / after["disassembly"]).write_text(AMD_ASM.replace(
        "\ts_endpgm", "\tscratch_store_b32 off, v9, off          // 000000000110: E0000000\n\ts_endpgm"))
    (folder / after["metadata"]).write_text(AMD_META.format(spills=2 if cliff else 0))
    _counter_csv(folder / before["counters"], {"VALUBusy": 34, "SQ_WAIT_CNT_ANY_sum": 524288, "MemUnitBusy": 64},
                 occupancy=71, vgprs=96, elapsed=80000, fetch=65536)
    _counter_csv(folder / after["counters"], {"VALUBusy": 51, "SQ_WAIT_CNT_ANY_sum": 655360, "MemUnitBusy": 48},
                 occupancy=55 if cliff else 70, vgprs=124 if cliff else 96, elapsed=64000, fetch=32768)
    # No GPU in CI. A collector copies saved artifacts to the output directory
    # given by --live, exercising the same argv/files contract as native tools.
    command = [sys.executable, "-c", "import shutil,sys; [shutil.copy(x,sys.argv[1]) for x in sys.argv[2:]]",
               "{out}", before["disassembly"], before["counters"], before["metadata"], after["disassembly"],
               after["counters"], after["metadata"]]
    return _document(folder, before, after, "gfx1201", collector=command, prov="demo")


class ShaderProfile(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_public_rdna4_capture_keeps_the_selected_dispatch(self):
        shutil.copyfile(RADEON, self.folder / "amd.csv")
        (self.folder / "isa.txt").write_text(AMD_ASM)
        arm = {"kernel": KERNEL, "counters": "amd.csv", "disassembly": "isa.txt", "dispatch": 2}
        report = shader_profile.inspect(_document(self.folder, arm, arm, "gfx1201"))
        base = report["baseline"]
        self.assertEqual(base["metrics"], {"registers": 8, "scratch_bytes": 0, "dispatch_us": 607.727,
                                           "valu_wave_instructions": 5242880})
        self.assertEqual(base["isa"]["counts"]["alu"], 1)  # VOPD is one instruction slot
        self.assertEqual(base["isa"]["sites"], [{"pc": "0x108", "op": "s_wait_loadcnt", "kind": "wait"}])
        self.assertNotIn("dram_read_gbs", base["metrics"])

    def test_real_radeon_zero_fetch_counter_does_not_claim_zero_bandwidth(self):
        shutil.copyfile(RADEON_FETCH, self.folder / "amd.csv")
        (self.folder / "isa.txt").write_text(AMD_ASM)
        arm = {"kernel": KERNEL, "counters": "amd.csv", "disassembly": "isa.txt", "dispatch": 2}
        report = shader_profile.inspect(_document(self.folder, arm, arm, "gfx1201"))
        base = report["baseline"]
        self.assertEqual(base["metrics"]["fetch_size_kib"], 0)
        self.assertNotIn("dram_read_gbs", base["metrics"])
        self.assertIn("DRAM read rate is not inferred", base["notes"][0])
        self.assertEqual(base["agent"], "Agent 1")
        self.assertIsNone(base["device"])

    def test_apple_g18_counter_capture_keeps_frame_and_pipe_semantics(self):
        shutil.copyfile(METAL, self.folder / "metal.json")
        (self.folder / "isa.txt").write_text(APPLE_ASM)
        arm = {"kernel": "metal_gemm", "counters": "metal.json", "disassembly": "isa.txt"}
        report = shader_profile.inspect(_document(self.folder, arm, arm, "g18g"))
        base = report["baseline"]
        self.assertEqual(base["metrics"]["registers"], 126)
        self.assertEqual(base["metrics"]["spill_bytes"], 352)
        self.assertAlmostEqual(base["metrics"]["occupancy_pct"], 17.09)
        self.assertEqual((base["alu_pipe"], base["metrics"]["alu_util_pct"]), ("integer_and_conditional", 19.67))
        self.assertAlmostEqual(base["metrics"]["alu_gap_points"], 9.1)
        self.assertEqual(base["metrics"]["nax_limiter_pct"], 82.44)
        self.assertGreater(base["metrics"]["instruction_limiter_pct"], base["metrics"]["alu_limiter_pct"])
        self.assertEqual(base["metrics"]["memory_wait_influence_pct"], 0.82)
        self.assertNotIn("dispatch_us", base["metrics"])
        self.assertNotIn("frame_gpu_ms", report["deltas"])
        self.assertEqual(base["isa"]["sites"], [{"pc": "0xb8", "op": "wait", "kind": "wait"}])

    def test_drams_waits_and_register_cliff_are_distinct_evidence(self):
        with mock.patch.object(shader_profile.subprocess, "run") as run:
            report = shader_profile.inspect(make_capture(self.folder, cliff=True))
        run.assert_not_called()  # reading a manifest never launches its recorder
        after = report["candidate"]
        self.assertEqual(after["metrics"]["dram_read_bytes"], 32 * 1024**2)
        self.assertAlmostEqual(after["metrics"]["dram_read_gbs"], 524.288)
        self.assertEqual(after["metrics"]["wait_counter_cycles"], 655360)
        self.assertEqual(after["isa"]["counts"]["private"], 1)
        self.assertEqual(report["deltas"]["dispatch_us"], -16)
        self.assertEqual(len(report["findings"]), 2)
        self.assertIn("Compiler VGPR spills increased from 0 to 2", report["findings"])
        self.assertIn("occupancy cliff", report["findings"][1])
        self.assertIn("Compiler VGPR spills: 2 registers", shader_profile.describe(report))
        result = self.folder / "profile.json"
        result.write_text(json.dumps(report))
        xresult = xray.ingest([result])
        self.assertEqual(xresult["tools"], ["coreglass:shader-profile-ab"])
        self.assertFalse(xray_schema.has_errors(xray_schema.report_findings(xresult)))
        self.assertTrue(all(row["prov"] == "demo" for row in xresult["attribution"]))

    def test_private_array_access_does_not_imply_a_register_spill(self):
        report = shader_profile.inspect(make_capture(self.folder))
        self.assertTrue(report["ok"])
        self.assertEqual(report["candidate"]["isa"]["counts"]["private"], 1)
        self.assertEqual(report["candidate"]["metrics"]["scratch_bytes"], 64)
        self.assertEqual(report["candidate"]["metrics"]["vgpr_spills"], 0)

    def test_counter_passes_cannot_be_joined_by_dispatch_number_alone(self):
        manifest = make_capture(self.folder)
        file = self.folder / "after-gfx.csv"
        with file.open(newline="") as f:
            rows = list(csv.reader(f))
        i = rows[0].index("Agent_Id")
        other = rows[1].copy()
        other[i] = "Agent 2"
        with file.open("a", newline="") as f:
            csv.writer(f).writerow(other)
        with self.assertRaisesRegex(ValueError, "selected 2 dispatches"):
            shader_profile.inspect(manifest)

    def test_only_the_requested_amd_symbol_contributes(self):
        asm = AMD_ASM + "0000000000000200 <other_shader>:\n  s_wait_dscnt 0x0 // 000000000200: BFC00000\n"
        self.assertEqual(shader_profile.disassembly(asm, apple=False, symbol="read_f4")["counts"]["wait"], 1)
        with self.assertRaisesRegex(ValueError, "multiple symbols"):
            shader_profile.disassembly(asm, apple=False)

    def test_repeated_opcodes_preserve_sites_spelling_and_architecture_specific_classes(self):
        metal = shader_profile.disassembly(
            APPLE_ASM + "  ca: WAIT 0\n  d2: wait 0\n  da: stack_load r1, 0\n  e2: s_wait_loadcnt 0\n",
            apple=True,
        )
        self.assertEqual(metal["counts"], {
            "alu": 1, "matrix": 0, "device": 1, "flat": 0, "shared": 1, "private": 1, "wait": 3, "other": 1,
        })
        self.assertEqual(metal["sites"], [
            {"pc": "0xb8", "op": "wait", "kind": "wait"},
            {"pc": "0xca", "op": "WAIT", "kind": "wait"},
            {"pc": "0xd2", "op": "wait", "kind": "wait"},
            {"pc": "0xda", "op": "stack_load", "kind": "private"},
        ])

        radeon = shader_profile.disassembly(
            AMD_ASM + "0000000000000118 <read_f4+0x18>:\n"
            "  wait 0 // 000000000118: 00000000\n"
            "  s_wait_loadcnt 0 // 000000000120: BFC00000\n"
            "  v_wmma_f32_16x16x16_f16 v0, v1, v2 // 000000000124: 00000000\n"
            "  scratch_load_b32 v0, off // 00000000012C: 00000000\n",
            apple=False, symbol="read_f4",
        )
        self.assertEqual(radeon["counts"], {
            "alu": 1, "matrix": 1, "device": 1, "flat": 0, "shared": 0, "private": 1, "wait": 2, "other": 2,
        })
        self.assertEqual(radeon["sites"], [
            {"pc": "0x108", "op": "s_wait_loadcnt", "kind": "wait"},
            {"pc": "0x120", "op": "s_wait_loadcnt", "kind": "wait"},
            {"pc": "0x12c", "op": "scratch_load_b32", "kind": "private"},
        ])

    def test_arg_names_in_metadata_do_not_break_the_symbol_check(self):
        # make_capture's AMD_META carries two .args entries with their own
        # .name lines; only the kernel-level .name may match.
        manifest = make_capture(self.folder)
        report = shader_profile.inspect(manifest)
        self.assertEqual(report["baseline"]["metrics"]["vgpr_spills"], 0)
        self.assertEqual(report["candidate"]["metrics"]["vgpr_spills"], 0)

    def test_truncated_counter_csv_is_a_clean_error(self):
        # A profiler stopped early can leave a cut-off last row; that must be
        # the normal ValueError (exit 2), not an int() traceback.
        manifest = make_capture(self.folder)
        file = self.folder / "before-gfx.csv"
        head = file.read_text().splitlines()[0]
        buf = io.StringIO()
        csv.writer(buf).writerow((KERNEL, "2", "Agent 1", "OccupancyPercent", "70"))
        file.write_text(head + "\n" + buf.getvalue())  # cut mid-write after 5 fields
        with self.assertRaisesRegex(ValueError, "truncated"):
            shader_profile.inspect(manifest)


if __name__ == "__main__":
    unittest.main()
