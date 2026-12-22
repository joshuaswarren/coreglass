"""Workbook #248 clean-room transfer: cuda-xray static checks.

`local_spill_bytes == 0` footprint, the 128 KiB L1 instruction-cache bound,
and SM100-only `tcgen05` opcodes compiled for SM120-class parts."""
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import bench_gates, xray


def _write(tmp, name, obj):
    p = Path(tmp) / name
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj))
    return p


def _sass(name, arch, ops):
    lines = [f"arch = {arch}", f"Function : {name}"]
    for i, op in enumerate(ops):
        lines.append(f"    /*{i * 16:04x}*/                   {op} ;")
    return "\n".join(lines) + "\n"


PTXAS_SPILL = """\
ptxas info    : Compiling entry function 'gemm' for 'sm_120'
ptxas info    : Function properties for gemm
ptxas info    : Used 90 registers, 40 bytes stack frame, 8 bytes spill stores, 4 bytes spill loads
"""

ANALYZE = {
    "schema": "cuda-xray-analyze/1",
    "arch": "sm_120a",
    "chip": "GB10",
    "kernel_count": 1,
    "kernels": [{
        "name": "big_tcgen05_kernel", "arch": "sm_120a",
        "local_mem_bytes": 0, "spill_stores": 0, "spill_loads": 0,
        "instructions": {"total_instructions": 9000,
                         "tensor_ops": {"tcgen05": 6, "hmma": 2}},
        "heuristics": {},
    }],
}


class StaticChecks(unittest.TestCase):
    def test_local_spill_bytes_sums_all_arms(self):
        k = {"spill_stores": 8, "spill_loads": 4, "local_mem_bytes": 64}
        self.assertEqual(bench_gates.local_spill_bytes(k), 76)
        self.assertEqual(bench_gates.local_spill_bytes({}), 0)
        self.assertEqual(bench_gates.local_spill_bytes({"lmem": 32}), 32)
        self.assertEqual(bench_gates.local_spill_bytes(
            {"spill_stores": 0, "local_mem_bytes": 0}), 0)

    def test_icache_over_bytes(self):
        self.assertEqual(bench_gates.icache_over_bytes(8192), 0)
        self.assertEqual(bench_gates.icache_over_bytes(8193),
                         bench_gates.SASS_INSTR_BYTES)
        self.assertEqual(bench_gates.icache_over_bytes(None), 0)
        self.assertEqual(bench_gates.icache_over_bytes(0), 0)

    def test_tcgen05_arch_ok(self):
        for arch in ("sm_100", "sm_101", "sm_103", "sm_100a"):
            self.assertTrue(bench_gates.tcgen05_arch_ok(arch), arch)
        for arch in ("sm_120", "sm_120a", "sm_121", "sm_90", "sm_89"):
            self.assertFalse(bench_gates.tcgen05_arch_ok(arch), arch)
        for arch in (None, "", "gfx1100", 120):
            self.assertIsNone(bench_gates.tcgen05_arch_ok(arch), arch)

    def test_cuda_static_checks_clean(self):
        self.assertEqual(bench_gates.cuda_static_checks(
            "k", {"sass_instrs": 100}, arch="sm_100", tcgen05_ops=3), [])

    def test_cuda_static_checks_unmeasured_is_not_zero(self):
        flags = bench_gates.cuda_static_checks("k", {}, arch=None)
        self.assertEqual(flags, [])

    def test_cuda_static_checks_all_three(self):
        k = {"spill_stores": 4, "sass_instrs": 9000}
        flags = bench_gates.cuda_static_checks("k [sm_120]", k,
                                               arch="sm_120", tcgen05_ops=2)
        self.assertEqual(len(flags), 3)
        self.assertTrue(any("local_spill_bytes=4" in f for f in flags))
        self.assertTrue(any("L1 I-cache" in f for f in flags))
        self.assertTrue(any("tcgen05" in f and "sm_120" in f for f in flags))

    def test_tcgen05_on_sm100_is_clean(self):
        flags = bench_gates.cuda_static_checks("k", {}, arch="sm_100", tcgen05_ops=9)
        self.assertEqual(flags, [])


class PtxasSassWiring(unittest.TestCase):
    def test_tcgen05_ops_on_sm120_flagged_from_sass(self):
        text = _sass("mma_kernel", "sm_120",
                     ["S2R R0, SR_TID.X", "TCGEN05.MMA.CTA_GROUP::1 R0", "RET"])
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(_write(tmp, "sass.log", text))
        self.assertEqual(rec["kind"], "ptxas-sass")
        self.assertTrue(any("tcgen05" in f and "mma_kernel" in f
                            for f in rec["flags"]))
        self.assertEqual(rec["meta"]["static_check_failures"]["tcgen05"], 1)

    def test_tcgen05_ops_on_sm100_clean(self):
        text = _sass("mma_kernel", "sm_100",
                     ["S2R R0, SR_TID.X", "TCGEN05.MMA R0", "RET"])
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(_write(tmp, "sass.log", text))
        self.assertFalse(any("tcgen05" in f for f in rec["flags"]))
        self.assertNotIn("static_check_failures", rec["meta"])

    def test_ptxas_spill_sets_local_spill_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(_write(tmp, "ptxas.log", PTXAS_SPILL))
        self.assertTrue(any("local_spill_bytes=12" in f for f in rec["flags"]))
        self.assertEqual(rec["meta"]["static_check_failures"]["local_spill"], 1)

    def test_clean_ptxas_has_no_static_flags(self):
        text = ("ptxas info    : Compiling entry function 'k' for 'sm_120'\n"
                "ptxas info    : Function properties for k\n"
                "ptxas info    : Used 40 registers\n")
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(_write(tmp, "ptxas.log", text))
        self.assertNotIn("static_check_failures", rec["meta"])


class AnalyzeWiring(unittest.TestCase):
    def test_analyze_icache_and_tcgen05_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(_write(tmp, "analyze.json", ANALYZE))
        self.assertEqual(rec["kind"], "analyze")
        flags = rec["flags"]
        self.assertTrue(any("I-cache" in f for f in flags))
        self.assertTrue(any("tcgen05" in f and "sm_120a" in f for f in flags))
        self.assertEqual(rec["meta"]["static_check_failures"],
                         {"local_spill": 0, "icache": 1, "tcgen05": 1})

    def test_analyze_clean_kernel_no_flags(self):
        d = dict(ANALYZE)
        d["kernels"] = [{"name": "tiny", "arch": "sm_100",
                         "local_mem_bytes": 0,
                         "instructions": {"total_instructions": 64,
                                          "tensor_ops": {"tcgen05": 4}},
                         "heuristics": {}}]
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(_write(tmp, "analyze.json", d))
        self.assertNotIn("static_check_failures", rec["meta"])
        self.assertFalse(any("I-cache" in f or "tcgen05" in f
                             for f in rec["flags"]))


if __name__ == "__main__":
    unittest.main()
