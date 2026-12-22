"""Workbook #246: static CUDA barrier and shared-memory hazard lint."""
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import guards


def _cli(args):
    try:
        cli.main(args)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 0
    return 0


DIVERGENT = """
__global__ void k() {
    if (threadIdx.x == 0) {
        __syncthreads();
    }
}
"""

EARLY = """
__global__ void k() {
    if (threadIdx.x == 0) return;
    __syncthreads();
}
"""

RACE = """
__global__ void k() {
    __shared__ float tile[32];
    tile[threadIdx.x] = 1.f;
    float v = tile[0];
}
"""

CLEAN = """
__global__ void k() {
    __shared__ float tile[32];
    tile[threadIdx.x] = 1.f;
    __syncthreads();
    float v = tile[threadIdx.x];
    if (blockDim.x == 32) {
        __syncthreads();
    }
}
"""

UNPROVEN = """
__global__ void k(int idx) {
    __shared__ float tile[32];
    assert(idx < 32);
    tile[idx] = 1.f;
}
"""

PROVEN = """
__global__ void k(int idx) {
    __shared__ float tile[32];
    assert(idx < 32);  // coreglass: proven
    tile[idx] = 1.f;
}
"""

ALLOWED = """
__global__ void k() {
    if (threadIdx.x == 0) __syncthreads();  // coreglass: allow
}
"""


class CudaBarrierLint(unittest.TestCase):
    def test_divergent_barrier(self):
        rules = {h["rule"] for h in guards.cuda_barrier_lint(DIVERGENT, "k.cu")}
        self.assertIn("uniform-barriers", rules)

    def test_early_return_misses_barrier(self):
        hits = guards.cuda_barrier_lint(EARLY, "k.cu")
        self.assertTrue(any(h["rule"] == "uniform-barriers" for h in hits))

    def test_same_phase_shared_race(self):
        hits = guards.cuda_barrier_lint(RACE, "k.cu")
        self.assertTrue(any(h["rule"] == "shared-race" for h in hits))

    def test_barrier_splits_phase_and_uniform_if_is_clean(self):
        self.assertEqual(guards.cuda_barrier_lint(CLEAN, "k.cu"), [])

    def test_unproven_assert_is_not_elided(self):
        hits = guards.cuda_barrier_lint(UNPROVEN, "k.cu")
        self.assertTrue(any(h["rule"] == "unproven-assert-elision" for h in hits))

    def test_proven_assert_may_be_elided(self):
        rules = {h["rule"] for h in guards.cuda_barrier_lint(PROVEN, "k.cu")}
        self.assertNotIn("unproven-assert-elision", rules)

    def test_allow_comment_suppresses(self):
        self.assertEqual(guards.cuda_barrier_lint(ALLOWED, "k.cu"), [])

    def test_equality_compare_is_not_a_write(self):
        src = """
__global__ void k() {
    __shared__ float tile[32];
    if (tile[0] == 1.f) { }
    float v = tile[0];
}
"""
        self.assertEqual(guards.cuda_barrier_lint(src, "k.cu"), [])

    def test_equality_compare_after_write_is_a_race(self):
        src = """
__global__ void k() {
    __shared__ float tile[32];
    tile[threadIdx.x] = 1.f;
    if (tile[0] == 1.f) { }
}
"""
        hits = guards.cuda_barrier_lint(src, "k.cu")
        self.assertTrue(any(h["rule"] == "shared-race" for h in hits))

    def test_rhs_read_on_the_assignment_line_is_a_race(self):
        src = """
__global__ void k() {
    __shared__ float tile[32];
    tile[threadIdx.x] = 1.f;
    tile[0] = tile[1] + 1.f;
}
"""
        hits = guards.cuda_barrier_lint(src, "k.cu")
        self.assertTrue(any(h["rule"] == "shared-race" for h in hits))

    def test_two_plain_writes_are_not_a_race(self):
        src = """
__global__ void k() {
    __shared__ float tile[32];
    tile[threadIdx.x] = 1.f;
    tile[threadIdx.x + 1] = 2.f;
}
"""
        self.assertEqual(guards.cuda_barrier_lint(src, "k.cu"), [])

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "k.cu"
            bad.write_text(DIVERGENT)
            self.assertEqual(_cli(["guard", "cuda-barrier", str(bad)]), 1)
            good = Path(td) / "ok.cu"
            good.write_text(CLEAN)
            self.assertEqual(_cli(["guard", "cuda-barrier", str(good)]), 0)
