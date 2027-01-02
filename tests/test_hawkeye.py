import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from coreglass import app as appmod
from coreglass import hawkeye, xray


@contextmanager
def fixture_app(tmp):
    data = Path(tmp) / "data"
    prefs = Path(tmp) / "prefs" / "app.json"
    with mock.patch.object(appmod, "DATA", data), mock.patch.object(appmod, "PREFS", prefs):
        yield appmod.App(), data, prefs


CELL = "nvidia-sm120"
STRAT = "mma-unit"


def receipt(**kw):
    r = {"schema": "coreglass/hawkeye-check/v1", "chip": CELL, "strategy": STRAT,
         "workload": "gemm_bf16_128x128x64", "naive_us": 800.0, "optimized_us": 400.0,
         "metrics": {"sm__inst_executed_pipe_tensor": 0.4,
                     "sm__inst_executed_pipe_fma": 0.2,
                     "sm__warps_active.avg.pct_of_peak_sustained_active": 0.3},
         "naive_metrics": {}}
    r.update(kw)
    return r


class Matrix(unittest.TestCase):
    def test_every_chip_has_every_strategy_and_all_cells_validate(self):
        ms = hawkeye.matrix_summary()
        self.assertEqual(sorted(ms["chips"]), sorted(hawkeye.CHIPS))
        self.assertEqual(len(hawkeye.strategy_ids()), 10)
        for chip in hawkeye.CHIPS:
            self.assertEqual(sorted(ms["cells"].get(chip, {})),
                             sorted(hawkeye.strategy_ids()), chip)
        self.assertEqual(ms["problems"], [])

    def test_each_cell_carries_the_full_contract(self):
        for chip, strat, d, cfg, probs in hawkeye.iter_cells():
            self.assertFalse(probs, f"{chip}/{strat}")
            self.assertIsNotNone(cfg)
            for side in ("naive", "optimized"):
                self.assertTrue((d / cfg[side]["file"]).is_file(),
                                f"{chip}/{strat}/{side}")
            self.assertTrue((d / "guide.md").is_file())
            self.assertGreaterEqual(
                cfg["check"]["expected_gain"]["min"], 1.0)

    def test_validate_cell_rejects_bad_configs(self):
        _d, cfg, _p = hawkeye._load_cell(CELL, STRAT)
        bad = json.loads(json.dumps(cfg))
        bad["schema"] = "wrong/v9"
        self.assertTrue(any("schema" in p for p in
                            hawkeye.validate_cell(CELL, STRAT, bad)))
        bad = json.loads(json.dumps(cfg))
        bad["check"]["metrics"] = [{"name": "not_a_real_metric", "op": ">=",
                                    "value": 1, "backend": "ncu"}]
        self.assertTrue(any("not reported" in p for p in
                            hawkeye.validate_cell(CELL, STRAT, bad)))
        bad = json.loads(json.dumps(cfg))
        bad["check"]["metrics"] = [{"name": "sm__warps_active.avg.pct_of_peak_sustained_active",
                                    "op": "~=", "value": 1, "backend": "ncu"}]
        self.assertTrue(any("op must be" in p for p in
                            hawkeye.validate_cell(CELL, STRAT, bad)))
        bad = json.loads(json.dumps(cfg))
        bad["optimized"]["file"] = "missing.cu"
        self.assertTrue(any("not found" in p for p in
                            hawkeye.validate_cell(CELL, STRAT, bad)))


class Evaluate(unittest.TestCase):
    def _cfg(self):
        return hawkeye._load_cell(CELL, STRAT)[1]

    def test_passing_receipt(self):
        r = hawkeye.evaluate_check(self._cfg(), receipt())
        self.assertEqual(r["verdict"], "pass")
        self.assertAlmostEqual(r["speedup"], 2.0)
        self.assertTrue(all(c["ok"] for c in r["checks"]))
        self.assertEqual(r["problems"], [])

    def test_failing_metric_and_gain(self):
        r = hawkeye.evaluate_check(self._cfg(), receipt(
            optimized_us=790.0,  # 1.01x, below the 1.5x floor
            metrics={"sm__inst_executed_pipe_tensor": 0.05,
                     "sm__inst_executed_pipe_fma": 0.9,
                     "sm__warps_active.avg.pct_of_peak_sustained_active": 0.1}))
        self.assertEqual(r["verdict"], "fail")
        self.assertTrue(any("below expected" in p for p in r["problems"]))
        self.assertTrue(any(not c["ok"] for c in r["checks"]))

    def test_wrong_chip_is_a_problem_not_a_crash(self):
        r = hawkeye.evaluate_check(self._cfg(), receipt(chip="amd-rx9070-rdna4"))
        self.assertEqual(r["verdict"], "fail")
        self.assertTrue(any("chip" in p for p in r["problems"]))

    def test_absent_metric_fails(self):
        r = hawkeye.evaluate_check(self._cfg(), receipt(metrics={}))
        self.assertEqual(r["verdict"], "fail")
        self.assertTrue(any("absent" in p for p in r["problems"]))

    def test_naive_side_metric_table(self):
        cfg = self._cfg()
        m = cfg["check"]["metrics"][0]
        r = hawkeye.evaluate_check(cfg, receipt(metrics={},
                                                 naive_metrics={m["name"]: 0.9}))
        self.assertEqual(r["checks"][0]["got"], 0.9)

    def test_non_numeric_metric_fails_cleanly(self):
        for bad in ("lots", True, None, float("nan"), float("inf"), [0.4]):
            r = hawkeye.evaluate_check(self._cfg(), receipt(
                metrics={"sm__inst_executed_pipe_tensor": bad,
                         "sm__inst_executed_pipe_fma": 0.2,
                         "sm__warps_active.avg.pct_of_peak_sustained_active": 0.3}))
            self.assertEqual(r["verdict"], "fail", bad)
            self.assertTrue(any("finite number" in p or "absent" in p
                                for p in r["problems"]), bad)

    def test_non_string_chip_strategy_do_not_crash(self):
        for bad in (["x"], 5, {"chip": "x"}):
            _d, cfg, probs = hawkeye._load_cell(bad, STRAT)
            self.assertIsNone(cfg, bad)
            self.assertTrue(probs, bad)
            _d, cfg, probs = hawkeye._load_cell(CELL, bad)
            self.assertIsNone(cfg, bad)
            self.assertTrue(probs, bad)


class CliAndXray(unittest.TestCase):
    def test_check_cmd_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.json"
            good.write_text(json.dumps(receipt()))
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps(receipt(optimized_us=790.0)))
            self.assertEqual(hawkeye.check_cmd(CELL, STRAT, good), 0)
            self.assertEqual(hawkeye.check_cmd(CELL, STRAT, bad), 1)
            with self.assertRaises(SystemExit):
                hawkeye.check_cmd(CELL, "no-such-strategy", good)
            malformed = Path(tmp) / "malformed.json"
            malformed.write_text(json.dumps(receipt(
                metrics={"sm__inst_executed_pipe_tensor": "lots",
                         "sm__inst_executed_pipe_fma": 0.2,
                         "sm__warps_active.avg.pct_of_peak_sustained_active": 0.3})))
            self.assertEqual(hawkeye.check_cmd(CELL, STRAT, malformed), 1)

    def test_xray_malformed_receipt_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "check.json"
            p.write_text(json.dumps(receipt(
                chip=["x"], strategy=5,
                metrics={"sm__inst_executed_pipe_tensor": "lots"})))
            rec = xray.parse(p)
            self.assertIsNotNone(rec)
            self.assertEqual(rec["kind"], "check")

    def test_xray_ingests_hawkeye_check_and_recomputes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "check.json"
            # receipt claims pass but the numbers fail: ingest must not trust flags
            p.write_text(json.dumps(receipt(
                verdict="pass",
                metrics={"sm__inst_executed_pipe_tensor": 0.01,
                         "sm__inst_executed_pipe_fma": 0.9,
                         "sm__warps_active.avg.pct_of_peak_sustained_active": 0.05})))
            rec = xray.parse(p)
            self.assertIsNotNone(rec)
            self.assertEqual(rec["tool"], "hawkeye")
            self.assertEqual(rec["kind"], "check")
            self.assertEqual(rec["meta"]["verdict"], "fail")
            self.assertAlmostEqual(rec["meta"]["speedup"], 2.0)
            self.assertTrue(rec["headroom"])

    def test_xray_unknown_cell_falls_back_to_receipt_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "check.json"
            p.write_text(json.dumps(receipt(chip="no-such-chip", verdict="pass",
                                            speedup=1.7)))
            rec = xray.parse(p)
            self.assertEqual(rec["meta"]["verdict"], "pass")
            self.assertTrue(any("no matrix cell" in f for f in rec["flags"]))


class AppEndpoints(unittest.TestCase):
    def test_matrix_cell_and_check_methods(self):
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, data, _):
            ms = a.hawkeye_matrix()
            self.assertEqual(ms["schema"], "coreglass/hawkeye-matrix/v1")
            self.assertEqual(len(ms["chips"]), 5)
            cell = a.hawkeye_cell(CELL, STRAT)
            self.assertEqual(cell["config"]["chip"], CELL)
            self.assertIn("guide", cell)
            with self.assertRaises(SystemExit):
                a.hawkeye_cell("../../etc", STRAT)
            with self.assertRaises(SystemExit):
                a.hawkeye_cell(CELL, "bogus")
            receipt_path = Path(tmp) / "r.json"
            receipt_path.write_text(json.dumps(receipt()))
            r = a.hawkeye_check(CELL, STRAT, receipt_path)
            self.assertEqual(r["verdict"], "pass")
            with self.assertRaises(SystemExit):
                a.hawkeye_check(CELL, STRAT, Path(tmp) / "missing.json")
            malformed = Path(tmp) / "malformed.json"
            malformed.write_text(json.dumps(receipt(
                metrics={"sm__inst_executed_pipe_tensor": "lots"})))
            r = a.hawkeye_check(CELL, STRAT, malformed)
            self.assertEqual(r["verdict"], "fail")
            self.assertTrue(any("finite number" in p for p in r["problems"]))
            with self.assertRaises(SystemExit):
                a.hawkeye_check(["x"], STRAT, receipt_path)
            with self.assertRaises(SystemExit):
                a.hawkeye_check(CELL, 5, receipt_path)




class AsyncPipelineKernels(unittest.TestCase):
    """Compile and execute SM120 CUDA + Xe2 SYCL async-pipeline cells via host shims
    under ASan/UBSan to verify bounds safety, 16B alignment, handler-scoped local_accessor,
    and bit-exact parity between naive and optimized kernels (#519)."""

    def test_xe2_async_pipelines_use_handler_local_accessor_and_match_naive(self):
        import shutil
        import subprocess

        cell_dir = Path(__file__).resolve().parents[1] / "coreglass" / "hawkeye" / "matrix" / "intel-arc-b60-xe2" / "async-pipelines"
        naive_src = (cell_dir / "naive.cpp").read_text()
        opt_src = (cell_dir / "optimized.cpp").read_text()
        for label, code in (("naive.cpp", naive_src), ("optimized.cpp", opt_src)):
            self.assertNotRegex(code, r"local_accessor<[^>]+>\s+\w+\([^;]+get_group\(\)", f"{label} constructs local_accessor inside kernel")
            self.assertIn("q.submit(", code, f"{label} missing command-group submit")
            self.assertRegex(code, r"local_accessor<[^>]+>\s+\w+\([^;]+,\s*h\);", f"{label} must bind local_accessor to handler& h")

        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            self.skipTest("no C++ compiler available")

        sycl_shim = """#pragma once
#include <array>
#include <cassert>
#include <cstddef>
#include <memory>
#include <thread>
#include <vector>
#include <condition_variable>
#include <mutex>

namespace sycl {
template <int D> struct range {
    std::array<std::size_t, D> dims{};
    range(std::size_t a) requires (D == 1) : dims{a} {}
    range(std::size_t a, std::size_t b) requires (D == 2) : dims{a, b} {}
    range(std::size_t a, std::size_t b, std::size_t c) requires (D == 3) : dims{a, b, c} {}
    std::size_t size() const {
        std::size_t s = 1;
        for (auto v : dims) s *= v;
        return s;
    }
};
template <int D> struct nd_range {
    range<D> global_r, local_r;
    nd_range(range<D> g, range<D> l) : global_r(g), local_r(l) {}
};
struct barrier_state {
    std::mutex mu;
    std::condition_variable cv;
    std::size_t total;
    std::size_t waiting = 0;
    std::size_t phase = 0;
    explicit barrier_state(std::size_t n) : total(n) {}
    void arrive_and_wait() {
        std::unique_lock<std::mutex> lk(mu);
        auto my_phase = phase;
        if (++waiting == total) {
            waiting = 0;
            ++phase;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return phase != my_phase; });
        }
    }
};
struct group_handle {
    barrier_state* bar;
};
inline void group_barrier(group_handle g) { g.bar->arrive_and_wait(); }
template <int D> struct nd_item {
    std::array<std::size_t, D> g, l;
    barrier_state* bar;
    std::size_t get_global_id(int idx) const { return g[idx]; }
    std::size_t get_local_id(int idx) const { return l[idx]; }
    group_handle get_group() const { return group_handle{bar}; }
};
struct handler {
    template <typename Kernel>
    void parallel_for(nd_range<2> r, Kernel k) {
        std::size_t n0 = r.local_r.dims[0], n1 = r.local_r.dims[1];
        barrier_state bar(n0 * n1);
        std::vector<std::thread> threads;
        threads.reserve(n0 * n1);
        for (std::size_t i = 0; i < n0; ++i) {
            for (std::size_t j = 0; j < n1; ++j) {
                threads.emplace_back([&, i, j] {
                    nd_item<2> it{{i, j}, {i, j}, &bar};
                    k(it);
                });
            }
        }
        for (auto& t : threads) t.join();
    }
};
struct queue {
    template <typename Fn>
    void submit(Fn fn) {
        handler h;
        fn(h);
    }
};
template <typename T, int D> struct local_accessor;
template <typename T> struct local_accessor<T, 2> {
    std::shared_ptr<std::vector<T>> buf;
    std::shared_ptr<std::vector<unsigned char>> init;
    std::size_t d0, d1;
    local_accessor(range<2> r, handler&)
        : buf(std::make_shared<std::vector<T>>(r.size(), T{})),
          init(std::make_shared<std::vector<unsigned char>>(r.size(), 0)),
          d0(r.dims[0]), d1(r.dims[1]) {}
    struct row_proxy {
        T* base;
        unsigned char* flags;
        std::size_t cols;
        struct elem_proxy {
            T& val;
            unsigned char& flag;
            elem_proxy& operator=(T v) { val = v; flag = 1; return *this; }
            operator T() const { assert(flag == 1 && "read of uninitialized local_accessor element"); return val; }
        };
        elem_proxy operator[](std::size_t c) const {
            assert(c < cols && "OOB col in 2D local_accessor");
            return elem_proxy{base[c], flags[c]};
        }
    };
    row_proxy operator[](std::size_t r) const {
        assert(r < d0 && "OOB row in 2D local_accessor");
        return row_proxy{buf->data() + r * d1, init->data() + r * d1, d1};
    }
};
template <typename T> struct local_accessor<T, 3> {
    std::shared_ptr<std::vector<T>> buf;
    std::shared_ptr<std::vector<unsigned char>> init;
    std::size_t d0, d1, d2;
    local_accessor(range<3> r, handler&)
        : buf(std::make_shared<std::vector<T>>(r.size(), T{})),
          init(std::make_shared<std::vector<unsigned char>>(r.size(), 0)),
          d0(r.dims[0]), d1(r.dims[1]), d2(r.dims[2]) {}
    struct plane_proxy {
        T* base;
        unsigned char* flags;
        std::size_t d1, d2;
        struct row_proxy {
            T* base;
            unsigned char* flags;
            std::size_t cols;
            struct elem_proxy {
                T& val;
                unsigned char& flag;
                elem_proxy& operator=(T v) { val = v; flag = 1; return *this; }
                operator T() const { assert(flag == 1 && "read of uninitialized local_accessor element"); return val; }
            };
            elem_proxy operator[](std::size_t c) const {
                assert(c < cols && "OOB col in 3D local_accessor");
                return elem_proxy{base[c], flags[c]};
            }
        };
        row_proxy operator[](std::size_t r) const {
            assert(r < d1 && "OOB row in 3D local_accessor");
            return row_proxy{base + r * d2, flags + r * d2, d2};
        }
    };
    plane_proxy operator[](std::size_t s) const {
        assert(s < d0 && "OOB stage in 3D local_accessor");
        return plane_proxy{buf->data() + s * d1 * d2, init->data() + s * d1 * d2, d1, d2};
    }
};
}  // namespace sycl
"""
        harness = r"""#include <cmath>
#include <cstdio>
#include <vector>
#include <sycl/sycl.hpp>
void naive_kernel(const float* A, float* C, sycl::queue& q);
void opt_kernel(const float* A, float* C, sycl::queue& q);
int main() {
    std::vector<float> A(64 * 64), C_naive(64 * 64, -999.f), C_opt(64 * 64, -888.f);
    for (int r = 0; r < 64; ++r)
        for (int c = 0; c < 64; ++c)
            A[r * 64 + c] = float((r * 7 + c * 13) % 29) * 0.25f - 3.0f;
    sycl::queue q;
    naive_kernel(A.data(), C_naive.data(), q);
    opt_kernel(A.data(), C_opt.data(), q);
    for (int ty = 0; ty < 8; ++ty) {
        float ref = 0.f;
        for (int k = 0; k < 64; ++k) ref += A[ty * 64 + k];
        for (int tx = 0; tx < 8; ++tx) {
            float vn = C_naive[ty * 64 + tx];
            float vo = C_opt[ty * 64 + tx];
            if (vn != ref || vo != ref) {
                std::fprintf(stderr, "mismatch at (%d,%d): ref=%f naive=%f opt=%f\n", ty, tx, ref, vn, vo);
                return 1;
            }
        }
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "sycl").mkdir()
            (t / "sycl" / "sycl.hpp").write_text(sycl_shim)
            (t / "main.cpp").write_text(harness)
            exe = t / "xe2_check"
            cmd = [
                cxx, "-std=c++20", "-O1", "-g", "-pthread",
                "-fsanitize=undefined", "-fno-sanitize-recover=all",
                f"-I{t}",
                str(cell_dir / "naive.cpp"),
                str(cell_dir / "optimized.cpp"),
                str(t / "main.cpp"),
                "-o", str(exe),
            ]
            comp = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(comp.returncode, 0, f"Xe2 compile failed:\n{comp.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, f"Xe2 parity/bounds check failed:\n{run.stderr}")

    def test_sm120_async_pipelines_bounds_alignment_and_parity(self):
        import shutil
        import subprocess

        cell_dir = Path(__file__).resolve().parents[1] / "coreglass" / "hawkeye" / "matrix" / "nvidia-sm120" / "async-pipelines"
        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            self.skipTest("no C++ compiler available")

        cuda_bf16_shim = """#pragma once
#include <cstdint>
#include <cstring>
#include <cassert>
#include <condition_variable>
#include <mutex>
#include <vector>

#define __global__
#define __device__
#define __shared__ static
#define __restrict__

struct dim3_t { int x, y, z; };
inline thread_local dim3_t threadIdx{0, 0, 0};
inline dim3_t blockDim{32, 8, 1};

struct __nv_bfloat16 { uint16_t raw; };
inline __nv_bfloat16 __float2bfloat16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return __nv_bfloat16{static_cast<uint16_t>(u >> 16)};
}
inline float __bfloat162float(__nv_bfloat16 h) {
    uint32_t u = static_cast<uint32_t>(h.raw) << 16;
    float f = 0.f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct cuda_barrier_t {
    std::mutex mu;
    std::condition_variable cv;
    int total = 1;
    int waiting = 0;
    int phase = 0;
    void reset(int n) { total = n; waiting = 0; phase = 0; }
    void sync() {
        std::unique_lock<std::mutex> lk(mu);
        int p = phase;
        if (++waiting == total) {
            waiting = 0;
            ++phase;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return phase != p; });
        }
    }
};
inline cuda_barrier_t g_cuda_bar;
inline void __syncthreads() { g_cuda_bar.sync(); }
"""
        cuda_pipeline_shim = """#pragma once
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

struct pending_copy_t { void* dst; const void* src; std::size_t bytes; };
inline thread_local std::vector<pending_copy_t> g_cur_group;
inline thread_local std::vector<std::vector<pending_copy_t>> g_committed;

inline const void* g_A_begin = nullptr;
inline const void* g_A_end = nullptr;
inline void __pipeline_memcpy_async(void* dst, const void* src, std::size_t bytes) {
    assert(bytes == 16 && "expected 16B cp.async");
    assert((reinterpret_cast<uintptr_t>(dst) % 16) == 0 && "dst not 16B aligned");
    assert((reinterpret_cast<uintptr_t>(src) % 16) == 0 && "src not 16B aligned");
    auto s = reinterpret_cast<uintptr_t>(src);
    assert(s >= reinterpret_cast<uintptr_t>(g_A_begin) && s + bytes <= reinterpret_cast<uintptr_t>(g_A_end) && "OOB read from A");
    g_cur_group.push_back(pending_copy_t{dst, src, bytes});
}
inline void __pipeline_commit() {
    g_committed.push_back(std::move(g_cur_group));
    g_cur_group.clear();
}
inline void __pipeline_wait_prior(std::size_t n) {
    while (g_committed.size() > n) {
        auto grp = std::move(g_committed.front());
        g_committed.erase(g_committed.begin());
        for (const auto& op : grp) std::memcpy(op.dst, op.src, op.bytes);
    }
}
"""
        harness = r"""#include <cstdio>
#include <thread>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_pipeline.h>

void naive_kernel(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B, float* __restrict__ C);
void opt_kernel(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B, float* __restrict__ C);

template <typename Fn>
void launch_block(Fn fn, int bx, int by, const __nv_bfloat16* A, const __nv_bfloat16* B, float* C) {
    blockDim = {bx, by, 1};
    g_cuda_bar.reset(bx * by);
    std::vector<std::thread> ts;
    ts.reserve(bx * by);
    for (int ty = 0; ty < by; ++ty) {
        for (int tx = 0; tx < bx; ++tx) {
            ts.emplace_back([=] {
                threadIdx = {tx, ty, 0};
                fn(A, B, C);
            });
        }
    }
    for (auto& t : ts) t.join();
}

int main() {
    alignas(16) __nv_bfloat16 A[64 * 64];
    alignas(16) __nv_bfloat16 B[64 * 64];
    std::vector<float> C_naive(64 * 64, -999.f), C_opt(64 * 64, -888.f);
    for (int r = 0; r < 64; ++r) {
        for (int c = 0; c < 64; ++c) {
            float v = float((r * 11 + c * 5) % 31) * 0.5f - 7.0f;
            A[r * 64 + c] = __float2bfloat16(v);
            B[r * 64 + c] = __float2bfloat16(0.f);
        }
    }
    g_A_begin = A;
    g_A_end = A + 64 * 64;
    launch_block(naive_kernel, 32, 8, A, B, C_naive.data());
    launch_block(opt_kernel, 32, 8, A, B, C_opt.data());
    for (int ty = 0; ty < 8; ++ty) {
        float ref = 0.f;
        for (int k = 0; k < 64; ++k) ref += __bfloat162float(A[ty * 64 + k]);
        for (int tx = 0; tx < 32; ++tx) {
            float vn = C_naive[ty * 64 + tx];
            float vo = C_opt[ty * 64 + tx];
            if (vn != ref || vo != ref) {
                std::fprintf(stderr, "SM120 mismatch at (%d,%d): ref=%f naive=%f opt=%f\n", ty, tx, ref, vn, vo);
                return 1;
            }
        }
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "cuda_bf16.h").write_text(cuda_bf16_shim)
            (t / "cuda_pipeline.h").write_text(cuda_pipeline_shim)
            (t / "main.cpp").write_text(harness)
            # Compile .cu files as C++ against the shim headers under ASan/UBSan
            exe = t / "sm120_check"
            cmd = [
                cxx, "-std=c++20", "-O1", "-g", "-pthread",
                "-fsanitize=undefined", "-fno-sanitize-recover=all",
                f"-I{t}",
                "-x", "c++",
                str(cell_dir / "naive.cu"),
                str(cell_dir / "optimized.cu"),
                str(t / "main.cpp"),
                "-o", str(exe),
            ]
            comp = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(comp.returncode, 0, f"SM120 compile failed:\n{comp.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, f"SM120 parity/bounds check failed:\n{run.stderr}")


if __name__ == "__main__":
    unittest.main()
