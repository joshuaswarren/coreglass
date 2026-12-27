"""Matmul rates and untimed dispatches of an omarchy-mlx GPU profile, against shapes that the test knows."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from coreglass import matmul_rate, xray
from coreglass.matmul_rate import Dispatch

FULL_N, M16, X32 = "QmmPrefillCoopmatBF16Xbf16FullN", "QmmPrefillCoopmatM16BF16Xbf16FullN", "QmmPrefillCoopmatBF16X32"
TILES = {FULL_N: (32, 32), M16: (32, 16), X32: (32, 32)}


def round_size(size):
    """omarchy-mlx allocator.cpp, round_size."""
    if size <= 4096:
        return 4096
    if size > 1 << 20:
        step = (1 << size.bit_length() - 1) // 8
        return step * ((size + step - 1) // step)
    return 4096 * ((size + 4095) // 4096)


def matmul(rows, inputs, outputs, kernel=FULL_N, ns=1000, weights=1, bits=4, group=64, batch=1, spare=0):
    """The record of one matmul. `spare` makes the input buffer larger than the input."""
    tile_n, tile_m = TILES.get(kernel, (32, 32))
    scales = round_size(2 * inputs * outputs // group)
    sizes = (round_size(rows * batch * inputs * (4 if "X32" in kernel else 2)) + spare,
             round_size(inputs * outputs * bits // 8), scales, scales, round_size(2 * rows * batch * outputs))
    return Dispatch(kernel, rows * batch * outputs, (-(-outputs // tile_n), -(-rows // tile_m), batch),
                    [[weights * 10 + i, 0, s] for i, s in enumerate(sizes)], ns, None)


def one_row(inputs, outputs, kernel="QmmVecQ4WordSubgroupBF16R2S32W2", ns=1000, gap=None, second=None):
    weights, scales = round_size(inputs * outputs // 2), round_size(inputs * outputs // 32)
    sizes = (round_size(2 * inputs), weights, scales, scales, round_size(2 * outputs) if second is None else second)
    return Dispatch(kernel, outputs, (-(-outputs // 64), 1, 1), [[i, 0, s] for i, s in enumerate(sizes)], ns, gap)


class Allocator(unittest.TestCase):
    def test_every_request_is_in_the_range_of_its_size(self):
        for size in (1, 4095, 4096, 4097, (1 << 20) - 1, 1 << 20, (1 << 20) + 1, 5 << 18, (5 << 18) + 1, 1 << 21,
                     (1 << 21) + 1, 25165823, 25165824, 25165825):
            lo, hi = matmul_rate.allocated(round_size(size))
            self.assertTrue(lo <= size <= hi, size)
            self.assertEqual(hi, round_size(size))
            self.assertEqual(round_size(lo), hi, size)
            self.assertLess(round_size(max(lo - 1, 1)), hi if lo > 1 else hi + 1, size)

    def test_a_size_that_the_allocator_never_gives_is_exact(self):
        self.assertEqual(matmul_rate.allocated(508559360), (508559360, 508559360))
        self.assertEqual(matmul_rate.allocated(100), (100, 100))


class Prefill(unittest.TestCase):
    def test_the_true_rate_is_always_in_the_range(self):
        rng = random.Random(7)
        for _ in range(300):
            bits, group = rng.choice([(4, 64), (4, 32), (8, 64), (2, 64), (4, 128)])
            name = FULL_N if (bits, group) == (4, 64) else f"{FULL_N}Q{bits}G{group}"
            outputs, inputs = rng.randrange(1, 800) * 16, rng.randrange(1, 100) * 128
            TILES[name] = TILES[FULL_N]
            calls = [matmul(rng.randrange(2, 700), inputs, outputs, name, bits=bits, group=group,
                            spare=rng.choice([0, 0, 1 << 20])) for _ in range(rng.randrange(1, 5))]
            decode = one_row(inputs, outputs)
            decode.binds[1] = calls[0].binds[1]
            rows, left = matmul_rate.prefill([*calls, decode] if rng.random() < 0.5 else calls)
            self.assertFalse(left, (inputs, outputs))
            true = sum(2 * c.n * inputs for c in calls)
            self.assertLessEqual(sum(r["flop"][0] for r in rows), true)
            self.assertGreaterEqual(sum(r["flop"][1] for r in rows), true)

    def test_a_model_shape_is_exact(self):
        rows, left = matmul_rate.prefill([matmul(63, 2560, 9728), matmul(64, 2560, 9728), matmul(63, 9728, 2560, M16, weights=2)])
        self.assertEqual([r["label"] for r in rows], ["63 rows, 2560 in, 9728 out", "64 rows, 2560 in, 9728 out",
                                                      "63 rows, 9728 in, 2560 out"])
        self.assertEqual(rows[0]["flop"], [2 * 63 * 2560 * 9728] * 2)
        self.assertFalse(left)

    def test_a_kernel_has_one_tile(self):
        """Alone, the small matrix also fits as 9 rows of 2048 or as 3 rows of 6144. The other matrix fixes the tile."""
        small, large = matmul(9, 6144, 2048, weights=1), matmul(9, 2048, 6144, weights=2)
        wide = small._replace(groups=(64, 1, 1))
        self.assertEqual(len(matmul_rate.prefill([wide, large])[0]), 2)
        self.assertEqual(matmul_rate.prefill([wide, large])[0][0]["label"], "9 rows, 6144 in, 2048 out")
        broken = small._replace(groups=(128, 1, 1))  # a 16-wide tile for this one, 32-wide for the other
        _, left = matmul_rate.prefill([broken, large])
        self.assertEqual(left, {FULL_N: 2000})

    def test_a_decode_call_on_the_same_weights_settles_even_row_counts(self):
        """64 rows of 4096 outputs also fit as 32 rows of 8192. A decode output of 8192 bytes holds only 4096."""
        call, true = matmul(64, 2560, 4096), 2 * 64 * 2560 * 4096
        self.assertEqual(matmul_rate.prefill([call])[0][0]["flop"][1], true)
        self.assertLess(matmul_rate.prefill([call])[0][0]["flop"][0], true)
        for name, exact in (("QmmVecQ4ResNormBF16", True), ("QmmVecQ4MultiSubgroupBF16", True),
                            ("QmmVecQ4SwigluBF16R2S32W2Fast", False), ("QmmVecQ4WordSubgroupBatch4BF16", False)):
            decode = one_row(2560, 4096, name)
            decode.binds[1] = call.binds[1]
            low, high = matmul_rate.prefill([call, decode])[0][0]["flop"]
            self.assertEqual((low == true, high), (exact, true), name)
        other = one_row(2560, 4096)  # other weights say nothing
        self.assertLess(matmul_rate.prefill([call, other])[0][0]["flop"][0], true)

    def test_a_decode_input_limits_the_inputs(self):
        call, true = matmul(64, 2560, 4096, spare=1 << 22), 2 * 64 * 2560 * 4096
        self.assertGreater(matmul_rate.prefill([call])[0][0]["flop"][1], true)
        decode = one_row(2560, 4096, "QmmVecQ4SwigluBF16R2S32W2Fast")
        decode.binds[1] = call.binds[1]
        self.assertEqual(matmul_rate.prefill([call, decode])[0][0]["flop"][1], true)

    def test_the_tightest_input_buffer_counts(self):
        calls = [matmul(64, 2560, 4096, spare=1 << 22), matmul(128, 2560, 4096)]
        self.assertEqual(sum(r["flop"][1] for r in matmul_rate.prefill(calls)[0]), 2 * 192 * 2560 * 4096)

    def test_workgroup_counts_round_up(self):
        call = matmul(63, 2560, 1008, M16)
        self.assertEqual(call.groups, (32, 4, 1))
        self.assertEqual(matmul_rate._tiles_of(call, 1008), {(32, 16)})
        self.assertEqual(matmul_rate._tiles_of(call, 504), {(16, 32)})  # as 126 rows
        self.assertEqual(matmul_rate._tiles_of(call._replace(groups=(32, 5, 1)), 1008), set())
        self.assertEqual(matmul_rate._tiles_of(matmul(21, 2560, 1008, batch=3), 1008), {(32, 32), (32, 64), (32, 128), (32, 256)})
        self.assertEqual(matmul_rate._tiles_of(call._replace(groups=(32, 4, 5)), 1008), set())

    def test_repeated_dispatches_keep_their_grid_and_input_bounds(self):
        loose = matmul(64, 2560, 4096, spare=1 << 22, ns=7)
        tight = matmul(64, 2560, 4096, ns=11)
        rows, left = matmul_rate.prefill([loose, loose, tight])
        self.assertFalse(left)
        self.assertEqual(sum(r["flop"][1] for r in rows), 3 * 2 * tight.n * 2560)
        self.assertEqual(sum(r["ns"] for r in rows), 25)

        different_grid = tight._replace(groups=(tight.groups[0], 33, 1))
        rows, left = matmul_rate.prefill([tight, tight, different_grid])
        self.assertEqual((rows, left), ([], {FULL_N: 33}))

    def test_repeated_dispatches_keep_fractional_timing_order(self):
        first = matmul(63, 2560, 9728, ns=float(2**53))
        short = matmul(63, 2560, 9728, X32, ns=1.0)
        (row,), left = matmul_rate.prefill([first, short, short])
        self.assertFalse(left)
        self.assertEqual(row["calls"], 3)
        self.assertEqual(row["ns"], first.ns)
        self.assertEqual(row["kernels"], {FULL_N: first.ns, X32: 2.0})
        self.assertEqual(row["flop"], [3 * 2 * first.n * 2560] * 2)

    def test_a_larger_input_buffer_never_narrows_the_range(self):
        exact = matmul_rate.prefill([matmul(63, 2560, 4096)])[0][0]["flop"]
        loose = matmul_rate.prefill([matmul(63, 2560, 4096, spare=1 << 20)])[0][0]["flop"]
        self.assertLessEqual(loose[0], exact[0])
        self.assertGreaterEqual(loose[1], exact[1])

    def test_32_bit_input_and_batches(self):
        for call in (matmul(63, 2560, 4096, X32), matmul(21, 2560, 4096, batch=3)):
            rows, left = matmul_rate.prefill([call])
            self.assertFalse(left)
            self.assertLessEqual(rows[0]["flop"][0], 2 * 63 * 2560 * 4096)
            self.assertGreaterEqual(rows[0]["flop"][1], 2 * 63 * 2560 * 4096)

    def test_what_the_record_does_not_bound_is_left_out_and_counted(self):
        good = matmul(63, 2560, 9728)
        for bad in (good._replace(kernel="QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64Swiglu"),
                    good._replace(kernel="QmmPrefillNvfp4Coopmat16NaxV2M128K32BF16"),
                    good._replace(binds=good.binds[:4]), good._replace(n=0), good._replace(groups=(0, 0, 0)),
                    good._replace(n=good.n * 4), good._replace(groups=(305, 2, 1)),
                    good._replace(binds=[*good.binds[:2], [12, 0, 1 << 26], [13, 0, 1 << 26], good.binds[4]])):
            rows, left = matmul_rate.prefill([bad])
            self.assertEqual((rows, sum(left.values())), ([], 1000), bad)

    def test_zero_time_is_not_a_rate(self):
        self.assertEqual(matmul_rate.prefill([matmul(63, 2560, 9728, ns=0)]), ([], {}))


class Decode(unittest.TestCase):
    def test_weights_scales_and_biases_are_read_once(self):
        true = 4096 * 12288 // 2 + 2 * (2 * 4096 * 12288 // 64)
        (row,), left = matmul_rate.decode([one_row(4096, 12288, ns=100)] * 3)
        self.assertEqual((row["calls"], row["ns"]), (3, 300))
        self.assertLessEqual(row["bytes"][0], 3 * true)
        self.assertEqual(row["bytes"][1], 3 * true)  # these sizes are allocator sizes
        self.assertGreater(row["bytes"][0], 0.87 * 3 * true)
        self.assertFalse(left)

    def test_a_fused_swiglu_reads_two_matrices(self):
        name = "QmmVecQ4SwigluBF16R2S32W2Fast"
        single = matmul_rate.weight_bytes(one_row(4096, 12288))
        size = round_size(4096 * 12288 // 2)
        self.assertEqual(matmul_rate.weight_bytes(one_row(4096, 12288, name, second=size)), tuple(2 * b for b in single))
        self.assertIsNone(matmul_rate.weight_bytes(one_row(4096, 12288, name, second=4096)))

    def test_kernels_with_more_rows_or_unseen_matrices_are_left_out(self):
        for name in ("QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast", "QmmVecQ4WordSubgroupBatch4BF16",
                     "QmmVecQ4WordSubgroupRows8BF16", "QmmVecFp4WordSubgroupBF16", "QmmVecQ4OutgateResNormBF16"):
            self.assertEqual(matmul_rate.decode([one_row(2048, 6144, name)]), ([], {name: 1000}))


class Report(unittest.TestCase):
    """The rows of `coreglass xray` for a profile written as gpu_profiler.h writes it."""

    def report(self, dispatches, device="AMD Radeon RX 9070 (RADV GFX1201)"):
        """`dispatches` are (submission, start us, Dispatch). A call's time comes from its ticks: 1 tick is 1 ns."""
        names = sorted({d.kernel for _, _, d in dispatches})
        lines = [{"k": "meta", "device": device, "period_ns": 1.0, "valid_bits": 64}, {"k": "kn", "names": names}]
        for sub, start, d in dispatches:
            gx, gy, gz = d.groups
            lines.append({"k": "d", "s": sub, "e": names.index(d.kernel), "n": d.n, "gx": gx, "gy": gy, "gz": gz,
                          "t0": start * 1000, "t1": start * 1000 + d.ns, "b": d.binds})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu.ndjson"
            path.write_text("".join(json.dumps(line) + "\n" for line in lines))
            return xray.build_report([xray.parse(path)], [])

    @staticmethod
    def rows(report, start):
        return [r for r in report["attribution"] if r["label"].startswith(start)]

    def test_rates_and_their_provenance(self):
        report = self.report([(1, 0, matmul(63, 2560, 9728, ns=1_000_000)),
                              (1, 2000, matmul(63, 9728, 2560, M16, ns=2_000_000, weights=2)),
                              (2, 5000, one_row(4096, 12288, ns=100_000))])
        total, first, second = self.rows(report, "prefill matmul")
        flop = 2 * 63 * 2560 * 9728
        self.assertEqual((total["label"], total["unit"], total["prov"]), ("prefill matmul, all shapes", "GFLOP/s", "modeled"))
        self.assertAlmostEqual(total["value"], 2 * flop / 3_000_000, delta=0.5)
        self.assertAlmostEqual(first["value"], flop / 2_000_000, delta=0.5)
        self.assertAlmostEqual(second["value"], flop / 1_000_000, delta=0.5)
        self.assertIn("exact", total["note"])
        self.assertIn(M16, first["note"])
        (reads,) = self.rows(report, "decode weight reads")
        self.assertEqual(reads["unit"], "GB/s")
        true = (4096 * 12288 // 2 + 4 * 4096 * 12288 // 64) / 100_000
        self.assertLessEqual(reads["value"], true)
        self.assertIn(f"at most {true:.1f} GB/s", reads["note"])
        self.assertAlmostEqual(reads["at_most"], true, delta=0.5)
        self.assertFalse(self.rows(report, "no measured time"))

    def test_a_first_dispatch_without_time_is_named_with_the_evidence(self):
        """Honeykrisp stamps the first dispatch of a submission twice with one tick; its work shows as an idle GPU."""
        head = one_row(2048, 248320)
        other = one_row(2048, 6144, "QmmVecQ4ResNormBF16", ns=200_000)
        report = self.report([(1, 0, other), (1, 200, head._replace(ns=4_700_000)), (2, 9700, head._replace(ns=0)),
                              (2, 9700, other), (3, 14850, head._replace(ns=0)), (3, 14850, other)], "Apple M1 (G13G B1)")
        flag = next(f for f in report["flags"] if "no measured time" in f)
        self.assertIn("2 of 6 dispatches", flag)
        self.assertIn("2 of them the first of a submission", flag)
        (row,) = self.rows(report, "no measured time")
        self.assertEqual((row["value"], row["unit"], row["prov"]), (2, "dispatches", "measured"))
        self.assertIn("MB of weights", row["note"])
        self.assertIn("1 timed calls of the same size took 4.700 ms", row["note"])
        self.assertIn("idle for 4.875 ms (median) before each, 9.750 ms in all", row["note"])
        # the calls without time do not raise the rate of the others
        self.assertTrue(all(r["value"] < 70 for r in self.rows(report, "decode weight reads")))

    def test_a_dispatch_without_ticks_is_named_as_untimed(self):
        """The producer writes t0/t1 only while the query pool and the counter allow; a dispatch without them is
        untimed, not absent."""
        d = one_row(2048, 6144, "QmmVecQ4ResNormBF16", ns=200_000)
        gx, gy, gz = d.groups
        rec = {"k": "d", "s": 2, "e": 0, "n": d.n, "gx": gx, "gy": gy, "gz": gz, "b": d.binds}
        lines = [{"k": "meta", "device": "x", "period_ns": 1.0, "valid_bits": 64},
                 {"k": "kn", "names": [d.kernel]},
                 {"k": "d", "s": 1, "e": 0, "n": d.n, "gx": gx, "gy": gy, "gz": gz, "t0": 0, "t1": 200_000,
                  "b": d.binds},
                 rec]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu.ndjson"
            path.write_text("".join(json.dumps(line) + "\n" for line in lines))
            report = xray.build_report([xray.parse(path)], [])
        flag = next(f for f in report["flags"] if "no measured time" in f)
        self.assertIn("1 of 2 dispatches", flag)
        (row,) = self.rows(report, "no measured time")
        self.assertEqual((row["value"], row["unit"]), (1, "dispatches"))
        self.assertIn(d.kernel, row["label"])
        self.assertIn("1 timed calls of the same size took 0.200 ms", row["note"])

    def test_time_without_a_rate_is_a_flag(self):
        report = self.report([(1, 0, matmul(63, 2560, 9728, "QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64Swiglu"))])
        self.assertFalse(self.rows(report, "prefill matmul"))
        self.assertTrue(any("no rate for 0.001 of 0.001 ms" in f and "Swiglu" in f for f in report["flags"]))

    def test_a_faster_kernel_of_the_same_shape_is_an_improvement(self):
        before, after = (self.report([(1, 0, matmul(63, 2560, 9728, kernel, ns=ns))])
                         for kernel, ns in ((FULL_N, 1_100_000), (M16, 1_000_000)))
        rows = [r for r in xray.diff(before, after)["deltas"] if r["unit"] == "GFLOP/s"]
        self.assertEqual([(r["label"], r["direction"]) for r in rows],
                         [("prefill matmul, 63 rows, 2560 in, 9728 out", "improvement")])

    def test_a_diff_does_not_call_a_wider_range_a_regression(self):
        def row(value, most):
            return {"attribution": [xray._att("gpu", "prefill matmul, all shapes", value, "GFLOP/s", "p", at_most=most)]}

        for before, after, direction in (((100, 110), (95, 104.5), "regression"), ((95, 104.5), (100, 110), "improvement"),
                                         ((100, 104), (90, 93.6), "regression"), ((100, 104), (110, 114.4), "improvement"),
                                         ((100, 100), (60, 110), "changed"), ((60, 110), (100, 100), "changed"),
                                         ((100, 100), (50, 90), "regression"), ((50, 90), (100, 100), "improvement")):
            d = xray.diff(row(*before), row(*after))
            self.assertEqual(d["deltas"][0]["direction"], direction, (before, after))
            self.assertEqual(xray.diff_gate(d) is not None, direction == "regression")
            self.assertEqual(d["value_totals"], {})  # a sum of rates means nothing
        self.assertEqual(xray._diff_fold(row(100, 104)["attribution"] * 2)["at_most"], 208)
        two = {"attribution": row(100, 104)["attribution"] * 2}  # two receipts on each side
        self.assertEqual(xray.diff(two, {"attribution": row(90, 93.6)["attribution"] * 2})["deltas"][0]["direction"],
                         "regression")

    def test_records_without_buffers_still_parse(self):
        bare = Dispatch("AddF32", 4, (1, 1, 1), [], 1000, None)
        report = self.report([(1, 0, bare)])
        self.assertFalse(self.rows(report, "prefill matmul") + self.rows(report, "decode") + self.rows(report, "no measured"))


class FastPathEdgeCases(unittest.TestCase):
    """Edge cases exercising the cached shape-solver, buffer-id limit index, and inverted untimed matcher."""

    def test_limits_multiple_offsets_on_one_buffer_id(self):
        """Two distinct weight matrices packed at different offsets of the same buffer id keep separate limits."""
        # 2048 x 1040 has allocator rounding slack up to K=2112, while decode input (4096 B) pins K <= 2048.
        a = matmul(63, 2048, 1040, weights=1, spare=1 << 22)
        b = matmul(63, 2048, 1040, weights=1, spare=1 << 22)
        a.binds[1] = [99, 0, a.binds[1][2]]
        b.binds[1] = [99, 1 << 24, b.binds[1][2]]
        dec_a = one_row(2048, 1040, "QmmVecQ4ResNormBF16")
        dec_a.binds[1] = [99, 0, dec_a.binds[1][2]]
        rows, left = matmul_rate.prefill([a, b, dec_a])
        self.assertFalse(left)
        self.assertEqual(len(rows), 2, rows)
        exact_flop = 2 * 63 * 2048 * 1040
        flops = sorted(r["flop"] for r in rows)
        self.assertEqual(flops[0][1], exact_flop)
        self.assertGreater(flops[1][1], exact_flop)

    def test_limits_extended_binding_tuple_length(self):
        """Bindings with more than three elements fall back cleanly without dropping limits."""
        call = matmul(63, 2048, 1040, weights=5, spare=1 << 22)
        call.binds[1] = [51, 0, call.binds[1][2], 7]
        dec = one_row(2048, 1040, "QmmVecQ4ResNormBF16")
        dec.binds[1] = [51, 0, dec.binds[1][2], 7]
        rows, left = matmul_rate.prefill([call, dec])
        self.assertFalse(left)
        exact_flop = 2 * 63 * 2048 * 1040
        self.assertEqual(rows[0]["flop"][1], exact_flop)

    def test_multi_layer_shared_shape_cache_respects_per_matrix_limits(self):
        """Identical shapes across layers do not share cached fits when decode limits differ."""
        layer0 = matmul(63, 2048, 1040, weights=10, spare=1 << 22)
        layer1 = matmul(63, 2048, 1040, weights=11, spare=1 << 22)
        dec0 = one_row(2048, 1040, "QmmVecQ4ResNormBF16")
        dec0.binds[1] = layer0.binds[1]
        rows, left = matmul_rate.prefill([layer0, layer1, dec0])
        self.assertFalse(left)
        self.assertEqual(len(rows), 2, rows)
        exact_flop = 2 * 63 * 2048 * 1040
        flops = sorted(r["flop"] for r in rows)
        self.assertEqual(flops[0][1], exact_flop)
        self.assertGreater(flops[1][1], exact_flop)

    def test_untimed_preserves_timed_bucket_order_with_repeated_and_interleaved_work_keys(self):
        """Untimed dispatches with repeated and interleaved work keys collect matching timed ns once in exact order."""
        w1 = one_row(2048, 4096, "QmmVecQ4ResNormBF16", ns=0, gap=100)
        w2 = one_row(2048, 6144, "QmmVecQ4ResNormBF16", ns=0, gap=200)
        other = one_row(2048, 2048, "QmmVecQ4WordSubgroupBF16R2S32W2", ns=555)
        dispatches = [
            w2._replace(ns=21, gap_ns=None),
            w1._replace(ns=11, gap_ns=None),
            other,
            w1,
            w2,
            w1._replace(ns=12, gap_ns=None),
            w1,  # repeated work key after w2: must not duplicate w1's timed calls
            w2._replace(ns=22, gap_ns=None),
        ]
        (row,) = matmul_rate.untimed(dispatches)
        self.assertEqual(row["calls"], 3)
        self.assertEqual(row["gaps"], [100, 200, 100])
        self.assertEqual(row["timed"], [11, 12, 21, 22])

    def test_untimed_empty_when_all_dispatches_are_timed(self):
        self.assertEqual(matmul_rate.untimed([one_row(2048, 4096, ns=100), matmul(63, 2560, 4096, ns=500)]), [])

    def test_decode_float_order_short_binds_and_nan_timings(self):
        """Decode keeps exact float summation order across distinct output sizes and leaves short binds out."""
        a = one_row(2048, 4096, "QmmVecQ4ResNormBF16", ns=float(2**53))
        b = one_row(2048, 4096, "QmmVecQ4ResNormBF16", ns=1.0, second=16384)
        short = a._replace(binds=a.binds[:4], ns=50.0)
        (row,), left = matmul_rate.decode([a, b, b, short])
        self.assertEqual(row["calls"], 3)
        self.assertEqual(row["ns"], float(2**53))
        self.assertEqual(left, {"QmmVecQ4ResNormBF16": 50.0})

        nan_d = one_row(2048, 4096, "QmmVecQ4ResNormBF16", ns=float("nan"), gap=77)
        (u_row,) = matmul_rate.untimed([nan_d, one_row(2048, 4096, "QmmVecQ4ResNormBF16", ns=42)])
        self.assertEqual((u_row["calls"], u_row["gaps"], u_row["timed"]), (1, [77], [42]))


if __name__ == "__main__":
    unittest.main()
