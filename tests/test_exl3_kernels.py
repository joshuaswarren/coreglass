"""EXL3 GEMV K-slabs and the fused sandwich RMSNorm: GPU profiles and the two A/B benches of omarchy-mlx#2742."""

import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from coreglass import exl3_kernels as ek
from coreglass import xray
from coreglass.matmul_rate import Dispatch

MIB = 1 << 20
RX = "AMD Radeon RX 9070 (RADV GFX1201)"
SINGLE, SLAB, SPLIT = "Exl3GemvMrF32", "Exl3GemvMrKslabF32", "Exl3GemvMrKsplitF32"
# turboderp-org/exllamav3#813, lm_head table (Radeon AI PRO R9700, ROCm): shape, MiB, single pass us, K-slabs us, GB/s of
# both. The table has no time for 2560x245760x8: its text gives 620.6 GB/s.
UPSTREAM = (("2560x248320x7", 530.5, 896.9, 897.2, 620.2, 619.9), ("4096x151936x8", 593.5, 1000.7, 996.9, 621.9, 624.3),
            ("2560x245760x8", 600.0, 1013.8, 1013.8, 620.6, 620.6), ("2560x248320x8", 606.2, 1178.6, 1016.3, 539.4, 625.5),
            ("4096x248320x6", 727.5, 1357.5, 1233.5, 561.9, 618.4), ("4096x248320x8", 970.0, 1752.8, 1626.9, 580.3, 625.2))


def round_size(size):
    """omarchy-mlx allocator.cpp, round_size."""
    if size <= 4096:
        return 4096
    if size > MIB:
        step = (1 << size.bit_length() - 1) // 8
        return step * ((size + step - 1) // step)
    return 4096 * ((size + 4095) // 4096)


def gemv(inputs=2560, outputs=248320, bits=8, rows=1, kernel=SINGLE, ns=1_000_000, trellis=1, out=9, split=1, new=False):
    """One dispatch as Exl3GemvMr::eval_gpu records it. The profiler keeps five buffers, so the accumulators are cut."""
    sizes = (4 * rows * inputs, inputs * outputs * bits // 8, 2 * inputs, 2 * outputs, 4 * rows * outputs * split)
    ids = (5, 100 + trellis, 6, 7, out)
    return Dispatch(kernel, outputs // 128, (outputs // 128, split, 1),
                    [[i, 0, round_size(s)] for i, s in zip(ids, sizes, strict=True)], ns, 0 if new else None)


def other(kernel="AddF32", groups=(500, 1, 1), n=128000, ns=1000, new=False):
    return Dispatch(kernel, n, groups, [], ns, 0 if new else None)


def norm(rows=1, width=6656, ns=20_000):
    return other(ek.SANDWICH, (rows, 1, 1), rows * width, ns)


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def profile(self, dispatches, device=RX, name="gpu.ndjson"):
        """The xray report of these dispatches, written as gpu_profiler.h writes them. One tick is one ns."""
        names = sorted({d.kernel for d in dispatches})
        lines = [{"k": "meta", "device": device, "period_ns": 1.0, "valid_bits": 64}, {"k": "kn", "names": names}]
        now, submission = 1000, 1
        for d in dispatches:
            submission += d.gap_ns is not None
            gx, gy, gz = d.groups
            lines.append({"k": "d", "s": submission, "e": names.index(d.kernel), "n": d.n, "gx": gx, "gy": gy, "gz": gz,
                          "t0": now, "t1": now + d.ns, "b": d.binds})
            now += d.ns
        path = self.tmp / name
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        return xray.ingest([path])

    def bench(self, doc, name="bench.json"):
        path = self.tmp / name
        path.write_text(json.dumps(doc))
        return xray.ingest([path])

    @staticmethod
    def rows(report, start=""):
        return {r["label"]: r for r in report["attribution"] if r["label"].startswith(start)}


class Plan(unittest.TestCase):
    """exl3_kslab.h."""

    def test_the_shapes_of_upstream(self):
        for shape, mib, *_ in UPSTREAM:
            inputs, outputs, bits = map(int, shape.split("x"))
            size = inputs * outputs * bits // 8
            self.assertAlmostEqual(size / MIB, mib, delta=0.06)
            self.assertEqual(ek.slabs(size, inputs, "auto"), 2 if mib > 600 else 1, shape)

    def test_a_slab_fits_the_target(self):
        rng = random.Random(5)
        for _ in range(500):
            blocks, block, limit = rng.randrange(2, 64), rng.randrange(1, 40 * MIB), rng.randrange(1, 600)
            count = ek.slabs(blocks * block, blocks * 128, str(limit))
            each = math.ceil(blocks / count)
            if blocks * block <= limit * MIB:
                self.assertEqual(count, 1)
            else:
                self.assertTrue(each * block <= limit * MIB or each == 1)
                self.assertTrue(count == 1 or math.ceil(blocks / (count - 1)) * block > limit * MIB)

    def test_other_values_of_the_switch_are_one_pass(self):
        for setting in (None, "", "0", "-5", "5MB", "AUTO", "9999999", 0):
            self.assertEqual(ek.slabs(970 * MIB, 4096, setting), 1, setting)
        self.assertEqual(ek.slabs(970 * MIB, 128, "auto"), 1)  # one block of inputs

    def test_the_target_is_smaller_than_the_limit_and_blocks_round_up(self):
        self.assertEqual(ek.slabs(1100 * MIB, 4096, "auto"), 3)
        self.assertEqual([ek.slabs(2 * MIB + more, 512, "1") for more in (0, 1)], [1 + 1, 4])


class Gpus(unittest.TestCase):
    def test_compute_units(self):
        for name, count in ((RX, 56), ("AMD Radeon RX 9070 XT (RADV GFX1201)", 64), ("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 20),
                            ("NVIDIA GeForce RTX 5060 Ti", 36), ("AMD Radeon RX 9070 GRE (RADV GFX1201)", None),
                            ("Apple M1 Max (G13C C0)", None), ("NVIDIA GeForce RTX 5060", None), (None, None)):
            self.assertEqual(ek.cores(name), count, name)

    def test_bandwidth_is_that_of_the_same_gpu(self):
        self.assertEqual(ek.bandwidth(RX), (610.0, "AMD Radeon RX 9070"))
        self.assertEqual(ek.bandwidth("{'device_name': 'Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)'}")[0], 442.0)
        for name in ("AMD Radeon RX 9070 XT (RADV GFX1201)", "NVIDIA GeForce RTX 3090 Ti", "Apple M1 Max (G13C C0)", ""):
            self.assertIsNone(ek.bandwidth(name), name)


class Profile(Files):
    size = 2560 * 248320  # 8 bits: 606.25 MiB, in a buffer of 640 MiB

    def test_a_chain_of_slabs_is_one_read(self):
        """Both slabs bind all of the trellis. Read as two calls, the rate would be twice as high."""
        token = [other(new=True), gemv(kernel=SLAB, ns=600_000), gemv(kernel=SLAB, ns=500_000), other()]
        report = self.profile(token * 3)
        (row,) = self.rows(report, "EXL3").values()
        self.assertEqual(row["label"], "EXL3 GEMV, 1 row, 248320 out, 640 MiB")
        self.assertLessEqual(row["value"], self.size / 1.1e6)
        self.assertGreaterEqual(row["at_most"], self.size / 1.1e6)
        self.assertLess(row["at_most"] / row["value"], 1.13)
        self.assertIn("K-slabs, 3 calls, 6 dispatches, 3.300 ms; 2 slabs of at most 320 MiB; 1940 workgroups on 56", row["note"])

    def test_a_submission_can_start_inside_a_chain(self):
        chain = [gemv(kernel=SLAB), gemv(kernel=SLAB, new=True)]
        self.assertEqual(ek.gemv([other(), *chain, other(), *chain])[0][0]["calls"], (2, 2))
        four = [gemv(kernel=SLAB), gemv(kernel=SLAB), gemv(kernel=SLAB, new=True), gemv(kernel=SLAB)]
        self.assertEqual(ek.gemv([other(), *four, other(), *four])[0][0]["calls"], (2, 4))  # two of four, or four of two

    def test_chains_with_nothing_between_them_give_a_range(self):
        chain = [gemv(kernel=SLAB, new=True), gemv(kernel=SLAB), gemv(kernel=SLAB)]
        (row,), left = ek.gemv(chain * 4)
        self.assertEqual((row["calls"], left), ((1, 4), 0))
        self.assertEqual(ek.gemv([*chain, *(d._replace(binds=[*d.binds[:4], [77, 0, d.binds[4][2]]]) for d in chain)])[0][0]["calls"], (2, 2))
        report = self.profile(chain * 4)
        self.assertIn("1 to 4 calls", next(iter(self.rows(report, "EXL3").values()))["note"])

    def test_one_slab_alone_is_no_chain(self):
        self.assertEqual(ek.gemv([gemv(kernel=SLAB, ns=7), other()]), ([], 7))

    def test_only_the_call_without_a_time_is_left_out(self):
        for calls in ([gemv(), gemv(ns=0), gemv()],
                      [gemv(kernel=SLAB), gemv(kernel=SLAB), other(), gemv(kernel=SLAB, ns=0), gemv(kernel=SLAB, ns=9), other(),
                       gemv(kernel=SLAB), gemv(kernel=SLAB)]):
            (row,), left = ek.gemv(calls)
            self.assertEqual(row["calls"], (2, 2))
            self.assertEqual((row["ns"] % 1_000_000, left), (0, sum(d.ns for d in calls if d.ns == 9)))
        report = self.profile([gemv(kernel=SLAB, ns=0), gemv(kernel=SLAB, ns=2_000_000)])
        self.assertTrue(any("no rate for 2.000 ms" in f for f in report["flags"]))

    def test_a_split_reads_once_and_its_reduce_pass_takes_time(self):
        reduce = Dispatch(ek.SPLIT_REDUCE, 32, (32, 1, 1), [], 100_000, None)
        split = gemv(4096, 4096, 4, rows=4, kernel=SPLIT, ns=300_000, split=32)
        (row,), left = ek.gemv([split, reduce, other(), split, reduce])
        self.assertEqual((row["calls"], row["ns"], row["rows"], row["workgroups"], left), ((2, 2), 800_000, 4, 1024, 0))
        self.assertEqual(ek.gemv([split]), ([], 300_000))

    def test_split_with_untimed_dispatch_leaves_out_the_whole_call(self):
        split = gemv(4096, 4096, 4, rows=4, kernel=SPLIT, ns=300_000, split=32)
        reduce = other(ek.SPLIT_REDUCE, ns=100_000)
        calls = [split, reduce, split, reduce._replace(ns=0), split._replace(ns=0), reduce, split]
        (row,), left = ek.gemv(calls)
        self.assertEqual((row["calls"], row["dispatches"], row["ns"], left), ((1, 1), 2, 400_000, 700_000))

    def test_rows_of_input(self):
        for outputs in (4096, 151936, 248320):
            for rows in (1, 2, 3, 4):
                self.assertIn(ek.gemv([gemv(outputs=outputs, rows=rows)])[0][0]["rows"], (rows, None))
        self.assertEqual(ek.gemv([gemv(outputs=248320, rows=3)])[0][0]["rows"], 3)
        self.assertIsNone(ek.gemv([gemv(outputs=128, rows=2)])[0][0]["rows"])  # 1 to 4 rows fill the same page

    def test_incomplete_records(self):
        good = gemv(ns=5)
        for bad in (good._replace(binds=good.binds[:4]), good._replace(groups=(0, 1, 1)), good._replace(binds=[[1, 0, 0]] * 5)):
            self.assertEqual(ek.gemv([bad]), ([], 5))

    def test_the_grid_and_the_measured_bandwidth(self):
        small, large = gemv(4096, 4096, 4, ns=794_900, trellis=2), gemv(ns=1_178_600)
        report = self.profile([small, large])
        rows = self.rows(report, "EXL3")
        note = rows["EXL3 GEMV, 1 row, 4096 out, 8 MiB"]["note"]
        self.assertIn("32 workgroups on 56 compute units", note)
        self.assertNotIn("600 MiB", note)
        self.assertIn("the loss above 600 MiB that K-slabs avoid was measured at 539.4 to 620.6 GB/s",
                      rows["EXL3 GEMV, 1 row, 248320 out, 640 MiB"]["note"])
        (head,) = [h for h in report["headroom"] if "trellis" in h["label"]]  # 8 MiB can come from a cache
        self.assertEqual((head["ceiling"], head["unit"]), (610.0, "GB/s"))
        self.assertIn("248320 out", head["label"])

    def test_the_share_of_small_grids(self):
        report = self.profile([other(groups=(56, 1, 1), ns=3000), other("RowNorm", (1, 1, 1), ns=700), other("Sdpa", (4, 4, 1), ns=300)])
        row = self.rows(report, "GPU time with fewer")["GPU time with fewer workgroups than compute units"]
        self.assertEqual((row["value"], row["unit"]), (25.0, "%"))
        self.assertIn("RowNorm (1), Sdpa (16)", row["note"])
        self.assertFalse(self.rows(self.profile([other()], device="Apple M1 Max (G13C C0)"), "GPU time with fewer"))

    def test_sandwich_norms(self):
        report = self.profile([norm(ns=10_000), norm(ns=0), norm(ns=30_000), norm(8, ns=50_000), norm()._replace(n=6657 * 3, groups=(2, 1, 1))])
        rows = self.rows(report, "sandwich")
        self.assertEqual({k: (r["value"], r["unit"]) for k, r in rows.items()},
                         {"sandwich RMSNorm, 1 row x 6656": (20.0, "us/boundary"), "sandwich RMSNorm, 8 rows x 6656": (50.0, "us/boundary")})
        self.assertIn("2 boundaries, 0.040 ms; 1 workgroup on 56 compute units", rows["sandwich RMSNorm, 1 row x 6656"]["note"])
        unknown = self.profile([norm()], device="Apple M2 Max (G14C B1)")
        self.assertIn("number of compute units of this GPU is not known", next(iter(self.rows(unknown, "sandwich").values()))["note"])

    def test_two_ways_in_one_profile_and_in_two(self):
        single, chain = gemv(ns=1_178_600), [gemv(kernel=SLAB, ns=508_150)] * 2
        both = self.rows(self.profile([single, other(), *chain]), "EXL3")
        self.assertEqual(sorted(both), ["EXL3 GEMV, 1 row, 248320 out, 640 MiB, K-slabs", "EXL3 GEMV, 1 row, 248320 out, 640 MiB, single pass"])
        before, after = self.profile([single, other()], name="a.ndjson"), self.profile([*chain, other()], name="b.ndjson")
        moved = [r for r in xray.diff(before, after)["deltas"] if r["label"].startswith("EXL3")]
        self.assertEqual([r["direction"] for r in moved], ["improvement"])
        self.assertEqual([r["direction"] for r in xray.diff(after, before)["deltas"] if r["label"].startswith("EXL3")], ["regression"])


class SlabBench(Files):
    @staticmethod
    def doc(rows=None, device="{'device_name': 'AMD Radeon RX 9070 (RADV GFX1201)'}", **extra):
        rows = rows or [(shape, single, slab) for shape, _, single, slab, *_ in UPSTREAM]
        return {"provenance": "p", "device": device, "slab_mb": "auto", "rows": [
            {"shape": shape, "bit_diffs": 0, "single_gb_s": -1, "samples_us": {"A": [single - 5, single, single + 9], "B": [slab]}}
            for shape, single, slab in rows], **extra}

    def test_the_table_of_upstream(self):
        report = self.bench(self.doc())
        self.assertEqual((report["skipped"], report["flags"]), ([], []))
        rows = self.rows(report)
        for shape, mib, _, _, single, slab in UPSTREAM:
            inputs, outputs, bits = shape.split("x")
            name = f"EXL3 GEMV, {inputs} in, {outputs} out, {bits} bits"
            self.assertAlmostEqual(rows[f"{name}, single pass"]["value"], single, delta=0.11)
            if mib > 600:
                self.assertAlmostEqual(rows[f"{name}, K-slabs"]["value"], slab, delta=0.11)
                self.assertIn("faster (the controls move by up to 0.38%)", rows[f"{name}, K-slabs"]["note"])
            else:
                self.assertNotIn(f"{name}, K-slabs", rows)
                self.assertIn("control", rows[f"{name}, single pass"]["note"])
        step = rows["EXL3 GEMV, single pass: change of the read rate above the slab limit"]
        self.assertAlmostEqual(step["value"], 100 * (539.4 / 620.6 - 1), delta=0.05)
        self.assertIn("620.6 GB/s at 600.0 MiB, 539.4 GB/s at 606.2 MiB", step["note"])
        self.assertEqual({h["ceiling"] for h in report["headroom"]}, {610.0})
        (head,) = [h for h in report["headroom"] if "2560 in, 248320 out, 8 bits" in h["label"]]
        self.assertAlmostEqual(head["value"], 625.5, delta=0.11)
        self.assertGreater(head["value"], head["ceiling"])
        self.assertNotIn("bounds_gate", report)

    def test_no_loss_above_the_limit(self):
        """A kernel that is far from the memory bandwidth reads 606 MiB as fast as 600 MiB."""
        rows = [("2560x245760x8", 60000, 60300), ("2560x248320x8", 60625, 60700)]
        report = self.bench(self.doc(rows))
        self.assertTrue(any("K-slabs have nothing to win back" in f for f in report["flags"]))
        self.assertIn("within the noise", self.rows(report)["EXL3 GEMV, 2560 in, 248320 out, 8 bits, K-slabs"]["note"])
        slower = self.rows(self.bench(self.doc([rows[0], ("2560x248320x8", 60625, 62000)])))
        self.assertIn("slower", slower["EXL3 GEMV, 2560 in, 248320 out, 8 bits, K-slabs"]["note"])

    def test_the_step_compares_the_nearest_shapes_with_the_same_inputs_and_bits(self):
        found = ek.slab_bench(self.doc())
        self.assertEqual([s["outputs"] for s in found["step"]], [245760, 248320])
        self.assertIsNone(ek.slab_bench(self.doc([("2560x245760x8", 9, 9), ("4096x248320x8", 9, 9)]))["step"])

    def test_runs_that_do_not_answer_the_question(self):
        for rows, words in (([("4096x248320x8", 9, 8)], "noise of this run is not known"), ([("2560x245760x8", 9, 8)], "nothing was compared")):
            self.assertTrue(any(words in f for f in self.bench(self.doc(rows))["flags"]), words)
        self.assertIn("noise not known", ek.slab_bench(self.doc([("4096x248320x8", 9, 8)]))["shapes"][0]["verdict"])

    def test_a_slab_size_moves_the_limit(self):
        self.assertEqual([s["slabs"] for s in ek.slab_bench(self.doc(slab_mb="256"))["shapes"]], [3, 3, 3, 3, 3, 4])

    def test_different_bits_and_broken_files(self):
        doc = self.doc()
        doc["rows"][3]["bit_diffs"] = 4
        self.assertTrue(any("2560x248320x8: the arms returned different bits (4 values)" in f for f in self.bench(doc)["flags"]))
        for change in ({"shape": "2560x248320"}, {"shape": "0x8x8"}, {"shape": "128x128x9"}, {"bit_diffs": None}, {"bit_diffs": True},
                       {"samples_us": None}, {"samples_us": {"A": [1], "B": []}}, {"samples_us": {"A": [1], "B": [float("nan")]}},
                       {"samples_us": {"A": [0], "B": [1]}}):
            doc = self.doc()
            doc["rows"][1].update(change)
            self.assertIn("rows[1]" if "bit_diffs" not in change else "4096x151936x8", self.bench(doc)["skipped"][0]["error"], change)
        self.assertTrue(self.bench({"slab_mb": "auto", "rows": []})["skipped"])


class NormBench(Files):
    @staticmethod
    def doc(*rows, device="AMD Radeon RX 9070 (RADV GFX1201)"):
        return {"provenance": "p", "device": device, "chain": 16, "rows": [
            {"rows": r, "dims": 6656, "bit_diffs": 0, "composed_us": -1, "fused_us": -1, "samples_us": {"A": [a], "B": [b - 1, b, b + 5]}}
            for r, a, b in rows]}

    def test_each_row_count_gives_both_arms(self):
        report = self.bench(self.doc((1, 40.0, 30.0), (2048, 100.0, 110.0)))
        rows = self.rows(report)
        self.assertEqual((rows["sandwich RMSNorm, 1 row x 6656, separate ops"]["value"], rows["sandwich RMSNorm, 1 row x 6656, fused"]["value"]), (40.0, 30.0))
        self.assertIn("-25.00% time; 1 workgroup on 56 compute units", rows["sandwich RMSNorm, 1 row x 6656, fused"]["note"])
        self.assertEqual(report["flags"], ["[sandwich-norm-bench] 2048 x 6656: the fused norm is 10.0% slower than the separate ops"])

    def test_a_slower_build_is_a_regression(self):
        d = xray.diff(self.bench(self.doc((1, 40.0, 30.0)), "a.json"), self.bench(self.doc((1, 40.0, 36.0)), "b.json"))
        self.assertEqual([(r["label"], r["direction"]) for r in d["deltas"]], [("sandwich RMSNorm, 1 row x 6656, fused", "regression")])

    def test_different_bits_and_broken_files(self):
        doc = self.doc((1, 40.0, 30.0))
        doc["rows"][0]["bit_diffs"] = 2
        self.assertTrue(any("different bits" in f for f in self.bench(doc)["flags"]))
        for change in ({"rows": 0}, {"dims": "6656"}, {"samples_us": {"A": [1]}}):
            doc = self.doc((1, 40.0, 30.0))
            doc["rows"][0].update(change)
            self.assertTrue(self.bench(doc)["skipped"], change)


if __name__ == "__main__":
    unittest.main()
