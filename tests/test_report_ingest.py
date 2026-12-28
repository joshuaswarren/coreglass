"""Parity for the report-ingest fast path: pooled capture loads, stat-keyed
records/phases memos, the fused per-phase accumulator and the single-pass
column transpose all must produce exactly the old pipeline's output."""
import json
import multiprocessing as mp
import os
import random
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_report_ingest as refbench

from coreglass import build, compare, ingest, model, remote


def ref_slide_mean(series, k):  # the retired double-slice windowed mean
    return [sum(series[max(0, i - k + 1):i + 1]) / len(series[max(0, i - k + 1):i + 1])
            for i in range(len(series))]


def _twice(x):  # module-level so the fork pool can pickle it
    return x * 2


def _worker_pid(_):
    return os.getpid()


def _sentinel_error(_):
    raise RuntimeError("map_pool sentinel")


class ReportIngest(unittest.TestCase):
    def setUp(self):
        remote._RECORDS_MEMO.clear()
        remote._PHASES_MEMO.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def cap(self, name="cap.jsonl", n=600, seed=7):
        return str(refbench.gen_capture(self.dir / name, n=n, seed=seed))

    def test_capture_matches_reference(self):
        path = self.cap()
        self.assertEqual(refbench._ref_capture(path), ingest.capture(path))

    def test_phases_matches_reference(self):
        path = self.cap(n=400)
        self.assertEqual(refbench._ref_phases(path), remote.phases(path))

    def test_phases_matches_reference_without_manifest(self):
        path = self.cap(n=400, seed=9)
        Path(path).with_suffix(".run.json").unlink()  # mark-span path instead of step spans
        self.assertEqual(refbench._ref_phases(path), remote.phases(path))

    def test_phases_matches_reference_with_ragged_timestamps(self):
        # An unordered t column must take the filter path, not the bisect slice.
        rng = random.Random(11)
        meta = {"meta": {"host": "h", "kernel": "k", "hz": 10, "ncpu": 2,
                         "clusters": [{"name": "p0", "label": "E", "cpus": [0, 1], "max_khz": 1}],
                         "rails": ["heatpipe"], "irq": ["gpu_fw"], "engines": [], "gpus": []}}
        lines = [json.dumps(meta)]
        ts = [0.0, 0.3, 0.1, 0.7, 0.2, 0.9, 0.5]
        for t in ts:
            lines.append(json.dumps({"t": t, "cpu": [rng.random(), rng.random()], "khz": {},
                                     "w": {"heatpipe": rng.uniform(1, 9)}, "c": {}, "irq": {"gpu_fw": 3.0},
                                     "sys": {}, "proc": {"cpu": 0.5}, "mem_gb": 1}))
        lines.append(json.dumps({"t": 0.15, "mark": "a"}))
        lines.append(json.dumps({"t": 0.6, "mark": "b"}))
        path = self.dir / "ragged.jsonl"
        path.write_text("\n".join(lines) + "\n")
        self.assertEqual(refbench._ref_phases(str(path)), remote.phases(str(path)))

    def test_slide_mean_edges(self):
        rng = random.Random(5)
        for k in (1, 3, 10):
            for n in (0, 1, k - 1, k, k * 4 + 2):
                xs = [rng.uniform(-1e3, 1e3) for _ in range(n)]
                got = ingest._slide_mean(xs, k)
                want = ref_slide_mean(xs, k)
                self.assertEqual(want, got)

    def test_parallel_load_matches_serial(self):
        items = [self.cap("a.jsonl", seed=1), self.cap("b.jsonl", n=300, seed=2)]
        pooled = build.load(items)
        serial = model.merge([model.load_part(ingest.capture(p)) for p in items])
        self.assertEqual(serial, pooled)

    def test_load_error_is_systemexit(self):
        path = self.cap()
        with self.assertRaises(SystemExit):
            build.load([path, str(self.dir / "missing-bundle.json")])

    def test_records_memo_shares_and_revalidates(self):
        path = self.cap()
        first = remote._records(path)
        self.assertIs(first, remote._records(path))
        src = Path(path).read_text()
        Path(path).write_text(src + json.dumps({"t": 9999.0, "cpu": [0.5] * 8, "khz": {}, "w": {}, "c": {},
                                               "irq": {}, "sys": {}, "proc": {}, "mem_gb": 1.0}) + "\n")
        second = remote._records(path)
        self.assertIsNot(first, second)
        self.assertEqual(len(second), len(first) + 1)

    def test_phases_memo_shares_and_revalidates(self):
        path = self.cap(n=200)
        first = remote.phases(path)
        self.assertIs(first, remote.phases(path))
        manifest = Path(path).with_suffix(".run.json")
        steps = json.loads(manifest.read_text())["steps"]
        manifest.write_text(json.dumps({"steps": steps[:2]}))  # same capture, changed manifest
        second = remote.phases(path)
        self.assertIsNot(first, second)
        self.assertEqual(len(second["phases"]), 3)  # idle + 2 steps

    def test_threaded_compare_and_build_never_start_a_fork_pool(self):
        paths = [self.cap("a.jsonl", seed=1), self.cap("b.jsonl", seed=2)]

        def request():
            runs = remote.phases_many(paths)
            specs = [f"{p}#{run['results'][0]['label']}" for p, run in zip(paths, runs)]
            return compare.variants(specs), build.load(paths)

        # Fail before a real fork could inherit a locked stderr and hang the test.
        with (
            patch.object(mp, "get_context", side_effect=AssertionError("pool in threaded server")),
            ThreadPoolExecutor(max_workers=1) as server,
        ):
            variants, report = server.submit(request).result()
            # The main thread is also unsafe while the server thread is alive.
            self.assertEqual([2, 4], remote.map_pool(_twice, [1, 2]))
        self.assertEqual(len(variants), 2)
        self.assertEqual(report, model.merge([model.load_part(ingest.capture(p)) for p in paths]))

    def test_map_pool_order_and_single_item(self):
        got = remote.map_pool(_twice, [1, 2, 3])
        self.assertEqual([2, 4, 6], got)
        self.assertEqual([4], remote.map_pool(_twice, [2]))

    @unittest.skipUnless("fork" in mp.get_all_start_methods(), "the pool needs a fork context")
    def test_map_pool_runs_items_in_worker_processes(self):
        # A picklable fn must really leave the caller's process; a lambda here
        # would silently take the serial fallback and prove nothing.
        got = remote.map_pool(_worker_pid, [0, 1, 2, 3])
        self.assertEqual(len(got), 4)
        self.assertTrue(all(pid != os.getpid() for pid in got),
                        "no item ran in a worker; the pool path is dead")

    def test_map_pool_worker_exception_propagates_unchanged(self):
        with self.assertRaises(RuntimeError) as cm:
            remote.map_pool(_sentinel_error, [1, 2])
        self.assertEqual(str(cm.exception), "map_pool sentinel")

    def test_phases_buckets_multikey_lines(self):
        # One JSONL line may carry several record kinds; every key must land.
        meta = {"meta": {"host": "h", "kernel": "k", "hz": 10, "ncpu": 2,
                         "clusters": [{"name": "p0", "label": "E", "cpus": [0, 1], "max_khz": 1}],
                         "rails": ["heatpipe"], "irq": ["gpu_fw"], "engines": [], "gpus": []}}
        sample = {"khz": {}, "w": {"heatpipe": 4.0}, "c": {}, "irq": {"gpu_fw": 3.0},
                  "sys": {}, "proc": {"cpu": 0.5}, "mem_gb": 1}
        lines = [
            # meta + cpu on one line: the meta must still initialize the model
            json.dumps({**meta, "t": 0.0, "cpu": [0.1, 0.2], **sample}),
            # cpu + mark on one line: the mark must still open a phase span
            json.dumps({"t": 0.4, "cpu": [0.3, 0.4], "mark": "bench", **sample}),
            # cpu + tokens on one line: the token record must still land
            json.dumps({"t": 0.9, "cpu": [0.5, 0.6],
                        "tokens": {"label": "bench", "t": [0.5, 0.6, 0.7, 0.8]}, **sample}),
        ]
        path = self.dir / "multikey.jsonl"
        path.write_text("\n".join(lines) + "\n")
        self.assertEqual(refbench._ref_phases(str(path)), remote.phases(str(path)))


if __name__ == "__main__":
    unittest.main()
