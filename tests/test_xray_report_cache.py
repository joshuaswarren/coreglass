"""The parse cache returns byte-identical reports and survives corruption."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from coreglass import xray


def _trace(events, seed=17):
    import random
    rng = random.Random(seed)
    kernels = ["qmm_coopmat_m16", "kslab_copy_page", "rope_phase_fused"]
    evs = []
    t = 1_000_000
    for i in range(events):
        dur = rng.randrange(4, 400)
        evs.append({"ph": "X", "name": kernels[i % len(kernels)], "cat": "gpu_op",
                    "pid": 1, "tid": 1 + i % 4, "ts": t, "dur": dur,
                    "args": {"queue": i % 2, "seq": i}})
        t += dur + 3
    return {"traceEvents": evs}


class ReportParseCache(unittest.TestCase):
    def test_cached_report_equals_direct_parse(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            p = folder / "trace.json"
            p.write_text(json.dumps(_trace(400)))
            direct = xray.load_report(p)
            cached = xray.load_report(p, cache_dir=folder / "cache")
            self.assertEqual(direct, cached)
            # and the cache file is a real, validatable cache document
            files = list((folder / "cache").glob("*.json"))
            self.assertEqual(len(files), 1)
            doc = json.loads(files[0].read_text())
            self.assertEqual(doc["schema"], "coreglass/xray-report-cache/v1")
            self.assertIn("receipt_sha256", doc)
            self.assertEqual(doc["report"], direct)

    def test_second_receipt_gets_its_own_cache_entry(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            a = folder / "a.json"; a.write_text(json.dumps(_trace(50, seed=1)))
            b = folder / "b.json"; b.write_text(json.dumps(_trace(50, seed=2)))
            self.assertNotEqual(xray.load_report(a, cache_dir=folder / "cache"),
                                xray.load_report(b, cache_dir=folder / "cache"))
            self.assertEqual(len(list((folder / "cache").glob("*.json"))), 2)

    def test_edited_receipt_bypasses_the_stale_entry(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            p = folder / "trace.json"
            p.write_text(json.dumps(_trace(50)))
            first = xray.load_report(p, cache_dir=folder / "cache")
            doc = _trace(80)  # same path, different bytes
            p.write_text(json.dumps(doc))
            second = xray.load_report(p, cache_dir=folder / "cache")
            self.assertNotEqual(first, second)

    def test_corrupt_cache_file_is_ignored_and_reruns_the_parse(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            p = folder / "trace.json"
            p.write_text(json.dumps(_trace(50)))
            direct = xray.load_report(p)
            cache = folder / "cache"
            xray.load_report(p, cache_dir=cache)  # fill
            files = list(cache.glob("*.json"))
            files[0].write_text("{ not json at all")  # corrupt it
            self.assertEqual(xray.load_report(p, cache_dir=cache), direct)
            # and the corrupted file was replaced by a good one
            doc = json.loads(files[0].read_text())
            self.assertEqual(doc["schema"], "coreglass/xray-report-cache/v1")

    def test_foreign_cache_payload_with_wrong_schema_is_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            p = folder / "trace.json"
            p.write_text(json.dumps(_trace(50)))
            cache = folder / "cache"
            direct = xray.load_report(p, cache_dir=cache)
            entry, = cache.glob("*.json")
            planted = json.loads(entry.read_text())
            planted["schema"] = "someone-elses/v9"
            planted["report"] = {"schema": "coreglass/xray-report/v2", "attribution": []}
            entry.write_text(json.dumps(planted))
            got = xray.load_report(p, cache_dir=cache)
            self.assertEqual(got, direct)
            self.assertTrue(got["attribution"])  # the real parse, not the planted empty

    def test_saved_xray_report_short_circuits_before_the_cache(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            report = xray.ingest([])  # a minimal valid report/v2
            p = folder / "saved-report.json"
            p.write_text(json.dumps(report))
            got = xray.load_report(p, cache_dir=folder / "cache")
            self.assertEqual(got, report)
            self.assertFalse((folder / "cache").exists())  # nothing to cache: it was already a report

    def test_atomic_write_leaves_no_tmp_litter_on_success(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            p = folder / "trace.json"
            p.write_text(json.dumps(_trace(50)))
            xray.load_report(p, cache_dir=folder / "cache")
            entry, = (folder / "cache").iterdir()
            self.assertEqual(entry.suffix, ".json")

    def test_failed_publication_unlinks_staged_file(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            p = folder / "trace.json"
            p.write_text(json.dumps(_trace(50)))
            cache = folder / "cache"
            direct = xray.load_report(p)
            with patch.object(xray.os, "replace", side_effect=PermissionError("cache is read-only")):
                self.assertEqual(xray.load_report(p, cache_dir=cache), direct)
            self.assertEqual(list(cache.iterdir()), [])

    def test_unreadable_receipt_falls_through_to_the_normal_skipped_path(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            missing = folder / "no-such-file.json"
            report = xray.load_report(missing, cache_dir=folder / "cache")
            self.assertEqual(report, xray.load_report(missing))
            self.assertEqual(report["skipped"][0]["src"], str(missing))
            self.assertFalse((folder / "cache").exists())  # nothing was cached

    def test_equal_bytes_at_different_paths_keep_their_own_sources(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            doc = _trace(60)
            a = folder / "a.json"; a.write_text(json.dumps(doc))
            b = folder / "b.json"; b.write_text(json.dumps(doc))  # same bytes, other path
            xray.load_report(a, cache_dir=folder / "cache")  # fill from a
            report_b = xray.load_report(b, cache_dir=folder / "cache")
            direct_b = xray.load_report(b)
            self.assertEqual(report_b, direct_b)
            self.assertIn(str(b), report_b["sources"])

    def test_concurrent_writes_to_one_entry_use_distinct_staging_files(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            p = folder / "trace.json"
            p.write_text(json.dumps(_trace(50)))
            cache = folder / "cache"
            expected = xray.load_report(p)
            workers = 4
            ready = Barrier(workers, timeout=10)
            staged = []
            replace = xray.os.replace

            def publish(source, destination):
                staged.append(Path(source))
                ready.wait()  # every writer stages before any of them publishes
                replace(source, destination)

            with patch.object(xray.os, "replace", side_effect=publish):
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    reports = list(pool.map(lambda path: xray.load_report(path, cache_dir=cache), [p] * workers))
            self.assertEqual(reports, [expected] * workers)
            self.assertEqual(len(set(staged)), workers)
            entry, = cache.iterdir()
            self.assertEqual(json.loads(entry.read_text())["report"], expected)

if __name__ == "__main__":
    unittest.main()
