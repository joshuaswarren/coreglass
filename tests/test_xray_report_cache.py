"""The parse cache returns byte-identical reports and survives corruption."""

import json
import tempfile
import unittest
from pathlib import Path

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
            cache.mkdir()
            import hashlib
            key = hashlib.blake2b(p.read_bytes(), digest_size=16).hexdigest()
            (cache / f"{key}.json").write_text(json.dumps(
                {"schema": "someone-elses/v9", "receipt_sha256": key,
                 "report": {"schema": "coreglass/xray-report/v2", "attribution": []}}))
            direct = xray.load_report(p)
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
            leftovers = [q.name for q in (folder / "cache").iterdir() if ".tmp-" in q.name]
            self.assertEqual(leftovers, [])


    def test_unreadable_receipt_falls_through_to_the_normal_skipped_path(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            missing = folder / "no-such-file.json"
            report = xray.load_report(missing, cache_dir=folder / "cache")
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

    def test_concurrent_writes_do_not_collide_on_the_tmp_name(self):
        import threading
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            paths = []
            for i in range(8):
                p = folder / f"r{i}.json"
                p.write_text(json.dumps(_trace(50, seed=i)))
                paths.append(p)
            errors = []
            def load(p):
                try:
                    xray.load_report(p, cache_dir=folder / "cache")
                except Exception as exc:  # any crash is a finding
                    errors.append(exc)
            threads = [threading.Thread(target=load, args=(p,)) for p in paths]
            for t in threads: t.start()
            for t in threads: t.join()
            self.assertEqual(errors, [])
            leftovers = [q.name for q in (folder / "cache").iterdir() if ".tmp" in q.name]
            self.assertEqual(leftovers, [])

if __name__ == "__main__":
    unittest.main()
