"""CUDA, Metal and ANE receipts as their producers write them now, and with fields missing.

The wall receipt and the kernel record come from cuda-xray 0.6's own `emit_app_wall_receipt` and `run_profile`. The
ANEP manifest and the `ssd` block carry the fields of mil-hwxc's H18G writer and of metal-xray's stream report.
"""

import json
import math
import tempfile
import unittest
from pathlib import Path

from coreglass import xray, xray_schema

FIXTURES = Path(__file__).parent / "fixtures"


def parse(doc):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "r.json"
        path.write_text(json.dumps(doc))
        return xray.parse(path)


def rows(rec, kind="attribution"):
    return {r["label"]: r for r in rec[kind]}


def unknowns(rec):
    return [v for u in rec.get("evidence", {}).get("unknowns", []) for v in u["values"]]


class CudaWall(unittest.TestCase):
    def test_the_producers_receipt_has_its_wall_time(self):
        rec = xray.parse(FIXTURES / "xray" / "cuda-wall.json")
        got = rows(rec)
        self.assertEqual((got["verified app wall"]["value"], got["verified app wall"]["unit"]), (412.5, "ms"))
        self.assertEqual(got["app wall inside the process"]["value"], 398.25)

    def test_older_field_names_still_read(self):
        rec = parse({"schema": "cuda-xray-app-wall-receipt/1", "wall_ms": 7.0, "gpu_busy_ms": 5.0})
        self.assertEqual({k: r["value"] for k, r in rows(rec).items()}, {"verified app wall": 7.0, "gpu_busy_ms": 5.0})

    def test_no_wall_time_is_an_unknown_and_not_an_empty_report(self):
        rec = parse({"schema": "cuda-xray-app-wall-receipt/1", "ok": True})
        self.assertEqual((rec["attribution"], unknowns(rec)), ([], ["verified app wall"]))


class CudaRoofline(unittest.TestCase):
    KERNEL = {"id": "0", "kernel": "gemm_kernel", "short_name": "gemm_kernel", "sol_bw_pct": 66.0,
              "sol_compute_pct": 41.0, "dram_bytes": 4e9, "duration_us": 6000.0,
              "roofline": {"peak_bw_gbs": 1008.0, "dram_bytes_measured": 4e9, "ideal_bytes": 2000000000,
                           "duration_us": 6000.0, "roofline_floor_us": 1984.127, "achieved_dram_bw_gbs": 666.67,
                           "dram_amplification_ratio": 2.0, "roofline_gap_ratio": 3.024}}

    def profile(self, **roofline):
        kernel = {**self.KERNEL, "roofline": {**self.KERNEL["roofline"], **roofline}}
        return parse({"schema": "cuda-xray-profile/1", "ok": True, "kernel_metrics": {"kernels": [kernel]}})

    def test_the_gap_to_the_dram_floor_is_headroom(self):
        row = rows(self.profile(), "headroom")["gemm_kernel launches/s at the DRAM floor"]
        self.assertEqual(row["factor"], 3.024)      # the producer's own roofline_gap_ratio
        self.assertEqual(row["prov"], "modeled")
        self.assertIn("666.67 of 1008.0 GB/s", row["note"])
        self.assertIn("2.0x the ideal bytes", row["note"])

    def test_without_a_floor_or_a_duration_there_is_no_row(self):
        for gone in ("roofline_floor_us", "duration_us"):
            with self.subTest(gone):
                self.assertEqual(list(rows(self.profile(**{gone: None}), "headroom")), ["SOL headroom gemm_kernel"])

    def test_faster_than_the_floor_is_flagged(self):
        self.assertTrue(any("beats the modeled DRAM floor" in f for f in self.profile(duration_us=1000.0)["flags"]))


class MetalStream(unittest.TestCase):
    SSD = {"reads": 40, "read_mb": 512.0, "active_read_gbs": 3.1, "wall_read_gbs": 0.9, "nvme_ceiling_gbs": 7.4,
           "small_read_pct": 12.5}

    def test_ssd_bandwidth_against_the_nvme_ceiling(self):
        row = rows(parse({"kind": "stream_xray", "ok": True, "ssd": self.SSD}), "headroom")["SSD read bandwidth"]
        self.assertEqual((row["value"], row["ceiling"], row["unit"], row["factor"]), (3.1, 7.4, "GB/s", 2.387))

    def test_no_reads_no_row(self):
        rec = parse({"kind": "stream_xray", "ok": True, "ssd": {**self.SSD, "reads": 0, "active_read_gbs": 0.0}})
        self.assertEqual(rec["headroom"], [])


class AnepPackage(unittest.TestCase):
    def test_one_row_per_program_kind(self):
        programs = [{"file": f"program-{i}.anep", "kind": kind, "bytes": size, "taskDescriptors": 1, "slot": i}
                    for i, (kind, size) in enumerate([("matvec", 400), ("add-bias", 100)] * 3)]
        rec = parse({"schema": "mil-hwxc.h18g-anep-package.v1", "target": "H18G", "soc": "T8152",
                     "artifactFormat": "anep", "programs": programs, "iovaLayout": {"slotCount": 6}})
        self.assertEqual((rec["tool"], rec["kind"]), ("mil-hwxc", "anep-package"))
        self.assertEqual({k: (r["value"], r["unit"]) for k, r in rows(rec, "compile").items()},
                         {"matvec": (3, "TDs"), "add-bias": (3, "TDs")})
        self.assertEqual((rec["meta"]["programs"], rec["meta"]["package_bytes"]), (6, 1500))

    def test_a_count_that_one_program_lacks_is_unknown_for_its_kind(self):
        programs = [{"kind": "matvec", "bytes": 400, "taskDescriptors": 2}, {"kind": "matvec", "bytes": 400},
                    {"kind": "add-bias", "taskDescriptors": 1}, {"kind": "add-bias", "bytes": 100, "taskDescriptors": 1}]
        rec = parse({"schema": "mil-hwxc.h18g-anep-package.v1", "target": "H18G", "programs": programs})
        self.assertEqual({k: (r["value"], r["note"]) for k, r in rows(rec, "compile").items()},
                         {"add-bias": (2, "2 programs, size unknown")})
        self.assertEqual(rec["evidence"]["unknowns"], [{"what": "no value in the receipt", "values": ["matvec"]}])
        self.assertEqual((rec["meta"]["task_descriptors"], rec["meta"]["package_bytes"]), (None, None))


class MissingFields(unittest.TestCase):
    def test_a_missing_time_is_unknown_and_not_zero(self):
        rec = parse({"schema": "cuda-xray-profile/1", "ok": True, "timeline": {
            "wall_span_us": 100.0, "gpu_busy_pct": 40.0,
            "top_kernels": [{"short_name": "gemm", "calls": 3}, {"short_name": "norm", "total_us": 0, "calls": 1}],
            "memory_ops": [{"name": "memcpy"}]}})
        self.assertEqual({k: r["value"] for k, r in rows(rec).items()}, {"norm": 0.0})  # a measured zero stays
        self.assertEqual(unknowns(rec), ["gemm", "memcpy"])
        self.assertEqual((rec["timeline"][0]["busy_ms"], rec["timeline"][0]["spans"]), (None, 4))

    def test_missing_registers_and_spills_are_unknown(self):
        rec = parse({"schema": "cuda-xray-tile-ir/1", "kernels": [{"short_name": "gemm", "tile_ir": True}]})
        self.assertEqual(rec["attribution"], [])
        self.assertTrue({"gemm", "gemm spill bytes"} <= set(unknowns(rec)))

    def test_nan_is_not_captured(self):
        rec = parse({"schema": "cuda-xray-profile/1", "ok": True, "timeline": {
            "wall_span_us": 100.0, "gpu_busy_us": math.nan, "gpu_busy_pct": math.inf,
            "top_kernels": [{"short_name": "gemm", "total_us": math.nan, "calls": 3}]}})
        self.assertEqual((rec["attribution"], rec["headroom"]), ([], []))
        self.assertTrue(any(f.startswith("3 NaN or infinite values") for f in rec["flags"]))

    def test_one_null_field_never_loses_a_receipt_or_breaks_a_row(self):
        def fields(node, at=()):
            for key, value in node.items() if isinstance(node, dict) else enumerate(node[:2]):
                yield (*at, key)
                if isinstance(value, (dict, list)):
                    yield from fields(value, (*at, key))

        tmp = tempfile.NamedTemporaryFile("w", suffix=".json")      # one file: a directory for each field is slow
        self.addCleanup(tmp.close)
        for path in sorted(FIXTURES.glob("xray*/*.json")):
            doc = json.loads(path.read_text())
            if not path.name.startswith(("ane", "cuda", "hwxc", "metal")) or xray.parse(path) is None:
                continue
            for *parents, last in list(fields(doc)):
                node = doc
                for key in parents:
                    node = node[key]
                kept, node[last] = node[last], None
                with self.subTest(path.name, field=(*parents, last)):
                    tmp.seek(0)
                    tmp.truncate()
                    json.dump(doc, tmp)
                    tmp.flush()
                    rec = xray.parse(tmp.name)
                    if rec is not None:     # without its schema or its kind a receipt has no reader
                        errors = [f for f in xray_schema.receipt_findings(rec) if f["severity"] == "error"]
                        self.assertEqual(errors, [])
                node[last] = kept


if __name__ == "__main__":
    unittest.main()
