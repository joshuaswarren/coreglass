"""Offline Vulkan decode X-Ray: quoted rates are not timing evidence."""

import json
from pathlib import Path
import tempfile
import unittest

from coreglass import xray

FIXTURE = Path(__file__).parent / "fixtures" / "receipts" / "vulkan-decode-compare.json"
WORK = {"device": "fixture GPU", "driver": "fixture ICD", "model": "fixture model",
        "quantization": "fixture Q4", "prompt_id": "fixture prompt", "decode_config": "greedy, batch 1"}


def arm(engine, end, intervals):
    spans = [{"track": "gpu", "name": "vkCmdDispatch matmul", "ts_ns": start * 1_000_000,
              "dur_ns": duration * 1_000_000} for start, duration in intervals]
    spans += [{"track": "gpu", "name": "vkQueueSubmit", "ts_ns": 0, "dur_ns": end * 1_000_000}]
    return {"engine": engine, "source": "synthetic capture", "workload": dict(WORK), "capture": {
        "start_ns": 10_000_000, "end_ns": end * 1_000_000, "tokens": 2,
        "trace": {"schema": "vulkan-trace/1", "dropped_spans": 0, "spans": spans},
    }}


class VulkanDecodeCompare(unittest.TestCase):
    def report(self, doc):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "compare.json"
            path.write_text(json.dumps(doc))
            record = xray.parse(path)
            assert record is not None, "X-Ray did not recognize the comparison receipt"
            return record

    def captures(self):
        return {"schema": "coreglass/vulkan-decode-compare/v1", "prov": "demo",
                "baseline": arm("omarchy-mlx", 210, [(0, 50), (30, 40), (201, 20), (220, 100)]),
                "reference": arm("SandRunes", 110, [(20, 50)])}

    def test_reported_gap_is_descriptive(self):
        record = xray.parse(FIXTURE)
        assert record is not None, "X-Ray did not recognize the replay receipt"
        self.assertEqual(record["kind"], "vulkan-decode-compare")
        rates = [r for r in record["attribution"] if r["unit"] == "tok/s"]
        self.assertEqual([r["value"] for r in rates], [7.59, 53.48])
        self.assertEqual([r["prov"] for r in rates], ["replay", "replay"])
        ratio, = [r for r in record["attribution"] if r["unit"] == "x"]
        self.assertAlmostEqual(ratio["value"], 53.48 / 7.59)
        gap = next(r for r in record["attribution"] if r["label"] == "Baseline minus reference wall time")
        self.assertAlmostEqual(gap["value"], 1000 / 7.59 - 1000 / 53.48)
        self.assertFalse(any(r["unit"] == "ms/token delta" for r in record["attribution"]))
        self.assertIn("not captured", xray.markdown(xray.ingest([FIXTURE])))

    def test_matched_capture_clips_unions_and_ranks_deltas(self):
        record = self.report(self.captures())
        wall = [r["value"] for r in record["attribution"] if r["label"].endswith("wall time")]
        self.assertEqual(wall, [100, 50, 50])
        self.assertEqual([(r["label"], r["value"], r["prov"]) for r in record["attribution"][-2:]], [
            ("Time outside observed GPU dispatches", 40.5, "demo"),
            ("Observed GPU dispatch coverage", 9.5, "demo"),
        ])
        self.assertIn("not a root cause", " ".join(record["flags"]))

    def test_deltas_are_withheld_when_evidence_is_not_comparable(self):
        for cause in ("driver", "drops", "bad span", "bad timestamp", "zero duration", "no dispatch",
                      "missing workload", "token count", "missing drop count", "wrong schema",
                      "malformed row", "unnamed span"):
            with self.subTest(cause=cause):
                doc = self.captures()
                ref = doc["reference"]
                trace = ref["capture"]["trace"]
                if cause == "driver":
                    ref["workload"]["driver"] = "other"
                elif cause == "drops":
                    trace["dropped_spans"] = 1
                elif cause == "bad span":
                    trace["spans"][0]["dur_ns"] = -1
                elif cause == "bad timestamp":
                    trace["spans"][0]["ts_ns"] = 2**63
                elif cause == "zero duration":
                    trace["spans"][0]["dur_ns"] = 0
                elif cause == "missing drop count":
                    del trace["dropped_spans"]
                elif cause == "wrong schema":
                    trace["schema"] = "unknown"
                elif cause == "malformed row":
                    trace["spans"].append([])
                elif cause == "unnamed span":
                    del trace["spans"][0]["name"]
                elif cause == "no dispatch":
                    del trace["spans"][0]
                elif cause == "token count":
                    ref["capture"]["tokens"] = 3
                else:
                    del ref["workload"]["prompt_id"]
                if cause in ("bad timestamp", "zero duration"):
                    # A malformed dispatch must poison the capture, not silently disappear.
                    trace["spans"].append({"track": "gpu", "name": "vkCmdDispatch valid",
                                           "ts_ns": 20_000_000, "dur_ns": 10_000_000})
                report = self.report(doc)
                self.assertFalse(any(r["unit"] == "ms/token delta" for r in report["attribution"]))
                self.assertEqual([r["value"] for r in report["attribution"] if r["unit"] == "tok/s"],
                                 [10, 30 if cause == "token count" else 20])

    def test_invalid_values_do_not_become_timings(self):
        for rate in (True, -1, "7.59", 5e-324, float("inf")):
            with self.subTest(rate=rate):
                doc = json.loads(FIXTURE.read_text())
                doc["baseline"]["tok_s"] = rate
                report = self.report(doc)
                self.assertEqual([r["value"] for r in report["attribution"] if r["unit"] == "tok/s"], [53.48])
        for change in ({"tokens": True}, {"tokens": 0}, {"end_ns": 0}, {"end_ns": 10_000_000}, {"start_ns": 1.5}):
            with self.subTest(change=change):
                doc = self.captures()
                doc["baseline"]["capture"].update(change)
                self.assertEqual([r["value"] for r in self.report(doc)["attribution"] if r["unit"] == "tok/s"], [20])

    def test_one_token_window_is_valid(self):
        doc = self.captures()
        doc["baseline"]["capture"]["tokens"] = 1
        rows = self.report(doc)["attribution"]
        self.assertEqual([r["value"] for r in rows if r["unit"] == "tok/s"], [5, 20])

    def test_rate_and_window_are_mutually_exclusive(self):
        doc = self.captures()
        doc["baseline"]["tok_s"] = 7.59
        report = self.report(doc)
        self.assertIn("exactly one of tok_s or capture", " ".join(report["flags"]))
        self.assertEqual([r["value"] for r in report["attribution"] if r["unit"] == "tok/s"], [20])

    def test_signed_delta_preserves_offsetting_costs(self):
        doc = self.captures()
        doc["reference"] = arm("TensorFold", 110, [(10, 95)])
        rows = self.report(doc)["attribution"]
        self.assertEqual([r["value"] for r in rows[-2:]], [63.0, -13.0])

    def test_invalid_provenance_or_arm_is_explicit(self):
        doc = self.captures()
        doc["prov"] = ["demo"]
        self.assertIn("provenance", " ".join(self.report(doc)["flags"]))
        doc["prov"] = "demo"
        doc["reference"] = []
        self.assertIn("reference", " ".join(self.report(doc)["flags"]))
