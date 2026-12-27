"""A receipt whose measured times are 0 (or below) must not hang or crash `coreglass build`.

`--ane-macos-ms` used to reach the bundle unchecked, and `linux_ms`/host-split/`token_ms` are medians that
can honestly be 0. `view_util` then looped `while done < 1000: done += ms` forever, and `findings`,
`view_time`, `token_train`, `view_bandwidth`, `view_flow` and `view_gaps` all divided by the same zeros.
Every denominator on receipt data is now guarded, and ingest refuses a non-positive --ane-macos-ms.
"""

import math
import tempfile
import unittest
from pathlib import Path

from coreglass import ingest, model, views


def bundle(**over):
    b = {"schema": "coreglass/v1", "title": "t", "host": {}, "metrics": [], "kernels": [], "paired": [],
         "ablations": [], "queues": [], "limits": [], "power": [], "staircase": [], "sources": [],
         "not_captured": [], "digest": "x"}
    b.update(over)
    return b


def pair(linux_ms, macos_ms, rec_id="ane.x"):
    return {"id": rec_id, "component": "ane", "host": "m", "label": "enc",
            "linux_ms": linux_ms, "macos_ms": macos_ms, "prov": "measured"}


class FindingsDenominatorsTest(unittest.TestCase):
    def test_zero_measured_denominators_drop_their_levers(self):
        b = bundle(
            paired=[pair(5.0, 0.0, "ane.zero"), pair(5.0, 2.0, "ane.ok")],
            token={"label": "run", "total_ms": 0.0,
                   "parts": [{"name": "wait", "lane": "gpu", "ms": 0.0}], "prov": "measured"},
            queues=[{"id": "q", "component": "gpu", "label": "submit", "observed_ms": 1.0,
                     "budget_ms": 0.0, "prov": "measured"}])
        found = model.findings(b)
        self.assertEqual([f["id"] for f in found], ["ane.ok"])
        self.assertTrue(all(math.isfinite(f["factor"]) for f in found))

    def test_token_with_no_gpu_part_carries_no_host_factor(self):
        b = bundle(token={"label": "run", "total_ms": 4.0,
                          "parts": [{"name": "build", "lane": "cpu", "ms": 4.0}], "prov": "measured"})
        self.assertEqual(model.findings(b), [])


class ViewsZeroMsTest(unittest.TestCase):
    """`render_all` used to hang in view_util on `done += 0` and ZeroDivisionError everywhere else."""

    def test_render_all_survives_an_all_zero_bundle(self):
        b = bundle(
            paired=[pair(0.0, 0.0, "ane.zero"), pair(-1.0, 2.0, "ane.neg")],
            token={"label": "run", "total_ms": 0.0,
                   "parts": [{"name": "wait", "lane": "gpu", "ms": 0.0}], "prov": "measured"},
            request={"label": "req", "caption": "end to end",
                     "phases": [{"name": "p", "lane": "gpu", "ms": 0.0, "prov": "measured"}]},
            metrics=[{"id": "gpu.decode_bw", "component": "gpu", "value": 0.0, "ceiling": 0.0,
                      "unit": "GB/s", "label": "decode BW", "prov": "measured",
                      "ref": {"label": "macOS", "value": 0.0}}],
            queues=[{"id": "q", "component": "gpu", "label": "submit", "observed_ms": 1.0,
                     "budget_ms": 0.0, "prov": "measured"}],
            limits=[{"id": "l", "label": "gate", "value": 1.0, "limit": 0.0, "unit": "x",
                     "prov": "measured"}],
            power=[{"label": "p", "component": "soc", "metric": "hw", "host": "m",
                    "series": [[0.0, 0.0]], "unit": "W", "prov": "measured"}])
        frames = dict(views.render_all(b, demo=True))
        self.assertEqual(list(frames), ["hero", "time", "bandwidth", "util", "flow", "gaps"])
        self.assertTrue(all("<svg" in svg for svg in frames.values()))

    def test_capture_view_tolerates_empty_clock_series_and_zero_ceiling(self):
        b = bundle(capture={
            "host": "m", "kernel": "k", "model": "m", "seconds": 1.0, "hz": 10.0, "n": 1,
            "marks": [], "rows": [{"group": "CPU", "lane": "cpu", "values": [0.5]}],
            "stats": {"p_busy": 0.5, "e_busy": 0.5, "gpu_busy": 0.5, "ane_busy": None,
                      "rails": {}, "temp_max": 40.0},
            "clocks": {"cpu": [1.0, 0.5], "gpu": []}, "max_ghz": 0})
        names = [name for name, _ in views.render_all(b, demo=True)]
        self.assertEqual(names[-1], "capture")


class AneMacosMsGateTest(unittest.TestCase):
    def test_non_positive_or_non_finite_macos_ms_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for bad in (0.0, -1.0, float("nan"), float("inf")):
                with self.subTest(bad=bad), self.assertRaises(SystemExit):
                    ingest.ingest(root, ane_dir=root / "ane", ane_macos_ms=bad)


if __name__ == "__main__":
    unittest.main()
