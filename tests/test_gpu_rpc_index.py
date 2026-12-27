"""gpu-rpc: the per-gpu timeline index answers the same rows the linear scan did (speedup PR)."""

import json
import math
import random
import statistics
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import gpu_rpc


class LegacyBlock(gpu_rpc.GpuBlock):
    """The pre-index GpuBlock: `_of` and the gpu.sample row lookup verbatim from before the
    per-gpu timeline index. `self.samples` still carries the same parsed rows."""

    def _of(self, gpu, start=-math.inf, end=math.inf):
        if gpu not in self.gpus:
            raise gpu_rpc.RpcError(gpu_rpc.INVALID_PARAMS,
                                   f"gpu: no {gpu!r} in this capture; gpu.list names the ones it has")
        rows = [(t, gpus[gpu]) for t, gpus in self.samples if start <= t <= end and gpu in gpus]
        if not rows:
            raise gpu_rpc.RpcError(gpu_rpc.INVALID_PARAMS, f"{gpu} has no sample in that time range")
        return rows

    def _call(self, method, args):
        if method == "block.inspect":
            return {"contract": gpu_rpc.CONTRACT, "read_only": True,
                    "methods": [{"name": name, **spec} for name, spec in gpu_rpc.METHODS.items()]}
        if method == "gpu.list":
            return {"gpus": [{**g, "readings": [k for k in gpu_rpc.UNITS if k in g["readings"]]}
                             for g in self.gpus.values()]}
        gpu = args["gpu"]
        if method == "gpu.sample":
            t, readings = self._of(gpu, end=args.get("t", math.inf))[-1]
            return {"gpu": gpu, "t": t, "readings": {
                k: {"value": readings[k], "unit": unit, "prov": "measured"} if k in readings else
                {"value": None, "unit": unit, "prov": None, "note": "not captured"}
                for k, unit in gpu_rpc.UNITS.items()}}
        rows = self._of(gpu, args.get("start", -math.inf), args.get("end", math.inf))
        out = {}
        for key, unit in gpu_rpc.UNITS.items():
            values = [readings[key] for _, readings in rows if key in readings]
            out[key] = {"n": len(values), "mean": statistics.fmean(values), "min": min(values),
                        "max": max(values), "unit": unit, "prov": "measured"} if values else {
                "n": 0, "mean": None, "min": None, "max": None, "unit": unit, "prov": None,
                "note": "not captured"}
        return {"gpu": gpu, "samples": len(rows), "readings": out}


def capture(tmp, rows):
    path = Path(tmp.name) / f"c{len(list(Path(tmp.name).iterdir()))}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def replies(block, calls):
    """The reply of every call: result and error both, so parity covers failures too."""
    out = []
    for method, params in calls:
        reply = block.handle({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        out.append(reply.get("result") if "result" in reply else ("ERR", reply["error"]["code"],
                                                                  reply["error"]["message"]))
    return out


def queries(gpus, times):
    """A battery over every gpu: full range, exact-point, partial, empty and reversed windows."""
    calls = []
    first, last = min(times), max(times)
    for gpu in gpus + ["nvidia:9"]:
        for t in (None, first, last, (first + last) / 2, first - 1, last + 1):
            calls.append(("gpu.sample", {"gpu": gpu} | ({} if t is None else {"t": t})))
        for start, end in ((None, None), (first, last), (first, first), (last, last),
                           ((first + last) / 2, last - 0.001), (first - 1, first - 0.5),
                           (last + 1, last + 2), (last, first)):
            args = {"gpu": gpu}
            if start is not None:
                args["start"] = start
            if end is not None:
                args["end"] = end
            calls.append(("gpu.summary", args))
    return calls


class Index(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def blocks(self, rows):
        path = capture(self.tmp, rows)
        return gpu_rpc.GpuBlock(path), LegacyBlock(path)

    def test_indexed_rows_match_the_scan(self):
        rows = [
            {"t": 0.0, "cpu": [0], "gpu": {"a": {"busy_pct": 1.0}, "b": {"busy_pct": 9.0}}},
            {"t": 0.5, "cpu": [0], "gpu": {"a": {"busy_pct": 2.0, "power_w": 50.0}}},
            {"t": 0.5, "cpu": [0], "gpu": {"a": {"busy_pct": 3.0}, "b": {"temp_c": 40.0}}},
            {"t": 1.0, "cpu": [0], "eng": {"gpu0": {"busy": 0.5, "jobs_s": 3.0}}},
            {"t": 2.0, "cpu": [0], "gpu": {"a": {"busy_pct": 4.0}, "b": {"busy_pct": 8.0}},
             "eng": {"gpu0": {"busy": 0.25}}},
        ]
        new, old = self.blocks(rows)
        calls = queries(["a", "b", "engine:gpu0"], [0.0, 0.5, 1.0, 2.0])
        self.assertEqual(replies(new, calls), replies(old, calls))

    def test_out_of_order_capture_scans_like_before(self):
        rows = [
            {"t": 0.4, "cpu": [0], "gpu": {"a": {"busy_pct": 4.0}}},
            {"t": 0.1, "cpu": [0], "gpu": {"a": {"busy_pct": 1.0}}},
            {"t": 0.3, "cpu": [0], "gpu": {"a": {"busy_pct": 3.0}}},
            {"t": 0.2, "cpu": [0], "gpu": {"a": {"busy_pct": 2.0}}},
        ]
        new, old = self.blocks(rows)
        calls = queries(["a"], [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(replies(new, calls), replies(old, calls))
        # the scan answers "last arrival", not "largest t": file order decides a mixed-up capture
        self.assertEqual(new.handle({"jsonrpc": "2.0", "id": 1, "method": "gpu.sample",
                                     "params": {"gpu": "a"}})["result"]["t"], 0.2)

    def test_fuzz(self):
        rng = random.Random(20261227)
        for trial in range(80):
            ids = rng.sample(["a", "b", "c"], rng.randint(1, 3))
            rows, t, times = [], 0.0, []
            for _ in range(rng.randint(1, 40)):
                if rng.random() < 0.15:
                    rows.append({"mark": rng.choice(["step", "note"])})
                    continue
                t += rng.choice([0.0, rng.random()])  # duplicate timestamps are real
                times.append(t)
                row = {"t": t, "cpu": [rng.random()]}
                for gpu in ids:
                    if rng.random() < 0.8:
                        readings = {k: rng.random() * 100 for k in rng.sample(
                            list(gpu_rpc.UNITS), rng.randint(1, 4))}
                        row.setdefault("gpu", {})[gpu] = readings
                if rng.random() < 0.3:
                    row["eng"] = {"gpu0": {"busy": rng.random(), "jobs_s": rng.random() * 50}}
                rows.append(row)
            if rng.random() < 0.2 and len(rows) > 2:  # a stitched, out-of-order capture
                i = rng.randrange(len(rows) - 1)
                rows[i], rows[i + 1] = rows[i + 1], rows[i]
            if not any("t" in r for r in rows):
                continue
            new, old = self.blocks(rows)
            gpus = ids + (["engine:gpu0"] if any("eng" in r for r in rows) else [])
            calls = queries(gpus, times or [0.0])
            for _ in range(10):  # random windows on top of the fixed battery
                a, b = rng.uniform(-1, t + 1), rng.uniform(-1, t + 1)
                gpu = rng.choice(gpus or ["a"])
                calls.append(("gpu.summary", {"gpu": gpu, "start": a, "end": b}))
                calls.append(("gpu.sample", {"gpu": gpu, "t": rng.uniform(-1, t + 1)}))
            got, want = replies(new, calls), replies(old, calls)
            self.assertEqual(got, want, f"trial {trial}: {rows!r} {calls!r}")


if __name__ == "__main__":
    unittest.main()
