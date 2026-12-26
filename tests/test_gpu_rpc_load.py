"""The per-gpu fold runs when the gpu is first queried, not at load.

`GpuBlock.__init__` keeps `self.samples` fully decoded exactly as before, but the
per-gpu `(times, readings)` timelines now fold on the first `_of`/`_at` that names
the gpu (`_gpu`), so a session on two gpus of a twelve-gpu campaign capture folds
two timelines, not twelve. The streaming scan validates nonblank JSON lines
before skipping non-sample records, preserving capture errors and line numbers.
"""
import json
import os
import tempfile
import unittest


class GpuRpcLoad(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def write(self, lines):
        return self.write_raw("".join(json.dumps(line) + "\n" for line in lines))

    def write_raw(self, text):
        path = os.path.join(self.tmp, "c.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    def call(self, block, method, **params):
        return block.handle({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})

    def test_fold_is_lazy_and_the_replies_are_unchanged(self):
        rows = [{"meta": {"host": "h", "hz": 10}}]
        for i in range(40):
            rows.append({"t": i * 0.1, "cpu": {"busy": 0.3},
                         "gpu": {f"gpu{g}": {"busy_pct": float((i + g) % 100)} for g in range(4)}})
        rows.append({"k": "tok", "t": 1.0, "n": 1})
        rows.append({"mark": "step", "t": 1.05})
        path = self.write(rows)
        block = gpu_rpc_block()
        loaded = block(path)
        # nothing is folded at load: a block that only lists gpus pays no per-gpu fold
        self.assertEqual(len(loaded.series), 0)
        listing = self.call(loaded, "gpu.list")["result"]["gpus"]
        self.assertEqual(sorted(g["id"] for g in listing), ["gpu0", "gpu1", "gpu2", "gpu3"])  # no "eng" in this corpus
        # the first query on one gpu folds exactly that one
        first = self.call(loaded, "gpu.summary", gpu="gpu2", start=0.0, end=100.0)["result"]
        self.assertEqual(sorted(loaded.series), ["gpu2"])
        self.assertEqual(first["readings"]["busy_pct"]["n"], 40)
        # touching another folds only that one too
        self.call(loaded, "gpu.sample", gpu="gpu3", t=2.0)
        self.assertEqual(sorted(loaded.series), ["gpu2", "gpu3"])
        # and the folded answer matches a fresh block whose fold ran up front
        eager = gpu_rpc_block()(path)
        for gpu in ("gpu0", "gpu1", "gpu2", "gpu3"):
            self.call(eager, "gpu.summary", gpu=gpu, start=0.0, end=100.0)
        self.assertEqual(self.call(loaded, "gpu.summary", gpu="gpu2", start=0.0, end=100.0)["result"],
                         self.call(eager, "gpu.summary", gpu="gpu2", start=0.0, end=100.0)["result"])

    def test_out_of_order_and_torn_tail_behave_like_before(self):
        rows = [
            {"t": 0.4, "cpu": {"busy": 0.1}, "gpu": {"a": {"busy_pct": 4.0}}},
            {"t": 0.1, "cpu": {"busy": 0.1}, "gpu": {"a": {"busy_pct": 1.0}}},
            {"t": 0.3, "cpu": {"busy": 0.1}, "gpu": {"a": {"busy_pct": 3.0}}},
            {"t": 0.2, "cpu": {"busy": 0.1}, "gpu": {"a": {"busy_pct": 2.0}}},
        ]
        path = self.write(rows)
        block = gpu_rpc_block()(path)
        # the scan answers "last arrival", not "largest t": file order decides a mixed-up capture
        self.assertEqual(self.call(block, "gpu.sample", gpu="a")["result"]["t"], 0.2)
        torn = os.path.join(self.tmp, "t.jsonl")
        with open(torn, "w", encoding="utf-8") as fh:
            fh.write("\n".join(json.dumps(r) for r in rows))
            fh.write("\n" + json.dumps({"t": 0.5, "cpu": {"busy": 0.1}, "gpu": {"a": {"busy_pct": 5.0}}}))
        torn_block = gpu_rpc_block()(torn)
        # the last line still parses, so it counts: only a line that fails to decode (and has
        # no newline) is treated as still being written
        self.assertEqual(len(torn_block.samples), 5)

    def test_complete_corrupt_lines_raise_at_the_one_based_line_number(self):
        prefix = (
            '{"meta":{"label":"café"}}\n'
            ' \t\n'
            '{"t":1,"cpu":{},"gpu":{"a":{"busy_pct":1}}}\n'
            '{"mark":"step"}\n'
        )
        for corrupt in ('not JSON', '{"cpu":}'):
            with self.subTest(corrupt=corrupt):
                path = self.write_raw(prefix + corrupt + "\n")
                with self.assertRaisesRegex(ValueError, r"c\.jsonl:5: not a JSON line"):
                    gpu_rpc_block()(path)

    def test_incomplete_unterminated_tail_is_ignored(self):
        path = self.write_raw('{"t":1,"cpu":{}}\n{"t":2,"cpu":')
        self.assertEqual(len(gpu_rpc_block()(path).samples), 1)

    def test_valid_non_sample_records_are_ignored(self):
        rows = [{"meta": {"host": "h", "hz": 10}}, {"k": "tok", "t": 0.0, "n": 1}]
        rows.append({"t": 1.0, "cpu": {"busy": 0.3}, "gpu": {"a": {"busy_pct": 1.0}}})
        path = self.write(rows)
        block = gpu_rpc_block()(path)
        self.assertEqual(len(block.samples), 1)
        self.assertEqual(self.call(block, "gpu.summary", gpu="a", start=0.0, end=10.0)["result"]["samples"], 1)


def gpu_rpc_block():
    import importlib.util
    from pathlib import Path
    here = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("_gpu_rpc_under_test", str(here / "coreglass" / "gpu_rpc.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GpuBlock


if __name__ == "__main__":
    unittest.main()
