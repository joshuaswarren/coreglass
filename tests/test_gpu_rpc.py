"""gpu-rpc: the GPU readings of a capture as a callable JSON-RPC 2.0 block (Workbook #319)."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import gpu_rpc

ROOT = Path(__file__).resolve().parents[1]

NVIDIA = {"driver": "nvidia", "name": "RTX 5090", "pci": "0000:01:00.0"}
CAPTURE = [
    {"meta": {"host": "secret-host", "kernel": "7.1-secret", "engines": ["ane0", "gpu0"]}},
    {"t": 0.1, "cpu": [0.5], "gpu": {"nvidia:0": {**NVIDIA, "busy_pct": 10.0, "power_w": 100.0}},
     "proc": {"name": "secret-proc"}},
    {"mark": "step"},
    {"t": 0.2, "cpu": [0.5], "gpu": {"nvidia:0": {**NVIDIA, "busy_pct": 30.0}}, "eng": {"gpu0": {"busy": 0.25, "jobs_s": 40.0},
                                                                                     "ane0": {"busy": 0.9}}},
    {"t": 0.3, "cpu": [0.5], "gpu": {"nvidia:0": {**NVIDIA, "busy_pct": 80.0, "power_w": 300.0}}},
]
TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def fits(value, schema, where="result"):
    """Check a value against the part of JSON Schema that the contract uses."""
    kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not any(number and (k == "number" or isinstance(value, int)) if k in ("number", "integer")
               else isinstance(value, TYPES[k]) for k in kinds):
        raise AssertionError(f"{where}: {value!r} is not {kinds}")
    if isinstance(value, dict) and "properties" in schema:
        if missing := set(schema["required"]) - set(value):
            raise AssertionError(f"{where}: missing {missing}")
        if extra := set(value) - set(schema["properties"]):
            raise AssertionError(f"{where}: extra {extra}")
        for key, item in value.items():
            fits(item, schema["properties"][key], f"{where}.{key}")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            fits(item, schema["items"], f"{where}[{i}]")


class Block(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "c.jsonl"
        self.block = self.load("".join(json.dumps(line) + "\n" for line in CAPTURE))

    def load(self, text):
        self.path.write_text(text)
        return gpu_rpc.GpuBlock(self.path)

    def call(self, method, **params):
        reply = self.block.handle({"jsonrpc": "2.0", "id": 7, "method": method, "params": params})
        self.assertEqual((reply["jsonrpc"], reply["id"]), ("2.0", 7))
        return reply

    def code(self, text):
        return json.loads(self.block.handle_text(text))["error"]["code"]

    def test_every_reply_fits_the_schema_it_advertises(self):
        methods = {m["name"]: m for m in self.call("block.inspect")["result"]["methods"]}
        self.assertEqual(set(methods), {"block.inspect", "gpu.list", "gpu.sample", "gpu.summary"})
        for name, spec in methods.items():
            for gpu in ("nvidia:0", "engine:gpu0"):
                args = {"gpu": gpu} if "gpu" in spec["args_schema"]["properties"] else {}
                with self.subTest(name, gpu=gpu):
                    fits(self.call(name, **args)["result"], spec["output_schema"])

    def test_lists_gpus_and_not_the_ane(self):
        self.assertEqual(self.call("gpu.list")["result"]["gpus"], [
            {"id": "nvidia:0", "driver": "nvidia", "name": "RTX 5090", "readings": ["busy_pct", "power_w"]},
            {"id": "engine:gpu0", "driver": "agx_stats", "name": "gpu0", "readings": ["busy_pct", "jobs_s"]}])

    def test_sample_is_the_last_one_at_or_before_t(self):
        self.assertEqual(self.call("gpu.sample", gpu="nvidia:0")["result"]["t"], 0.3)
        self.assertEqual(self.call("gpu.sample", gpu="nvidia:0", t=0.2)["result"]["t"], 0.2)
        result = self.call("gpu.sample", gpu="nvidia:0", t=0.29)["result"]
        self.assertEqual(result["t"], 0.2)
        self.assertEqual(result["readings"]["busy_pct"], {"value": 30.0, "unit": "%", "prov": "measured"})
        self.assertEqual(result["readings"]["power_w"],
                         {"value": None, "unit": "W", "prov": None, "note": "not captured"})
        self.assertEqual(self.call("gpu.sample", gpu="nvidia:0", t=0)["error"]["code"], gpu_rpc.INVALID_PARAMS)

    def test_summary_skips_samples_without_the_reading(self):
        result = self.call("gpu.summary", gpu="nvidia:0")["result"]
        self.assertEqual(result["samples"], 3)
        self.assertEqual(result["readings"]["busy_pct"],
                         {"n": 3, "mean": 40.0, "min": 10.0, "max": 80.0, "unit": "%", "prov": "measured"})
        self.assertEqual((result["readings"]["power_w"]["n"], result["readings"]["power_w"]["mean"]), (2, 200.0))
        self.assertEqual((result["readings"]["temp_c"]["n"], result["readings"]["temp_c"]["mean"]), (0, None))
        self.assertEqual(self.call("gpu.summary", gpu="nvidia:0", start=0.2, end=0.3)["result"]["samples"], 2)
        self.assertEqual(self.call("gpu.summary", gpu="engine:gpu0")["result"]["readings"]["busy_pct"]["mean"], 25.0)

    def test_a_counter_past_the_float_range_is_not_captured(self):
        # statistics.fmean raises OverflowError on a whole number past the float range, killing
        # the block inside a request; the reading is "not captured", like a non-finite one.
        block = self.load(json.dumps({"t": 0.1, "cpu": [0.5],
                                      "gpu": {"nvidia:0": {**NVIDIA, "busy_pct": 10 ** 400}},
                                      "eng": {"gpu0": {"busy": 10 ** 400}}}) + "\n")
        readings = block.handle({"jsonrpc": "2.0", "id": 1, "method": "gpu.summary",
                                 "params": {"gpu": "nvidia:0"}})["result"]["readings"]
        self.assertEqual((readings["busy_pct"]["n"], readings["busy_pct"]["prov"]), (0, None))
        engine = block.handle({"jsonrpc": "2.0", "id": 2, "method": "gpu.summary",
                               "params": {"gpu": "engine:gpu0"}})["result"]["readings"]
        self.assertEqual((engine["busy_pct"]["n"], engine["busy_pct"]["prov"]), (0, None))
        gpus = block.handle({"jsonrpc": "2.0", "id": 3, "method": "gpu.list"})["result"]["gpus"]
        self.assertEqual([g["readings"] for g in gpus], [[], []])

    def test_private_fields_stay_in_the_capture(self):
        replies = json.dumps([self.call("block.inspect"), self.call("gpu.list"), self.call("gpu.sample", gpu="nvidia:0"),
                              self.call("gpu.summary", gpu="nvidia:0")])
        for private in ("secret", "0000:01:00.0", str(self.path)):
            self.assertNotIn(private, replies)

    def test_json_rpc_errors(self):
        call = '{"jsonrpc":"2.0","id":1,"method":"gpu.sample","params":%s}'
        for text, code in (
            ("{", -32700), ("[NaN]", -32700), ("[" * 100_000, -32700),
            ("[]", -32600), ("1", -32600), ('{"id":1,"method":"gpu.list"}', -32600),
            ('{"jsonrpc":"2.0","id":1,"method":3}', -32600), ('{"jsonrpc":"2.0","id":1,"method":"gpu.list","params":1}', -32600),
            ('{"jsonrpc":"2.0","id":true,"method":"gpu.list"}', -32600), ('{"jsonrpc":"2.0","id":1e999,"method":"gpu.list"}', -32600),
            ('{"jsonrpc":"2.0","id":1,"method":"gpu.reset"}', -32601),
            (call % "{}", -32602), (call % '["nvidia:0"]', -32602), (call % '{"gpu":"nvidia:9"}', -32602),
            (call % '{"gpu":0}', -32602), (call % '{"gpu":"nvidia:0","t":"1"}', -32602),
            (call % '{"gpu":"nvidia:0","t":true}', -32602), (call % '{"gpu":"nvidia:0","t":1e999}', -32602),
            (call % '{"gpu":"nvidia:0","at":1}', -32602),
        ):
            with self.subTest(text=text[:80]):
                self.assertEqual(self.code(text), code)
        self.assertIsNone(json.loads(self.block.handle_text("{"))["id"])
        huge = json.loads(self.block.handle_text(call % f'{{"gpu":"nvidia:0","t":1{"0" * 400}}}'))
        self.assertEqual(huge["result"]["t"], 0.3)

    def test_notifications_and_batches(self):
        note = {"jsonrpc": "2.0", "method": "gpu.list"}
        self.assertIsNone(self.block.handle_text(json.dumps(note)))
        self.assertIsNone(self.block.handle_text(json.dumps([note, note])))
        replies = json.loads(self.block.handle_text(json.dumps([note, {**note, "id": "a"}, 5, {**note, "id": None}])))
        self.assertEqual([r["id"] for r in replies], ["a", None, None])
        self.assertEqual(["error" in r for r in replies], [False, True, False])

    def test_captures(self):
        good = "".join(json.dumps(line) + "\n" for line in CAPTURE)
        self.block = self.load(good + '{"t": 0.4, "cpu"')  # still being written
        self.assertEqual(self.call("gpu.sample", gpu="nvidia:0")["result"]["t"], 0.3)
        for bad in ("", good + '{"t": 0.4, "cpu"\n', json.dumps(CAPTURE[0]) + "\n"):
            with self.subTest(bad=bad[-20:]), self.assertRaises(ValueError):
                self.load(bad)
        self.block = self.load('{"t": 1, "cpu": [0]}\n')
        self.assertEqual(self.call("gpu.list")["result"], {"gpus": []})

    def test_serves_one_reply_per_line_over_stdio(self):
        asks = ('{"jsonrpc":"2.0","id":1,"method":"gpu.list"}\n\n{"jsonrpc":"2.0","method":"gpu.list"}\nbroken\n'
                '{"jsonrpc":"2.0","id":2,"method":"gpu.sample","params":{"gpu":"nvidia:0"}}\n')
        run = subprocess.run([sys.executable, "-m", "coreglass", "gpu-rpc", str(self.path)], input=asks, text=True,
                             capture_output=True, cwd=ROOT, timeout=60, check=True)
        self.assertEqual([json.loads(line)["id"] for line in run.stdout.splitlines()], [1, None, 2])
        missing = subprocess.run([sys.executable, "-m", "coreglass", "gpu-rpc", str(self.path) + ".no"], input="",
                                 text=True, capture_output=True, cwd=ROOT, timeout=60, check=False)
        self.assertEqual(missing.returncode, 2)


if __name__ == "__main__":
    unittest.main()
