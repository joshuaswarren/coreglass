"""End to end: a model header and a device calibration give a roofline, a receipt, and an xray report.

Every bundled calibration runs: Apple Silicon under Metal (m1-ultra, m5-max), DGX Spark GB10, Arc Pro B60, RTX 3090
and RX 9070, and one calibration file as a user gives it. Coreglass has no calibration for Apple Silicon under Vulkan
or for the ANE: nobody measured a bandwidth there. Their profiler receipts go through xray beside the roofline
receipts.

The checks are rules that hold for any device and any model. They hold no floor against a measured run."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path

from test_config_stats import FIXTURES, run_cli
from test_model_stats import QWEN_MD, make_gguf

from coreglass import fused_pass, model_stats, roofline, xray

RECEIPTS = Path(__file__).parent.parent / "fixtures" / "xray"
# what the lab's profilers write on Apple Silicon: Vulkan under Linux, Metal under macOS, and the ANE
PROFILER_RECEIPTS = ("gpu-profile.ndjson", "omarchy-census.json", "shaderdb-agx.log", "hk-anatomy.log",
                     "metal-analyze.json", "metal-timeline.ndjson", "metal-counters-gpudebug.json",
                     "ane-run.log", "hwxc-benchmark.json")
CONTEXTS = (1, 1024, 32768, 1_048_576)
DENSE_MD = {k.replace("qwen3moe", "llama"): v for k, v in QWEN_MD.items() if "expert" not in k} | {
    "general.architecture": (8, "llama")}
HYBRID_MD = {"general.architecture": (8, "qwen35"), "qwen35.block_count": (4, 32), "qwen35.attention.head_count": (4, 16),
             "qwen35.attention.head_count_kv": (4, 4), "qwen35.attention.key_length": (4, 256),
             "qwen35.full_attention_interval": (4, 4), "qwen35.ssm.conv_kernel": (4, 4), "qwen35.ssm.state_size": (4, 128),
             "qwen35.ssm.group_count": (4, 16), "qwen35.ssm.time_step_rank": (4, 32), "qwen35.ssm.inner_size": (4, 4096)}
BODY = [("token_embd.weight", [256, 1000], 1), ("blk.0.attn_q.weight", [256, 256], 12), ("output.weight", [256, 1000], 1)]


class Chain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.models = {"GLM-5.4 config": FIXTURES / "GLM-5.4.json"}
        for name, metadata, tensors in (("dense", DENSE_MD, BODY), ("hybrid", HYBRID_MD, BODY),
                                        ("moe", QWEN_MD, [*BODY, ("blk.0.ffn_gate_exps.weight", [256, 512, 8], 12)])):
            cls.models[f"{name} GGUF"] = cls.root / f"{name}.gguf"
            cls.models[f"{name} GGUF"].write_bytes(make_gguf(metadata, tensors))
        cls.stats = {name: model_stats.model_stats(path) for name, path in cls.models.items()}
        profiles = Path(roofline.__file__).with_name("profiles")
        cls.devices = {key: json.loads((profiles / f"{key}.json").read_text()) for key in roofline.profiles()}
        own = cls.root / "calibration.json"
        own.write_text(json.dumps({"device_name": "calibration file", "F": 4e12, "BW": 1.5e11}))
        cls.devices[str(own)] = json.loads(own.read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def cli(self, *argv, status=0):
        code, out, err = run_cli(*map(str, argv))
        self.assertEqual(code, status, err)
        return out, err

    def bounds(self, device, model, context):
        return json.loads(self.cli("roofline", "--gpu", device, "--model", self.models[model], "--context", context, "--json")[0])

    def test_the_configs_this_file_is_for_are_bundled(self):
        self.assertLessEqual({"m1-ultra", "m5-max", "gb10", "b60"}, set(self.devices))
        self.assertEqual({d["vendor"] for d in self.devices.values() if "vendor" in d}, {"apple", "nvidia", "intel", "amd"})

    def test_floors_follow_from_the_calibration_and_no_ceiling_passes_it(self):
        for (device, rates), model, context in itertools.product(self.devices.items(), self.models, CONTEXTS):
            with self.subTest(device=device, model=model, context=context):
                report = self.bounds(device, model, context)
                for side, tokens in (("decode", 1), ("prefill", context)):
                    found = report[side]
                    compute, memory = found["flops"] / rates["F"], found["bytes"] / rates["BW"]
                    self.assertAlmostEqual(found["floor_ms"] / (1000 * max(compute, memory)), 1, places=12)
                    self.assertEqual(found["bound"], "compute" if compute > memory else "memory")
                    # a pass at the ceiling moves the bandwidth or the peak rate, and no more than either
                    passes = found["tps_ceiling"] / tokens
                    used = passes * found["bytes"] / rates["BW"], passes * found["flops"] / rates["F"]
                    self.assertAlmostEqual(max(used), 1, places=12)

    def test_more_context_never_lowers_a_floor(self):
        for device, model in itertools.product(self.devices, self.models):
            with self.subTest(device=device, model=model):
                reports = [self.bounds(device, model, context) for context in CONTEXTS]
                for side in ("decode", "prefill"):
                    floors = [r[side]["floor_ms"] for r in reports]
                    self.assertEqual(floors, sorted(floors))
                sizes = [r["kv_bytes_at"][str(c)] for r, c in zip(reports, CONTEXTS)]
                self.assertEqual(sizes, sorted(set(sizes)))

    def test_the_context_meter_and_the_roofline_size_the_same_kv_cache(self):
        for model, context in itertools.product(self.models, CONTEXTS):
            with self.subTest(model=model, context=context):
                meter = self.cli("xray", "--context-meter", self.models[model], "--context", context, "--memory-gb", 4096,
                                 "--json")[0]
                self.assertEqual(json.loads(meter)["kv_bytes"], self.bounds("gb10", model, context)["kv_bytes_at"][str(context)])

    def test_a_fused_pass_costs_at_least_one_decode_row_and_at_most_all_its_rows(self):
        grid = {"drafts": (1, 4, 8), "requests": (1, 4), "contexts": (1024, 32768), "proposal": 16}
        for (device, rates), (model, stats) in itertools.product(self.devices.items(), self.stats.items()):
            cells = fused_pass.model_sweep(rates, stats, **grid)["cells"]
            for cell in cells:
                with self.subTest(device=device, model=model, **{k: cell[k] for k in ("m", "b_req", "context")}):
                    row = roofline.model_bounds(rates, stats, context=cell["context"])["decode"]["floor_ms"]
                    rows = cell["b_req"] * grid["proposal"] * (1 + cell["m"])
                    self.assertGreaterEqual(cell["round_ms"], row * (1 - 1e-12))
                    self.assertLessEqual(cell["round_ms"], rows * row * (1 + 1e-12))
            # one more draft or one more request never makes a pass faster
            for context, b_req in itertools.product(grid["contexts"], grid["requests"]):
                times = [c["round_ms"] for c in cells if (c["context"], c["b_req"]) == (context, b_req)]
                self.assertEqual(times, sorted(times), (device, model))

    def test_a_decode_row_costs_the_same_in_the_roofline_and_in_a_fused_pass(self):
        compute_only, memory_only = {"name": "compute", "F": 1.0, "BW": 1e30}, {"name": "memory", "F": 1e30, "BW": 1.0}
        grid = {"drafts": (3,), "requests": (1,), "contexts": (32768,), "proposal": 16}
        for model, stats in self.stats.items():
            with self.subTest(model=model):
                (cell,) = fused_pass.model_sweep(compute_only, stats, **grid)["cells"]
                row = roofline.model_bounds(compute_only, stats, context=32768)["decode"]
                # the roofline left attention out for a model without KV banks; the fused pass counted it
                self.assertGreater(row["flops"], 2 * stats["per_token_params"])
                self.assertAlmostEqual(cell["round_ms"] / (64 * row["floor_ms"]), 1, places=12)
        for model, state in (("dense GGUF", 0), ("hybrid GGUF", self.stats["hybrid GGUF"]["recurrent"]["state_bytes"])):
            with self.subTest(model=model):
                (cell,) = fused_pass.model_sweep(memory_only, self.stats[model], **grid)["cells"]
                row = roofline.model_bounds(memory_only, self.stats[model], context=32768)["decode"]
                # the rows of one request share the weights and the KV cache; each of the 3 drafts adds its own state
                self.assertAlmostEqual(cell["round_ms"], row["floor_ms"] + 1000 * 2 * state * 3, places=3)
        self.assertGreater(self.stats["hybrid GGUF"]["recurrent"]["state_bytes"], 0)

    def test_a_calibration_file_that_is_no_object_is_refused(self):
        bad = self.root / "bad.json"
        for doc in ([1.3e14, 2.5e11], "gb10", None, 7):
            bad.write_text(json.dumps(doc))
            for argv in (("roofline", "--gpu", bad, "--model", self.models["GLM-5.4 config"]),
                         ("roofline", "--gpu", bad, "--flops", 1e9, "--bytes", 1e8),
                         ("fused-pass", "model", self.models["dense GGUF"], "--device", bad)):
                with self.subTest(doc=doc, command=argv[:2]):
                    self.assertIn("expected a JSON profile object", self.cli(*argv, status=2)[1])

    def test_more_context_than_the_model_takes_is_refused(self):
        glm, most = self.models["GLM-5.4 config"], self.stats["GLM-5.4 config"]["max_positions"]
        self.cli("roofline", "--gpu", "b60", "--model", glm, "--context", most)
        self.assertIn(f"{most:,} tokens", self.cli("roofline", "--gpu", "b60", "--model", glm, "--context", most + 1, status=2)[1])
        self.assertIn(f"{most:,} tokens", self.cli("fused-pass", "model", glm, "--device", "b60", "--requests", 1,
                                                   "--contexts", f"1024,{most + 1}", status=2)[1])
        # a GGUF header names no limit, so none applies
        self.cli("roofline", "--gpu", "b60", "--model", self.models["dense GGUF"], "--context", 2**40)

    def receipt(self, device, name, *argv):
        path = self.root / f"{Path(device).stem}-{name}.json"
        self.cli("roofline", "--gpu", device, *argv, "--emit", path)
        return path

    def test_xray_reads_a_model_receipt_and_recomputes_its_floors(self):
        for device, model in itertools.product(self.devices, self.models):
            with self.subTest(device=device, model=model):
                path = self.receipt(device, "model", "--model", self.models[model], "--context", 32768)
                saved = json.loads(path.read_text())
                rows = {a["label"]: a for a in xray.parse(path)["attribution"]}
                for side in ("decode", "prefill"):
                    self.assertEqual(rows[f"{side} latency floor"]["value"], saved[side]["floor_ms"])
                    self.assertEqual(rows[f"{side} latency floor"]["prov"], "modeled")
                # an edited floor in the file changes nothing: the row comes from the saved FLOP, bytes and rates
                edited = {**saved, "decode": {**saved["decode"], "floor_ms": saved["decode"]["floor_ms"] / 1000}}
                path.write_text(json.dumps(edited))
                self.assertEqual(xray.parse(path)["attribution"][0]["value"], saved["decode"]["floor_ms"])
                path.write_text(json.dumps({**saved, "profile": {**saved["profile"], "BW": "fast"}}))
                report = xray.ingest([path])
                self.assertEqual((report["attribution"], len(report["skipped"])), ([], 1))

    def test_one_report_takes_the_roofline_receipts_beside_the_profiler_receipts(self):
        paths = [RECEIPTS / name for name in PROFILER_RECEIPTS]
        for device in self.devices:
            paths.append(self.receipt(device, "model", "--model", self.models["GLM-5.4 config"]))
            floor = json.loads(self.cli("roofline", "--gpu", device, "--flops", 1e12, "--bytes", 1e10, "--json")[0])["floor_ms"]
            paths.append(self.receipt(device, "run", "--flops", 1e12, "--bytes", 1e10, "--measured-ms", 4 * floor))
        report = xray.ingest(paths)
        self.assertEqual(report["skipped"], [])
        self.assertEqual(len(report["sources"]), len(paths))
        self.assertLessEqual({"coreglass:roofline", "coreglass:model-roofline", "omarchy-mlx:gpu-profile", "metal-xray:analyze",
                              "ane-run:exec-time"}, set(report["tools"]))
        measured = [h for h in report["headroom"] if h["unit"] == "workloads/s"]
        self.assertEqual([h["factor"] for h in measured], [4.0] * len(self.devices))
        self.assertEqual(report["flags"], [f for f in report["flags"] if "roofline" not in f])


if __name__ == "__main__":
    unittest.main()
