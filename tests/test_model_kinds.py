"""What each kind of layer keeps between tokens, and the views of it in the app.

The metadata is that of published GGUF files, with the tensors left out that do not matter. The expected sizes are worked
out by hand from the rules of llama.cpp: 2 bytes for each KV element, 4 for each element of a recurrent state."""

import contextlib
import io
import itertools
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from coreglass import agx_mesh, app_screens, attunekv, context_meter, inspect_quant, model_stats, roofline
from coreglass.__main__ import main
import test_config_stats
from test_model_stats import make_gguf

U32, STR, BOOL, ARRAY = 4, 8, 7, 9
GEMMA3 = {"block_count": 62, "embedding_length": 5376, "attention.head_count": 32, "attention.head_count_kv": 16,
          "attention.key_length": 128, "attention.value_length": 128, "attention.sliding_window": 1024}
ALL_WINDOW = {"block_count": 2, "embedding_length": 512, "attention.head_count": 8, "attention.head_count_kv": 2,
              "attention.sliding_window": 128, "attention.sliding_window_pattern": [True, True]}
NEXT = {"block_count": 48, "embedding_length": 2048, "attention.head_count": 16, "attention.head_count_kv": 2,
        "attention.key_length": 256, "attention.value_length": 256, "ssm.conv_kernel": 4, "ssm.state_size": 128,
        "ssm.group_count": 16, "ssm.time_step_rank": 32, "ssm.inner_size": 4096}
NEXT_STATE = 4 * (3 * (4096 + 2 * 16 * 128) + 128 * 4096)  # of one layer
BODY = [("token_embd.weight", [512, 100], 1), ("output.weight", [512, 100], 1), ("blk.0.ffn_up.weight", [512, 512], 1)]


def entry(value):
    if isinstance(value, list):
        return ARRAY, (BOOL if isinstance(value[0], bool) else U32, value)
    return (STR if isinstance(value, str) else U32), value


def read(arch, keys, tensors=BODY):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.gguf"
        path.write_bytes(make_gguf({"general.architecture": (STR, arch), **{f"{arch}.{k}": entry(v) for k, v in keys.items()}}, tensors))
        return model_stats.model_stats(path)


def bounds():
    """Mixed, bounded, unknown and looped caches for tests/test_gui_output.py."""
    profile = roofline.load_profile("m5-max")
    return [roofline.model_bounds(profile, stats, 4096) for stats in (
        read("gemma3", GEMMA3), read("llama", ALL_WINDOW), read("llama", {"block_count": 4}), looped())]


def looped():
    return test_config_stats.stats()


def meters():
    out = []
    for keys, arch, context, memory in ((GEMMA3, "gemma3", 32768, 64), (GEMMA3, "gemma3", 131072, 1),
                                        (ALL_WINDOW, "llama", 4096, 1), ({"block_count": 4}, "llama", 8, 1)):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            path.write_bytes(make_gguf({"general.architecture": (STR, arch), **{f"{arch}.{k}": entry(v) for k, v in keys.items()}}, BODY))
            out.append(context_meter.meter(path, context, memory))
    glm = context_meter.meter(test_config_stats.FIXTURES / "GLM-5.4.json", 32768, 512)
    return [*out, {**out[0], "gpu_in_use_gib": 3.5}, glm]


def handoffs():
    return [attunekv.inspect(demo=1, with_sweep=True), attunekv.inspect(demo=7, recompute_fraction=0.0, retention_fraction=0.0)]


class Windows(unittest.TestCase):
    def banks(self, arch, keys):
        stats = read(arch, keys)
        return {b["bank"]: (b["layers"], b["bytes_per_token"], b.get("window")) for b in stats["kv_banks"]}, stats

    def test_gemma_3_keeps_every_token_in_one_layer_of_six(self):
        banks, stats = self.banks("gemma3", GEMMA3)
        self.assertEqual(banks, {"full attention": (10, 10 * 16 * 256 * 2, None), "sliding window": (52, 52 * 16 * 256 * 2, 1024)})
        self.assertEqual(model_stats.kv_bytes(stats, 131072), 8192 * (10 * 131072 + 52 * 1024))
        self.assertEqual(model_stats.kv_bytes(stats, 100), 8192 * 62 * 100)  # nothing has left the window yet

    def test_the_list_of_the_file_wins_and_a_window_layer_can_have_its_own_width(self):
        # Gemma 4: 6 layers, the last two read the KV cache of an earlier layer of their kind
        keys = {"block_count": 6, "embedding_length": 512, "attention.head_count": 8, "attention.head_count_kv": 1,
                "attention.key_length": 512, "attention.value_length": 512, "attention.key_length_swa": 256,
                "attention.value_length_swa": 256, "attention.sliding_window": 512, "attention.shared_kv_layers": 2,
                "attention.sliding_window_pattern": [True, True, True, False, True, False]}
        banks, stats = self.banks("gemma4", keys)
        self.assertEqual(banks, {"full attention": (1, 2048, None), "sliding window": (3, 3 * 1024, 512)})
        self.assertEqual(model_stats.kv_bytes(stats, 10), 10 * (2048 + 3 * 1024))
        self.assertEqual(model_stats.kv_read_bytes(stats, 10), 10 * (2 * 2048 + 4 * 1024))  # all six layers read
        self.assertAlmostEqual(model_stats.attention_flops(stats, 10), 10 * 2 * 8 * (2 * 1024 + 4 * 512), delta=100)

    def test_llama_4_has_chunks_that_its_file_does_not_name(self):
        keys = {"block_count": 48, "embedding_length": 5120, "attention.head_count": 40, "attention.head_count_kv": 8}
        self.assertEqual(self.banks("llama4", keys)[0]["sliding window"][::2], (36, 8192))
        self.assertNotIn("kv_banks", read("llama4", {**keys, "attention.sliding_window": 0}))

    def test_a_window_that_is_not_known_is_said_and_that_of_phi_is_off(self):
        for arch, said in (("newarch", True), ("phi3", False)):
            stats = read(arch, GEMMA3)
            self.assertEqual(stats["kv_bytes_per_token"], 62 * 8192)
            self.assertEqual("1,024 tokens is not modeled" in " ".join(stats["assumptions"]), said, arch)

    def test_a_config_with_layer_types(self):
        cfg = {"sliding_window": 1024, "layer_types": ["sliding_attention"] * 5 + ["full_attention"]}
        dims = {"layers": 6, "heads": 8, "kv_heads": 4, "head_dim": 64}
        banks = model_stats._config_memory(cfg, dims)["cache"]
        self.assertEqual([(b["layers"], b["bytes_per_token"], b.get("window")) for b in banks], [(1, 1024, None), (5, 5120, 1024)])
        self.assertIsNone(model_stats._config_memory({**cfg, "use_sliding_window": False}, dims))
        self.assertIn("not modeled", model_stats._config_memory({"sliding_window": 4096}, dims)["assumptions"][0])

    def test_explicit_all_window_topology_saturates_in_every_roofline(self):
        stats = read("llama", ALL_WINDOW)
        self.assertEqual(stats["kv_bytes_per_token"], 0)
        (bank,) = stats["kv_banks"]
        self.assertEqual((bank["layers"], bank["window"], bank["bytes_per_token"]), (2, 128, 1024))
        for key in roofline.profiles():
            rates = roofline.load_profile(key)
            for context in (64, 128, 129, 8192):
                with self.subTest(profile=key, context=context):
                    kept = min(context, 128)
                    kv_bytes = 1024 * kept
                    report = roofline.model_bounds(rates, stats, context)
                    self.assertEqual(report["kv_bytes_at"][str(context)], kv_bytes)
                    decode = report["decode"]
                    self.assertEqual(decode["bytes"], stats["per_token_bytes"] + kv_bytes)
                    self.assertEqual(decode["flops"], 2 * stats["per_token_params"] + 4096 * kept)
                    self.assertAlmostEqual(decode["floor_ms"], 1000 * max(
                        decode["flops"] / rates["F"], decode["bytes"] / rates["BW"]))

    def test_config_can_name_an_all_window_topology_but_missing_types_are_unknown(self):
        dims = {"layers": 2, "heads": 8, "kv_heads": 2, "head_dim": 64}
        cfg = {"sliding_window": 128}
        (bank,) = model_stats._config_memory({**cfg, "layer_types": ["sliding_attention"] * 2}, dims)["cache"]
        self.assertEqual((bank["layers"], bank["window"], bank["bytes_per_token"]), (2, 128, 1024))
        self.assertIsNone(model_stats._config_memory({**cfg, "layer_types": ["sliding_attention", "mystery"]}, dims)["cache"])
        self.assertIsNone(model_stats._config_memory(cfg, dims)["cache"])

    def test_context_meter_can_fit_below_or_above_window_saturation(self):
        stats = read("llama", ALL_WINDOW)
        weights = stats["weight_bytes"]
        with mock.patch.object(context_meter.model_stats, "model_stats", return_value=stats), \
                mock.patch.object(context_meter.sampler, "darwin_gpus", return_value={}):
            for arch_limit, spare, expect, fits in ((None, 128 * 1024 - 1, 127, False),
                                                  (None, 128 * 1024, None, True),
                                                  (4096, 128 * 1024, 4096, True)):
                with self.subTest(arch_limit=arch_limit, spare=spare):
                    stats["max_positions"] = arch_limit
                    report = context_meter.meter("model.gguf", 2048, (weights + spare) / context_meter.GIB)
                    self.assertEqual((report["kv_bytes"], report["max_context"], report["ok"]), (131072, expect, fits))
                    message = context_meter.text(report)
                    self.assertIn("last 128 tokens only", message)
                    self.assertNotIn("KV cache not captured", message)

    def test_capacity_solver_matches_exhaustive_two_window_sizes(self):
        banks = tuple(itertools.product(range(1, 5), range(1, 4)))
        for growth, (w1, b1), (w2, b2), budget in itertools.product(range(4), banks, banks, range(-1, 31)):
            windows = [{"window": w1, "bytes_per_token": b1}, {"window": w2, "bytes_per_token": b2}]
            bounded = growth == 0 and budget >= w1 * b1 + w2 * b2
            # With at least one byte of growth per token and at most 30 spare bytes,
            # no finite answer can exceed 30 tokens.
            want = None if bounded else max((n for n in range(31)
                                             if n * growth + min(n, w1) * b1 + min(n, w2) * b2 <= budget), default=0)
            self.assertEqual(context_meter._largest_context(budget, growth, windows), want,
                             (growth, windows, budget))


class States(unittest.TestCase):
    def test_qwen3_next_has_a_kv_cache_in_one_layer_of_four(self):
        stats = read("qwen3next", NEXT)
        self.assertEqual(stats["kv_bytes_per_token"], 12 * 2 * 512 * 2)
        self.assertEqual(stats["recurrent"], {"layers": 36, "state_bytes": 36 * NEXT_STATE})
        self.assertEqual(model_stats.attention_flops(stats, 10), 12 * 2 * 16 * 512 * 10)

    def test_the_names_of_the_tensors_show_the_recurrent_layers(self):
        # Granite 4: no key length, 0 KV heads and ssm tensors in the recurrent layers
        keys = {"block_count": 4, "embedding_length": 4096, "attention.head_count": 32, "attention.head_count_kv": [0, 8, 0, 0],
                "ssm.conv_kernel": 4, "ssm.state_size": 128, "ssm.group_count": 1, "ssm.inner_size": 8192}
        stats = read("granitehybrid", keys, BODY + [(f"blk.{i}.ssm_in.weight", [8, 8], 1) for i in (0, 2, 3)])
        self.assertEqual(stats["kv_bytes_per_token"], 8 * 256 * 2)
        self.assertEqual(stats["recurrent"], {"layers": 3, "state_bytes": 3 * 4 * (3 * (8192 + 256) + 128 * 8192)})

    def test_a_layer_can_have_both(self):  # Falcon-H1
        keys = {**NEXT, "block_count": 2}
        stats = read("falcon-h1", keys, BODY + [(f"blk.{i}.{part}.weight", [8, 8], 1) for i in (0, 1) for part in ("ssm_in", "attn_k")])
        self.assertEqual((stats["kv_bytes_per_token"], stats["recurrent"]["layers"]), (2 * 2 * 512 * 2, 2))

    def test_short_convolutions(self):  # LFM2
        keys = {"block_count": 3, "embedding_length": 2048, "attention.head_count": 32, "attention.head_count_kv": [0, 0, 8],
                "shortconv.l_cache": 3}
        stats = read("lfm2", keys, BODY + [(f"blk.{i}.shortconv.conv.weight", [8, 8], 1) for i in (0, 1)])
        self.assertEqual((stats["kv_bytes_per_token"], stats["recurrent"]["state_bytes"]), (8 * 128 * 2, 2 * 4 * 2048 * 2))

    def test_mamba_has_no_kv_cache_and_no_warning_about_it(self):
        keys = {"block_count": 2, "embedding_length": 512, "attention.head_count": 0, "ssm.conv_kernel": 4, "ssm.state_size": 16,
                "ssm.inner_size": 1024}
        stats = read("mamba", keys, BODY + [(f"blk.{i}.ssm_in.weight", [8, 8], 1) for i in (0, 1)])
        report = roofline.model_bounds(roofline.load_profile("m5-max"), stats, 64)
        self.assertEqual(stats["recurrent"]["state_bytes"], 2 * 4 * (3 * 1024 + 16 * 1024))
        self.assertEqual(report["model"]["unmodeled"], [])


class Printed(unittest.TestCase):
    """Sizes that llama.cpp printed when it loaded the published files, in its issues 17578 and 15390."""

    def test_qwen3_next(self):
        stats = read("qwen3next", NEXT)
        self.assertEqual(model_stats.kv_bytes(stats, 65536), 1536 * 2**20)  # 65536 cells, 12 layers
        self.assertEqual(stats["recurrent"]["state_bytes"], 301.5 * 2**20 / 4)  # 4 cells

    def test_gpt_oss_20b(self):
        stats = read("gpt-oss", {"block_count": 24, "embedding_length": 2880, "attention.head_count": 64, "attention.head_count_kv": 8,
                                 "attention.key_length": 64, "attention.value_length": 64, "attention.sliding_window": 128})
        full, window = stats["kv_banks"]
        self.assertEqual([full["layers"], window["layers"]], [12, 12])
        self.assertEqual(4 * 512 * full["bytes_per_token"], 48 * 2**20)  # 512 cells, 12 layers, 4 streams


class Sizes(unittest.TestCase):
    def test_a_missing_head_size_is_the_width_over_the_heads(self):  # Phi-4-mini
        stats = read("phi3", {"block_count": 32, "embedding_length": 3072, "attention.head_count": 24, "attention.head_count_kv": 8})
        self.assertEqual(stats["kv_bytes_per_token"], 32 * 8 * (128 + 128) * 2)

    def test_values_can_be_narrower_than_keys(self):  # DeepSeek with MLA, and the older files without
        for heads, key, value in ((1, 576, 512), (128, 192, 128)):
            stats = read("deepseek2", {"block_count": 61, "embedding_length": 7168, "attention.head_count": 128,
                                       "attention.head_count_kv": heads, "attention.key_length": key, "attention.value_length": value})
            self.assertEqual(stats["kv_bytes_per_token"], 61 * heads * (key + value) * 2)

    def test_a_tied_embedding_is_read_as_the_output_matrix(self):
        tied = read("llama", {"block_count": 1}, [t for t in BODY if t[0] != "output.weight"])
        own = read("llama", {"block_count": 1})
        self.assertEqual(tied["per_token_bytes"], own["per_token_bytes"])
        self.assertEqual(own["weight_bytes"] - tied["weight_bytes"], 2 * 512 * 100)
        self.assertTrue(any("no output matrix" in a for a in tied["assumptions"]))

    def test_an_mtp_layer_is_stored_and_not_read(self):
        keys = {"block_count": 3, "embedding_length": 512, "attention.head_count": 8, "attention.head_count_kv": 2}
        plain, mtp = (read("glm4moe", {**keys, **more}, BODY + [("blk.2.ffn_up.weight", [512, 512], 1)])
                      for more in ({}, {"nextn_predict_layers": 1}))
        self.assertEqual(plain["per_token_bytes"] - mtp["per_token_bytes"], 2 * 512 * 512)
        self.assertEqual(plain["weight_bytes"], mtp["weight_bytes"])
        self.assertEqual((plain["kv_bytes_per_token"], mtp["kv_bytes_per_token"]), (3 * 512, 2 * 512))


class Commands(unittest.TestCase):
    def test_inspect_quant_reads_every_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, tensors in enumerate((BODY[:1], [("blk.0.attn_q.weight", [512, 512], 12), ("output.weight", [512, 100], 2)])):
                (Path(tmp) / f"m-{i + 1:05d}-of-00002.gguf").write_bytes(make_gguf(
                    {"general.architecture": (STR, "llama"), "split.count": (U32, 2), "split.no": (U32, i)}, tensors))
            report = inspect_quant.inspect(Path(tmp) / "m-00001-of-00002.gguf")
        self.assertIn("output.weight", [f["tensor"] for f in report["findings"]])

    def test_no_two_shaders_of_a_log_get_one_name(self):
        line = "CS shader: 10 instrs, 9 alu, 100 code size, 20 gprs, 4 uniforms, 0 scratch, 1024 threads, 0 loops, 0:0 spills:fills\n"
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "a.log"
            log.write_text("".join(name + line for name in ("-- conv 3: ", "-- conv: ", "-- conv: ", "")))
            names = [s["shader"] for s in agx_mesh.shader_stats(log)["shaders"]]
        self.assertEqual(names, ["conv 3", "conv", "conv 4", "CS 4"])

    def test_the_text_of_the_command_is_that_of_the_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.gguf"
            path.write_bytes(make_gguf({"general.architecture": (STR, "gemma3"), **{f"gemma3.{k}": entry(v) for k, v in GEMMA3.items()}}, BODY))
            said = []
            for more in ((), ("--json",)):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    main(["roofline", "--gpu", "m5-max", "--model", str(path), *more])
                said.append(out.getvalue())
        self.assertEqual(said[0].strip(), roofline.describe_model(json.loads(said[1])))
        self.assertIn("52 of 62 attention layers keep their last 1,024 tokens only", said[0])


class Screens(unittest.TestCase):
    def test_the_handoff_and_the_kernel_limit_have_a_card(self):
        from coreglass.app_tools import catalog
        from coreglass.__main__ import build_parser
        options = {c["command"]: {f["name"] for f in c["fields"]} for g in catalog(build_parser()) for c in g["commands"]}
        cards = {s["id"]: s["cards"] for s in app_screens.screens(set(options))}
        for card in cards["handoff"] + cards["model"]:
            self.assertLessEqual(set(card["fields"]), options[card["command"]], card["title"])
        self.assertEqual({f for c in cards["handoff"] if c["command"] == "attunekv" for f in c["fields"]} | {"--emit"}, options["attunekv"])
        self.assertIn("--measured-ms", [f for c in cards["model"] if c["command"] == "roofline" for f in c["fields"]])

    def test_the_views_open_with_the_answer(self):
        import shutil

        import test_gui_parity as gui
        if not shutil.which("node"):
            self.skipTest("node runs the script of the page")
        pages = gui.rendered([bounds()[0], meters()[1], handoffs()[0]])
        for page, first in zip(pages, ("tok/s", "OVER the limit", "positions to recompute"), strict=True):
            text = re.sub(r"<[^>]+>", " ", page)
            self.assertLess(text.index(first), 260, text[:300])
        self.assertEqual(pages[2].count('title="position '), handoffs()[0]["message_positions"])


if __name__ == "__main__":
    unittest.main()
