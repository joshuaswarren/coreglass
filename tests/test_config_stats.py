"""GLM-5 to GLM-5.4 from config.json alone: weights, loop passes, KV banks, context meter and rooflines.

fixtures/hf-configs holds the unchanged config.json of zai-org/GLM-5.4 at e123c583, with its license. GLM-5.2 has the
same language model without the loop, and GLM-5.1 that one without a list of indexers. The totals are the ones Hugging
Face publishes for the checkpoints: `safetensors.total` of the model API and `metadata.total_size` of
model.safetensors.index.json."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import __main__ as cli
from coreglass import app_tools, config_stats, context_meter, fused_pass, hf_forensics, model_stats, roofline

FIXTURES = Path(__file__).parent / "fixtures" / "hf-configs"
GIB = 2**30


def config(name="GLM-5.4", **text):
    doc = json.loads((FIXTURES / "GLM-5.4.json").read_text())
    if name != "GLM-5.4":
        doc = {k: v for k, v in doc["text_config"].items() if not k.startswith("loop_")}
        doc["model_type"] = "glm_moe_dsa"
    if name == "GLM-5.1":
        del doc["indexer_types"]
    (doc.get("text_config") or doc).update(text)
    return doc


def stats(name="GLM-5.4", **text):
    return config_stats.stats(config(name, **text), name)


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            cli.main(list(argv))
        except SystemExit as exc:
            return exc.code or 0, out.getvalue(), err.getvalue()
    return 0, out.getvalue(), err.getvalue()


class PublishedTotals(unittest.TestCase):
    def check(self, doc, elements, size):
        found = config_stats.stats(doc, "x")
        self.assertEqual((found["elements"], found["weight_bytes"]), (elements, size))

    def test_glm_5_4_to_the_byte(self):
        self.check(config(), 753_985_860_610, 780_221_386_756)

    def test_glm_5_4_in_bf16(self):
        doc = config()
        del doc["quantization_config"]
        self.check(doc, 753_985_860_610, 2 * 753_985_841_154 + 4 * 19_456)

    def test_glm_5_2_has_no_loop_and_glm_5_1_an_indexer_in_every_layer(self):
        self.check(config("GLM-5.2"), 753_329_940_480, 2 * 753_329_921_024 + 4 * 19_456)
        self.check(config("GLM-5.1"), 753_864_139_008, 2 * 753_864_119_552 + 4 * 19_456)
        self.assertNotIn("loop", stats("GLM-5.2"))

    def test_tied_embeddings_save_storage_not_output_projection_work(self):
        for model in ("GLM-5.2", "GLM-5.4"):
            with self.subTest(model=model):
                untied = config(model, tie_word_embeddings=False)
                untied.pop("quantization_config", None)
                tied = copy.deepcopy(untied)
                text = tied.get("text_config", tied)
                text["tie_word_embeddings"] = True
                count = text["hidden_size"] * text["vocab_size"]
                separate = config_stats.stats(untied, "untied")
                shared = config_stats.stats(tied, "tied")
                self.assertEqual(separate["elements"] - shared["elements"], count)
                self.assertEqual(separate["weight_bytes"] - shared["weight_bytes"], 2 * count)
                self.assertEqual(shared["per_token_params"], separate["per_token_params"])
                self.assertEqual(shared["per_token_bytes"], separate["per_token_bytes"])
                for key in ("rtx3090", "rx9070", "m5-max"):
                    profile = roofline.load_profile(key)
                    a, b = (roofline.model_bounds(profile, r, context=16) for r in (separate, shared))
                    self.assertEqual((a["decode"], a["prefill"]), (b["decode"], b["prefill"]))

    def test_glm_5_3_with_the_misspelled_indexer_entry_of_its_config(self):
        # the published list: these names for every layer and the MTP layer, with indexers_proj for indexer.weights_proj
        plain = ["lm_head", "model.embed_tokens", "model.norm"]
        for i in range(79):
            plain += [f"model.layers.{i}.{m}" for m in ("self_attn.indexers_proj", "mlp.gate", "eh_proj", "input_layernorm")]
        doc = {**config("GLM-5.2"), "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                                                            "modules_to_not_convert": plain}}
        self.check(doc, 753_329_940_480, 755_617_140_416)


class Loop(unittest.TestCase):
    def test_passes_and_weights_read_for_a_token(self):
        twice, once = stats(), stats(loop_cycles=1)
        self.assertEqual(twice["loop"], {"prelude": 26, "layers": 28, "cycles": 2, "coda": 24, "window": 128,
                                         "stored_layers": 78, "layer_passes": 106})
        # q, kv and o projections; 8 experts and the shared one; gate, its bias and the norms; no second indexer
        layer = (6144 * 2048 + 2048 * 64 * 256 + 6144 * 576 + 512 * 64 * 448 + 64 * 256 * 6144
                 + 9 * 3 * 6144 * 2048 + 256 * 6144 + 256 + 2048 + 512 + 2 * 6144)
        self.assertEqual(twice["per_token_params"] - once["per_token_params"], 28 * layer + 6145)
        # the stored weights differ by the one gate of the second cycle
        self.assertEqual(twice["elements"] - once["elements"], 6145)
        self.assertEqual(twice["expert_bytes"], once["expert_bytes"] * 103 // 75)

    def test_one_pass_reads_what_glm_5_2_reads(self):
        doc = config(loop_cycles=1)
        del doc["quantization_config"]
        self.assertEqual(config_stats.stats(doc, "x")["per_token_params"], stats("GLM-5.2")["per_token_params"] + 6145)

    def test_kv_banks(self):
        found = stats()
        banks = {b["bank"]: b for b in found["kv_banks"]}
        latent = (512 + 64) * 2
        self.assertEqual({k: (b["layers"], b["bytes_per_token"], b.get("window")) for k, b in banks.items()}, {
            "prelude and coda": (50, 50 * latent, None), "loop cycle 1": (28, 28 * latent, None),
            "loop cycle 2": (28, 28 * latent, 128), "index keys": (21, 21 * 128 * 2, None)})
        self.assertEqual(found["kv_bytes_per_token"], 78 * latent + 21 * 256)

    def test_the_second_cycle_stops_growing_at_its_window(self):
        found = stats()
        self.assertEqual(model_stats.kv_bytes(found, 100), 100 * (95_232 + 28 * 1152))
        for context in (128, 129, 1_048_576):
            self.assertEqual(model_stats.kv_bytes(found, context), 95_232 * context + 28 * 1152 * 128)

    def test_a_third_cycle_adds_a_window_and_no_full_cache(self):
        found = stats(loop_cycles=3)
        self.assertEqual([b["bank"] for b in found["kv_banks"] if "window" in b], ["loop cycle 2", "loop cycle 3"])
        self.assertEqual((found["loop"]["layer_passes"], found["kv_bytes_per_token"]), (134, 95_232))

    def test_a_pass_reads_the_picked_positions_and_not_the_whole_cache(self):
        found = stats()
        # 50 layers once and 28 twice at 2,048 positions, 128 of the window, and all index keys
        expect = (50 + 2 * 28) * 1152 * 2048 + 28 * 1152 * 128 + 21 * 256 * 1_048_576
        self.assertEqual(model_stats.kv_read_bytes(found, 1_048_576), expect)
        more = model_stats.kv_read_bytes(found, 1_048_576, rows=6) - expect
        self.assertEqual(more, 106 * 1152 * 2048 * 5)
        self.assertEqual(model_stats.kv_read_bytes(found, 1000, rows=6),
                         (106 * 1152 + 21 * 256) * 1000 + 28 * 1152 * 128)

    def test_attention_flops(self):
        found = stats()
        self.assertEqual(model_stats.attention_flops(found, 1_048_576),
                         2 * 64 * (512 + 64 + 512) * (106 * 2048 + 28 * 128) + 2 * 32 * 128 * 21 * 1_048_576)

    def test_attention_on_the_latents_is_the_cheapest_way_to_use_a_latent_cache(self):
        bank = stats()["kv_banks"][0]
        expanded = 2 * 64 * (256 + 256) + 2 * 512 * 64 * (192 + 256)  # attend over full keys and values, after kv_b_proj
        self.assertLess(bank["flops_per_token"] / bank["layers"], expanded / 200)

    def test_models_without_banks_read_their_whole_cache(self):
        plain = {"kv_bytes_per_token": 10, "dims": {"heads": 2, "head_dim": 8, "layers": 3}}
        self.assertEqual((model_stats.kv_bytes(plain, 50), model_stats.kv_read_bytes(plain, 50, rows=9)), (500, 500))
        self.assertEqual(model_stats.attention_flops(plain, 50), 4 * 2 * 8 * 3 * 50)
        self.assertEqual(model_stats.kv_bytes({"kv_bytes_per_token": None}, 50), 0)


class Refusals(unittest.TestCase):
    def test_what_the_config_cannot_size_is_refused(self):
        other = {**config(), "model_type": "glm5_next"}
        packed = config()
        packed["quantization_config"]["quant_method"] = "nvfp4"
        for doc, reason in ((other, "glm5_next"), ([], "None"), (packed, "nvfp4"), (config(loop_coda_layers=23), "add up"),
                            (config(indexer_types=["full"] * 77), "indexer_types"), (config(kv_lora_rank=None), "kv_lora_rank"),
                            (config(loop_swa_window=0), "loop_swa_window"), (config(hidden_size=True), "hidden_size")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                config_stats.stats(doc, "x")
    def test_a_malformed_field_is_refused_too(self):
        # the file can come from the hub. Each of these raised AttributeError, TypeError or OverflowError,
        # or walked layers for minutes
        def quant(**change):
            doc = config()
            doc["quantization_config"].update(change)
            return doc

        many = 10**7
        for doc, reason in (({**config(), "quantization_config": "mxfp8"}, "quantization_config"),
                            (quant(modules_to_not_convert=7), "modules_to_not_convert"),
                            (quant(modules_to_not_convert=[1]), "modules_to_not_convert"),
                            (quant(quant_method=[]), "quant_method"),
                            (config(indexer_types=5), "indexer_types"),
                            (config(indexer_types=[{}] * 78), "indexer_types"),
                            (config(max_position_embeddings="1M"), "max_position_embeddings"),
                            (config(num_nextn_predict_layers="1"), "num_nextn_predict_layers"),
                            (config(num_nextn_predict_layers=many), "num_nextn_predict_layers"),
                            (config(loop_cycles=many), "loop_cycles"),
                            (config(num_hidden_layers=many, loop_coda_layers=many - 54, indexer_types=None),
                             "num_hidden_layers"),
                            (config(num_experts_per_tok=10**30), "num_experts_per_tok")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                config_stats.stats(doc, "x")


class Sources(unittest.TestCase):
    def test_a_hub_name_fetches_the_config_and_nothing_else(self):
        with mock.patch.object(hf_forensics, "_get_json", return_value=config()) as get:
            found = model_stats.model_stats("hf:zai-org/GLM-5.4")
        self.assertEqual([c.args for c in get.call_args_list], [("https://huggingface.co/zai-org/GLM-5.4/resolve/main/config.json",)])
        self.assertEqual((found["model"], found["format"], found["prov"]), ("zai-org/GLM-5.4", "config", "modeled"))
        with mock.patch.object(hf_forensics, "_get_json", side_effect=hf_forensics.ForensicsError("HTTP 404")), \
                self.assertRaisesRegex(ValueError, "404"):
            model_stats.model_stats("hf:zai-org/none")
        with self.assertRaisesRegex(ValueError, "OWNER/NAME"):
            model_stats.model_stats("hf:GLM-5.4")

    def test_a_bare_repo_name_never_goes_to_the_network(self):
        with mock.patch.object(hf_forensics, "_get_json") as get, self.assertRaisesRegex(ValueError, "write hf:zai-org/GLM-5.4"):
            model_stats.model_stats("zai-org/GLM-5.4")
        get.assert_not_called()

    def test_a_directory_with_the_config_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps(config()))
            self.assertEqual(model_stats.model_stats(tmp)["weight_bytes"], 780_221_386_756)
            (Path(tmp) / "config.json").write_text(json.dumps({"model_type": "llama"}))
            with self.assertRaisesRegex(ValueError, "give the weight files"):
                model_stats.model_stats(tmp)

    def test_a_partial_download_is_named_and_certifies_no_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps(config()))
            (Path(tmp) / "model-00001-of-00282.safetensors").write_bytes(b"\0" * 1000)
            report = context_meter.meter(tmp, 8192, 2048)
        self.assertIsNone(report["ok"])
        self.assertIn("the config describes 780.2 GB", context_meter.text(report))


class Meter(unittest.TestCase):
    PATH = str(FIXTURES / "GLM-5.4.json")

    def test_report_at_the_full_context(self):
        code, out, _ = run_cli("xray", "--context-meter", self.PATH, "--context", "1048576", "--memory-gb", "1024")
        self.assertEqual(code, 0)
        for line in ("weights    726.64 GiB", "78 stored layers, 106 layer passes for each token: layers 26-53 run 2 times",
                     "KV cache    93.00 GiB", "56.25 GiB  prelude and coda, 50 layers", "31.50 GiB  loop cycle 1, 28 layers",
                     "3.94 MiB  loop cycle 2, 28 layers, last 128 tokens only", "5.25 GiB  index keys, 21 layers",
                     "124.50 GiB  in total if the runtime keeps every token of every cycle",
                     "1,048,576 tokens (the most this model takes)"):
            self.assertIn(line, out)

    def test_the_window_is_a_fixed_cost_of_the_largest_context(self):
        weights, window = 780_221_386_756, 28 * 1152 * 128
        for spare, most in ((0, 5000), (-1, 4999)):
            limit = (weights + window + 5000 * 95_232 + spare) / GIB
            report = context_meter.meter(self.PATH, 5000, limit)
            self.assertEqual((report["max_context"], report["ok"]), (most, spare == 0))

    def test_the_largest_context_is_exact_below_the_window_too(self):
        found, weights = stats(), 780_221_386_756
        for most in (0, 1, 31, 127, 128, 129, 5000):
            for spare, expect in ((0, most), (-1, most - 1)):
                if expect >= 0:
                    limit = (weights + model_stats.kv_bytes(found, most) + spare) / GIB
                    self.assertEqual(context_meter.meter(self.PATH, 1, limit)["max_context"], expect, (most, spare))

    def test_two_windows(self):
        banks = [{"bytes_per_token": 10}, {"bytes_per_token": 5, "window": 100}, {"bytes_per_token": 3, "window": 40}]
        for tokens in (0, 1, 39, 40, 41, 99, 100, 101, 1000):
            size = model_stats.kv_bytes({"kv_banks": banks}, tokens)
            self.assertEqual(context_meter._largest_context(size, 10, banks[1:]), tokens)
        self.assertEqual(context_meter._largest_context(-5, 10, banks[1:]), 0)

    def test_more_context_than_the_model_takes(self):
        code, out, _ = run_cli("xray", "--context-meter", self.PATH, "--context", "2000000", "--memory-gb", "2048")
        self.assertIn("the model takes 1,048,576 tokens at most, fewer than --context", out)
        self.assertEqual(code, 0)

    def test_a_model_without_banks_prints_as_before(self):
        plain = {"model": "m", "file": "m.gguf", "weight_bytes": GIB, "kv_bytes_per_token": 2**20, "assumptions": [], "unmodeled": []}
        with mock.patch.object(context_meter.model_stats, "model_stats", return_value=plain), \
                mock.patch.object(context_meter.sampler, "darwin_gpus", return_value={}):
            shown = context_meter.text(context_meter.meter("m.gguf", 1024, 4)).splitlines()
        self.assertEqual([line.split()[0] for line in shown[2:]], ["█", "▒", "limit", "largest"])
        self.assertIn("(before runtime buffers and other apps)", shown[-1])


class Rooflines(unittest.TestCase):
    def test_tied_config_roofline_form_matches_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(config(tie_word_embeddings=True)))
            parser = cli.build_parser()
            for key in ("rtx3090", "rx9070", "m5-max"):
                with self.subTest(profile=key):
                    hand = ["roofline", "--gpu", key, "--model", str(path), "--context", "16", "--json"]
                    form = app_tools.argv(parser, "roofline",
                                          {"--gpu": key, "--model": str(path), "--context": "16", "--json": True})
                    direct, from_form = run_cli(*hand), run_cli(*form)
                    self.assertEqual(direct[0], 0, direct[2])
                    self.assertEqual(from_form, direct)

    def test_floors_stay_below_published_step_times(self):
        # vLLM, "GLM-5.4 on vLLM" (2026-12-23): GB300 x 8, MXFP8, 32K prompts, 6 rows for each request
        measured = {1: 8.90, 2: 11.00, 4: 14.08, 8: 18.53, 16: 24.69}
        gpus = {"name": "8 x GB300", "F": 1e18, "BW": 8 * 8e12}
        sweep = fused_pass.model_sweep(gpus, stats(), drafts=(1,), requests=tuple(measured), contexts=(32768,), proposal=3)
        for cell in sweep["cells"]:
            with self.subTest(requests=cell["b_req"]):
                self.assertLess(cell["round_ms"], measured[cell["b_req"]])
                self.assertGreater(cell["round_ms"], measured[cell["b_req"]] / 3)

    def test_fused_pass_cell_by_hand(self):
        found = stats()
        gpu = {"name": "g", "F": 1e30, "BW": 1e12}
        (cell,) = fused_pass.model_sweep(gpu, found, drafts=(1,), requests=(2,), contexts=(4096,), proposal=8)["cells"]
        share = 8 / 256
        experts = found["expert_bytes"] * ((1 - (1 - share) ** 32) - share)
        # 16 rows of a request can pick more than the 4,096 positions there are, so it reads them all
        kv = 2 * ((106 * 1152 + 21 * 256) * 4096 + 28 * 1152 * 128)
        self.assertAlmostEqual(cell["round_ms"], (found["per_token_bytes"] + experts + kv) / 1e12 * 1e3, places=6)

    def test_assumptions_name_the_loop(self):
        report = fused_pass.analyze([fused_pass.model_sweep(roofline.load_profile("gb10"), stats())])
        assumed = " | ".join(report["sweeps"][0]["assumptions"])
        self.assertIn("those of the looped layers 2 times", assumed)
        self.assertIn("each row reads the KV positions its sparse attention picks", assumed)
        self.assertNotIn("does not give its shape", " ".join(report["sweeps"][0]["unmodeled"]))

    def test_model_roofline(self):
        found = stats()
        report = roofline.model_bounds(roofline.load_profile("gb10"), found, context=1_048_576)
        self.assertEqual(report["decode"]["bytes"], found["per_token_bytes"] + model_stats.kv_read_bytes(found, 1_048_576))
        self.assertEqual(report["kv_bytes_at"]["1048576"], 95_232 * 1_048_576 + 28 * 1152 * 128)
        self.assertEqual(report["model"]["loop"]["layer_passes"], 106)

    def test_commands(self):
        path = str(FIXTURES / "GLM-5.4.json")
        code, out, _ = run_cli("roofline", "--gpu", "gb10", "--model", path, "--context", "8192")
        self.assertEqual(code, 0)
        self.assertIn("78 stored layers, 106 layer passes for each token", out)
        code, out, _ = run_cli("fused-pass", "model", path, "--device", "gb10", "--requests", "1", "--contexts", "1024", "--json")
        self.assertEqual((code, len(json.loads(out)["slices"])), (0, 1))
        self.assertEqual(run_cli("xray", "--context-meter", "zai-org/GLM-5.4")[0], 2)
        self.assertEqual(run_cli("fused-pass", "model", "zai-org/GLM-5.4")[0], 2)


class Unchanged(unittest.TestCase):
    def test_the_config_is_not_modified(self):
        doc = config()
        before = copy.deepcopy(doc)
        config_stats.stats(doc, "x")
        self.assertEqual(doc, before)


if __name__ == "__main__":
    unittest.main()
