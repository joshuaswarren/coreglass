"""Edge cases of the commands that need no GPU: roofline --model, inspect-gguf, tco, tco-diff, agx-stats, the diff of two
shader logs and the EXL3 K-slab bench. Each case gave a wrong number, a wrong reason or a traceback before."""

import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import agx_mesh, app_tools, context_meter, exl3_kernels, model_stats, tco_diff, xray
from coreglass.__main__ import build_parser, main
from tests.test_model_stats import make_gguf

import test_gui_forms as forms
import test_gui_parity as gui

U32, STR, ARRAY = 4, 8, 9
SHAPE = {"general.architecture": (STR, "llama"), "general.name": (STR, "toy"), "llama.block_count": (U32, 4),
         "llama.embedding_length": (U32, 512), "llama.attention.key_length": (U32, 64)}
HEADS = {"llama.attention.head_count": (U32, 8), "llama.attention.head_count_kv": (U32, 2)}
TENSORS = [("token_embd.weight", [512, 1000], 1), ("blk.0.attn_q.weight", [512, 512], 1), ("blk.0.ffn_up.weight", [512, 2048], 1)]
AGX = ("CS shader: {} instrs, 2610 alu, 1308 fscib, 412 ic, 21050 code size, {} gprs, 432 uniforms, 0 scratch, 1024 threads, "
       "3 loops, {}:0 spills:fills, 12 preamble inst\n")


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, content):
        path = self.dir / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else
                         (content if isinstance(content, str) else json.dumps(content)).encode())
        return path

    def gguf(self, name, metadata, tensors=None):
        return self.write(name, make_gguf(metadata, TENSORS if tensors is None else tensors))

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                main([str(a) for a in argv])
                code = 0
            except SystemExit as exc:
                code = exc.code or 0
        return code, out.getvalue(), err.getvalue()

    def refused(self, *argv):
        code, out, err = self.cli(*argv)
        self.assertEqual((code, out), (2, ""), err)
        return err


class SplitGguf(Files):
    def parts(self, stem, *tensors):
        count = {"split.count": (U32, len(tensors))}
        return [self.gguf(f"{stem}-{i + 1:05d}-of-{len(tensors):05d}.gguf",
                          {**(SHAPE | HEADS if i == 0 else {}), **count, "split.no": (U32, i)}, part)
                for i, part in enumerate(tensors)]

    def bounds(self, path):
        code, out, err = self.cli("roofline", "--gpu", "rx9070", "--model", path, "--context", 1024, "--json")
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        return report["decode"], report["prefill"], report["model"]["weight_bytes"], report["model"]["model"]

    def test_any_part_gives_the_limits_of_the_whole_model(self):
        whole = self.bounds(self.gguf("whole.gguf", SHAPE | HEADS))
        for path in (*self.parts("two", TENSORS[:2], TENSORS[2:]), *self.parts("empty", [], TENSORS)):
            with self.subTest(path=path.name):
                self.assertEqual(self.bounds(path), whole)

    @forms.needs_node
    def test_the_page_shows_the_totals_of_the_whole_model_for_any_part(self):
        paths = [self.gguf("whole.gguf", SHAPE | HEADS), *self.parts("two", TENSORS[:2], TENSORS[2:])]
        parser = build_parser()
        reports = [json.loads(self.cli(*app_tools.argv(parser, "roofline", {"--gpu": "rx9070", "--model": str(p), "--json": True}))[1])
                   for p in paths]
        for path, page in zip(paths, gui.rendered(reports)):
            with self.subTest(path=path.name):
                shown = re.sub(r"<[^>]+>", " ", page).replace(",", "").split()
                self.assertIn(str(2 * (512 * 1000 + 512 * 512 + 512 * 2048)), shown, "weight_bytes")
                self.assertIn(str(512 * 1000 + 512 * 512 + 512 * 2048), shown, "elements")

    def test_the_context_meter_counts_every_part(self):
        first, _ = self.parts("two", TENSORS[:2], TENSORS[2:])
        self.assertEqual(context_meter.meter(first, 1024, 1)["weight_bytes"], 2 * (512 * 1000 + 512 * 512 + 512 * 2048))

    def test_a_memory_size_that_is_no_limit_is_refused(self):
        """`--memory-gb 0.0000000001` is less than a byte, and the share of a limit of 0 was a ZeroDivisionError. 1e308 GiB
        is more than a float holds. Both tracebacks ended with exit 1, which is "it does not fit" for a gate."""
        model = self.gguf("whole.gguf", SHAPE | HEADS)
        for size in ("0.0000000001", "1e-320", "1e308"):
            with self.subTest(size=size):
                self.assertIn(f"--memory-gb {float(size):g}: expected a size from one byte up",
                              self.refused("xray", "--context-meter", model, "--memory-gb", size, "--json"))
        self.assertEqual(self.cli("xray", "--context-meter", model, "--memory-gb", "1e-9", "--json")[0], 1)  # one byte: it is over
        code, out, _ = self.cli("xray", "--context-meter", model, "--memory-gb", "1e200", "--json")
        self.assertEqual((code, json.loads(out)["used_pct"]), (0, 0.0))

    def test_a_missing_part_is_named(self):
        first, second = self.parts("two", TENSORS[:2], TENSORS[2:])
        second.unlink()
        self.assertIn("two-00002-of-00002.gguf", self.refused("roofline", "--gpu", "rx9070", "--model", first))

    def test_a_renamed_part_is_not_taken_for_a_model(self):
        first, _ = self.parts("two", TENSORS[:2], TENSORS[2:])
        self.assertIn("one of 2 parts", self.refused("roofline", "--gpu", "rx9070", "--model", first.rename(self.dir / "m.gguf")))

    def test_inspect_gguf_says_what_it_read(self):
        first, _ = self.parts("two", TENSORS[:2], TENSORS[2:])
        self.assertIn("2 tensors, 9 metadata keys, no findings; part 1 of 2", self.cli("inspect-gguf", first)[1])
        out = self.cli("inspect-gguf", self.gguf("whole.gguf", SHAPE | HEADS))[1]
        self.assertIn("whole.gguf: 3 tensors, 7 metadata keys, no findings", out)
        self.assertNotIn("part", out)


class LayersWithTheirOwnHeads(Files):
    def stats(self, heads, kv_heads):
        return model_stats.model_stats(self.gguf("m.gguf", {**SHAPE, "llama.attention.head_count": heads,
                                                            "llama.attention.head_count_kv": kv_heads}))

    def test_the_sum_over_the_layers_counts(self):
        stats = self.stats((ARRAY, (U32, [8, 8, 4, 4])), (ARRAY, (U32, [2, 2, 1, 0])))
        self.assertEqual(stats["kv_bytes_per_token"], 2 * (2 + 2 + 1) * 64 * 2)
        self.assertEqual(model_stats.attention_flops(stats, 10), 4 * (8 + 8 + 4) * 64 * 10)

    def test_equal_layers_give_what_one_number_gives(self):
        one, each = self.stats((U32, 8), (U32, 2)), self.stats((U32, 8), (ARRAY, (U32, [2] * 4)))
        self.assertEqual(one["kv_bytes_per_token"], each["kv_bytes_per_token"])
        self.assertEqual(model_stats.attention_flops(one, 10), model_stats.attention_flops(each, 10))

    def test_a_list_of_another_length_falls_back_to_the_largest_layer(self):
        self.assertEqual(self.stats((U32, 8), (ARRAY, (U32, [2, 1])))["kv_bytes_per_token"], 2 * 4 * 2 * 64 * 2)


class RooflineSaysWhatItLeftOut(Files):
    def test_no_kv_cache_is_said_in_the_text_the_receipt_and_xray(self):
        model = self.gguf("m.gguf", {"general.architecture": (STR, "llama"), "llama.block_count": (U32, 4)})
        receipt = self.dir / "r.json"
        code, out, _ = self.cli("roofline", "--gpu", "rx9070", "--model", model, "--emit", receipt)
        self.assertEqual(code, 0)
        self.assertIn("unmodeled: KV cache: the header gives no heads or head size", out)
        self.assertIn("KV cache", json.loads(receipt.read_text())["model"]["unmodeled"][0])
        self.assertIn("KV cache", " ".join(xray.ingest([receipt])["flags"]))

    def test_the_text_has_every_assumption_of_the_receipt(self):
        model = self.gguf("m.gguf", SHAPE | HEADS | {"llama.context_length": (U32, 4096)})
        run = ("roofline", "--gpu", "rx9070", "--model", model)
        assumed = json.loads(self.cli(*run, "--json")[1])["model"]["assumptions"]
        self.assertEqual([line.removeprefix("assumption: ") for line in self.cli(*run)[1].splitlines()
                          if line.startswith("assumption: ")], assumed)
        self.assertIn("context 8,192 is more than the 4,096 tokens that the model file names", assumed)
        self.assertNotIn("4,096", self.cli(*run, "--context", 4096)[1])

    def test_a_broken_safetensors_file_is_an_error_and_no_traceback(self):
        self.write("cut/model.safetensors", b"\x10\0\0\0\0\0\0\0{\"a\":1")
        self.assertIn("bad safetensors header", self.refused("roofline", "--gpu", "rx9070", "--model", self.dir / "cut"))

    def test_a_folder_with_a_gguf_file_names_the_file(self):
        self.gguf("folder/m.gguf", SHAPE | HEADS)
        self.assertIn("folder/m.gguf", self.refused("roofline", "--gpu", "rx9070", "--model", self.dir / "folder"))

    def test_an_option_that_would_do_nothing_is_refused(self):
        self.assertIn("--list takes only --json", self.refused("roofline", "--list", "--model", "m.gguf"))
        self.assertIn("--list takes only --json", self.refused("roofline", "--list", "--context", 5))
        work = ("roofline", "--gpu", "rx9070", "--flops", 1e9, "--bytes", 1e9)
        self.assertIn("--context only applies to --model", self.refused(*work, "--context", 5))
        self.assertEqual(self.cli(*work, "--context", 8192)[0], 0)  # a form can send the default


class Cost(Files):
    def diff(self, before, after):
        paths = [self.write(name, {"devices": rows}) for name, rows in (("a.json", before), ("b.json", after))]
        return tco_diff.diff(*map(tco_diff.load_receipt, paths))

    def test_a_rate_that_is_no_number_is_refused(self):
        for rate in ("nan", "inf", "0", "-5"):
            self.assertIn("--tok-s", self.refused("tco", f"--tok-s={rate}", "--device", "rx_9070", "--json"))

    def test_a_word_in_place_of_a_number_is_named_as_such(self):
        for argv, kind in ((("tco", "--tok-s", "x", "--device", "rx_9070"), "float"), (("agx-stats", "a.log", "--expect", "x"), "int")):
            self.assertIn(f"invalid {kind} value: 'x'", self.refused(*argv))

    def test_a_rate_below_zero_is_no_measurement(self):
        def row(rate):
            return [{"device": "RX 9070", "price_usd": 550, "decode_tok_s": rate, "watts": -3}]
        report = self.diff(row(-5), row(-10))
        self.assertEqual((report["rows"][0]["status"], report["compared"], report["ok"]), ("unmeasured", 0, False))
        self.assertIsNone(self.diff(row(5), row(5))["rows"][0]["baseline"]["j_per_token"])
        self.assertEqual(self.diff(row(5), row(0))["worst_regression_pct"], -100)  # zero is a measurement

    def test_the_table_shows_a_small_change_and_keeps_its_columns(self):
        rows = [[{"device": "a|b", "price_usd": 550, "decode_tok_s": rate}] for rate in (100, 99.99)]
        table = tco_diff.markdown(self.diff(*rows))
        self.assertIn("worst regression: -0.01%", table)
        self.assertNotIn("-0.0%", table)
        (line,) = (line for line in table.splitlines() if "REGRESSED" in line)
        self.assertEqual(line.replace("\\|", "").count("|"), 11)


class ShaderLogs(Files):
    def diff(self, before, after):
        return xray.diff(*(xray.ingest([self.write(name, text)]) for name, text in (("a.log", before), ("b.log", after))))

    def test_a_shader_with_another_instruction_count_is_the_same_shader(self):
        for name in ("", "-- conv: "):
            report = self.diff(name + AGX.format(100, 60, 0), name + AGX.format(111, 66, 0))
            self.assertEqual({k: report["counts"][k] for k in ("matched", "changed", "new", "removed")},
                             {"matched": 1, "changed": 1, "new": 0, "removed": 0})
            self.assertEqual([(d["before"], d["after"]) for d in report["deltas"]], [(60, 66)])

    def test_shaders_that_share_a_name_are_not_added_up(self):
        two = AGX.format(100, 60, 0) + AGX.format(200, 80, 0)
        self.assertEqual(self.diff(two, AGX.format(111, 66, 0))["counts"]["matched"], 0)
        # one shader of that name in each of two files
        sides = [xray.ingest([self.write(f"{n}{i}.log", AGX.format(instrs, regs, 0)) for i, (instrs, regs) in enumerate(rows)])
                 for n, rows in (("a", ((100, 60), (200, 80))), ("b", ((100, 60), (222, 90))))]
        report = xray.diff(*sides)
        self.assertEqual((report["counts"]["matched"], report["deltas"]), (1, []))

    def test_a_named_shader_keeps_its_name(self):
        log = self.write("a.log", "-- conv: " + AGX.format(100, 60, 2) + "-- conv: " + AGX.format(90, 50, 0) + AGX.format(80, 40, 0))
        report = agx_mesh.shader_stats(log)
        self.assertEqual([s["shader"] for s in report["shaders"]], ["conv", "conv 2", "CS 3"])
        self.assertIn("conv: 2 spills", report["findings"][0]["detail"])
        self.assertIn("--expect", self.refused("agx-stats", log, "--expect", -1))


class Slabs(unittest.TestCase):
    def findings(self, setting, shape="32768x51200x4"):
        return exl3_kernels.slab_bench({"slab_mb": setting, "rows": [
            {"shape": shape, "bit_diffs": 0, "samples_us": {"A": [1500.0], "B": [1400.0]}}]})["findings"]

    def test_a_switch_that_is_off_is_not_a_shape_that_is_too_small(self):
        for setting in (None, "0", "600MB"):
            off = f"slab_mb is {json.dumps(setting)}, which leaves K-slabs off, so nothing was compared"
            self.assertEqual(self.findings(setting), [off])
        for setting in ("auto", "600", 600):
            self.assertIn("no shape is large enough", self.findings(setting, "4096x1024x4")[0])
            self.assertEqual(self.findings(setting), ["no control shape, so the noise of this run is not known"])

    def test_the_parity_test_covers_both_benches(self):
        self.assertLessEqual({"exl3-kslab-bench", "sandwich-norm-bench"}, {r["kind"] for r in app_tools.receipts("")})


if __name__ == "__main__":
    unittest.main()
