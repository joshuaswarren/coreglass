"""mtp-audit: a multi-token-prediction head that an export dropped (Workbook #333)."""

import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import mtp_audit

TRUNK = ["model.embed_tokens.weight", "model.layers.0.mlp.gate.weight", "model.layers.1.mlp.gate.weight", "lm_head.weight"]
# The naming styles of published checkpoints: (config, the head's tensors).
STYLES = {
    "DeepSeek-V3, GLM-4.5": ({"num_hidden_layers": 2, "num_nextn_predict_layers": 1},
                             ["model.layers.2.eh_proj.weight", "model.layers.2.mlp.experts.7.up_proj.weight"]),
    "Qwen3.5": ({"text_config": {"num_hidden_layers": 2, "mtp_num_hidden_layers": 1}},
                ["mtp.fc.weight", "mtp.layers.0.mlp.gate.weight", "mtp.norm.weight"]),
    "GLM-5.3": ({"text_config": {"num_hidden_layers": 2, "num_nextn_predict_layers": 1}, "vision_config": {"num_hidden_layers": 1}},
                ["model.language_model.layers.2.enorm.weight"]),
    "mtp_layers": ({"num_hidden_layers": 2, "num_mtp_layers": 1}, ["model.mtp_layers.0.self_attn.q_proj.weight"]),
}


def write_shard(path, names, size=4):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {name: {"dtype": "BF16", "shape": [size // 2], "data_offsets": [i * size, (i + 1) * size]}
              for i, name in enumerate(names)}
    raw = json.dumps({"__metadata__": {"format": "pt"}, **header}).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(size * len(names)))


def gguf(tensors, metadata):
    """A GGUF v3 header with u32 metadata and BF16 tensors of 8 elements."""
    def string(text):
        return struct.pack("<Q", len(text)) + text.encode()
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, value in metadata.items():
        out += string(key) + struct.pack("<II", 4, value)
    for name in tensors:
        out += string(name) + struct.pack("<IQIQ", 1, 8, 30, 0)
    return out


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def model(self, name, config, tensors, index=None, shard="model.safetensors"):
        folder = self.root / name
        write_shard(folder / shard, tensors)
        (folder / "config.json").write_text(json.dumps(config))
        if index is not None:
            (folder / mtp_audit.INDEX).write_text(json.dumps({"weight_map": index}))
        return folder

    def kinds(self, *paths):
        return [f["kind"] for f in mtp_audit.inspect(*paths)["findings"]]


class SafetensorsTest(Case):
    def test_every_naming_style_is_found_and_missed(self):
        for style, (config, head) in STYLES.items():
            with self.subTest(style):
                whole = self.model(f"{style}-whole", config, TRUNK + head)
                report = mtp_audit.inspect(whole)
                self.assertTrue(report["ok"], report["findings"])
                self.assertEqual((report["model"]["mtp_tensors"], report["model"]["mtp_layers"]), (len(head), 1))
                self.assertEqual(report["model"]["mtp_bytes"], 4 * len(head))
                stripped = self.model(f"{style}-stripped", config, TRUNK)
                self.assertEqual(self.kinds(stripped), ["dropped"])
                self.assertEqual(self.kinds(stripped, whole), ["dropped"])

    def test_an_export_that_also_edits_the_config_needs_the_parent(self):
        config, head = STYLES["DeepSeek-V3, GLM-4.5"]
        parent = self.model("parent", config, TRUNK + head)
        for declared in (0, None):
            edited = self.model(f"edited-{declared}", {**config, "num_nextn_predict_layers": declared}, TRUNK)
            alone = mtp_audit.inspect(edited)
            self.assertTrue(alone["ok"])
            self.assertIn("--parent", alone["notes"][0])
            self.assertEqual(self.kinds(edited, parent), ["dropped-from-parent"])

    def test_size_against_the_parent_with_and_without_the_head(self):
        config, head = STYLES["DeepSeek-V3, GLM-4.5"]
        report = mtp_audit.inspect(self.model("export", config, TRUNK[:3]), self.model("parent", config, TRUNK + head))
        self.assertAlmostEqual(report["size"]["ratio"], 3 / 6)
        self.assertAlmostEqual(report["size"]["ratio_without_mtp"], 3 / 4)
        self.assertIn("50.0%, and 75.0% with MTP left out", mtp_audit.describe(report))

    def test_partial(self):
        config = {"num_hidden_layers": 2, "num_nextn_predict_layers": 3}
        two = self.model("two", config, [*TRUNK, "model.layers.2.enorm.weight", "model.layers.3.enorm.weight"])
        self.assertEqual(self.kinds(two), ["partial"])
        three = self.model("three", config, [*TRUNK, *(f"model.layers.{i}.enorm.weight" for i in (2, 3, 4))])
        self.assertEqual(self.kinds(three), [])
        self.assertEqual(self.kinds(two, three), ["partial"])
        edited = self.model("edited", {**config, "num_nextn_predict_layers": 2},
                            [*TRUNK, "model.layers.2.enorm.weight", "model.layers.3.enorm.weight"])
        self.assertEqual(self.kinds(edited), [])
        self.assertEqual(self.kinds(edited, three), ["partial"])

    def test_a_head_that_the_config_denies_or_does_not_mention(self):
        head = STYLES["Qwen3.5"][1]
        self.assertEqual(self.kinds(self.model("zero", {"num_hidden_layers": 2, "mtp_num_hidden_layers": 0}, TRUNK + head)),
                         ["undeclared"])
        silent = mtp_audit.inspect(self.model("silent", {"num_hidden_layers": 2}, TRUNK + head))  # as Qwen3-Next
        self.assertTrue(silent["ok"])
        self.assertIn("does not mention", silent["notes"][0])
        other = mtp_audit.inspect(self.model("other", {"num_hidden_layers": 2, "mtp_config": {"depth": 1}}, TRUNK + head))
        self.assertEqual((other["ok"], other["notes"]), (True, []))

    def test_a_deep_vision_tower_is_not_a_head(self):
        config = {"text_config": {"num_hidden_layers": 2}, "vision_config": {"num_hidden_layers": 30}}
        folder = self.model("vision", config, [*TRUNK, "model.visual.layers.27.mlp.weight", "vision_tower.layers.9.weight"])
        self.assertEqual(mtp_audit.inspect(folder)["model"]["mtp_tensors"], 0)
        # The vision tower's own layer count says nothing about the text model.
        unknown = self.model("unknown", {"vision_config": {"num_hidden_layers": 1}}, TRUNK)
        self.assertEqual(mtp_audit.inspect(unknown)["model"]["mtp_tensors"], 0)

    def test_a_model_without_a_head_and_its_parent(self):
        plain = self.model("plain", {"num_hidden_layers": 2}, TRUNK)
        self.assertEqual(self.kinds(plain, plain), [])

    def test_shards_that_are_not_here_prove_nothing(self):
        config, head = STYLES["Qwen3.5"]
        index = {**{name: "model.safetensors" for name in TRUNK}, **{name: "sub/head.safetensors" for name in head}}
        folder = self.model("partial-download", config, TRUNK, index)
        with self.assertRaisesRegex(ValueError, "sub/head.safetensors.*would prove nothing"):
            mtp_audit.inspect(folder)
        write_shard(folder / "sub/head.safetensors", head)
        self.assertEqual(self.kinds(folder), [])

    def test_an_index_that_still_lists_the_head(self):
        config, head = STYLES["Qwen3.5"]
        folder = self.model("stale-index", config, TRUNK, {name: "model.safetensors" for name in TRUNK + head})
        self.assertIn("still lists 3 of its tensors", mtp_audit.inspect(folder)["findings"][0]["detail"])

    def test_a_head_in_a_file_of_its_own(self):
        folder = self.model("own-file", {"num_hidden_layers": 2, "num_mtp_layers": 1}, TRUNK)
        write_shard(folder / "mtp.safetensors", ["fc.weight"])
        self.assertEqual(self.kinds(folder), [])

    def test_bad_input_is_refused(self):
        config, _ = STYLES["Qwen3.5"]
        folder = self.model("bad", {"num_mtp_layers": "one"}, TRUNK)
        cases = [(folder, "whole number"), (self.root / "nowhere", "no such file")]
        for name, files, message in (("empty", {"config.json": json.dumps(config)}, "no .safetensors"),
                                     ("no-config", {"model.safetensors": ""}, "no config.json"),
                                     ("list", {"config.json": "[]"}, "JSON object"),
                                     ("index", {"config.json": "{}", mtp_audit.INDEX: "{}"}, "weight_map"),
                                     ("torn", {"config.json": "{}", "model.safetensors": "abc"}, "8-byte header")):
            (self.root / name).mkdir()
            for file, text in files.items():
                (self.root / name / file).write_text(text)
            cases.append((self.root / name, message))
        for path, message in cases:
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                mtp_audit.inspect(path)


class GgufTest(Case):
    BLOCKS = ["token_embd.weight", "blk.0.attn_q.weight", "blk.1.attn_q.weight"]
    HEAD = ["blk.2.nextn.eh_proj.weight", "blk.2.attn_q.weight"]

    def write(self, name, tensors, declared):
        path = self.root / name
        path.write_bytes(gguf(tensors, {"glm4moe.block_count": 3, "glm4moe.nextn_predict_layers": declared}))
        return path

    def test_present_and_dropped(self):
        whole = self.write("whole.gguf", self.BLOCKS + self.HEAD, 1)
        report = mtp_audit.inspect(whole)
        self.assertTrue(report["ok"])
        # The attention of the head's block belongs to the head: 2 tensors of 8 BF16 values.
        self.assertEqual((report["model"]["mtp_tensors"], report["model"]["mtp_bytes"]), (2, 32))
        self.assertEqual(self.kinds(self.write("dropped.gguf", self.BLOCKS, 1)), ["dropped"])
        self.assertEqual(self.kinds(self.write("edited.gguf", self.BLOCKS, 0), whole), ["dropped-from-parent"])
        self.assertEqual(self.kinds(self.write("denied.gguf", self.BLOCKS + self.HEAD, 0)), ["undeclared"])

    def test_a_split_file_is_read_whole(self):
        first = self.write("m-00001-of-00002.gguf", self.BLOCKS, 1)
        with self.assertRaisesRegex(ValueError, "m-00002-of-00002.gguf is missing"):
            mtp_audit.inspect(first)
        second = self.root / "m-00002-of-00002.gguf"
        second.write_bytes(gguf(self.HEAD, {}))
        for path in (first, second):
            self.assertEqual(self.kinds(path), [])

    def test_a_file_that_is_no_gguf(self):
        path = self.root / "x.gguf"
        path.write_bytes(b"nope" * 10)
        with self.assertRaisesRegex(ValueError, "not a GGUF"):
            mtp_audit.inspect(path)

    def test_a_tensor_of_unknown_type_leaves_the_size_open(self):
        whole = self.write("whole.gguf", self.BLOCKS + self.HEAD, 1)
        odd = self.root / "odd.gguf"
        odd.write_bytes(whole.read_bytes().replace(struct.pack("<IQIQ", 1, 8, 30, 0), struct.pack("<IQIQ", 1, 8, 250, 0), 1))
        report = mtp_audit.inspect(odd, whole)
        self.assertIsNone(report["size"])
        self.assertIn("1 tensors of unknown size", mtp_audit.describe(report))


class CliTest(Case):
    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), self.assertRaises(SystemExit) as stop:
            cli.main(["mtp-audit", *map(str, argv)])
        return stop.exception.code, out.getvalue()

    def test_exit_codes(self):
        config, head = STYLES["Qwen3.5"]
        whole, stripped = self.model("whole", config, TRUNK + head), self.model("stripped", config, TRUNK)
        code, out = self.run_cli(stripped)
        self.assertEqual(code, 1)
        self.assertIn("dropped: the config declares an MTP head (text_config.mtp_num_hidden_layers=1)", out)
        code, out = self.run_cli(whole, "--parent", whole, "--json")
        self.assertEqual((code, json.loads(out)["schema"]), (0, "coreglass/mtp-audit/v1"))
        self.assertEqual(self.run_cli(self.root / "nowhere")[0], 2)


if __name__ == "__main__":
    unittest.main()
