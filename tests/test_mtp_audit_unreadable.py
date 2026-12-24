"""mtp-audit on files and servers that cannot be judged (Workbook #338): the reason and exit 2. A traceback ends with exit 1,
which means a finding, so a gate would report a head as dropped or stale. No test opens a connection."""
import http.client
import json
import struct
from unittest import mock

import test_mtp_audit as tma

from coreglass import mtp_audit

KEY = "glm4moe.nextn_predict_layers"
BLOCKS, HEAD = tma.GgufTest.BLOCKS, tma.GgufTest.HEAD


def declaring(kind, raw, tensors):
    """A GGUF file whose layer count has another metadata type than a whole number."""
    whole = tma.gguf(tensors, {KEY: 1})
    count = KEY.encode() + struct.pack("<II", 4, 1)
    assert whole.count(count) == 1
    return whole.replace(count, KEY.encode() + struct.pack("<I", kind) + raw)


class Unreadable(tma.Case):
    run_cli = tma.CliTest.run_cli

    def refused(self, reason, *argv):
        code, out = self.run_cli(*argv)
        self.assertEqual(code, 2, out)
        self.assertIn(f"coreglass mtp-audit: error: {reason}", out)

    def test_a_layer_count_that_is_no_whole_number(self):
        for name, kind, raw in (("text", 8, struct.pack("<Q", 1) + b"1"), ("true", 7, b"\x01"), ("float", 6, struct.pack("<f", 1)),
                                ("negative", 5, struct.pack("<i", -1)), ("list", 9, struct.pack("<IQI", 4, 1, 1))):
            for tensors in (BLOCKS, BLOCKS + HEAD):
                with self.subTest(name, tensors=len(tensors)):
                    path = self.root / "m.gguf"
                    path.write_bytes(declaring(kind, raw, tensors))
                    self.refused(f"{path}: {KEY} must be a whole number", path)

    def test_an_index_that_names_no_files(self):
        for shard in (5, None, ["model.safetensors"]):
            with self.subTest(shard=shard):
                self.refused(f"{self.root / 'm' / mtp_audit.INDEX}: no \"weight_map\"",
                             self.model("m", {"num_hidden_layers": 2}, tma.TRUNK, index={"lm_head.weight": shard}))

    def test_a_file_in_no_parts(self):
        path = self.root / "m-00001-of-00000.gguf"
        path.write_bytes(tma.gguf(BLOCKS + HEAD, {KEY: 1}))
        self.assertEqual(self.run_cli(path)[0], 0)

    def test_an_address_that_is_none(self):
        self.refused("x.gguf: InvalidURL", "--url", "http://host.invalid:port/x.gguf")
        self.refused("a b.gguf: InvalidURL", "--url", "http://host.invalid/a b.gguf")

    def test_a_server_that_does_not_speak_http(self):
        for fault in (http.client.BadStatusLine("SSH-2.0"), http.client.RemoteDisconnected("no answer"), http.client.IncompleteRead(b"")):
            with self.subTest(type(fault).__name__), mock.patch.object(mtp_audit.urllib.request, "urlopen", side_effect=fault):
                self.refused(f"x.gguf: {type(fault).__name__}", "--url", "https://host.invalid/x.gguf")


class ParentOfAnotherFormat(tma.Case):
    run_cli = tma.CliTest.run_cli

    def test_block_is_that_of_the_gguf_file_and_not_of_its_safetensors_original(self):
        """The usual case: a GGUF export whose head tensors have plain names, and the published model it was made from."""
        original = self.model("original", {"num_hidden_layers": 2, "num_mtp_layers": 1}, tma.TRUNK + ["mtp.fc.weight"])
        export = self.root / "export.gguf"
        export.write_bytes(tma.gguf([*BLOCKS, "blk.2.attn_q.weight"], {"glm4moe.block_count": 3}))
        code, out = self.run_cli(export, "--parent", original, "--block", 2, "--json")
        report = json.loads(out)
        self.assertEqual((code, report["model"]["mtp_blocks"], report["parent"]["mtp_tensors"]), (0, ["2"], 1))
        self.assertEqual(self.run_cli(export, "--parent", original, "--json")[0], 1)  # without it the head is not seen

    def test_a_gguf_original_is_read_with_the_same_block(self):
        for name in ("export.gguf", "original.gguf"):
            (self.root / name).write_bytes(tma.gguf([*BLOCKS, "blk.2.attn_q.weight"], {"glm4moe.block_count": 3}))
        code, out = self.run_cli(self.root / "export.gguf", "--parent", self.root / "original.gguf", "--block", 2, "--json")
        self.assertEqual((code, json.loads(out)["parent"]["mtp_blocks"]), (0, ["2"]))
