import io
import json
import struct
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from coreglass import airgap, tensor_xray
from coreglass.__main__ import main


def safetensors(values, name="layer"):
    raw = struct.pack(f"<{len(values)}f", *values)
    header = json.dumps({"__metadata__": {"format": "pt"}, name: {
        "dtype": "F32", "shape": [len(values)], "data_offsets": [0, len(raw)]}}).encode()
    data = struct.pack("<Q", len(header)) + header
    return data + raw, len(data)


def gguf(name, code, *, type_id=8, token_count=4):
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 2)
    header += string("general.name") + struct.pack("<I", 8) + string(name)
    tokens = ("a", "abcde", "", "a really long token") * (token_count // 4)
    header += string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens))
    header += b"".join(map(string, tokens))
    if type_id == 12:
        # Two Q4_K blocks, all sub-block scales 2 and minima 1; low nibble 3, high nibble 7.
        block = struct.pack("<ee", 0.5, 1) + bytes([2] * 4 + [1] * 4 + [18] * 4 + [0x73] * 128)
        dimension = 512
    else:
        block = struct.pack("<e", 0.5) + bytes([code]) * 32
        dimension = 64
    header += string("layer") + struct.pack("<IQIQ", 1, dimension, type_id, 0)
    start = len(header) + (-len(header) % 32)
    return header.ljust(start, b"\0") + block * 2, start


class _Response(io.BytesIO):
    def __init__(self, raw, status, headers, record):
        super().__init__(raw)
        self.status, self.headers, self.record = status, headers, record

    def read(self, size=-1):
        self.record(size)
        return super().read(size)


def mock_safetensors_range(artifact):
    def open_range(request, timeout):
        assert request.full_url == "https://huggingface.co/example/model/resolve/main/model.safetensors"
        start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        return _Response(artifact[start:end + 1], 206, {"Content-Range": f"bytes {start}-{end}/{len(artifact)}"},
                         lambda _size: None)
    return open_range


class TensorXrayTest(unittest.TestCase):
    def setUp(self):
        self.files = {}
        self.requests = []
        self.reads = []
        self.patch_env = patch.dict("os.environ", {airgap.ENV: "0"})
        self.patch_env.start()
        self.addCleanup(self.patch_env.stop)

    def _open(self, request, timeout):
        path = request.full_url.split("/resolve/", 1)[1]
        start, end = (int(i) for i in request.get_header("Range").removeprefix("bytes=").split("-"))
        artifact = self.files[path]
        self.assertTrue(0 <= start <= end < len(artifact))
        self.assertLess(end - start + 1, len(artifact))
        self.requests.append((path, start, end + 1))

        def record(amount):
            self.assertEqual(amount, end - start + 1)
            self.reads.append(amount)

        return _Response(artifact[start:end + 1], 206, {"Content-Range": f"bytes {start}-{end}/{len(artifact)}"}, record)

    def test_sharded_lora_prefix_diff_follows_each_index_without_reading_other_payloads(self):
        index = "adapters/adapter_model.safetensors.index.json"
        a, b = "proj.lora_A.weight", "proj.lora_B.weight"
        a_path, b_path = "part-a.safetensors", "part-b.safetensors"
        left = json.dumps({"weight_map": {a: a_path, b: b_path}}).encode()
        right = json.dumps({"weight_map": {a: b_path, b: a_path}}).encode()
        indexes = {f"main/{index}": left, f"new/{index}": right}
        ends = {}
        for rev, shards in (("main", {a_path: (a, 1), b_path: (b, 8)}),
                            ("new", {b_path: (a, 3), a_path: (b, 9)})):
            for shard, (name, value) in shards.items():
                path = f"{rev}/adapters/{shard}"
                self.files[path], ends[path] = safetensors([value] * 4, name)

        def open_artifact(request, timeout):
            path = request.full_url.split("/resolve/", 1)[1]
            if path in indexes:
                self.assertIsNone(request.get_header("Range"))
                return _Response(indexes[path], 200, {}, lambda size: self.assertGreaterEqual(size, len(indexes[path])))
            return self._open(request, timeout)

        out = io.StringIO()
        with patch.object(airgap, "open", open_artifact), self.assertRaises(SystemExit) as result, redirect_stdout(out):
            main(["tensor-xray", "a/b", index, "--against", "new", "--tensor", a, "--sample-values", "2", "--json"])
        self.assertEqual(result.exception.code, 0)
        report = json.loads(out.getvalue())
        self.assertEqual(report["header_diff"]["tensors_changed"], [])
        self.assertEqual(set(report["source"]["tensors"]), {a, b})
        self.assertEqual(report["source"]["sample"]["file"], f"adapters/{a_path}")
        self.assertEqual(report["against"]["sample"]["file"], f"adapters/{b_path}")
        self.assertEqual(report["sample_diff"]["rms"], 2)
        self.assertEqual(report["source"]["index_bytes"], len(left))
        self.assertEqual(report["source"]["bytes_fetched"], len(left) + sum(
            end - start for path, start, end in self.requests if path.startswith("main/")))
        samples = [(path, start, end) for path, start, end in self.requests if end > ends[path]]
        selected = [f"main/adapters/{a_path}", f"new/adapters/{b_path}"]
        self.assertEqual(samples, [(path, ends[path], ends[path] + 8) for path in selected])

    def test_index_to_gguf_diff_uses_common_sample_length(self):
        index = "model.safetensors.index.json"
        self.files["main/part.safetensors"], start = safetensors([2] * 64)
        self.files["new/model.gguf"], gguf_start = gguf("target", 8)

        def open_artifact(request, timeout):
            if request.full_url.endswith(index):
                return _Response(b'{"weight_map":{"layer":"part.safetensors"}}', 200, {}, lambda _size: None)
            return self._open(request, timeout)

        with patch.object(airgap, "open", open_artifact):
            report = tensor_xray.inspect("a/b", index, against="new", against_file="model.gguf",
                                         tensor="layer", sample_values=40)
        self.assertEqual(report["header_diff"]["tensors_changed"], ["layer"])
        self.assertEqual(report["sample_diff"]["compared_prefix_values"], 32)
        self.assertEqual(report["sample_diff"]["rms"], 2)
        self.assertEqual(self.requests[-2:], [
            ("main/part.safetensors", start, start + 128),
            ("new/model.gguf", gguf_start, gguf_start + 34),
        ])

    def test_index_rejects_a_shard_missing_the_mapped_tensor(self):
        index = "model.safetensors.index.json"
        self.files["main/part.safetensors"], header_end = safetensors([1, 2], "actual")

        def open_artifact(request, timeout):
            if request.full_url.endswith(index):
                return _Response(b'{"weight_map":{"missing":"part.safetensors"}}', 200, {}, lambda _size: None)
            return self._open(request, timeout)

        with patch.object(airgap, "open", open_artifact), self.assertRaisesRegex(ValueError, "missing.*part.safetensors"):
            tensor_xray.inspect("a/b", index)
        self.assertEqual(self.requests, [("main/part.safetensors", 0, 8), ("main/part.safetensors", 8, header_end)])

    def test_safetensors_header_and_cli_prefix_diff(self):
        path = "weights/model.safetensors"
        self.files[f"main/{path}"], base = safetensors([1, 2, 3, 4])
        self.files[f"changed/{path}"], new = safetensors([2, 4, 8, 16])
        out = io.StringIO()
        with patch.object(airgap, "open", self._open):
            report = tensor_xray.inspect("a/b", path)
            self.assertEqual(report["source"]["tensors"], {"layer": {"shape": [4], "dtype": "F32"}})
            self.assertEqual(self.requests, [(f"main/{path}", 0, 8), (f"main/{path}", 8, base)])
            self.requests.clear()
            with self.assertRaises(SystemExit) as result, redirect_stdout(out):
                main(["tensor-xray", "a/b", path, "--against", "changed", "--tensor", "layer",
                      "--sample-values", "2", "--json"])
        self.assertEqual(result.exception.code, 0)
        diff = json.loads(out.getvalue())
        self.assertEqual(diff["sample_diff"]["values"], 2)
        self.assertAlmostEqual(diff["sample_diff"]["rms"], 2.5 ** 0.5)
        self.assertEqual(self.requests, [(f"main/{path}", 0, 8), (f"main/{path}", 8, base),
                                         (f"changed/{path}", 0, 8), (f"changed/{path}", 8, new),
                                         (f"main/{path}", base, base + 8), (f"changed/{path}", new, new + 8)])

    def test_gguf_reads_no_payload_until_explicit_sample(self):
        self.files["main/model.gguf"], base = gguf("base", 4)
        self.files["new/model.gguf"], new = gguf("target", 8)
        ends = {"main/model.gguf": base, "new/model.gguf": new}
        with patch.object(airgap, "open", self._open):
            header = tensor_xray.inspect("a/b", "model.gguf", against="new")
            self.assertTrue(all(end <= ends[path] for path, _, end in self.requests))
            self.assertEqual(header["header_diff"]["metadata_changed"], ["general.name"])
            self.assertEqual(header["source"]["tensors"]["layer"]["dtype"], "Q8_0")
            self.requests.clear()
            sampled = tensor_xray.inspect("a/b", "model.gguf", against="new", tensor="layer", sample_values=40)
        self.assertEqual(sampled["source"]["sample"]["mean"], 2)
        self.assertEqual(sampled["against"]["sample"]["mean"], 4)
        self.assertEqual(sampled["sample_diff"]["rms"], 2)
        self.assertEqual(sampled["sample_diff"]["compared_prefix_values"], 32)
        samples = [(path, start, end) for path, start, end in self.requests if end > ends[path]]
        self.assertEqual(samples, [("main/model.gguf", base, base + 34), ("new/model.gguf", new, new + 34)])

    def test_large_gguf_string_array_is_batched_without_fetching_weights(self):
        self.files["main/model.gguf"], start = gguf("vocab", 0, token_count=8192)
        with patch.object(airgap, "open", self._open):
            tensor_xray.inspect("a/b", "model.gguf")
        self.assertLess(len(self.requests), 100)
        self.assertTrue(all(stop <= start for _, _, stop in self.requests))

    def test_gguf_q4_k_block_sample(self):
        self.files["main/model.gguf"], start = gguf("q4_k", 0, type_id=12)
        with patch.object(airgap, "open", self._open):
            report = tensor_xray.inspect("a/b", "model.gguf", tensor="layer")
        sample = report["source"]["sample"]
        self.assertEqual((sample["values"], sample["min"], sample["max"]), (256, 2, 6))
        self.assertAlmostEqual(sample["mean"], 4)
        self.assertEqual(self.requests[-1], ("main/model.gguf", start, start + 144))

    def test_rejects_full_or_mismatched_responses_without_reading(self):
        for status, content_range in ((200, ""), (206, "bytes 0-255/256"), (206, "bytes 1-8/256")):
            with self.subTest(status=status, content_range=content_range):
                response = _Response(bytes(256), status, {"Content-Range": content_range}, self.reads.append)
                with patch.object(airgap, "open", return_value=response), self.assertRaisesRegex(ValueError, "Content-Range"):
                    tensor_xray.inspect("a/b", "model.safetensors")
                self.assertTrue(response.closed)
        self.assertEqual(self.reads, [])

    def test_short_partial_response_stops_before_followup_requests(self):
        response = _Response(bytes(7), 206, {"Content-Range": "bytes 0-7/256"}, self.reads.append)
        with patch.object(airgap, "open", return_value=response) as request, self.assertRaisesRegex(ValueError, "short range"):
            tensor_xray.inspect("a/b", "model.safetensors")
        request.assert_called_once()
        self.assertEqual(self.reads, [8])

    def test_default_sample_still_leaves_weights_unread_in_a_tiny_artifact(self):
        self.files["main/model.safetensors"], start = safetensors([1, 2, 3, 4])
        with patch.object(airgap, "open", self._open):
            report = tensor_xray.inspect("a/b", "model.safetensors", tensor="layer")
        self.assertEqual(report["source"]["sample"]["values"], 3)
        self.assertEqual(self.requests[-1], ("main/model.safetensors", start, start + 12))

    def test_air_gap_refuses_before_request(self):
        with (
            patch.dict("os.environ", {airgap.ENV: "1"}),
            patch.object(airgap, "open") as mocked,
            self.assertRaises(airgap.AirGapBlocked),
        ):
            tensor_xray.inspect("a/b", "model.safetensors")
        mocked.assert_not_called()
