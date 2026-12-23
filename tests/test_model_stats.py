import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import model_stats, roofline


def _gguf_string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_scalar(kind, value):
    spec = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
            6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}[kind]
    return struct.pack(spec, value)


def make_gguf(metadata, tensors):
    """Minimal GGUF v3 blob: magic, version, counts, KVs, tensor infos."""
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, (kind, value) in metadata.items():
        out += _gguf_string(key) + struct.pack("<I", kind)
        if kind == 8:
            out += _gguf_string(value)
        elif kind == 9:
            elem, items = value
            out += struct.pack("<IQ", elem, len(items))
            for item in items:
                out += _gguf_scalar(elem, item)
        else:
            out += _gguf_scalar(kind, value)
    for name, dims, type_id in tensors:
        out += _gguf_string(name)
        out += struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims)
        out += struct.pack("<IQ", type_id, 0)
    return out


QWEN_MD = {
    "general.architecture": (8, "qwen3moe"),
    "general.name": (8, "Unit-MoE"),
    "qwen3moe.block_count": (4, 4),
    "qwen3moe.embedding_length": (4, 256),
    "qwen3moe.attention.head_count": (4, 8),
    "qwen3moe.attention.head_count_kv": (4, 2),
    "qwen3moe.attention.key_length": (4, 32),
    "qwen3moe.expert_count": (4, 8),
    "qwen3moe.expert_used_count": (4, 2),
}


class GgufStats(unittest.TestCase):
    def write(self, tmp, blob):
        p = Path(tmp) / "m.gguf"
        p.write_bytes(blob)
        return p

    def test_dense_gguf_bytes_and_traffic(self):
        md = {
            "general.architecture": (8, "llama"),
            "llama.block_count": (4, 2),
            "llama.embedding_length": (4, 8),
            "llama.attention.head_count": (4, 2),
            "llama.attention.head_count_kv": (4, 1),
            "llama.attention.key_length": (4, 4),
        }
        tensors = [
            ("token_embd.weight", (16, 8), 0),      # 128 F32 elems = 512 B embed
            ("blk.0.attn_q.weight", (8, 8), 0),     # 64 elems = 256 B
            ("blk.1.attn_q.weight", (8, 8), 0),     # 64 elems = 256 B
            ("output.weight", (16, 8), 0),          # lm_head streams per token
        ]
        with TemporaryDirectory() as tmp:
            stats = model_stats.model_stats(self.write(tmp, make_gguf(md, tensors)))
        self.assertEqual(stats["schema"], "coreglass/model-stats/v1")
        self.assertEqual(stats["weight_bytes"], 512 + 256 + 256 + 512)
        self.assertEqual(stats["format"], "gguf")
        self.assertEqual(stats["dims"]["layers"], 2)
        # vocab unknown -> embed row share is 0: traffic = body + lm_head
        self.assertEqual(stats["per_token_bytes"], 256 + 256 + 512)
        # KV: 2 * layers(2) * kv_heads(1) * head_dim(4) * 2 bytes
        self.assertEqual(stats["kv_bytes_per_token"], 2 * 2 * 1 * 4 * 2)

    def test_moe_gguf_uses_active_expert_share(self):
        tensors = [
            ("blk.0.ffn_gate.weight", (64, 8), 1),          # 512 F16 = 1024 B body
            ("blk.0.ffn_gate_exps.weight", (8, 8, 8), 1),   # 512 F16 = 1024 B expert
            ("blk.0.ffn_down_exps.weight", (8, 8, 8), 1),   # 1024 B expert
        ]
        with TemporaryDirectory() as tmp:
            stats = model_stats.model_stats(self.write(tmp, make_gguf(QWEN_MD, tensors)))
        # experts_used/experts = 2/8 -> only a quarter of expert bytes stream per token
        self.assertEqual(stats["per_token_bytes"], 1024 + 2048 // 4)
        self.assertEqual(stats["assumptions"], ["kv_bytes_per_token assumes an F16 KV cache"])

    def test_unknown_type_and_garbage_refuse(self):
        with TemporaryDirectory() as tmp:
            stats = model_stats.model_stats(
                self.write(tmp, make_gguf({"general.architecture": (8, "x")},
                                          [("w", (4, 4), 77)])))
            self.assertEqual(stats["weight_bytes"], 0)
            self.assertEqual(len(stats["unmodeled"]), 1)
            self.assertIn("77", stats["unmodeled"][0])
            bad = self.write(tmp, b"not a gguf")
            with self.assertRaises(model_stats.StatsError):
                model_stats.model_stats(bad)

    def test_kv_array_head_count(self):
        md = dict(QWEN_MD)
        md["qwen3moe.attention.head_count_kv"] = (9, (4, [2, 2, 4, 4]))
        with TemporaryDirectory() as tmp:
            stats = model_stats.model_stats(
                self.write(tmp, make_gguf(md, [("w", (4,), 0)])))
        self.assertEqual(stats["dims"]["kv_heads"], 4)


    def test_oversized_metadata_array_refuses(self):
        blob = (b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
                + _gguf_string("big.list") + struct.pack("<I", 9)
                + struct.pack("<IQ", 4, (1 << 20) + 1))
        with TemporaryDirectory() as tmp:
            with self.assertRaises(model_stats.StatsError):
                model_stats.model_stats(self.write(tmp, blob))

    def test_truncated_header_refuses_cleanly(self):
        blob = b"GGUF" + struct.pack("<IQQ", 3, 5, 5) + _gguf_string("k")
        with TemporaryDirectory() as tmp:
            with self.assertRaises(model_stats.StatsError):
                model_stats.model_stats(self.write(tmp, blob))

    def test_corrupt_metadata_refuses_cleanly(self):
        head = b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
        for label, body in (("u64 string length", struct.pack("<Q", 2**64 - 1)),
                            ("nested arrays", _gguf_string("k") + struct.pack("<I", 9)
                             + struct.pack("<IQ", 9, 1) * 5000)):
            with self.subTest(label), TemporaryDirectory() as tmp:
                with self.assertRaises(model_stats.StatsError):
                    model_stats.model_stats(self.write(tmp, head + body))

    def test_ternary_and_nvfp4_ids_follow_ggml_h(self):
        # ggml.h: TQ1_0=34, TQ2_0=35, NVFP4=40; 32 and 33 were removed Q4_0 repacks
        for type_id, size in ((34, 4 * 54), (35, 4 * 66), (40, 16 * 36)):
            with self.subTest(type_id=type_id), TemporaryDirectory() as tmp:
                stats = model_stats.model_stats(self.write(tmp, make_gguf({}, [("w", (256, 4), type_id)])))
                self.assertEqual((stats["weight_bytes"], stats["unmodeled"]), (size, []))
        for type_id in (32, 33):
            with self.subTest(type_id=type_id), TemporaryDirectory() as tmp:
                stats = model_stats.model_stats(self.write(tmp, make_gguf({}, [("w", (256, 4), type_id)])))
                self.assertEqual((stats["weight_bytes"], len(stats["unmodeled"])), (0, 1))

    def test_kv_head_dim_defaults_to_embedding_over_heads(self):
        md = {k: v for k, v in QWEN_MD.items() if not k.endswith("key_length")}
        with TemporaryDirectory() as tmp:
            stats = model_stats.model_stats(self.write(tmp, make_gguf(md, [("w", (4,), 0)])))
        # K and V * 4 layers * 2 KV heads * (256 / 8) per head * 2 bytes
        self.assertEqual(stats["kv_bytes_per_token"], 2 * 4 * 2 * 32 * 2)

    def test_vocab_from_embedding_table(self):
        md = {"general.architecture": (8, "llama"),
              "llama.embedding_length": (4, 8),
              "llama.block_count": (4, 1),
              "llama.attention.head_count": (4, 1),
              "llama.attention.head_count_kv": (4, 1),
              "llama.attention.key_length": (4, 4)}
        tensors = [
            ("token_embd.weight", (8, 16), 0),   # embd=8 matches metadata -> vocab=16
            ("blk.0.attn_q.weight", (8, 8), 0),
            ("output.weight", (8, 16), 0),
        ]
        with TemporaryDirectory() as tmp:
            stats = model_stats.model_stats(self.write(tmp, make_gguf(md, tensors)))
        self.assertEqual(stats["dims"]["vocab"], 16)
        # embed row = 512/16 = 32 B/token on top of body + lm_head
        self.assertEqual(stats["per_token_bytes"], 256 + 512 + 32)


class SafetensorsStats(unittest.TestCase):
    def make_model(self, tmp):
        root = Path(tmp)
        tensors = {
            "model.embed_tokens.weight": {"dtype": "F16", "shape": [16, 8],
                                          "data_offsets": [0, 256]},
            "model.layers.0.mlp.experts.0.gate.weight": {"dtype": "F16", "shape": [8, 8],
                                                         "data_offsets": [256, 384]},
            "lm_head.weight": {"dtype": "F16", "shape": [16, 8],
                               "data_offsets": [384, 640]},
        }
        header = json.dumps(tensors).encode()
        (root / "model.safetensors").write_bytes(
            struct.pack("<Q", len(header)) + header + b"\0" * 640)
        (root / "config.json").write_text(json.dumps({
            "model_type": "qwen3_moe", "hidden_size": 8,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "num_experts": 4,
            "num_experts_per_tok": 1, "vocab_size": 16}))
        return root

    def test_safetensors_dir(self):
        with TemporaryDirectory() as tmp:
            stats = model_stats.model_stats(self.make_model(tmp))
        self.assertEqual(stats["format"], "safetensors")
        self.assertEqual(stats["weight_bytes"], 256 + 128 + 256)
        # body = lm_head 256; expert = 128 x used/experts 1/4 = 32; embed row = 256/16 = 16
        self.assertEqual(stats["per_token_bytes"], 256 + 32 + 16)
        self.assertEqual(stats["dims"]["head_dim"], 2)  # hidden/heads
        # KV: 2 * layers(4) * kv(2) * head_dim(2) * 2
        self.assertEqual(stats["kv_bytes_per_token"], 64)

    def test_lone_safetensors_file(self):
        with TemporaryDirectory() as tmp:
            root = self.make_model(tmp)
            stats = model_stats.model_stats(root / "model.safetensors")
        self.assertEqual(stats["format"], "safetensors")

    def test_empty_dir_refuses(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(model_stats.StatsError):
                model_stats.model_stats(Path(tmp))


class ModelBounds(unittest.TestCase):
    profile = {"name": "Test GPU", "F": 2e12, "BW": 100e9}

    def stats(self, **kw):
        base = {"schema": "coreglass/model-stats/v1", "file": "m.gguf",
                "format": "gguf", "model": "Unit", "tensor_count": 3,
                "elements": 200, "weight_bytes": int(50e9),
                "per_token_bytes": int(25e9), "per_token_params": int(150e6),
                "kv_bytes_per_token": 1024, "dims": {}, "assumptions": [], "unmodeled": []}
        base.update(kw)
        return base

    def test_decode_and_prefill_ceilings(self):
        r = roofline.model_bounds(self.profile, self.stats(), context=1024)
        self.assertEqual(r["schema"], "coreglass/model-roofline/v1")
        self.assertEqual(r["decode"]["bound"], "memory")
        decode_bytes = int(25e9) + 1024 * 1024
        self.assertEqual(r["decode"]["bytes"], decode_bytes)
        self.assertAlmostEqual(r["decode"]["tps_ceiling"], 100e9 / decode_bytes)
        self.assertEqual(r["prefill"]["bound"], "memory")
        self.assertAlmostEqual(r["prefill"]["tps_ceiling"],
                               1024 * 100e9 / (25e9 + 1024 * 1024))
        self.assertEqual(r["kv_bytes_at"]["1024"], 1024 * 1024)
        self.assertNotIn("8192", r["kv_bytes_at"])
        self.assertTrue(any("O(context²)" in a for a in r["model"]["assumptions"]))

    def test_model_roofline_rejects_stages(self):
        import subprocess
        import sys
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.gguf"
            p.write_bytes(b"GGUF" + b"\0" * 20)
            proc = subprocess.run(
                [sys.executable, "-m", "coreglass", "roofline", "--model", str(p),
                 "--gpu", "m2", "--stages", "4"],
                capture_output=True, text=True, check=False,
            )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--stages", proc.stderr or proc.stdout)

    def test_compute_bound_decode(self):
        stats = self.stats(per_token_bytes=1000, per_token_params=int(10e9))
        r = roofline.model_bounds(self.profile, stats)
        self.assertEqual(r["decode"]["bound"], "compute")

    def test_refusals(self):
        for bad in (None, {}, dict(self.stats(), schema="other")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    roofline.model_bounds(self.profile, bad)
        with self.assertRaises(ValueError):
            roofline.model_bounds(dict(self.profile, BW=0), self.stats())
        with self.assertRaises(ValueError):
            roofline.model_bounds(self.profile, self.stats(), context=0)


if __name__ == "__main__":
    unittest.main()
