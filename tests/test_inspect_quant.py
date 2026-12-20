import json
import struct
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import inspect_quant, model_stats

sys.path.insert(0, str(Path(__file__).parent))
from test_model_stats import make_gguf


class InspectQuant(unittest.TestCase):
    def write(self, tmp, blob, name="m.gguf"):
        p = Path(tmp) / name
        p.write_bytes(blob)
        return p

    def test_clean_checkpoint(self):
        tensors = [("token_embd.weight", (64, 8), 8),     # Q8_0 embed: fine
                   ("blk.0.attn_q.weight", (32, 32), 12), # Q4_K attn: fine
                   ("output.weight", (64, 8), 8)]         # Q8_0 head: fine
        with TemporaryDirectory() as tmp:
            report = inspect_quant.inspect(self.write(tmp, make_gguf({}, tensors)))
        self.assertTrue(report["ok"])
        self.assertEqual(report["findings"], [])
        self.assertEqual(report["tensor_count"], 3)

    def test_crushed_bookends(self):
        tensors = [("token_embd.weight", (64, 8), 2),     # Q4_0 embed
                   ("blk.0.attn_q.weight", (32, 32), 12),
                   ("output.weight", (64, 8), 10)]        # Q2_K head
        with TemporaryDirectory() as tmp:
            report = inspect_quant.inspect(self.write(tmp, make_gguf({}, tensors)))
        self.assertFalse(report["ok"])
        rules = [f["rule"] for f in report["findings"]]
        self.assertEqual(rules.count("crushed-bookend"), 2)
        self.assertIn("Q4_0", report["findings"][0]["detail"])
        self.assertIn("Q2_K", report["findings"][1]["detail"])

    def test_iq4xs_attention_flag(self):
        tensors = [("token_embd.weight", (64, 8), 8),
                   ("blk.0.attn_v.weight", (32, 32), 23),   # IQ4_XS on attn_v
                   ("blk.0.ffn_gate.weight", (64, 64), 23), # IQ4_XS FFN: not attention
                   ("output.weight", (64, 8), 8)]
        with TemporaryDirectory() as tmp:
            report = inspect_quant.inspect(self.write(tmp, make_gguf({}, tensors)))
        iq = [f for f in report["findings"] if f["rule"] == "iq4xs-attention"]
        self.assertEqual(len(iq), 1)
        self.assertIn("attn_v", iq[0]["tensor"])

    def test_q8_0_lm_head_not_bf16_flag(self):
        tensors = [("token_embd.weight", (64, 8), 8),
                   ("blk.0.attn_q.weight", (32, 32), 12),
                   ("blk.0.ffn_gate.weight", (64, 64), 12),
                   ("output.weight", (64, 8), 8)]  # Q8_0 head: 8.5 eff bits, not F32/F16/BF16
        with TemporaryDirectory() as tmp:
            report = inspect_quant.inspect(self.write(tmp, make_gguf({}, tensors)))
        self.assertNotIn("bf16-lm-head", [f["rule"] for f in report["findings"]])

    def test_bf16_lm_head_on_quantized_body(self):
        # body tensors at Q4_K (sub-8-bit majority) + BF16 lm_head -> flag
        tensors = [("token_embd.weight", (64, 8), 30),     # BF16 embed: bookend rule is <8 only
                   ("blk.0.attn_q.weight", (32, 32), 12),
                   ("blk.0.ffn_gate.weight", (64, 64), 12),
                   ("output.weight", (64, 8), 30)]         # BF16 lm_head
        with TemporaryDirectory() as tmp:
            report = inspect_quant.inspect(self.write(tmp, make_gguf({}, tensors)))
        rules = [f["rule"] for f in report["findings"]]
        self.assertIn("bf16-lm-head", rules)
        self.assertEqual(report["quantized_share"], 0.5)

    def test_attn_output_not_mistagged_as_lm_head(self):
        tensors = [("token_embd.weight", (64, 8), 8),
                   ("blk.0.attn_output.weight", (32, 32), 2),  # Q4_0: attn, not bookend
                   ("output.weight", (64, 8), 8)]
        with TemporaryDirectory() as tmp:
            report = inspect_quant.inspect(self.write(tmp, make_gguf({}, tensors)))
        self.assertTrue(report["ok"], report["findings"])

    def test_safetensors_path(self):
        # every real safetensors dtype is >= 8 bits: bookend/IQ4-XS rules cannot fire;
        # the parse path and the quant-share gate still get exercised
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tensors = {
                "model.embed_tokens.weight": {"dtype": "I8", "shape": [16, 8],
                                              "data_offsets": [0, 128]},
                "model.layers.0.self_attn.q_proj.weight": {"dtype": "F16", "shape": [8, 8],
                                                           "data_offsets": [128, 256]},
                "lm_head.weight": {"dtype": "BF16", "shape": [16, 8],
                                   "data_offsets": [256, 512]},
            }
            header = json.dumps(tensors).encode()
            (root / "model.safetensors").write_bytes(
                struct.pack("<Q", len(header)) + header + b"\0" * 512)
            report = inspect_quant.inspect(root)
        self.assertTrue(report["ok"], report["findings"])
        self.assertEqual(report["tensor_count"], 3)
        # BF16 head + zero sub-8-bit body -> quant share 0 -> bf16-lm-head stays quiet
        self.assertNotIn("bf16-lm-head", [f["rule"] for f in report["findings"]])

    def test_garbage_refuses(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(model_stats.StatsError):
                inspect_quant.inspect(self.write(tmp, b"junk"))


if __name__ == "__main__":
    unittest.main()
