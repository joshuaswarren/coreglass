import json
import struct
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import gguf_audit as g

MAGIC = 0x46554747

# ggml_type ids used here
F32, F16, Q8_0, Q2_K, Q4_K, IQ1_S, IQ2_XXS, IQ3_XXS = 0, 1, 8, 10, 12, 19, 16, 18


def write_gguf(path, tensors, kv=None):
    """Minimal GGUF v3 header: magic, version, string KVs, tensor infos."""
    kv = kv or {}
    out = bytearray()
    out += struct.pack("<I", MAGIC) + struct.pack("<I", 3)
    out += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kv))
    for k, v in kv.items():
        kb = k.encode()
        out += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, int):
            out += struct.pack("<I", 10)         # UINT64
            out += struct.pack("<Q", v)
        else:
            vb = str(v).encode()
            out += struct.pack("<I", 8)          # STRING
            out += struct.pack("<Q", len(vb)) + vb
    for name, dims, tid in tensors:
        nb = name.encode()
        out += struct.pack("<Q", len(nb)) + nb
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<I", tid) + struct.pack("<Q", 0)
    Path(path).write_bytes(bytes(out))
    return path


class HeaderParse(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_gguf(Path(tmp) / "m.gguf",
                           [("blk.0.attn_q.weight", [512, 512], Q4_K),
                            ("token_embd.weight", [32000, 512], F16)],
                           {"general.architecture": "llama",
                            "llama.block_count": 48})
            h = g.read_gguf_header(p)
            self.assertEqual(h["version"], 3)
            self.assertEqual(h["kv"]["general.architecture"], "llama")
            self.assertEqual(h["kv"]["llama.block_count"], 48)
            self.assertEqual(h["tensors"][0]["name"], "blk.0.attn_q.weight")
            self.assertEqual(h["tensors"][0]["ne"], [512, 512])
            self.assertEqual(h["tensors"][0]["type"], Q4_K)

    def test_bad_magic_and_truncation_refuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.gguf"
            bad.write_bytes(b"NOTGGUF")
            self.assertRaises(g.GgufError, g.read_gguf_header, bad)
            trunc = Path(tmp) / "t.gguf"
            trunc.write_bytes(struct.pack("<III", MAGIC, 3, 10))  # promises 10 tensors
            self.assertRaises(g.GgufError, g.read_gguf_header, trunc)


class QuantFallback(unittest.TestCase):
    def test_unaligned_ne0_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_gguf(Path(tmp) / "m.gguf",
                           [("blk.0.attn_q.weight", [512, 256], Q4_K),
                            ("blk.0.attn_v.weight", [100, 64], Q4_K),   # 100 % 256
                            ("blk.0.ffn_gate.weight", [768, 256], Q4_K)])
            r = g.quant_fallback_audit(g.read_gguf_header(p))
            self.assertEqual(r["tensors"], 3)
            self.assertEqual([t["name"] for t in r["unaligned"]],
                             ["blk.0.attn_v.weight"])

    def test_all_aligned_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_gguf(Path(tmp) / "m.gguf",
                           [("w", [512, 256], Q4_K)])
            r = g.quant_fallback_audit(g.read_gguf_header(p))
            self.assertEqual(r["unaligned"], [])


class Monotonicity(unittest.TestCase):
    def _files(self, tmp, hi_q_type):
        lo = write_gguf(Path(tmp) / "lo.gguf",
                        [("blk.0.attn_q.weight", [256, 256], Q2_K),
                         ("blk.0.attn_v.weight", [256, 256], Q2_K),
                         ("blk.0.ffn_down.weight", [256, 256], Q2_K)])
        hi = write_gguf(Path(tmp) / "hi.gguf",
                        [("blk.0.attn_q.weight", [256, 256], hi_q_type),
                         ("blk.0.attn_v.weight", [256, 256], Q8_0),
                         ("blk.0.ffn_down.weight", [256, 256], Q8_0)])
        return lo, hi

    def test_inversion_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            lo, hi = self._files(tmp, IQ1_S)   # 1.56bpw inside a higher-bpw file
            r = g.monotonicity_audit([g.read_gguf_header(lo),
                                      g.read_gguf_header(hi)])
            self.assertEqual(len(r["inversions"]), 1)
            inv = r["inversions"][0]
            self.assertEqual(inv["tensor"], "blk.0.attn_q.weight")
            self.assertEqual(inv["lower_budget"]["type"], "Q2_K")
            self.assertEqual(inv["higher_budget"]["type"], "IQ1_S")

    def test_monotone_pair_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            lo, hi = self._files(tmp, Q4_K)    # every tensor upgrades or holds
            r = g.monotonicity_audit([g.read_gguf_header(lo),
                                      g.read_gguf_header(hi)])
            self.assertEqual(r["inversions"], [])

    def test_file_order_uses_measured_bpw_not_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            # filenames lie: "hi" is the lower-budget file here
            lo, hi = self._files(tmp, IQ1_S)
            r = g.monotonicity_audit([g.read_gguf_header(hi),
                                      g.read_gguf_header(lo)])
            self.assertEqual(r["files"][0]["file"], str(lo))
            self.assertEqual(r["files"][1]["file"], str(hi))
            self.assertEqual(len(r["inversions"]), 1)


class KvWarnings(unittest.TestCase):
    def test_sub4bit_kv_warned(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_gguf(Path(tmp) / "m.gguf",
                           [("blk.0.attn_k.weight", [256, 256], IQ2_XXS),
                            ("blk.0.attn_v.weight", [256, 256], IQ3_XXS),
                            ("blk.0.attn_q.weight", [256, 256], IQ3_XXS),
                            ("blk.0.ffn_down.weight", [256, 256], IQ2_XXS)])
            r = g.kv_quant_warnings(g.read_gguf_header(p))
            names = {w["name"] for w in r["warnings"]}
            self.assertEqual(names, {"blk.0.attn_k.weight", "blk.0.attn_v.weight"})

    def test_kv_at_4bit_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_gguf(Path(tmp) / "m.gguf",
                           [("blk.0.attn_k.weight", [256, 256], Q4_K)])
            r = g.kv_quant_warnings(g.read_gguf_header(p))
            self.assertEqual(r["warnings"], [])


class Cli(unittest.TestCase):
    def test_audit_gguf_clean_exit_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_gguf(Path(tmp) / "m.gguf",
                           [("blk.0.attn_q.weight", [512, 256], Q4_K)])
            with self.assertRaises(SystemExit) as e:
                cli.main(["xray", "--audit-gguf", str(p)])
            self.assertEqual(e.exception.code, 0)

    def test_audit_gguf_findings_exit_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_gguf(Path(tmp) / "m.gguf",
                           [("blk.0.attn_k.weight", [100, 64], IQ2_XXS)])
            with self.assertRaises(SystemExit) as e:
                cli.main(["xray", "--audit-gguf", str(p), "--json"])
            self.assertEqual(e.exception.code, 1)

    def test_audit_gguf_monotonicity_exit_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            lo = write_gguf(Path(tmp) / "lo.gguf",
                            [("blk.0.attn_q.weight", [256, 256], Q2_K),
                             ("blk.0.attn_v.weight", [256, 256], Q2_K)])
            hi = write_gguf(Path(tmp) / "hi.gguf",
                            [("blk.0.attn_q.weight", [256, 256], IQ1_S),
                             ("blk.0.attn_v.weight", [256, 256], Q8_0)])
            with self.assertRaises(SystemExit) as e:
                cli.main(["xray", "--audit-gguf", str(lo), str(hi)])
            self.assertEqual(e.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
