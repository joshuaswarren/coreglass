import struct
import tempfile
import unittest
from pathlib import Path

from coreglass import gguf_inspect


def _gguf_string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_scalar(kind, value):
    spec = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
            6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}[kind]
    return struct.pack(spec, value)


def make_gguf(metadata, tensors):
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, (kind, value) in metadata.items():
        out += _gguf_string(key) + struct.pack("<I", kind)
        if kind == 8:
            out += _gguf_string(value)
        else:
            out += _gguf_scalar(kind, value)
    for name, dims, type_id in tensors:
        out += _gguf_string(name)
        out += struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims)
        out += struct.pack("<IQ", type_id, 0)
    return out


class GgufInspect(unittest.TestCase):
    def test_canary_in_band(self):
        c = gguf_inspect.rmsnorm_canary_muse()
        self.assertTrue(c["ok"])
        self.assertGreaterEqual(c["kl_nats"], gguf_inspect.MUSE_KL_FLOOR)

    def test_q4_k_m_file_type_allows_f32_aux(self):
        md = {
            "general.architecture": (8, "llama"),
            "general.name": (8, "Qwen3.8-27B-Q4_K_M"),
            "general.file_type": (4, 15),
        }
        tensors = [("blk.0.ffn_up.weight", (256, 512), 12)] * 17
        tensors += [("blk.0.attn_norm.weight", (512,), 0)] * 3
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "q4km.gguf"
            p.write_bytes(make_gguf(md, tensors))
            r = gguf_inspect.inspect(p)
        ftype_findings = [f for f in r["findings"]
                          if f.get("rule") == "metadata-mismatch"
                          and "general.file_type" in f.get("detail", "")]
        self.assertEqual(ftype_findings, [])

    def test_metadata_mismatch(self):
        md = {
            "general.architecture": (8, "llama"),
            "general.name": (8, "MyModel-BF16"),
            "general.file_type": (4, 0),
        }
        tensors = [("blk.0.ffn_up.weight", (256, 512), 12)] * 4
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.gguf"
            p.write_bytes(make_gguf(md, tensors))
            r = gguf_inspect.inspect(p)
        rules = {f["rule"] for f in r["findings"]}
        self.assertIn("metadata-mismatch", rules)

    def test_qat_grid_ne0(self):
        md = {"general.architecture": (8, "muse-glimmer"), "general.name": (8, "Muse-QAT")}
        with tempfile.TemporaryDirectory() as tmp:
            clean = Path(tmp) / "ok.gguf"
            clean.write_bytes(make_gguf(md, [("blk.0.ffn_up.weight", (256, 300), 12)]))
            self.assertFalse(any(f["rule"] == "qat-grid"
                                 for f in gguf_inspect.inspect(clean)["findings"]))
            bad = Path(tmp) / "bad.gguf"
            bad.write_bytes(make_gguf(md, [("blk.0.ffn_up.weight", (300, 256), 12)]))
            self.assertTrue(any(f["rule"] == "qat-grid" for f in gguf_inspect.inspect(bad)["findings"]))

    def test_nvfp4_embed_without_scale(self):
        md = {"general.architecture": (8, "llama")}
        tensors = [("token_embd.weight", (8, 16), 39)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.gguf"
            p.write_bytes(make_gguf(md, tensors))
            r = gguf_inspect.inspect(p)
        self.assertTrue(any(f["rule"] == "nvfp4-embed-scale" for f in r["findings"]))

    def test_nvfp4_embed_unrelated_metadata_not_scale(self):
        md = {
            "general.architecture": (8, "llama"),
            "general.name": (8, "nvfp4"),
            "attention.scale": (6, 2.0),
        }
        tensors = [("token_embd.weight", (8, 16), 39)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.gguf"
            p.write_bytes(make_gguf(md, tensors))
            r = gguf_inspect.inspect(p)
        self.assertTrue(any(f["rule"] == "nvfp4-embed-scale" for f in r["findings"]))

    def test_nvfp4_embed_with_scale_tensor(self):
        md = {"general.architecture": (8, "llama")}
        tensors = [
            ("token_embd.weight", (8, 16), 39),
            ("token_embd.weight_scale", (1,), 0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.gguf"
            p.write_bytes(make_gguf(md, tensors))
            r = gguf_inspect.inspect(p)
        self.assertFalse(any(f["rule"] == "nvfp4-embed-scale" for f in r["findings"]))


    def test_q4_k_m_file_type_allows_q6_k(self):
        # wB CHANGES @3a6efb5: real Q4_K_M checkpoints use Q6_K (type 14)
        # for selected weights — must not read as a mismatch.
        md = {
            "general.architecture": (8, "llama"),
            "general.name": (8, "Qwen3.8-27B-Q4_K_M"),
            "general.file_type": (4, 15),
        }
        tensors = [("blk.0.ffn_up.weight", (256, 512), 12)] * 8
        tensors += [("blk.0.ffn_down.weight", (512, 256), 14)] * 4
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "q4km-q6k.gguf"
            p.write_bytes(make_gguf(md, tensors))
            r = gguf_inspect.inspect(p)
        self.assertEqual([f for f in r["findings"]
                          if f.get("rule") == "metadata-mismatch"
                          and "general.file_type" in f.get("detail", "")], [])

    def test_q4_k_m_file_type_still_flags_genuinely_off_types(self):
        md = {
            "general.architecture": (8, "llama"),
            "general.name": (8, "Qwen3.8-27B-Q4_K_M"),
            "general.file_type": (4, 15),
        }
        tensors = [("blk.0.ffn_up.weight", (256, 512), 12)] * 8
        tensors += [("blk.0.ffn_down.weight", (512, 256), 10)] * 4  # Q2_K is NOT aux
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "q4km-q2k.gguf"
            p.write_bytes(make_gguf(md, tensors))
            r = gguf_inspect.inspect(p)
        self.assertTrue(any(f.get("rule") == "metadata-mismatch"
                            for f in r["findings"]))

    def test_nvfp4_format_marker_metadata_is_not_scale(self):
        # wB1 CHANGES: token_embd.nvfp4=true is a format declaration, not a
        # scale — it must NOT suppress the missing-scale finding.
        md = {
            "general.architecture": (8, "llama"),
            "token_embd.nvfp4": (7, 1),
        }
        tensors = [("token_embd.weight", (8, 16), 39)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "marker.gguf"
            p.write_bytes(make_gguf(md, tensors))
            r = gguf_inspect.inspect(p)
        self.assertTrue(any(f["rule"] == "nvfp4-embed-scale" for f in r["findings"]))

    def test_nvfp4_scale_metadata_key_passes(self):
        md = {
            "general.architecture": (8, "llama"),
            "token_embd.scale": (6, 0.125),
        }
        tensors = [("token_embd.weight", (8, 16), 39)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "scaled.gguf"
            p.write_bytes(make_gguf(md, tensors))
            r = gguf_inspect.inspect(p)
        self.assertFalse(any(f["rule"] == "nvfp4-embed-scale" for f in r["findings"]))

    def test_declared_length_past_eof_is_inspect_error(self):
        # wB1 CHANGES: a corrupt u64 string length must raise InspectError,
        # not MemoryError/OverflowError from fh.read(2**60).
        body = (b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
                + struct.pack("<Q", 4) + b"keyX"
                + struct.pack("<I", 8)
                + struct.pack("<Q", 1 << 60))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "corrupt.gguf"
            p.write_bytes(body)
            with self.assertRaises(gguf_inspect.InspectError):
                gguf_inspect.gguf_header(p)

    def test_declared_array_of_huge_strings_is_inspect_error(self):
        # array count is capped, but each element string length is
        # attacker-controlled too — a corrupt array element must fail clean.
        body = (b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
                + struct.pack("<Q", 4) + b"keyX"
                + struct.pack("<I", 9)          # ARRAY
                + struct.pack("<IQ", 8, 1)      # 1 string element
                + struct.pack("<Q", 1 << 62))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "corrupt-arr.gguf"
            p.write_bytes(body)
            with self.assertRaises(gguf_inspect.InspectError):
                gguf_inspect.gguf_header(p)

    def test_large_metadata_over_4mib(self):
        huge = "x" * (5 << 20)
        md = {"general.architecture": (8, "llama"), "tokenizer.blob": (8, huge)}
        tensors = [("blk.0.weight", (64, 64), 0)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "big-meta.gguf"
            p.write_bytes(make_gguf(md, tensors))
            header = gguf_inspect.gguf_header(p)
        self.assertEqual(header["metadata"]["tokenizer.blob"], huge)
        self.assertEqual(len(header["tensors"]), 1)

    def test_truncated_header_struct_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.gguf"
            p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + struct.pack("<Q", 4))
            with self.assertRaises(gguf_inspect.InspectError):
                gguf_inspect.gguf_header(p)

    def test_truncated_tensor_offset(self):
        md = {"general.architecture": (8, "llama")}
        body = make_gguf(md, [("blk.0.weight", (4, 4), 0)])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trunc.gguf"
            p.write_bytes(body[:-4])
            with self.assertRaises(gguf_inspect.InspectError):
                gguf_inspect.gguf_header(p)
