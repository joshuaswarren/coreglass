import struct
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import kernel_link_audit as kla
from coreglass import residual_census as rc
from coreglass import weight_axes as wa

IQ3_XXS, IQ4_XS, F16 = 18, 23, 1


def write_st(path, tensors):
    meta, blob, off = {}, b"", 0
    for name, dtype, shape, data in tensors:
        meta[name] = {"dtype": dtype, "shape": shape,
                      "data_offsets": [off, off + len(data)]}
        off += len(data)
        blob += data
    import json
    header = json.dumps(meta).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + blob)
    return path


def write_gguf_data(path, tensors, kv=None):
    """GGUF v3 with a real (32-aligned) data section.

    tensors: [(name, dims, ggml_type, data_bytes)]."""
    kv = kv or {}
    infos, parts, off = [], [], 0
    for name, dims, tid, data in tensors:
        pad = (-len(data)) % 32
        infos.append((name, dims, tid, off))
        parts.append(data + b"\x00" * pad)
        off += len(parts[-1])
    out = bytearray()
    out += struct.pack("<II", 0x46554747, 3)
    out += struct.pack("<QQ", len(infos), len(kv))
    for k, v in kv.items():
        kb = k.encode()
        out += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, int):
            out += struct.pack("<IQ", 10, v)
        else:
            vb = str(v).encode()
            out += struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb
    for name, dims, tid, o in infos:
        nb = name.encode()
        out += struct.pack("<Q", len(nb)) + nb
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", tid, o)
    out += b"\x00" * ((-len(out)) % 32)
    out += b"".join(parts)
    path.write_bytes(bytes(out))
    return path


def iq4xs_block(d, scales_h=1, scales_l=b"\x01\x02\x03\x04"):
    return struct.pack("<e", d) + struct.pack("<H", scales_h) + \
        scales_l + bytes(128)


def iq3xxs_block(d):
    return struct.pack("<e", d) + bytes(96)


class WeightAxes(unittest.TestCase):
    def test_three_axis_split(self):
        d = Path(tempfile.mkdtemp())
        write_st(d / "m.safetensors", [
            ("model.layers.0.self_attn.q_proj.weight", "F16", [4],
             struct.pack("<4e", 1, 1, 1, 1)),                # 8 B trunk
            ("model.mtp.layers.0.mlp.weight", "F16", [8],
             struct.pack("<8e", *([1] * 8))),                # 16 B mtp
            ("model.engram.read.weight", "F16", [4],
             struct.pack("<4e", 1, 1, 1, 1)),                # 8 B engram
        ])
        r = wa.axes(d)
        self.assertEqual(r["axes"]["trunk"]["bytes"], 8)
        self.assertEqual(r["axes"]["mtp"]["bytes"], 16)
        self.assertEqual(r["axes"]["engram_aux"]["bytes"], 8)
        self.assertAlmostEqual(r["axes"]["mtp"]["share"], 0.5)
        self.assertTrue(r["ok"])

    def test_single_safetensors_file(self):
        # a lone .safetensors file must take the safetensors path, not
        # the GGUF parser
        p = Path(tempfile.mkdtemp()) / "m.safetensors"
        write_st(p, [("model.mtp.layers.0.w", "F16", [4],
                      struct.pack("<4e", 1, 1, 1, 1))])
        r = wa.axes(p)
        self.assertTrue(r["ok"])
        self.assertEqual(r["axes"]["mtp"]["tensors"], 1)

    def test_unpriced_tensor_fails_report(self):
        d = Path(tempfile.mkdtemp())
        write_gguf_data(d / "m.gguf",
                        [("w", [256, 1], 999, bytes(8))])  # unknown type
        r = wa.axes(d / "m.gguf")
        self.assertFalse(r["ok"])
        self.assertEqual(len(r["unpriced"]), 1)

    def test_axis_tokens(self):
        self.assertEqual(wa._axis("model.mtp.layers.0.w"), "mtp")
        self.assertEqual(wa._axis("blk.0.nextn_head.weight"), "mtp")
        self.assertEqual(wa._axis("model.drafter.w"), "mtp")
        self.assertEqual(wa._axis("model.engram.aux.w"), "engram_aux")
        self.assertEqual(wa._axis("blk.0.attn_q.weight"), "trunk")


class SuperblockLint(unittest.TestCase):
    def _gguf(self, tensors):
        return write_gguf_data(Path(tempfile.mkdtemp()) / "m.gguf",
                               tensors)

    def test_clean_blocks(self):
        p = self._gguf([("w", [512, 1], IQ4_XS,
                         iq4xs_block(1.0) + iq4xs_block(0.5))])
        r = wa.superblock_lint(p)
        self.assertTrue(r["ok"])
        self.assertEqual(r["linted_tensors"], 1)

    def test_any_part_of_a_split_model_stands_for_all_of_it(self):
        folder = Path(tempfile.mkdtemp())
        good, bad = ("good", [256, 1], IQ4_XS, iq4xs_block(1.0)), ("mtp.bad", [256, 1], IQ4_XS, iq4xs_block(0.0))
        parts = [write_gguf_data(folder / f"m-0000{i}-of-00002.gguf", [t]) for i, t in enumerate((good, bad), 1)]
        for part in parts:
            with self.subTest(part=part.name):
                r = wa.superblock_lint(part)
                self.assertEqual((r["linted_tensors"], [f["tensor"] for f in r["findings"]]), (2, ["mtp.bad"]))
                self.assertEqual({k: v["tensors"] for k, v in wa.axes(part)["axes"].items() if v["tensors"]}, {"trunk": 1, "mtp": 1})

    def test_zero_and_nonfinite_super_scale(self):
        p = self._gguf([("w", [768, 1], IQ4_XS,
                         iq4xs_block(0.0) +              # zero_d
                         iq4xs_block(1.0) +
                         iq4xs_block(float("inf")))])    # nonfinite_d
        r = wa.superblock_lint(p)
        self.assertFalse(r["ok"])
        kinds = {f["kind"] for f in r["findings"]}
        self.assertIn("superblock-zero-d", kinds)
        self.assertIn("superblock-nonfinite-d", kinds)
        t = r["tensors"][0]
        self.assertEqual(t["counts"]["zero_d"], 1)
        self.assertEqual(t["counts"]["nonfinite_d"], 1)

    def test_iq4xs_zero_sub_scales(self):
        # ls == 32 for all 8 sub-blocks is the zero multiplier: scales_l
        # nibbles = 0, each scales_h 2-bit pair = 0b10 -> 0xAAAA.
        p = self._gguf([("w", [512, 1], IQ4_XS,
                         iq4xs_block(1.0, scales_h=0xAAAA,
                                     scales_l=b"\x00" * 4) +
                         iq4xs_block(1.0))])
        r = wa.superblock_lint(p)
        self.assertEqual(r["tensors"][0]["counts"]["zero_sub_scales"], 1)
        self.assertFalse(r["ok"])

    def test_iq4xs_high_pairs_are_per_subblock(self):
        # scales_h is 8x2 bits (shift 2*j): 0xFFAA gives sub-blocks 0-3
        # ls==32 (zero multiplier) but 4-7 ls==48 (live) -> NOT flat.
        # Under the wrong 2*(j>>1) shift every pair decoded 0b10 and the
        # block was falsely flagged.
        p = self._gguf([("w", [256, 1], IQ4_XS,
                         iq4xs_block(1.0, scales_h=0xFFAA,
                                     scales_l=b"\x00" * 4))])
        r = wa.superblock_lint(p)
        self.assertTrue(r["ok"])
        self.assertNotIn("zero_sub_scales", r["tensors"][0]["counts"])

    def test_iq4xs_all_zero_scale_bits_is_not_flat(self):
        # raw-zero scale bits give ls == 0 -> multiplier -32, a live
        # negative scale, NOT a flattened block (regression: the lint
        # must not flag this).
        p = self._gguf([("w", [256, 1], IQ4_XS,
                         iq4xs_block(1.0, scales_h=0,
                                     scales_l=b"\x00" * 4))])
        r = wa.superblock_lint(p)
        self.assertTrue(r["ok"])
        self.assertNotIn("zero_sub_scales", r["tensors"][0]["counts"])

    def test_iq3xxs_negative_scale(self):
        p = self._gguf([("w3", [512, 1], IQ3_XXS,
                         iq3xxs_block(1.0) + iq3xxs_block(-0.25))])
        r = wa.superblock_lint(p)
        self.assertFalse(r["ok"])
        self.assertEqual(r["tensors"][0]["counts"]["negative_d"], 1)

    def test_cli_exit(self):
        p = self._gguf([("w", [256, 1], IQ4_XS, iq4xs_block(0.0))])
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["xray", "--superblock-lint", str(p)])
        self.assertEqual(ctx.exception.code, 1)

    def test_exhaustive_all_65536_f16_bit_patterns_match_reference(self):
        import math
        from unittest import mock

        for tid, stride, payload in ((IQ3_XXS, 98, bytes(96)), (IQ4_XS, 136, b"\x01\x00\x01\x02\x03\x04" + bytes(128))):
            # All 65,536 uint16 binary16 encodings in one tensor, streamed in small chunks.
            raw = b"".join(struct.pack("<H", u) + payload for u in range(65536))
            expected = {"zero_d": [], "negative_d": [], "nonfinite_d": [], "zero_sub_scales": []}
            for u in range(65536):
                (d,) = struct.unpack("<e", struct.pack("<H", u))
                if not math.isfinite(d):
                    expected["nonfinite_d"].append(u)
                elif d == 0:
                    expected["zero_d"].append(u)
                elif d < 0:
                    expected["negative_d"].append(u)
            p = self._gguf([("all_f16", [65536 * 256, 1], tid, raw)])
            with mock.patch.object(wa, "_CHUNK_BLOCKS", 1021):
                got = wa.superblock_lint(p)
            t = got["tensors"][0]
            self.assertEqual(t["counts"], {k: len(v) for k, v in expected.items() if v})
            self.assertEqual(t["listed_blocks"], {k: v[:8] for k, v in expected.items() if v})

    def test_interleaved_zeros_subnormals_nan_and_payload_decoy_bytes(self):
        from unittest import mock

        zero_sub = b"\xaa\xaa\x00\x00\x00\x00"
        # Decoy pattern placed inside the 128-byte payload (offset != 2 mod 136) must NOT trigger.
        decoy_payload = b"\x01\x00\x01\x02\x03\x04" + b"\x00" * 5 + zero_sub + b"\x00" * (128 - 5 - 6)
        blocks = [
            struct.pack("<H", 0x8000) + zero_sub + bytes(128),          # 0: -0.0 -> zero_d ONLY (d == 0 skips sub_scales)
            struct.pack("<H", 0x8001) + decoy_payload,                  # 1: -subnormal -> negative_d, decoy ignored
            struct.pack("<H", 0x0001) + decoy_payload,                  # 2: +subnormal -> clean, decoy ignored
            struct.pack("<H", 0x0000) + zero_sub + bytes(128),          # 3: +0.0 -> zero_d ONLY
            struct.pack("<H", 0x7E00) + zero_sub + bytes(128),          # 4: qNaN -> nonfinite_d AND zero_sub_scales (d != 0)
            struct.pack("<H", 0xBC00) + zero_sub + bytes(128),          # 5: -1.0 -> negative_d AND zero_sub_scales
            struct.pack("<H", 0xFC00) + decoy_payload,                  # 6: -Inf -> nonfinite_d
            struct.pack("<H", 0x3C00) + zero_sub + bytes(128),          # 7: +1.0 -> zero_sub_scales
            struct.pack("<H", 0x8002) + decoy_payload,                  # 8: -subnormal -> negative_d
            struct.pack("<H", 0xC000) + decoy_payload,                  # 9: -2.0 -> negative_d
        ]
        p = self._gguf([("mixed", [len(blocks) * 256, 1], IQ4_XS, b"".join(blocks))])
        with mock.patch.object(wa, "_CHUNK_BLOCKS", 3):
            got = wa.superblock_lint(p)
        t = got["tensors"][0]
        self.assertEqual(t["counts"], {"zero_d": 2, "negative_d": 4, "nonfinite_d": 2, "zero_sub_scales": 3})
        self.assertEqual(t["listed_blocks"], {
            "zero_d": [0, 3],
            "negative_d": [1, 5, 8, 9],
            "nonfinite_d": [4, 6],
            "zero_sub_scales": [4, 5, 7],
        })

    def test_short_read_across_chunks_reports_exact_byte_count(self):
        from unittest import mock

        p = self._gguf([("trunc", [256 * 10, 1], IQ4_XS, iq4xs_block(1.0) * 10)])
        raw = p.read_bytes()
        pad = (-1360) % 32
        # Truncate 100 bytes of actual tensor data (past the trailing 32-byte GGUF alignment pad).
        p.write_bytes(raw[:-(100 + pad)])
        with mock.patch.object(wa, "_CHUNK_BLOCKS", 3), self.assertRaisesRegex(ValueError, r"trunc: short read \(1260 of 1360 B\)"):
            wa.superblock_lint(p)


class KernelLink(unittest.TestCase):
    def _tree(self):
        d = Path(tempfile.mkdtemp())
        (d / "cuda_kernels.cu").write_text(
            "__global__ void live_kernel(float* x) {}\n"
            "__global__ void orphan_kernel(float* x) {}\n")
        (d / "host.c").write_text("int main(){ live_kernel<<<1,1>>>(0); }\n")
        (d / "k.metal").write_text(
            "kernel void metal_live() {}\n"
            "kernel void metal_dead() {}\n")
        (d / "dispatch.m").write_text(
            'id f = [lib newFunctionWithName:@"metal_live"];\n')
        (d / "pipe.comp").write_text("void main() {}\n")
        (d / "pipeline.json").write_text('{"cs": "shaders/pipe.comp"}\n')
        # SPIR-V: magic, 4 header words, OpEntryPoint "spv_dead"
        name = b"spv_dead\x00" + b"\x00" * 3  # NUL + pad to 3 words
        spv = struct.pack("<5I", 0x07230203, 0x00010600, 0, 1, 0)
        spv += struct.pack("<6I", (6 << 16) | 15, 5, 1,
                           *struct.unpack("<3I", name))
        (d / "k.spv").write_bytes(spv)
        return d

    def test_dead_and_wired(self):
        r = kla.audit(self._tree())
        by_name = {k["name"]: k for k in r["kernels"]}
        self.assertGreater(by_name["live_kernel"]["call_sites"], 0)
        self.assertGreater(by_name["metal_live"]["call_sites"], 0)
        self.assertGreater(by_name["pipe"]["call_sites"], 0)
        self.assertEqual(by_name["orphan_kernel"]["call_sites"], 0)
        self.assertEqual(by_name["metal_dead"]["call_sites"], 0)
        self.assertEqual(by_name["spv_dead"]["call_sites"], 0)
        dead = {f["name"] for f in r["findings"]
                if f["kind"] == "dead-kernel"}
        self.assertEqual(dead, {"orphan_kernel", "metal_dead", "spv_dead"})
        unwired = [f["file"] for f in r["findings"]
                   if f["kind"] == "unwired-module"]
        self.assertIn("k.spv", unwired)
        self.assertFalse(r["ok"])

    def test_cli(self):
        d = self._tree()
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["xray", "--audit-kernels", str(d)])
        self.assertEqual(ctx.exception.code, 1)

    def _spv(self, name):
        raw = name.encode() + b"\x00"
        raw += b"\x00" * ((-len(raw)) % 4)
        words = struct.unpack("<%dI" % (len(raw) // 4), raw)
        wc = 3 + len(words)
        return struct.pack("<5I", 0x07230203, 0x00010600, 0, 1, 0) + \
            struct.pack("<%dI" % wc, (wc << 16) | 15, 5, 1, *words)

    def test_same_named_spv_entries_not_collapsed(self):
        # two .spv shaders both named "main" must both be audited
        d = Path(tempfile.mkdtemp())
        (d / "a.spv").write_bytes(self._spv("main"))
        (d / "b.spv").write_bytes(self._spv("main"))
        r = kla.audit(d)
        names = {k["name"] for k in r["kernels"]}
        self.assertIn("main", names)
        self.assertIn("main@b.spv", names)
        self.assertEqual(r["kernel_count"], 2)

    def test_prototype_is_not_a_call_site(self):
        # a forward declaration / prototype does not launch the kernel
        d = Path(tempfile.mkdtemp())
        (d / "k.cu").write_text("__global__ void k(float* x) {}\n")
        (d / "hdr.h").write_text("__global__ void k(float* x);\n")
        r = kla.audit(d)
        self.assertEqual(r["kernels"][0]["call_sites"], 0)
        self.assertEqual(r["findings"][0]["kind"], "dead-kernel")

    def test_ptx_entry_directive_is_not_a_call_site(self):
        # .entry is the kernel's own declaration, not a dispatch — a lone
        # .ptx kernel must read dead and flag the module
        d = Path(tempfile.mkdtemp())
        (d / "jit.ptx").write_text(
            ".visible .entry dead_ptx(.param .u64 p) { ret; }\n")
        r = kla.audit(d)
        self.assertEqual(r["kernels"][0]["call_sites"], 0)
        kinds = {f["kind"] for f in r["findings"]}
        self.assertIn("dead-kernel", kinds)
        self.assertIn("unwired-module", kinds)


class ResidualCensus(unittest.TestCase):
    def test_census_and_findings(self):
        d = Path(tempfile.mkdtemp())
        w = struct.pack("<4e", 1, 1, 1, 1)
        write_st(d / "m.safetensors", [
            ("model.embed_tokens.weight", "F16", [4], w),
            ("model.layers.0.self_attn.o_proj.weight", "F16", [4], w),
            ("model.layers.0.self_attn.q_proj.weight", "F16", [4], w),
            ("model.layers.0.mlp.down_proj.weight", "F16", [4], w),
            ("model.layers.1.self_attn.o_proj.weight", "F16", [4], w),
            # layer 1: no MLP writer -> missing-mlp-writer
            ("model.layers.3.self_attn.o_proj.weight", "F16", [4], w),
            ("model.layers.3.mlp.down_proj.weight", "F16", [4], w),
            # layer 2 absent entirely -> layer-gap
            ("model.mtp.layers.0.pred.weight", "F16", [4], w),
            ("lm_head.weight", "F16", [4], w),
        ])
        r = rc.census(d)
        self.assertFalse(r["ok"])
        self.assertEqual(r["layers"]["0"]["attn"], 1)
        self.assertEqual(r["layers"]["0"]["mlp"], 1)
        self.assertEqual(r["layers"]["0"]["aux"], 1)
        kinds = {f["kind"] for f in r["findings"]}
        self.assertIn("layer-gap", kinds)
        self.assertIn("missing-mlp-writer", kinds)
        self.assertNotIn("missing-attn-writer", kinds)
        self.assertEqual(r["extras"]["embed"], 1)
        self.assertEqual(r["extras"]["head"], 1)

    def test_leading_layer_gap(self):
        # a dropped leading layer is a gap even though min(layers) > 0
        d = Path(tempfile.mkdtemp())
        w = struct.pack("<4e", 1, 1, 1, 1)
        write_st(d / "m.safetensors", [
            ("model.layers.2.self_attn.o_proj.weight", "F16", [4], w),
            ("model.layers.2.mlp.down_proj.weight", "F16", [4], w),
        ])
        r = rc.census(d)
        self.assertFalse(r["ok"])
        gap = [f for f in r["findings"] if f["kind"] == "layer-gap"]
        self.assertEqual(gap[0]["missing"], [0, 1])

    def test_clean_model_no_findings(self):
        d = Path(tempfile.mkdtemp())
        w = struct.pack("<4e", 1, 1, 1, 1)
        write_st(d / "m.safetensors", [
            ("blk.0.attn_output.weight", "F16", [4], w),
            ("blk.0.ffn_down.weight", "F16", [4], w),
            ("blk.1.attn_output.weight", "F16", [4], w),
            ("blk.1.ffn_down.weight", "F16", [4], w),
        ])
        r = rc.census(d)
        self.assertTrue(r["ok"])
        self.assertEqual(r["layer_count"], 2)


if __name__ == "__main__":
    unittest.main()
