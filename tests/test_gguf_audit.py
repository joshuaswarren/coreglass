import contextlib
import io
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

    def test_arrays_and_chunk_boundary_round_trip(self):
        """Scalar arrays, empty/non-empty string arrays crossing the 1 MiB read buffer,
        and audit() skip-path parity against full read_gguf_header()."""
        out = bytearray()
        n_tensors = 3
        n_kv = 6
        out += struct.pack("<IIQQ", MAGIC, 3, n_tensors, n_kv)

        def add_str(s):
            b = s.encode("utf-8")
            out.extend(struct.pack("<Q", len(b)))
            out.extend(b)

        # 1. general.alignment = 64
        add_str("general.alignment")
        out += struct.pack("<II", 4, 64)
        # 2. float32 array (type 6)
        floats = [0.5, -1.25, 3.5, 0.0]
        add_str("tokenizer.ggml.scores")
        out += struct.pack("<IIQ", 9, 6, len(floats))
        out += struct.pack(f"<{len(floats)}f", *floats)
        # 3. bool array (type 7 — stored as u8 in gguf_audit._VT_FMT)
        bools = [0, 1, 1, 0]
        add_str("flags.bools")
        out += struct.pack("<IIQ", 9, 7, len(bools))
        out += struct.pack(f"<{len(bools)}B", *bools)
        # 4. empty array
        add_str("empty.u32")
        out += struct.pack("<IIQ", 9, 4, 0)
        # 5. string array larger than 1 MiB to force multiple buffered refills + empty string
        big_strings = ["", *[f"tok_{i:06d}_" + ("x" * 100) for i in range(11_000)], ""]
        add_str("tokenizer.ggml.tokens")
        out += struct.pack("<IIQ", 9, 8, len(big_strings))
        for s in big_strings:
            add_str(s)
        # 6. large scalar array crossing chunk boundary (skipped by audit())
        big_ints = list(range(300_000))
        add_str("tokenizer.ggml.token_type")
        out += struct.pack("<IIQ", 9, 5, len(big_ints))
        out += struct.pack(f"<{len(big_ints)}i", *big_ints)

        tensors = [
            ("blk.0.attn_q.weight", [512, 256], Q4_K, 0),
            ("blk.0.attn_k.weight", [256, 256], IQ2_XXS, 1024),
            ("blk.0.ffn_down.weight", [100, 256], Q8_0, 2048),
        ]
        for name, dims, tid, off in tensors:
            add_str(name)
            out += struct.pack("<I", len(dims))
            for d in dims:
                out += struct.pack("<Q", d)
            out += struct.pack("<IQ", tid, off)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "big.gguf"
            p.write_bytes(bytes(out))
            h = g.read_gguf_header(p)
            self.assertEqual(h["kv"]["general.alignment"], 64)
            self.assertEqual(h["kv"]["tokenizer.ggml.scores"], floats)
            self.assertEqual(h["kv"]["flags.bools"], bools)
            self.assertEqual(h["kv"]["empty.u32"], [])
            self.assertEqual(len(h["kv"]["tokenizer.ggml.tokens"]), len(big_strings))
            self.assertEqual(h["kv"]["tokenizer.ggml.tokens"][0], "")
            self.assertEqual(h["kv"]["tokenizer.ggml.tokens"][-1], "")
            self.assertEqual(h["kv"]["tokenizer.ggml.tokens"][5432], big_strings[5432])
            self.assertEqual(h["kv"]["tokenizer.ggml.token_type"][-1], 299_999)
            self.assertEqual(h["data_start"], -(-len(out) // 64) * 64)
            self.assertEqual([t["name"] for t in h["tensors"]], [t[0] for t in tensors])

            # audit() skip path must compute identical data_start, tensors, and findings
            skipped = g._read_gguf_header(p, keep_kv=g._AUDIT_KV_KEYS)
            self.assertEqual(skipped["data_start"], h["data_start"])
            self.assertEqual(skipped["tensors"], h["tensors"])
            report = g.audit([p])
            self.assertFalse(report["ok"])
            self.assertEqual(report["files"][0]["tensors"], 3)

            # Truncated scalar array and truncated string array must refuse under BOTH paths
            trunc_scalar = Path(tmp) / "trunc_scalar.gguf"
            ts_buf = bytearray(struct.pack("<IIQQ", MAGIC, 3, 0, 1))
            k = b"arr"
            ts_buf += struct.pack("<Q", len(k)) + k + struct.pack("<IIQ", 9, 5, 1000) + b"\x00" * 16
            trunc_scalar.write_bytes(bytes(ts_buf))
            self.assertRaises(g.GgufError, g.read_gguf_header, trunc_scalar)
            self.assertRaises(g.GgufError, g.audit, [trunc_scalar])

            trunc_str = Path(tmp) / "trunc_str.gguf"
            tstr = bytearray(struct.pack("<IIQQ", MAGIC, 3, 0, 1))
            tstr += struct.pack("<Q", len(k)) + k + struct.pack("<IIQ", 9, 8, 2)
            tstr += struct.pack("<Q", 3) + b"abc" + struct.pack("<Q", 100) + b"short"
            trunc_str.write_bytes(bytes(tstr))
            self.assertRaises(g.GgufError, g.read_gguf_header, trunc_str)
            self.assertRaises(g.GgufError, g.audit, [trunc_str])

            bad_sub = Path(tmp) / "bad_sub.gguf"
            bs = bytearray(struct.pack("<IIQQ", MAGIC, 3, 0, 1))
            bs += struct.pack("<Q", len(k)) + k + struct.pack("<IIQ", 9, 99, 1)
            bad_sub.write_bytes(bytes(bs))
            self.assertRaises(g.GgufError, g.read_gguf_header, bad_sub)
            self.assertRaises(g.GgufError, g.audit, [bad_sub])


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


class NewerTypes(unittest.TestCase):
    """Types that ggml.h has above MXFP4, and types that this table does not have yet."""
    NEW = 144  # GGML_TYPE_COUNT in llama.cpp 24cb049969

    def audit(self, *files):
        with tempfile.TemporaryDirectory() as tmp:
            return g.run([write_gguf(Path(tmp) / f"{i}.gguf", tensors) for i, tensors in enumerate(files)])

    def test_bits_follow_the_blocks_of_ggml(self):
        # ggml-common.h: codes and scales of one block, in bits
        for tid, name, weights, bits in ((40, "NVFP4", 64, 64 * 4 + 4 * 8), (41, "Q1_0", 128, 128 + 16), (42, "Q2_0", 64, 64 * 2 + 16),
                                         (43, "F8_E4M3", 1, 8), (143, "PTQ1_0", 128, 24 * 8 + 2 * 8 + 16)):
            self.assertEqual((g.type_name(tid), g.type_bpw(tid)), (name, bits / weights))

    def test_an_nvfp4_file_has_a_bpw(self):
        report, text = self.audit([("blk.0.attn_k.weight", [256, 256], 40), ("blk.0.ffn_up.weight", [256, 256], Q8_0)])
        self.assertEqual((report["ok"], report["files"][0]["bpw"], report["files"][0]["unknown_types"]), (True, (4.5 + 8.5) / 2, {}))
        self.assertNotIn("WARN", text)

    def test_an_unknown_type_is_a_warning_and_not_0_bits(self):
        report, text = self.audit([("blk.0.ffn_up.weight", [256, 256], self.NEW), ("blk.1.ffn_up.weight", [256, 256], self.NEW)])
        self.assertFalse(report["ok"])
        self.assertIsNone(report["files"][0]["bpw"])
        self.assertIn("2 tensors, bpw not known", text)
        self.assertIn("2 tensors of unknown type#144 are not in the bpw", text)
        report, text = self.audit([("blk.0.ffn_up.weight", [256, 256], self.NEW), ("blk.1.ffn_up.weight", [256, 256], Q8_0)])
        self.assertEqual((report["ok"], report["files"][0]["bpw"]), (False, 8.5))
        self.assertIn("1 tensors of unknown type#144", text)

    def test_a_file_without_a_measured_bpw_is_not_ranked(self):
        """The known part of the first file has 2.6 bits, its unknown part may have 16. It cannot be called the smaller one."""
        mixed = [("a", [256, 256], Q4_K), ("b", [256, 256], Q2_K), ("c", [256, 256], self.NEW)]
        plain = [("a", [256, 256], Q2_K), ("b", [256, 256], Q8_0), ("c", [256, 256], Q8_0)]
        report, text = self.audit(mixed, plain)
        (check,) = [c for c in report["checks"] if c["check"] == "cross-budget-monotonicity"]
        self.assertEqual((check["inversions"], len(check["files"]), len(check["not_ranked"])), ([], 1, 1))
        self.assertIn("not compared with the other files", text)
        self.assertFalse(report["ok"])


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


class SplitModel(unittest.TestCase):
    """A model that gguf-split wrote in parts is judged whole. One part said OK for what another part holds."""
    def parts(self, tmp, stem, *tensors):
        return [write_gguf(Path(tmp) / f"{stem}-{i + 1:05d}-of-{len(tensors):05d}.gguf", rows,
                           {"split.count": len(tensors), "split.no": i}) for i, rows in enumerate(tensors)]

    def test_any_part_gives_the_findings_of_the_whole_model(self):
        rows = [("token_embd.weight", [512, 100], Q8_0), ("blk.0.attn_k.weight", [256, 256], Q2_K), ("blk.0.ffn_up.weight", [100, 512], F16)]
        with tempfile.TemporaryDirectory() as tmp:
            whole = g.audit([write_gguf(Path(tmp) / "whole.gguf", rows)])
            first, second = self.parts(tmp, "m", rows[:1], rows[1:])
            for given in ([first], [second], [first, second], [second, first]):
                with self.subTest(given=[p.name for p in given]):
                    report, text = g.run(given)
                    (file,) = report["files"]
                    self.assertFalse(report["ok"])
                    self.assertEqual((file["tensors"], file["bpw"], file["parts"]), (3, whole["files"][0]["bpw"], 2))
                    self.assertEqual([c.get("unaligned") or c.get("warnings") for c in report["checks"]],
                                     [c.get("unaligned") or c.get("warnings") for c in whole["checks"]])
                    self.assertIn("3 tensors in 2 parts", text)

    def test_two_split_models_are_ranked_by_all_of_their_weights(self):
        """The first parts alone rank the other way round: 8.5 bits against 4.5."""
        with tempfile.TemporaryDirectory() as tmp:
            low = self.parts(tmp, "low", [("blk.0.attn_q.weight", [512, 512], Q8_0)], [("blk.0.ffn_down.weight", [512, 4096], Q2_K)])
            high = self.parts(tmp, "high", [("blk.0.attn_q.weight", [512, 512], Q4_K)], [("blk.0.ffn_down.weight", [512, 4096], Q8_0)])
            for given in ([low[0], high[0]], [*low, *high], [high[1], low[1]]):
                with self.subTest(given=[p.name for p in given]):
                    inversions = g.audit(given)["checks"][-1]["inversions"]
                    self.assertEqual([i["tensor"] for i in inversions], ["blk.0.attn_q.weight"])

    def test_a_missing_part_is_named_and_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = self.parts(tmp, "m", [("a", [256], F16)], [("b", [256], F16)])
            second.unlink()
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as end:
                cli.main(["xray", "--audit-gguf", str(first)])
            self.assertEqual(end.exception.code, 2)
            self.assertIn(second.name, err.getvalue())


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
