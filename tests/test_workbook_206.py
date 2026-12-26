import hashlib
import json
import random
import struct
import tempfile
import unittest
from itertools import combinations, product
from pathlib import Path
from unittest.mock import patch

from coreglass import __main__ as cli
from coreglass import float_audit as fa
from coreglass import metal_air_cert as ac


def write_st(path, tensors):
    """tensors: [(name, dtype, shape, data_bytes)] -> safetensors file."""
    meta, blob, off = {}, b"", 0
    for name, dtype, shape, data in tensors:
        meta[name] = {"dtype": dtype, "shape": shape,
                      "data_offsets": [off, off + len(data)]}
        off += len(data)
        blob += data
    header = json.dumps(meta).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + blob)
    return path


def bf16(*bits):
    return struct.pack(f"<{len(bits)}H", *bits)


def f16(*bits):
    return struct.pack(f"<{len(bits)}H", *bits)


class Classify(unittest.TestCase):
    def test_bf16_classes(self):
        # +0, -0, smallest +sub, -sub, 1.0, top-binade (e=253), +inf, nan
        c = fa._classify_counts(False,
                                _elems(bf16(0x0000, 0x8000, 0x0001, 0x8041,
                                            0x3F80, 0x7E80, 0x7F80, 0x7FC0)))
        self.assertEqual(c["zero_pos"], 1)
        self.assertEqual(c["zero_neg"], 1)
        self.assertEqual(c["sub_pos"], 1)
        self.assertEqual(c["sub_neg"], 1)
        self.assertEqual(c["sub_min"], 1)
        self.assertEqual(c["normal"], 2)
        self.assertEqual(c["high"], 1)
        self.assertEqual(c["inf"], 1)
        self.assertEqual(c["nan"], 1)

    def test_f16_classes(self):
        # +0, smallest +sub, 1.0, e=30 high binade, inf, nan
        c = fa._classify_counts(True,
                                _elems(f16(0x0000, 0x0001, 0x3C00, 0x7800,
                                           0x7C00, 0x7E00)))
        self.assertEqual(c["zero_pos"], 1)
        self.assertEqual(c["sub_pos"], 1)
        self.assertEqual(c["sub_min"], 1)
        self.assertEqual(c["normal"], 2)
        self.assertEqual(c["high"], 1)   # e==30 counts as high in F16
        self.assertEqual(c["inf"], 1)
        self.assertEqual(c["nan"], 1)


def _elems(buf):
    return struct.unpack(f"<{len(buf) // 2}H", buf)


def make_rows(rows_bits):
    """rows_bits: list of lists of 16-bit values -> flat bytes."""
    flat = [b for row in rows_bits for b in row]
    return struct.pack(f"<{len(flat)}H", *flat)


class TensorAudit(unittest.TestCase):
    def _run(self, tensors, dirname="model"):
        d = Path(tempfile.mkdtemp())
        p = write_st(d / "model.safetensors", tensors)
        return fa.audit(p)

    def test_clean_tensor_no_findings(self):
        data = bf16(0x3F80, 0x4000, 0x0000, 0xBF80)
        r = self._run([("w", "BF16", [2, 2], data)])
        t = r["tensors"][0]
        self.assertTrue(r["ok"])
        self.assertEqual(t["counts"]["normal"], 3)
        self.assertEqual(t["flagged_rows"], 0)
        self.assertEqual(r["merkle_leaf_count"], 1)

    def test_sparse_subnormal_row_flagged(self):
        # [4, 200]: row 1 carries exactly one subnormal -> flagged; row 3 is
        # too dense (3 subs > (200-1)//100), row 2 has a normal -> clean
        cols = 200
        rows = [[0] * cols for _ in range(4)]
        rows[1][7] = 0x0001                      # one +sub
        rows[2][0] = 0x0001
        rows[2][1] = 0x3F80                      # a normal: not flagged
        rows[3][0] = rows[3][1] = rows[3][2] = 0x0002
        r = self._run([("w", "BF16", [4, cols], make_rows(rows))])
        t = r["tensors"][0]
        self.assertFalse(r["ok"])
        self.assertEqual(t["flagged_rows"], 1)
        self.assertEqual(t["rows_with_sub"], 3)
        self.assertEqual(t["hits"], [{"row": 1, "nonzero": 1,
                                      "sub_min": 1, "run": 1}])
        kinds = [f["kind"] for f in r["findings"]]
        self.assertEqual(kinds, ["float-subnormal-row"])

    def test_inf_nan_findings(self):
        data = bf16(0x7F80, 0x7FC0, 0x3F80, 0x0000)
        r = self._run([("w", "BF16", [4], data)])
        kinds = sorted(f["kind"] for f in r["findings"])
        self.assertEqual(kinds, ["float-inf", "float-nan"])
        self.assertFalse(r["ok"])

    def test_non_16bit_dtype_skipped(self):
        data = struct.pack("<2f", 1.0, 2.0)
        r = self._run([("w", "F32", [2], data)])
        self.assertFalse(r["tensors"][0]["audited"])
        self.assertTrue(r["ok"])  # un-audited dtype is not itself a finding

    def test_gate_down_pairing(self):
        cols = 4
        gate_rows = [[0] * cols, [0x0001] + [0] * (cols - 1)]
        down_rows = [[0] * 2 for _ in range(cols)]
        r = self._run([
            ("blk.0.ffn_gate_proj.weight", "BF16", [2, cols],
             make_rows(gate_rows)),
            ("blk.0.ffn_down_proj.weight", "BF16", [cols, 2],
             make_rows(down_rows)),
        ])
        g = next(t for t in r["tensors"] if "gate" in t["name"])
        self.assertEqual(g["pair"]["pair"], "ok")
        # cols=4 -> (4-1)//100 == 0 -> nonzero=1 > 0, so no flag
        self.assertEqual(g["flagged_rows"], 0)

    def test_gate_pair_shape_mismatch(self):
        r = self._run([
            ("blk.0.ffn_gate_proj.weight", "BF16", [2, 4],
             bf16(*([0] * 8))),
            ("blk.0.ffn_down_proj.weight", "BF16", [3, 3],
             bf16(*([0] * 9))),
        ])
        g = next(t for t in r["tensors"] if "gate" in t["name"])
        self.assertEqual(g["pair"]["pair"], "shape")


# The audit as it ran before it classified whole chunks: every element
# decoded and classified one at a time. The chunk classifier has to give
# the same counts and the same rows.
def _ref_is_sub(is_f16, b):
    if is_f16:
        return (b & 0x7C00) == 0 and (b & 0x3FF) != 0
    return (b & 0x7F80) == 0 and (b & 0x7F) != 0


def _ref_segment(is_f16, elems, counts):
    seg = fa._new_row()
    c = fa._classify_counts(is_f16, elems)
    for k in fa._COUNTS:
        counts[k] += c[k]
    seg["sub"] = c["sub_pos"] + c["sub_neg"]
    seg["sub_min"] = c["sub_min"]
    seg["normal"], seg["high"] = c["normal"], c["high"]
    seg["inf"], seg["nan"] = c["inf"], c["nan"]
    seg["len"] = len(elems)
    seg["nonzero"] = seg["len"] - c["zero_pos"] - c["zero_neg"]
    if seg["sub"] == seg["len"]:
        seg["pre"] = seg["suf"] = seg["run"] = seg["len"]
    elif seg["sub"]:
        cur = 0
        for b in elems:
            if not _ref_is_sub(is_f16, b):
                break
            cur += 1
        seg["pre"] = cur
        cur = 0
        for b in elems:
            cur = cur + 1 if _ref_is_sub(is_f16, b) else 0
            seg["run"] = max(seg["run"], cur)
        seg["suf"] = cur
    return seg


def _ref_tensor_data(is_f16, cols, elem_iter):
    counts = {k: 0 for k in fa._COUNTS}
    out = {"rows_with_sub": 0, "flagged": 0, "rows_done": 0, "hits": []}
    pos = 0
    cur = fa._new_row()
    cur_open = False
    for elems in elem_iter:
        n = len(elems)
        i = 0
        while i < n:
            if not cols:
                _ref_segment(is_f16, elems[i:n], counts)
                pos += n - i
                i = n
                continue
            row = pos // cols
            off = pos % cols
            k = min(cols - off, n - i)
            if not cur_open:
                cur_open = True
                cur = fa._new_row()
            fa._row_join(cur, _ref_segment(is_f16, elems[i:i + k], counts))
            pos += k
            i += k
            if off + k == cols:
                fa._row_close(cols, row, cur, out)
                cur_open = False
    if cur_open:
        raise fa.AuditError("truncated tensor data (row left open)")
    return counts, out


# class id -> the counts one such element adds
_ID_KEYS = (("normal",), ("normal", "high"), ("zero_pos",), ("zero_neg",),
            ("sub_pos",), ("sub_neg",), ("sub_pos", "sub_min"),
            ("sub_neg", "sub_min"), ("inf",), ("nan",))

# values on every class boundary
_EDGE = {
    True: (0x0000, 0x8000, 0x0001, 0x8001, 0x0002, 0x03FF, 0x83FF, 0x0400,
           0x8400, 0x7800, 0x7BFF, 0xFBFF, 0x77FF, 0x7C00, 0xFC00, 0x7C01,
           0xFE00, 0x7FFF, 0x3C00, 0xBC00, 0x0100, 0x0200, 0x0300),
    False: (0x0000, 0x8000, 0x0001, 0x8001, 0x0002, 0x007F, 0x807F, 0x0080,
            0x8080, 0x00FF, 0x0100, 0x7E00, 0x7E7F, 0x7E80, 0xFE80, 0x7EFF,
            0x7F00, 0x7F7F, 0x7F80, 0xFF80, 0x7F81, 0xFFFF, 0x3F80, 0xBF80,
            0x7DFF, 0x7D80),
}


def _values(rng, is_f16, n, kind, cols=0):
    edge = _EDGE[is_f16]
    subs = [v for v in edge if _ref_is_sub(is_f16, v)]
    one = 0x3C00 if is_f16 else 0x3F80
    if kind == "lonely":        # zero rows, most with one short subnormal run
        out = [0] * n
        for start in range(0, n, cols or n):
            if rng.random() < 0.7:
                at = start + rng.choice((0, (cols or n) - 2,
                                         rng.randrange(cols or n)))
                for j in range(at, min(at + rng.randrange(1, 3), n)):
                    out[j] = rng.choice(subs)
        return out
    if kind == "uniform":
        return [rng.randrange(65536) for _ in range(n)]
    if kind == "edge":
        return [rng.choice(edge) for _ in range(n)]
    if kind == "weights":       # normals with a few of everything else
        return [one | rng.randrange(0x80) if rng.random() < 0.97
                else rng.choice(edge) for _ in range(n)]
    if kind == "zeros":
        return [0] * n
    if kind == "subs":
        return [rng.choice(subs) for _ in range(n)]
    out = []                    # "sparse": zeros with short subnormal runs
    while len(out) < n:
        if rng.random() < 0.02:
            out.extend(rng.choice(subs) for _ in range(rng.randrange(1, 5)))
        else:
            out.extend([rng.choice((0x0000, 0x8000))] * rng.randrange(1, 40))
    return out[:n]


def _split(raw, sizes):
    pos, k = 0, 0
    while pos < len(raw):
        step = sizes[k % len(sizes)] * 2
        yield raw[pos:pos + step]
        pos += step
        k += 1


class ChunkClassifier(unittest.TestCase):
    def test_every_bit_pattern_classifies_as_the_element_loop(self):
        # one high byte at a time, so a high byte that settles its element
        # alone and one that needs the low byte are each seen on their own
        for is_f16 in (True, False):
            for hb in range(256):
                vals = [hb << 8 | lb for lb in range(256)]
                ids = fa._classes_of(is_f16, struct.pack("<256H", *vals))
                for b, cid in zip(vals, ids):
                    want = fa._classify_counts(is_f16, (b,))
                    got = {k: int(k in _ID_KEYS[cid]) for k in fa._COUNTS}
                    if got != want:
                        self.fail(f"f16={is_f16} bits=0x{b:04X}: {got}")

    def test_row_pieces_match_the_element_loop(self):
        # every placement of up to two subnormals in 18 elements (few: they
        # are walked) and every subnormal pattern of 9 (many: the runs are
        # measured between the gaps), cut out of a chunk whose neighbouring
        # elements are subnormal too
        few = [set(c) for k in range(3) for c in combinations(range(18), k)]
        many = [{i for i, bit in enumerate(bits) if bit}
                for bits in product((0, 1), repeat=9)]
        for is_f16 in (True, False):
            for size, patterns in ((18, few), (9, many)):
                for fill in (0x0000, 0x3C00 if is_f16 else 0x3F80):
                    for at in patterns:
                        vals = [1] * 3 + [1 if i in at else fill
                                          for i in range(size)] + [1] * 2
                        ids = fa._classes_of(is_f16, make_rows([vals]))
                        got = fa._row_piece(ids, ids.translate(fa._SUB_MARK),
                                            3, 3 + size)
                        want = _ref_segment(is_f16, tuple(vals[3:3 + size]),
                                            {k: 0 for k in fa._COUNTS})
                        self.assertEqual(got, want, (is_f16, fill, sorted(at)))

    def test_streamed_tensors_match_the_element_loop(self):
        rng = random.Random(206)
        flagged = with_sub = truncated = 0
        for is_f16 in (True, False):
            for kind in ("uniform", "edge", "weights", "sparse", "lonely",
                         "zeros", "subs"):
                for cols in (0, 1, 3, 16, 101, 257):
                    vals = _values(rng, is_f16, (cols or 97) * 40, kind, cols)
                    for cut in ((0, 1) if cols > 1 else (0,)):
                        raw = make_rows([vals[:len(vals) - cut]])
                        for sizes in ((1 << 20,), (5,), ((cols or 13) + 1,),
                                      (3, 250, 1, 77)):
                            where = (is_f16, kind, cols, cut, sizes)
                            ref = (_elems(c) for c in _split(raw, sizes))
                            if cut:     # the last row is left open
                                truncated += 1
                                with self.assertRaises(fa.AuditError):
                                    _ref_tensor_data(is_f16, cols, ref)
                                with self.assertRaises(fa.AuditError):
                                    fa._audit_tensor_data(
                                        is_f16, cols, _split(raw, sizes))
                                continue
                            want = _ref_tensor_data(is_f16, cols, ref)
                            got = fa._audit_tensor_data(
                                is_f16, cols, _split(raw, sizes))
                            self.assertEqual(got, want, where)
                            flagged += want[1]["flagged"]
                            with_sub += want[1]["rows_with_sub"]
        # the grid has to reach the row logic it is here to compare
        self.assertGreater(flagged, 200)
        self.assertGreater(with_sub, 3000)
        self.assertGreater(truncated, 100)

    def test_report_does_not_depend_on_the_chunk_size(self):
        rng = random.Random(7)
        d = Path(tempfile.mkdtemp())
        p = write_st(d / "model.safetensors", [
            ("a.weight", "BF16", [9, 257],
             make_rows([_values(rng, False, 9 * 257, "sparse")])),
            ("b.weight", "F16", [33, 16],
             make_rows([_values(rng, True, 33 * 16, "edge")])),
            ("c.weight", "F16", [5, 3, 7],
             make_rows([_values(rng, True, 105, "uniform")])),
        ])
        whole = fa.audit(p)
        self.assertGreater(whole["tensors"][0]["flagged_rows"], 0)
        for size in (2, 10, 34, 4096):
            with patch.object(fa, "CHUNK_BYTES", size):
                self.assertEqual(fa.audit(p), whole, size)


class Merkle(unittest.TestCase):
    def test_leaf_and_root_match_spec(self):
        # leaf = SHA256("mr-leaf-v1" 00 shard 00 name 00 dtype 00 csv 00 dig)
        digest = bytes(range(32))
        leaf = fa._tree_leaf("s.safetensors", "w", "BF16", "2,2", digest)
        want = hashlib.sha256(
            b"mr-leaf-v1\x00" + b"s.safetensors\x00" + b"w\x00" +
            b"BF16\x00" + b"2,2\x00" + digest).hexdigest()
        self.assertEqual(leaf.hex(), want)

    def test_node_pairs_odd_with_itself(self):
        a, b, c = (hashlib.sha256(bytes([i])).digest() for i in range(3))
        # 3 leaves: (a,b) -> n1, (c,c) -> n2, root = node(n1,n2)
        n1 = hashlib.sha256(b"mr-node-v1\x00" + a + b).digest()
        n2 = hashlib.sha256(b"mr-node-v1\x00" + c + c).digest()
        want = hashlib.sha256(b"mr-node-v1\x00" + n1 + n2).hexdigest()
        self.assertEqual(fa._tree_root([a, b, c]), want)

    def test_empty_tree(self):
        self.assertEqual(fa._tree_root([]),
                         hashlib.sha256(b"mr-empty-v1").hexdigest())

    def test_single_leaf_is_root(self):
        leaf = hashlib.sha256(b"x").digest()
        self.assertEqual(fa._tree_root([leaf]), leaf.hex())


class IncludeConfigs(unittest.TestCase):
    def test_configs_folded_and_weight_file_flagged(self):
        d = Path(tempfile.mkdtemp())
        write_st(d / "model.safetensors",
                 [("w", "BF16", [2], bf16(0x3F80, 0x4000))])
        (d / "config.json").write_text('{"architectures": ["X"]}')
        (d / "legacy.bin").write_bytes(b"weights!")
        r = fa.audit(d, include_configs=True)
        self.assertFalse(r["ok"])
        kinds = [f["kind"] for f in r["findings"]]
        self.assertIn("unexpected-weight-file", kinds)
        self.assertEqual(len(r["config_files"]), 1)
        self.assertEqual(r["config_files"][0]["file"], "config.json")
        # bundle = tensor leaves + config leaves, same fold
        self.assertEqual(r["bundle_merkle_leaf_count"],
                         r["merkle_leaf_count"] + 1)
        self.assertNotEqual(r["bundle_merkle_root_sha256"],
                            r["merkle_root_sha256"])

    def test_include_configs_rejects_single_file(self):
        d = Path(tempfile.mkdtemp())
        p = write_st(d / "s.safetensors", [("w", "BF16", [1], bf16(0))])
        with self.assertRaises(fa.AuditError):
            fa.audit(p, include_configs=True)


# ---------------------------------------------------------------- metal cert

AIR_CLEAN = """
@desc = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 16, i32 32, i32 16, i8 0, i8 1, i8 0, i32 1 }

define void @kernel(float %x) #0 {
entry:
  %a = fadd float %x, 1.000000e+00
  %b = call float @llvm.fma.f32(float %a, float %x, float %x)
  ret void
}

declare float @llvm.fma.f32(float, float, float)

attributes #0 = { "unsafe-fp-math"="false" }

!air.kernel = !{!0}
!0 = !{void (float)* @kernel}
!air.compile_options = !{!1}
!1 = !{!"air.compile.fast_math_disable"}
"""

AIR_DIRTY = """
define void @kernel(float %x) {
entry:
  %a = fadd fast float %x, 1.000000e+00
  %b = call float @llvm.fmuladd.f32(float %a, float %x, float %x)
  %c = call float @air.fast_exp.f32(float %b)
  ret void
}
"""

AIR_NAX_RELAXED = """
@desc = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1 }
"""


class AirCert(unittest.TestCase):
    def test_clean_passes(self):
        r = ac.audit_ir(AIR_CLEAN, source="clean.ll")
        self.assertTrue(r["ok"], r["findings"])
        self.assertEqual(r["kernels"], ["kernel"])
        self.assertEqual(r["fast_math"]["fmf_flagged_instructions"], 0)
        self.assertEqual(r["nax"]["relaxed_in_descriptor"], [0])

    def test_dirty_flags_everything(self):
        r = ac.audit_ir(AIR_DIRTY, source="dirty.ll")
        self.assertFalse(r["ok"])
        rules = {f["kind"] for f in r["findings"]}
        self.assertIn("fast_math_flag", rules)
        self.assertIn("implicit_contraction", rules)
        self.assertIn("air_fast_intrinsic", rules)
        # no air.compile_options metadata at all -> the disable marker
        # is missing, which upstream also fails closed on
        self.assertIn("compile_option_fast_math", rules)
        fmf = next(f for f in r["findings"] if f["kind"] == "fast_math_flag")
        self.assertEqual(fmf["line"], 4)
        self.assertIn("'fast'", fmf["detail"])

    def test_nax_relaxed_descriptor(self):
        r = ac.audit_ir(AIR_NAX_RELAXED, source="nax.ll")
        kinds = [f["kind"] for f in r["findings"]]
        self.assertIn("nax_relaxed_precision", kinds)
        self.assertEqual(r["nax"]["relaxed_in_descriptor"], [1])

    def test_fn_attribute_flagged(self):
        text = AIR_CLEAN.replace('"unsafe-fp-math"="false"',
                                 '"unsafe-fp-math"="true"')
        r = ac.audit_ir(text)
        self.assertIn("fast_math_fn_attribute",
                      {f["kind"] for f in r["findings"]})

    def test_missing_disable_marker_flagged(self):
        text = AIR_CLEAN.split("!air.compile_options")[0]
        r = ac.audit_ir(text)
        self.assertIn("compile_option_fast_math",
                      {f["kind"] for f in r["findings"]})

    def test_audit_ll_file_cli(self):
        d = Path(tempfile.mkdtemp())
        p = d / "k.ll"
        p.write_text(AIR_DIRTY)
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["xray", "--metal-air-cert", str(p)])
        self.assertEqual(ctx.exception.code, 1)
        p.write_text(AIR_CLEAN)
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["xray", "--metal-air-cert", str(p), "--json"])
        self.assertEqual(ctx.exception.code, 0)

    def test_metal_without_toolchain_errors(self):
        d = Path(tempfile.mkdtemp())
        p = d / "k.metal"
        p.write_text("kernel void k() {}")
        with patch.object(ac, "metal_toolchain", return_value=None):
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["xray", "--metal-air-cert", str(p)])
        self.assertEqual(ctx.exception.code, 2)


class FloatAuditCli(unittest.TestCase):
    def test_cli_exit_codes(self):
        d = Path(tempfile.mkdtemp())
        write_st(d / "m.safetensors", [("w", "BF16", [2], bf16(0x3F80, 0x4000))])
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["xray", "--stream-float-audit", str(d)])
        self.assertEqual(ctx.exception.code, 0)
        (d / "evil.gguf").write_bytes(b"GGUF")
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["xray", "--stream-float-audit", str(d),
                      "--include-configs"])
        self.assertEqual(ctx.exception.code, 1)

    def test_include_configs_requires_audit(self):
        with self.assertRaises(SystemExit):
            cli.main(["xray", "--include-configs"])


if __name__ == "__main__":
    unittest.main()
