import contextlib
import io
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import weights_audit as wa
from coreglass import xray


def _bf16_bits(v):
    """bf16 = the top two bytes of the fp32 encoding."""
    return int.from_bytes(struct.pack("<f", v)[2:4], "little")


def _write_safetensors(path, tensors):
    """Write a real safetensors file. tensors: {name: (dtype, shape, values)}."""
    header = {}
    blobs = []
    off = 0
    for name, (dtype, shape, values) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        assert n == len(values), name
        if dtype == "BF16":
            raw = struct.pack(f"<{n}H", *[_bf16_bits(v) for v in values])
        else:
            code = wa._DTYPES[dtype][0]
            raw = struct.pack(f"<{n}{code}", *values)
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    head = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def _uniform_rows(vocab, hidden, base=0.05):
    """Deterministic near-identical rows: row i is base*(1, 1.001^i-scaled)."""
    return [[base * (1.0 + i * 1e-5) for _ in range(hidden)]
            for i in range(vocab)]


def _flat(rows):
    return [v for row in rows for v in row]


def _alt_rows(vocab, hidden, base=0.06):
    """Rows in the alternating-sign direction: orthogonal to _uniform_rows."""
    return [[base * (1.0 + i * 1e-5) * (1.0 if j % 2 == 0 else -1.0)
             for j in range(hidden)] for i in range(vocab)]


class SafetensorsIndex(unittest.TestCase):
    def test_index_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.safetensors"
            _write_safetensors(p, {
                "model.embed_tokens.weight": ("F32", [4, 3],
                                              [1.0, 2.0, 3.0] * 4),
            })
            index, hlen, data_start = wa.safetensors_index(p)
            self.assertIn("model.embed_tokens.weight", index)
            meta = index["model.embed_tokens.weight"]
            self.assertEqual(meta["shape"], [4, 3])
            self.assertEqual(meta["dtype"], "F32")
            self.assertEqual(data_start, 8 + hlen)

    def test_index_skips_metadata_and_bad_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            _write_safetensors(p, {"t": ("F32", [1, 1], [0.0])})
            raw = p.read_bytes()
            hlen = struct.unpack("<Q", raw[:8])[0]
            header = json.loads(raw[8:8 + hlen])
            header["__metadata__"] = {"format": "pt"}
            header["bad"] = {"dtype": "F32"}
            head = json.dumps(header).encode()
            p.write_bytes(struct.pack("<Q", len(head)) + head + raw[8 + hlen:])
            index, _, _ = wa.safetensors_index(p)
            self.assertEqual(set(index), {"t"})

    def test_index_rejects_garbage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            p.write_bytes(b"not a safetensors file at all")
            with self.assertRaises(wa.AuditError):
                wa.safetensors_index(p)
            p.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
            with self.assertRaises(wa.AuditError):
                wa.safetensors_index(p)

    def test_row_values_f16_bf16_f32(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            vals = [0.5, -1.25, 3.0, 7.5]
            _write_safetensors(p, {
                "f16": ("F16", [1, 4], vals),
                "bf16": ("BF16", [1, 4], vals),
                "f32": ("F32", [1, 4], vals),
            })
            index, _, data_start = wa.safetensors_index(p)
            with open(p, "rb") as fh:
                f16 = wa._row_values(fh, data_start, index["f16"], 0)
                bf16 = wa._row_values(fh, data_start, index["bf16"], 0)
                f32 = wa._row_values(fh, data_start, index["f32"], 0)
            for got, want in zip(f32, vals):
                self.assertAlmostEqual(got, want)
            for got, want in zip(f16, vals):
                self.assertAlmostEqual(got, want, places=3)
            for got, want in zip(bf16, vals):
                self.assertAlmostEqual(got, want, places=2)


class RowStream(unittest.TestCase):
    """`_row_stream` / `_row_stats` / `_row_cosines` vs the per-row path."""

    def _ref_stats(self, path, meta, data_start):
        norms = []
        with open(path, "rb") as fh:
            for i in range(meta["shape"][0]):
                row = wa._row_values(fh, data_start, meta, i)
                norms.append(math.sqrt(sum(v * v for v in row)))
        return norms

    def _ref_cosines(self, a, b):
        (pa, _na, ma, sa), (pb, _nb, mb, sb) = a, b
        out = []
        with open(pa, "rb") as fa, open(pb, "rb") as fb:
            for i in range(ma["shape"][0]):
                ra = wa._row_values(fa, sa, ma, i)
                rb = wa._row_values(fb, sb, mb, i)
                dot = sum(x * y for x, y in zip(ra, rb))
                na_ = math.sqrt(sum(x * x for x in ra))
                nb_ = math.sqrt(sum(y * y for y in rb))
                out.append(dot / (na_ * nb_) if na_ > 0 and nb_ > 0 else None)
        return out

    def test_stream_matches_row_values(self):
        # vocab spans several _ROW_BLOCK chunks when the block size is shrunk
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            rows = _alt_rows(24, 7)
            _write_safetensors(p, {"t": ("F32", [24, 7], _flat(rows))})
            index, _, ds = wa.safetensors_index(p)
            meta = index["t"]
            old = wa._ROW_BLOCK
            wa._ROW_BLOCK = 3 * 7 * 4 + 1  # not row-aligned: forces small reads
            try:
                with open(p, "rb") as fh:
                    got = list(wa._row_stream(fh, ds, meta))
            finally:
                wa._ROW_BLOCK = old
            self.assertEqual(len(got), 24)
            for i, row in enumerate(got):
                for got_v, want_v in zip(row, rows[i]):
                    self.assertAlmostEqual(got_v, want_v)

    def test_row_stream_bf16_non_native_byteorder_expands_to_float(self):
        """On a big-endian host the BF16 path must expand via struct, not
        unpack raw u16 bit patterns: words 0x3f80/0xbf80 read as (1.0, -1.0)."""
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            rows = [[1.0, -1.0, 2.0], [0.5, -0.5, 0.25]]
            _write_safetensors(p, {"t": ("BF16", [2, 3], _flat(rows))})
            index, _, ds = wa.safetensors_index(p)
            meta = index["t"]
            with open(p, "rb") as fh, mock.patch("sys.byteorder", "big"):
                got = list(wa._row_stream(fh, ds, meta))
            for i, row in enumerate(got):
                for got_v, want_v in zip(row, rows[i]):
                    self.assertAlmostEqual(got_v, want_v, places=2)

    def test_stats_match_per_row_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            for dtype, places in (("F32", 12), ("F16", 3), ("BF16", 2),
                                  ("F64", 12)):
                rows = _alt_rows(17, 9)
                _write_safetensors(p, {"t": (dtype, [17, 9], _flat(rows))})
                index, _, ds = wa.safetensors_index(p)
                meta = index["t"]
                got = wa._row_stats(p, "t", meta, ds)
                want = self._ref_stats(p, meta, ds)
                for g, w in zip(got, want):
                    self.assertAlmostEqual(g, w, places=places)

    def test_cosines_match_per_row_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            pa, pb = Path(tmp) / "a.safetensors", Path(tmp) / "b.safetensors"
            embed, lm = _uniform_rows(20, 8), _alt_rows(20, 8, base=0.07)
            lm[3] = list(embed[3])  # identical direction: cos = 1.0
            _write_safetensors(pa, {"e": ("F32", [20, 8], _flat(embed))})
            _write_safetensors(pb, {"u": ("F32", [20, 8], _flat(lm))})
            ia, _, sa = wa.safetensors_index(pa)
            ib, _, sb = wa.safetensors_index(pb)
            a, b = (pa, "e", ia["e"], sa), (pb, "u", ib["u"], sb)
            want = self._ref_cosines(a, b)
            standalone = wa._row_cosines(a, b)
            norms_a = wa._row_stats(pa, "e", ia["e"], sa)
            norms_b = wa._row_stats(pb, "u", ib["u"], sb)
            reused = wa._row_cosines(a, b, norms_a, norms_b)
            for g1, g2, w in zip(standalone, reused, want):
                self.assertAlmostEqual(g1, w, places=12)
                self.assertAlmostEqual(g2, w, places=12)
            self.assertAlmostEqual(standalone[3], 1.0, places=12)

    def test_stream_short_read_is_audit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            _write_safetensors(p, {"t": ("F32", [10, 8], [0.5] * 80)})
            p.write_bytes(p.read_bytes()[:-9])  # truncate the payload
            index, _, ds = wa.safetensors_index(p)
            with open(p, "rb") as fh:
                with self.assertRaises(wa.AuditError):
                    list(wa._row_stream(fh, ds, index["t"]))

    def test_stream_rejects_unsupported_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            _write_safetensors(p, {"t": ("F32", [2, 2], [1.0] * 4)})
            index, _, ds = wa.safetensors_index(p)
            meta = dict(index["t"], dtype="F8_E4M3")
            with open(p, "rb") as fh:
                with self.assertRaises(wa.AuditError):
                    list(wa._row_stream(fh, ds, meta))


class Provenance(unittest.TestCase):
    def test_scan_hashes_and_ignores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.safetensors").write_bytes(b"weights-bytes")
            (root / "README.md").write_text("not weights")
            (root / "model.safetensors.index.json").write_text("{}")
            entries = {e["path"]: e for e in wa.scan_weights(root)}
            self.assertEqual(set(entries),
                             {"a.safetensors", "model.safetensors.index.json"})
            self.assertEqual(entries["a.safetensors"]["sha256"],
                             wa.sha256_of(root / "a.safetensors"))
            self.assertIsNone(entries["a.safetensors"].get("lfs_oid"))

    def test_lfs_pointer_recorded_as_pointer(self):
        oid = "a" * 64
        pointer = ("version https://git-lfs.github.com/spec/v1\n"
                   f"oid sha256:{oid}\nsize 12345\n").encode()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "big.safetensors").write_bytes(pointer)
            entries = wa.scan_weights(root)
            self.assertEqual(len(entries), 1)
            e = entries[0]
            self.assertIsNone(e["sha256"])
            self.assertEqual(e["lfs_oid"], oid)

    def test_diff_dir_to_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            cur = Path(tmp) / "cur"
            base.mkdir()
            cur.mkdir()
            (base / "same.safetensors").write_bytes(b"same")
            (base / "old.safetensors").write_bytes(b"v1")
            (base / "gone.safetensors").write_bytes(b"bye")
            (cur / "same.safetensors").write_bytes(b"same")
            (cur / "old.safetensors").write_bytes(b"v2-changed")
            (cur / "new.safetensors").write_bytes(b"hi")
            rows, counts = wa.provenance_diff(cur, base)
            status = {r["path"]: r["status"] for r in rows}
            self.assertEqual(status["same.safetensors"], "identical")
            self.assertEqual(status["old.safetensors"], "changed")
            self.assertEqual(status["new.safetensors"], "added")
            self.assertEqual(status["gone.safetensors"], "removed")
            self.assertEqual(counts["identical"], 1)
            self.assertEqual(counts["changed"], 1)

    def test_diff_against_saved_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            cur = Path(tmp) / "cur"
            base.mkdir()
            cur.mkdir()
            (base / "w.bin").write_bytes(b"blob")
            (cur / "w.bin").write_bytes(b"blob")
            mpath = Path(tmp) / "manifest.json"
            mpath.write_text(json.dumps(wa.manifest(base)))
            rows, counts = wa.provenance_diff(cur, mpath)
            self.assertEqual(counts, {"identical": 1})

    def test_diff_lfs_pointer_vs_baseline_oid(self):
        oid = "b" * 64
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            cur = Path(tmp) / "cur"
            base.mkdir()
            cur.mkdir()
            # baseline manifest claims the payload sha; checkout has the pointer
            mpath = Path(tmp) / "m.json"
            mpath.write_text(json.dumps({
                "schema": wa.MANIFEST_SCHEMA,
                "files": [{"path": "w.safetensors", "bytes": 9,
                           "sha256": oid}],
            }))
            (cur / "w.safetensors").write_bytes(
                b"version https://git-lfs.github.com/spec/v1\n"
                + f"oid sha256:{oid}\nsize 9\n".encode())
            rows, _ = wa.provenance_diff(cur, mpath)
            self.assertEqual(rows[0]["status"], "lfs-pointer")

    def test_diff_rejects_non_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cur"
            root.mkdir()
            bad = Path(tmp) / "x.json"
            bad.write_text("{}")
            with self.assertRaises(wa.AuditError):
                wa.provenance_diff(root, bad)

    def test_diff_rejects_broken_baseline_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cur"
            root.mkdir()
            bad = Path(tmp) / "x.json"
            bad.write_bytes(b"{not json")
            with self.assertRaises(wa.AuditError):
                wa.provenance_diff(root, bad)
            missing = Path(tmp) / "gone.json"
            with self.assertRaises(wa.AuditError):
                wa.provenance_diff(root, missing)
            bad.write_bytes(b"\xff\xfe\x00 not utf8")
            with self.assertRaises(wa.AuditError):
                wa.provenance_diff(root, bad)


class RobustOutliers(unittest.TestCase):
    def test_flags_deviant_rows(self):
        values = [1.0] * 50 + [1.0 + 1e-9, 5.0]
        med, mad, rows = wa._robust_outliers(values, z_min=3.0)
        self.assertEqual(med, 1.0)
        idx = {r["index"] for r in rows}
        self.assertIn(51, idx)  # the 5.0 row

    def test_degenerate_mad_zero(self):
        med, mad, rows = wa._robust_outliers([2.0] * 10 + [2.5], z_min=6.0)
        self.assertEqual(mad, 0.0)
        self.assertEqual(len(rows), 1)
        self.assertTrue(math.isinf(rows[0]["z"]))

    def test_clean_distribution_flags_nothing(self):
        med, mad, rows = wa._robust_outliers([1.0, 1.1, 0.9, 1.05, 0.95], 6.0)
        self.assertEqual(rows, [])


class BoundaryAudit(unittest.TestCase):
    def _model(self, root, vocab=16, hidden=8, embed_rows=None, lm_rows=None):
        embed_rows = embed_rows or _uniform_rows(vocab, hidden)
        tensors = {"model.embed_tokens.weight": ("F32", [vocab, hidden],
                                                 _flat(embed_rows))}
        if lm_rows is not None:
            tensors["lm_head.weight"] = ("F32", [vocab, hidden], _flat(lm_rows))
        _write_safetensors(Path(root) / "model.safetensors", tensors)

    def test_clean_model_flags_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._model(tmp, lm_rows=_alt_rows(16, 8, base=0.06))
            out = wa.boundary_audit(tmp)
            self.assertTrue(out["embedding"]["present"])
            self.assertTrue(out["unembedding"]["present"])
            self.assertEqual(out["flagged"], [])

    def test_row_norm_outlier_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = _uniform_rows(16, 8)
            rows[7] = [50.0] * 8  # one poisoned row
            self._model(tmp, embed_rows=rows)
            out = wa.boundary_audit(tmp)
            hits = [f for f in out["flagged"]
                    if f["kind"] == "row-norm" and f["index"] == 7]
            self.assertTrue(hits)
            self.assertGreater(hits[0]["value"], 10)

    def test_sibling_cosine_abs_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            embed = _uniform_rows(16, 8)
            lm = _alt_rows(16, 8, base=0.07)
            # row 3: identical direction -> cos = 1.0, a hard flag
            lm[3] = list(embed[3])
            self._model(tmp, embed_rows=embed, lm_rows=lm)
            out = wa.boundary_audit(tmp)
            sc = out["sibling_cosine"]
            self.assertIn(3, {r["index"] for r in sc["abs_flagged"]})
            kinds = {f["kind"] for f in out["flagged"]}
            self.assertIn("cosine-abs", kinds)

    def test_sibling_skipped_when_tied(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._model(tmp, lm_rows=None)  # no lm_head: tied embeddings
            out = wa.boundary_audit(tmp)
            self.assertTrue(out["embedding"]["present"])
            self.assertFalse(out["unembedding"]["present"])
            self.assertIn("no unembedding", out["sibling_cosine"]["skipped"])

    def test_sibling_skipped_on_shape_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            embed = _uniform_rows(16, 8)
            lm = _uniform_rows(16, 4)  # different hidden dim
            tensors = {
                "model.embed_tokens.weight": ("F32", [16, 8], _flat(embed)),
                "lm_head.weight": ("F32", [16, 4], _flat(lm)),
            }
            _write_safetensors(Path(tmp) / "model.safetensors", tensors)
            out = wa.boundary_audit(tmp)
            self.assertIn("shape mismatch", out["sibling_cosine"]["skipped"])

    def test_no_boundary_tensors_is_honest(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_safetensors(Path(tmp) / "m.safetensors",
                               {"layers.0.mlp.weight": ("F32", [4, 4],
                                                        [0.1] * 16)})
            out = wa.boundary_audit(tmp)
            self.assertFalse(out["embedding"]["present"])
            self.assertEqual(out["flagged"], [])

    def test_multishard_and_nested_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "snapshots" / "rev1"
            snap.mkdir(parents=True)
            _write_safetensors(snap / "model-00001.safetensors",
                               {"model.embed_tokens.weight":
                                ("F32", [16, 8], _flat(_uniform_rows(16, 8)))})
            _write_safetensors(snap / "model-00002.safetensors",
                               {"lm_head.weight":
                                ("F32", [16, 8],
                                 _flat(_alt_rows(16, 8, base=0.06)))})
            out = wa.boundary_audit(tmp)
            self.assertTrue(out["embedding"]["present"])
            self.assertTrue(out["unembedding"]["present"])


class AuditReport(unittest.TestCase):
    def test_audit_schema_and_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_safetensors(Path(tmp) / "model.safetensors", {
                "model.embed_tokens.weight": ("F32", [8, 4],
                                              _flat(_uniform_rows(8, 4))),
            })
            report = wa.audit(tmp)
            self.assertEqual(report["schema"], wa.AUDIT_SCHEMA)
            self.assertEqual(len(report["weights"]["files"]), 1)
            text = wa.audit_text(report)
            self.assertIn("weights audit:", text)
            self.assertIn("embedding:", text)

    def test_audit_requires_dir(self):
        with self.assertRaises(wa.AuditError):
            wa.audit("/nonexistent-dir-for-test")


class SplitKTrace(unittest.TestCase):
    GEMM = {"name": "sm90_xmma_gemm_f16f16_splitK4", "kind": "gemm",
            "split_k": 4}
    MEMSET = {"name": "Memset (Device)", "kind": "memset"}
    COPY = {"name": "Memcpy DtoD", "kind": "memcpy"}

    def test_injections_pairs_adjacent_only(self):
        hits = xray.splitk_injections([self.COPY, self.MEMSET, self.GEMM])
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0], 2)
        # non-adjacent memset does not pair
        hits = xray.splitk_injections([self.MEMSET, self.COPY, self.GEMM])
        self.assertEqual(hits, [])
        # memset before a non-split gemm does not pair
        hits = xray.splitk_injections(
            [self.MEMSET, {"name": "sgemm_32x32", "kind": "gemm"}])
        self.assertEqual(hits, [])
        # memset before split_k=1 does not pair
        hits = xray.splitk_injections(
            [self.MEMSET, {"name": "gemm", "kind": "gemm", "split_k": 1}])
        self.assertEqual(hits, [])

    def test_split_k_from_name_when_field_absent(self):
        gemm = {"name": "nvjet_tst_128x128_splitK8"}
        self.assertEqual(xray._gemm_split_k(gemm), 2)
        self.assertEqual(xray._gemm_split_k({"name": "nvjet_tst_128x128"}), 0)
        self.assertEqual(xray._gemm_split_k(
            {"name": "cutlass_gemm", "splitK": 16}), 16)
        self.assertEqual(xray._gemm_split_k(
            {"name": "matmul", "split_k": True}), 0)  # bool is not a factor

    def test_memset_classification(self):
        self.assertTrue(xray._is_memset_launch({"kind": "memset"}))
        self.assertTrue(xray._is_memset_launch({"name": "Memset (Device)"}))
        self.assertFalse(xray._is_memset_launch({"name": "gemm"}))

    def _receipt(self, ranks):
        return {"schema": "coreglass/splitk-trace/v1", "ranks": ranks}

    def test_consensus_flag(self):
        kernels = [self.MEMSET, self.GEMM]
        rec = self._receipt([{"rank": i, "kernels": kernels}
                             for i in range(4)])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.json"
            p.write_text(json.dumps(rec))
            out = xray.parse(p)
        self.assertEqual(out["kind"], "splitk-trace")
        self.assertEqual(out["meta"]["injected_ranks"], 4)
        self.assertTrue(any("TP-consensus" in f for f in out["flags"]))

    def test_divergent_flag(self):
        injected = [self.MEMSET, self.GEMM]
        clean = [self.COPY, {"name": "sgemm", "kind": "gemm"}]
        rec = self._receipt([
            {"rank": 0, "kernels": injected},
            {"rank": 1, "kernels": clean},
            {"rank": 2, "kernels": injected},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.json"
            p.write_text(json.dumps(rec))
            out = xray.parse(p)
        self.assertEqual(out["meta"]["injected_ranks"], 2)
        self.assertTrue(any("divergent" in f for f in out["flags"]))
        self.assertFalse(any("TP-consensus" in f for f in out["flags"]))

    def test_clean_trace_flags_nothing(self):
        rec = self._receipt([
            {"rank": 0, "kernels": [self.COPY,
                                    {"name": "gemm", "kind": "gemm",
                                     "split_k": 1}]},
            {"rank": 1, "kernels": [self.COPY]},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.json"
            p.write_text(json.dumps(rec))
            out = xray.parse(p)
        self.assertEqual(out["flags"], [])
        self.assertEqual(out["meta"]["kernels_scanned"], 3)

    def test_single_rank_shorthand(self):
        rec = {"schema": "coreglass/splitk-trace/v1",
               "kernels": [self.MEMSET, self.GEMM]}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.json"
            p.write_text(json.dumps(rec))
            out = xray.parse(p)
        self.assertEqual(out["meta"]["ranks"], 1)
        self.assertTrue(any("TP-consensus" in f for f in out["flags"]))


class Cli(unittest.TestCase):
    def test_audit_weights_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_safetensors(Path(tmp) / "model.safetensors", {
                "model.embed_tokens.weight": ("F32", [8, 4],
                                              _flat(_uniform_rows(8, 4))),
                "lm_head.weight": ("F32", [8, 4],
                                   _flat(_alt_rows(8, 4, base=0.06))),
            })
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli.main(["xray", "--audit-weights", tmp, "--json"])
            doc = json.loads(buf.getvalue())
            self.assertEqual(doc["schema"], wa.AUDIT_SCHEMA)
            self.assertTrue(doc["boundary"]["unembedding"]["present"])

    def test_audit_weights_text_and_manifest_emit(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_safetensors(Path(tmp) / "m.safetensors", {
                "model.embed_tokens.weight": ("F32", [8, 4],
                                              _flat(_uniform_rows(8, 4))),
            })
            mpath = Path(tmp) / "m.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli.main(["xray", "--audit-weights", tmp,
                          "--audit-emit-manifest", str(mpath)])
            self.assertIn("weights audit:", buf.getvalue())
            doc = json.loads(mpath.read_text())
            self.assertEqual(doc["schema"], wa.MANIFEST_SCHEMA)

    def test_audit_weights_baseline_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            cur = Path(tmp) / "cur"
            base.mkdir()
            cur.mkdir()
            (base / "w.bin").write_bytes(b"original")
            (cur / "w.bin").write_bytes(b"tampered")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli.main(["xray", "--audit-weights", str(cur),
                          "--audit-baseline", str(base), "--json"])
            doc = json.loads(buf.getvalue())
            self.assertEqual(doc["provenance"]["counts"]["changed"], 1)

    def test_audit_weights_rejects_receipt_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "r.json"
            p.write_text("{}")
            with self.assertRaises(SystemExit):
                cli.main(["xray", str(p), "--audit-weights", tmp])
            with self.assertRaises(SystemExit):
                cli.main(["xray", "--audit-weights", tmp,
                          "--ci-gate", "10"])

    def test_audit_weights_missing_dir_errors(self):
        with self.assertRaises(SystemExit):
            cli.main(["xray", "--audit-weights",
                      "/nonexistent-dir-for-test"])


if __name__ == "__main__":
    unittest.main()
