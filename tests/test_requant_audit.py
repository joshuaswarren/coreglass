"""requant-audit: every test injects a requantization and expects it caught, or leaves it out and expects silence
(Workbook #332)."""

import hashlib
import io
import json
import math
import random
import struct
import unittest
from contextlib import redirect_stderr, redirect_stdout
from itertools import combinations, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import __main__ as cli
from coreglass import batch_parity as bp
from coreglass import requant_audit as ra

F32, Q8_0, Q4_K, IQ4_NL, IQ4_XS = 0, 8, 12, 20, 23
KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)  # ggml-quants.c


def nearest(x):
    """Round half away from zero, as roundf does. Python's round() goes to even and would leave its own pattern."""
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def quantize(values, bits):
    """Codes and scale of a symmetric quantizer that maps the largest magnitude to the top code."""
    top = (1 << (bits - 1)) - 1
    scale = (max(abs(v) for v in values) or 1.0) / top
    return [nearest(v / scale) for v in values], scale


def requantize(values, source_bits, bits=8):
    """The fault: quantize to source_bits, decode, and quantize the decoded values to `bits`."""
    codes, scale = quantize(values, source_bits)
    return quantize([c * scale for c in codes], bits)[0]


def rescale(values, ratio, bits=8):
    """The fault within one width: codes written at one scale, read back, and written at scale / ratio."""
    top = (1 << (bits - 1)) - 1
    return [max(-top, min(top, nearest(c * ratio))) for c in quantize(values, bits)[0]]


def draw(rng, kind, count):
    if kind == "gauss":
        return [rng.gauss(0, 1) for _ in range(count)]
    if kind == "uniform":
        return [rng.uniform(-1, 1) for _ in range(count)]
    if kind == "heavy":  # Cauchy: one outlier sets the scale and the rest crowd a few codes
        return [math.tan(math.pi * (rng.random() - 0.5)) for _ in range(count)]
    if kind == "sparse":  # mostly exact zeros
        return [rng.gauss(0, 1) if rng.random() < 0.3 else 0.0 for _ in range(count)]
    return [max(0.0, rng.gauss(0, 1)) for _ in range(count)]  # relu: one-sided


KINDS = ("gauss", "uniform", "heavy", "sparse", "relu")
SHAPES = ((32, 256), (16, 256), (256, 64), (4096, 8), (65536, 1))  # (codes in a group, groups)


def receipt(*tensors, **extra):
    return {"schema": ra.SCHEMA, "tensors": [{"id": f"t{i}", "bits": 8, "groups": g} if isinstance(g, list) else g
                                             for i, g in enumerate(tensors)], **extra}


def kinds(report):
    return [f["kind"] for f in report["findings"]]


class Lattice(unittest.TestCase):
    def test_the_chance_matches_a_count_of_every_placement(self):
        span, used = 12, 5
        inner = list(combinations(range(1, span), used - 2))
        for gap in (2, 3):
            hits = sum(min(b - a for a, b in zip((0, *c), (*c, span), strict=True)) >= gap for c in inner)
            codes = [0, gap, 2 * gap, 3 * gap, span]
            score, found_gap, _points, count = ra.lattice(codes)
            self.assertEqual((found_gap, count), (gap, used))
            self.assertAlmostEqual(math.exp(-score), hits / len(inner))

    def test_no_evidence_from_adjacent_codes_or_from_two_codes(self):
        self.assertEqual(ra.lattice([3, 4, 9, 30])[0], 0.0)
        self.assertEqual(ra.lattice([-100, 100])[0], 0.0)
        self.assertEqual(ra.lattice([7, 7, 7]), (0.0, None, None, 1))

    def test_fisher_is_exact_for_one_and_two_groups(self):
        self.assertAlmostEqual(ra.log_fisher(3.0, 1), -3.0)
        self.assertAlmostEqual(ra.log_fisher(3.0, 2), math.log(math.exp(-3.0) * 4.0))
        self.assertEqual(ra.log_fisher(0.0, 50), 0.0)

    def test_honest_codes_pass(self):
        rng = random.Random(332)
        for kind in KINDS:
            for size, groups in SHAPES:
                with self.subTest(kind=kind, size=size):
                    report = ra.check(receipt([quantize(draw(rng, kind, size), 8)[0] for _ in range(groups)]))
                    self.assertEqual(report["findings"], [])
                    self.assertGreater(report["tensors"][0]["lattice"]["log10_p"], -1)

    def test_codes_from_fewer_bits_are_caught(self):
        rng = random.Random(1)
        for source in (3, 4, 5, 6, 7):
            for size, groups in ((32, 64), (16, 128), (4096, 2)):
                with self.subTest(source=source, size=size):
                    tensor = [requantize(draw(rng, "gauss", size), source) for _ in range(groups)]
                    report = ra.check(receipt(tensor))
                    self.assertFalse(report["ok"])
                    self.assertTrue(set(kinds(report)) & {"coarse-lattice", "empty-codes"})

    def test_it_names_the_source_width(self):
        rng = random.Random(2)
        for source in (3, 4, 5, 6):
            report = ra.check(receipt([requantize(draw(rng, "gauss", 4096), source) for _ in range(4)]))
            self.assertEqual(report["tensors"][0]["lattice"]["source_bits"], source)
            self.assertIn(f"as a {source}-bit source leaves them; the label says 8", report["findings"][0]["detail"])

    def test_a_tensor_requantized_in_one_group_of_ten_is_caught(self):
        rng = random.Random(3)
        tensor = [requantize(draw(rng, "gauss", 32), 4) if i % 10 == 0 else quantize(draw(rng, "gauss", 32), 8)[0]
                  for i in range(300)]
        report = ra.check(receipt(tensor))
        self.assertIn("coarse-lattice", kinds(report))
        self.assertGreaterEqual(report["tensors"][0]["lattice"]["coarse_groups"], 30)

    def test_two_used_codes_are_no_evidence(self):
        rng = random.Random(4)  # one-sided data through 2 bits uses the codes 0 and 127 only
        report = ra.check(receipt([requantize(draw(rng, "relu", 32), 2) for _ in range(64)]))
        self.assertEqual(report["tensors"][0]["lattice"]["codes_used_max"], 2)
        self.assertTrue(report["ok"])


class Comb(unittest.TestCase):
    def test_subnormal_alpha_keeps_a_finite_comb_threshold(self):
        report = ra.check(receipt([[0, 2, 4]]), alpha=math.ulp(0.0))
        self.assertTrue(report["ok"])
        self.assertEqual(report["tensors"][0]["comb"]["need"], 747)

    def test_a_finer_scale_leaves_empty_codes(self):
        rng = random.Random(5)
        for ratio, every in ((1.25, 5), (1.1, 11), (1.02, 51)):
            with self.subTest(ratio=ratio):
                report = ra.check(receipt([rescale(draw(rng, "gauss", 65536), ratio)]))
                self.assertEqual(kinds(report), ["empty-codes"])
                self.assertAlmostEqual(report["tensors"][0]["comb"]["period"], every, delta=1)

    def test_a_coarser_scale_leaves_uneven_codes(self):
        rng = random.Random(6)
        for ratio in (0.95, 0.9, 0.8, 0.7, 0.6, 0.55):
            for size, groups in ((65536, 1), (4096, 8)):
                with self.subTest(ratio=ratio, size=size):
                    report = ra.check(receipt([rescale(draw(rng, "gauss", size), ratio) for _ in range(groups)]))
                    self.assertEqual(kinds(report), ["uneven-codes"])

    def test_halving_the_scale_is_not_seen(self):
        rng = random.Random(7)  # every new code holds two old ones: the histogram is as smooth as an honest one
        self.assertTrue(ra.check(receipt([rescale(draw(rng, "gauss", 65536), 0.5)]))["ok"])

    def test_small_groups_are_reported_as_not_tested(self):
        rng = random.Random(8)
        report = ra.check(receipt([rescale(draw(rng, "gauss", 16), 1.25) for _ in range(4)]))
        self.assertEqual(report["tensors"][0]["comb"]["codes_tested"], 0)
        self.assertIn("empty and uneven codes not tested in 1 tensor:", ra.describe(report))

    def test_the_spike_at_zero_and_the_mode_are_not_findings(self):
        rng = random.Random(9)
        spike = [quantize(draw(rng, "sparse", 65536), 8)[0]]
        mode = [quantize([*draw(rng, "gauss", 65536), 400.0], 8)[0]]  # one outlier: the rest fill three codes
        self.assertEqual(ra.check(receipt(spike, mode))["findings"], [])


class Declared(unittest.TestCase):
    def test_a_declared_requantization_is_reported_and_passes(self):
        rng = random.Random(10)
        tensor = {"id": "kv", "bits": 8, "requant": "promoted from the 4-bit tier",
                  "groups": [requantize(draw(rng, "gauss", 128), 4) for _ in range(16)]}
        report = ra.check(receipt(tensor))
        self.assertTrue(report["ok"])
        self.assertEqual([f["declared"] for f in report["findings"]], [True])
        self.assertIn("DECLARED coarse-lattice", ra.describe(report))
        self.assertIn("(declared: promoted from the 4-bit tier)", ra.describe(report))


def unit(name, codes=None, fmt="int8", **extra):
    digest = {} if codes is None else {"digest": hashlib.sha256(bytes(c & 0xFF for c in codes)).hexdigest()}
    return {"id": name, "format": fmt, **digest, **extra}


def ledger(*checkpoints, events=()):
    points = [{"id": f"c{i}", **(c if isinstance(c, dict) else {"units": c})} for i, c in enumerate(checkpoints)]
    return {"schema": ra.SCHEMA, "ledger": {"checkpoints": points, "events": list(events)}}


class Ledger(unittest.TestCase):
    def setUp(self):
        rng = random.Random(11)
        self.values = draw(rng, "gauss", 128)
        self.codes, self.scale = quantize(self.values, 8)
        self.page = unit("s0/page0", self.codes, scale=self.scale)

    def test_sealed_pages_that_stay_the_same_pass(self):
        tail = unit("s0/page1", [1, 2], sealed=False)
        grown = unit("s0/page1", [1, 2, 3, 4], sealed=False)
        report = ra.check(ledger([self.page, tail], [self.page, grown], [self.page, unit("s0/page1", [1, 2, 3, 4])]))
        self.assertTrue(report["ok"])
        self.assertEqual(report["ledger"], {"checkpoints": 3, "sealed_units": 1, "without_digest": 0,
                                            "declared_changes": 0, "silent_changes": 0})

    def test_a_page_written_again_through_4_bits_is_caught(self):
        again = unit("s0/page0", requantize(self.values, 4), scale=self.scale)
        report = ra.check(ledger([self.page], {"label": "s1 joined", "units": [again]}))
        self.assertEqual(kinds(report), ["silent-requant"])
        self.assertEqual(report["findings"][0]["detail"], "s0/page0 at c1 (s1 joined): codes rewritten under the same "
                                                          "format and scale, and no requant event declares it")

    def test_a_new_scale_or_format_is_caught_without_digests(self):
        for change in ({"scale": self.scale * 1.25}, {"fmt": "int4"}, {"zero": 3}, {"sealed": False}):
            with self.subTest(change=change):
                after = unit("s0/page0", **{"scale": self.scale, **change})
                report = ra.check(ledger([unit("s0/page0", scale=self.scale)], [after]))
                self.assertEqual(kinds(report), ["silent-requant"])
        same = ra.check(ledger([unit("s0/page0", scale=self.scale)], [unit("s0/page0", scale=self.scale)]))
        self.assertTrue(same["ok"])
        self.assertIn("no digest for 1 unit: only format and scale are compared", ra.describe(same))

    def test_a_loader_that_repacks_q8_0_to_q4_0_is_caught(self):
        file = [unit("output.weight", fmt="Q8_0"), unit("blk.0.attn_q.weight", fmt="Q4_K")]
        served = [unit("output.weight", fmt="Q4_0"), unit("blk.0.attn_q.weight", fmt="Q4_K")]
        report = ra.check(ledger(file, {"label": "loaded", "units": served}))
        self.assertEqual([f["unit"] for f in report["findings"]], ["output.weight"])
        self.assertIn("format 'Q8_0' -> 'Q4_0'", report["findings"][0]["detail"])

    def test_a_declared_event_covers_the_change(self):
        again = unit("s0/page0", requantize(self.values, 4), fmt="int4")
        event = {"checkpoint": "c1", "unit": "s0/page0", "kind": "requant", "note": "demoted under memory pressure"}
        report = ra.check(ledger([self.page], [again], events=[event]))
        self.assertTrue(report["ok"])
        self.assertEqual(report["ledger"]["declared_changes"], 1)

    def test_a_page_that_goes_missing_needs_an_evict_event(self):
        self.assertEqual(kinds(ra.check(ledger([self.page], []))), ["silent-drop"])
        evict = {"checkpoint": "c1", "unit": "s0/page0", "kind": "evict"}
        self.assertTrue(ra.check(ledger([self.page], [], events=[evict]))["ok"])
        wrong = {"checkpoint": "c1", "unit": "s0/page0", "kind": "requant"}
        self.assertEqual(kinds(ra.check(ledger([self.page], [], events=[wrong]))),
                         ["silent-drop", "event-without-change"])

    def test_an_event_for_a_change_that_did_not_happen_is_a_finding(self):
        event = {"checkpoint": "c1", "unit": "s0/page0", "kind": "requant"}
        self.assertEqual(kinds(ra.check(ledger([self.page], [self.page], events=[event]))), ["event-without-change"])

    def test_bad_ledgers_are_refused(self):
        event = {"checkpoint": "c0", "unit": "s0/page0", "kind": "requant"}
        for doc, message in ((ledger([self.page]), "2 or more checkpoints"),
                             (ledger([self.page], [self.page], events=[event]), "not a checkpoint after the first"),
                             (ledger([self.page], [self.page, self.page]), "ids must be unique"),
                             (ledger([self.page], [{"id": "x"}]), "missing format"),
                             (ledger([self.page], [self.page], events=[{**event, "checkpoint": ["c1"]}]),
                              "expected a non-empty string"),
                             (ledger([self.page], [self.page], events=[{**event, "unit": {}}]),
                              "expected a non-empty string"),
                             ({"schema": ra.SCHEMA, "ledger": {"checkpoints": [{"id": "c0", "units": []},
                                                                               {"id": "c1", "units": []}],
                                                               "events": None}}, "ledger.events: expected a list"),
                             (ledger([self.page], [self.page], events=[{**event, "checkpoint": "c1", "kind": "x"}]),
                              "expected one of requant, evict")):
            with self.assertRaisesRegex(ValueError, message):
                ra.check(doc)


def q8_0(blocks):
    return b"".join(struct.pack("<e32b", 0.01, *block) for block in blocks)


def write_gguf(path, tensors):
    """GGUF v3 with a data section. tensors: [(name, dims, type id, bytes)]."""
    out, data = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 0)), bytearray()
    for name, dims, kind, raw in tensors:
        out += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims))
        out += b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", kind, len(data))
        data += raw + b"\0" * (-len(raw) % 32)
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(bytes(out + data))
    return path


class Gguf(unittest.TestCase):
    def model(self, tmp, **tensors):
        rows = [(name, [len(blocks) * 32], Q8_0, q8_0(blocks)) for name, blocks in tensors.items()]
        return write_gguf(Path(tmp) / "m.gguf", [("norm.weight", [64], F32, bytes(256)), *rows])

    def test_a_q8_0_tensor_made_from_a_4_bit_one_is_caught_and_an_honest_one_is_not(self):
        rng = random.Random(12)
        honest = [quantize(draw(rng, "gauss", 32), 8)[0] for _ in range(600)]
        from_q4 = [requantize(draw(rng, "gauss", 32), 4) for _ in range(600)]
        with TemporaryDirectory() as tmp:
            report = ra.inspect(self.model(tmp, honest=honest, from_q4=from_q4), blocks=200)
        self.assertEqual([f["tensor"] for f in report["findings"]], ["from_q4"])
        self.assertEqual([(t["name"], t["blocks"], t["blocks_total"]) for t in report["tensors"]],
                         [("honest", 200, 600), ("from_q4", 200, 600)])
        self.assertEqual(report["not_audited"], {"F32": 1})
        self.assertIn("codes not read: 1 F32 tensor (Q8_0, Q4_K, IQ4_XS and IQ4_NL are read)", ra.describe(report))

    def test_a_source_with_16_code_sub_blocks_is_caught_in_half_blocks(self):
        rng = random.Random(13)  # two sub-blocks of one Q8_0 block, each with its own 6-bit scale, as Q6_K has
        blocks = []
        for _ in range(600):
            parts = [[c * s for c in quantize(draw(rng, "gauss", 16), 6)[0]] for s in (1.0, rng.uniform(0.3, 0.9))]
            blocks.append(quantize(parts[0] + parts[1], 8)[0])
        with TemporaryDirectory() as tmp:
            report = ra.inspect(self.model(tmp, from_q6=blocks))
        self.assertEqual(kinds(report), ["coarse-lattice"])
        self.assertEqual(report["tensors"][0]["group_size"], 16)

    def test_an_engine_that_holds_less_than_the_file_is_caught(self):
        rng = random.Random(14)
        blocks = [quantize(draw(rng, "gauss", 32), 8)[0] for _ in range(64)]
        with TemporaryDirectory() as tmp:
            path = self.model(tmp, output=blocks)
            file_bytes = 256 + 64 * 34
            self.assertTrue(ra.inspect(path, resident_bytes=file_bytes)["ok"])
            self.assertTrue(ra.inspect(path, resident_bytes=file_bytes + 4096)["ok"])
            report = ra.inspect(path, resident_bytes=256 + 64 * 18)  # the Q8_0 tensor repacked to Q4_0
        self.assertEqual(kinds(report), ["resident-below-file"])
        self.assertEqual(report["resident"]["short_bytes"], 64 * 16)
        self.assertEqual(report["resident"]["repacks"][0], {"from": "Q8_0", "to": "Q4_0", "tensors": 1,
                                                            "saved_bytes": 64 * 16})
        self.assertIn("Q8_0 to Q4_0 on 1 tensor comes closest", report["findings"][0]["detail"])

    def test_any_part_of_a_split_model_stands_for_all_of_it(self):
        """One part has a share of the bytes, so an engine that repacked the model still held more than "the file"."""
        rng = random.Random(16)
        honest = [quantize(draw(rng, "gauss", 32), 8)[0] for _ in range(600)]
        from_q4 = [requantize(draw(rng, "gauss", 32), 4) for _ in range(600)]
        with TemporaryDirectory() as tmp:
            parts = [write_gguf(Path(tmp) / f"m-0000{i}-of-00002.gguf", [(name, [600 * 32], Q8_0, q8_0(blocks))])
                     for i, (name, blocks) in enumerate((("honest", honest), ("from_q4", from_q4)), 1)]
            old = [write_gguf(Path(tmp) / f"old-0000{i}-of-00002.gguf", [(name, [600 * 32], Q8_0, q8_0(honest))])
                   for i, name in enumerate(("honest", "from_q4"), 1)]
            for part in parts:
                with self.subTest(part=part.name):
                    report = ra.inspect(part, blocks=200, resident_bytes=2 * 600 * 34 - 1)
                    self.assertEqual(kinds(report), ["coarse-lattice", "resident-below-file"])
                    self.assertEqual([t["name"] for t in report["tensors"]], ["honest", "from_q4"])
                    self.assertEqual(report["resident"]["file_bytes"], 2 * 600 * 34)
                    against = ra.inspect(part, before=old[0])
                    self.assertEqual([f["unit"] for f in against["findings"] if f["kind"] == "silent-requant"], ["from_q4"])

    def test_a_file_cut_short_and_a_receipt_with_resident_bytes_are_refused(self):
        with TemporaryDirectory() as tmp:
            path = self.model(tmp, t=[[1] * 32] * 4)
            path.write_bytes(path.read_bytes()[:-100])
            with self.assertRaisesRegex(ValueError, "ends before its data does"):
                ra.inspect(path)
            doc = Path(tmp) / "r.json"
            doc.write_text(json.dumps(receipt([[1, 2, 3]])))
            with self.assertRaisesRegex(ValueError, "this is a receipt"):
                ra.inspect(doc, resident_bytes=10)


# Real block layouts. The decoders follow dequantize_row_* of ggml-quants.c. The encoders write valid blocks from the
# range of each sub-block, without the error search that llama.cpp adds.

def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def q8_0_block(values):
    """32 values as a block_q8_0, as quantize_row_q8_0_ref writes it: the largest magnitude goes to 127."""
    d = max(abs(v) for v in values) / 127
    return struct.pack("<e32b", d, *(nearest(v / d) if d else 0 for v in values))


def q8_0_values(raw):
    d, *codes = struct.unpack("<e32b", raw)
    return [f32(d * c) for c in codes]


def q4_k_block(values):
    """256 values as a block_q4_K, packed as quantize_row_q4_K_ref packs it: 8 sub-blocks of 32, each
    `d * sc * code - dmin * m` with 6-bit sc and m."""
    subs = [values[i:i + 32] for i in range(0, 256, 32)]
    lows = [min(0.0, *sub) for sub in subs]
    steps = [(max(sub) - low) / 15 for sub, low in zip(subs, lows, strict=True)]
    d, dmin = f16(max(steps) / 63), f16(-min(lows) / 63)
    sc = [min(63, nearest(step / d)) if d else 0 for step in steps]
    ms = [min(63, nearest(-low / dmin)) if dmin else 0 for low in lows]
    codes = [[max(0, min(15, nearest((v + dmin * m) / (d * s)))) if s else 0 for v in sub]
             for sub, s, m in zip(subs, sc, ms, strict=True)]
    scales = bytearray(12)
    for j in range(8):
        if j < 4:
            scales[j], scales[j + 4] = sc[j], ms[j]
        else:
            scales[j + 4] = (sc[j] & 15) | ((ms[j] & 15) << 4)
            scales[j - 4] |= (sc[j] >> 4) << 6
            scales[j] |= (ms[j] >> 4) << 6
    pairs = bytes(a | (b << 4) for j in range(0, 8, 2) for a, b in zip(codes[j], codes[j + 1], strict=True))
    return struct.pack("<ee", d, dmin) + bytes(scales) + pairs


def q4_k_values(raw):
    """dequantize_row_q4_K, with get_scale_min_k4 written out."""
    d, dmin = struct.unpack_from("<ee", raw)
    scales, out = raw[4:16], []
    for j in range(8):
        if j < 4:
            sc, m = scales[j] & 63, scales[j + 4] & 63
        else:
            sc = (scales[j + 4] & 15) | ((scales[j - 4] >> 6) << 4)
            m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
        pair = raw[16 + 32 * (j // 2):48 + 32 * (j // 2)]
        out += [f32(f32(d * sc) * ((b >> 4) if j % 2 else (b & 15)) - f32(dmin * m)) for b in pair]
    return out


def iq4_codes(values, scale):
    """The place in the table that is nearest to each value. A scale of 0 gives the place of 1, as llama.cpp does."""
    return [min(range(16), key=lambda k: abs(KVALUES_IQ4NL[k] * scale - v)) if scale else 8 for v in values]


def iq4_bytes(codes):
    return bytes(codes[j] | (codes[j + 16] << 4) for j in range(16))


def iq4_split(raw):
    return [b & 15 for b in raw] + [b >> 4 for b in raw]


def iq4_xs_block(values):
    """256 values as a block_iq4_xs: 8 sub-blocks of 32, each `d * (ls - 32) * table[code]` with 6-bit ls. The
    largest magnitude of a sub-block goes to the far end of the table, -127, so a scale can be below zero."""
    subs = [values[i:i + 32] for i in range(0, 256, 32)]
    scales = [max(sub, key=abs) / -127 for sub in subs]
    d = f16(max(scales, key=abs) / 31)
    ls = [max(-32, min(31, nearest(s / d))) if d else 0 for s in scales]
    high = sum(((step + 32) >> 4) << (2 * ib) for ib, step in enumerate(ls))
    low = bytes(((ls[k] + 32) & 15) | (((ls[k + 1] + 32) & 15) << 4) for k in range(0, 8, 2))
    return struct.pack("<eH", d, high) + low + b"".join(
        iq4_bytes(iq4_codes(sub, d * step)) for sub, step in zip(subs, ls, strict=True))


def iq4_xs_values(raw):
    """dequantize_row_iq4_xs."""
    d, high = struct.unpack_from("<eH", raw)
    out = []
    for ib in range(8):
        ls = ((raw[4 + ib // 2] >> (4 * (ib % 2))) & 15) | (((high >> (2 * ib)) & 3) << 4)
        out += [f32(f32(d * (ls - 32)) * KVALUES_IQ4NL[c]) for c in iq4_split(raw[8 + 16 * ib:24 + 16 * ib])]
    return out


def iq4_nl_block(values):
    """32 values as a block_iq4_nl: one f16 scale and 32 places in the table."""
    d = f16(max(values, key=abs) / -127)
    return struct.pack("<e", d) + iq4_bytes(iq4_codes(values, d))


def iq4_nl_values(raw):
    (d,) = struct.unpack_from("<e", raw)
    return [f32(d * KVALUES_IQ4NL[c]) for c in iq4_split(raw[2:18])]


CODECS = {Q8_0: (32, 34, q8_0_block, q8_0_values), Q4_K: (256, 144, q4_k_block, q4_k_values),
          IQ4_NL: (32, 18, iq4_nl_block, iq4_nl_values), IQ4_XS: (256, 136, iq4_xs_block, iq4_xs_values)}


def encode(kind, values):
    count, _size, block, _values = CODECS[kind]
    return b"".join(block(values[i:i + count]) for i in range(0, len(values), count))


def decode(kind, raw):
    _count, size, _block, values = CODECS[kind]
    return [v for i in range(0, len(raw), size) for v in values(raw[i:i + size])]


def through(kind, values):
    """The fault: the values after a file of this type held them."""
    return decode(kind, encode(kind, values))


def coarse(values, bits):
    """What a K-quant of 2 or 3 bits decodes to: sub-blocks of 16, each on evenly spaced levels of its own. Q2_K
    keeps an offset and 4 levels, and Q3_K keeps 8 levels about zero."""
    out = []
    for i in range(0, len(values), 16):
        sub = values[i:i + 16]
        if bits == 2:
            low = min(0.0, *sub)
            step = (max(sub) - low) / 3
            out += [low + step * max(0, min(3, nearest((v - low) / step))) if step else low for v in sub]
        else:
            step = max(abs(v) for v in sub) / 4
            out += [step * max(-4, min(3, nearest(v / step))) if step else 0.0 for v in sub]
    return out


def weights(rng, kind, count):
    return [0.02 * v for v in draw(rng, kind, count)]


def chunks(values, size=32):
    return [values[i:i + size] for i in range(0, len(values), size)]


def gguf_of(tmp, name="m.gguf", **tensors):
    """A GGUF file of {tensor name: (ggml type, values)}."""
    rows = [(key, [len(values)], kind, encode(kind, values)) for key, (kind, values) in tensors.items()]
    return write_gguf(Path(tmp) / name, [("norm.weight", [64], F32, bytes(256)), *rows])


# One block of a real file for each type, and what gguf-py 0.19 reads from it: the SHA-256 of its codes and three of
# its values. Q4_K, IQ4_XS and Q8_0 are from bartowski/Qwen_Qwen3-0.6B-GGUF and IQ4_NL is from
# bartowski/SmolLM2-135M-Instruct-GGUF (its IQ4_XS file).
REAL_BLOCKS = {
    Q8_0: (  # blk.13.ffn_up.weight
             "360f039daedefb32ff03e641320bd11131e1db5342d2441ef448cd59bde635c481f9",
             "8a426321a4baf017666820a759ecbe4e1e62cb5dba212c0c14f6e1de970fc262",
             {0: 0.0013203620910644531, 31: -0.0030808448791503906}),
    Q4_K: (  # blk.13.ffn_down.weight
             ("6f067412f3edf5f1f5f0a9f3f511a25f4df44ac791ced9c4b788aa8b0694cbb96ba940a8caf68acf8c3b633896b5a94a"
              "6f706aa483e7e575a7a9a66bd9fa9160a42658860288d2815a9973bc678022a97779e7a77f788c379071d965c88877ba"
              "b53abcb80588aeb3bd5a87b2ff68ee58b65a9408336898857b32834264915cad543695231b57c36f67e77a5066989488"),
             "acc691da20528a466ed48c201135320e397286ef93b238885a9efea92cfe5c1d",
             {0: 0.02333599328994751, 37: 0.015199899673461914, 255: 0.007727146148681641}),
    IQ4_NL: (  # blk.22.ffn_gate.weight
             "3f98bbb74a86614e4aa2af7b68df73d3c8db",
             "db5667f991a7a8ede69b76b28a089d70b3571fdaae33695d0c30241470a2c357",
             {0: -0.07878494262695312, 31: -0.14305686950683594}),
    IQ4_XS: (  # blk.13.ffn_up.weight
             ("e980c030687430af993d6b740cd4074919e4e4ebf2b9dabb055d67aa8bca4554e1f799de88b78cb6c9e82f8439655886"
              "9a7a8705858cc8f55ae4b6decec14a35a2e3d6d951fba029477554149a68b6652b75e98a9630735d4f692c09a7943267"
              "9d8c2d874a7f555125320c1d989a6ca34a473a4a8b5b9a42cb6cb26bc6c94ab8eae90760c28d5a4b"),
             "2e43c551c3c56440aec1d6bd244483f576585a782120c29ca1a51c87598e999f",
             {0: 0.004333019256591797, 37: 0.00902712345123291, 255: -0.014971137046813965}),
}


class Blocks(unittest.TestCase):
    def test_the_readers_give_the_codes_that_gguf_py_reads_from_real_blocks(self):
        self.assertEqual(ra.IQ4_TABLE, KVALUES_IQ4NL)
        for kind, (hexed, digest, values) in REAL_BLOCKS.items():
            with self.subTest(kind=kind):
                raw = bytes.fromhex(hexed)
                self.assertEqual(len(raw), CODECS[kind][1])
                codes = [c & 255 for group in ra.GGUF_CODES[kind][1](raw) for c in group]
                self.assertEqual(hashlib.sha256(bytes(codes)).hexdigest(), digest)
                got = decode(kind, raw)
                for at, value in values.items():
                    self.assertEqual(got[at], value)

    def test_a_block_holds_its_values_to_half_a_step(self):
        rng = random.Random(20)
        values = weights(rng, "gauss", 256)
        for kind, steps in ((Q8_0, 254), (Q4_K, 15)):
            for sub, back in zip(chunks(values), chunks(through(kind, values)), strict=True):
                step = (max(sub) - min(0.0, *sub)) / steps
                self.assertLess(max(abs(a - b) for a, b in zip(sub, back, strict=True)), 0.75 * step)
        for kind in (IQ4_XS, IQ4_NL):  # the widest gap of the table is 24 of its 240
            for sub, back in zip(chunks(values), chunks(through(kind, values)), strict=True):
                self.assertLess(max(abs(a - b) for a, b in zip(sub, back, strict=True)),
                                0.75 * 24 / 127 * max(abs(v) for v in sub))

    def test_the_table_chance_matches_a_count_of_every_subset(self):
        low, high = 2, 13
        between = KVALUES_IQ4NL[low + 1:high]
        for kept in (2, 4):
            for gap in (20, 30, 45):
                fits = [c for c in combinations(between, kept)
                        if min(b - a for a, b in pairwise((KVALUES_IQ4NL[low], *c, KVALUES_IQ4NL[high]))) >= gap]
                if not fits:
                    continue
                with self.subTest(kept=kept, gap=gap):
                    codes = [KVALUES_IQ4NL.index(v) for v in (KVALUES_IQ4NL[low], *fits[0], KVALUES_IQ4NL[high])]
                    score, found_gap, _points, used = ra.lattice(codes, KVALUES_IQ4NL)
                    wide = [c for c in combinations(between, kept)
                            if min(b - a for a, b in pairwise((KVALUES_IQ4NL[low], *c, KVALUES_IQ4NL[high])))
                            >= found_gap]
                    self.assertEqual(used, kept + 2)
                    self.assertAlmostEqual(math.exp(-score), len(wide) / math.comb(len(between), kept))
        self.assertEqual(ra.lattice([3, 4, 5, 6], KVALUES_IQ4NL)[0], 0.0)


class Formats(unittest.TestCase):
    def test_q8_0_made_from_q4_k_or_iq4_is_caught_and_the_iq4_table_is_named(self):
        rng = random.Random(21)
        for kind in ("gauss", "uniform", "sparse", "relu"):
            values = weights(rng, kind, 256 * 24)
            with self.subTest(kind=kind), TemporaryDirectory() as tmp:
                report = ra.inspect(gguf_of(tmp, honest=(Q8_0, values), q4_k=(Q8_0, through(Q4_K, values)),
                                            iq4_xs=(Q8_0, through(IQ4_XS, values)),
                                            iq4_nl=(Q8_0, through(IQ4_NL, values))))
                self.assertEqual([f["tensor"] for f in report["findings"]], ["q4_k", "iq4_xs", "iq4_nl"])
                rows = {t["name"]: (t["lattice"]["source"], t["lattice"]["source_bits"]) for t in report["tensors"]}
                self.assertEqual(rows, {"honest": (None, rows["honest"][1]), "q4_k": (None, 4),
                                        "iq4_xs": ("IQ4", 4), "iq4_nl": ("IQ4", 4)})
                self.assertIn("as the IQ4 table leaves them; the label says 8 bits", report["findings"][1]["detail"])
                self.assertIn("as a 4-bit source leaves them; the label says 8 bits", report["findings"][0]["detail"])

    def test_honest_q4_k_and_iq4_tensors_pass(self):
        rng = random.Random(22)
        for kind in KINDS:
            values = weights(rng, kind, 256 * 24)
            with self.subTest(kind=kind), TemporaryDirectory() as tmp:
                report = ra.inspect(gguf_of(tmp, a=(Q4_K, values), b=(IQ4_XS, values), c=(IQ4_NL, values)))
                self.assertEqual(report["findings"], [])
                self.assertEqual([(t["type"], t["bits"], t["blocks"]) for t in report["tensors"]],
                                 [("Q4_K", 4, 192), ("IQ4_XS", 4, 192), ("IQ4_NL", 4, 192)])

    def test_q4_k_and_iq4_made_from_2_or_3_bits_are_caught(self):
        rng = random.Random(23)
        for kind in ("gauss", "uniform", "relu"):
            values = weights(rng, kind, 256 * 24)
            for bits in (2, 3):
                low = coarse(values, bits)
                with self.subTest(kind=kind, bits=bits), TemporaryDirectory() as tmp:
                    report = ra.inspect(gguf_of(tmp, a=(Q4_K, low), b=(IQ4_XS, low), c=(IQ4_NL, low)))
                    self.assertEqual([f["tensor"] for f in report["findings"]], ["a", "b", "c"])
                    self.assertEqual([t["group_size"] for t in report["tensors"]], [16, 16, 16])
                    self.assertIn("table values of the used codes are", report["findings"][1]["detail"])
                    if kind != "relu":  # values of one sign use half the levels of a source that is even about zero
                        self.assertIn(f"as a {bits}-bit source leaves them; the label says 4 bits",
                                      report["findings"][0]["detail"])

    def test_blocks_counts_32_codes_for_every_type(self):
        values = weights(random.Random(24), "gauss", 256 * 24)
        with TemporaryDirectory() as tmp:
            report = ra.inspect(gguf_of(tmp, a=(Q4_K, values), b=(Q8_0, values)), blocks=60)
        self.assertEqual([(t["blocks"], t["blocks_total"]) for t in report["tensors"]], [(64, 192), (60, 192)])

    def test_a_rewrite_at_the_same_width_shows_only_against_the_earlier_file(self):
        rng = random.Random(25)
        values = weights(rng, "gauss", 256 * 24)
        with TemporaryDirectory() as tmp:
            before = gguf_of(tmp, "before.gguf", a=(Q4_K, values), b=(IQ4_XS, values), c=(Q8_0, values))
            after = gguf_of(tmp, "after.gguf", a=(Q4_K, through(IQ4_XS, values)), b=(IQ4_XS, through(Q4_K, values)),
                            c=(Q8_0, values))
            self.assertTrue(ra.inspect(after)["ok"])
            report = ra.inspect(after, before=before)
            same = ra.inspect(after, before=gguf_of(tmp, "copy.gguf", a=(Q4_K, through(IQ4_XS, values)),
                                                    b=(IQ4_XS, through(Q4_K, values)), c=(Q8_0, values)))
        self.assertEqual([(f["kind"], f["unit"]) for f in report["findings"]],
                         [("silent-requant", "a"), ("silent-requant", "b")])
        self.assertEqual(report["findings"][0]["detail"],
                         "a: other bytes under the same type and shape since the earlier copy")
        self.assertEqual(report["ledger"], {"checkpoints": 2, "sealed_units": 4, "without_digest": 0,
                                            "declared_changes": 0, "silent_changes": 2})
        self.assertTrue(same["ok"])
        self.assertEqual(same["ledger"]["silent_changes"], 0)

    def test_a_tensor_of_another_type_or_shape_and_a_missing_one_show_against_the_earlier_file(self):
        values = weights(random.Random(26), "gauss", 256 * 8)
        with TemporaryDirectory() as tmp:
            before = gguf_of(tmp, "before.gguf", a=(Q8_0, values), b=(Q4_K, values), c=(Q4_K, values))
            after = gguf_of(tmp, "after.gguf", a=(Q4_K, values), b=(Q4_K, values[:1024]), new=(Q4_K, values))
            report = ra.inspect(after, before=before)
        self.assertEqual([(f["kind"], f["unit"]) for f in report["findings"]],
                         [("silent-requant", "a"), ("silent-requant", "b"), ("silent-drop", "c")])
        self.assertEqual([f["detail"] for f in report["findings"]],
                         ["a: format 'Q8_0 2048' -> 'Q4_K 2048' since the earlier copy",
                          "b: format 'Q4_K 2048' -> 'Q4_K 1024' since the earlier copy",
                          "c: is gone since the earlier copy"])

    def test_dims_that_end_in_ones_are_the_same_shape(self):
        raw = encode(Q4_K, weights(random.Random(29), "gauss", 256 * 8))
        with TemporaryDirectory() as tmp:  # llama-quantize writes [1024, 2, 1, 1] where the converter wrote [1024, 2]
            before = write_gguf(Path(tmp) / "before.gguf", [("a", [1024, 2], Q4_K, raw), ("b", [1, 1], F32, bytes(4))])
            after = write_gguf(Path(tmp) / "after.gguf", [("a", [1024, 2, 1, 1], Q4_K, raw), ("b", [1], F32, bytes(4))])
            report = ra.inspect(after, before=before)
            other = ra.inspect(write_gguf(Path(tmp) / "other.gguf", [("a", [2048, 1], Q4_K, raw)]), before=before)
        self.assertEqual((report["ok"], report["ledger"]["sealed_units"]), (True, 2))
        self.assertEqual([f["detail"] for f in other["findings"]],
                         ["a: format 'Q4_K 1024x2' -> 'Q4_K 2048' since the earlier copy",
                          "b: is gone since the earlier copy"])

    def test_before_must_be_an_independent_file_not_a_hard_link(self):
        raw = bytes(4)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = write_gguf(root / "after.gguf", [("a", [1], F32, raw)])
            alias = root / "before.gguf"
            alias.hardlink_to(model)
            with self.assertRaisesRegex(ValueError, "this is the same file"):
                ra.inspect(model, before=alias)
            copy = write_gguf(root / "independent.gguf", [("a", [1], F32, raw)])
            report = ra.inspect(model, before=copy)
            self.assertTrue(report["ok"])
            self.assertEqual(report["ledger"]["sealed_units"], 1)


    def test_before_is_refused_for_a_receipt_another_kind_of_file_and_the_same_file(self):
        values = weights(random.Random(27), "gauss", 256)
        with TemporaryDirectory() as tmp:
            model = gguf_of(tmp, a=(Q4_K, values))
            doc = Path(tmp) / "r.json"
            doc.write_text(json.dumps(receipt([[1, 2, 3]])))
            exl3_model(Path(tmp) / "exl3", {"model.layers.0.q_proj": (64, 64, 4)})
            for path, before, message in ((doc, model, "this is a receipt"), (model, doc, "are not both GGUF files"),
                                          (model, Path(tmp) / "exl3", "are not both GGUF files"),
                                          (model, model, "this is the same file")):
                with self.assertRaisesRegex(ValueError, message):
                    ra.inspect(path, before=before)


def write_safetensors(path, tensors):
    """A safetensors file of {name: (dtype, shape, bytes)}: the length of the header, the header, the data."""
    header, data = {}, bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    path.write_bytes(struct.pack("<Q", len(head)) + head + bytes(data))
    return path


def exl3_layer(key, n_in, n_out, bits, seed=0):
    """What exllamav3 stores for one linear layer, as in turboderp/Qwen3-0.6B-exl3 and in the files of version
    1.6: a sign vector for each side, the trellis as int16 [in / 16, out / 16, 16 * bits], and a scalar that names
    the codebook where the rate is not whole. The trellis bytes are random: the auditor never decodes them."""
    rng = random.Random(f"{key}/{seed}")
    shape = [n_in // 16, n_out // 16, int(16 * bits)]
    out = {f"{key}.suh": ("F16", [n_in], struct.pack(f"<{n_in}e", *(rng.choice((-1.0, 1.0)) for _ in range(n_in)))),
           f"{key}.svh": ("F16", [n_out], struct.pack(f"<{n_out}e", *(rng.gauss(0, 1) for _ in range(n_out)))),
           f"{key}.trellis": ("I16", shape, random.Random(f"{key}/{bits}/{seed}").randbytes(2 * math.prod(shape)))}
    if bits != int(bits):
        out[f"{key}.mul1"] = ("I32", [], struct.pack("<I", 0x83DCD12D))
    return out


def exl3_labels(tensors, **label):
    """config.json and quantization_config.json as exllamav3's converter writes them from the stored tensors."""
    dtypes = {"F16": "torch.float16", "I16": "torch.int16", "I32": "torch.int32"}
    storage = {}
    for name, (dtype, shape, raw) in tensors.items():
        row = storage.setdefault(name.rpartition(".")[0], {"stored_tensors": {}})
        row["stored_tensors"][name] = {"shape": shape, "n_bytes": len(raw), "dtype": dtypes[dtype]}
        if name.endswith(".trellis"):
            rate = shape[2] / 16
            row.update(quant_format="exl3", bits_per_weight=int(rate) if rate == int(rate) else rate)
    label = {"quant_method": "exl3", "version": "1.6.0", **label}
    return {"quantization_config": label}, {**label, "tensor_storage": storage}


def exl3_model(root, layers, *, seeds=None, relabel=None, **label):
    """A model directory of {key: (in, out, bits)}. `relabel` gives the layers that the labels are written from."""
    tensors = {"model.embed_tokens.weight": ("F16", [8, 64], bytes(1024))}
    for key, (n_in, n_out, bits) in layers.items():
        tensors.update(exl3_layer(key, n_in, n_out, bits, (seeds or {}).get(key, 0)))
    said = dict(tensors)
    for key, (n_in, n_out, bits) in (relabel or {}).items():
        said.update(exl3_layer(key, n_in, n_out, bits))
    root.mkdir(parents=True, exist_ok=True)
    write_safetensors(root / "model.safetensors", tensors)
    for name, doc in zip(("config.json", "quantization_config.json"), exl3_labels(said, **label), strict=True):
        (root / name).write_text(json.dumps(doc))
    return root


LAYERS = {f"model.layers.{i}.{part}": shape for i in range(2)
          for part, shape in (("self_attn.q_proj", (64, 128)), ("mlp.down_proj", (192, 64)))}


def exl3_layers(bits, head=6):
    return {**{key: (*shape, bits) for key, shape in LAYERS.items()}, "lm_head": (64, 256, head)}


class Exl3(unittest.TestCase):
    Q = "model.layers.0.self_attn.q_proj"

    def test_an_honest_model_passes_and_its_bits_are_read_from_the_trellis(self):
        with TemporaryDirectory() as tmp:
            mixed = {**exl3_layers(4), self.Q: (64, 128, 3), "model.layers.1.self_attn.q_proj": (64, 128, 5),
                     "model.layers.1.mlp.down_proj": (192, 64, 3.5)}
            for name, layers, bits, by_bits in (("even", exl3_layers(4), 4.0, {"4": 4, "6": 1}),
                                                ("mixed", mixed, 3.85, {"3": 1, "3.5": 1, "4": 1, "5": 1, "6": 1})):
                with self.subTest(name=name):
                    report = ra.inspect(exl3_model(Path(tmp) / name, layers, bits=bits, head_bits=6))
                    self.assertEqual((report["findings"], report["ok"], report["format"]), ([], True, "safetensors"))
                    self.assertEqual(report["exl3"], {
                        "tensors": 5, "elements": 2 * 64 * 128 + 2 * 192 * 64 + 64 * 256, "by_bits": by_bits,
                        "bits_mean": bits, "bits_label": bits, "head_bits": 6, "head_bits_label": 6,
                        "tensors_labelled": 5})
                    self.assertEqual(report["not_audited"], {"F16": 1})
            text = ra.describe(report)
        self.assertIn("5 EXL3 tensors: 1 at 3 bits, 1 at 3.5 bits, 1 at 4 bits, 1 at 5 bits, 1 at 6 bits", text)
        self.assertIn("3.85 bits per weight without the output layer, label 3.85", text)
        self.assertIn("6 bits per weight in the output layer, label 6", text)

    def test_a_trellis_written_again_with_fewer_bits_is_caught_by_the_label_of_its_tensor(self):
        with TemporaryDirectory() as tmp:
            root = exl3_model(Path(tmp), {**exl3_layers(4), self.Q: (64, 128, 3)}, relabel=exl3_layers(4),
                              bits=4.0, head_bits=6)
            report = ra.inspect(root)
            alone = ra.inspect(root / "model.safetensors")
        self.assertEqual([(f["kind"], f["tensor"]) for f in report["findings"]],
                         [("bits-not-as-labelled", self.Q), ("bits-not-as-labelled", None)])
        self.assertEqual(report["findings"][0]["detail"], f"{self.Q}: the trellis holds 3 bits per weight, and "
                                                          "quantization_config.json says 4")
        self.assertEqual(report["findings"][1]["detail"], "the trellises hold 3.80 bits per weight without the output "
                                                          "layer, and the label says 4")
        self.assertEqual(alone["findings"], report["findings"])

    def test_labels_written_again_from_the_file_leave_the_mean_and_the_output_layer(self):
        with TemporaryDirectory() as tmp:
            body = ra.inspect(exl3_model(Path(tmp) / "body", exl3_layers(3), bits=4.0, head_bits=6))
            head = ra.inspect(exl3_model(Path(tmp) / "head", exl3_layers(4, head=5), bits=4.0, head_bits=6))
            side = exl3_model(Path(tmp) / "side", exl3_layers(3), bits=4.0, head_bits=6, mtp_bits=3)
            listed = ra.inspect(side)
            (side / "quantization_config.json").unlink()
            unlisted = ra.inspect(side)
        self.assertEqual([f["detail"] for f in body["findings"]],
                         ["the trellises hold 3.00 bits per weight without the output layer, and the label says 4"])
        self.assertEqual([f["detail"] for f in head["findings"]],
                         ["the output layer holds 5 bits per weight, and the label says 6"])
        # the rate of a side model does not excuse the listed tensors, which are the main model
        self.assertEqual(listed["findings"], body["findings"])
        # with config.json alone a side model at 3 bits cannot be told apart, and 3 is one of the labels
        self.assertEqual((unlisted["findings"], unlisted["exl3"]["tensors_labelled"]), ([], None))

    def test_a_side_model_labelled_without_bits_still_compares_the_mean_with_its_one_rate(self):
        with TemporaryDirectory() as tmp:
            side = exl3_model(Path(tmp) / "side", {key: (*shape, 2) for key, shape in LAYERS.items()},
                              relabel=exl3_layers(4), mtp_bits=4)
            (side / "quantization_config.json").unlink()  # config.json alone, and it names no `bits`
            report = ra.inspect(side)
        self.assertFalse(report["ok"])
        self.assertEqual([f["kind"] for f in report["findings"]], ["bits-not-as-labelled"])
        self.assertEqual([f["detail"] for f in report["findings"]],
                         ["the trellises hold 2.00 bits per weight without the output layer, and the label says 4"])
        self.assertEqual((report["exl3"]["bits_mean"], report["exl3"]["bits_label"]), (2.0, None))

    def test_a_tensor_storage_in_config_json_alone_still_compares_each_tensor(self):
        with TemporaryDirectory() as tmp:
            side = exl3_model(Path(tmp) / "side",
                              {"model.layers.0.self_attn.q_proj": (64, 128, 4),
                               "model.layers.0.mlp.down_proj": (192, 64, 3)},
                              relabel={"model.layers.0.self_attn.q_proj": (64, 128, 4),
                                       "model.layers.0.mlp.down_proj": (192, 64, 4)},
                              bits=3.4)  # the mean of 4 and 3, so only the per-tensor row can catch the lie
            embedded = json.loads((side / "quantization_config.json").read_text())
            (side / "config.json").write_text(json.dumps({"quantization_config": embedded}))
            (side / "quantization_config.json").unlink()
            report = ra.inspect(side)
            (side / "config.json").write_text(json.dumps({"quantization_config": [embedded]}))
            with self.assertRaisesRegex(ValueError, "config.json: quantization_config: expected an object"):
                ra.inspect(side)
        self.assertFalse(report["ok"])
        self.assertEqual([f["kind"] for f in report["findings"]], ["bits-not-as-labelled"])
        self.assertEqual([f["detail"] for f in report["findings"]],
                         ["model.layers.0.mlp.down_proj: the trellis holds 3 bits per weight, and config.json says 4"])
        self.assertEqual(report["exl3"]["tensors_labelled"], 2)
        self.assertEqual((report["exl3"]["bits_mean"], report["exl3"]["bits_label"]), (3.4, 3.4))

    def test_a_tensor_that_lost_its_trellis_is_caught_and_a_trellis_with_no_label_is_counted(self):
        with TemporaryDirectory() as tmp:
            layers = exl3_layers(4)
            del layers[self.Q]
            lost = ra.inspect(exl3_model(Path(tmp) / "lost", layers, relabel=exl3_layers(4), bits=4.0, head_bits=6))
            # the tensors of a side model have no row: bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-2.5bpw lists
            # 46702 of its 47900
            side = exl3_model(Path(tmp) / "side", {**exl3_layers(4), "mtp.0.w1": (64, 64, 2)}, relabel=exl3_layers(4),
                              bits=4.0, head_bits=6, mtp_bits=2)
            doc = json.loads((side / "quantization_config.json").read_text())
            del doc["tensor_storage"]["mtp.0.w1"]
            (side / "quantization_config.json").write_text(json.dumps(doc))
            side = ra.inspect(side)
        self.assertEqual([f["detail"] for f in lost["findings"]], [
            f"{self.Q}: quantization_config.json says EXL3 at 4 bits, and the file has no trellis for it"])
        self.assertEqual((side["findings"], side["exl3"]["tensors"], side["exl3"]["tensors_labelled"],
                          side["exl3"]["bits_mean"]), ([], 6, 5, 4.0))  # the mean is of the listed tensors
        self.assertIn("quantization_config.json lists 5 of them: the bits of the others are not compared",
                      ra.describe(side))

    def test_a_model_with_all_labels_written_again_shows_only_against_the_earlier_file(self):
        with TemporaryDirectory() as tmp:
            before = exl3_model(Path(tmp) / "before", exl3_layers(4), bits=4.0, head_bits=6)
            fewer = exl3_model(Path(tmp) / "fewer", {**exl3_layers(4), self.Q: (64, 128, 3)}, bits=3.8, head_bits=6)
            same = exl3_model(Path(tmp) / "same", exl3_layers(4), seeds={self.Q: 1}, bits=4.0, head_bits=6)
            for root in (fewer, same):
                self.assertTrue(ra.inspect(root)["ok"])
            fewer, same = ra.inspect(fewer, before=before), ra.inspect(same, before=before)
            copy = ra.inspect(exl3_model(Path(tmp) / "copy", exl3_layers(4), bits=4.0, head_bits=6), before=before)
        self.assertEqual([(f["kind"], f["unit"]) for f in fewer["findings"]],
                         [("silent-requant", f"{self.Q}.trellis")])
        self.assertIn("format 'EXL3 4 bits, I16 4x8x64' -> 'EXL3 3 bits, I16 4x8x48'", fewer["findings"][0]["detail"])
        self.assertEqual([(f["kind"], f["unit"]) for f in same["findings"]],
                         [("silent-requant", f"{self.Q}.suh"), ("silent-requant", f"{self.Q}.svh"),
                          ("silent-requant", f"{self.Q}.trellis")])
        self.assertIn("other bytes under the same type and shape since the earlier copy",
                      same["findings"][2]["detail"])
        self.assertEqual((copy["ok"], copy["ledger"]["sealed_units"], copy["ledger"]["silent_changes"]), (True, 16, 0))

    def test_a_file_with_no_labels_and_one_with_no_trellis_are_reported_and_not_failed(self):
        with TemporaryDirectory() as tmp:
            root = exl3_model(Path(tmp) / "m", exl3_layers(4), bits=4.0, head_bits=6)
            for name in ("config.json", "quantization_config.json"):
                (root / name).unlink()
            bare = ra.inspect(root)
            plain = ra.inspect(write_safetensors(Path(tmp) / "plain.safetensors",
                                                 {"w": ("F16", [4, 4], bytes(32)), "i": ("I16", [2, 2, 2], bytes(16))}))
        self.assertEqual((bare["ok"], bare["exl3"]["bits_label"], bare["exl3"]["tensors_labelled"]), (True, None, None))
        self.assertIn("no quantization_config.json beside the file: the bits of each tensor are not compared",
                      ra.describe(bare))
        self.assertIn("4 bits per weight without the output layer, no label", ra.describe(bare))
        self.assertEqual((plain["ok"], plain["exl3"], plain["not_audited"]), (True, None, {"F16": 1, "I16": 1}))
        self.assertEqual(ra.describe(plain), "no EXL3 tensor in the file\n  not EXL3: 1 F16 tensor, 1 I16 tensor")

    def test_shards_are_read_as_one_model_and_a_second_copy_of_a_tensor_needs_the_same_shape(self):
        # bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-2.5bpw repeats 12 of its tensors in a second file
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = exl3_layer(self.Q, 64, 128, 4)
            write_safetensors(root / "model-00001-of-00002.safetensors", first)
            write_safetensors(root / "model-00002-of-00002.safetensors", exl3_layer("lm_head", 64, 256, 6))
            report = ra.inspect(root)
            write_safetensors(root / "model-00003-of-00002.safetensors", exl3_layer(self.Q, 64, 128, 4, seed=1))
            twice = ra.inspect(root)
            units = {u["id"]: u["digest"] for u in ra.seal(root)}
            write_safetensors(root / "model-00004-of-00002.safetensors", exl3_layer(self.Q, 64, 128, 3))
            with self.assertRaisesRegex(ValueError, "is in two files with different shapes"):
                ra.inspect(root)
        self.assertEqual((report["exl3"]["tensors"], report["exl3"]["bits_mean"], report["exl3"]["head_bits"],
                          report["in_two_files"]), (2, 4.0, 6, 0))
        self.assertEqual((twice["exl3"]["tensors"], twice["in_two_files"], twice["ok"]), (2, 3, True))
        self.assertIn("3 tensors in two files with one shape: the last file by name is read", ra.describe(twice))
        self.assertEqual(units[f"{self.Q}.trellis"],
                         hashlib.sha256(exl3_layer(self.Q, 64, 128, 4, seed=1)[f"{self.Q}.trellis"][2]).hexdigest())

    def test_malformed_files_and_labels_are_refused(self):
        good = {"dtype": "I16", "shape": [1, 1, 16], "data_offsets": [0, 32]}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for header, message in (([], "header"), ({"a.trellis": {**good, "shape": [1, "1", 16]}}, "whole numbers"),
                                    ({"a.trellis": {**good, "data_offsets": [0, 64]}}, "not inside the file"),
                                    ({"a.trellis": {**good, "data_offsets": [8, 0]}}, "not inside the file"),
                                    ({"a.trellis": {**good, "dtype": 7}}, "expected a dtype"),
                                    ({"a.trellis": {"dtype": "I16"}}, "malformed")):
                head = json.dumps(header).encode()
                (root / "m.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + bytes(32))
                with self.subTest(header=header), self.assertRaisesRegex(ValueError, message):
                    ra.inspect(root / "m.safetensors")
            head = json.dumps({"a.trellis": good}).encode()
            (root / "m.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + bytes(32))
            for label, message in (("[", "quantization_config.json"), ("[]", "expected an object"),
                                   ('{"tensor_storage": []}', "an object under tensor_storage"),
                                   ('{"tensor_storage": {"a": 1}}', "tensor_storage.a: expected an object")):
                (root / "quantization_config.json").write_text(label)
                with self.subTest(label=label), self.assertRaisesRegex(ValueError, message):
                    ra.inspect(root)
            (root / "quantization_config.json").write_text('{"bits": "4", "head_bits": true, "tensor_storage": {}}')
            bare = ra.inspect(root)  # labels that are not numbers are no labels
            self.assertEqual((bare["ok"], bare["exl3"]["bits_label"], bare["exl3"]["head_bits_label"]),
                             (True, None, None))
            (root / "empty").mkdir()
            with self.assertRaisesRegex(ValueError, "no .safetensors file"):
                ra.inspect(root / "empty")


# What a tensor was before it was written in its type: {name: (bits, the values that source leaves)}.
SOURCES = {"2 bits": (2, lambda v: coarse(v, 2)), "3 bits": (3, lambda v: coarse(v, 3)),
           "Q4_K": (4, lambda v: through(Q4_K, v)), "IQ4_XS": (4, lambda v: through(IQ4_XS, v)),
           "IQ4_NL": (4, lambda v: through(IQ4_NL, v)), "Q8_0": (8, lambda v: through(Q8_0, v)),
           "floats": (32, lambda v: v)}
TARGETS = {"Q8_0": (Q8_0, 8), "Q4_K": (Q4_K, 4), "IQ4_XS": (IQ4_XS, 4), "IQ4_NL": (IQ4_NL, 4)}


def grid(tmp, values, name="grid.gguf", sources=SOURCES):
    """One tensor for every source written in every type, named 'source in type'."""
    return gguf_of(tmp, name, **{f"{source} in {target}": (kind, SOURCES[source][1](values))
                                 for source in sources for target, (kind, _) in TARGETS.items()})


class Matrix(unittest.TestCase):
    """Every source in every type the auditor reads. A source of fewer bits than the type is the fault."""

    def test_a_source_of_fewer_bits_is_caught_in_every_type_and_no_other_tensor_is(self):
        fewer = [f"{source} in {target}" for source, (bits, _) in SOURCES.items()
                 for target, (_, held) in TARGETS.items() if bits < held]
        self.assertEqual(len(fewer), 4 * 2 + 3)
        for kind in ("gauss", "uniform", "relu"):
            for seed in range(2):
                values = weights(random.Random(f"matrix/{kind}/{seed}"), kind, 256 * 8)
                with self.subTest(kind=kind, seed=seed), TemporaryDirectory() as tmp:
                    report = ra.inspect(grid(tmp, values))
                    self.assertEqual([f["tensor"] for f in report["findings"]], fewer)
                    self.assertEqual({f["kind"] for f in report["findings"]}, {"coarse-lattice"})
                    rows = {t["name"]: t["lattice"] for t in report["tensors"]}
                    self.assertEqual(len(rows), len(SOURCES) * len(TARGETS))
                    for source in ("IQ4_XS", "IQ4_NL"):
                        row = rows[f"{source} in Q8_0"]
                        self.assertEqual((row["source"], row["source_bits"]), ("IQ4", 4))
                    if kind != "relu":  # values of one sign use half the levels of a source that is even about zero
                        self.assertEqual([rows[name]["source_bits"] for name in fewer], [2] * 4 + [3] * 4 + [4] * 3)

    def test_two_sources_in_a_row_are_caught_and_the_one_of_fewest_bits_is_named(self):
        for kind in ("gauss", "uniform"):
            values = weights(random.Random(f"chain/{kind}"), kind, 256 * 16)
            with self.subTest(kind=kind), TemporaryDirectory() as tmp:
                report = ra.inspect(gguf_of(
                    tmp, a=(Q8_0, through(Q4_K, coarse(values, 2))), b=(Q8_0, through(Q4_K, coarse(values, 3))),
                    c=(Q8_0, through(IQ4_XS, through(Q4_K, values))), d=(Q8_0, through(Q4_K, through(IQ4_XS, values))),
                    e=(Q4_K, through(IQ4_XS, coarse(values, 2))), f=(Q4_K, through(Q4_K, through(Q4_K, values)))))
                self.assertEqual([f["tensor"] for f in report["findings"]], ["a", "b", "c", "d", "e"])
                # the last 4-bit type is the one whose levels the codes sit on
                self.assertEqual([(t["lattice"]["source"], t["lattice"]["source_bits"]) for t in report["tensors"]],
                                 [(None, 2), (None, 3), ("IQ4", 4), (None, 4), (None, 2), (None, None)])

    def test_weights_that_crowd_a_few_codes_hide_a_source_of_2_or_3_bits_in_q4_k(self):
        # A miss, kept here so that it stays known. One outlier, or the zeros of a sparse tensor, set the scale of
        # 16 values, and the rest use too few codes to show the gaps of the source.
        for kind, hidden in (("heavy", ["2 bits in Q4_K", "3 bits in Q4_K"]), ("sparse", ["3 bits in Q4_K"])):
            for seed in range(2):
                values = weights(random.Random(f"crowd/{kind}/{seed}"), kind, 256 * 8)
                with self.subTest(kind=kind, seed=seed), TemporaryDirectory() as tmp:
                    honest = grid(tmp, values, "honest.gguf", ("floats",))
                    names = [f"{source} in {target}" for source in ("2 bits", "3 bits") for target in TARGETS]
                    after = gguf_of(tmp, "after.gguf", **{
                        name: (TARGETS[name.split(" in ")[1]][0], SOURCES[name.split(" in ")[0]][1](values))
                        for name in names})
                    before = gguf_of(tmp, "before.gguf", **{name: (TARGETS[name.split(" in ")[1]][0], values)
                                                            for name in names})
                    self.assertEqual(ra.inspect(honest)["findings"], [])
                    alone = [f["tensor"] for f in ra.inspect(after)["findings"]]
                    for name in hidden:
                        self.assertNotIn(name, alone)
                    self.assertLessEqual({"2 bits in Q8_0", "3 bits in Q8_0"}, set(alone))  # 8 bits show them
                    against = ra.inspect(after, before=before)
                    self.assertEqual([f["unit"] for f in against["findings"] if f["kind"] == "silent-requant"], names)

    def test_a_part_of_a_tensor_from_fewer_bits(self):
        for kind in ("gauss", "uniform"):
            values = weights(random.Random(f"part/{kind}"), kind, 256 * 16)
            for share, caught in ((2, ["q8_0", "q4_k"]), (4, ["q8_0"])):
                cut = len(values) - len(values) // share
                with self.subTest(kind=kind, share=share), TemporaryDirectory() as tmp:
                    tensors = {"q8_0": (Q8_0, values[:cut] + through(Q4_K, values[cut:])),
                               "q4_k": (Q4_K, values[:cut] + coarse(values[cut:], 2))}
                    after = gguf_of(tmp, "after.gguf", **tensors)
                    report = ra.inspect(after)
                    # A miss, kept here so that it stays known: a quarter of a Q4_K tensor from 2 bits. The groups
                    # that are whole outweigh it in the sum over groups.
                    self.assertEqual([f["tensor"] for f in report["findings"]], caught)
                    self.assertEqual(report["tensors"][0]["lattice"]["source_bits"], 4)
                    sampled = ra.inspect(after, blocks=32)  # 32 of 128 blocks, evenly spaced, reach the last part
                    self.assertIn("q8_0", [f["tensor"] for f in sampled["findings"]])
                    self.assertEqual(sampled["tensors"][0]["blocks"], 32)
                    before = gguf_of(tmp, "before.gguf", q8_0=(Q8_0, values), q4_k=(Q4_K, values))
                    self.assertEqual([f["unit"] for f in ra.inspect(after, before=before)["findings"]
                                      if f["kind"] == "silent-requant"], ["q8_0", "q4_k"])

    def test_a_file_whose_rows_256_does_not_divide_holds_types_that_are_not_read(self):
        # llama-quant.cpp writes Q5_0 for Q4_K, Q5_1 for Q5_K, Q8_0 for Q6_K and IQ4_NL for IQ4_XS where 256 does not
        # divide the row, as in the 576 wide SmolLM2-135M. Of those the auditor reads Q8_0 and IQ4_NL.
        values = weights(random.Random("narrow"), "gauss", 576 * 8)
        with TemporaryDirectory() as tmp:
            rows = [("blk.0.attn_q.weight", [576, 8], 6, bytes(22 * 144)),  # Q5_0
                    ("blk.0.attn_v.weight", [576, 8], 7, bytes(24 * 144)),  # Q5_1
                    ("blk.0.ffn_down.weight", [576, 8], Q8_0,
                     encode(Q8_0, through(Q4_K, values[:4352]) + values[4352:])),
                    ("blk.1.ffn_down.weight", [576, 8], Q8_0, encode(Q8_0, values)),
                    ("blk.0.ffn_up.weight", [576, 8], IQ4_NL, encode(IQ4_NL, coarse(values, 2))),
                    ("blk.1.ffn_up.weight", [576, 8], IQ4_NL, encode(IQ4_NL, values)),
                    ("output.weight", [1024, 4], 14, bytes(210 * 16))]  # Q6_K
            report = ra.inspect(write_gguf(Path(tmp) / "narrow.gguf", rows))
        self.assertEqual([f["tensor"] for f in report["findings"]], ["blk.0.ffn_down.weight", "blk.0.ffn_up.weight"])
        self.assertEqual(report["not_audited"], {"Q5_0": 1, "Q5_1": 1, "Q6_K": 1})
        self.assertEqual([(t["name"], t["blocks"]) for t in report["tensors"]],
                         [(row[0], 144) for row in rows[2:6]])
        self.assertIn("codes not read: 1 Q5_0 tensor, 1 Q5_1 tensor, 1 Q6_K tensor", ra.describe(report))


EXL3_RATES = (2, 2.5, 3, 3.5, 4, 5, 6, 8)


class Exl3Matrix(unittest.TestCase):
    Q = "model.layers.0.self_attn.q_proj"

    def test_a_trellis_at_any_other_rate_than_its_label_is_caught(self):
        with TemporaryDirectory() as tmp:
            for said in EXL3_RATES:
                for held in EXL3_RATES:
                    with self.subTest(said=said, held=held):
                        root = exl3_model(Path(tmp) / f"{said}-{held}",
                                          {**exl3_layers(said, head=8), self.Q: (64, 128, held)},
                                          relabel=exl3_layers(said, head=8), bits=float(said), head_bits=8)
                        found = [(f["kind"], f["tensor"], f["detail"]) for f in ra.inspect(root)["findings"]]
                        mean = said + (held - said) * 64 * 128 / (2 * 64 * 128 + 2 * 192 * 64)
                        tensor = ("bits-not-as-labelled", self.Q, (f"{self.Q}: the trellis holds {held:g} bits per "
                                                                   f"weight, and quantization_config.json says "
                                                                   f"{said:g}"))
                        low = ("bits-not-as-labelled", None, (f"the trellises hold {mean:.2f} bits per weight without "
                                                              f"the output layer, and the label says {said:g}"))
                        # more bits than the label is no loss, so the mean is a finding only below it
                        self.assertEqual(found, [] if held == said else [tensor, low] if held < said else [tensor])

    def test_an_output_layer_below_its_label_is_caught_at_every_rate(self):
        with TemporaryDirectory() as tmp:
            for held in EXL3_RATES:
                with self.subTest(held=held):
                    report = ra.inspect(exl3_model(Path(tmp) / f"{held}", exl3_layers(4, head=held), bits=4.0,
                                                   head_bits=6))
                    self.assertEqual([f["detail"] for f in report["findings"]],
                                     [f"the output layer holds {held:g} bits per weight, and the label says 6"]
                                     if held < 6 else [])
                    self.assertEqual((report["exl3"]["head_bits"], report["exl3"]["head_bits_label"]), (held, 6))

    def test_a_small_tensor_with_fewer_bits_and_a_new_label_of_its_own_shows_only_against_the_earlier_file(self):
        # A miss, kept here so that it stays known. `bits` is the mean to a hundredth: 256 weights of 41216 at 3.5
        # bits leave it at 3.997.
        with TemporaryDirectory() as tmp:
            before = exl3_model(Path(tmp) / "before", {**exl3_layers(4), "model.layers.0.gate": (16, 16, 4)},
                                bits=4.0, head_bits=6)
            small = exl3_model(Path(tmp) / "small", {**exl3_layers(4), "model.layers.0.gate": (16, 16, 3.5)},
                               bits=4.0, head_bits=6)
            large = exl3_model(Path(tmp) / "large", {**exl3_layers(4), "model.layers.0.gate": (16, 16, 4),
                                                     self.Q: (64, 128, 3.5)}, bits=4.0, head_bits=6)
            alone, against = ra.inspect(small), ra.inspect(small, before=before)
            large = ra.inspect(large)
        self.assertEqual((alone["findings"], alone["exl3"]["bits_mean"]), ([], 3.9969))
        self.assertEqual([f["unit"] for f in against["findings"]],
                         ["model.layers.0.gate.trellis"])
        self.assertIn("format 'EXL3 4 bits, I16 1x1x64' -> 'EXL3 3.5 bits, I16 1x1x56'",
                      against["findings"][0]["detail"])
        self.assertEqual([f["detail"] for f in large["findings"]],
                         ["the trellises hold 3.90 bits per weight without the output layer, and the label says 4"])


ROWS, COLS = 16, 128  # tokens to choose from, and the width of a state


class KernelEngine:
    """A decoder with one weight matrix, and one kernel for a stream alone and another for a batch of two or more.

    `batched` is the injected fault: the weights the second kernel reads, where an honest engine reads the same ones
    in both. Each stream's state at a step is fixed by its name, so its tokens depend on the weights alone.
    """

    def __init__(self, held, batched=None):
        self.held, self.batched = held, held if batched is None else batched

    def run(self, plan):
        out = {name: {"id": name, "start": start, "tokens": [], "logprobs": []} for name, (start, _) in plan.items()}
        for step in range(max(start + count for start, count in plan.values())):
            active = [name for name, (start, count) in plan.items() if start <= step < start + count]
            matrix = self.batched if len(active) > 1 else self.held
            for name in active:
                rng = random.Random(f"{name}/{step - plan[name][0]}")
                state = [rng.gauss(0, 1) for _ in range(COLS)]
                logits = [40 * math.fsum(w * x for w, x in zip(matrix[r * COLS:(r + 1) * COLS], state, strict=True))
                          for r in range(ROWS)]
                token = max(range(ROWS), key=logits.__getitem__)
                out[name]["tokens"].append(token)
                out[name]["logprobs"].append(logits[token] - math.log(math.fsum(math.exp(x) for x in logits)))
        return out

    def parity(self, plan):
        """The batch-parity receipt: each stream alone, and all of them in the batch of `plan`."""
        solos = [{k: v for k, v in self.run({name: (0, count)})[name].items() if k != "start"}
                 for name, (_, count) in plan.items()]
        return {"schema": bp.SCHEMA, "engine": "kernels", "tolerance_nats": 0, "solo": solos,
                "batches": [{"id": "mixed", "streams": list(self.run(plan).values())}]}


KERNEL_PLAN = {"a": (0, 24), "b": (8, 8), "c": (12, 8)}  # a is alone at steps 0-7 and 20-23


class BatchedKernel(unittest.TestCase):
    """Both gates on one fault: the kernel for batches reads weights that went through fewer bits, or through
    another type of the same bits. The file the engine was given says nothing of it."""

    def run_both(self, kind, batched, tmp):
        values = weights(random.Random(f"kernel/{kind}"), "gauss", ROWS * COLS)
        held = through(kind, values)
        seen = held if batched is None else batched(held)
        report = bp.check(KernelEngine(held, seen).parity(KERNEL_PLAN))
        given = gguf_of(tmp, "given.gguf", w=(kind, held))
        resident = gguf_of(tmp, "resident.gguf", w=(kind, seen))  # the weights of the batched kernel, as labelled
        return report, ra.inspect(resident), ra.inspect(resident, before=given)

    def test_an_engine_with_the_same_weights_in_both_kernels_passes_in_every_type(self):
        for name, (kind, _) in TARGETS.items():
            with self.subTest(type=name), TemporaryDirectory() as tmp:
                report, alone, against = self.run_both(kind, None, tmp)
                self.assertTrue(report["ok"], report["findings"])
                self.assertEqual((report["exact"], report["crossings"]["join"], report["crossings"]["leave"]),
                                 (3, 3, 3))
                self.assertEqual((alone["findings"], against["findings"]), ([], []))

    def test_weights_through_fewer_bits_in_the_batched_kernel_are_caught_by_both_gates(self):
        for name, (kind, held) in TARGETS.items():
            for source, (bits, lower) in SOURCES.items():
                if bits >= held:
                    continue
                with self.subTest(type=name, source=source), TemporaryDirectory() as tmp:
                    report, alone, against = self.run_both(kind, lower, tmp)
                    first = {s["id"]: s["difference"] for s in report["batches"][0]["streams"]}
                    # a differs from the step b joins, and b and c from their first token: they are never alone
                    self.assertEqual({k: (d["step"], d["place"]) for k, d in first.items()},
                                     {"a": (8, "boundary"), "b": (8, "boundary"), "c": (12, "boundary")})
                    self.assertTrue(report["findings"][0]["detail"].endswith("at step 8, as b joined"))
                    self.assertEqual([f["kind"] for f in alone["findings"]], ["coarse-lattice"])
                    self.assertEqual(alone["tensors"][0]["lattice"]["source_bits"], bits)
                    self.assertEqual([f["kind"] for f in against["findings"]], ["coarse-lattice", "silent-requant"])

    def test_weights_through_another_type_of_the_same_bits_fail_parity_and_show_against_the_file(self):
        for name, other in (("Q4_K", IQ4_XS), ("IQ4_XS", Q4_K), ("IQ4_NL", Q4_K)):
            with self.subTest(type=name), TemporaryDirectory() as tmp:
                report, alone, against = self.run_both(TARGETS[name][0], lambda v, other=other: through(other, v),
                                                       tmp)
                self.assertFalse(report["ok"])
                self.assertEqual(report["batches"][0]["streams"][0]["difference"]["step"], 8)
                self.assertEqual(alone["findings"], [])  # 4 bits in 4 bits: no lattice to see
                self.assertEqual([(f["kind"], f["detail"]) for f in against["findings"]], [
                    ("silent-requant", "w: other bytes under the same type and shape since the earlier copy")])


class Cli(unittest.TestCase):
    def run_argv(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                cli.main(["requant-audit", *map(str, argv)])
                code = 0
            except SystemExit as exc:
                code = exc.code or 0
        return code, out.getvalue() + err.getvalue()

    def run_cli(self, doc, *argv):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            path.write_text(doc if isinstance(doc, str) else json.dumps(doc))
            return self.run_argv(path, *argv)

    def test_model_files_exit_1_on_a_finding_and_2_on_a_file_that_cannot_be_read(self):
        values = weights(random.Random(28), "gauss", 256 * 24)
        with TemporaryDirectory() as tmp:
            good = exl3_model(Path(tmp) / "good", exl3_layers(4), bits=4.0, head_bits=6)
            bad = exl3_model(Path(tmp) / "bad", exl3_layers(3), relabel=exl3_layers(4), bits=4.0, head_bits=6)
            old = gguf_of(tmp, "old.gguf", a=(Q4_K, values), b=(IQ4_XS, values))
            new = gguf_of(tmp, "new.gguf", a=(Q4_K, through(IQ4_XS, values)), b=(IQ4_XS, values))
            low = gguf_of(tmp, "low.gguf", a=(Q4_K, coarse(values, 2)))
            code, out = self.run_argv(good)
            self.assertEqual((code, out.splitlines()[0]), (0, "5 EXL3 tensors: 4 at 4 bits, 1 at 6 bits"))
            code, out = self.run_argv(bad)
            self.assertEqual((code, out.count("FINDING bits-not-as-labelled")), (1, 5))
            self.assertEqual(self.run_argv(bad, "--before", good)[1].count("FINDING silent-requant"), 4)
            self.assertEqual(self.run_argv(new)[0], 0)
            code, out = self.run_argv(new, "--before", old)
            self.assertEqual((code, out.count("FINDING")), (1, 1))
            self.assertIn("ledger: 3 sealed units over 2 checkpoints, 0 declared changes, 1 silent", out)
            report = json.loads(self.run_argv(low, "--json")[1])
            self.assertEqual((report["ok"], report["format"], kinds(report)), (False, "gguf", ["coarse-lattice"]))
            for argv, message in (((new, "--before", good), "are not both GGUF files"),
                                  ((good, "--resident-bytes", "10"), "this is a safetensors model"),
                                  ((Path(tmp) / "missing.gguf",), "No such file"),
                                  ((new, "--before", Path(tmp) / "missing.gguf"), "No such file")):
                code, out = self.run_argv(*argv)
                self.assertEqual(code, 2, out)
                self.assertIn(message, out)

    def test_exit_codes(self):
        rng = random.Random(15)
        good = receipt([quantize(draw(rng, "gauss", 32), 8)[0] for _ in range(32)])
        bad = receipt([requantize(draw(rng, "gauss", 32), 4) for _ in range(32)])
        code, out = self.run_cli(good)
        self.assertEqual((code, out.splitlines()[0]), (0, "1 tensor, 1024 codes read: 0 on a coarse lattice"))
        self.assertEqual(self.run_cli(bad)[0], 1)
        report = json.loads(self.run_cli(bad, "--json")[1])
        self.assertEqual((report["schema"], report["prov"], report["ok"]), (ra.REPORT_SCHEMA, "measured", False))

    def test_bad_receipts_exit_2(self):
        for doc, message in (("{", "Expecting"), ({"schema": "x"}, "schema must be"),
                             ({"schema": ra.SCHEMA}, "give tensors, a ledger, or both"),
                             (receipt({"id": "t", "bits": 4, "groups": [[0, 16]]}), "more than 4 bits hold"),
                             (receipt({"id": "t", "bits": 8, "groups": [[0.5]]}), "codes are whole numbers"),
                             (receipt({"id": "t", "bits": 8, "groups": []}), "non-empty list"),
                             (receipt({"id": "t", "bits": 8, "groups": [[1]], "zero": "0"}), "the whole code"),
                             (receipt([[1]], source=float("nan")), "source: expected a non-empty string"),
                             (receipt([[1]], extra=1), "unknown extra")):
            code, out = self.run_cli(doc)
            self.assertEqual(code, 2, out)
            self.assertIn(message, out)


if __name__ == "__main__":
    unittest.main()


class NumberPastTheFloatRange(unittest.TestCase):
    def test_a_whole_number_past_the_float_range_is_not_a_number(self):
        self.assertIsNone(ra._number(10 ** 400))
        self.assertIsNone(ra._number(-10 ** 400))

    def test_a_finite_number_is_kept(self):
        self.assertEqual(ra._number(4), 4)
        self.assertEqual(ra._number(3.5), 3.5)

    def test_a_bool_and_a_non_number_are_not_numbers(self):
        for value in (True, "4", None, float("nan"), float("inf")):
            with self.subTest(value=value):
                self.assertIsNone(ra._number(value))

    def test_a_label_past_the_float_range_leaves_the_audit_unlabelled(self):
        with TemporaryDirectory() as tmp:
            root = exl3_model(Path(tmp), exl3_layers(4), bits=4.0, head_bits=6)
            doc = json.loads((root / "quantization_config.json").read_text())
            doc["bits"] = 10 ** 400
            doc["head_bits"] = 10 ** 400
            doc["tensor_storage"]["model.layers.0.self_attn.q_proj"]["bits_per_weight"] = 10 ** 400
            (root / "quantization_config.json").write_text(json.dumps(doc))
            report = ra.inspect(root)
            self.assertEqual(report["findings"], [])
            self.assertTrue(report["ok"])
            self.assertIsNone(report["exl3"]["bits_label"])
            self.assertIsNone(report["exl3"]["head_bits_label"])


class FastPathParity(unittest.TestCase):
    @staticmethod
    def _ref_log_fisher(total, groups):
        if total <= 0 or not groups:
            return 0.0
        terms = [k * math.log(total) - math.lgamma(k + 1) for k in range(groups)]
        top = max(terms)
        return min(0.0, -total + top + math.log(math.fsum(math.exp(t - top) for t in terms)))

    @staticmethod
    def _ref_comb(hist, need, zero):
        tested, holes, odd = 0, [], []
        for code in range(min(hist) + 1, max(hist)):
            here, low, high = hist.get(code, 0), *sorted((hist.get(code - 1, 0), hist.get(code + 1, 0)))
            tested += low >= need
            if not here:
                holes += [code] * (low >= need)
            elif (here * ra.UNEVEN_RATIO <= low and ra._chernoff(here, low) >= need) or (
                    code != zero and here >= ra.UNEVEN_RATIO * high > 0 and ra._chernoff(here, high) >= need):
                odd.append(code)
        return tested, holes, odd if len(odd) >= ra.UNEVEN_NEEDED else []

    def test_log_fisher_matches_full_sum_across_regimes(self):
        cases = [
            (0.0, 0), (0.0, 64), (1e-9, 2048), (0.5, 2048), (1.0, 2048),
            (5.0, 1024), (5.0, 2048), (64.0, 64), (63.999999, 64), (64.000001, 64),
            (500.0, 2048), (2047.0, 2048), (2048.0, 2048), (1e5, 2048), (12.345, 3),
        ]
        for total, groups in cases:
            with self.subTest(total=total, groups=groups):
                self.assertEqual(ra.log_fisher(total, groups), self._ref_log_fisher(total, groups))

    def test_comb_matches_dense_scan_on_spikes_holes_and_boundaries(self):
        from collections import Counter

        # Key edge case: max count (12) < need (15), yet _chernoff(12, 1) = 18.82 >= 15.
        spike_below_need = Counter({-10: 1, -9: 12, -8: 1, 0: 12, 1: 1, 2: 12, 3: 1, 5: 12, 6: 1, 4: 1})
        # Unsorted insertion order with multiple holes and uneven peaks/dips.
        mixed = Counter({20: 40, 18: 40, 10: 40, 12: 40, 11: 0, 0: 60, -1: 5, 1: 5,
                         -5: 40, -6: 5, -4: 40, 5: 40, 4: 1, 6: 1, 8: 40, 7: 1, 9: 1})
        # Remove zero entry for standard Counter behavior, and also keep one with sparse gaps.
        del mixed[11]
        hists = [
            Counter({0: 1}),
            Counter({0: 50, 1: 50}),
            Counter({0: 50, 2: 50}),
            Counter({-128: 3, 127: 3, 0: 4}),
            spike_below_need,
            mixed,
        ]
        for hist in hists:
            for need in (0.0, 10.0, 15.0, 25.0):
                for zero in (0, 2, -9):
                    with self.subTest(keys=len(hist), need=need, zero=zero):
                        self.assertEqual(ra._comb(hist, need, zero), self._ref_comb(hist, need, zero))

    def test_lattice_handles_negative_int8_extremes_and_duplicate_table_values(self):
        # Negative int8 extremes and gap-1 vs coarse-gap cases.
        self.assertEqual(ra.lattice([-128, 0, 127])[1], 127)
        self.assertEqual(ra.lattice([-128, -127, 127]), (0.0, 1, None, 3))
        self.assertEqual(ra.lattice([-128, 127]), (0.0, 255, None, 2))
        # Custom table where a gap of 0 appears AFTER a gap of 1: min(gaps) must be 0, not 1.
        dup_table = (0, 1, 1, 10)
        self.assertEqual(ra.lattice([0, 1, 2, 3], table=dup_table), (0.0, 0, None, 4))

    def test_codes_refuses_bool_and_int_subclass(self):
        class IntSub(int):
            pass

        for bad in ([[1, True]], [[1, False]], [[1, IntSub(2)]]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "codes are whole numbers"):
                ra.check(receipt({"id": "t", "bits": 8, "groups": bad}))

    def test_gguf_dense_sparse_and_truncated_reads(self):
        rng = random.Random(77)
        # Dense tensor: 20 blocks (<= blocks=64 -> contiguous read); sparse tensor: 400 blocks (> 2 * take).
        dense_q8 = q8_0([requantize(draw(rng, "gauss", 32), 4) for _ in range(20)])
        sparse_q8 = q8_0([quantize(draw(rng, "gauss", 32), 8)[0] for _ in range(400)])
        sparse_iq4 = b"".join(bytes(2) + bytes(rng.getrandbits(8) for _ in range(16)) for _ in range(400))
        with TemporaryDirectory() as tmp:
            full = write_gguf(Path(tmp) / "m.gguf", [
                ("dense_q8", [20 * 32], Q8_0, dense_q8),
                ("sparse_q8", [400 * 32], Q8_0, sparse_q8),
                ("sparse_iq4", [400 * 32], IQ4_NL, sparse_iq4),
            ])
            rep = ra.audit_gguf(full, blocks=64)
            self.assertEqual([t["name"] for t in rep["tensors"]], ["dense_q8", "sparse_q8", "sparse_iq4"])
            self.assertEqual([f["tensor"] for f in rep["findings"]], ["dense_q8"])
            # Truncate past the last sampled block (k=63 -> block 393 of 400): stays readable.
            cut_tail = Path(tmp) / "cut_tail.gguf"
            cut_tail.write_bytes(full.read_bytes()[:-20])
            self.assertEqual(ra.audit_gguf(cut_tail, blocks=64), rep | {"source": str(cut_tail)})
            # Truncate inside the last sampled block of the sparse tensor (must raise the exact error).
            cut_sparse = Path(tmp) / "cut_sparse.gguf"
            cut_sparse.write_bytes(full.read_bytes()[:-200])
            with self.assertRaisesRegex(ValueError, "ends before its data does"):
                ra.audit_gguf(cut_sparse, blocks=64)
            # Truncate a single dense tensor (past the 24-byte GGUF alignment padding).
            dense_only = write_gguf(Path(tmp) / "d.gguf", [("dense_q8", [20 * 32], Q8_0, dense_q8)])
            dense_only.write_bytes(dense_only.read_bytes()[:-40])
            with self.assertRaisesRegex(ValueError, "ends before its data does"):
                ra.audit_gguf(dense_only, blocks=64)
