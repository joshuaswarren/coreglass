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
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import __main__ as cli
from coreglass import requant_audit as ra

F32, Q8_0 = 0, 8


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
        self.assertIn("codes not read: 1 F32 tensor (only Q8_0 is read)", ra.describe(report))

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


class Cli(unittest.TestCase):
    def run_cli(self, doc, *argv):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            path.write_text(doc if isinstance(doc, str) else json.dumps(doc))
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                try:
                    cli.main(["requant-audit", str(path), *argv])
                    code = 0
                except SystemExit as exc:
                    code = exc.code or 0
        return code, out.getvalue() + err.getvalue()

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
