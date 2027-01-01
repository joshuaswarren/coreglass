"""The OCR accuracy benchmark (G26): a bad or missing input ends in a non-zero exit, never in a passing receipt."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import action_loop
from tools import bench_ocr_accuracy as bench

HAVE_TESSERACT = bool(shutil.which("tesseract"))
RECEIPT = bench.ROOT / "receipts/ocr-accuracy/receipt.json"
LANGUAGES = {"ara", "chi_sim", "deu", "eng", "fra", "jpn", "rus", "spa"}


def perfect(path, _language):
    """Stands in for tesseract: reads each image as the text that the manifest expects."""
    cases = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))["cases"]
    return next("\n".join(case["lines"]) for case in cases if case["image"] == path.name), 95.0, 1.0


class Rates(unittest.TestCase):
    def test_character_error_rate_is_edit_distance_over_length(self):
        # The sentences that did not fit their images; one minus the difflib ratio said 0.082 and 0.036.
        cer, _ = bench.error_rates("Bonjour le monde ceci est un test", "Bonjour le monde ceci est un")
        self.assertAlmostEqual(cer, 5 / 33)
        cer, _ = bench.error_rates("Hola mundo esto es una prueba", "Hola mundo esto es una prue")
        self.assertAlmostEqual(cer, 2 / 29)
        self.assertEqual(bench.error_rates("abc", ""), (1.0, 1.0))

    def test_an_extra_word_is_one_word_error(self):
        self.assertEqual(bench.error_rates("a b c d", "x a b c d")[1], 0.25)

    def test_line_breaks_are_spaces(self):
        self.assertEqual(bench.error_rates("one\ntwo", "one two\n"), (0.0, 0.0))

    def test_text_without_word_breaks_has_no_word_error_rate(self):
        self.assertEqual(bench.error_rates("你好 世界", "你 好世界"), (0.0, None))
        self.assertEqual(bench.error_rates("你好", "00"), (1.0, None))


class Benchmark(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "cases"
        shutil.copytree(bench.CASE_DIR, self.dir)
        self.out = Path(tmp.name) / "receipt.json"
        self.out.write_text('{"ok": true}', encoding="utf-8")  # an earlier run passed

    def main(self, *args):
        self.err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(self.err):
            return bench.main(["--test-dir", str(self.dir), "-o", str(self.out), *args])

    def stubbed(self, read=perfect, languages=LANGUAGES):
        def run(*_args):
            return mock.Mock(stdout="\n".join(["languages:", *sorted(languages)]))
        with mock.patch.object(bench, "tesseract", run), mock.patch.object(bench, "read_image", read):
            return self.main()

    def change_manifest(self, change):
        path = self.dir / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        change(manifest["cases"])
        path.write_text(json.dumps(manifest), encoding="utf-8")

    def assert_refused(self, code, reason):
        self.assertEqual(code, 2)
        self.assertRegex(self.err.getvalue(), reason)
        self.assertFalse(self.out.exists())

    def test_a_good_run_passes(self):
        self.assertEqual(self.stubbed(), 0)
        receipt = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertTrue(receipt["ok"])
        self.assertEqual((receipt["summary"]["cases"], receipt["summary"]["exact"]), (13, 13))

    def test_a_missing_image_leaves_no_receipt(self):
        (self.dir / "test_08_french.png").unlink()
        self.assert_refused(self.stubbed(), "french_text: no image")

    def test_a_changed_image_leaves_no_receipt(self):
        (self.dir / "test_08_french.png").write_bytes((self.dir / "test_01_english_simple.png").read_bytes())
        self.assert_refused(self.stubbed(), "french_text: .* is not the image")

    def test_a_missing_language_leaves_no_receipt(self):
        self.assert_refused(self.stubbed(languages=LANGUAGES - {"chi_sim"}), "no language data for chi_sim")

    def test_missing_tesseract_leaves_no_receipt(self):
        with mock.patch.object(action_loop.subprocess, "run", side_effect=FileNotFoundError):
            self.assert_refused(self.main(), "tesseract not found")

    def test_a_bad_manifest_leaves_no_receipt(self):
        changes = {
            "no expected text": lambda cases: cases[0].update(lines=[" "]),
            "or more cases": lambda cases: cases.__delitem__(slice(9, None)),
            "name of its own": lambda cases: cases[1].update(name=cases[0]["name"]),
            "cannot be read": lambda cases: cases[0].pop("image"),
            "max_cer must be": lambda cases: cases[0].update(max_cer=1),
        }
        original = (self.dir / "manifest.json").read_bytes()
        for reason, change in changes.items():
            with self.subTest(reason):
                (self.dir / "manifest.json").write_bytes(original)
                self.change_manifest(change)
                self.assert_refused(self.stubbed(), reason)
        (self.dir / "manifest.json").unlink()
        self.assert_refused(self.stubbed(), "cannot be read")

    def test_one_badly_read_case_fails_the_run(self):
        def read(path, language):
            return ("D000 000000", 20.0, 1.0) if language == "chi_sim" else perfect(path, language)
        self.assertEqual(self.stubbed(read), 1)
        receipt = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual((receipt["ok"], receipt["gate"]["failed"]), (False, ["chinese_text"]))

    def test_a_lost_icon_label_fails_the_run_under_the_error_limit(self):
        def read(path, language):
            return ("OK Next Back", 90.0, 1.0) if "icon" in path.name else perfect(path, language)
        self.assertEqual(self.stubbed(read), 1)
        row = json.loads(self.out.read_text(encoding="utf-8"))["cases"][-1]
        self.assertLess(row["char_error_rate"], row["max_char_error_rate"])
        self.assertEqual(row["labels_missing"], ["Cancel"])

    @unittest.skipUnless(HAVE_TESSERACT, "needs local tesseract")
    def test_real_tesseract_reads_english_and_refuses_bad_images(self):
        # English only, so that the test needs no more language data than tesseract brings along.
        def english(cases):
            kept = [case for case in cases if case["language"] == "eng"]
            cases[:] = [{**case, "name": f"{case['name']}_{i}"} for i in range(2) for case in kept]
        self.change_manifest(english)
        self.assertEqual(self.main(), 0, self.err.getvalue())
        confidences = {row["confidence"] for row in json.loads(self.out.read_text(encoding="utf-8"))["cases"]}
        self.assertGreater(len(confidences), 1)

        image = self.dir / "test_01_english_simple.png"

        def replace(data):
            image.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            self.change_manifest(lambda cases: [case.update(sha256=digest) for case in cases
                                                if case["image"] == image.name])
        replace(b"not an image")
        self.assert_refused(self.main(), "tesseract .* exited")
        replace((bench.CASE_DIR / "test_12_small_font.png").read_bytes())
        self.assertEqual(self.main(), 1)
        self.assertFalse(json.loads(self.out.read_text(encoding="utf-8"))["ok"])


class Committed(unittest.TestCase):
    def test_the_receipt_is_of_the_committed_images(self):
        cases = bench.read_manifest(bench.CASE_DIR)["cases"]
        bench.check_images(bench.CASE_DIR, cases)
        self.assertEqual({lang for case in cases for lang in case["language"].split("+")}, LANGUAGES)
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertTrue(receipt["ok"])
        self.assertEqual([(row["name"], row["sha256"], row["expected"]) for row in receipt["cases"]],
                         [(case["name"], case["sha256"], "\n".join(case["lines"])) for case in cases])


if __name__ == "__main__":
    unittest.main()
