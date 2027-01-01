"""The OCR accuracy benchmark (G26): a bad or missing input ends in a non-zero exit, never in a passing receipt."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import action_loop
from tools import bench_ocr_accuracy as bench

HAVE_TESSERACT = bool(shutil.which("tesseract"))
RECEIPT = bench.ROOT / "receipts/ocr-accuracy/receipt.json"
LANGUAGES = {"ara", "chi_sim", "deu", "eng", "fra", "jpn", "rus", "spa"}
HEADER = "\t".join(bench.TSV_HEADER)
START = "\t".join(["5", *"111111111"])
PAGE = f"{HEADER}\n" + "\t".join(["1", "1", *"000000", "700", "100", "-1", ""])


def perfect(data, _language):
    """Stands in for tesseract: reads each image as the text that the manifest expects."""
    cases = json.loads((bench.CASE_DIR / "manifest.json").read_text(encoding="utf-8"))["cases"]
    digest = hashlib.sha256(data).hexdigest()
    return next("\n".join(case["lines"]) for case in cases if case["sha256"] == digest), 95.0, 1.0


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


class Case(unittest.TestCase):
    """A copy of the committed images, and the receipt of an earlier run that passed."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "cases"
        shutil.copytree(bench.CASE_DIR, self.dir)
        self.manifest = self.dir / "manifest.json"
        self.out = Path(tmp.name) / "receipt.json"
        self.out.write_text('{"ok": true}', encoding="utf-8")
        self.data = Path(tmp.name) / "tessdata"
        self.data.mkdir()
        for lang in LANGUAGES:
            (self.data / f"{lang}.traineddata").write_text(lang, encoding="utf-8")

    def main(self):
        self.err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(self.err):
            return bench.main(["--test-dir", str(self.dir), "-o", str(self.out)])

    def answer(self, args, languages=LANGUAGES, version="tesseract 5.3.0"):
        if "--version" in args:
            return version
        return "\n".join([f'List of available languages in "{self.data}/" (8):', *sorted(languages)])

    def with_tesseract(self, run):
        pins = {lang: hashlib.sha256(lang.encode()).hexdigest() for lang in LANGUAGES}
        def process(command, *_args):
            return run(*command[1:])
        with mock.patch.object(action_loop, "_run", process), mock.patch.object(bench, "LANGUAGE_DATA", pins):
            return self.main()

    def stubbed(self, read=perfect, stderr="", **answers):
        with mock.patch.object(bench, "read_image", read):
            return self.with_tesseract(lambda *args: mock.Mock(stdout=self.answer(args, **answers), stderr=stderr))

    def fake_tesseract(self, text="Hello", tsv=f"{PAGE}\n{START}\t96.5\tHello\n", stderr=""):
        def run(*args):
            if "--psm" in args:
                Path(f"{args[1]}.txt").write_text(text, encoding="utf-8")
                Path(f"{args[1]}.tsv").write_text(tsv, encoding="utf-8")
            return mock.Mock(stdout=self.answer(args), stderr=stderr)
        return self.with_tesseract(run)

    def change_manifest(self, change):
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        change(manifest["cases"])
        self.manifest.write_text(json.dumps(manifest), encoding="utf-8")

    def pin(self):
        """Take the changed manifest for the committed one, to get past the pins and as far as tesseract."""
        digest = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        patch = mock.patch.object(bench, "MANIFEST_SHA256", digest)
        patch.start()
        self.addCleanup(patch.stop)

    def replace(self, name, data):
        """Another file under the image of a case, with its SHA-256 in the manifest."""
        def change(cases):
            row = next(row for row in cases if row["name"] == name)
            (self.dir / row["image"]).write_bytes(data)
            row["sha256"] = hashlib.sha256(data).hexdigest()
        self.change_manifest(change)

    def receipt(self):
        return json.loads(self.out.read_text(encoding="utf-8"))

    def assert_refused(self, code, reason):
        self.assertEqual(code, 2)
        self.assertRegex(self.err.getvalue(), reason)
        self.assertFalse(self.out.exists())


class Benchmark(Case):
    def test_a_good_run_passes(self):
        self.assertEqual(self.stubbed(), 0)
        receipt = self.receipt()
        self.assertTrue(receipt["ok"])
        self.assertEqual((receipt["summary"]["cases"], receipt["summary"]["exact"]), (13, 13))

    def test_a_missing_image_or_manifest_leaves_no_receipt(self):
        for name in ("test_08_french.png", "manifest.json"):
            with self.subTest(name):
                (self.dir / name).unlink()
                self.assert_refused(self.stubbed(), f"cannot read .*{name}")

    def test_a_changed_image_leaves_no_receipt(self):
        image = self.dir / "test_08_french.png"
        good = image.read_bytes()
        flipped = bytearray(good)
        flipped[len(good) // 2] ^= 1
        for name, data in {"empty": b"", "cut": good[:-20], "flipped bit": bytes(flipped),
                           "swapped": (self.dir / "test_01_english_simple.png").read_bytes()}.items():
            with self.subTest(name):
                image.write_bytes(data)
                self.assert_refused(self.stubbed(), "test_08_french.png is not the pinned file")

    def test_a_changed_manifest_leaves_no_receipt(self):
        original = self.manifest.read_bytes()
        for name, change in {
            "a case dropped": lambda cases: cases.pop(),
            "a case doubled": lambda cases: cases.append(cases[0]),
            "another language": lambda cases: cases[6].update(language="eng"),
            "no icons": lambda cases: cases[-1].pop("icons"),
            "another text": lambda cases: cases[0].update(lines=["D000"]),
        }.items():
            with self.subTest(name):
                self.manifest.write_bytes(original)
                self.change_manifest(change)
                self.assert_refused(self.stubbed(), "manifest.json is not the pinned file")
        # A text file instead of an image, which tesseract takes for a list of images to read.
        self.manifest.write_bytes(original)
        self.replace("english_simple", str(bench.CASE_DIR / "test_01_english_simple.png").encode())
        self.assert_refused(self.stubbed(), "manifest.json is not the pinned file")

    def test_a_missing_language_leaves_no_receipt(self):
        self.assert_refused(self.stubbed(languages=LANGUAGES - {"chi_sim"}), "no language data for chi_sim")

    def test_other_language_data_leaves_no_receipt(self):
        shutil.copy(self.data / "fra.traineddata", self.data / "eng.traineddata")
        self.assert_refused(self.stubbed(), "eng.traineddata is not the pinned file")

    def test_a_receipt_that_cannot_be_written_whole_is_not_there(self):
        write = Path.write_text

        def full(path, text, **kwargs):
            write(path, text[:-1], **kwargs)  # all but the last line break, so it still reads as JSON
            raise OSError("no space left")
        with mock.patch.object(Path, "write_text", full):
            self.assert_refused(self.stubbed(), "no space left")
        self.assertEqual(sorted(path.name for path in self.out.parent.iterdir()), ["cases", "tessdata"])

    def test_a_log_in_ascii_does_not_change_the_exit_status(self):
        self.out = self.out.with_name("réceipt.json")
        log = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
        with mock.patch.object(io, "StringIO", lambda: log):
            self.assertEqual(self.stubbed(), 0)
        self.assertIn(b"r\\xe9ceipt.json", log.buffer.getvalue())

    def test_a_closed_log_does_not_change_the_exit_status(self):
        with mock.patch.object(bench.sys, "stdout", None):
            bench.say("nobody reads this")

    def test_a_pipe_for_an_image_leaves_no_receipt(self):
        (self.dir / "test_08_french.png").unlink()
        os.mkfifo(self.dir / "test_08_french.png")
        self.assert_refused(self.stubbed(), "cannot read .*test_08_french.png")

    @unittest.skipUnless(Path("/dev/full").exists(), "needs /dev/full")
    def test_a_full_log_does_not_change_the_exit_status(self):
        (self.dir / "test_08_french.png").unlink()
        for unbuffered in ([], ["-u"]):
            with self.subTest(unbuffered), open("/dev/full", "w", encoding="utf-8") as full:
                command = [sys.executable, *unbuffered, bench.__file__, "--test-dir", str(self.dir), "-o", str(self.out)]
                self.assertEqual(subprocess.run(command, stdout=full, stderr=full, check=False).returncode, 2)

    def test_output_that_is_no_text_leaves_no_receipt(self):
        error = UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
        with mock.patch.object(action_loop.subprocess, "run", side_effect=error):
            self.assert_refused(self.main(), "invalid start byte")

    def test_an_image_changed_after_its_check_is_not_read(self):
        def read(data, language):
            for image in self.dir.glob("*.png"):
                image.write_bytes(b"changed")
            return perfect(data, language)
        self.assertEqual(self.stubbed(read), 0)

    def test_a_fault_that_tesseract_only_prints_leaves_no_receipt(self):
        self.assertEqual(self.fake_tesseract(stderr="Estimating resolution as 232\nDetected 3 diacritics\n"), 1)
        for fault in ("Failed loading language 'chi_sim'", "Bad magic number on dawg: 213 vs 42",
                      "libpng warning: IEND: invalid"):
            with self.subTest(fault):
                self.assert_refused(self.fake_tesseract(stderr=f"Estimating resolution as 232\n{fault}\n"), fault)

    def test_missing_tesseract_leaves_no_receipt(self):
        with mock.patch.object(action_loop.subprocess, "run", side_effect=FileNotFoundError):
            self.assert_refused(self.main(), "tesseract not found")

    def test_tesseract_without_a_version_leaves_no_receipt(self):
        self.assert_refused(self.stubbed(version=""), "states no version")

    def test_a_fault_of_the_first_calls_leaves_no_receipt(self):
        self.assert_refused(self.stubbed(stderr="ERROR: ld.so: object cannot be preloaded"), "reports a fault: ERROR")

    def test_malformed_tesseract_output_leaves_no_receipt(self):
        self.assertEqual(self.fake_tesseract(), 1)  # well formed, but the same text for every image
        for tsv, reason in (("", "no header"), ("conf\ttext\n", "no header"), (f"{HEADER}\n", "one page"),
                            (f"{PAGE}\n", "different words"),
                            (f"{HEADER}\n{START}\t96\tHello\n", "one page"),
                            (f"{PAGE}\n1{START[1:]}\t-1\t\n{START}\t96\tHello\n", "one page"),
                            (f"{PAGE}\n{START}\t96\tOther\n", "different words"),
                            (f"{PAGE}\n{START}\tNaN\tHello\n", "out of range"),
                            (f"{PAGE}\n{START}\t101\tHello\n", "out of range"),
                            (f"{PAGE}\n{START}\t-1\tHello\n", "has no confidence"),
                            (f"{PAGE}\n9{START[1:]}\t-1\t\n{START}\t96\tHello\n", "out of range"),
                            (f"{PAGE}\n{START[:-1]}-1\t96\tHello\n", "out of range"),
                            (f"{PAGE}\n{START[:-3]}0\t1\t96\tHello\n", "out of range"),
                            (f"{PAGE}\n{START[:-3]}700\t1\t96\tHello\n", "outside the page"),
                            (f"{PAGE}\n5\t-1{START[3:]}\t96\tHello\n", "out of range"),
                            (f"{PAGE}\n5\t2{START[3:]}\t96\tHello\n", "out of range"),
                            (f"{PAGE}\n5\t1\t0{START[5:]}\t96\tHello\n", "out of range"),
                            (f"{PAGE}\n{START}\t96\n", "12 columns"),
                            (f"{PAGE}\n2{START[1:]}\tno\t\n{START}\t96\tHello\n", "could not convert"),
                            (f"{PAGE}\nX{START[1:]}\t96\tHello\n", "invalid literal"),
                            (f"{PAGE}\n4{START[1:]}\t96\tHello\n", "is not a word")):
            with self.subTest(tsv=tsv):
                self.assert_refused(self.fake_tesseract(tsv=tsv), reason)
        for text in ("", "Hel lo"):
            with self.subTest(text=text):
                self.assert_refused(self.fake_tesseract(text=text), "different words")

    def test_one_badly_read_case_fails_the_run(self):
        def read(data, language):
            return ("D000 000000", 20.0, 1.0) if language == "chi_sim" else perfect(data, language)
        self.assertEqual(self.stubbed(read), 1)
        receipt = self.receipt()
        self.assertEqual((receipt["ok"], receipt["gate"]["failed"]), (False, ["chinese_text"]))

    def test_too_much_read_from_icons_fails_the_run(self):
        icons = (self.dir / "test_13_icon_buttons.png").read_bytes()

        def read(data, language):
            return ("vvv OK XXX Cancel >>> Next €€€ Back", 90.0, 1.0) if data == icons else perfect(data, language)
        self.assertEqual(self.stubbed(read), 1)
        row = self.receipt()["cases"][-1]
        self.assertEqual((row["labels_missing"], row["max_char_error_rate"]), ([], 0.5))

    def test_the_means_are_of_the_rates_before_rounding(self):
        def read(data, language):
            text, confidence, ms = perfect(data, language)
            icons = text.replace("OK\nCancel\nNext\nBack", "v OK X Cancel > Next € Back")
            return icons.replace("Apply", "Appiy"), confidence, ms
        self.assertEqual(self.stubbed(read), 0)
        # The rounded rates, 0.4211 and 0.0385, would give 0.0354.
        self.assertEqual(self.receipt()["summary"]["mean_char_error_rate"], 0.0353)
        self.assertEqual(self.receipt()["summary"]["worst_char_error_rate"], 0.4211)

    def test_a_lost_icon_label_fails_the_run_under_the_error_limit(self):
        icons = (self.dir / "test_13_icon_buttons.png").read_bytes()

        def read(data, language):
            return ("OK Next Back", 90.0, 1.0) if data == icons else perfect(data, language)
        self.assertEqual(self.stubbed(read), 1)
        row = self.receipt()["cases"][-1]
        self.assertLess(row["char_error_rate"], row["max_char_error_rate"])
        self.assertEqual(row["labels_missing"], ["Cancel"])


@unittest.skipUnless(HAVE_TESSERACT, "needs local tesseract")
class RealTesseract(Case):
    """English only, so that these need no more language data than tesseract brings along."""

    def english(self):
        self.change_manifest(lambda cases: cases.__setitem__(slice(None), [c for c in cases if c["language"] == "eng"]))
        self.pin()

    def test_english_is_read(self):
        self.english()
        # OpenMP prints both of these on stderr, and neither is a fault.
        prints = {"OMP_DISPLAY_ENV": "TRUE", "OMP_DISPLAY_AFFINITY": "TRUE", "OMP_THREAD_LIMIT": "2"}
        with mock.patch.dict(os.environ, prints):
            self.assertEqual(self.main(), 0, self.err.getvalue())
        self.assertGreater(len({row["confidence"] for row in self.receipt()["cases"]}), 1)

    def test_bad_images_fail_also_when_they_are_the_pinned_ones(self):
        self.replace("english_simple", b"\x89PNG\r\n\x1a\nand nothing else")
        self.english()
        self.assert_refused(self.main(), "tesseract .* exited")
        self.replace("english_simple", (bench.CASE_DIR / "test_03_chinese.png").read_bytes())
        self.pin()
        self.assertEqual(self.main(), 1)
        self.assertEqual(self.receipt()["gate"]["failed"], ["english_simple"])

    def test_the_english_model_is_over_the_limit_on_every_other_language(self):
        others = [(case, data) for case, data in bench.read_cases(bench.CASE_DIR) if case["language"] != "eng"]
        self.assertEqual(len(others), 8)
        for case, data in others:
            with self.subTest(case["name"]):
                text, _, _ = bench.read_image(data, "eng")
                self.assertGreater(bench.error_rates(" ".join(case["lines"]), text)[0], bench.MAX_CER)


class Fonts(unittest.TestCase):
    def test_a_font_without_a_regular_instance_is_still_used(self):
        font = mock.Mock()
        font.set_variation_by_name.side_effect = ValueError("b'Regular' is not in list")
        font.getmask.side_effect = str.encode
        pil = mock.Mock()
        pil.ImageFont.truetype.return_value = font
        with mock.patch.dict(sys.modules, {"PIL": pil}):
            self.assertIs(bench.pick_font(["italic.ttf"], 24, "Hello World"), font)


class Committed(unittest.TestCase):
    def test_the_receipt_is_of_the_committed_images(self):
        cases = [case for case, _ in bench.read_cases(bench.CASE_DIR)]
        self.assertEqual({lang for case in cases for lang in case["language"].split("+")}, LANGUAGES)
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["manifest_sha256"], bench.MANIFEST_SHA256)
        self.assertEqual([(row["name"], row["sha256"], row["expected"]) for row in receipt["cases"]],
                         [(case["name"], case["sha256"], "\n".join(case["lines"])) for case in cases])


if __name__ == "__main__":
    unittest.main()
