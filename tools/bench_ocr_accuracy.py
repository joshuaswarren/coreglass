#!/usr/bin/env python3
"""G26: how well local tesseract reads thirteen fixed images of interface text.

    python3 tools/bench_ocr_accuracy.py -o out/ocr-accuracy-receipt.json

`tests/fixtures/ocr-benchmark/manifest.json` holds the expected text, the language and the SHA-256 of
each image: seven languages beside English, a mixed line, several lines, 12 px text, and labels beside
drawn icons. The images are synthetic renders, not captures of real programs.

The character error rate is the edit distance to the expected text over its length, so it can pass 1.
Line breaks count as spaces. Chinese and Japanese do not separate words, so spaces beside their signs
are dropped and a case that holds them has no word error rate. `confidence` is the mean of the word
confidences that tesseract reports, and null when it found no word.

Tesseract reads an icon as a letter or a sign, and those count as errors. The case with icons therefore
has a higher limit of its own (`max_cer` in the manifest), and each of its labels must be read exactly.

Exit 0: every case is at or under its limit (`--max-cer`, or its own) and no icon label is missing.
Exit 1: a case read worse than that. The receipt says `"ok": false` and names it.
Exit 2: a case, an image, a language or tesseract itself is missing or broken. No receipt is written,
and one from an earlier run at the same path is removed, so it cannot pass for this run.

`--generate-test-images` draws the images again and needs Pillow. It stops when no font has every sign
of a line, because a missing sign is drawn as an empty box, and when a line does not fit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
import tempfile
import time
import unicodedata
import zlib
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coreglass import action_loop

SCHEMA = "coreglass/ocr-accuracy/v1"
CASES_SCHEMA = "coreglass/ocr-accuracy-cases/v1"
CASE_DIR = ROOT / "tests/fixtures/ocr-benchmark"
# The manifest must hold these cases and no others, so a hard one cannot be dropped to pass.
CASES = ("english_simple", "english_punctuation", "chinese_text", "japanese_text", "arabic_text", "russian_text",
         "spanish_text", "french_text", "german_text", "mixed_english_chinese", "multi_line_layout",
         "small_font_ui", "icon_buttons")
PNG = b"\x89PNG\r\n\x1a\n"
TSV_HEADER = ["level", "page_num", "block_num", "par_num", "line_num", "word_num", "left", "top", "width", "height",
              "conf", "text"]
MAX_CER = 0.1
PSM = "6"  # one uniform block of text
TIMEOUT_S = 60
FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
         "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc")
CJK = r"[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef]"


class InputError(RuntimeError):
    """The benchmark cannot run: a missing or changed image, a broken manifest, a missing language."""


def edit_distance(a, b):
    """Insertions, deletions and substitutions that turn `a` into `b` (strings or lists)."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def normalize(text):
    text = " ".join(unicodedata.normalize("NFC", text).split())
    return re.sub(rf"(?<={CJK}) | (?={CJK})", "", text)


def error_rates(expected, read):
    """(character error rate, word error rate); the second is None for text without word breaks."""
    want, got = normalize(expected), normalize(read)
    cer = edit_distance(want, got) / len(want)
    if re.search(CJK, want):
        return cer, None
    return cer, edit_distance(want.split(), got.split()) / len(want.split())


def read_manifest(folder):
    path = Path(folder) / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["schema"] != CASES_SCHEMA:
            raise InputError(f"{path}: schema is not {CASES_SCHEMA}")
        cases = manifest["cases"]
        for case in cases:
            if not all(isinstance(case[key], str) and case[key] for key in ("name", "image", "language", "category")):
                raise InputError(f"{path}: a case has a field that is empty or no text: {case}")
            if type(case["size"]) is not int or case["size"] <= 0:
                raise InputError(f"{path}: {case['name']}: size must be a whole number above 0")
            if not isinstance(case["lines"], list) or not normalize(" ".join(case["lines"])):
                raise InputError(f"{path}: {case['name']} has no expected text")
            if not 0 <= case.get("max_cer", 0) < 1:
                raise InputError(f"{path}: {case['name']}: max_cer must be 0 or more and under 1")
            # The higher limit is for what tesseract reads in place of an icon; the label check comes with it.
            if ("max_cer" in case) != (case.get("icons") is True):
                raise InputError(f"{path}: {case['name']}: max_cer and \"icons\": true go together")
        names, images = [case["name"] for case in cases], {case["image"] for case in cases}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise InputError(f"{path}: cannot be read: {error!r}") from None
    if sorted(names) != sorted(CASES) or len(images) != len(CASES):
        raise InputError(f"{path}: needs each of the {len(CASES)} fixed cases once, with an image of its own: "
                         f"{', '.join(CASES)}")
    return manifest


def is_png(data):
    """True for a PNG whose chunks are all there, each with the checksum it states."""
    at = len(PNG)
    if not data.startswith(PNG):
        return False
    while at + 12 <= len(data):
        size = int.from_bytes(data[at:at + 4], "big")
        kind, body, end = data[at + 4:at + 8], data[at + 4:at + 8 + size], at + 12 + size
        if zlib.crc32(body).to_bytes(4, "big") != data[end - 4:end]:
            return False
        if kind == b"IEND":
            return end == len(data)
        at = end
    return False


def check_images(folder, cases):
    seen = {}
    for case in cases:
        path = Path(folder) / case["image"]
        if not path.is_file():
            raise InputError(f"{case['name']}: no image {path}")
        data = path.read_bytes()
        # tesseract takes a text file for a list of images, and would read those instead.
        if not is_png(data):
            raise InputError(f"{case['name']}: {path} is not a whole PNG image")
        digest = hashlib.sha256(data).hexdigest()
        if digest != case.get("sha256"):
            raise InputError(f"{case['name']}: {path} is not the image the manifest names (SHA-256)")
        if digest in seen:
            raise InputError(f"{case['name']}: {path} is the image of {seen[digest]}")
        seen[digest] = case["name"]


def tesseract(*args):
    return action_loop._run(["tesseract", *args], TIMEOUT_S, "ocr")


def check_languages(cases):
    """tesseract only warns about a missing language when another one of `eng+chi_sim` loads."""
    installed = {line.strip() for line in tesseract("--list-langs").stdout.splitlines()[1:]}
    missing = {lang for case in cases for lang in case["language"].split("+")} - installed
    if missing:
        raise InputError(f"tesseract has no language data for {', '.join(sorted(missing))}")


def word_confidences(table, text):
    """The confidence of each word in the TSV of tesseract; ValueError when it is malformed or not of `text`."""
    header, *rows = [line.split("\t") for line in table.removesuffix("\n").split("\n")]
    if header != TSV_HEADER:
        raise ValueError("the TSV has no header")
    if any(len(row) != len(TSV_HEADER) for row in rows):
        raise ValueError("a TSV row does not have 12 columns")
    words = [row for row in rows if row[11].strip()]
    if "".join("".join(row[11].split()) for row in words) != "".join(text.split()):
        raise ValueError("the text and the TSV hold different words")
    found = [float(row[10]) for row in words]
    if not all(math.isfinite(value) and 0 <= value <= 100 for value in found):
        raise ValueError("a word confidence is not between 0 and 100")
    return found


def read_image(path, language):
    """(text, mean word confidence or None, milliseconds) from one tesseract run."""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "read"
        start = time.perf_counter()
        proc = tesseract(str(path), str(base), "-l", language, "--psm", PSM, "txt", "tsv")
        ms = (time.perf_counter() - start) * 1000
        # Broken language data is only a warning while another language of the case loads.
        if "Failed loading language" in proc.stderr:
            raise InputError(f"{path}: tesseract could not load {language}: {proc.stderr.strip()}")
        try:
            text = base.with_suffix(".txt").read_text(encoding="utf-8")
            confidences = word_confidences(base.with_suffix(".tsv").read_text(encoding="utf-8"), text)
        except (OSError, ValueError) as error:
            raise InputError(f"{path}: tesseract left no readable result: {error}") from None
    return text, sum(confidences) / len(confidences) if confidences else None, ms


def run(folder, max_cer):
    """The receipt of one run over every case of the manifest."""
    cases = read_manifest(folder)["cases"]
    check_images(folder, cases)
    check_languages(cases)
    version = tesseract("--version").stdout.split("\n")[0].strip()
    if not re.match(r"tesseract v?\d", version):
        raise InputError(f"tesseract states no version: {version!r}")
    rows = []
    for case in cases:
        expected = "\n".join(case["lines"])
        text, confidence, ms = read_image(Path(folder) / case["image"], case["language"])
        cer, wer = error_rates(expected, text)
        limit = case.get("max_cer", max_cer)
        lost = [line for line in case["lines"] if line not in text.split()] if case.get("icons") else []
        rows.append({
            "name": case["name"], "image": case["image"], "sha256": case["sha256"],
            "language": case["language"], "category": case["category"],
            "expected": expected, "read": text.strip(), "exact": normalize(expected) == normalize(text),
            "char_error_rate": round(cer, 4), "word_error_rate": None if wer is None else round(wer, 4),
            "confidence": None if confidence is None else round(confidence, 2),
            "ms": round(ms, 2), "max_char_error_rate": limit, "labels_missing": lost,
            "ok": cer <= limit and not lost,
        })
    rates = [row["char_error_rate"] for row in rows]
    words = [row["word_error_rate"] for row in rows if row["word_error_rate"] is not None]
    failed = [row["name"] for row in rows if not row["ok"]]
    return {
        "schema": SCHEMA, "prov": "measured", "ok": not failed,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "gate": {"failed": failed},
        "summary": {
            "cases": len(rows), "exact": sum(row["exact"] for row in rows),
            "mean_char_error_rate": round(sum(rates) / len(rates), 4), "worst_char_error_rate": max(rates),
            "mean_word_error_rate": round(sum(words) / len(words), 4) if words else None,
            "mean_ms": round(sum(row["ms"] for row in rows) / len(rows), 2),
            "languages": sorted({lang for row in rows for lang in row["language"].split("+")}),
        },
        "cases": rows,
        "system": {"tesseract": version, "psm": int(PSM), "platform": f"{platform.system()} {platform.machine()}"},
    }


def pick_font(paths, size, text):
    """The first font that has a sign for every character of `text`."""
    from PIL import ImageFont

    for path in paths:
        try:
            font = ImageFont.truetype(path, size)
        except OSError:
            continue
        try:
            font.set_variation_by_name("Regular")  # a variable font opens at its thinnest weight
        except OSError:
            pass
        absent = bytes(font.getmask("\U0010ffff"))
        if all(bytes(font.getmask(sign)) != absent for sign in set(text) - {" "}):
            return font
    raise InputError(f"no font has every sign of {text!r}; name one with --font")


def draw_icon(draw, name, x, y):
    """A 24 px icon with its top left corner at (x, y)."""
    strokes = {"OK": [(2, 13, 9, 20), (9, 20, 22, 4)], "Cancel": [(4, 4, 20, 20), (20, 4, 4, 20)],
               "Next": [(2, 12, 21, 12), (13, 4, 21, 12), (13, 20, 21, 12)],
               "Back": [(3, 12, 22, 12), (11, 4, 3, 12), (11, 20, 3, 12)]}[name]
    for x0, y0, x1, y1 in strokes:
        draw.line((x + x0, y + y0, x + x1, y + y1), fill="black", width=3)


def generate(folder, fonts):
    """Draw every image of the manifest and record its SHA-256."""
    try:
        from PIL import Image, ImageDraw, features
    except ImportError:
        raise InputError("--generate-test-images needs Pillow") from None
    if not features.check("raqm"):
        raise InputError("Pillow has no Raqm here, so it would draw Arabic letters unjoined")
    manifest = read_manifest(folder)
    drawn = []
    for case in manifest["cases"]:
        size, lines, icons = case["size"], case["lines"], case.get("icons", False)
        font = pick_font([*fonts, *FONTS], size, "".join(lines))
        # Labels with an icon sit side by side; other lines go below each other.
        places = [(84 + 170 * i, 35) if icons else (50, 35 + round(size * 1.5) * i) for i in range(len(lines))]
        width = 50 + 170 * len(lines) if icons else 700
        image = Image.new("RGB", (width, places[-1][1] + 2 * size + 17), "white")
        draw = ImageDraw.Draw(image)
        for line, (x, y) in zip(lines, places):
            if draw.textbbox((x, y), line, font=font)[2] > (x + 130 if icons else width - 10):
                raise InputError(f"{case['name']}: {line!r} does not fit its image")
            draw.text((x, y), line, fill="black", font=font)
            if icons:
                draw_icon(draw, line, x - 34, y + 2)
        case["font"] = " ".join(font.getname())
        drawn.append((case, image))
    for case, image in drawn:  # only once every case could be drawn
        path = Path(folder) / case["image"]
        image.save(path)
        case["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = ",\n".join("    " + json.dumps(case, ensure_ascii=False) for case in manifest["cases"])
    (Path(folder) / "manifest.json").write_text(
        f'{{\n  "schema": "{CASES_SCHEMA}",\n  "cases": [\n{rows}\n  ]\n}}\n', encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Accuracy of local tesseract on fixed images of interface text")
    parser.add_argument("-o", "--output", type=Path, default=Path("out/ocr-accuracy-receipt.json"),
                        help="where the receipt goes (default: %(default)s)")
    parser.add_argument("--test-dir", type=Path, default=CASE_DIR, help="folder with manifest.json and its images")
    parser.add_argument("--max-cer", type=float, default=MAX_CER,
                        help="highest character error rate of a case without a limit of its own (default: %(default)s)")
    parser.add_argument("--generate-test-images", action="store_true", help="draw the images again first (needs Pillow)")
    parser.add_argument("--font", action="append", default=[], help="font file to try first when drawing (repeatable)")
    args = parser.parse_args(argv)

    try:
        args.output.unlink(missing_ok=True)
        if not 0 <= args.max_cer < 1:  # an empty read has a rate of 1
            raise InputError("--max-cer must be 0 or more and under 1")
        if args.generate_test_images:
            generate(args.test_dir, args.font)
        receipt = run(args.test_dir, args.max_cer)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                               encoding="utf-8")
    except (InputError, action_loop.ActionLoopError, OSError) as error:
        print(f"bench_ocr_accuracy: {error}", file=sys.stderr)
        return 2
    for row in receipt["cases"]:
        print(f"{'ok  ' if row['ok'] else 'FAIL'} {row['name']:24} CER {row['char_error_rate']:.4f}  {row['ms']:7.1f} ms")
    print(f"{receipt['summary']['exact']} of {len(receipt['cases'])} read exactly, "
          f"mean CER {receipt['summary']['mean_char_error_rate']:.4f}; receipt: {args.output}")
    if not receipt["ok"]:
        print(f"read too badly: {', '.join(receipt['gate']['failed'])}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
