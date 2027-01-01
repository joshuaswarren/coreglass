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

The manifest is pinned here by its SHA-256 and pins each image, so a damaged, swapped or dropped case
never gets as far as a score. Each case may have a character error rate of 0.04; the English model on
the image of any other language is over that. Tesseract reads an icon as a letter or a sign, and those
count as errors: the case with icons has a limit of 0.5, and each of its labels must be read exactly.

The language data is pinned too: tessdata_fast 4.1.0, which the packages of Debian and Ubuntu install.
Tesseract reads on without a word when part of such a file is damaged.

Exit 0: every case is at or under its limit and no icon label is missing.
Exit 1: a case read worse than that. The receipt says `"ok": false` and names it.
Exit 2: the manifest, an image or the language data is missing or changed, tesseract is missing or reports
a fault, or the output cannot be written. This run then writes no receipt and removes an earlier one at
the same path. An earlier one stays when it cannot be removed, and when the command line cannot be parsed,
so check the exit status before you read a receipt.

`--generate-test-images` only draws the images of the manifest again, and prints the SHA-256 to put in
`MANIFEST_SHA256`. It needs Pillow. It stops when no font has every sign of a line, because a missing
sign is drawn as an empty box, and when a line does not fit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import tempfile
import time
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coreglass import action_loop

SCHEMA = "coreglass/ocr-accuracy/v1"
CASES_SCHEMA = "coreglass/ocr-accuracy-cases/v1"
CASE_DIR = ROOT / "tests/fixtures/ocr-benchmark"
MANIFEST_SHA256 = "4603af03f8a7068e5313381b12998ce8d0087ed890a8de8a5d06ea4d9f9d6abd"
# tessdata_fast 4.1.0 (github.com/tesseract-ocr/tessdata_fast), SHA-256 of each NAME.traineddata
LANGUAGE_DATA = {
    "ara": "e3206d3dc87fd50c24a0fb9f01838615911d25168f4e64415244b67d2bb3e729",
    "chi_sim": "a5fcb6f0db1e1d6d8522f39db4e848f05984669172e584e8d76b6b3141e1f730",
    "deu": "19d219bbb6672c869d20a9636c6816a81eb9a71796cb93ebe0cb1530e2cdb22d",
    "eng": "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
    "fra": "ced037562e8c80c13122dece28dd477d399af80911a28791a66a63ac1e3445ca",
    "jpn": "1f5de9236d2e85f5fdf4b3c500f2d4926f8d9449f28f5394472d9e8d83b91b4d",
    "rus": "e16e5e036cce1d9ec2b00063cf8b54472625b9e14d893a169e2b0dedeb4df225",
    "spa": "6f2e04d02774a18f01bed44b1111f2cd7f3ba7ac9dc4373cd3f898a40ea6b464",
}
TSV_HEADER = ["level", "page_num", "block_num", "par_num", "line_num", "word_num", "left", "top", "width", "height",
              "conf", "text"]
MAX_CER = 0.04
MAX_CER_ICONS = 0.5
PSM = "6"  # one uniform block of text
TIMEOUT_S = 60
# Not the config files `txt` and `tsv`, which could set anything, such as another --psm.
OUTPUTS = ("-c", "tessedit_create_txt=1", "-c", "tessedit_create_tsv=1")
# What tesseract prints about a sound image with sound language data. It exits 0 on most faults of either.
NOTICE = re.compile(r"Estimating resolution as \d+|Detected \d+ diacritics|Empty page!!"
                    r"|Warning: Invalid resolution \d+ dpi\. Using \d+ instead\.")
FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
         "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc")
CJK = r"[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef]"


class InputError(RuntimeError):
    """The benchmark cannot run: a missing or changed image or manifest, a missing language."""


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


def read_pinned(path, sha256):
    """The bytes of a file, when they are the ones that `sha256` names."""
    if not Path(path).is_file():  # a pipe would block the read
        raise InputError(f"cannot read {path}: no such file")
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise InputError(f"cannot read {path}: {error.strerror}") from None
    if hashlib.sha256(data).hexdigest() != sha256:
        raise InputError(f"{path} is not the pinned file (its SHA-256 is not {sha256})")
    return data


def read_cases(folder):
    """(case, bytes of its image) for each case of the pinned manifest, all of them the committed ones."""
    cases = json.loads(read_pinned(Path(folder) / "manifest.json", MANIFEST_SHA256))["cases"]
    return [(case, read_pinned(Path(folder) / case["image"], case["sha256"])) for case in cases]


def tesseract(*args):
    """What one run of tesseract prints. Any line on stderr beside its known notices is a fault."""
    # One OpenMP thread, and no setting of the caller: some make OpenMP print on stderr.
    env = {name: value for name, value in os.environ.items() if not name.startswith(("OMP_", "GOMP_", "KMP_"))}
    proc = action_loop._run(["tesseract", *args], TIMEOUT_S, "ocr", env | {"OMP_THREAD_LIMIT": "1"})
    faults = [line for line in proc.stderr.splitlines() if line.strip() and not NOTICE.fullmatch(line.strip())]
    if faults:
        raise InputError(f"tesseract reports a fault: {'; '.join(faults)}")
    return proc.stdout


def check_language_data(languages):
    """Each language is installed and its data is the pinned one."""
    header, *installed = tesseract("--list-langs").splitlines() or [""]
    missing = set(languages) - {line.strip() for line in installed}
    if missing:
        raise InputError(f"tesseract has no language data for {', '.join(sorted(missing))}")
    folder = re.search(r'"(.+)"', header)
    if not folder:
        raise InputError("tesseract does not name its language data folder; version 5 does")
    for lang in languages:
        read_pinned(Path(folder[1]) / f"{lang}.traineddata", LANGUAGE_DATA[lang])


def word_confidences(table, text):
    """The confidence of each word in the TSV of tesseract; ValueError when it is malformed or not of `text`."""
    header, *rows = [line.split("\t") for line in table.removesuffix("\n").split("\n")]
    if header != TSV_HEADER:
        raise ValueError("the TSV has no header")
    if any(len(row) != len(TSV_HEADER) for row in rows):
        raise ValueError("a TSV row does not have 12 columns")
    if [row[0] for row in rows[:1]] != ["1"] or sum(row[0] == "1" for row in rows) != 1:
        raise ValueError("the TSV does not start with its one page")
    for row in rows:
        level, *numbers = [int(cell) for cell in row[:10]]
        # An image is page 1. A word has a size, and its block, paragraph and line are counted from 1.
        low = min(*numbers[:5], *numbers[7:]) - 1 if level == 5 else 0
        if level not in range(1, 6) or numbers[0] != 1 or min(low, *numbers) < 0 or not -1 <= float(row[10]) <= 100:
            raise ValueError("a TSV row has a number out of range")
        left, top, width, height = numbers[5:]
        if left + width > int(rows[0][8]) or top + height > int(rows[0][9]):
            raise ValueError("a TSV row has a box outside the page")
    words = [row for row in rows if row[11].strip()]
    if any(row[0] != "5" for row in words):
        raise ValueError("a TSV row with text is not a word")
    if normalize(" ".join(row[11] for row in words)) != normalize(text):
        raise ValueError("the text and the TSV hold different words")
    found = [float(row[10]) for row in words]
    if min(found, default=0) < 0:
        raise ValueError("a word has no confidence")
    return found


def read_image(data, language):
    """(text, mean word confidence or None, milliseconds) from one tesseract run on the bytes of an image."""
    with tempfile.TemporaryDirectory() as tmp:
        # A copy of its own, so that tesseract reads the bytes that were checked.
        image, base = Path(tmp) / "image.png", Path(tmp) / "read"
        image.write_bytes(data)
        start = time.perf_counter()
        tesseract(str(image), str(base), "-l", language, "--psm", PSM, *OUTPUTS)
        ms = (time.perf_counter() - start) * 1000
        try:
            text = base.with_suffix(".txt").read_text(encoding="utf-8")
            confidences = word_confidences(base.with_suffix(".tsv").read_text(encoding="utf-8"), text)
        except (OSError, ValueError) as error:
            raise InputError(f"tesseract left no readable result: {error}") from None
    return text, sum(confidences) / len(confidences) if confidences else None, ms


def run(folder):
    """The receipt of one run over every case of the manifest."""
    cases = read_cases(folder)
    languages = sorted({lang for case, _ in cases for lang in case["language"].split("+")})
    check_language_data(languages)
    version = tesseract("--version").split("\n")[0].strip()
    if not re.match(r"tesseract v?\d", version):
        raise InputError(f"tesseract states no version: {version!r}")
    rows, rates, words = [], [], []
    for case, data in cases:
        expected = "\n".join(case["lines"])
        try:
            text, confidence, ms = read_image(data, case["language"])
        except (InputError, action_loop.ActionLoopError) as error:
            raise InputError(f"{case['name']}: {error}") from None
        cer, wer = error_rates(expected, text)
        rates.append(cer)
        words += [] if wer is None else [wer]
        limit = MAX_CER_ICONS if case.get("icons") else MAX_CER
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
    failed = [row["name"] for row in rows if not row["ok"]]
    return {
        "schema": SCHEMA, "prov": "measured", "ok": not failed,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "manifest_sha256": MANIFEST_SHA256,
        "gate": {"failed": failed},
        "summary": {
            "cases": len(rows), "exact": sum(row["exact"] for row in rows),
            "mean_char_error_rate": round(sum(rates) / len(rates), 4), "worst_char_error_rate": round(max(rates), 4),
            "mean_word_error_rate": round(sum(words) / len(words), 4) if words else None,
            "mean_ms": round(sum(row["ms"] for row in rows) / len(rows), 2),
            "languages": languages,
        },
        "cases": rows,
        "system": {"tesseract": version, "psm": int(PSM),
                   "language_data_sha256": {lang: LANGUAGE_DATA[lang] for lang in languages},
                   "platform": f"{platform.system()} {platform.machine()}"},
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
        except (OSError, ValueError):  # not a variable font, or one without that name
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
    """Draw every image of the manifest, record its SHA-256, and return that of the manifest."""
    try:
        from PIL import Image, ImageDraw, features
    except ImportError:
        raise InputError("--generate-test-images needs Pillow") from None
    if not features.check("raqm"):
        raise InputError("Pillow has no Raqm here, so it would draw Arabic letters unjoined")
    path = Path(folder) / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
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
        target = Path(folder) / case["image"]
        image.save(target)
        case["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    rows = ",\n".join("    " + json.dumps(case, ensure_ascii=False) for case in manifest["cases"])
    path.write_text(f'{{\n  "schema": "{CASES_SCHEMA}",\n  "cases": [\n{rows}\n  ]\n}}\n', encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_whole(path, text):
    """Write `path` in one step, so that a full disk leaves no part of a receipt there."""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / path.name
        part.write_text(text, encoding="utf-8")
        part.replace(path)


def say(text, name="stdout"):
    """Print a line. The receipt and the exit status are the result; a full log must not change them."""
    stream = getattr(sys, name)
    if stream is None:  # closed by the caller
        return
    encoding = stream.encoding or "utf-8"
    text = text.encode(encoding, "backslashreplace").decode(encoding)
    try:
        print(text, file=stream, flush=True)
    except OSError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), stream.fileno())  # or the flush at exit fails again


def main(argv=None):
    parser = argparse.ArgumentParser(description="Accuracy of local tesseract on fixed images of interface text")
    parser.add_argument("-o", "--output", type=Path, default=Path("out/ocr-accuracy-receipt.json"),
                        help="where the receipt goes (default: %(default)s)")
    parser.add_argument("--test-dir", type=Path, default=CASE_DIR, help="folder with manifest.json and its images")
    parser.add_argument("--generate-test-images", action="store_true", help="only draw the images again (needs Pillow)")
    parser.add_argument("--font", action="append", default=[], help="font file to try first when drawing (repeatable)")
    args = parser.parse_args(argv)

    try:
        if args.generate_test_images:
            say(f'MANIFEST_SHA256 = "{generate(args.test_dir, args.font)}"')
            return 0
        args.output.unlink(missing_ok=True)
        receipt = run(args.test_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_whole(args.output, json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    except (InputError, action_loop.ActionLoopError, OSError, ValueError) as error:
        say(f"bench_ocr_accuracy: {error}", "stderr")
        return 2
    for row in receipt["cases"]:
        say(f"{'ok  ' if row['ok'] else 'FAIL'} {row['name']:24} CER {row['char_error_rate']:.4f}  {row['ms']:7.1f} ms")
    say(f"{receipt['summary']['exact']} of {len(receipt['cases'])} read exactly, "
          f"mean CER {receipt['summary']['mean_char_error_rate']:.4f}; receipt: {args.output}")
    if not receipt["ok"]:
        say(f"read too badly: {', '.join(receipt['gate']['failed'])}", "stderr")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
