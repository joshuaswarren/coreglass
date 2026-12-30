"""G26: the deterministic desktop action loop — local OCR in, one click out, a latency receipt.

`coreglass action-loop SCREEN.png --text TEXT` reads a screen image with local tesseract,
picks the word group that matches TEXT, clicks its centre with xdotool, and prints a
`coreglass/action-loop/v1` receipt with each stage timed. Everything runs on this machine:
an image file, the `tesseract` binary, the `xdotool` binary, and the X display it clicks on.
No model, no network, no cloud.

    {"schema": "coreglass/action-loop/v1", "prov": "measured",
     "screen": "screen.png", "text": "Apply",
     "match": {"text": "Apply", "conf": 96.8, "box": [330, 310, 144, 50]},
     "click": {"x": 402, "y": 335, "verified": [402, 335]},
     "stages_ms": {"ocr": 190.4, "decide": 0.1, "click": 18.9},
     "total_ms": 209.4, "budget_ms": 1000, "ok": true}

`total_ms` is wall time from the first read of the image to the click acknowledgement.
`ok` is the sub-second gate: the CI receipt is the proof the loop stayed under budget.
A click the display does not acknowledge at the requested point is an error, not a receipt,
and so is an xdotool exit status that is not 0 — a click that was never sent must not read
as one that landed at the right place.

`tools/browser_action_loop.py` runs the same loop on a browser: it passes a `capture_fn`, so
the clock starts before the screen is captured, and an `origin`, because it captures a region.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ACTION_LOOP_SCHEMA = "coreglass/action-loop/v1"
DEFAULT_BUDGET_MS = 1000.0  # sub-second end-to-end
OCR_TIMEOUT_S = 20
CLICK_TIMEOUT_S = 10


class ActionLoopError(RuntimeError):
    """The loop could not complete: a missing binary, an unreadable image, no match."""


def _run(cmd, timeout, stage, env=None):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False,
                              env=env)
    except FileNotFoundError:
        raise ActionLoopError(f"{cmd[0]} not found on PATH (stage {stage})") from None
    except subprocess.TimeoutExpired:
        raise ActionLoopError(f"{cmd[0]} timed out after {timeout}s (stage {stage})") from None
    if proc.returncode != 0:
        raise ActionLoopError(f"{' '.join(cmd)} exited {proc.returncode} (stage {stage}): "
                              f"{proc.stderr.strip()}")
    return proc


def ocr(image):
    """Words from a screen image via local tesseract: [{text, conf, box:[x,y,w,h]}]."""
    if not Path(image).is_file():
        raise ActionLoopError(f"no such screen image: {image}")
    # One OpenMP thread unless the caller chose: on a busy machine tesseract's threads wait on
    # each other, and the slowest of 12 reads of one screen took 2016 ms against 456 ms.
    proc = _run(["tesseract", str(image), "-", "--psm", "11", "tsv"], OCR_TIMEOUT_S, "ocr",
                env={"OMP_THREAD_LIMIT": "1", **os.environ})
    words = []
    for line in proc.stdout.splitlines()[1:]:  # first line is the TSV header
        cols = line.split("\t")
        if len(cols) < 12 or not cols[11].strip():
            continue
        try:
            conf, box = float(cols[10]), [int(c) for c in cols[6:10]]
        except ValueError:
            continue
        # A container row carries no text and a -1 confidence; a box with no area has no centre.
        if conf < 0 or box[2] <= 0 or box[3] <= 0:
            continue
        words.append({"text": cols[11], "conf": conf, "box": box})
    return words


def _tokens(text):
    """Words of `text`, punctuation trimmed from each end: OCR reads a label as "[APPLY".
    Only the ends are trimmed, so "App" still never matches "Applies"."""
    return [t for t in (re.sub(r"^\W+|\W+$", "", word) for word in text.lower().split()) if t]


def _has_run(tokens, want):
    """True when `want` appears in `tokens` as consecutive items."""
    return any(tokens[i:i + len(want)] == want for i in range(len(tokens) - len(want) + 1))


def locate(words, text):
    """The highest-confidence word group holding `text` as a whole word, plus its box centre.

    Groups are adjacent words on one baseline, so a two-word label ("Run Bench") matches
    however tesseract split it, punctuation at a word's ends is ignored ("[APPLY" is "APPLY"),
    and "App" never matches "Applies".
    """
    needle = text.strip().lower()
    groups = []
    current = []
    for w in sorted(words, key=lambda w: (w["box"][1], w["box"][0])):
        x, y, _lw, h = w["box"]
        if current:
            lx, ly, lw, lh = current[-1]["box"]
            same_line = abs(ly - y) <= max(lh, h) // 2
            if same_line and x - (lx + lw) <= 3 * max(lh, h):
                current.append(w)
                continue
        if current:
            groups.append(current)
        current = [w]
    if current:
        groups.append(current)

    # Whole words only: --text App must not click "Apple" or "Applies".
    want = _tokens(needle)
    matches = [g for g in groups
               if want and _has_run(_tokens(" ".join(w["text"] for w in g)), want)]
    if not matches:
        raise ActionLoopError(f"no OCR word matches {text!r}")
    # The most confident group wins, not the first one: a page repeats its labels.
    group = max(matches, key=lambda g: max(w["conf"] for w in g))
    x = min(w["box"][0] for w in group)
    y = min(w["box"][1] for w in group)
    x2 = max(w["box"][0] + w["box"][2] for w in group)
    y2 = max(w["box"][1] + w["box"][3] for w in group)
    return {"text": " ".join(w["text"] for w in group),
            "conf": round(max(w["conf"] for w in group), 1),
            "box": [x, y, x2 - x, y2 - y],
            "point": [(x + x2) // 2, (y + y2) // 2]}


def click(x, y):
    """Move the pointer and click button 1 at (x, y); returns the acknowledged position."""
    _run(["xdotool", "mousemove", str(x), str(y), "click", "1"], CLICK_TIMEOUT_S, "click")
    proc = _run(["xdotool", "getmouselocation", "--shell"], CLICK_TIMEOUT_S, "click")
    got = dict(line.split("=", 1) for line in proc.stdout.split() if "=" in line)
    try:
        at = [int(got["X"]), int(got["Y"])]
    except (KeyError, ValueError):
        raise ActionLoopError(f"xdotool did not report the pointer: {proc.stdout.strip()!r}") from None
    if at != [x, y]:
        # An unmapped display takes the motion and drops it: the click went nowhere.
        raise ActionLoopError(f"click did not land: asked ({x}, {y}), pointer at {tuple(at)}")
    return at


def run_action_loop(image, text, click_fn=click, capture_fn=None, origin=(0, 0)):
    """Read `image`, click the OCR match for `text`, return the timed receipt.

    With `capture_fn`, the loop first calls it to write `image`, and times that as the `capture`
    stage. `origin` is where the image's top-left corner sits on the surface that is clicked:
    `match.box` stays in image pixels, `click` is in surface pixels.
    """
    start = time.perf_counter()
    if capture_fn:
        capture_fn(image)
    t_capture = time.perf_counter()
    words = ocr(image)
    t_ocr = time.perf_counter()

    match = locate(words, text)
    t_decide = time.perf_counter()

    x, y = match["point"][0] + origin[0], match["point"][1] + origin[1]
    at = click_fn(x, y)
    t_click = time.perf_counter()

    stages = {"capture": round((t_capture - start) * 1000, 1)} if capture_fn else {}
    stages |= {"ocr": round((t_ocr - t_capture) * 1000, 1),
               "decide": round((t_decide - t_ocr) * 1000, 1),
               "click": round((t_click - t_decide) * 1000, 1)}
    elapsed_ms = (t_click - start) * 1000  # the gate runs on the real time, not the rounded print
    return {
        "schema": ACTION_LOOP_SCHEMA,
        "prov": "measured",
        "screen": str(image),
        "text": text,
        "match": {k: match[k] for k in ("text", "conf", "box")},
        "click": {"x": x, "y": y, "verified": at},
        "stages_ms": stages,
        "total_ms": round(elapsed_ms, 1),
        "budget_ms": DEFAULT_BUDGET_MS,
        "ok": elapsed_ms < DEFAULT_BUDGET_MS,
    }


def markdown(receipt):
    """One line per stage plus the verdict, for a CI log."""
    at = f"({receipt['click']['x']}, {receipt['click']['y']})"
    rows = [f"action-loop {receipt['screen']} -> click {receipt['text']!r} at {at}",
            "| stage | ms |", "|---|---|"]
    rows += [f"| {name} | {ms} |" for name, ms in receipt["stages_ms"].items()]
    rows.append(f"| total | {receipt['total_ms']} (budget {receipt['budget_ms']}) |")
    rows.append("under budget" if receipt["ok"] else "OVER BUDGET")
    return "\n".join(rows)


def require_binaries():
    """Name the missing local binaries before any work starts."""
    missing = [b for b in ("tesseract", "xdotool") if not shutil.which(b)]
    if missing:
        raise ActionLoopError(f"needs local {' and '.join(missing)} on PATH; no cloud fallback")
