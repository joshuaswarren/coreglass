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
`coreglass.action_profile` passes `on_stage` and accounts RAM and CPU to each stage.

`measure()` repeats the desktop loop and `analyze_run()` gates the run: p95 latency under a
second and peak RAM under 2 GiB on a 4-core / 8 GiB machine. One fast turn is not a p95, and a
loop that needs more memory than a small VM has is not a loop that runs on one. The resident set
of the loop's process tree is sampled every 25 ms, and at the start and the end of the run, so a
peak shorter than 25 ms can still fall between two samples.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import threading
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


def _lines(words):
    """Words that share a baseline, each line in reading order.

    A line is built from the vertical middle of a box, not its top: a digit or a comma
    beside a word has a taller box and a higher top, and sorting by top would put it ahead
    of the word it belongs to ("1 Deploy 2 Deploy" instead of "Deploy 1 Deploy 2"). A word
    joins the line whose running middle and tallest box it fits, so a row that drifts
    slightly stays one row and a row half a height lower starts another.
    """
    lines = []
    for w in sorted(words, key=lambda w: (w["box"][1] + w["box"][3] / 2, w["box"][0])):
        _x, y, _lw, h = w["box"]
        middle = y + h / 2
        for line in lines:
            if abs(line["middle"] - middle) <= max(line["height"], h) / 2:
                line["words"].append(w)
                line["middle"] += (middle - line["middle"]) / len(line["words"])
                line["height"] = max(line["height"], h)
                break
        else:
            lines.append({"words": [w], "middle": middle, "height": h})
    return [sorted(line["words"], key=lambda w: w["box"][0]) for line in lines]


def _groups(words):
    """Word groups: neighbours on one line, split where the gap is wider than 3x the height."""
    groups = []
    for line in _lines(words):
        current = []
        for w in line:
            x, _y, _lw, h = w["box"]
            if current:
                lx, _ly, lw, lh = current[-1]["box"]
                if x - (lx + lw) <= 3 * max(lh, h):
                    current.append(w)
                    continue
                groups.append(current)
            current = [w]
        if current:
            groups.append(current)
    return groups


def locate(words, text):
    """The highest-confidence run of words holding `text` as a whole word, plus its box centre.

    Runs are consecutive words of one label, so a two-word label ("Run Bench") matches however
    tesseract split it, punctuation at a word's ends is ignored ("[APPLY" is "APPLY"), and "App"
    never matches "Applies". The box and the point belong to the words that matched, not to the
    label or the line they sit on: "Bench" in "Run Bench" gets Bench's centre, and "Cancel" next
    to "Apply" does not pull Apply's centre off its button.
    """
    # Whole words only: --text App must not click "Apple" or "Applies". Each token keeps the word
    # it came from, so the match can name those words.
    want = _tokens(text.strip().lower())
    runs = []
    for group in _groups(words):
        tokens = [(i, token) for i, w in enumerate(group) for token in _tokens(w["text"])]
        for k in range(len(tokens) - len(want) + 1) if want else ():
            if [token for _, token in tokens[k:k + len(want)]] == want:
                runs.append(group[tokens[k][0]:tokens[k + len(want) - 1][0] + 1])
    if not runs:
        raise ActionLoopError(f"no OCR word matches {text!r}")
    # The most confident run wins, not the first one: a page repeats its labels.
    run = max(runs, key=lambda r: max(w["conf"] for w in r))
    x = min(w["box"][0] for w in run)
    y = min(w["box"][1] for w in run)
    x2 = max(w["box"][0] + w["box"][2] for w in run)
    y2 = max(w["box"][1] + w["box"][3] for w in run)
    return {"text": " ".join(w["text"] for w in run),
            "conf": round(max(w["conf"] for w in run), 1),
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


def run_action_loop(image, text, click_fn=click, capture_fn=None, origin=(0, 0), on_stage=None):
    """Read `image`, click the OCR match for `text`, return the timed receipt.

    With `capture_fn`, the loop first calls it to write `image`, and times that as the `capture`
    stage. `origin` is where the image's top-left corner sits on the surface that is clicked:
    `match.box` stays in image pixels, `click` is in surface pixels.

    `on_stage`, when given, is called with the name of each stage as it begins, in order
    (`capture` only with `capture_fn`): a profiler uses it to attribute its readings to a stage.
    It is not part of the receipt and does not change the loop.
    """
    start = time.perf_counter()
    if capture_fn:
        if on_stage:
            on_stage("capture")
        capture_fn(image)
    t_capture = time.perf_counter()
    if on_stage:
        on_stage("ocr")
    words = ocr(image)
    t_ocr = time.perf_counter()

    if on_stage:
        on_stage("decide")
    match = locate(words, text)
    t_decide = time.perf_counter()

    x, y = match["point"][0] + origin[0], match["point"][1] + origin[1]
    if on_stage:
        on_stage("click")
    at = click_fn(x, y)
    t_click = time.perf_counter()

    stages = {"capture": round((t_capture - start) * 1000, 1)} if capture_fn else {}
    stages |= {"ocr": round((t_ocr - t_capture) * 1000, 1),
               "decide": round((t_decide - t_ocr) * 1000, 1),
               "click": round((t_click - t_decide) * 1000, 1)}
    elapsed_ms = (t_click - start) * 1000  # the gate runs on the real time, not the rounded print
    total_ms = round(elapsed_ms, 1)
    if elapsed_ms < DEFAULT_BUDGET_MS <= total_ms:
        total_ms = elapsed_ms  # don't print a passing 999.96 ms as a failing 1000.0
    return {
        "schema": ACTION_LOOP_SCHEMA,
        "prov": "measured",
        "screen": str(image),
        "text": text,
        "match": {k: match[k] for k in ("text", "conf", "box")},
        "click": {"x": x, "y": y, "verified": at},
        "stages_ms": stages,
        "total_ms": total_ms,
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


# --- a run of the loop: p95 latency and peak RAM ------------------------------------------

RUN_SCHEMA = "coreglass/action-loop-run/v1"
DEFAULT_P95_MS = 1000.0
DEFAULT_RAM_BYTES = 2 * 1024 ** 3
DEFAULT_CPUS = 4
DEFAULT_MEMORY_BYTES = 8 * 1024 ** 3
MIN_TURNS = 20
SAMPLE_INTERVAL_S = 0.025  # the resident set of the loop's process tree is read this often
PROVS = ("measured", "replay", "modeled", "demo")
PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


def scrot(image, display=None):
    """Write the screen to `image`. `capture_fn` of `measure` on a live display."""
    env = dict(os.environ, DISPLAY=display) if display else None
    _run(["scrot", "-o", str(image)], CLICK_TIMEOUT_S, "capture", env=env)


def tree_rss_bytes(root, proc=Path("/proc")):
    """Resident bytes of `root` and of every process below it."""
    parents, resident = {}, {}
    for entry in os.listdir(proc):
        if not entry.isdigit():
            continue
        try:
            stat = (proc / entry / "stat").read_bytes()
        except OSError:
            continue
        fields = stat[stat.rindex(b")") + 2:].split()  # state, ppid, ..., then the resident set in pages
        try:
            parents[int(entry)] = int(fields[1])
            resident[int(entry)] = int(fields[21]) * PAGE_SIZE
        except (IndexError, ValueError):
            continue
    total, todo = 0, [root]
    while todo:
        pid = todo.pop()
        total += resident.get(pid, 0)
        todo.extend(child for child, parent in parents.items() if parent == pid)
    return total


class TreeSampler:
    """(time, resident bytes of the process tree) every SAMPLE_INTERVAL_S, for as long as it is asked."""

    def __init__(self, root, interval=SAMPLE_INTERVAL_S):
        self.root, self.interval, self.samples = root, interval, []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self):
        while not self._stop.wait(self.interval):
            self.samples.append((time.perf_counter(), tree_rss_bytes(self.root)))

    def __enter__(self):
        self.samples.append((time.perf_counter(), tree_rss_bytes(self.root)))  # bracket the first turn
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=10)
        self.samples.append((time.perf_counter(), tree_rss_bytes(self.root)))  # and the last one
        return False

    def peak_between(self, start, end):
        """The largest sample taken in [start, end]; the resident set now when none was."""
        seen = [resident for moment, resident in self.samples if start <= moment <= end]
        return max(seen, default=tree_rss_bytes(self.root))


def measure(text, turns=30, warmup=2, image="action-loop-screen.png", capture_fn=scrot, click_fn=click,
            origin=(0, 0), root=None):
    """Repeat the desktop loop `turns` times after `warmup` unrecorded turns; return a run receipt.

    Each turn captures the whole screen, reads it with tesseract, clicks the match and waits
    for the display to acknowledge the pointer. `root` is the process whose tree's resident
    set is the loop's RAM (this process by default).
    """
    root = os.getpid() if root is None else root
    rows, warm = [], []
    with TreeSampler(root) as sampler:
        for n in range(-warmup, turns):
            start = time.perf_counter()
            try:
                receipt = run_action_loop(image, text, click_fn=click_fn, capture_fn=capture_fn, origin=origin)
            except ActionLoopError as exc:
                # A turn that could not read its token, or whose click did not land, is a broken turn and not
                # the end of the run: it is recorded, and the gate fails the run on it.
                end = time.perf_counter()
                row = {"n": n, "total_ms": round((end - start) * 1000, 1), "stages_ms": {},
                       "click": {"x": None, "y": None, "verified": None}, "error": str(exc),
                       "rss_bytes": sampler.peak_between(start, end)}
            else:
                end = time.perf_counter()
                row = {"n": n, "total_ms": receipt["total_ms"], "stages_ms": receipt["stages_ms"],
                       "click": receipt["click"], "rss_bytes": sampler.peak_between(start, end)}
            (warm if n < 0 else rows).append(row)
    return {"schema": RUN_SCHEMA, "prov": "measured", "text": text, "screen": str(image),
            "warmup_turns": warmup, "turns": rows}


def _number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:  # a JSON integer has no limit
        raise ValueError(f"{where}: the number is too large") from None
    if not math.isfinite(number):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    return number


def _positive(value, where):
    number = _number(value, where)
    if number <= 0:
        raise ValueError(f"{where}: must be more than 0, got {value!r}")
    return number


def _non_negative(value, where):
    number = _number(value, where)
    if number < 0:
        raise ValueError(f"{where}: must be 0 or more, got {value!r}")
    return number


def _rank(values, quantile):
    """The nearest-rank percentile: the value at rank ceil(quantile * n) of the sorted values."""
    return sorted(values)[max(1, math.ceil(quantile * len(values))) - 1]


def analyze_run(doc, p95_budget_ms=DEFAULT_P95_MS, ram_budget_bytes=DEFAULT_RAM_BYTES, cpus=DEFAULT_CPUS,
                memory_bytes=DEFAULT_MEMORY_BYTES, min_turns=MIN_TURNS):
    """The gate of a `coreglass/action-loop-run/v1` receipt: recompute p95 and peak RAM from its turns."""
    if not isinstance(doc, dict) or doc.get("schema") != RUN_SCHEMA:
        raise ValueError(f'expected a {{"schema": "{RUN_SCHEMA}", "machine": {{...}}, "turns": [...]}} receipt')
    prov = doc.get("prov", "measured")
    if prov not in PROVS:
        raise ValueError(f'"prov" is {prov!r}; one of {", ".join(PROVS)}')
    machine = doc.get("machine")
    if not isinstance(machine, dict):
        raise ValueError('"machine" is missing: it names the CPUs and the memory of the machine the loop ran on')
    machine_cpus = _positive(machine.get("cpus"), 'machine "cpus"')
    machine_memory = _positive(machine.get("memory_bytes"), 'machine "memory_bytes"')
    rows = doc.get("turns")
    if not isinstance(rows, list) or not rows:
        raise ValueError('"turns" is empty: a receipt with no turn in it measures nothing')
    p95_budget = _positive(p95_budget_ms, "--p95-budget-ms")
    ram_budget = _positive(ram_budget_bytes, "--ram-budget-bytes")
    cpu_budget = _positive(cpus, "--cpus")
    memory_budget = _positive(memory_bytes, "--memory-bytes")
    if isinstance(min_turns, bool) or not isinstance(min_turns, int) or min_turns < 1:
        raise ValueError("--min-turns: must be a whole number of 1 or more")

    latencies, resident, findings, lost, failed = [], [], [], 0, 0
    for i, row in enumerate(rows):
        where = f"turns[{i}]"
        if not isinstance(row, dict):
            raise ValueError(f"{where}: expected an object")
        latencies.append(_positive(row.get("total_ms"), f"{where} total_ms"))
        resident.append(_non_negative(row.get("rss_bytes"), f"{where} rss_bytes"))
        click_at = row.get("click")
        if not isinstance(click_at, dict) or "verified" not in click_at:
            raise ValueError(f"{where}: no click: expected the position the display acknowledged")
        verified = click_at["verified"]
        if verified is not None and not isinstance(verified, list):
            raise ValueError(f"{where}: click.verified must be the acknowledged position or null")
        error = row.get("error")
        if error is not None and not isinstance(error, str):
            raise ValueError(f"{where}: error must be a string")
        if error:
            failed += 1
            findings.append({"kind": "turn-failed", "stage": f"turn {row.get('n', i)}", "detail": error})
        elif verified != [click_at.get("x"), click_at.get("y")]:
            lost += 1
            findings.append({"kind": "click-not-landed", "stage": f"turn {row.get('n', i)}",
                             "detail": f"asked ({click_at.get('x')}, {click_at.get('y')}), "
                                       f"the pointer was at {tuple(verified) if verified is not None else 'nowhere'}"})

    p95 = _rank(latencies, 0.95)
    peak = max(resident)
    if len(rows) < min_turns:
        findings.append({"kind": "too-few-turns", "stage": "",
                         "detail": f"{len(rows)} turns in the receipt; a p95 needs {min_turns} or more"})
    if prov != "measured":
        findings.append({"kind": "not-measured", "stage": "",
                         "detail": f'the receipt is "{prov}"; only a measured loop can hold a budget'})
    if machine_cpus > cpu_budget:
        findings.append({"kind": "machine-too-big", "stage": "",
                         "detail": f"the loop ran on {machine_cpus:g} CPUs; the budget is {cpu_budget:g}"})
    if machine_memory > memory_budget:
        findings.append({"kind": "machine-too-big", "stage": "",
                         "detail": f"the loop ran with {machine_memory / 1024 ** 3:.2f} GiB of memory; "
                                   f"the budget is {memory_budget / 1024 ** 3:.2f} GiB"})
    if p95 >= p95_budget:
        findings.append({"kind": "p95-over-budget", "stage": "",
                         "detail": f"p95 is {p95:.1f} ms; the budget is under {p95_budget:.0f} ms"})
    if peak >= ram_budget:
        findings.append({"kind": "peak-ram-over-budget", "stage": "",
                         "detail": f"peak RAM is {peak / 1024 ** 3:.3f} GiB; "
                                   f"the budget is under {ram_budget / 1024 ** 3:.2f} GiB"})

    summary = doc.get("summary")
    if summary is not None:
        if not isinstance(summary, dict):
            raise ValueError('"summary" must be an object')
        for key, mine in (("turns", len(rows)), ("p50_ms", _rank(latencies, 0.50)), ("p95_ms", p95),
                          ("max_ms", max(latencies)), ("peak_rss_bytes", peak), ("lost_clicks", lost),
                          ("failed_turns", failed)):
            theirs = summary.get(key)
            if theirs is None:
                continue
            if abs(_number(theirs, f'summary "{key}"') - mine) > 1e-6 * max(1.0, abs(mine)):
                findings.append({"kind": "summary-mismatch", "stage": key,
                                 "detail": f"the receipt says {key} is {theirs!r}; its turns say {mine!r}"})

    return {"schema": RUN_SCHEMA, "prov": prov, "machine": {"cpus": machine_cpus, "memory_bytes": machine_memory,
                                                            "memory_limit": machine.get("memory_limit", ""),
                                                            "cpu_limit": machine.get("cpu_limit", "")},
            "budgets": {"p95_ms": p95_budget, "ram_bytes": ram_budget, "cpus": cpu_budget,
                        "memory_bytes": memory_budget, "min_turns": min_turns},
            "turns": len(rows), "p50_ms": _rank(latencies, 0.50), "p95_ms": p95, "max_ms": max(latencies),
            "peak_rss_bytes": peak, "lost_clicks": lost, "failed_turns": failed,
            "findings": findings, "ok": not findings}


def markdown_run(report):
    """The gate of a run as text, for a CI log and a job summary."""
    machine, budgets = report["machine"], report["budgets"]
    lines = [(f"action loop: {report['turns']} turns on {machine['cpus']:g} CPUs and "
              f"{machine['memory_bytes'] / 1024 ** 3:.2f} GiB"
              + (f" ({machine['memory_limit']})" if machine["memory_limit"] else "")),
             (f"latency p50 {report['p50_ms']:.1f} ms, p95 {report['p95_ms']:.1f} ms, max {report['max_ms']:.1f} ms "
              f"(budget: p95 under {budgets['p95_ms']:.0f} ms)"),
             (f"peak RAM {report['peak_rss_bytes'] / 1024 ** 2:.1f} MiB of the loop's process tree "
              f"(budget: under {budgets['ram_bytes'] / 1024 ** 3:.2f} GiB)"),
             (f"{report['turns'] - report['lost_clicks'] - report['failed_turns']} of {report['turns']} turns "
              f"read their token and clicked it")]
    lines += [f"{f['kind']}{': ' + f['stage'] if f['stage'] else ''}: {f['detail']}" for f in report["findings"]]
    lines.append("under budget" if report["ok"] else "OVER BUDGET")
    return "\n".join(lines)
