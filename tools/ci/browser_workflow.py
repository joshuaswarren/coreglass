#!/usr/bin/env python3
"""G26: five browser actions in a row, each read from the screen, gated on p95 latency and peak RSS.

One round is one small task in headless Chrome, on two local pages:

    navigate  read the "Order form" link, click it, and wait for the form to load
    type      read the "Customer" label, click it, and type a name with key events
    select    read an option of the size list and click it
    click     read "Submit" and click it
    verify    read the saved order from the screen and compare it with what the page saved

Each action starts its clock before a fresh screen capture, finds its target with local tesseract
(`coreglass.action_loop`), acts, and stops when the page confirms the effect through trusted
events. The name and the size change from round to round. No model, no retries: an action that
fails ends its round and fails the run. The gate recomputes everything from the rounds:

    action p95    < 1500 ms    screen to confirmed action, for each of the five actions
    workflow p95  < 1500 ms    first capture to the end of verify, all five actions
    peak RSS      < 4 GiB      sum over the process tree: runner, Chrome and tesseract. A page that
                               two processes share counts twice, so the sum errs on the high side
    machine       <= 4 CPUs and <= 8 GiB, with no network interface but loopback

Exit 0: every gate holds. Exit 1: a gate is broken. Exit 2: the run did not happen, no receipt.
"""

import argparse
import ctypes
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from coreglass import action_loop, build
from tools import browser_action_loop
from tools.ci import action_loop_budget, action_loop_m1

SCHEMA = "coreglass/browser-workflow-run/v1"
ACTIONS = ("navigate", "type", "select", "click", "verify")
P95_MS = 1500.0
RSS_BYTES = 4 * 1024 ** 3
CONFIRM_TIMEOUT_S = 5
REGION = (100, 140, 700, 360)  # x, y, width, height in page pixels
NAMES = ("Alice", "Robert", "Martha")
SIZES = ("Small", "Medium", "Large")
# Chrome tries no update or metrics call that the missing network would only make it wait for.
QUIET = ("--disable-background-networking", "--disable-component-update", "--disable-sync",
         "--disable-breakpad", "--no-default-browser-check")

STYLE = """<!doctype html><meta charset="utf-8"><title>browser workflow</title>
<style>
 body { margin: 0; background: #fff; color: #000; font: 32px sans-serif }
 body > *, form > * { position: absolute; font: 32px sans-serif; color: #000 }
 /* No borders: OCR reads the edge of a field as "[" and joins it to the label beside it. */
 #name, #size, #submit { border: 0; background: #f4f4f4 }
 .decoy { left: 20px; top: 20px }
</style>
<script>window.clicks = []; window.trusted = true;</script>
"""
# A decoy with the same label sits outside the region: a wrong offset hits it, and then the
# page never reaches the state that confirms the action.
START = STYLE + """<a class="decoy" href="wrong.html">Order form</a>
<a id="go" style="left: 300px; top: 260px">Order form</a>
<script>
 document.getElementById("go").href = "form.html" + location.search;
 document.addEventListener("click", e => sessionStorage.setItem("click",
   JSON.stringify({target: e.target.id, x: e.clientX, y: e.clientY, trusted: e.isTrusted})), true);
</script>"""
FORM = STYLE + """<button class="decoy">Submit</button>
<form id="form">
 <label for="name" style="left: 140px; top: 165px">Customer</label>
 <input id="name" autocomplete="off" style="left: 440px; top: 160px; width: 280px">
 <select id="size" size="3" style="left: 140px; top: 250px; width: 220px; height: 150px; overflow: hidden">
  <option>Small</option><option>Medium</option><option>Large</option></select>
 <button id="submit" style="left: 520px; top: 290px; width: 200px; height: 70px">Submit</button>
</form>
<div id="saved" style="left: 140px; top: 435px"></div>
<script>
 window.saved = [];
 for (const type of ["click", "keydown", "input", "change", "submit"])
   document.addEventListener(type, e => { window.trusted = window.trusted && e.isTrusted }, true);
 document.addEventListener("submit", e => {
   e.preventDefault();
   const order = document.getElementById("name").value + " " + document.getElementById("size").value;
   window.saved.push(order);
   document.getElementById("saved").textContent = "Saved " + order;
 });
</script>"""
STATE = """(() => {
 const at = id => document.getElementById(id);
 return {page: location.pathname.split("/").pop() + location.search, ready: document.readyState,
         click: JSON.parse(sessionStorage.getItem("click")), trusted: window.trusted,
         focus: document.activeElement && document.activeElement.id,
         name: at("name") && at("name").value, size: at("size") && at("size").value,
         saved: window.saved || null, shown: at("saved") && at("saved").textContent};
})()"""


def confirm(browser, want, timeout=CONFIRM_TIMEOUT_S):
    """Wait until the page is in the state `want`; what it shows instead is the error."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            state = browser.evaluate(STATE)
        except action_loop.ActionLoopError as exc:
            state = {"error": str(exc)}  # the page is between two documents
        if isinstance(state, dict) and all(state.get(key) == value for key, value in want.items()):
            return
        if time.monotonic() > deadline:
            raise action_loop.ActionLoopError(f"page did not confirm {want}; it shows {state}")
        time.sleep(0.005)


def press(browser, x, y):
    browser.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
    for kind in ("mousePressed", "mouseReleased"):
        browser.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)


def plan(browser, n):
    """The five actions of round `n`: (action, the text to find on the screen, what to do there)."""
    name, size = NAMES[n % len(NAMES)], SIZES[n % len(SIZES)]
    order = f"{name} {size}"
    form = {"page": f"form.html?round={n}", "trusted": True}

    def navigate(x, y):
        press(browser, x, y)
        confirm(browser, {**form, "ready": "complete", "name": "", "size": "", "saved": [],
                          "click": {"target": "go", "x": x, "y": y, "trusted": True}})

    def type_name(x, y):
        press(browser, x, y)
        confirm(browser, {**form, "focus": "name"})
        for char in name:
            browser.call("Input.dispatchKeyEvent", type="keyDown", text=char, key=char)
            browser.call("Input.dispatchKeyEvent", type="keyUp", key=char)
        confirm(browser, {**form, "name": name, "size": "", "saved": []})

    def select(x, y):
        press(browser, x, y)
        confirm(browser, {**form, "name": name, "size": size, "saved": []})

    def submit(x, y):
        press(browser, x, y)
        confirm(browser, {**form, "saved": [order]})

    def verify(_x, _y):  # the text was read from the screen; the page must have saved that order once
        confirm(browser, {**form, "saved": [order], "shown": f"Saved {order}"})

    return (("navigate", "Order form", navigate), ("type", "Customer", type_name),
            ("select", size, select), ("click", "Submit", submit),
            ("verify", f"Saved {order}", verify))


def act(browser, sampler, screen, action, text, do):
    """One action from capture to confirmation, as a row of the receipt."""
    def perform(x, y):
        do(x, y)
        return [x, y]

    start = time.perf_counter()
    try:
        got = action_loop.run_action_loop(screen, text, click_fn=perform, origin=REGION[:2],
                                          capture_fn=lambda path: browser.capture(path, REGION))
    except action_loop.ActionLoopError as exc:
        end = time.perf_counter()
        row = {"action": action, "text": text, "error": str(exc)}
    else:
        end = time.perf_counter()
        stages = {("act" if name == "click" else name): ms for name, ms in got["stages_ms"].items()}
        row = {"action": action, "text": text, "match": got["match"], "point": got["click"]["verified"],
               "stages_ms": stages, "confirmed": True}
    row["total_ms"] = round((end - start) * 1000, 1)
    row["rss_bytes"] = sampler.peak_between(start, end)
    return row


def measure(binary, extra=(), rounds=30, warmup=1, keep=None):
    """Repeat the five actions in one tab; `keep` is a folder for the screens of the last round."""
    done = []
    with tempfile.TemporaryDirectory(prefix="coreglass-workflow-", ignore_cleanup_errors=True) as tmp:
        pages = Path(tmp) / "pages"
        pages.mkdir()
        (pages / "start.html").write_text(START, encoding="utf-8")
        (pages / "form.html").write_text(FORM, encoding="utf-8")
        with browser_action_loop.Browser(binary, tmp, (*QUIET, *extra)) as browser:
            product = browser.call("Browser.getVersion")["product"]
            browser.attach()
            with action_loop.TreeSampler(os.getpid()) as sampler:
                for n in range(-warmup, rounds):
                    browser.goto((pages / "start.html").as_uri() + f"?round={n}")
                    rows = []
                    start = time.perf_counter()
                    for action, text, do in plan(browser, n):
                        screen = Path(keep or tmp) / f"{len(rows) + 1}-{action}.png"
                        rows.append(act(browser, sampler, screen, action, text, do))
                        if "error" in rows[-1]:
                            break  # the next action needs this one
                    total_ms = round((time.perf_counter() - start) * 1000, 1)
                    if n >= 0:
                        done.append({"n": n, "total_ms": total_ms, "actions": rows})
            peak = max(resident for _, resident in sampler.samples)
    return {"schema": SCHEMA, "prov": "measured", "surface": "browser", "browser": product,
            "region": list(REGION), "warmup_rounds": warmup, "peak_rss_bytes": peak, "rounds": done}


def analyze(doc, p95_ms=P95_MS, rss_bytes=RSS_BYTES):
    """The gate, recomputed from the rounds of a receipt."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"expected a {SCHEMA} receipt")
    number = action_loop._positive
    machine, findings = doc["machine"], []
    cpus = number(machine["cpus"], "machine cpus")
    memory = number(machine["memory_bytes"], "machine memory_bytes")
    peak = number(doc["peak_rss_bytes"], "peak_rss_bytes")  # the whole run, also between two actions
    totals, by_action = [], {action: [] for action in ACTIONS}
    for entry in doc["rounds"]:
        where = f"round {entry['n']}"
        totals.append(number(entry["total_ms"], f"{where} total_ms"))
        ran = tuple(row["action"] for row in entry["actions"])
        if ran != ACTIONS:
            findings.append(f"{where}: ran {', '.join(ran) or 'nothing'}, not the five actions in order")
        for row in entry["actions"]:
            if row.get("error") or row.get("confirmed") is not True:
                findings.append(f"{where}: {row['action']}: {row.get('error') or 'not confirmed by the page'}")
            by_action.setdefault(row["action"], []).append(number(row["total_ms"], f"{where} {row['action']}"))
            peak = max(peak, number(row["rss_bytes"], f"{where} {row['action']} rss_bytes"))
    if not totals:
        raise ValueError("a receipt with no round in it measures nothing")
    if len(totals) < action_loop.MIN_TURNS:
        findings.append(f"{len(totals)} rounds; a p95 needs {action_loop.MIN_TURNS} or more")
    action_p95 = {action: action_loop._rank(times, 0.95) for action, times in by_action.items() if times}
    workflow = {"p50_ms": action_loop._rank(totals, 0.5), "p95_ms": action_loop._rank(totals, 0.95),
                "max_ms": max(totals)}
    for name, value in (*action_p95.items(), ("workflow", workflow["p95_ms"])):
        if value >= p95_ms:
            findings.append(f"{name} p95 is {value:g} ms; the budget is under {p95_ms:g} ms")
    if peak >= rss_bytes:
        findings.append(f"peak RSS is {peak:.0f} bytes; the budget is under {rss_bytes}")
    if doc.get("prov") != "measured":
        findings.append(f"the receipt is {doc.get('prov')!r}, not measured")
    if cpus > action_loop.DEFAULT_CPUS or memory > action_loop.DEFAULT_MEMORY_BYTES:
        findings.append(f"ran on {cpus:g} CPUs and {memory / 1024 ** 3:.2f} GiB; the budget is 4 CPUs and 8 GiB")
    if doc.get("interfaces") != ["lo"]:
        findings.append(f"not offline: network interfaces {doc.get('interfaces')}")
    return {"rounds": len(totals), "action_p95_ms": action_p95, "workflow": workflow,
            "peak_rss_bytes": int(peak),
            "budgets": {"p95_ms": p95_ms, "peak_rss_bytes": rss_bytes, "cpus": action_loop.DEFAULT_CPUS,
                        "memory_bytes": action_loop.DEFAULT_MEMORY_BYTES},
            "findings": findings, "ok": not findings}


def markdown(doc):
    gate, machine = doc["gate"], doc["machine"]
    mib = 1024 ** 2
    head = (f"browser workflow on {doc['target']}: {gate['rounds']} rounds, {machine['cpus']:g} CPUs, "
            f"{machine['memory_bytes'] / 1024 ** 3:.2f} GiB, interfaces {', '.join(doc['interfaces'])}, "
            f"{doc['browser']}")
    lines = [head, "", "| action | p95 ms |", "|---|---|"]
    lines += [f"| {action} | {ms} |" for action, ms in gate["action_p95_ms"].items()]
    lines += [f"| all five, first capture to verified | {gate['workflow']['p95_ms']} |", "",
              f"budget: p95 under {gate['budgets']['p95_ms']:g} ms; peak RSS {gate['peak_rss_bytes'] / mib:.0f} MiB, "
              f"under {gate['budgets']['peak_rss_bytes'] / mib:.0f} MiB", ""]
    lines += [f"- {finding}" for finding in gate["findings"]]
    return "\n".join([*lines, "every gate holds" if gate["ok"] else "GATE BROKEN"])


def adopt_orphans():
    """Keep a helper that Chrome detaches inside the measured process tree (Linux subreaper)."""
    pr_set_child_subreaper = 36
    if ctypes.CDLL(None, use_errno=True).prctl(pr_set_child_subreaper, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "cannot become the subreaper")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="browser-workflow", description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--out", type=Path, required=True,
                        help="folder for receipt.json and the five screens of the last round")
    parser.add_argument("--rounds", type=int, default=30, help="rounds to measure (default: 30)")
    parser.add_argument("--m1", action="store_true",
                        help="require the M1 8 GiB VM, from its CPU IDs and its device tree")
    parser.add_argument("--browser", default=build.browser(),
                        help="Chrome or Chromium binary (default: the first one on PATH)")
    parser.add_argument("--browser-arg", action="append", default=[], metavar="ARG",
                        help="extra browser switch, e.g. --browser-arg=--no-sandbox in a container")
    args = parser.parse_args(argv)
    if not args.browser:
        parser.error("needs Chrome or Chromium on PATH, or --browser")
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    try:
        vm = action_loop_m1.m1_vm() if args.m1 else None
        interfaces = sorted(name for _, name in socket.if_nameindex())
        adopt_orphans()
        args.out.mkdir(parents=True, exist_ok=True)
        doc = measure(args.browser, args.browser_arg, args.rounds, keep=args.out)
        doc |= {"target": "m1-8g-vm" if vm else "hosted", "machine": action_loop_budget.machine(),
                "interfaces": interfaces, "commit": os.environ.get("GITHUB_SHA", ""),
                "ci_run": os.environ.get("GITHUB_RUN_ID", "")}
        if vm:
            doc["vm"] = vm
        doc["gate"] = analyze(json.loads(json.dumps(doc)))  # gate what is written
        (args.out / "receipt.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    except (action_loop.ActionLoopError, OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")
    print(markdown(doc))
    return 0 if doc["gate"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
