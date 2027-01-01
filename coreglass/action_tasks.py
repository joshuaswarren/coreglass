"""G26: twenty fixed screen tasks, their statistics, and the gate that judges a run.

A task is one screen and one instruction. The suite paints the screen on a surface (a Tk
window on an X display, or a page in a browser), reads it back with local OCR, clicks the
label the instruction names, and then reads the screen again: the task passes when the
result text shows up on screen. Nothing in the loop knows where a label sits — `layout`
below is the *fixture's* geometry, and the runner never reads it. There are no DOM
selectors and no hard-coded click coordinates anywhere in the measured path.

    {"schema": "coreglass/action-task-suite/v1", "prov": "measured",
     "tasks": [{"id": "d01", "surface": "desktop", "instruction": "Apply",
                "expect": "Applied", "passed": true, "latency_ms": 412.3, ...}, ...],
     "task_count": 20, "completed": 20, "completion_rate": 1.0,
     "latency_ms": {"p50": 402.1, "p95": 611.4, "method": "nearest-rank"},
     "footprint": {"peak_ram_bytes": 812646400, "cpu_pct": 143.2, ...},
     "negative_controls": [{"id": "nc-desktop", "clicked": true, "accepted": false, ...}],
     "gate": {"ok": true, "failures": []}}

`latency_ms` is screen-to-action: from the first pixel read to the click acknowledgement.
The result check is timed separately (`verify_ms`) and is not part of that number.

The gate fails when p95 is 1 s or more, when a task is missing or skipped, when the
completion rate is under the committed baseline, when the footprint is absent, or when a
negative control is not rejected. `tools/action_task_suite.py` runs the suite and applies it.
"""

from __future__ import annotations

import math

from . import action_loop

TASK_SUITE_SCHEMA = "coreglass/action-task-suite/v1"
BUDGET_MS = action_loop.DEFAULT_BUDGET_MS  # p95 screen-to-action must stay under this
SURFACES = ("desktop", "browser")
SCREEN = (800, 520)  # pixels; both surfaces paint one image pixel per screen pixel
TASK_COUNT = 20

# Where the fixture paints things, in screen pixels: kind, text, x, y, width, height.
TITLE_BOX = (16, 12, 768, 44)
STATUS_BOX = (16, 64, 768, 44)
BUTTON_BOXES = tuple((16 + col * 392, 128 + row * 96, 376, 80)
                     for row in range(3) for col in range(2))


def _task(tid, surface, title, instruction, expect, buttons, status="Idle"):
    return {"id": tid, "surface": surface, "title": title, "instruction": instruction,
            "expect": expect, "status": status,
            "buttons": [{"label": label, "result": result} for label, result in buttons]}


TASKS = (
    # Desktop: a Tk window on an X display, captured with scrot, clicked with xdotool.
    _task("d01", "desktop", "Report", "Apply", "Applied",
          [("Apply", "Applied"), ("Cancel", "Cancelled"), ("Applies", "Deferred"),
           ("Reapply", "Queued")]),
    _task("d02", "desktop", "Bench", "Run Bench", "Running",
          [("Run Bench", "Running"), ("Stop Bench", "Stopped"), ("Reset", "Reset Done"),
           ("Bench Marks", "Marked")]),
    _task("d03", "desktop", "Bundle", "export", "Exported",
          [("Export", "Exported"), ("Import", "Imported"), ("Exports", "Listed"),
           ("Print", "Printed")]),
    _task("d04", "desktop", "Draft", "Save", "Saved",
          [("Save", "Saved"), ("Saves", "Stored"), ("Autosave", "Backed Up"),
           ("Discard", "Discarded")]),
    _task("d05", "desktop", "Queue", "Start 2", "Started",
          [("Start 2", "Started"), ("Start 1", "Queued"), ("Stop 2", "Stopped"),
           ("Pause", "Paused")]),
    _task("d06", "desktop", "Dialog", "Apply", "Closed",
          [("Apply & Close", "Closed"), ("Cancel", "Cancelled"), ("Help", "Help Shown"),
           ("Retry", "Retried")]),
    _task("d07", "desktop", "Sync", "Sync Now", "Synced",
          [("Sync Now", "Synced"), ("Sync Later", "Deferred"), ("Offline", "Offline Mode"),
           ("Retry", "Retried")]),
    _task("d08", "desktop", "Files", "Rename", "Renamed",
          [("Rename", "Renamed"), ("Copy", "Copied"), ("Move", "Moved"),
           ("Delete", "Deleted"), ("Open", "Opened")]),
    _task("d09", "desktop", "Window", "Maximise", "Maximised",
          [("Maximise", "Maximised"), ("Minimise", "Minimised"), ("Restore", "Restored"),
           ("Close", "Closed")]),
    _task("d10", "desktop", "Order", "Confirm Order", "Confirmed",
          [("Confirm Order", "Confirmed"), ("Cancel Order", "Cancelled"),
           ("Edit Order", "Edited"), ("Hold", "Held")]),
    # Browser: a page in headless Chrome, captured and clicked over the DevTools pipe.
    _task("b01", "browser", "Settings", "Accept", "Accepted",
          [("Accept", "Accepted"), ("Reject", "Rejected"), ("Accepts", "Noted"),
           ("Decline", "Declined")]),
    _task("b02", "browser", "Install", "Install Now", "Installing",
          [("Install Now", "Installing"), ("Install Later", "Deferred"),
           ("Remove", "Removed"), ("Update", "Updated")]),
    _task("b03", "browser", "Transfer", "UPLOAD", "Uploaded",
          [("Upload", "Uploaded"), ("Download", "Downloaded"), ("Uploads", "Listed"),
           ("Share", "Shared")]),
    _task("b04", "browser", "Search", "Find", "Found",
          [("Find", "Found"), ("Replace", "Replaced"), ("Finds", "Indexed"),
           ("Filter", "Filtered")]),
    _task("b05", "browser", "Deploy", "Deploy 1", "Deployed",
          [("Deploy 1", "Deployed"), ("Deploy 2", "Staged"), ("Rollback", "Rolled Back"),
           ("Pause", "Paused")]),
    _task("b06", "browser", "Modal", "Yes", "Continued",
          [("Yes & Continue", "Continued"), ("No", "Declined"), ("Back", "Back"),
           ("Help", "Help Shown")]),
    _task("b07", "browser", "Backup", "Back Up", "Backed Up",
          [("Back Up", "Backed Up"), ("Restore", "Restored"), ("Verify", "Verified"),
           ("Skip", "Skipped")]),
    _task("b08", "browser", "Chart", "Zoom In", "Zoomed",
          [("Zoom In", "Zoomed"), ("Zoom Out", "Shrunk"), ("Pan", "Panned"),
           ("Reset", "Reset Done")]),
    _task("b09", "browser", "Mail", "Send", "Sent",
          [("Send", "Sent"), ("Sends", "Queued"), ("Reply", "Replied"),
           ("Forward", "Forwarded"), ("Archive", "Archived")]),
    _task("b10", "browser", "Ticket", "Close Ticket", "Closed",
          [("Close Ticket", "Closed"), ("Reopen Ticket", "Reopened"),
           ("Assign", "Assigned"), ("Escalate", "Escalated")]),
)

# A negative control asks for the wrong label on a real scene and still expects the right
# result. The loop must click it, and the on-screen check must reject what it sees.
NEGATIVE_CONTROLS = (
    {"id": "nc-desktop", "task": "d01", "instruction": "Cancel", "expect": "Applied"},
    {"id": "nc-browser", "task": "b01", "instruction": "Reject", "expect": "Accepted"},
)


def task(tid):
    """One task by id."""
    for row in TASKS:
        if row["id"] == tid:
            return row
    raise KeyError(f"no such task: {tid}")


def control_task(control):
    """The scene a negative control runs on."""
    return task(control["task"])


def layout(scene):
    """Where the surface paints one scene: [{kind, text, x, y, width, height}].

    This is the fixture's geometry. The runner passes it to the surface and never looks at
    it again: every click comes from an OCR box.
    """
    if len(scene["buttons"]) > len(BUTTON_BOXES):
        raise ValueError(f"{scene['id']}: {len(scene['buttons'])} buttons, "
                         f"{len(BUTTON_BOXES)} places")

    def placed(kind, text, box, **extra):
        x, y, width, height = box
        return {"kind": kind, "text": text, "x": x, "y": y, "width": width, "height": height,
                **extra}

    items = [placed("title", scene["title"], TITLE_BOX),
             placed("status", f"Status {scene['status']}", STATUS_BOX)]
    items += [placed("button", button["label"], box, result=button["result"])
              for box, button in zip(BUTTON_BOXES, scene["buttons"], strict=False)]
    return items


def holds(text, needle):
    """True when `needle` reads as whole words inside `text`, the way OCR matching does."""
    want = action_loop._tokens(needle)
    return bool(want) and action_loop._has_run(action_loop._tokens(text), want)


def percentile(values, q):
    """Nearest-rank percentile: the smallest value at or above q% of the ordered sample."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of nothing")
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def latency_stats(latencies):
    """p50, p95 and the ends of the screen-to-action latencies, in milliseconds."""
    return {"p50": round(percentile(latencies, 50), 1),
            "p95": round(percentile(latencies, 95), 1),
            "min": round(min(latencies), 1),
            "max": round(max(latencies), 1),
            "method": "nearest-rank"}


def summarize(results):
    """Task count, completion rate and latency statistics of a run.

    A latency that no stopwatch could have produced is not a latency: it is left out here,
    and `gate` fails its row for it.
    """
    latencies = [r["latency_ms"] for r in results if _measured(r.get("latency_ms"))]
    completed = sum(1 for r in results if r.get("passed"))
    return {
        "task_count": len(results),
        "completed": completed,
        "completion_rate": round(completed / len(results), 4) if results else 0.0,
        "latency_ms": latency_stats(latencies) if latencies else None,
        "latency_samples": len(latencies),
    }


def _measured(value, allow_zero=False):
    """True when `value` is a finite number a stopwatch could have produced."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not math.isfinite(value):
        return False
    return value >= 0 if allow_zero else value > 0


def wrong_result(control):
    """What the screen shows once the wrong label of a control's scene is clicked."""
    scene = control_task(control)
    hits = [b for b in scene["buttons"] if holds(b["label"], control["instruction"])]
    if len(hits) != 1:
        raise ValueError(f"{control['id']}: {control['instruction']!r} names {len(hits)} "
                         f"buttons of {scene['id']}")
    return hits[0]["result"]


def gate(receipt, baseline):
    """Judge a run against the committed baseline. Returns {"ok", "failures", ...}.

    Nothing in the receipt is taken on trust: the completion rate and the latencies are
    recomputed from the task rows, a task counts as completed only when its row carries a
    latency and the expected result text was read off the screen, and a negative control
    counts as rejected only when the screen shows that the wrong label was clicked.

    Fails when p95 is 1 s or more, when a task is missing, duplicated or skipped, when the
    completion rate is under the baseline, when no footprint was recorded, or when a
    negative control is missing, did not click its wrong target, or was accepted.
    """
    failures = []
    ids = [row["id"] for row in TASKS]
    rows = receipt.get("tasks", [])
    seen = [row.get("id") for row in rows]
    duplicates = sorted({tid for tid in seen if seen.count(tid) > 1})
    if duplicates:
        failures.append(f"duplicate task results: {', '.join(duplicates)}")
    results = {row.get("id"): row for row in rows}
    missing = [tid for tid in ids if tid not in results]
    if missing:
        failures.append(f"missing task results: {', '.join(missing)}")
    unknown = sorted(set(results) - set(ids))
    if unknown:
        failures.append(f"results for tasks that are not in the suite: {', '.join(unknown)}")
    skipped = [tid for tid, row in sorted(results.items()) if row.get("skipped")]
    if skipped:
        failures.append(f"skipped tasks: {', '.join(skipped)}")
    unclicked = [tid for tid, row in sorted(results.items())
                 if tid in ids and row.get("latency_ms") is None]
    if unclicked:
        failures.append(f"no screen-to-action latency for: {', '.join(unclicked)}")
    for scene in TASKS:
        row = results.get(scene["id"])
        if row is None:
            continue
        if (row.get("surface"), row.get("instruction"), row.get("expect")) != (
                scene["surface"], scene["instruction"], scene["expect"]):
            failures.append(f"{scene['id']} does not describe the fixed task: it records "
                            f"{row.get('surface')}/{row.get('instruction')!r}/"
                            f"{row.get('expect')!r}")
        if row.get("latency_ms") is not None and not _measured(row["latency_ms"]):
            failures.append(f"{scene['id']} has a screen-to-action latency of "
                            f"{row['latency_ms']!r}, which is not a positive number")
        if row.get("passed"):
            if not holds(row.get("clicked_label") or "", scene["instruction"]):
                failures.append(f"{scene['id']} is marked passed, but it clicked "
                                f"{row.get('clicked_label')!r}, not {scene['instruction']!r}")
            if not holds(row.get("result_text") or "", scene["expect"]):
                failures.append(f"{scene['id']} is marked passed, but the screen read "
                                f"{row.get('result_text')!r}, which does not show "
                                f"{scene['expect']!r}")

    if receipt.get("prov") != "measured":
        failures.append(f"receipt prov is {receipt.get('prov')!r}, not 'measured'")

    summary = summarize(rows)
    rate = summary["completion_rate"]
    floor = baseline.get("completion_rate")
    if floor is None:
        failures.append("the baseline has no completion rate")
    elif rate < floor:
        failures.append(f"completion rate {rate} is under the baseline {floor}")
    if receipt.get("completion_rate") != rate:
        failures.append(f"the receipt states a completion rate of "
                        f"{receipt.get('completion_rate')}, its tasks give {rate}")

    p95 = (summary["latency_ms"] or {}).get("p95")
    if p95 is None:
        failures.append("no p95 screen-to-action latency")
    elif p95 >= BUDGET_MS:
        failures.append(f"p95 screen-to-action latency {p95} ms is {BUDGET_MS} ms or more")
    if (receipt.get("latency_ms") or {}).get("p95") != p95:
        failures.append(f"the receipt states a p95 of "
                        f"{(receipt.get('latency_ms') or {}).get('p95')}, its tasks give {p95}")

    footprint = receipt.get("footprint") or {}
    if not _measured(footprint.get("peak_ram_bytes")):
        failures.append("footprint is missing peak_ram_bytes")
    if not _measured(footprint.get("cpu_pct"), allow_zero=True):
        failures.append("footprint is missing cpu_pct")

    control_rows = receipt.get("negative_controls", [])
    control_ids = [row.get("id") for row in control_rows]
    control_duplicates = sorted({cid for cid in control_ids if control_ids.count(cid) > 1})
    if control_duplicates:
        failures.append(f"duplicate negative controls: {', '.join(control_duplicates)}")
    known = {control["id"] for control in NEGATIVE_CONTROLS}
    unknown_controls = sorted(set(control_ids) - known)
    if unknown_controls:
        failures.append(f"negative controls that are not in the suite: "
                        f"{', '.join(unknown_controls)}")
    controls = {row.get("id"): row for row in control_rows}
    for control in NEGATIVE_CONTROLS:
        row = controls.get(control["id"])
        if row is None:
            failures.append(f"negative control {control['id']} is missing")
            continue
        screen = row.get("result_text") or ""
        clicked = (row.get("latency_ms") is not None
                   and holds(row.get("clicked_label") or "", control["instruction"])
                   and holds(screen, wrong_result(control)))
        if row.get("accepted") or holds(screen, control["expect"]):
            failures.append(f"negative control {control['id']} was accepted: the on-screen "
                            f"check took {screen!r} for {control['expect']!r}")
        elif not clicked:
            failures.append(f"negative control {control['id']} did not click "
                            f"{control['instruction']!r}: it clicked "
                            f"{row.get('clicked_label')!r} and the screen read {screen!r}")

    return {"ok": not failures, "failures": failures,
            "baseline_completion_rate": floor, "completion_rate": rate,
            "p95_ms": p95, "budget_ms": BUDGET_MS}


def markdown(receipt):
    """One row per task plus the verdict, for a CI log."""
    stats = receipt.get("latency_ms") or {}
    rows = [(f"action-task-suite {receipt.get('task_count')} tasks, "
             f"completion {receipt.get('completion_rate')}, "
             f"p50 {stats.get('p50')} ms, p95 {stats.get('p95')} ms"),
            "| task | surface | instruction | clicked | latency ms | result | verdict |",
            "|---|---|---|---|---|---|---|"]
    for row in receipt.get("tasks", []):
        verdict = "skipped" if row.get("skipped") else "pass" if row.get("passed") else "FAIL"
        rows.append(f"| {row['id']} | {row['surface']} | {row['instruction']} | "
                    f"{row.get('clicked_label') or row.get('error') or '-'} | "
                    f"{row.get('latency_ms')} | {row.get('result_text') or '-'} | {verdict} |")
    for row in receipt.get("negative_controls", []):
        verdict = "ACCEPTED" if row.get("accepted") else "rejected" if row.get("clicked") \
            else "not clicked"
        rows.append(f"| {row['id']} | {row['surface']} | {row['instruction']} | "
                    f"{row.get('clicked_label') or '-'} | {row.get('latency_ms')} | "
                    f"{row.get('result_text') or '-'} | control {verdict} |")
    footprint = receipt.get("footprint") or {}
    if footprint:
        rows.append(f"peak RAM {footprint.get('peak_ram_bytes')} bytes, CPU "
                    f"{footprint.get('cpu_pct')}% (peak {footprint.get('peak_cpu_pct')}%)")
    gate_result = receipt.get("gate") or {}
    rows.append("gate passed" if gate_result.get("ok") else
                "GATE FAILED: " + "; ".join(gate_result.get("failures", [])))
    return "\n".join(rows)
