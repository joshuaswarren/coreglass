#!/usr/bin/env python3
"""G26: decode latency of the ANE-offloaded vision path on the offline M1 8 GiB VM, and its gate.

One decode reads one line of text from screen pixels: crop and scale to 48x320 fp16 on the
guest CPU, run the PP-OCRv5 English recogniser on the ANE, then CTC decode on the guest CPU. The
guest has no ANE of its own. The network runs on the ANE of the M1 that hosts the guest, through
`tools/ci/ane_vision_host.py` over vsock, and the receipt says so. There is no CPU version of the
network here to fall back to: a decode the ANE does not answer is an error, not a slower sample.

    python3 -m tools.ci.ane_vision_decode measure --out DIR
    python3 -m tools.ci.ane_vision_decode gate DIR/ane-vision-decode.json --commit SHA --run-id ID

`measure` opens the vsock connection, then starts the timed run in an empty network namespace that
holds only that connection, under strace. The namespace cannot open another path out, vsock
included. `gate` fails when the receipt is missing, is stale (another commit, another CI run, or
older than `--max-age-hours`), was not measured on the M1 8 GiB VM, did not use the ANE for every
decode, or read the wrong text. Exit 0: accepted. 1: refused. 2: the measurement could not run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

from tools.ci import action_loop_m1
from tools.ci.ane_vision_host import INPUT_BYTES, OUTPUT_BYTES, PORT, PROGRAM_SHA256

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "coreglass/ane-vision-decode/v1"
RECEIPT_NAME = "ane-vision-decode.json"
TRACE_NAME = "ane-vision-decode.strace"
MODEL = {"name": "PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx",
         "revision": "3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b", "license": "Apache-2.0"}
CHARSET = Path(__file__).with_name("ane_vision_charset.txt")
SCREEN = REPO / "tests" / "fixtures" / "action-loop" / "screen.png"
# The two text lines of the fixture screen as (x, y, width, height). They take turns, so an answer
# left over from the previous decode reads as the wrong text.
LINES = (("Apply", (330, 310, 144, 50)), ("Roofline Bench", (50, 62, 314, 56)))
HEIGHT, WIDTH, STEPS, CLASSES, ROW_BYTES = 48, 320, 40, 438, 896
MIN_DECODES, DEFAULT_DECODES, WARMUP = 30, 100, 4
MAX_AGE_HOURS = 24
REPLY_TIMEOUT_S = 60


# -- the decode path -----------------------------------------------------------------------------

def read_png(path):
    """(width, height, rows of RGB bytes) of an 8-bit RGB PNG without interlacing."""
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG file")
    width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", data[16:29])
    if (depth, colour, interlace) != (8, 2, 0):
        raise ValueError(f"{path}: expected 8-bit RGB without interlacing")
    packed, at = b"", 8
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        if kind == b"IDAT":
            packed += data[at + 8:at + 8 + size]
        at += size + 12
    raw, stride = zlib.decompress(packed), width * 3
    rows, above = [], bytearray(stride)
    for y in range(height):
        start = y * (stride + 1)
        method, row = raw[start], bytearray(raw[start + 1:start + 1 + stride])
        for i in range(stride if method else 0):
            left = row[i - 3] if i >= 3 else 0
            corner = above[i - 3] if i >= 3 else 0
            if method == 1:
                guess = left
            elif method == 2:
                guess = above[i]
            elif method == 3:
                guess = (left + above[i]) // 2
            else:
                base = left + above[i] - corner
                far = (abs(base - left), abs(base - above[i]), abs(base - corner))
                guess = (left, above[i], corner)[far.index(min(far))]
            row[i] = (row[i] + guess) & 255
        rows.append(bytes(row))
        above = row
    return width, height, rows


def _axis(source, target):
    """Bilinear source positions for each target pixel centre: (low, high, weight of high)."""
    out = []
    for i in range(target):
        at = min(max((i + 0.5) * source / target - 0.5, 0), source - 1)
        low = int(at)
        out.append((low, min(low + 1, source - 1), at - low))
    return out


def pixels(rows, box):
    """The model's input for one text line: 1x3x48x320 fp16 in BGR order, scaled to [-1, 1]."""
    x, y, w, h = box
    scaled = min(WIDTH, max(1, round(w * HEIGHT / h)))
    across, down = _axis(w, scaled), _axis(h, HEIGHT)
    planes = []
    for channel in (2, 1, 0):
        values = []
        lines = [rows[y + r][x * 3 + channel:(x + w) * 3 + channel:3] for r in range(h)]
        for top, bottom, v in down:
            a, b = lines[top], lines[bottom]
            values += [((a[i] * (1 - u) + a[j] * u) * (1 - v) + (b[i] * (1 - u) + b[j] * u) * v) / 127.5 - 1
                       for i, j, u in across]
            values += [0.0] * (WIDTH - scaled)
        planes.append(struct.pack(f"<{len(values)}e", *values))
    return b"".join(planes)


def charset():
    """Class 0 is the CTC blank, then the dictionary, then the space."""
    names = ["", *CHARSET.read_text(encoding="utf-8").split("\n")[:-1], " "]
    if len(names) != CLASSES:
        raise ValueError(f"{CHARSET.name}: {len(names)} classes, expected {CLASSES}")
    return names


def text_of(scores, names):
    """Greedy CTC: the best class of each step, repeats merged, blanks dropped."""
    text, last = [], 0
    for step in range(STEPS):
        row = struct.unpack_from(f"<{CLASSES}e", scores, step * ROW_BYTES)
        if not all(map(math.isfinite, row)):
            raise ValueError(f"step {step}: the scores are not finite")
        best = row.index(max(row))
        if best and best != last:
            text.append(names[best])
        last = best
    return "".join(text)


def offload(conn, data):
    """The ANE's scores for one input, and what the host reports about the run."""
    if len(data) != INPUT_BYTES:
        raise ValueError(f"{len(data)} input bytes, expected {INPUT_BYTES}")
    conn.sendall(data)
    reply = bytearray()
    while b"\n" not in reply:
        part = conn.recv(1 << 16)
        if not part:
            raise ValueError("the ANE host closed the connection")
        reply += part
    line, _, scores = bytes(reply).partition(b"\n")
    facts = json.loads(line)
    if facts.get("ok") is not True:
        raise ValueError(f"the ANE host refused the decode: {facts.get('error')}")
    scores = bytearray(scores)
    while len(scores) < OUTPUT_BYTES:
        part = conn.recv(OUTPUT_BYTES - len(scores))
        if not part:
            raise ValueError("the ANE host closed the connection inside a reply")
        scores += part
    return bytes(scores), facts


def decode(conn, rows, box, names):
    """One timed decode, pixels to text."""
    start = time.perf_counter()
    data = pixels(rows, box)
    sent = time.perf_counter()
    scores, facts = offload(conn, data)
    back = time.perf_counter()
    text = text_of(scores, names)
    end = time.perf_counter()
    return {"text": text, "decode_ms": round((end - start) * 1000, 3),
            "prepare_ms": round((sent - start) * 1000, 3), "offload_ms": round((back - sent) * 1000, 3),
            "ctc_ms": round((end - back) * 1000, 3), "device_ms": facts["device_ms"],
            "lock_wait_ms": facts["lock_wait_ms"], "engine": facts["engine"],
            "program_sha256": facts["program_sha256"]}


def percentile(values, share):
    """Nearest rank, so the result is always a measured sample."""
    return sorted(values)[max(0, math.ceil(share * len(values)) - 1)]


def summary(rows):
    return {key: {"median": round(statistics.median(r[key] for r in rows), 3),
                  "p95": percentile([r[key] for r in rows], 0.95)}
            for key in ("decode_ms", "prepare_ms", "offload_ms", "device_ms", "ctc_ms", "lock_wait_ms")}


# -- measurement ---------------------------------------------------------------------------------

def timed_run(decodes, out):
    """The isolated child: standard input is the vsock connection opened before the namespace."""
    live = action_loop_m1.loopback_only()
    _, _, rows = read_png(SCREEN)
    names = charset()
    with socket.socket(fileno=os.dup(0)) as conn:
        conn.settimeout(REPLY_TIMEOUT_S)
        turns = []
        for i in range(-WARMUP, decodes):
            expected, box = LINES[i % len(LINES)]
            turn = {"expected": expected, **decode(conn, rows, box, names)}
            if i >= 0:
                turns.append(turn)
    out.write_text(json.dumps({"interfaces": live, "decodes": turns}), encoding="utf-8")


def measure(out, decodes, commit):
    machine = action_loop_m1.m1_vm()
    out.mkdir(parents=True, exist_ok=True)
    (out / RECEIPT_NAME).unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as tmp, socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM) as conn:
        result, trace = Path(tmp) / "run.json", Path(tmp) / TRACE_NAME
        conn.settimeout(REPLY_TIMEOUT_S)
        conn.connect((socket.VMADDR_CID_HOST, PORT))
        conn.setblocking(True)
        try:
            proc = subprocess.run(
                ["sudo", "unshare", "--net", f"--setgid={os.getgid()}", f"--setuid={os.getuid()}",
                 "strace", "-f", "--seccomp-bpf", "-q", "-e", action_loop_m1.TRACE_SYSCALLS, "-s", "200",
                 "-o", str(trace), sys.executable, "-m", "tools.ci.ane_vision_decode", "timed-run",
                 "--decodes", str(decodes), "--out", str(result)],
                cwd=REPO, stdin=conn.fileno(), check=False, timeout=120 + 2 * decodes)
        finally:
            if trace.exists():
                shutil.copyfile(trace, out / TRACE_NAME)
        if proc.returncode or not result.exists():
            raise ValueError(f"the timed run exited {proc.returncode}: no receipt")
        run = json.loads(result.read_text(encoding="utf-8"))
        audit = action_loop_m1.analyze_trace(trace.read_text(), required=("python*",), display_socket=False)
    receipt = {
        "schema": SCHEMA, "prov": "measured",
        "captured_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "commit": commit, "run_id": os.environ.get("GITHUB_RUN_ID"),
        "machine": {**machine, "kernel": platform.release()},
        "engine": {"name": "ane", "location": "the host M1's ANE, over vsock; the guest has no ANE",
                   "program_sha256": PROGRAM_SHA256},
        "model": MODEL, "warmup": WARMUP,
        "latency": summary(run["decodes"]), "decodes": run["decodes"],
        "network": {"interfaces": run["interfaces"], "sockets_opened": audit["socket_opens"],
                    "external_calls": audit["external_calls"],
                    "method": "unshare --net, strace -f " + action_loop_m1.TRACE_SYSCALLS},
    }
    (out / RECEIPT_NAME).write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    return receipt


# -- gate ----------------------------------------------------------------------------------------

def findings(receipt, commit, run_id, max_age_hours=MAX_AGE_HOURS, now=None):
    """Why this receipt does not prove a fresh ANE decode on the M1 8 GiB VM; empty when it does."""
    now = now or dt.datetime.now(dt.timezone.utc)
    if receipt.get("schema") != SCHEMA or receipt.get("prov") != "measured":
        return ["not a measured " + SCHEMA + " receipt"]
    found = []
    if receipt["commit"] != commit:
        found.append(f"stale: measured at commit {receipt['commit']}, this is {commit}")
    if receipt["run_id"] != run_id:
        found.append(f"stale: from CI run {receipt['run_id']}, this is {run_id}")
    age = (now - dt.datetime.fromisoformat(receipt["captured_at"])).total_seconds() / 3600
    if not -0.1 <= age <= max_age_hours:
        found.append(f"stale: {age:.1f} hours old, the limit is {max_age_hours:g}")
    machine = receipt["machine"]
    if (machine["cpu"], machine["vm"], machine["configured_ram_bytes"]) != (
            "Apple M1", "linux,dummy-virt", 8 * 1024**3):
        found.append("not measured on the M1 8 GiB VM")
    engine = receipt.get("engine")
    if not isinstance(engine, dict) or engine.get("name") != "ane" or engine.get("program_sha256") != PROGRAM_SHA256:
        found.append("the engine is not the pinned program on the ANE")
    if receipt.get("model") != MODEL:
        found.append("the model is not the pinned recogniser")
    # Evaluated before the row checks, so a short receipt still reports a run that was not offline.
    network = receipt.get("network", {})
    # sockets_opened of 0 or 1: python probes the interfaces once over netlink even in the empty
    # namespace; nothing in it can connect anywhere, but a higher count would need an explanation.
    if (network.get("interfaces") != ["lo"] or network.get("external_calls") != []
            or network.get("sockets_opened") not in (0, 1)):
        found.append("the run was not offline")
    rows = receipt["decodes"]
    if len(rows) < MIN_DECODES:
        return [*found, f"{len(rows)} decodes, at least {MIN_DECODES} are needed for a p95"]
    off = sum(r["engine"] != "ane" or r["program_sha256"] != PROGRAM_SHA256 or not r["device_ms"] > 0 for r in rows)
    if off:
        found.append(f"{off} of {len(rows)} decodes did not run the pinned program on the ANE")
    if any(not r["decode_ms"] >= r["offload_ms"] >= r["device_ms"] for r in rows):
        found.append("a decode is shorter than the ANE time inside it")
    wrong = [r for r in rows if r["text"] != r["expected"]]
    if wrong:
        found.append(f"{len(wrong)} of {len(rows)} decodes read the wrong text, first "
                     f"{wrong[0]['text']!r} for {wrong[0]['expected']!r}")
    if {r["expected"] for r in rows} != {text for text, _ in LINES}:
        found.append("the decodes do not cover every test line")
    if receipt["latency"] != summary(rows):
        found.append("the median and p95 do not match the listed decodes")
    return found


def gate(path, commit, run_id, max_age_hours):
    try:
        receipt = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, [f"missing: no receipt at {path}"]
    except (OSError, ValueError) as error:
        return None, [f"unreadable receipt: {error}"]
    try:
        return receipt, findings(receipt, commit, run_id, max_age_hours)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        return None, [f"malformed receipt: {type(error).__name__}: {error}"]


def markdown(receipt):
    lines = ["### ANE vision decode, M1 8 GiB VM", "", "| | median ms | p95 ms |", "|---|---:|---:|"]
    for key, label in (("decode_ms", "**decode, pixels to text**"), ("prepare_ms", "crop and scale (guest CPU)"),
                       ("offload_ms", "offload round trip"), ("device_ms", "of which on the ANE"),
                       ("lock_wait_ms", "of which waiting for the ANE lock"), ("ctc_ms", "CTC decode (guest CPU)")):
        row = receipt["latency"][key]
        lines.append(f"| {label} | {row['median']:.2f} | {row['p95']:.2f} |")
    return "\n".join([*lines, "", f"{len(receipt['decodes'])} decodes at `{receipt['commit'][:12]}`. "
                                  "The network runs on the host M1's ANE over vsock; the guest has no ANE.", ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("measure", help="measure on this guest and write the receipt")
    run.add_argument("--out", type=Path, required=True, help="directory for the receipt and the trace")
    run.add_argument("--decodes", type=int, default=DEFAULT_DECODES, help=f"timed decodes (default {DEFAULT_DECODES})")
    run.add_argument("--commit", required=True, help="the commit this checkout measures")
    child = sub.add_parser("timed-run", help="internal: the isolated part of measure")
    child.add_argument("--out", type=Path, required=True)
    child.add_argument("--decodes", type=int, required=True)
    check = sub.add_parser("gate", help="accept or refuse a receipt")
    check.add_argument("receipt", type=Path)
    check.add_argument("--commit", required=True, help="the commit the receipt must be from")
    check.add_argument("--run-id", required=True, help="the CI run the receipt must be from")
    check.add_argument("--max-age-hours", type=float, default=MAX_AGE_HOURS)
    args = parser.parse_args(argv)
    if args.command == "gate":
        receipt, problems = gate(args.receipt, args.commit, args.run_id, args.max_age_hours)
        if receipt and not problems:
            print(markdown(receipt))
        for problem in problems:
            print(f"::error title=ANE vision decode receipt::{problem}")
        return 1 if problems else 0
    if args.command == "measure" and args.decodes < MIN_DECODES:
        parser.error(f"--decodes must be {MIN_DECODES} or more")
    if args.command == "measure" and not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        parser.error("--commit must be a full commit id")
    try:
        if args.command == "timed-run":
            timed_run(args.decodes, args.out)
        else:
            print(markdown(measure(args.out, args.decodes, args.commit)))
    except (OSError, ValueError, KeyError, struct.error, subprocess.SubprocessError) as error:
        print(f"ane-vision-decode: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
