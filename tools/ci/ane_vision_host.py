#!/usr/bin/env python3
"""G26: serve one pinned vision program on this Mac's ANE to one guest, over vsock.

The M1 8 GiB CI guest is a QEMU virt machine and has no ANE of its own. This service runs on the
M1 that hosts it. The guest sends the pixels of one text line, the host's ANE runs the pinned
recogniser on them, and the guest gets the raw scores back. vsock needs no IP network.

The guest runs code from pull requests, so the service gives it as little as possible:

* it runs only the program whose sha256 is `PROGRAM_SHA256`, checked at start; the guest cannot
  name a program, a path or an option;
* it accepts only the guest's own CID, and only fixed-size requests;
* it holds the lock that every ANE tool on the machine takes, so it never overlaps another run;
* it stops at the first failed submit. A second submit after a hang wedges the engine until a
  reboot, so a failure writes the latch file and every later request is refused until a person
  has looked at the kernel log and removed the file.

    python3 -m tools.ci.ane_vision_host --program ocr.anec --guest-cid 26 --latch ~/ane.latch
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PORT = 5226
PROGRAM_SHA256 = "e33752d916960817727c49f414990a495a7f6cbd3c55d71c864a8f03b6e9ba0f"
# fp16 surfaces of the program: 1x3x48x320 pixels in, 40 rows of 438 scores padded to 896 bytes out.
INPUT_BYTES = 3 * 48 * 320 * 2
OUTPUT_BYTES = 40 * 896
# The task stream reads channel 5 and writes channel 4, and its header counts 512-byte tiles.
RUN_OPTIONS = ("--tile-shift", "9", "--expect-bind", "5:4", "--repeat", "1", "--time")
EXEC_MS = re.compile(r"exec ms over 1 calls: min ([0-9.]+)")
LOCK = Path("/var/tmp/ane-run.lock")
LOCK_WAIT_S = 30
RUN_TIMEOUT_S = 10


class EngineError(RuntimeError):
    """The request was not answered by the ANE. `latch` is true when no other may be tried."""

    def __init__(self, message, latch=False):
        super().__init__(message)
        self.latch = latch


def read_request(conn):
    """The next request's pixels, or None when the guest closed the connection between requests."""
    data = bytearray()
    while len(data) < INPUT_BYTES:
        part = conn.recv(min(1 << 16, INPUT_BYTES - len(data)))
        if not part:
            if data:
                raise ConnectionError(f"the request ended after {len(data)} of {INPUT_BYTES} bytes")
            return None
        data += part
    return bytes(data)


def take_lock(handle, wait_s=LOCK_WAIT_S):
    """Milliseconds spent waiting for the machine's ANE lock."""
    start = time.monotonic()
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return (time.monotonic() - start) * 1000
        except BlockingIOError:
            if time.monotonic() - start > wait_s:
                raise EngineError(f"another ANE run held {handle.name} for {wait_s} s") from None
            time.sleep(0.002)


class Engine:
    def __init__(self, program, latch, runner="omarchy-ane-run", lock=LOCK, sha256=PROGRAM_SHA256):
        self.program, self.latch, self.runner, self.lock = Path(program), Path(latch), runner, Path(lock)
        actual = hashlib.sha256(self.program.read_bytes()).hexdigest()
        if actual != sha256:
            raise SystemExit(f"{self.program}: sha256 {actual} is not the pinned program {sha256}")
        self.sha256 = actual

    def run(self, pixels):
        """Run the pinned program once. Returns (scores, facts); raises EngineError."""
        if self.latch.exists():
            raise EngineError("an earlier submit failed and the service is latched: "
                              + self.latch.read_text(encoding="utf-8").strip())
        with tempfile.TemporaryDirectory(prefix="ane-vision-") as tmp, self.lock.open("a") as lock:
            source, result = Path(tmp) / "in.f16", Path(tmp) / "out.f16"
            source.write_bytes(pixels)
            waited = take_lock(lock)
            if self.latch.exists():
                # Recheck under the lock: another request may have latched while this one waited.
                raise EngineError("an earlier submit failed and the service is latched: "
                                  + self.latch.read_text(encoding="utf-8").strip())
            try:
                try:
                    proc = subprocess.run(
                        [self.runner, "--anec", str(self.program), *RUN_OPTIONS,
                         "--in", f"0={source}", "--out", f"0={result}"],
                        capture_output=True, text=True, check=False, timeout=RUN_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    raise EngineError(f"{self.runner} did not finish in {RUN_TIMEOUT_S} s", latch=True) from None
                timing = EXEC_MS.search(proc.stdout + proc.stderr)
                if proc.returncode or not timing or not result.exists():
                    raise EngineError(f"{self.runner} exited {proc.returncode}: "
                                      + " | ".join(proc.stderr.splitlines()[-3:]), latch=True)
                scores = result.read_bytes()
                if len(scores) != OUTPUT_BYTES:
                    raise EngineError(f"{len(scores)} output bytes, expected {OUTPUT_BYTES}", latch=True)
            except EngineError as error:
                # Written while the lock is held, so no other request can submit in between.
                if error.latch:
                    try:
                        self.latch.write_text(f"{time.strftime('%FT%TZ', time.gmtime())} {error}\n", encoding="utf-8")
                    except OSError:
                        pass  # The latch file may be unwritable; the error is still raised.
                raise
        return scores, {"ok": True, "engine": "ane", "program_sha256": self.sha256,
                        "device_ms": float(timing.group(1)), "lock_wait_ms": round(waited, 3)}


def answer(conn, engine):
    """Reply to each request with a JSON line, then the scores when the ANE produced them.

    Returns at the end of the connection or after the first failure, with the failure's text.
    """
    while (pixels := read_request(conn)) is not None:
        try:
            scores, facts = engine.run(pixels)
        except EngineError as error:
            conn.sendall(json.dumps({"ok": False, "error": str(error)}).encode() + b"\n")
            return str(error)
        conn.sendall(json.dumps(facts).encode() + b"\n" + scores)
    return None


def serve(engine, guest_cid, port=PORT):
    with socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM) as server:
        server.bind((socket.VMADDR_CID_ANY, port))
        server.listen(4)
        print(f"serving {engine.sha256} to guest CID {guest_cid} on vsock port {port}", flush=True)
        while True:
            conn, (cid, _) = server.accept()
            conn.settimeout(RUN_TIMEOUT_S)  # Before the CID read, so a silent peer cannot hang the server.
            with conn:
                if cid != guest_cid:
                    print(f"refused CID {cid}", file=sys.stderr, flush=True)
                    continue
                try:
                    failure = answer(conn, engine)
                except OSError as error:
                    failure = f"connection lost: {error}"
                if failure:
                    print(failure, file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Serve one pinned vision program on this Mac's ANE over vsock.")
    parser.add_argument("--program", required=True, help="the pinned ANEC file")
    parser.add_argument("--guest-cid", required=True, type=int, help="the only vsock CID to answer")
    parser.add_argument("--latch", required=True, help="file that records a failed submit and stops the service")
    args = parser.parse_args(argv)
    serve(Engine(args.program, args.latch), args.guest_cid)


if __name__ == "__main__":
    main()
