"""G26: the ANE vision decode measurement, its host service and the gate that fails a PR."""

import copy
import datetime as dt
import hashlib
import json
import re
import socket
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from tools.ci import ane_vision_build as build
from tools.ci import ane_vision_decode as avd
from tools.ci import ane_vision_host as host

REPO = Path(__file__).resolve().parents[1]
COMMIT, RUN = "a" * 40, "4242"
NOW = dt.datetime(2026, 12, 31, 12, 0, tzinfo=dt.timezone.utc)

# Stands in for omarchy-ane-run: checks its options, counts the submit, then does what the test asks.
RUNNER = """#!{python}
import pathlib, sys, time
here = pathlib.Path(__file__).parent
with (here / "submits").open("a") as log:
    log.write("x")
args = sys.argv[1:]
files = dict(zip(args, args[1:]))
assert files["--tile-shift"] == "9" and files["--expect-bind"] == "5:4" and files["--repeat"] == "1"
assert pathlib.Path(files["--in"].removeprefix("0=")).stat().st_size == {size}
if (here / "hang").exists():
    time.sleep(30)
if (here / "fail").exists():
    sys.exit("ane_exec failed")
pathlib.Path(files["--out"].removeprefix("0=")).write_bytes((here / "scores").read_bytes())
print("exec ms over 1 calls: min 3.250 p10 3.250")
"""


def scores_for(text):
    """Output surface bytes whose greedy CTC decode is `text`."""
    names, steps = avd.charset(), []
    for char in text:
        steps += [names.index(char), 0]
    out = bytearray(host.OUTPUT_BYTES)
    for step in range(avd.STEPS):
        struct.pack_into("<e", out, step * avd.ROW_BYTES + 2 * (steps[step] if step < len(steps) else 0), 1.0)
    return bytes(out)


def receipt(count=40):
    rows = []
    for i in range(count):
        text = avd.LINES[i % 2][0]
        rows.append({"text": text, "expected": text, "decode_ms": 20.0 + i, "prepare_ms": 9.0,
                     "offload_ms": 10.0 + i, "ctc_ms": 1.0, "device_ms": 3.25, "lock_wait_ms": 0.0,
                     "engine": "ane", "program_sha256": host.PROGRAM_SHA256})
    return {"schema": avd.SCHEMA, "prov": "measured", "captured_at": (NOW - dt.timedelta(minutes=5)).isoformat(),
            "commit": COMMIT, "run_id": RUN,
            "machine": {"cpu": "Apple M1", "vm": "linux,dummy-virt", "configured_ram_bytes": 8 * 1024**3},
            "engine": {"name": "ane", "program_sha256": host.PROGRAM_SHA256}, "model": avd.MODEL,
            "latency": avd.summary(rows), "decodes": rows,
            "network": {"interfaces": ["lo"], "external_calls": [], "sockets_opened": 1}}


class DecodePathTests(unittest.TestCase):
    def test_charset_has_one_class_per_score(self):
        names = avd.charset()
        self.assertEqual((len(names), names[0], names[-1], len(set(names))), (438, "", " ", 438))

    def test_ctc_merges_repeats_and_keeps_doubles_split_by_a_blank(self):
        names = avd.charset()
        self.assertEqual(avd.text_of(scores_for("Apply now"), names), "Apply now")
        out = bytearray(host.OUTPUT_BYTES)
        for step, char in enumerate("AAp p"):
            struct.pack_into("<e", out, step * avd.ROW_BYTES + 2 * (0 if char == " " else names.index(char)), 1.0)
        self.assertEqual(avd.text_of(bytes(out), names), "App")

    def test_scores_that_are_not_finite_are_refused(self):
        out = bytearray(scores_for("Apply"))
        struct.pack_into("<e", out, 0, float("nan"))
        with self.assertRaisesRegex(ValueError, "not finite"):
            avd.text_of(bytes(out), avd.charset())

    def test_pixels_fill_the_input_surface_in_bgr_order_with_grey_padding(self):
        rows = [bytes((255, 0, 0)) * 20] * 10  # a red box, 96 pixels wide once it is 48 high
        data = avd.pixels(rows, (0, 0, 20, 10))
        self.assertEqual(len(data), host.INPUT_BYTES)
        planes = [struct.unpack_from("<320e", data, plane * 48 * 320 * 2) for plane in range(3)]
        self.assertEqual([p[0] for p in planes], [-1.0, -1.0, 1.0])
        self.assertEqual({v for p in planes for v in p[96:]}, {0.0})

    def test_the_fixture_screen_is_read(self):
        width, height, rows = avd.read_png(avd.SCREEN)
        self.assertEqual((width, height, len(rows), {len(r) for r in rows}), (900, 500, 500, {2700}))
        for _, (x, y, w, h) in avd.LINES:
            self.assertLess(min(min(row[x * 3:(x + w) * 3]) for row in rows[y:y + h]), 40, "no dark text in the box")


class HostTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.runner = self.dir / "runner"
        self.runner.write_text(RUNNER.format(python=sys.executable, size=host.INPUT_BYTES))
        self.runner.chmod(0o755)
        (self.dir / "scores").write_bytes(scores_for("Apply"))
        self.program = self.dir / "ocr.anec"
        self.program.write_bytes(b"program")

    def engine(self):
        return host.Engine(self.program, self.dir / "latch", str(self.runner), self.dir / "lock",
                           hashlib.sha256(b"program").hexdigest())

    def submits(self):
        log = self.dir / "submits"
        return len(log.read_text()) if log.exists() else 0

    def connect(self, engine):
        guest, served = socket.socketpair()
        self.addCleanup(guest.close)
        thread = threading.Thread(target=lambda: (host.answer(served, engine), served.close()))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(guest.close)
        return guest

    def test_a_decode_goes_through_the_service_and_back(self):
        _, _, rows = avd.read_png(avd.SCREEN)
        guest = self.connect(self.engine())
        for _ in range(2):
            turn = avd.decode(guest, rows, avd.LINES[0][1], avd.charset())
            self.assertEqual((turn["text"], turn["engine"], turn["device_ms"]), ("Apply", "ane", 3.25))
            self.assertGreaterEqual(turn["decode_ms"], turn["offload_ms"])
        self.assertEqual(self.submits(), 2)

    def test_the_first_failed_submit_is_the_last(self):
        (self.dir / "fail").touch()
        engine = self.engine()
        with self.assertRaisesRegex(ValueError, "exited 1: ane_exec failed"):
            avd.offload(self.connect(engine), bytes(host.INPUT_BYTES))
        (self.dir / "fail").unlink()
        for again in (engine, self.engine()):  # a restart of the service does not clear the latch
            with self.assertRaisesRegex(ValueError, "latched"):
                avd.offload(self.connect(again), bytes(host.INPUT_BYTES))
        self.assertEqual(self.submits(), 1)

    def test_a_hang_latches_too(self):
        (self.dir / "hang").touch()
        self.addCleanup(setattr, host, "RUN_TIMEOUT_S", host.RUN_TIMEOUT_S)
        host.RUN_TIMEOUT_S = 0.5
        with self.assertRaisesRegex(host.EngineError, "did not finish"):
            self.engine().run(bytes(host.INPUT_BYTES))
        self.assertTrue((self.dir / "latch").exists())

    def test_a_busy_engine_is_refused_without_a_latch(self):
        self.addCleanup(setattr, host.take_lock, "__defaults__", host.take_lock.__defaults__)
        host.take_lock.__defaults__ = (0.05,)
        with (self.dir / "lock").open("a") as other:
            host.fcntl.flock(other, host.fcntl.LOCK_EX)
            with self.assertRaisesRegex(host.EngineError, "another ANE run"):
                self.engine().run(bytes(host.INPUT_BYTES))
        self.assertEqual((self.submits(), (self.dir / "latch").exists()), (0, False))

    def test_a_short_request_never_reaches_the_ane(self):
        guest, served = socket.socketpair()
        with served:
            guest.sendall(b"x" * 100)
            guest.close()
            with self.assertRaisesRegex(ConnectionError, "100 of 92160"):
                host.answer(served, self.engine())
        self.assertEqual(self.submits(), 0)

    def test_only_the_pinned_program_is_served(self):
        with self.assertRaisesRegex(SystemExit, "is not the pinned program"):
            host.Engine(self.program, self.dir / "latch", str(self.runner), self.dir / "lock")


def program(queue=0x40, reads=5, writes=4, tasks=3):
    """A small ANEC file: the header fields the checker reads, then a chain of tasks."""
    content = bytearray(64 * tasks)
    for i in range(tasks):
        surfaces = (reads | 0x20 if i == 0 else 0) | (writes if i == tasks - 1 else 3) << 12
        following = 64 * (i + 1) if i < tasks - 1 else 0
        struct.pack_into("<I", content, 64 * i, queue << 16 | i)
        struct.pack_into("<II", content, 64 * i + 0x1C, following, surfaces)
    # Task 0 declares its own length (word 1 bits 16:24, words less one): the 0x1F8 td_size.
    struct.pack_into("<I", content, 4, (0x1F8 // 4 - 1) << 16)
    header = bytearray(build.HEADER_BYTES)
    struct.pack_into("<QIIQQII", header, 0, len(content), 0x1F8, tasks, len(content), 0, 1, 1)
    struct.pack_into("<II", header, 40 + 4 * 4, host.OUTPUT_BYTES // 512, host.INPUT_BYTES // 512)
    return bytes(header + content)


class BuildTests(unittest.TestCase):
    def test_a_complete_program_is_accepted(self):
        build.check_anec(program())

    def test_a_program_that_would_hang_the_ane_is_refused(self):
        with self.assertRaisesRegex(ValueError, "task 0: id 0, queue 0x0"):
            build.check_anec(program(queue=0))
        with self.assertRaisesRegex(ValueError, "the tasks read channels"):
            build.check_anec(program(reads=4, writes=5))
        broken = bytearray(program())
        struct.pack_into("<I", broken, build.HEADER_BYTES + 64 + 0x1C, 0)
        with self.assertRaisesRegex(ValueError, "chain does not end"):
            build.check_anec(bytes(broken))

    def test_a_td_size_that_truncates_the_first_task_is_refused(self):
        # The firmware dispatches the bootstrap task as exactly td_size bytes; a clamp shorter
        # than task 0's declared length hangs the engine (tm completion failed -110).
        clamped = bytearray(program())
        struct.pack_into("<I", clamped, 8, 0x1F8 - 0x84)
        with self.assertRaisesRegex(ValueError, "first task declares"):
            build.check_anec(bytes(clamped))

    def test_a_td_size_that_overruns_the_first_task_is_refused(self):
        # The other direction of the island hang: the firmware reads past task 0 into the next
        # task's bytes, so a td_size longer than the declared task is just as wrong.
        overrun = bytearray(program())
        struct.pack_into("<I", overrun, 8, 0x300)
        with self.assertRaisesRegex(ValueError, "first task declares"):
            build.check_anec(bytes(overrun))


class GateTests(unittest.TestCase):
    def found(self, change=None, **kwargs):
        doc = copy.deepcopy(receipt())
        if change:
            change(doc)
        return " / ".join(avd.findings(doc, **{"commit": COMMIT, "run_id": RUN, "now": NOW, **kwargs}))

    def test_a_fresh_receipt_is_accepted_with_its_median_and_p95(self):
        self.assertEqual(self.found(), "")
        self.assertEqual(receipt()["latency"]["decode_ms"], {"median": 39.5, "p95": 57.0})

    def test_a_missing_or_broken_receipt_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            args = ["gate", str(path), "--commit", COMMIT, "--run-id", RUN]
            self.assertEqual(avd.main(args), 1)
            for text in ("", "{", "[]", "{}", json.dumps({"schema": avd.SCHEMA, "prov": "measured"})):
                path.write_text(text)
                self.assertEqual(avd.main(args), 1, text)
            fresh = {**receipt(), "captured_at": dt.datetime.now(dt.timezone.utc).isoformat()}
            path.write_text(json.dumps(fresh))
            self.assertEqual(avd.main(args), 0)

    def test_a_stale_receipt_fails(self):
        self.assertIn("stale: measured at commit", self.found(commit="b" * 40))
        self.assertIn("stale: from CI run", self.found(run_id="4243"))
        self.assertIn("stale: 25.1 hours old", self.found(now=NOW + dt.timedelta(hours=25)))
        self.assertIn("stale", self.found(now=NOW - dt.timedelta(hours=1)))

    def test_a_receipt_that_does_not_prove_the_claim_fails(self):
        def every(**values):
            return lambda doc: [row.update(values) for row in doc["decodes"]]

        cases = [
            ("not a measured", lambda d: d.update(prov="example")),
            ("not measured on the M1", lambda d: d["machine"].update(configured_ram_bytes=16 * 1024**3)),
            ("at least 30", lambda d: d.update(decodes=d["decodes"][:29])),
            ("1 of 40 decodes did not run", lambda d: d["decodes"][3].update(engine="cpu")),
            ("40 of 40 decodes did not run", every(program_sha256="0" * 64)),
            ("did not run the pinned", every(device_ms=0)),
            ("shorter than the ANE time", lambda d: d["decodes"][0].update(device_ms=99.0)),
            ("read the wrong text", lambda d: d["decodes"][0].update(text="Cancel")),
            ("do not cover every test line", every(text="Apply", expected="Apply")),
            ("do not match the listed decodes", lambda d: d["latency"]["decode_ms"].update(p95=1.0)),
            ("not offline", lambda d: d["network"].update(interfaces=["enp0s1", "lo"])),
            ("not offline", lambda d: d["network"].update(external_calls=[{"exe": "curl"}])),
            ("not offline", lambda d: d["network"].update(sockets_opened=4)),
            ("engine is not the pinned", lambda d: d["engine"].update(program_sha256="0" * 64)),
            ("engine is not the pinned", lambda d: d["engine"].update(name="cpu")),
            ("model is not the pinned", lambda d: d.update(model={"name": "other"})),
        ]
        for expected, change in cases:
            with self.subTest(expected):
                self.assertIn(expected, self.found(change))


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.text = (REPO / ".github/workflows/ane-vision-decode.yml").read_text(encoding="utf-8")

    def test_the_vm_measures_and_a_hosted_job_always_gates(self):
        measure, gate = re.split(r"^  gate:\n", self.text, flags=re.M)
        self.assertIn("pull_request:", measure)
        self.assertIn("runs-on: [self-hosted, Linux, ARM64, m1-8g-vm]", measure)
        self.assertIn("ane_vision_decode measure", measure)
        self.assertIn("runs-on: ubuntu-latest", gate)
        self.assertIn("if: always()", gate)
        self.assertIn("ane_vision_decode gate", gate)

    def test_a_fork_never_runs_on_the_vm(self):
        self.assertIn("github.event.pull_request.head.repo.full_name == github.repository", self.text)


if __name__ == "__main__":
    unittest.main()
