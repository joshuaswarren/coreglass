"""G26: a generic VM, a blind trace, a slow p95 or a blind egress audit must not pass for the target."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import action_loop

from tools.ci import action_loop_m1 as m1

GIB = 1024 ** 3
TURNS = 20
DESKTOP = ("python3", "Xvfb", "xdotool", "scrot", "tesseract", "xdpyinfo")


def run_doc(turns=TURNS, latencies=None, cpus=4, memory_bytes=8 * GIB, rss=300_000_000):
    """A run receipt that holds every budget, in the shape the budget harness writes."""
    rows = []
    for n in range(turns):
        rows.append({"n": n, "total_ms": latencies[n] if latencies else 500.0 + n,
                     "stages_ms": {"capture": 20.0, "ocr": 400.0, "decide": 0.1, "click": 80.0},
                     "click": {"x": 402, "y": 335, "verified": [402, 335]}, "rss_bytes": rss + n})
    return {"schema": action_loop.RUN_SCHEMA, "prov": "measured", "text": "Apply",
            "screen": "/private/elsewhere/screen.png",
            "machine": {"cpus": cpus, "memory_bytes": memory_bytes, "memory_limit": "cgroup v2 memory.max",
                        "cpu_limit": "cgroup v2 cpu.max"},
            "turns": rows}


def desktop_trace(external=(), programs=DESKTOP, complete=True, display=True):
    """A strace of the desktop tree: one socket for the display, then the whole tree exits."""
    lines = [f'{10 + i} execve("/usr/bin/{p}", [...]) = 0' for i, p in enumerate(programs)]
    if display:
        lines.append("11 socket(AF_UNIX, SOCK_STREAM, 0) = 4")
    lines += list(external)
    if complete:
        lines += [f"{10 + i} +++ exited with 0 +++" for i in range(len(programs))]
    return "\n".join(lines) + "\n"


def external_connect(pid=35, address="198.51.100.7", syscall="connect", result=" = -1 EPERM"):
    args = ('{sa_family=AF_INET, sin_port=htons(443), sin_addr=inet_addr("%s")}, 16)'
            if syscall == "connect" else
            '{sa_family=AF_INET, sin_port=htons(53), sin_addr=inet_addr("%s")}, 16)')
    return f"{pid} {syscall}(7, " + args % address + result + "\n"


class Vm(unittest.TestCase):
    """The device tree, not MemTotal and not a label, decides that this is the target VM."""

    def setUp(self):
        self.tree = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(m1.platform, "machine", return_value="aarch64"))
        self.cpu = self.tree / "cpuinfo"
        self.cpu.write_text(
            "CPU implementer : 0x61\nCPU part : 0x022\n\nCPU implementer : 0x61\nCPU part : 0x023\n"
        )
        (self.tree / "compatible").write_bytes(b"linux,dummy-virt\0")
        for name in ("#address-cells", "#size-cells"):
            (self.tree / name).write_bytes(struct.pack(">I", 2))
        self.reg = self.tree / "memory@40000000/reg"
        self.reg.parent.mkdir()
        self.reg.write_bytes(struct.pack(">QQ", 1 << 30, 8 << 30))

    def test_reads_guest_configuration_not_memtotal(self):
        info = m1.m1_vm(self.cpu, self.tree)
        self.assertEqual((info["cpu"], info["vm"]), ("Apple M1", "linux,dummy-virt"))
        self.assertEqual(info["configured_ram_bytes"], 8589934592)
        self.reg.write_bytes(struct.pack(">QQ", 1 << 30, (8 << 30) - 1))
        with self.assertRaisesRegex(ValueError, "8 GiB"):
            m1.m1_vm(self.cpu, self.tree)

    def test_bare_metal_and_other_apple_cores_do_not_qualify(self):
        (self.tree / "compatible").write_bytes(b"apple,t8103\0")
        with self.assertRaisesRegex(ValueError, "guest"):
            m1.m1_vm(self.cpu, self.tree)
        (self.tree / "compatible").write_bytes(b"linux,dummy-virt\0")
        self.cpu.write_text(self.cpu.read_text().replace("0x023", "0x033"))
        with self.assertRaisesRegex(ValueError, "M1"):
            m1.m1_vm(self.cpu, self.tree)

    def test_a_connected_namespace_refuses_the_run(self):
        with (
            mock.patch.object(m1.socket, "if_nameindex", return_value=[(1, "lo"), (2, "eth0")]),
            self.assertRaisesRegex(ValueError, "loopback"),
        ):
            m1.run(Path(self.tree / "out"), smoke=True)


class Trace(unittest.TestCase):
    def test_a_complete_desktop_trace_passes_with_its_evidence(self):
        analysis = m1.analyze_trace(desktop_trace())
        self.assertEqual(analysis["programs"], sorted(DESKTOP))
        self.assertEqual(analysis["socket_opens"], 1)
        self.assertEqual(analysis["nonlocal_socket_opens"], 0)
        self.assertEqual(analysis["external_calls"], [])

    def test_python_matches_by_prefix_not_by_exactly_that_name(self):
        trace = desktop_trace(programs=("python3.12", "Xvfb", "xdotool", "scrot", "tesseract", "xdpyinfo"))
        self.assertIn("python3.12", m1.analyze_trace(trace)["programs"])

    def test_connect_and_send_attempts_are_counted_even_when_they_fail(self):
        trace = desktop_trace(external=[external_connect(), external_connect(36, syscall="sendto")])
        analysis = m1.analyze_trace(trace)
        self.assertEqual(analysis["external_calls"], [
            {"pid": 35, "syscall": "connect", "targets": ["198.51.100.7"]},
            {"pid": 36, "syscall": "sendto", "targets": ["198.51.100.7"]},
        ])

    def test_loopback_unix_and_unaddressed_sends_are_not_outbound(self):
        trace = desktop_trace(external=[
            '37 sendto(9, "x", 1, 0, {sa_family=AF_UNIX, sun_path="/dev/log"}, 16) = 6\n',
            '38 connect(10, {sa_family=AF_UNSPEC, sa_data="\\0\\0"}, 16) = 0\n',
            '39 connect(11, {sa_family=AF_INET, sin_port=htons(8777), '
            'sin_addr=inet_addr("127.0.0.1")}, 16) = 0\n',
            '40 sendmsg(12, {msg_name=NULL, msg_iov=[{iov_base="GET /"}]}, 0) = 6\n',
            '41 connect(13, {sa_family=AF_INET6, sin6_port=htons(8777), '
            'sin6_addr=inet_pton(AF_INET6, "::1")}, 28) = 0\n',
        ])
        self.assertEqual(m1.analyze_trace(trace)["external_calls"], [])

    def test_an_unparseable_address_counts_as_outbound(self):
        trace = desktop_trace(external=[external_connect(address="not-an-address", result=" = 0")])
        self.assertEqual(len(m1.analyze_trace(trace)["external_calls"]), 1)

    def test_a_connect_split_over_unfinished_and_resumed_lines_is_still_counted(self):
        # strace splits an interrupted syscall in two; the address sits on the resumed half.
        trace = desktop_trace(external=[
            "35 connect(7, <unfinished ...>\n",
            '35 <... connect resumed> {sa_family=AF_INET, sin_port=htons(443), '
            'sin_addr=inet_addr("198.51.100.7")}, 16) = 0\n',
            "36 execve(\"/usr/bin/Xvfb\", [\"Xvfb\"] <unfinished ...>\n",
            "36 <... execve resumed>) = 0\n",
            "36 +++ exited with 0 +++\n",
        ])
        analysis = m1.analyze_trace(trace)
        self.assertEqual(analysis["external_calls"],
                         [{"pid": 35, "syscall": "connect", "targets": ["198.51.100.7"]}])
        self.assertEqual(analysis["programs"], sorted(DESKTOP))

    def test_an_ip_socket_open_is_counted_even_without_a_connect(self):
        trace = desktop_trace(external=["37 socket(AF_INET, SOCK_STREAM, 0) = 7\n",
                                        "37 +++ exited with 0 +++\n"])
        analysis = m1.analyze_trace(trace)
        self.assertEqual((analysis["socket_opens"], analysis["inet_socket_opens"],
                          analysis["nonlocal_socket_opens"], analysis["external_calls"]), (2, 1, 1, []))
        trace6 = desktop_trace(external=["37 socket(AF_INET6, SOCK_DGRAM, 0) = 7\n",
                                         "37 +++ exited with 0 +++\n"])
        self.assertEqual(m1.analyze_trace(trace6)["inet_socket_opens"], 1)

    def test_blind_or_incomplete_traces_are_rejected(self):
        for trace in (
            "",
            desktop_trace(programs=("python3", "Xvfb", "xdotool", "scrot")),  # no OCR, no capture
            desktop_trace(display=False),
            desktop_trace(complete=False),
            desktop_trace() + "40 socket(AF_UNIX, SOCK_STREAM, 0) = 12\n",
        ):
            with self.subTest(trace=trace[-40:]), self.assertRaisesRegex(ValueError, "trace"):
                m1.analyze_trace(trace)

    def test_the_control_trace_needs_only_the_control_child(self):
        analysis = m1.analyze_trace(desktop_trace(programs=("python3.11",), display=False),
                                    required=("python*",), display_socket=False)
        self.assertEqual(analysis["programs"], ["python3.11"])

    def test_a_process_the_harness_terminates_is_killed_in_the_trace(self):
        # The harness terminates its tkinter window and Xvfb: only the killed line shows them
        # finishing, and the kernel's SIGCHLD lines in between must not confuse the count.
        lines = [f'{10 + i} execve("/usr/bin/{p}", [...]) = 0' for i, p in enumerate(DESKTOP)]
        lines.append("11 socket(AF_UNIX, SOCK_STREAM, 0) = 4")
        lines += [f"{10 + i} +++ exited with 0 +++" for i in range(len(DESKTOP) - 1)]
        lines.append(f"{10 + len(DESKTOP) - 1} +++ killed by SIGTERM +++")
        lines.append("12 --- SIGCHLD {si_signo=SIGCHLD, si_code=CLD_EXITED} ---")
        analysis = m1.analyze_trace("\n".join(lines) + "\n")
        self.assertEqual((analysis["external_calls"], analysis["socket_opens"]), ([], 1))


class Run(unittest.TestCase):
    """run() composes the harness receipt, the trace audit and the run gate."""

    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(m1.socket, "if_nameindex", return_value=[(1, "lo")]))
        self.enterContext(mock.patch.object(m1.platform, "machine", return_value="x86_64"))

    def traced(self, rc=0, external=(), doc=None, programs=DESKTOP):
        def run_traced(trace, child, timeout=None):
            Path(trace).write_text(desktop_trace(external=external, programs=programs))
            if doc is not None:
                out = Path(child[child.index("--out") + 1])
                out.write_text(json.dumps(doc))
            return subprocess.CompletedProcess(child, rc)

        return mock.patch.object(m1, "_run_traced", side_effect=run_traced)

    def receipt(self):
        return json.loads((self.out / m1.RECEIPT_NAME).read_text())

    def test_a_clean_smoke_run_gates_and_publishes_its_evidence(self):
        with self.traced(doc=run_doc()):
            self.assertEqual(m1.run(self.out, smoke=True), 0)
        receipt = self.receipt()
        self.assertEqual((receipt["schema"], receipt["prov"]), (action_loop.RUN_SCHEMA, "measured"))
        self.assertEqual((receipt["target"], receipt["vm"]), ("smoke", {"arch": "x86_64"}))
        self.assertEqual(receipt["screen"], "screen.png")  # no private paths in the receipt
        self.assertEqual(receipt["external_network_calls"], 0)
        self.assertEqual(receipt["network_audit"]["interfaces"], ["lo"])
        self.assertEqual(receipt["network_audit"]["method"],
                         "strace -f socket,connect,sendto,sendmsg,sendmmsg,execve")
        self.assertEqual(receipt["gate"]["findings"], [])
        self.assertLess(receipt["gate"]["p95_ms"], receipt["gate"]["budgets"]["p95_ms"])
        self.assertTrue(receipt["ok"])
        self.assertTrue((self.out / m1.TRACE_NAME).is_file())

    def test_the_m1_run_verifies_the_vm_and_uses_the_budget(self):
        with (
            mock.patch.object(m1, "m1_vm", return_value={"cpu": "Apple M1", "configured_ram_bytes": 8 * GIB}),
            self.traced(doc=run_doc()),
        ):
            self.assertEqual(m1.run(self.out), 0)
        receipt = self.receipt()
        self.assertEqual((receipt["target"], receipt["vm"]["cpu"]), ("m1-8g-vm", "Apple M1"))
        self.assertEqual(receipt["gate"]["budgets"]["cpus"], 4)  # the budget gate, not relaxed

    def test_a_slow_p95_or_a_lost_click_fails_the_gate_and_still_writes_the_receipt(self):
        lost = run_doc()
        lost["turns"][3]["click"]["verified"] = [10, 10]  # the pointer is somewhere else
        for doc in (run_doc(latencies=[999.0] * (TURNS - 2) + [1500.0, 1500.0]), lost):
            (self.out / m1.RECEIPT_NAME).unlink(missing_ok=True)
            with self.traced(doc=doc):
                self.assertEqual(m1.run(self.out, smoke=True), 1)
            receipt = self.receipt()
            self.assertFalse(receipt["ok"])
            self.assertTrue(receipt["gate"]["findings"])

    def test_the_m1_machine_gate_is_not_relaxed_on_the_target(self):
        with (
            mock.patch.object(m1, "m1_vm", return_value={"cpu": "Apple M1", "configured_ram_bytes": 8 * GIB}),
            self.traced(doc=run_doc(cpus=8)),
        ):
            self.assertEqual(m1.run(self.out), 1)
        self.assertEqual([f["kind"] for f in self.receipt()["gate"]["findings"]], ["machine-too-big"])

    def test_the_smoke_relaxes_only_the_machine_budget(self):
        with self.traced(doc=run_doc(cpus=8, memory_bytes=16 * GIB)):
            self.assertEqual(m1.run(self.out, smoke=True), 0)
        self.assertEqual(self.receipt()["gate"]["findings"], [])

    def test_one_outbound_attempt_fails_the_run(self):
        with self.traced(doc=run_doc(), external=[external_connect()]):
            self.assertEqual(m1.run(self.out, smoke=True), 1)
        receipt = self.receipt()
        self.assertEqual(receipt["external_network_calls"], 1)
        self.assertFalse(receipt["ok"])
        self.assertTrue(receipt["gate"]["ok"])  # the p95 and RAM gate alone was fine

    def test_an_unconnected_ip_socket_open_is_evidence_not_an_attempt(self):
        # xdpyinfo's libc address-family probe opens AF_INET sockets without connecting: it is
        # recorded in the audit, and with no connect or send the run still holds.
        with self.traced(doc=run_doc(),
                         external=["37 socket(AF_INET, SOCK_STREAM, 0) = 7\n",
                                   "37 +++ exited with 0 +++\n"]):
            self.assertEqual(m1.run(self.out, smoke=True), 0)
        receipt = self.receipt()
        self.assertEqual((receipt["external_network_calls"],
                          receipt["network_audit"]["inet_socket_opens"]), (0, 1))
        self.assertTrue(receipt["ok"])

    def test_a_broken_run_keeps_the_trace_and_writes_no_receipt(self):
        with self.traced(rc=2):
            self.assertEqual(m1.run(self.out, smoke=True), 2)
        self.assertFalse((self.out / m1.RECEIPT_NAME).exists())
        self.assertTrue((self.out / m1.TRACE_NAME).is_file())

    def test_a_blind_trace_keeps_the_evidence_and_writes_no_receipt(self):
        with self.assertRaisesRegex(ValueError, "trace"), \
                self.traced(doc=run_doc(), programs=("python3",)):
            m1.run(self.out, smoke=True)
        self.assertTrue((self.out / m1.TRACE_NAME).is_file())
        self.assertFalse((self.out / m1.RECEIPT_NAME).exists())

    def test_the_smoke_passes_its_machine_budget_to_the_harness_too(self):
        self.assertIn("--cpus", m1.budget_child(30, Path("run.json"), Path("screen.png"), smoke=True))
        self.assertNotIn("--cpus", m1.budget_child(30, Path("run.json"), Path("screen.png")))

    def test_an_unexpected_exit_or_a_missing_receipt_is_not_a_gate_verdict(self):
        with self.assertRaisesRegex(ValueError, "exited 3"), self.traced(rc=3):
            m1.run(self.out, smoke=True)
        with self.assertRaisesRegex(OSError, "run.json"), self.traced():  # exit 0 but no receipt
            m1.run(self.out, smoke=True)
        self.assertFalse((self.out / m1.RECEIPT_NAME).exists())

    def test_too_few_turns_are_refused_before_any_display_comes_up(self):
        out = self.out / "m1-desktop"
        with mock.patch.object(m1, "run") as run, self.assertRaises(SystemExit):
            m1.main(["--out", str(out), "--turns", str(action_loop.MIN_TURNS - 1)])
        run.assert_not_called()
        self.assertFalse(out.exists())


class Control(unittest.TestCase):
    """The audit's negative control: the trace must see the attempt the namespace refused."""

    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(m1.socket, "if_nameindex", return_value=[(1, "lo")]))

    def control(self, rc, attempts):
        def run_traced(trace, child, timeout=None):
            Path(trace).write_text(desktop_trace(programs=("python3.11",), display=False,
                                                 external=attempts))
            return subprocess.CompletedProcess(child, rc)

        return mock.patch.object(m1, "_run_traced", side_effect=run_traced)

    def test_a_counted_and_refused_attempt_is_the_control_passing(self):
        with self.control(0, [external_connect()]):
            self.assertEqual(m1.control_run(self.out, ["lo"]), 1)
        receipt = json.loads((self.out / m1.CONTROL_NAME).read_text())
        self.assertEqual(receipt["schema"], m1.CONTROL_SCHEMA)
        self.assertTrue(receipt["control"]["detected"])
        self.assertTrue(receipt["control"]["connect_refused"])
        self.assertEqual(receipt["control"]["target"], "198.51.100.7:443")
        self.assertTrue(receipt["ok"])

    def test_a_blind_audit_proves_nothing(self):
        with self.control(0, ()):
            self.assertEqual(m1.control_run(self.out, ["lo"]), 2)
        self.assertFalse(json.loads((self.out / m1.CONTROL_NAME).read_text())["ok"])

    def test_a_connect_that_succeeds_is_not_isolation(self):
        with self.assertRaisesRegex(ValueError, "not isolated"), self.control(3, [external_connect()]):
            m1.control_run(self.out, ["lo"])

    def test_a_child_that_never_tried_is_a_broken_control(self):
        with self.assertRaisesRegex(ValueError, "exited 1"), self.control(1, [external_connect()]):
            m1.control_run(self.out, ["lo"])


class Workflow(unittest.TestCase):
    ROOT = Path(__file__).resolve().parents[1]

    def setUp(self):
        self.workflow = (self.ROOT / ".github/workflows/action-loop.yml").read_text()

    def test_the_m1_job_gates_on_the_vm_and_publishes_the_receipt(self):
        self.assertIn("  m1-desktop:", self.workflow)
        self.assertIn("runs-on: [self-hosted, Linux, ARM64, m1-8g-vm]", self.workflow)
        # The lab VM is not for pull requests: only a dispatch on main may run it.
        self.assertIn("github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main'",
                      self.workflow)
        self.assertIn("unshare --net", self.workflow)
        self.assertIn("-m tools.ci.action_loop_m1", self.workflow)
        self.assertIn("m1-8g-vm-desktop-action-loop-receipt", self.workflow)
        self.assertIn("retention-days: 30", self.workflow)

    def test_the_hosted_job_exercises_the_same_gates_and_never_claims_the_m1(self):
        self.assertIn("--smoke", self.workflow)
        self.assertIn("target=smoke", self.workflow)
        self.assertIn("--control", self.workflow)
        self.assertIn('[ "$code" -ne 1 ]', self.workflow)  # a blind audit must fail the job


if __name__ == "__main__":
    unittest.main()
