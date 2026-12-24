"""RSI-1 kernel-lane profiling: GPU tick units, RADV/Xe register stats, ANE host-versus-device calls, `doctor`.

omarchy-mlx#2486 read 90.2 ms of GPU kernels in a 1073 ms RX 9070 decode as 8.4% GPU-busy, and was reported burned
by 10 ns GPU ticks read as ns: such a read undercounts GPU time tenfold. These tests pin the guards that catch that
class of mistake, plus the stat and timeline ingest the lanes read before they patch.
"""

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import doctor, remote, xray


def write(tmp, name, text):
    p = Path(tmp) / name
    p.write_text(text if isinstance(text, str) else json.dumps(text))
    return p


def parsed(text, name):
    with tempfile.TemporaryDirectory() as tmp:
        return xray.parse(write(tmp, name, text))


def mlx_stream(period, subs, end_t):
    """omarchy-mlx gpu_profiler.h records of a run on RADV. `subs` holds (submit host ns, [(t0, t1) ticks], join wait
    ns or None[, join start host ns]) per submission; a join starts 50 us after its submit unless given. Ticks are
    10 ns each in truth."""
    recs = [{"k": "meta", "device": "AMD Radeon RX 9070 (RADV GFX1201)", "period_ns": period, "valid_bits": 64,
             "pool": 65536, "label": "decode", "host_t0": 0, "wheel": "w", "tag": "t"},
            {"k": "kn", "names": ["gemv_q4"]}]
    for s, (t, dispatches, wait, *join_t) in enumerate(subs, 1):
        recs.append({"k": "s", "s": s, "dur": 15_000, "t": t})
        recs += [{"k": "d", "s": s, "e": 0, "h": 1000, "t0": t0, "t1": t1} for t0, t1 in dispatches]
        if wait is not None:
            recs.append({"k": "j", "s": s, "wait": wait, "inval": 100, "t": (join_t or [t + 50_000])[0],
                         "reason": "eval"})
    recs.append({"k": "end", "t": end_t, "dispatches": sum(len(sub[1]) for sub in subs), "submissions": len(subs)})
    return "\n".join(json.dumps(r) for r in recs) + "\n"


def radv_profile(period, subs=11):
    """A decode: one submission per ms on the host clock, each one 0.9 ms dispatch (90,000 ticks) that starts as it
    is submitted, then a join that waits for it."""
    return mlx_stream(period, [(s * 1_000_000, [(s * 100_000, s * 100_000 + 90_000)], 850_000)
                               for s in range(1, subs + 1)], (subs + 1) * 1_000_000)


class GpuTickUnits(unittest.TestCase):
    def test_ticks_read_as_ns_fail_the_host_clock_check(self):
        rec = parsed(radv_profile(1.0), "gpu.ndjson")
        clock = rec["meta"]["gpu_clock"]
        self.assertEqual((clock["ratio"], clock["implied_period_ns"], clock["ok"]), (0.1, 10.0, False))
        self.assertEqual((clock["joined_submissions"], clock["host_min_ms"], clock["host_max_ms"], clock["device_ms"]),
                         ([1, 11], 9.085, 10.915, 1.0))
        self.assertTrue(rec["flags"][0].startswith("GPU clock check FAILED"), rec["flags"])
        self.assertIn("about 10.0 ns per tick", rec["flags"][0])

    def test_the_real_period_passes_and_scales_every_span(self):
        rec = parsed(radv_profile(10.0), "gpu.ndjson")
        self.assertEqual((rec["meta"]["gpu_clock"]["ratio"], rec["meta"]["gpu_clock"]["ok"]), (1.0, True))
        self.assertFalse(any("clock" in f for f in rec["flags"]), rec["flags"])
        (gpu,) = rec["timeline"]
        self.assertEqual((gpu["spans"], gpu["busy_ms"]), (11, 9.9))  # 11 x 90,000 ticks x 10 ns
        self.assertEqual(rec["meta"]["period_ns"], 10.0)

    def test_a_period_too_large_puts_gpu_busy_past_the_host_window(self):
        rec = parsed(radv_profile(100.0), "gpu.ndjson")
        self.assertTrue(any(f.startswith("GPU busy 99.0 ms exceeds the 12.000 ms") for f in rec["flags"]),
                        rec["flags"])

    def test_a_missing_period_is_never_guessed(self):
        for bad in (None, 0, -10, "10", True):
            text = radv_profile(10.0).replace('"period_ns": 10.0', f'"period_ns": {json.dumps(bad)}')
            rec = parsed(text, "gpu.ndjson")
            self.assertEqual(rec["timeline"], [], bad)
            self.assertIn("not a positive number", rec["flags"][0])
            self.assertNotIn("gpu_clock", rec["meta"])
        rec = parsed(radv_profile(10.0).replace('"period_ns": 10.0, ', ""), "gpu.ndjson")
        self.assertEqual(rec["timeline"], [])

    def test_one_submission_cannot_check_the_clock(self):
        self.assertNotIn("gpu_clock", parsed(radv_profile(1.0, subs=1), "gpu.ndjson")["meta"])

    def test_two_joins_one_ms_apart_are_enough(self):
        clock = parsed(radv_profile(1.0, subs=2), "gpu.ndjson")["meta"]["gpu_clock"]
        self.assertEqual(clock["joined_submissions"], [1, 2])

    def test_a_queued_burst_with_the_right_period_passes(self):
        """Prefill: 11 submissions 150 us apart on the host, each 1 ms on the GPU back to back, one join at the end
        (reviewer repro on #59). Submit times say nothing about GPU start here, so no check is made."""
        burst = [(s * 150_000, [((s - 1) * 100_000, s * 100_000)], None) for s in range(1, 11)]
        burst.append((11 * 150_000, [(1_000_000, 1_100_000)], 11_000_000 - 11 * 150_000 - 50_000))
        rec = parsed(mlx_stream(10.0, burst, 13_000_000), "gpu.ndjson")
        self.assertNotIn("gpu_clock", rec["meta"])
        self.assertFalse(any("clock" in f or "exceeds" in f for f in rec["flags"]), rec["flags"])

    def test_two_queued_bursts_drained_by_joins_pass(self):
        """Each burst queues 5 submissions of 2 ms behind host submits 50 us apart; a join drains each burst."""
        def burst(t, tick):
            subs = [(t + i * 50_000, [(tick + i * 200_000, tick + (i + 1) * 200_000)], None) for i in range(5)]
            subs[-1] = (*subs[-1][:2], 10_000_000 - 4 * 50_000 - 50_000)
            return subs
        clock = parsed(mlx_stream(10.0, burst(0, 0) + burst(10_500_000, 1_050_000), 21_000_000),
                       "gpu.ndjson")["meta"]["gpu_clock"]
        self.assertEqual((clock["joined_submissions"], clock["ok"], clock["ratio"]), ([5, 10], True, 1.0))

    def test_a_late_join_with_the_right_period_passes(self):
        """async_eval then .item() 5 ms later (reviewer repro on #59): the GPU ended at 2.9 ms, the join started at
        8.0 ms and waited 3 us. The join return bounds the end; it does not date it."""
        subs = [(1_000_000, [(100_000, 190_000)], 850_000), (2_000_000, [(200_000, 290_000)], 3_000, 8_000_000)]
        rec = parsed(mlx_stream(10.0, subs, 9_000_000), "gpu.ndjson")
        self.assertTrue(rec["meta"]["gpu_clock"]["ok"])
        self.assertFalse(any("clock" in f for f in rec["flags"]), rec["flags"])

    def test_submit_bounds_prefer_the_queue_entry_time(self):
        bounds = xray._host_bounds([{"k": "s", "s": 1, "dur": 10, "t": 100}, {"k": "q", "s": 1, "queue_t0": 95},
                                    {"k": "j", "s": 1, "wait": 7, "t": 120}, {"k": "j", "s": 1, "wait": 0, "t": 200}])
        self.assertEqual(bounds, {1: (95, 127)})

    def test_a_factor_of_two_is_still_inside_the_check(self):
        for period, ratio in ((5.0, 0.5), (20.0, 2.0)):
            clock = parsed(radv_profile(period), "gpu.ndjson")["meta"]["gpu_clock"]
            self.assertEqual((clock["ratio"], clock["ok"]), (ratio, True))


# radv_pipeline.c block with the full AMD isa of src/util/shader_stats.xml (synthetic values, real names and order)
RADV_ACO = """
Compute Shader:
*** SHADER STATS ***
Driver pipeline hash: 1234567890
SGPRs: 104
VGPRs: 128
Spilled SGPRs: 0
Spilled VGPRs: 0
Code size: 9000
LDS size: 16384
Scratch size: 0
Subgroups per SIMD: 8
Combined inputs: 0
Combined outputs: 0
Hash: 3735928559
Instructions: 2000
Copies: 40
Branches: 12
Latency: 50000
Inverse Throughput: 9000
VMEM Clause: 30
SMEM Clause: 20
Pre-Sched SGPRs: 98
Pre-Sched VGPRs: 120
VALU: 1200
SALU: 300
VMEM: 150
SMEM: 60
VOPD: 4
********************
"""

# brw_to_binary.cpp's INTEL_DEBUG dump line (synthetic values, the real format string)
XE_DUMP = ("Native code for unnamed compute shader (src_hash 0x00000000) (blake3 abc)\n"
           "SIMD16 shader: 1234 instructions. 2 loops. 5678 cycles. 3:5 spills:fills, 17 sends, "
           "scheduled with mode top-down. Promoted 0 constants. GRF registers: 128. "
           "Compacted 19744 to 16000 bytes (19%)\n")


class RegisterStats(unittest.TestCase):
    def test_radv_aco_stats_keep_register_files_apart(self):
        rec = parsed(RADV_ACO, "radv.log")
        (row,) = rec["attribution"]
        self.assertEqual((row["label"], row["value"], row["unit"]), ("compute shader shader (2000 instrs)", 128,
                                                                     "vgprs"))
        for bit in ("128 VGPRs / 104 SGPRs", "1200 VALU", "300 SALU", "150 VMEM", "50000 latency cycles",
                    "9000 inverse throughput", "8 max waves", "16384 B LDS"):
            self.assertIn(bit, row["note"])
        self.assertEqual(rec["flags"], [])  # 232 registers summed would trip the AGX occupancy flag
        twice = parsed(RADV_ACO + RADV_ACO, "radv.log")
        self.assertIn("x2 compiles", twice["attribution"][0]["note"])
        self.assertEqual(twice["meta"]["shaders"], 1)
        alu = next(h for h in rec["headroom"] if h["label"] == "ALU instruction share")
        self.assertEqual(alu["value"], 75.0)  # (1200 VALU + 300 SALU) / 2000 instructions
        self.assertEqual(rec["meta"]["isas"], ["amd"])

    def test_radv_spills_are_registers_not_ops(self):
        rec = parsed(RADV_ACO.replace("Spilled VGPRs: 0", "Spilled VGPRs: 6"), "radv.log")
        self.assertEqual((rec["attribution"][0]["value"], rec["attribution"][0]["unit"]), (6, "spilled regs"))
        spills = next(c for c in rec["compile"] if c["label"] == "spill and fill ops, all shaders")
        self.assertEqual((spills["value"], spills["unit"]), (6, "spilled regs"))
        self.assertIn("6 spilled VGPRs / 0 spilled SGPRs, 0 B scratch", rec["flags"][0])
        both = parsed(RADV_ACO.replace("Spilled VGPRs: 0", "Spilled VGPRs: 6").replace("Spilled SGPRs: 0",
                                                                                        "Spilled SGPRs: 3"), "radv.log")
        self.assertEqual(both["attribution"][0]["value"], 9)

    def test_xe_dump_line_reads_grf_and_code_size(self):
        rec = parsed(XE_DUMP, "xe.log")
        (row,) = rec["attribution"]
        self.assertEqual((row["label"], row["value"], row["unit"]), ("SIMD16 shader (1234 instrs)", 8, "spill-ops"))
        self.assertIn("128 grfs", row["note"])
        self.assertIn("17 sends", row["note"])
        rows = xray.parse_shaderdb_text(XE_DUMP, "xe.log")
        self.assertEqual((rows[0]["isa"], rows[0]["fields"]["grf"], rows[0]["fields"]["code_size"]),
                         ("intel", 128, 16000))
        self.assertNotIn("to", rows[0]["fields"])  # "Compacted 19744 to 16000 bytes" is not a counter
        largest = next(c for c in rec["compile"] if c["label"] == "largest register count")
        self.assertEqual((largest["value"], largest["unit"]), (128, "grfs"))


# tools/qwen_m2_decode.py timings.tsv: prompt, step, program, host CALL wall ms, device exec ms[, cpu]
ANE_CALLS = ("p001\t0\t0\t4.05\t1.975\n"
             "p001\t0\t1\t2.32\t0.543\n"
             "p001\t0\t2\t7.05\t5.339\n"
             "p001\t1\t0\t4.00\t2.000\n"
             "p001\t1\t1\t2.30\t0.500\n"
             "p001\t1\t2\t7.00\t5.300\t3\n")


class AneCalls(unittest.TestCase):
    def test_host_and_device_split_per_call(self):
        rec = parsed(ANE_CALLS, "timings.tsv")
        self.assertEqual((rec["tool"], rec["kind"]), ("omarchy-ane", "call-timeline"))
        dev = next(a for a in rec["attribution"] if a["label"] == "ANE exec (device)")
        host = next(a for a in rec["attribution"] if a["label"] == "host round-trip outside exec")
        self.assertEqual((dev["value"], dev["share"]), (15.657, 0.586))
        self.assertEqual((host["value"], host["component"]), (11.063, "host"))
        self.assertEqual(host["share"], 0.414)
        prog = rec["attribution"][2]  # largest device time first
        self.assertEqual((prog["label"], prog["value"], prog["share"]), ("program 2", 10.639, 0.6795))
        self.assertEqual(prog["note"], "2 calls, host round-trip +3.411 ms")
        device, roundtrip = rec["timeline"]
        self.assertEqual((device["track"], device["spans"], device["busy_pct"], device["median_us"]),
                         ("ane device", 6, 58.6, 2000.0))
        self.assertEqual((roundtrip["track"], roundtrip["busy_ms"], roundtrip["median_us"]),
                         ("host round-trip", 11.063, 1800.0))
        self.assertEqual(rec["headroom"][0]["value"], 58.6)
        steps = next(h for h in rec["headroom"] if h["label"] == "ANE steps/s")
        self.assertEqual((steps["value"], steps["ceiling"]), (74.85, 127.74))
        self.assertEqual((rec["meta"]["calls"], rec["meta"]["steps"], rec["meta"]["programs"]), (6, 2, 3))
        self.assertEqual(rec["flags"], [])

    def test_ipc_bound_impossible_and_missing_calls_are_flagged(self):
        text = "p\t0\t0\t5.0\t1.0\np\t0\t1\t1.0\t1.5\np\t0\t2\t1.0\t1.04\np\t1\t0\t3.0\tNone\np\t1\t1\t1.0\tinf\n"
        flags = " | ".join(parsed(text, "timings.tsv")["flags"])
        self.assertIn("1 calls report device exec above the host round-trip", flags)  # 1.04 over 1.0 is timer slack
        self.assertIn("host round-trip outside exec is 57% of CALL wall: session IPC", flags)
        self.assertIn("2 calls carry no exec time", flags)

    def test_a_mostly_foreign_tab_file_is_not_an_ane_receipt(self):
        self.assertIsNone(xray._ane_calls("p\t0\t0\t1.0\t0.5\n" + "x\ty\n" * 9, "t.tsv"))
        self.assertIsNotNone(xray._ane_calls("p\t0\t0\t1.0\t0.5\n" * 9 + "x\ty\n", "t.tsv"))

    def test_diff_gate_names_the_regressed_program(self):
        slower = ANE_CALLS.replace("7.05\t5.339", "9.55\t7.839").replace("7.00\t5.300", "9.50\t7.800")
        with tempfile.TemporaryDirectory() as tmp:
            d = xray.diff(xray.load_report(write(tmp, "a.tsv", ANE_CALLS)),
                          xray.load_report(write(tmp, "b.tsv", slower)))
        pct, row = xray.diff_gate(d)
        self.assertEqual(row["label"], "program 2")
        self.assertAlmostEqual(pct, 47.0, places=0)

    def test_other_tab_text_is_not_an_ane_receipt(self):
        self.assertIsNone(xray._ane_calls("name\tvalue\nalpha\t1\n", "x.tsv"))


M5_LINUX = {"system": "Linux", "arch": "aarch64", "model": "Apple MacBook Pro (16-inch, M5 Max, 2025)",
            "kernel": "7.2", "stats": ["agx_stats", "drm:aurora", "vulkan:honeykrisp", "vulkaninfo"],
            "accel": [], "modules": ["ane_h17_boot_probe"], "icds": ["asahi_icd.aarch64.json"], "tools": ["perf"],
            "mlx_python": True, "accel_rw": False}
X86_BOX = {"system": "Linux", "arch": "x86_64", "model": "", "kernel": "6.18",
           "stats": ["drm:amdgpu", "drm:xe", "nvidia-smi", "nvidia-gpu"], "accel": [], "modules": [],
           "icds": ["radeon_icd.x86_64.json", "nvidia_icd.json"], "tools": ["cuda-xray", "nsys", "cpu-xray", "perf"],
           "mlx_python": False, "accel_rw": False}
MAC = {"system": "Darwin", "arch": "arm64", "model": "Mac16,6", "kernel": "25.0", "stats": [], "accel": [],
       "modules": [], "icds": [], "tools": ["metal-xray"], "mlx_python": True, "accel_rw": False}


def states(pf):
    return {r["backend"]: r["state"] for r in doctor.backends(pf)}


class Doctor(unittest.TestCase):
    def test_m5_linux(self):
        rows = {r["backend"]: r for r in doctor.backends(M5_LINUX)}
        self.assertEqual(states(M5_LINUX), {"Honeykrisp AGX": "live", "ANE (omarchy-ane)": "partial",
                                            "RADV (AMD)": "absent", "Intel Xe (ANV)": "absent",
                                            "CUDA (NVIDIA)": "absent", "Metal (macOS)": "absent", "CPU": "partial"})
        self.assertIn("AGX_MESA_DEBUG=shaderdb", rows["Honeykrisp AGX"]["next"])
        self.assertIn("ane_h17_boot_probe is loaded, but no accel device is bound", rows["ANE (omarchy-ane)"]["why"])
        self.assertIsNone(rows["ANE (omarchy-ane)"]["next"])

    def test_x86_box_with_radv_xe_without_anv_and_cuda(self):
        rows = {r["backend"]: r for r in doctor.backends(X86_BOX)}
        self.assertEqual(rows["RADV (AMD)"]["state"], "live")
        self.assertIn("RADV_DEBUG=shaderstats", rows["RADV (AMD)"]["next"])
        self.assertEqual(rows["Intel Xe (ANV)"]["state"], "partial")
        self.assertIn("no intel_icd*.json Vulkan ICD", rows["Intel Xe (ANV)"]["why"])
        self.assertEqual((rows["CUDA (NVIDIA)"]["state"], rows["CPU"]["state"]), ("live", "live"))
        self.assertEqual(rows["Honeykrisp AGX"]["why"], "no Apple GPU bound to an asahi, apple or aurora DRM driver")

    def test_macos(self):
        self.assertEqual(states(MAC), {"Honeykrisp AGX": "absent", "ANE (omarchy-ane)": "absent",
                                       "RADV (AMD)": "absent", "Intel Xe (ANV)": "absent", "CUDA (NVIDIA)": "absent",
                                       "Metal (macOS)": "live", "CPU": "partial", "Vulkan (macOS)": "absent"})

    def test_macos_optional_drivers(self):
        pf = {**MAC, "chip": "Apple M5 Max", "stats": ["metal-gpu", "macos-ane"], "icds": ["MoltenVK_icd.json"]}
        got = states(pf)
        self.assertEqual((got["ANE (omarchy-ane)"], got["Vulkan (macOS)"], got["Metal (macOS)"]),
                         ("partial", "partial", "live"))
        self.assertIn("Apple M5 Max, Mac16,6", doctor.render("mac", pf, doctor.backends(pf)))

    def test_mac_preflight_survives_without_ioreg_or_sysctl(self):
        fake = "import platform; platform.system = lambda: 'Darwin'\n" + remote.PREFLIGHT
        with TemporaryDirectory() as tmp:
            env = {**os.environ, "PATH": tmp, "HOME": tmp}
            if not os.path.isdir("/proc"):  # macOS lists processes with ps
                Path(tmp, "ps").symlink_to("/bin/ps")
            p = subprocess.run([sys.executable, "-", "", "", "[]"], input=fake, text=True, capture_output=True,
                               timeout=120, env=env, check=False)
        self.assertEqual(p.returncode, 0, p.stderr)
        pf = json.loads(p.stdout)
        self.assertEqual(pf["chip"], "")
        self.assertEqual({r["state"] for r in doctor.backends(pf)} - {"absent", "partial"}, set())

    def test_ane_bound_needs_a_writable_node(self):
        pf = {**M5_LINUX, "accel": ["ane_t6021"], "stats": M5_LINUX["stats"] + ["ane_stats"]}
        self.assertEqual(states(pf)["ANE (omarchy-ane)"], "partial")
        self.assertEqual(states({**pf, "accel_rw": True})["ANE (omarchy-ane)"], "live")

    def test_nouveau_is_a_partial_cuda_and_a_bare_nvidia_smi_is_absent(self):
        self.assertEqual(states({**X86_BOX, "stats": ["drm:nouveau"]})["CUDA (NVIDIA)"], "partial")
        row = next(r for r in doctor.backends({**X86_BOX, "stats": ["nvidia-smi"]}) if r["backend"] == "CUDA (NVIDIA)")
        self.assertEqual((row["state"], row["why"]), ("absent", "nvidia-smi is installed, but the NVIDIA driver sees "
                                                                "no GPU"))

    def test_an_apple_gpu_without_honeykrisp_or_omarchy_mlx_is_partial(self):
        pf = {**M5_LINUX, "stats": ["drm:aurora"], "mlx_python": False}
        row = doctor.backends(pf)[0]
        self.assertEqual((row["backend"], row["state"]), ("Honeykrisp AGX", "partial"))
        self.assertIn("install omarchy-mlx", row["why"])
        self.assertEqual(doctor.backends({**pf, "mlx_python": True})[0]["state"], "live")

    def test_doctor_cmd_prints_json_and_refuses_an_unreachable_target(self):
        real = remote.preflight
        try:
            remote.preflight = lambda host: {"reachable": True, "hostname": "m5", **M5_LINUX}
            with unittest.mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                doctor.doctor_cmd("m5", True)
            report = json.loads(out.getvalue())
            self.assertEqual((report["target"], report["host"]["hostname"], len(report["backends"])), ("m5", "m5", 7))
            remote.preflight = lambda host: {"reachable": False, "error": "timeout"}
            with self.assertRaisesRegex(SystemExit, "m5: unreachable: timeout"):
                doctor.doctor_cmd("m5", False)
        finally:
            remote.preflight = real

    def test_render_counts(self):
        text = doctor.render("m5", M5_LINUX, doctor.backends(M5_LINUX))
        self.assertTrue(text.endswith("1 live, 2 partial, 4 absent"), text)

    def test_apple_gpu_signals_match_the_preflight(self):
        m = re.search(r"apple_gpu = any\(stats\[k\] for k in \(([^)]*)\)\)", remote.PREFLIGHT)
        self.assertEqual(set(doctor.APPLE_GPU), set(re.findall(r'"([^"]+)"', m.group(1))))

    def test_preflight_reports_what_doctor_reads(self):
        with TemporaryDirectory() as tmp:
            icd = Path(tmp) / "icd.d"
            icd.mkdir()
            (icd / "radeon_icd.x86_64.json").write_text("{}")
            sysroot = Path(tmp) / "sysroot"
            drv = sysroot / "bus" / "drivers" / "ane_t6021"
            dev = sysroot / "class" / "accel" / "accel0" / "device"
            drv.mkdir(parents=True)
            dev.mkdir(parents=True)
            (dev / "driver").symlink_to(drv)
            env = {**os.environ, "COREGLASS_SYSFS": str(sysroot), "COREGLASS_VK_ICD_DIR": str(icd)}
            env.pop("VK_ICD_FILENAMES", None)
            p = subprocess.run([sys.executable, "-", "", "", "[]"], input=remote.PREFLIGHT,
                               text=True, capture_output=True, timeout=120, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        pf = json.loads(p.stdout)
        self.assertEqual((pf["icds"], pf["accel"]), (["radeon_icd.x86_64.json"], ["ane_t6021"]))
        self.assertIn(pf["system"], ("Linux", "Darwin"))
        self.assertIsInstance(pf["tools"], list)
        self.assertIsInstance(pf["accel_rw"], bool)


RING = """# ane_timeline: seq submit_ns start_ns end_ns tasks rc
4 40000 43000 64000 1 0
3 30000 30000 40000 1 0
2 20000 20000 28000 1 0
1 10000 10000 16000 1 0
"""


class TimelineRings(unittest.TestCase):
    """The ane_timeline/agx_timeline debugfs rings (DESIGN.md producer contract): `coreglass xray` reads a
    `sudo cat` dump of either ring as exec spans, the in-driver dispatch interval, and the host gap
    between calls."""

    def test_ring_splits_exec_dispatch_and_host_gap(self):
        rec = parsed(RING, "ane.timeline")
        self.assertEqual((rec["tool"], rec["kind"]), ("omarchy-ane", "ring-timeline"))
        self.assertEqual([r["label"] for r in rec["timeline"]], ["exec", "dispatch", "host-gap"])
        exec_row, dispatch_row, gap_row = rec["timeline"]
        self.assertEqual((exec_row["track"], exec_row["spans"], exec_row["busy_pct"], exec_row["median_us"],
                          exec_row["p99_us"]), ("ane", 4, 83.3, 10.0, 21.0))
        self.assertEqual((dispatch_row["spans"], dispatch_row["median_us"], dispatch_row["p99_us"]),
                         (4, 0.0, 3.0))
        self.assertEqual((gap_row["spans"], gap_row["median_us"]), (2, 4.0))
        busy = next(h for h in rec["headroom"] if h["label"] == "ane busy in the ring window")
        self.assertEqual(busy["value"], 83.3)
        share = next(h for h in rec["headroom"] if h["label"] == "ane dispatch share of a call")
        self.assertEqual(share["value"], 6.2)
        self.assertEqual((rec["meta"]["rows"], rec["flags"]), (4, []))

    def test_wrap_and_rc_failures_are_flagged_but_spans_survive(self):
        rec = parsed("\n".join(RING.splitlines()[::-1]) + "\n", "ane.timeline")  # oldest-first: the ring read wrong
        self.assertIn("3 rows out of newest-first ring order", " | ".join(rec["flags"]))
        self.assertEqual(rec["meta"]["out_of_order"], 3)
        exec_row = next(r for r in rec["timeline"] if r["label"] == "exec")
        self.assertEqual((exec_row["spans"], exec_row["busy_pct"]), (4, 83.3))
        bad = RING.replace("4 40000 43000 64000 1 0", "4 40000 43000 64000 1 5")
        rec = parsed(bad, "ane.timeline")
        self.assertIn("1 submissions report rc != 0", " | ".join(rec["flags"]))
        self.assertEqual(rec["meta"]["rc_failures"], 1)

    def test_an_agx_named_ring_tracks_the_gpu(self):
        rec = parsed(RING.replace("ane_timeline", "agx_timeline"), "agx.timeline")
        self.assertEqual((rec["tool"], rec["kind"], rec["timeline"][0]["track"]),
                         ("omarchy-gpu", "ring-timeline", "gpu"))

    def test_non_ring_text_still_routes_to_its_own_parser(self):
        self.assertIsNone(xray._ring_timeline("seq 1 2 3.5 4\njunk\n", "ane.timeline"))
        self.assertIsNone(xray._ring_timeline("1 2 3 4\n", "ane.timeline"))  # one row is not a timeline
        self.assertEqual(parsed("1500\n1600\n", "calls.txt")["kind"], "exec-time-raw")  # --time-raw stays raw
        self.assertEqual(parsed(RING, "calls.txt")["kind"], "ring-timeline")  # rows beat the raw sniff

    def test_doctor_prints_the_root_shell_ring_capture_for_the_target_to_decide(self):
        # omarchy-ane registers its ring at /sys/kernel/debug/ane/ane_timeline (die 0) or
        # /sys/kernel/debug/<device>/ane_timeline (w7C forensic check, Joshua #12832). debugfs is root-only and the
        # target may be remote, so doctor inspects nothing: the printed root shell picks the node at capture time
        # (decision behavior: tests/test_doctor_ring_hints.py) and the MLX profile capture is the alternative.
        pf = {**M5_LINUX, "accel": ["ane_t6021"], "stats": M5_LINUX["stats"] + ["ane_stats"], "accel_rw": True}
        rows = {r["backend"]: r for r in doctor.backends(pf)}
        ane = rows["ANE (omarchy-ane)"]["next"]
        self.assertIn("sudo sh -c 'for f in /sys/kernel/debug/ane/ane_timeline /sys/kernel/debug/*/ane_timeline;", ane)
        self.assertIn("> ane.timeline", ane)
        self.assertIn("MLX_OMARCHY_GPU_PROFILE", ane)
        # the AGX row never suggests a ring (aurora-linux has no agx_timeline producer yet)
        self.assertNotIn("agx_timeline", rows["Honeykrisp AGX"]["next"])
        self.assertIn("MLX_OMARCHY_GPU_PROFILE", rows["Honeykrisp AGX"]["next"])
        self.assertNotIn("sudo", rows["Honeykrisp AGX"]["next"])

    def test_ring_capture_expands_its_glob_inside_the_root_shell(self):
        # debugfs is root-only: a glob left to the user's shell stays literal and cat gets a
        # nonexistent path. The capture must be `sudo sh -c 'cat ...'`, and it must not
        # discard stderr (an empty dump must surface, not masquerade as success).
        pf = {**M5_LINUX, "accel": ["ane_t6021"], "stats": M5_LINUX["stats"] + ["ane_stats"], "accel_rw": True}
        for row in doctor.backends(pf):
            nxt = row["next"] or ""
            for ring in ("ane_timeline", "agx_timeline"):
                if ring in nxt and "timeline >" in nxt:
                    self.assertIn("sudo sh -c 'cat", nxt)
                    self.assertNotIn("sudo cat", nxt)
                    self.assertNotIn("2>/dev/null", nxt)


if __name__ == "__main__":
    unittest.main()
