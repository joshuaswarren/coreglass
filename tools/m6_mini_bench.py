#!/usr/bin/env python3
"""Measure one boot of an M6 Mac mini, or compare two boots (macOS = 100%)."""

import argparse
import datetime
import hashlib
import http.client
import json
import math
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RUN_SCHEMA = "coreglass/m6-mini-run/v1"
CATEGORIES = {
    "vaapi_decode": ("decode_fps",),
    "energy": ("idle_j", "decode_1080p_j", "all_core_j"),
    "fio_nvme": ("read_bytes_s", "write_bytes_s"),
    "llama_cpp_vulkan": ("tg128_tokens_s",),
    "stream": ("triad_mb_s",),
    "coremark_7zip": ("coremark_iterations_s", "7zip_mips"),
    "speedometer_jetstream": ("speedometer", "jetstream"),
    "motionmark": ("motionmark",),
}
ENERGY_SECONDS = 30
WARMUP = 5
MIN_PLAYBACK_US = (WARMUP + ENERGY_SECONDS - 2) * 1_000_000
FRAMES = 1800
FIO_OPTIONS = {"ioengine": "psync", "direct": 1, "iodepth": 1, "numjobs": 1, "size": 2 * 1024**3}
FIO_SEQUENTIAL = {
    "write_bytes_s": {"rw": "write", "bs": "1M", "metric": "bw_bytes"},
    "read_bytes_s": {"rw": "read", "bs": "1M", "metric": "bw_bytes"},
}


def positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name}: expected a finite positive number")
    return value


def command(*argv, timeout=600, **kwargs):
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False,
                          env={**os.environ, "LC_ALL": "C", "OMP_NUM_THREADS": str(os.cpu_count())}, **kwargs)
    if proc.returncode:
        raise ValueError(f"{argv[0]} exited {proc.returncode}: {proc.stderr.strip()[-500:]}")
    return proc.stdout


def target():
    if platform.machine() not in ("aarch64", "arm64"):
        raise ValueError("run on the M6 Mac mini, not the machine doing the comparison")
    if sys.platform == "linux":
        model = Path("/proc/device-tree/model").read_text().rstrip("\0\n")
        system = "linux"
    elif sys.platform == "darwin":
        info = json.loads(command("system_profiler", "SPHardwareDataType", "-json"))["SPHardwareDataType"][0]
        model = f"{info['machine_name']} {info['chip_type']}"
        system = "macos"
    else:
        raise ValueError("expected Linux or macOS")
    chip = re.search(r"\bM6(?: Pro)?\b", model)
    if "Mac mini" not in model or not chip:
        raise ValueError(f"expected an M6 Mac mini, detected {model}")
    return system, chip.group()


def video_digest(video):
    size = command("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                   "-of", "csv=p=0:s=x", video)
    if size.strip() != "1920x1080":
        raise ValueError("--video must have a 1920x1080 video stream")
    return digest(video)


def decode_command(system, video, device, realtime=False):
    # Require hardware frames all the way to the null muxer. A software fallback
    # cannot satisfy +PIX_FMT (no automatic pixel-format conversion).
    if system == "linux":
        hw = ["-hwaccel", "vaapi", "-hwaccel_device", device]
        pixel = "vaapi"
    else:
        hw = ["-hwaccel", "videotoolbox"]
        pixel = "videotoolbox_vld"
    pace = ["-re"] if realtime else []
    limit = ["-t", "60"] if realtime else ["-frames:v", str(FRAMES)]
    return ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-progress", "pipe:1", "-nostats",
            *hw, "-hwaccel_output_format", pixel, "-stream_loop", "-1", *pace, "-i", video,
            "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "+" + pixel, *limit, "-f", "null", "-"]


def decode(argv):
    start = time.monotonic()
    progress = command(*argv)
    elapsed = time.monotonic() - start
    if not progress.rstrip().endswith("progress=end") or f"frame={FRAMES}" not in progress.splitlines():
        raise ValueError("ffmpeg did not decode the full frame count")
    return FRAMES / elapsed


def meter_command(text):
    argv = shlex.split(text)
    if not argv or not shutil.which(argv[0]):
        raise ValueError("--watts-cmd requires an executable meter command")
    return argv


def watts(argv):
    # A wall meter is comparable across boots; SoC rail coverage isn't.
    try:
        reading = json.loads(command(*argv, timeout=2))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        # The meter URL or credentials may be present in command errors.
        raise ValueError("wall watts: meter command failed or returned invalid JSON") from None
    if isinstance(reading, dict):  # Shelly Switch.GetStatus
        reading = reading["apower"]
    return positive(reading, "wall watts")


# Each worker keeps its completed-iteration count in its own 8-byte slot of stdout.
BURN = """import math, os, sys, time
slot, done, end = 8 * int(sys.argv[1]), 0, time.monotonic() + 60
while time.monotonic() < end:
    math.factorial(10000)
    done += 1
    os.pwrite(1, done.to_bytes(8, "little"), slot)
"""


def iterations(progress, cores):
    data = os.pread(progress.fileno(), 8 * cores, 0)
    return sum(int.from_bytes(data[i:i + 8], "little") for i in range(0, len(data), 8))


def energy_phases(meter, playback, cores):
    burn = [[sys.executable, "-c", BURN, str(worker)] for worker in range(cores)]
    results = {}
    for phase, jobs in (("idle", []), ("decode_1080p", [playback]), ("all_core", burn)):
        print(f"energy: {phase}", file=sys.stderr)
        children = []
        with tempfile.TemporaryFile(mode="w+") as progress:
            try:
                for argv in jobs:
                    children.append(subprocess.Popen(argv, stdout=progress))
                time.sleep(WARMUP)
                # One watt reading per second, integrated over equal windows.
                start = time.monotonic()
                before = iterations(progress, cores) if phase == "all_core" else 0
                samples = []
                for second in range(1, ENERGY_SECONDS + 1):
                    samples.append(watts(meter))
                    left = start + second - time.monotonic()
                    if left < 0:
                        raise ValueError(f"{phase}: meter missed the 1 Hz sampling deadline")
                    time.sleep(left)
                    if any(child.poll() is not None for child in children):
                        raise ValueError(f"{phase}: workload stopped before the end of the sample window")
                after = iterations(progress, cores) if phase == "all_core" else 0
            finally:
                for child in children:
                    child.kill()
                    child.wait()
            results[phase] = {"samples_w": samples}
            if phase == "all_core":
                results[phase]["iterations"] = after - before
            if phase == "decode_1080p":
                progress.seek(0)
                times = re.findall(r"^out_time_us=(\d+)", progress.read(), re.MULTILINE)
                if not times or int(times[-1]) < MIN_PLAYBACK_US:
                    raise ValueError("1080p decode did not keep up with real time")
                results[phase]["playback_us"] = int(times[-1])
    return results


def energy(meter, playback, cores):
    # Keep the original eight-category receipt in joules (1 s per sample).
    return {f"{name}_j": sum(phase["samples_w"])
            for name, phase in energy_phases(meter, playback, cores).items()}


def nvme(directory, jobs=FIO_SEQUENTIAL):
    results = {}
    # The sequential write populates the private file. No later job may create it.
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        for name, case in jobs.items():
            op = case["rw"]
            direction = op.removeprefix("rand")  # fio reports randread under jobs[].read
            flags = ["--end_fsync=1"] if direction == "write" else ["--readonly"]
            if op != "write":
                flags.append("--allow_file_create=0")
            options = {**FIO_OPTIONS, **case}
            metric = options.pop("metric")
            raw = command("fio", "--name=mini", "--filename=data", "--output-format=json",
                          *(f"--{key}={value}" for key, value in options.items()), *flags, cwd=scratch)
            job, = json.loads(raw)["jobs"]
            if job["error"] != 0 or job[direction]["io_bytes"] != FIO_OPTIONS["size"]:
                raise ValueError(f"fio: incomplete {op}")
            results[name] = positive(job[direction][metric], f"fio {op} {metric}")
    return results


def llama(system, model):
    backends, device = ({"Vulkan"}, "Vulkan0") if system == "linux" else ({"Metal", "MTL"}, "MTL0")
    raw = command("llama-bench", "-m", model, "-dev", device, "-ngl", "99", "-p", "0",
                  "-n", "128", "-r", "5", "-o", "json")
    row, = json.loads(raw)
    samples = row["samples_ts"]
    if (row["devices"] != device or not backends.intersection(row["backends"].split(",")) or row["n_gpu_layers"] != 99
            or row["n_prompt"] != 0 or row["n_gen"] != 128 or not isinstance(samples, list) or len(samples) != 5
            or "llvmpipe" in row["gpu_info"].lower()):
        raise ValueError(f"llama-bench: expected GPU tg128 on {device}")
    for sample in samples:
        positive(sample, "llama-bench sample")
    return positive(row["avg_ts"], "llama-bench avg_ts"), row["build_commit"]


def field(output, pattern, name):
    match = re.search(pattern, output, re.MULTILINE)
    if not match:
        raise ValueError(f"missing {name} result")
    return positive(float(match[1]), name)


def memory_and_cpu(cores):
    stream = command("stream")
    if "Solution Validates" not in stream:
        raise ValueError("STREAM validation failed")
    triad = field(stream, r"^\s*Triad:\s+(\S+)", "STREAM Triad")
    core = command("coremark")
    if "Correct operation validated" not in core or "ERROR!" in core:
        raise ValueError("CoreMark validation failed")
    iterations = field(core, r"^Iterations/Sec\s*:\s*(\S+)", "CoreMark")
    archive = command(shutil.which("7zz") or "7z", "b", f"-mmt={cores}")
    mips = field(archive, r"^Tot:.*\s(\d+)\s*$", "7-Zip Tot")
    return {"triad_mb_s": triad, "coremark_iterations_s": iterations, "7zip_mips": mips}


# BrowserBench version, start control and final score, not an individual subtest.
BROWSER_TESTS = {
    "speedometer": ("Speedometer3.1", "#home .start-tests-button", "#summary #result-number"),
    "jetstream": ("JetStream2.2", "#status .button", "#result-summary.done .score"),
    "motionmark": ("MotionMark1.3.1", "#start-button:enabled", "#results .score"),
}


def webdriver(method, path, data=None):
    conn = http.client.HTTPConnection("127.0.0.1", 9515, timeout=180)
    try:
        conn.request(method, path, None if data is None else json.dumps(data), {"Content-Type": "application/json"})
        response = conn.getresponse()
        value = json.load(response)["value"]
        if response.status != 200:
            raise ValueError(f"ChromeDriver: {value['message']}")
        return value
    finally:
        conn.close()


def wait_for(session, selector, *, click=False):
    script = "const el = document.querySelector(arguments[0]);"
    script += "if (!el) return false; el.click(); return true;" if click else "return el?.textContent.trim();"
    deadline = time.monotonic() + (120 if click else 1800)
    while time.monotonic() < deadline:
        result = webdriver("POST", session + "/execute/sync", {"script": script, "args": [selector]})
        if result:
            return result
        time.sleep(2)
    raise ValueError(f"ChromeDriver: timed out waiting for {selector}")


def browser():
    caps = {"browserName": "chrome"}
    opened = webdriver("POST", "/session", {"capabilities": {"alwaysMatch": caps}})
    session = "/session/" + opened["sessionId"]
    scores = {}
    try:
        webdriver("POST", session + "/window/fullscreen", {})
        settings = {"chrome_major": int(opened["capabilities"]["browserVersion"].split(".")[0])}
        for name, (version, start, score) in BROWSER_TESTS.items():
            print(version, file=sys.stderr)
            webdriver("POST", session + "/url", {"url": f"https://browserbench.org/{version}/"})
            wait_for(session, start, click=True)
            text = wait_for(session, score)
            if name == "motionmark":
                text, hz = text.split(" @ ")
                settings["motionmark_hz"] = int(hz.removesuffix("fps"))
                settings["viewport"] = webdriver("POST", session + "/execute/sync", {
                    "script": "return [innerWidth, innerHeight, devicePixelRatio];", "args": [],
                })
            scores[name] = positive(float(text), name)
        return scores, settings
    finally:
        webdriver("DELETE", session)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def measure(args):
    system, chip = target()
    if os.environ.get("COREGLASS_AIR_GAPPED", "").strip().lower() in ("1", "true", "yes", "on"):
        raise ValueError("BrowserBench requires network access; COREGLASS_AIR_GAPPED is set")
    cores = positive(os.cpu_count(), "CPU count")
    meter = meter_command(args.watts_cmd)
    for tool in ("ffmpeg", "ffprobe", "fio", "llama-bench", "stream", "coremark", "7zz" if shutil.which("7zz") else "7z"):
        if not shutil.which(tool):
            raise ValueError(f"not on PATH: {tool}")
    if not webdriver("GET", "/status")["ready"]:
        raise ValueError("ChromeDriver is not ready")
    if shutil.disk_usage(args.nvme_dir).free < FIO_OPTIONS["size"]:
        raise ValueError("fio needs at least 2 GiB free on the NVMe volume")
    inputs = {"chip": chip, "cores": cores, "video_sha256": video_digest(args.video), "model_sha256": digest(args.model)}
    started = datetime.datetime.now(datetime.UTC).isoformat()
    metrics = energy(meter, decode_command(system, args.video, args.vaapi_device, realtime=True), cores)
    print("decode, fio, llama-bench, STREAM, CoreMark, 7-Zip", file=sys.stderr)
    metrics["decode_fps"] = decode(decode_command(system, args.video, args.vaapi_device))
    metrics.update(nvme(args.nvme_dir))
    metrics["tg128_tokens_s"], inputs["llama_commit"] = llama(system, args.model)
    metrics.update(memory_and_cpu(cores))
    scores, settings = browser()
    metrics.update(scores)
    inputs.update(settings)
    run = {"schema": RUN_SCHEMA, "prov": "measured", "os": system, "started_utc": started,
           "os_version": platform.release() if system == "linux" else platform.mac_ver()[0],
           "inputs": inputs, "metrics": metrics}
    validate(run, system)
    return run


def validate(run, system):
    if not isinstance(run, dict) or run.get("schema") != RUN_SCHEMA or run.get("prov") != "measured" or run.get("os") != system:
        raise ValueError(f"expected a measured {system} {RUN_SCHEMA} receipt")
    inputs = run["inputs"]
    if inputs["chip"] not in ("M6", "M6 Pro"):
        raise ValueError("expected M6 mini inputs")
    for key in ("video_sha256", "model_sha256"):
        if not re.fullmatch("[a-f0-9]{64}", inputs[key]):
            raise ValueError(f"invalid {key}")
    if not re.fullmatch("[a-f0-9]{7,40}", inputs["llama_commit"]):
        raise ValueError("missing llama.cpp build commit")
    for key in ("cores", "chrome_major", "motionmark_hz"):
        positive(inputs[key], key)
    width, height, scale = inputs["viewport"]
    for value in (width, height, scale):
        positive(value, "viewport")
    for names in CATEGORIES.values():
        for name in names:
            positive(run["metrics"][name], f"{system}.{name}")


def compare(linux, macos):
    validate(linux, "linux")
    validate(macos, "macos")
    for key in linux["inputs"].keys() | macos["inputs"].keys():
        if linux["inputs"][key] != macos["inputs"][key]:
            raise ValueError(f"cannot compare: {key} differs between boots")
    percentages = {}
    details = {}
    for category, names in CATEGORIES.items():
        # Equal weight per subtest. Never average measurements in unlike units.
        for name in names:
            a, b = linux["metrics"][name], macos["metrics"][name]
            ratio = b / a if category == "energy" else a / b
            details[name] = positive(100 * ratio, name)
        percentages[category] = round(statistics.geometric_mean(details[n] for n in names), 2)
    return {"schema": "coreglass/m6-mini-comparison/v1", "prov": "measured",
            "basis": "macOS = 100; higher is better; energy inverted",
            "percentages": percentages, "metric_percentages": details, "linux": linux, "macos": macos}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True, dest="mode")
    run = modes.add_parser("run", help="measure all eight categories on the current boot")
    run.add_argument("--video", type=Path, required=True, help="local 1920x1080 video, identical on both boots")
    run.add_argument("--model", type=Path, required=True, help="local single-file GGUF, identical on both boots")
    run.add_argument("--nvme-dir", type=Path, required=True, help="existing scratch directory on the internal NVMe")
    run.add_argument("--watts-cmd", required=True, help="meter command printing watts or Shelly apower JSON (no shell)")
    run.add_argument("--vaapi-device", default="/dev/dri/renderD128", help="Linux VA-API render node")
    pair = modes.add_parser("compare", help="compare two run receipts, on any machine")
    pair.add_argument("--linux", type=Path, required=True, help="Linux run JSON")
    pair.add_argument("--macos", type=Path, required=True, help="macOS run JSON")
    for mode in (run, pair):
        mode.add_argument("-o", "--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args()
    try:
        if args.mode == "run":
            result = measure(args)
        else:
            result = compare(json.loads(args.linux.read_text()), json.loads(args.macos.read_text()))
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(text)
        else:
            sys.stdout.write(text)
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError,
            http.client.HTTPException, subprocess.TimeoutExpired) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
