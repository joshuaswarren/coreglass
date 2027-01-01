r"""G42: measure wall power on both boots of the same M6 mini, then gate efficiency.

Use a quiet, dedicated mini. Plug only the mini into the meter. Keep peripherals,
display, cooling and power settings fixed. Assign the mini/meter pair one random
ID (python3 -c 'import uuid; print(uuid.uuid4().hex)') and reuse it on both boots.
For a shared target follow AGENTS.md and run the capture under --gpu-step.

    mkdir -p captures
    python3 -m tools.ci.m6_energy run --rig-id "$RIG_ID" --video clip.mp4 \
        --watts-cmd 'read-wall-watts' -o "captures/energy-$(uname -s).json"
    python3 -m tools.ci.m6_energy compare --linux captures/energy-Linux.json \
        --macos captures/energy-Darwin.json -o captures/energy.json

The meter command must print watts or Shelly apower JSON within one second.
All-core is scored in joules per completed iteration, so throttling cannot win.
The receipt records load1 before the capture; check that the machine was quiet.
Comparison exits 0 on pass, 1 on a miss (with receipt), 2 on invalid input.
"""

import argparse
import datetime
import json
import os
import platform
import re
import statistics
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import m6_mini_bench as bench

RUN_SCHEMA = "coreglass/m6-mini-energy-run/v1"
TARGET_PCT = Fraction("143.6")
PHASES = tuple(name.removesuffix("_j") for name in bench.CATEGORIES["energy"])
DECODER = {"linux": "vaapi", "macos": "videotoolbox"}
WINDOW = {"warmup_s": bench.WARMUP, "seconds": bench.ENERGY_SECONDS, "sample_hz": 1}


def totals(name, phase):
    samples = phase["samples_w"]
    if not isinstance(samples, list) or len(samples) != bench.ENERGY_SECONDS:
        raise ValueError(f"{name}: expected {bench.ENERGY_SECONDS} wall readings at 1 Hz")
    if name == "decode_1080p" and (type(phase["playback_us"]) is not int or phase["playback_us"] < bench.MIN_PLAYBACK_US):
        raise ValueError("1080p decode did not keep up with real time")
    # Sum decimal meter readings exactly. At 1 Hz each watt contributes one joule.
    joules = sum(Fraction(str(bench.positive(w, name))) for w in samples)
    summary = {"joules": float(joules), "mean_w": float(joules / len(samples))}
    if name != "all_core":
        return joules, summary
    # Equal windows don't mean equal work here: charge the energy to the work done.
    count = phase["iterations"]
    if type(count) is not int or count < 1:
        raise ValueError("all_core: expected a positive count of completed iterations")
    return joules / count, summary | {"joules_per_iteration": float(joules / count)}


def check_inputs(inputs):
    if inputs["chip"] not in ("M6", "M6 Pro") or type(inputs["cores"]) is not int or inputs["cores"] < 1:
        raise ValueError("expected M6 mini and logical CPU count")
    if not re.fullmatch(r"[a-f0-9]{32}", inputs["rig_id"]):
        raise ValueError("expected a random 32-character lowercase hex ID for the mini/meter pair")
    if not re.fullmatch(r"[a-f0-9]{64}", inputs["video_sha256"]) or inputs["window"] != WINDOW:
        raise ValueError("expected clip digest and G42 measurement window")
    for key in ("python_version", "ffmpeg_version"):
        if not re.fullmatch(r"\S+", inputs[key]):
            raise ValueError(f"missing {key}")


def measure(args):
    system, chip = bench.target()
    meter = bench.meter_command(args.watts_cmd)
    version = bench.command("ffmpeg", "-version").split()
    if version[:2] != ["ffmpeg", "version"]:
        raise ValueError("expected ffmpeg on PATH")
    inputs = {"chip": chip, "cores": os.cpu_count(), "rig_id": args.rig_id,
              "video_sha256": bench.video_digest(args.video), "window": WINDOW.copy(),
              "ffmpeg_version": version[2], "python_version": platform.python_version()}
    check_inputs(inputs)
    playback = bench.decode_command(system, args.video, args.vaapi_device, realtime=True)
    started = datetime.datetime.now(datetime.UTC).isoformat()
    load1 = os.getloadavg()[0]
    phases = bench.energy_phases(meter, playback, inputs["cores"])
    for name in PHASES:
        phases[name].update(totals(name, phases[name])[1])
    return {"schema": RUN_SCHEMA, "prov": "measured", "os": system, "started_utc": started,
            "os_version": platform.release() if system == "linux" else platform.mac_ver()[0],
            "decoder": DECODER[system], "load1": load1, "inputs": inputs, "phases": phases}


def validate(run, system):
    if (not isinstance(run, dict) or run.get("schema") != RUN_SCHEMA or run.get("prov") != "measured"
            or run.get("os") != system or run.get("decoder") != DECODER[system]):
        raise ValueError(f"expected a measured {system} {RUN_SCHEMA} receipt using {DECODER[system]}")
    if not isinstance(run.get("os_version"), str) or not run["os_version"].strip():
        raise ValueError(f"{system}: missing OS version")
    started = datetime.datetime.fromisoformat(run["started_utc"])
    if started.utcoffset() != datetime.timedelta(0):
        raise ValueError(f"{system}: expected UTC start time")
    if type(run["load1"]) not in (int, float) or not 0 <= run["load1"] < float("inf"):
        raise ValueError(f"{system}: expected load1 before the capture")
    check_inputs(run["inputs"])
    costs = {}
    for name in PHASES:
        phase = run["phases"][name]
        costs[name], summary = totals(name, phase)
        for key, value in summary.items():
            if bench.positive(phase[key], key) != value:
                raise ValueError(f"{system}.{name}.{key} disagrees with the meter readings")
    return costs


def compare(linux, macos):
    a, b = validate(linux, "linux"), validate(macos, "macos")
    if linux["inputs"] != macos["inputs"]:
        raise ValueError("cannot compare: rig, hardware, clip, tools or sampling window differ between boots")
    percentages, passed = {}, {}
    for name in PHASES:
        # Lower energy wins. A good phase cannot hide a miss in another.
        score = 100 * b[name] / a[name]
        passed[name] = score >= TARGET_PCT
        percentages[name] = bench.positive(float(score), name)
    return {"schema": "coreglass/m6-mini-energy-comparison/v1", "prov": "measured",
            "basis": "100 * macOS wall joules / Linux wall joules (all_core: joules per iteration); higher favors Linux",
            "target_pct": float(TARGET_PCT), "percentages": percentages,
            "energy_pct": round(statistics.geometric_mean(percentages.values()), 2),
            "passed": passed, "ok": all(passed.values()), "linux": linux, "macos": macos}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(required=True, dest="mode")
    run = modes.add_parser("run", help="measure this boot on the M6 mini")
    run.add_argument("--rig-id", required=True, help="random 32-digit hex ID shared by both boots of one mini and meter")
    run.add_argument("--video", type=Path, required=True, help="same local 1920x1080 clip on both boots")
    run.add_argument("--watts-cmd", required=True, help="meter command printing watts or Shelly apower JSON (no shell)")
    run.add_argument("--vaapi-device", default="/dev/dri/renderD128", help="Linux VA-API render node")
    pair = modes.add_parser("compare", help="require at least 143.6%% efficiency in every phase")
    pair.add_argument("--linux", type=Path, required=True, help="Linux energy JSON")
    pair.add_argument("--macos", type=Path, required=True, help="macOS energy JSON")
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
        return 0 if result.get("ok", True) else 1
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
