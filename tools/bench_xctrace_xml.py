#!/usr/bin/env python3
"""Matched ABBA benchmark for Apple Instruments `xctrace` XML ingestion (`metal_counters.parse_xctrace`).

Compares a baseline revision (via `--baseline <worktree-or-metal_counters.py>`) against the current
working tree on realistic `xcrun xctrace export` XML files modeled on the checked-in fixture
`tests/fixtures/xray/metal-counters-xctrace.xml`.

Each ABBA block runs baseline, candidate, candidate, baseline on the same file, records both
CPU (`process_time_ns`) and wall (`perf_counter_ns`) timings, and asserts byte-for-byte identical
ordered JSON output on every single leg.
"""

import argparse
import importlib.util
import json
import statistics
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns, process_time_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coreglass import metal_counters as candidate_mod

# Realistic Performance Limiters mix: 18 tracked Metal counters + 7 non-tracked graphics counters.
COUNTERS_MIX = (
    ("Neural Accelerator Utilization", 80),
    ("Neural Accelerator Limiter", 81),
    ("Kernel Occupancy", 3),
    ("Total Occupancy", 4),
    ("Occupancy Manager Target", 5),
    ("Register Pressure Influence", 9),
    ("L1 Cache Pressure Influence", 10),
    ("Memory Request Stalls Influence", 11),
    ("L1 Cache Limiter", 12),
    ("L1 Cache Utilization", 13),
    ("Last Level Cache Limiter", 14),
    ("Last Level Cache Utilization", 15),
    ("F16 Limiter", 16),
    ("F16 Utilization", 17),
    ("F32 Limiter", 18),
    ("F32 Utilization", 19),
    ("Instruction Throughput Limiter", 20),
    ("Instruction Throughput Utilization", 21),
    ("Vertex Shader Launch Limiter", 61),
    ("Fragment Shader Launch Limiter", 62),
    ("Tessellation Limiter", 63),
    ("Rasterizer Utilization", 64),
    ("Depth Test Limiter", 65),
    ("Color Write Limiter", 66),
    ("Geometry Processing Limiter", 67),
)


def load_baseline(path: Path):
    target = path / "coreglass" / "metal_counters.py" if path.is_dir() else path
    if not target.is_file():
        raise SystemExit(f"baseline module not found: {target}")
    spec = importlib.util.spec_from_file_location("_baseline_metal_counters", target)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def build_xctrace_xml(path: Path, *, ticks: int, n_windows: int, mode: str) -> int:
    """Write a realistic xctrace export modeled on tests/fixtures/xray/metal-counters-xctrace.xml."""
    w_node = [
        '<node xpath=\'//trace-toc[1]/run[1]/data[1]/table[90]\'>'
        '<schema name="metal-gpu-intervals">'
        '<col><mnemonic>start</mnemonic><name>Start</name><engineering-type>start-time</engineering-type></col>'
        '<col><mnemonic>duration</mnemonic><name>Duration</name><engineering-type>duration</engineering-type></col>'
        '<col><mnemonic>channel-name</mnemonic><name>Channel</name><engineering-type>gpu-channel-name</engineering-type></col>'
        '</schema>\n',
        '<row><start-time id="w0" fmt="00:00.001.000">1000000</start-time>'
        '<duration id="wd0" fmt="1.50 ms">1500000</duration>'
        '<gpu-channel-name id="ch_c" fmt="Compute">Compute</gpu-channel-name></row>\n',
        '<row><start-time id="w1" fmt="00:00.003.000">3000000</start-time>'
        '<duration ref="wd0"/>'
        '<gpu-channel-name id="ch_f" fmt="Fragment">Fragment</gpu-channel-name></row>\n',
    ]
    for i in range(2, n_windows):
        st = 1000000 + i * 2000000
        ch = "ch_c" if (i % 3 != 2) else "ch_f"
        w_node.append(
            f'<row><start-time id="w{i}" fmt="{st}">{st}</start-time>'
            f'<duration ref="wd0"/><gpu-channel-name ref="{ch}"/></row>\n'
        )
    w_node.append("</node>\n")

    c_node = [
        '<node xpath=\'//trace-toc[1]/run[1]/data[1]/table[96]\'>'
        '<schema name="metal-gpu-counter-intervals" documentation="Denotes GPU Counter value intervals">'
        '<col><mnemonic>start</mnemonic><name>Start</name><engineering-type>start-time</engineering-type></col>'
        '<col><mnemonic>duration</mnemonic><name>Duration</name><engineering-type>duration</engineering-type></col>'
        '<col><mnemonic>counter-id</mnemonic><name>Counter ID</name><engineering-type>uint32</engineering-type></col>'
        '<col><mnemonic>name</mnemonic><name>Counter Name</name><engineering-type>gpu-counter-name</engineering-type></col>'
        '<col><mnemonic>label</mnemonic><name>Label</name><engineering-type>formatted-label</engineering-type></col>'
        '<col><mnemonic>value</mnemonic><name>Value</name><engineering-type>fixed-decimal</engineering-type></col>'
        '<col><mnemonic>percent-value</mnemonic><name>Percent Value</name><engineering-type>percent</engineering-type></col>'
        '<col><mnemonic>color</mnemonic><name>Color</name><engineering-type>uint32</engineering-type></col>'
        '<col><mnemonic>gpu</mnemonic><name>GPU</name><engineering-type>metal-device-name</engineering-type></col>'
        '</schema>\n'
    ]
    val_ids = {}
    for t in range(ticks):
        st = 1000000 + t * 500000
        for ci, (cname, cid) in enumerate(COUNTERS_MIX):
            val = (t * 7 + ci * 13) % 100
            if t == 0 and ci == 0:
                s_el = f'<start-time id="ts0" fmt="{st}">{st}</start-time>'
                d_el = '<duration id="cd0" fmt="500.00 µs">500000</duration>'
                gpu_el = '<metal-device-name id="gpu0" fmt="Apple M5">Apple M5</metal-device-name>'
                col_el = '<uint32 id="col0" fmt="0">0</uint32>'
            elif ci == 0:
                s_el = f'<start-time id="ts{t}" fmt="{st}">{st}</start-time>'
                d_el = '<duration ref="cd0"/>'
                gpu_el = '<metal-device-name ref="gpu0"/>'
                col_el = '<uint32 ref="col0"/>'
            else:
                s_el = f'<start-time ref="ts{t}"/>'
                d_el = '<duration ref="cd0"/>'
                gpu_el = '<metal-device-name ref="gpu0"/>'
                col_el = '<uint32 ref="col0"/>'
            if t == 0:
                cid_el = f'<uint32 id="cid{ci}" fmt="{cid}">{cid}</uint32>'
                nm_el = f'<gpu-counter-name id="nm{ci}" fmt="{cname}">1.{cname}</gpu-counter-name>'
                lbl_el = (
                    f'<formatted-label id="lbl{ci}" fmt="{cname}">'
                    f'<gpu-counter-name ref="nm{ci}"/><string id="pct{ci}" fmt="%">%</string></formatted-label>'
                )
            else:
                cid_el = f'<uint32 ref="cid{ci}"/>'
                nm_el = f'<gpu-counter-name ref="nm{ci}"/>'
                lbl_el = f'<formatted-label ref="lbl{ci}"/>'
            if t % 29 == 0 and ci == 5:
                val_el = "<sentinel/>"
            elif val not in val_ids:
                vid = f"v{val}"
                val_ids[val] = vid
                val_el = f'<fixed-decimal id="{vid}" fmt="{val}">{val}</fixed-decimal>'
            else:
                val_el = f'<fixed-decimal ref="{val_ids[val]}"/>'
            c_node.append(f"<row>{s_el}{d_el}{cid_el}{nm_el}{lbl_el}{val_el}<sentinel/>{col_el}{gpu_el}</row>\n")
    c_node.append("</node>\n")

    if mode == "standard":
        nodes = w_node + c_node
    elif mode == "reversed":
        nodes = c_node + w_node
    elif mode == "no-windows":
        nodes = c_node
    elif mode == "pretty-multiline":
        nodes = [s.replace("<row>", "<row>\n  ").replace("</row>", "\n</row>") for s in (w_node + c_node)]
    else:
        raise ValueError(f"unknown mode: {mode}")

    text = '<?xml version="1.0"?>\n<trace-query-result>\n' + "".join(nodes) + "</trace-query-result>\n"
    path.write_text(text, encoding="utf-8")
    return ticks * len(COUNTERS_MIX)


def run_abba(label: str, xml_path: Path, baseline_fn, candidate_fn, blocks: int):
    expected = json.dumps(baseline_fn(xml_path))
    if json.dumps(candidate_fn(xml_path)) != expected:
        raise SystemExit(f"{label}: warm-up parity failed")

    cpu_samples = {"A": [], "B": []}
    wall_samples = {"A": [], "B": []}
    cpu_ratios = []
    wall_ratios = []
    arms = (("A", baseline_fn), ("B", candidate_fn))

    for block in range(1, blocks + 1):
        block_cpu = {"A": 0, "B": 0}
        block_wall = {"A": 0, "B": 0}
        for arm, fn in (*arms, *reversed(arms)):
            c0 = process_time_ns()
            w0 = perf_counter_ns()
            res = fn(xml_path)
            w1 = perf_counter_ns()
            c1 = process_time_ns()
            if json.dumps(res) != expected:
                raise SystemExit(f"{label} block {block} arm {arm}: parity failed")
            dc = c1 - c0
            dw = w1 - w0
            cpu_samples[arm].append(dc)
            wall_samples[arm].append(dw)
            block_cpu[arm] += dc
            block_wall[arm] += dw
        cpu_ratios.append(block_cpu["A"] / block_cpu["B"])
        wall_ratios.append(block_wall["A"] / block_wall["B"])

    return {
        "label": label,
        "bytes": xml_path.stat().st_size,
        "cpu_a_ms": statistics.median(cpu_samples["A"]) / 1e6,
        "cpu_b_ms": statistics.median(cpu_samples["B"]) / 1e6,
        "cpu_speedup": statistics.median(cpu_ratios),
        "cpu_ratios": cpu_ratios,
        "wall_a_ms": statistics.median(wall_samples["A"]) / 1e6,
        "wall_b_ms": statistics.median(wall_samples["B"]) / 1e6,
        "wall_speedup": statistics.median(wall_ratios),
        "wall_ratios": wall_ratios,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True,
                        help="Path to baseline repo/worktree or baseline coreglass/metal_counters.py")
    parser.add_argument("--ticks", type=int, default=2000,
                        help="Counter timestamps per synthetic trace (25 rows/tick; default 2000 = 50,000 rows)")
    parser.add_argument("--windows", type=int, default=500,
                        help="GPU interval rows in metal-gpu-intervals (default 500)")
    parser.add_argument("--blocks", type=int, default=5,
                        help="Matched ABBA blocks per case (default 5 = 10 timed runs per arm)")
    parser.add_argument("--modes", nargs="+",
                        default=["standard", "reversed", "no-windows", "pretty-multiline"],
                        choices=["standard", "reversed", "no-windows", "pretty-multiline"])
    parser.add_argument("--file", type=Path, default=None,
                        help="Optional real xctrace XML export to benchmark instead of synthetic cases")
    parser.add_argument("--null-check", action="store_true",
                        help="Also run baseline-vs-baseline A/A sanity check on standard mode")
    args = parser.parse_args()

    baseline_mod = load_baseline(args.baseline)

    print(f"Python {sys.version.split()[0]}, {args.blocks} ABBA blocks/case ({args.blocks * 2} samples/arm)")
    print(f"| Case | Size | CPU A -> B (ms) | CPU speedup | Wall A -> B (ms) | Wall speedup |")
    print(f"|---|---:|---:|---:|---:|---:|")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if args.file is not None:
            r = run_abba(args.file.name, args.file, baseline_mod.parse_xctrace, candidate_mod.parse_xctrace, args.blocks)
            print(f"| {r['label']} | {r['bytes'] / 1e6:.2f} MB | {r['cpu_a_ms']:.1f} -> {r['cpu_b_ms']:.1f} | "
                  f"{r['cpu_speedup']:.2f}x | {r['wall_a_ms']:.1f} -> {r['wall_b_ms']:.1f} | {r['wall_speedup']:.2f}x |")
            print(f"  CPU block ratios:  {[round(x, 2) for x in r['cpu_ratios']]}")
            print(f"  Wall block ratios: {[round(x, 2) for x in r['wall_ratios']]}")
            return

        if args.null_check:
            null_xml = tmp / "null.xml"
            build_xctrace_xml(null_xml, ticks=min(args.ticks, 800), n_windows=min(args.windows, 200), mode="standard")
            r = run_abba("A-vs-A null check", null_xml, baseline_mod.parse_xctrace, baseline_mod.parse_xctrace, 3)
            print(f"| {r['label']} | {r['bytes'] / 1e6:.2f} MB | {r['cpu_a_ms']:.1f} -> {r['cpu_b_ms']:.1f} | "
                  f"{r['cpu_speedup']:.2f}x | {r['wall_a_ms']:.1f} -> {r['wall_b_ms']:.1f} | {r['wall_speedup']:.2f}x |")

        details = []
        for mode in args.modes:
            xml_path = tmp / f"trace_{mode}.xml"
            rows = build_xctrace_xml(xml_path, ticks=args.ticks, n_windows=args.windows, mode=mode)
            r = run_abba(f"{mode} ({rows:,} rows)", xml_path,
                         baseline_mod.parse_xctrace, candidate_mod.parse_xctrace, args.blocks)
            details.append(r)
            print(f"| {r['label']} | {r['bytes'] / 1e6:.2f} MB | {r['cpu_a_ms']:.1f} -> {r['cpu_b_ms']:.1f} | "
                  f"{r['cpu_speedup']:.2f}x | {r['wall_a_ms']:.1f} -> {r['wall_b_ms']:.1f} | {r['wall_speedup']:.2f}x |")

        print()
        for r in details:
            print(f"{r['label']}:")
            print(f"  CPU block ratios:  {[round(x, 2) for x in r['cpu_ratios']]}")
            print(f"  Wall block ratios: {[round(x, 2) for x in r['wall_ratios']]}")


if __name__ == "__main__":
    main()
