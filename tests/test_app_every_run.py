"""Every command of the CLI runs from the app and from a shell, with each of its options, and both end alike: the exit code,
the text, the reason and every file that was written.

tests/test_gui_parity.py proves that each option is in a form and is parsed. A command can still end wrong: `hawkeye check`
printed FAIL and ended with 0. So here they run, and a command or an option without a run fails the last test. There is no
list of exceptions.

No test needs Chrome, a GPU, a target or the network. A script draws the PNG files and writes down what it was asked for.
HOME is an empty folder: `ledger` ends there before it writes to docs/, and `install` writes there.
"""
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import test_app_budget as tab
import test_app_cli_runs as tcr
import test_dead_scan as tds
import test_forge_profile as tfp
import test_gate as tg
import test_guard_endings as tge
import test_gui_parity as gui
import test_hawkeye as thk
import test_kernel_attest as tka
import test_kv_cert_probe as tkc
import test_kvqsa_probe as tkq
import test_litertlm as tlm
import test_metal_nax as tmn
import test_mtp_audit_remote as tmr
import test_optimizer_facts as tof
import test_prefix_cache_probe as tpc
import test_race_timing_tools as trt
import test_tco_diff as ttd
import test_train_health as tth
import test_verify_ptx as tvp
import test_vulkan_decode as tvd
from receipt import test_bench_receipt as tbr
from receipt.test_export_receipts import trace
from test_app_xray_cost import KEY
from test_xray import mlx_profile, ndjson

from coreglass import __main__ as cli
from coreglass import app as appmod
from coreglass import app_tools, build, kernel_attest, xray
from coreglass.__main__ import build_parser

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
HOST = "no-such-host.invalid"
WINS = trt.series(100.0, 20.0, 0.5, load="kernel")
DIGESTS = {"reference": ["a", "a"], "jitter": ["a"] * 30, "control_reference": "a", "control": ["a"] * 29 + ["b"]}
COST = {"--device": ["apple_m2"], "--tco-ref": ["h100_sxm"], "--amortization-hours": "1000", "--usd-per-kwh": "0.3"}
PTXAS = ("ptxas info    : Compiling entry function 'gemm' for 'sm_89'\nptxas info    : Function properties for gemm\n"
         "ptxas info    : Used 168 registers, 0 bytes smem\nptxas info    : 24 bytes stack frame, 8 bytes spill stores, 12 bytes spill loads\n")
EVICT = """createpolicy.fractional.L2::evict_first.b64 %rd1, 1.0;
ld.global.L2::cache_hint.u32 %r1, [%rd4], %rd1;
ld.global.u32 %r3, [%rd6];
"""
# It draws nothing. The "PNG" tells the window, the scale and which SVG it was asked to draw.
CHROME = """
import hashlib, json, sys, urllib.parse
asked = dict(a[2:].partition('=')[::2] for a in sys.argv[1:-1])
svg = open(urllib.parse.unquote(sys.argv[-1].removeprefix('file://')), 'rb').read()
json.dump({'window': asked['window-size'], 'scale': asked['force-device-scale-factor'], 'svg': hashlib.sha256(svg).hexdigest()},
          open(asked['screenshot'], 'w'))
"""


def capture(rate):
    """A capture of one LLM run, with the manifest of its steps."""
    meta = {"meta": {"host": "mac", "kernel": "k", "hz": 1, "rails": ["Heatpipe Power", "Total System Power"], "temps": [], "irq": ["gpu_fw"],
                     "engines": ["gpu"], "clusters": [{"name": "policy0", "label": "E", "cpus": [0], "max_khz": 2424000},
                                                      {"name": "policy4", "label": "P0", "cpus": [1], "max_khz": 3264000}]}}
    samples = [{"t": float(t), "cpu": [0.1, 0.9], "irq": {"gpu_fw": 40.0}, "khz": {"E": 2000000, "P0": 3000000}, "c": {},
                "w": {"Heatpipe Power": 3.0, "Total System Power": 20.0}, "eng": {"gpu": {"busy": 0.9}}, "proc": {"cpu": 0.5, "wait": 0.0}}
               for t in range(50)]
    rows = [meta, *samples, {"tokens": {"label": "LLM", "t": [float(t) for t in range(20, 31)]}}]
    result = {"variant": "LLM", "model": "Qwen3 4-bit", "prompt_tokens": 8, "gen_tokens": 10, "decode_tok_s": rate, "weights_gb": 1.5}
    steps = [{"label": "LLM", "t_start": 10.0, "t_end": 31.0, "result": result}]
    return "".join(json.dumps(row) + "\n" for row in rows), json.dumps({"host": "mac", "seconds": 50, "steps": steps})


def files(folder):
    """The input of all runs. Those of tests/test_app_cli_runs.py are here too."""
    folder.mkdir(parents=True, exist_ok=True)
    docs = {
        "hawkeye.json": thk.receipt(), "slow.json": thk.receipt(optimized_us=790.0), "gate.json": tg.base_case(),
        "kvqsa.json": tkq.telemetry(model=tkq.MODEL, context=32768, measured_kv_bytes=tkq.OPTIMAL),
        "kvcert.json": tkc.telemetry(tkc.layer(0, 100, 5)), "prefix.json": tpc.telemetry(snapshots=[tpc.snapshot()]),
        "bench.json": tbr.receipt(tbr.cell("a", 0.6, 0.8), tbr.cell("b", 0.8, 0.6)), "health.json": {"run": tth.RUN},
        "fleet.json": ttd.receipt(ttd.FLEET), "slower.json": ttd.receipt([{**d, "decode_tok_s": d["decode_tok_s"] / 2} for d in ttd.FLEET]),
        "stages.json": {"unit": "ms", "stages": [{"stage": "moe", "x1": [100.0, 101.0, 99.0], "xn": [140.0, 141.0, 139.0]}]},
        "kernel-roofline.json": json.loads((FIXTURES / "receipts" / "kernel-roofline.json").read_text(encoding="utf-8")),
        "physical.json": json.loads((FIXTURES / "receipts" / "physical-bounds.json").read_text(encoding="utf-8")),
        "vk-decode.json": json.loads((FIXTURES / "receipts" / "vk-decode-xray.json").read_text(encoding="utf-8")),
        "vision-decode.json": json.loads((FIXTURES / "ane" / "vision-decode-m1-vm.json").read_text(encoding="utf-8")),
        "mem.json": json.loads((FIXTURES / "receipts" / "mem-trace.json").read_text(encoding="utf-8")),
        "ranks.json": json.loads((FIXTURES / "receipts" / "rank-trace.json").read_text(encoding="utf-8")),
        "loops.json": {"baseline": {"name": "dense-base", "execution": "asd", "prefill_s": 0.4,
                                    "decode_s_per_token": 0.01, "loop_count": 1},
                       "candidate": {"name": "looped", "execution": "asd", "prefill_s": 0.4,
                                     "decode_s_per_token": 0.006, "loop_count": 4,
                                     "nll_by_loop": {"1": 3.0, "2": 2.5, "3": 2.4, "4": 2.4}},
                       "prompt_tokens": 512},
        "facts.json": tof.CAPTURE, "before-facts.json": tof.EMPTY,
        "ftlc-facts.json": json.loads((FIXTURES / "receipts" / "ftlc-facts.json").read_text(encoding="utf-8")),
        "kernel.json": WINS, "decode.json": trt.series(45.0, -1.0, 0.05), "digests.json": DIGESTS,
        "loads.json": {"better": "lower", "metric": "ms", "loads": [trt.series(100.0, 5.0, 0.5, load=str(i))["loads"][0] for i in range(4)]},
        "spc.json": {"metric": "ms", "values": [10.0, 10.1, 9.9, 10.0, 10.1, 9.9, 10.0, 10.05, 9.95, 14.0]},
        "ref.json": [1.0, 2.0, 3.0], "cand.json": [1.0, 2.0, 3.5], "gen.json": [-1.0, -2.0], "trainer.json": [-1.0, -9.0],
        "forge-a.json": tfp.M2_MAX, "forge-b.json": tfp.M5_MAX, "budget.json": tab.TOKEN_FLIP,
        "seed.json": {"seed_hex": "11" * 32}, "profile.json": tka._PROFILE, "nothing.json": {"kernels": [], "rows": []},
        "signed.json": kernel_attest.attest(tka._PROFILE, bytes.fromhex("11" * 32)),
        "spec.json": {"schema": "coreglass/spec-tau/v1", "prov": "measured", "plain_tokens": 1200, "plain_ms": 6000,
                      "rounds": [{"offered": 4, "accepted": 4, "draft_ms": 3, "verify_ms": 12, "samples": 40}]},

        "crossover.json": {"ane": {"schema": "coreglass/model-roofline/v1",
                                   "profile": {"name": "Apple ANE (neural)", "F": 9e12, "BW": 60e9},
                                   "prefill": {"flops": 1638400000000.0, "bytes": 1200000000.0},
                                   "decode": {"flops": 200000000.0, "bytes": 8000000.0}},
                           "gpu": {"schema": "coreglass/model-roofline/v1",
                                   "profile": {"name": "Apple M5 Max GPU", "F": 65e12, "BW": 560e9},
                                   "prefill": {"flops": 1638400000000.0, "bytes": 1200000000.0},
                                   "decode": {"flops": 200000000.0, "bytes": 1200000.0}},
                           "measured": {"prefill_ms": {"Apple M5 Max GPU": 120.0, "Apple ANE (neural)": 340.0},
                                        "decode_ms": {"Apple M5 Max GPU": 22.0, "Apple ANE (neural)": 9.0}}},
        "mas.json": {"task": {"agents": ["planner", "coder"],
                             "handoffs": [{"from": "planner", "to": "coder", "requires": ["spec", "constraints"]}]},
                     "trace": {"steps": [{"agent": "planner", "output": "plan",
                                          "handoff": {"to": "coder", "context": {"spec": "s"}}},
                                         {"agent": "coder", "output": "code"}],
                               "final": {"agent": "coder", "output": "answer", "ok": False}}},
        "vulkan-decode.json": {"workload": "llama decode, one GPU, steady window", "runs": [
            {"engine": "omarchy-mlx", "decode_tokens": 64, "decode_seconds": 8,
             "trace": {"file": "vulkan-decode.jsonl", "submit_blocks": [10, 15]},
             "bandwidth": {"dram_bytes": 320000000000, "peak_gbps": 200},
             "prefill": {"tokens": 32768, "seconds": 16, "gpu_busy_seconds": 12}},
            {"engine": "TensorFold", "decode_tokens": 64, "decode_seconds": 2,
             "prefill": {"tokens": 32768, "seconds": 8, "gpu_busy_seconds": 7}}]},
    }
    for name, doc in docs.items():
        (folder / name).write_text(json.dumps(doc))
    for name, content in tcr.FILES.items():
        (folder / name).write_bytes(content)
    for name in ("roofline.json", "model-roofline.json", "decode-ab.log"):
        (folder / name).write_bytes((FIXTURES / "receipts" / name).read_bytes())
    (folder / "coopmat.spvasm").write_bytes((FIXTURES / "receipts" / "coopmat.spvasm").read_bytes())
    for name in ("cuda-profile.json", "cuda-ptxas.log", "hk-anatomy.log", "pipeline-stats-llama.log", "metal-analyze.json"):
        (folder / name).write_bytes((FIXTURES / "xray" / name).read_bytes())
    (folder / "gpu.jsonl").write_text(mlx_profile())
    (folder / "markers.jsonl").write_text(ndjson({"t": 1_001_000_000, "p": "prefill_start"}))
    (folder / "memory.json").write_text(json.dumps(
        {"tokens": 32768, "mem_available_kb_baseline": 2048, "pair_peak_footprint_kb": 1024}))
    (folder / "sweep.json").write_bytes((FIXTURES / "fused-pass" / "fusespec-fig3.json").read_bytes())
    tlm.write_bundle(folder / "synthetic.litertlm")
    # A GFXReconstruct JSONL export: the recordings that the decode submits run, with prefill and a
    # later submit outside the window [10, 15] of the manifest.
    blocks = (
        {"header": {"vulkan-version": "1.3.280"}},
        tvd.call(0, "vkBeginCommandBuffer", "VK_SUCCESS", commandBuffer="0x2a"),
        tvd.call(1, "vkCmdDispatch", commandBuffer=42),
        tvd.call(2, "vkCmdPipelineBarrier", commandBuffer=42),
        tvd.call(3, "vkCmdDispatch", commandBuffer=42),
        tvd.call(4, "vkCmdPipelineBarrier2", commandBuffer=42),
        tvd.call(5, "vkEndCommandBuffer", "VK_SUCCESS", commandBuffer=42),
        tvd.call(6, "vkBeginCommandBuffer", "VK_SUCCESS", commandBuffer=7),
        tvd.call(7, "vkCmdDispatchIndirect", commandBuffer=7),
        tvd.call(8, "vkEndCommandBuffer", "VK_SUCCESS", commandBuffer=7),
        tvd.submit(9, [7]),  # prefill, before the decode window
        tvd.submit(10, [42, 7]),
        tvd.submit(11, [42, 7]),
        tvd.call(15, "vkQueueSubmit2KHR", "VK_SUCCESS", submitCount=1,
                 pSubmits=[{"commandBufferInfoCount": 1, "pCommandBufferInfos": [{"commandBuffer": 42}]}]),
        tvd.submit(20, [999]),  # after the decode window
    )
    (folder / "vulkan-decode.jsonl").write_text("\n".join(map(json.dumps, blocks)) + "\n", encoding="utf-8")
    for name, rate in (("run", 10.0), ("again", 12.0)):
        rows, manifest = capture(rate)
        (folder / f"{name}.jsonl").write_text(rows)
        (folder / f"{name}.run.json").write_text(manifest)
    for guard, (_, broken, _) in tge.GUARDS.items():
        name, text = broken if isinstance(broken, tuple) else ("receipt.json", json.dumps(broken))
        (folder / "guards" / guard).mkdir(parents=True, exist_ok=True)
        (folder / "guards" / guard / name).write_text(text)
    trace(folder / "before.json", ("matmul", "norm"))
    trace(folder / "after.json", ("matmul", "norm"), slower=3)
    (folder / "head.gguf").write_bytes(tmr.model())
    (folder / "clean.ptx").write_text(tvp.CLEAN_PTX)
    (folder / "ptxas.log").write_text(PTXAS)
    (folder / "evict.ptx").write_text(EVICT)
    (folder / "k.metal").write_text("kernel void k(device float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = N; }\n")
    (folder / "k.metallib").write_bytes(tmn._metallib([tmn._wrapped_module(b"plain llvm code")]))
    (folder / "texts.txt").write_text("one line\n")
    model = folder / "model"
    model.mkdir(exist_ok=True)
    tds.write_safetensors(model / "model.safetensors", {"lm_head.weight": ("BF16", [3, 2], [1.0, 2.0, 0.0, 0.0, 3.0, 4.0])})
    (model / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 1, "hidden_size": 2}))


EMIT = {"--json": True, "--emit": "out.json"}
SWEEP = {"--proposal": "16", "--curves": True, "--ridge-pct": "10", "--free-pct": "2", **EMIT}
SERVER = "llama-server -m head.gguf -ngl 99 --cpu-moe"
# (command, what is typed into its form, exit code)
RUNS = (
    ("install", {}, 0),
    ("app", {"--port": "PORT", "--no-window": True}, 0),  # it runs already
    # Targets. ssh is a script that says that there is no such host.
    ("hosts", {"names": [HOST]}, 0),
    ("doctor", {"target": HOST, "--json": True}, 1),
    ("probe", {"target": HOST, "--json": True}, 1),
    ("check-specs", {"--json": True}, 0),  # the pack of the checkout
    ("check-specs", {"evidence": "no-evidence.json", "--specs": "no-specs", "--json": True}, 2),
    ("run", {"host": HOST, "--step": ["a=true"], "--gpu-step": ["b=true"], "--probe": True, "--seconds": "1", "--baseline": "0", "--gap": "0",
             "--hz": "5", "--port": "8799", "--headless": True, "--force": True, "--wait": "0", "--record": "rec.jsonl", "--set": ["gpu_lock=x"]}, 1),
    ("live", {"host": "x", "--replay": "run.jsonl", "--speed": "1e9", "--hz": "5", "--seconds": "1", "--port": "8798", "--headless": True}, 0),
    ("live", {"host": HOST, "--record": "rec.jsonl", "--headless": True, "--seconds": "1"}, 1),  # with the reason, and not after 30 s
    ("cgroup", {"root": ".", "--seconds": "0.1", "--hz": "20", "--size": True, "--headroom": "1.5", "--json": True}, 1),
    ("gpu-rpc", {"capture": "run.jsonl"}, 0),
    ("phases", {"capture": "run.jsonl", "--json": True}, 0),
    ("ingest-lab", {"--root": "model", "--out": "lab.json", "--host-profile": "model", "--gemv": "model", "--ane": "model", "--ane-macos-ms": "5",
                    "--ane-label": "encoder", "--ane-host": "m1", "--ane-id": "ane.encoder.m1"}, 1),
    # No display, and no screen image: the loop refuses before it reads the OCR.
    ("action-loop", {"screen": "no-screen.png", "--text": "Apply", "--json": True, "--out": "action.json"}, 2),
    # There is no ledger.toml, so nothing is written to docs/.
    ("ledger run", {"--only": ["x"], "--no-reference": True, "--stack": ["s"], "--late": True}, 1),
    ("ledger run", {"--cells-only": True}, 1),
    ("ledger mark", {"date": "2026-10-06", "chip": "M1", "stack": "s", "reason": "load"}, 1),
    ("ledger add", {"host": "x", "stack": "s", "captures": ["run.jsonl"]}, 1),
    ("ledger render", {}, 1),
    # Images and pages
    ("build", {"bundles": ["reference", "run.jsonl"], "--out": "page", "--png": True, "--scale": "1.5", "--print": True, "--anonymize": True,
               "--demo": True, "--theme": "synthwave"}, 0),
    ("compare", {"specs": ["run.jsonl=A", "again.jsonl=B"], "--out": "side", "--title": "Two", "--png": True, "--anonymize": True,
                 "--theme": "synthwave"}, 0),
    ("export", {"--view": "xray", "--name": "before.json", "--top": "1", "--out": "x.png", "--scale": "3", "--theme": "synthwave"}, 0),
    ("export", {"--view": "diff", "--before": "before.json", "--after": "after.json", "--gate": "5", "--counter-gate": "5", "--top": "3",
                "--out": "d.png"}, 0),
    ("export", {"--view": "run", "--name": "run.jsonl", "--out": "r.svg"}, 0),
    ("export", {"--view": "replay", "--name": "run.jsonl", "--out": "p.png"}, 0),
    ("export", {"--view": "compare", "--names": "run.jsonl,again.jsonl", "--out": "c.png"}, 0),
    ("export", {"--view": "live", "--app": "http://127.0.0.1:1", "--out": "l.png"}, 1),
    # Reject a non-weight path before either the app or shell can make a network request.
    ("tensor-xray", {"repo": "example/model", "file": "config.json", "--revision": "main", "--against": "candidate",
                     "--against-repo": "example/other", "--against-file": "model.gguf", "--tensor": "layer",
                     "--against-tensor": "other", "--sample-values": "32", **EMIT}, 2),
    # Benchmarks and what their numbers prove
    ("abba-stats", {"--trials": "10", "--sigma": "1", "--advantage": "0.5", "--alpha": "0.05", "--json": True, "--out": "out.json"}, 1),
    ("abab", {"--a": "echo {load} 2", "--b": "echo {load} 1", "--load": ["7"], "--pairs": "5", "--warmup": "0", "--metric": "ms", "--timeout": "60",
              "--metric-regex": r" (\d+)", "--better": "lower", **EMIT}, 0),
    ("abab", {"--samples": "loads.json", "--json": True}, 0),
    ("abab", {"--negative-control": True}, 0),
    ("abab", {"--selftest": True}, 0),
    ("abab-stop", {"path": "loads.json", "--json": True, "--max-pairs": "8", **EMIT}, 0),
    ("abab-stop", {"path": "spc.json"}, 2),
    ("spc", {"path": "spc.json", "--baseline": "8", **EMIT}, 1),
    ("spc", {"--negative-control": True}, 0),
    ("race-audit", {"paths": ["loads.json"], "--threshold": "0.5", "--flip-budget": "0.25", **EMIT}, 0),
    ("race-audit", {"--negative-control": True}, 0),
    ("race-diverge", {"isolated": "kernel.json", "decode": "decode.json", "--share": "0.1", **EMIT}, 1),
    ("jitter-race", {"--samples": "digests.json", **EMIT}, 0),
    ("jitter-race", {"--cmd": "echo out 1", "--control": "echo out $COREGLASS_JITTER_SEED", "--runs": "2", "--delay-ns": "10", "--seed": "3",
                     "--output-regex": r"out (\d)", "--timeout": "60", "--json": True}, 1),
    ("stage-repeat", {"path": "stages.json", **EMIT}, 0),
    ("kernel-roofline", {"path": "kernel-roofline.json", "--json": True, **EMIT}, 0),
    ("vk-bottleneck", {"paths": ["hk-anatomy.log"], "--gpu": "m5-max", "--gpu-cores": "40",
                       "--model": "m.gguf", "--context": "1024", "--top": "5", **EMIT}, 1),
    ("physical-bounds", {"path": "physical.json", **EMIT}, 1),
    ("vk-decode-xray", {"inputs": ["vk-decode.json"], "--gpu": "m1-pro", "--bw-gbs": "168.6",
                        "--peak-tflops": "5.2", "--tau-us": "12", "--context": "512",
                        "--active-bytes-gb": "3.79", "--tokens": "64", **EMIT}, 0),
    ("vk-decode-xray", {"--baseline": "omarchy-mlx=decode-ab.log", "--reference": ["omarchy-mlx=decode-ab.log"],
                        "--model": "m.gguf", "--markdown": True}, 0),
    ("mem-cliff", {"path": "mem.json", **EMIT}, 1),
    ("rank-timeline", {"path": "ranks.json", "--svg": "timeline.svg", **EMIT}, 1),
    ("cache-place", {"path": "evict.ptx", **EMIT}, 0),
    # looped-moe
    ("looped-moe", {"path": "loops.json", **EMIT}, 0),
    ("optimizer-facts", {"--facts": "facts.json", "--baseline": "before-facts.json", **EMIT}, 0),
    ("optimizer-facts", {"--facts": "ftlc-facts.json", "--include-runtime": True, **EMIT}, 0),
    ("bench-receipt", {"path": "bench.json", "--json": True}, 0),
    ("ane-vision-decode", {"path": "vision-decode.json", "--budget-ms": "200", "--json": True}, 0),
    ("budget-cdf", {"path": "budget.json", "--budget": ["100"], **EMIT}, 1),
    ("mas-fault", {"path": "mas.json", "--miss": "0.2", **EMIT}, 1),
    ("tco", {"--tok-s": "45", "--device": "apple_m2", "--ref": ["h100_sxm"], "--amortization-hours": "1000", "--usd-per-kwh": "0.3", "--json": True}, 0),
    ("tco-diff", {"baseline": "fleet.json", "candidate": "slower.json", "--fail-on-regression": "5", "--json": True, "--out": "out.json"}, 3),
    ("eval", {"paths": ["model-roofline.json"], "--stream": ["roofline.json"], "--realtime-tok-s": "10", "--bucket-s": "5",
              **COST, "--device": "apple_m2", **EMIT}, 0),
    ("eval", {"--host": HOST, "--prompt-tokens": "8", "--gen-tokens": "8", "--force": True}, 1),
    ("fused-pass report", {"sweeps": ["sweep.json"], **{k: v for k, v in SWEEP.items() if k != "--proposal"}}, 0),
    ("fused-pass model", {"model": "glm.json", "--device": ["b60"], "--tau": "sweep.json", "--drafts": "1-2", "--requests": "1", "--contexts": "1024",
                          **SWEEP}, 0),
    ("fused-pass run", {"--cmd": "false", "--device": "d", "--model": "m", "--out": "cells.json", "--passes": "1", "--baseline": True, "--drafts": "1",
                        "--recurrent-layers": "2", "--timeout": "60", "--requests": "1", "--contexts": "1024", **SWEEP}, 2),
    ("forge-profile", {"profile": "forge-a.json", "candidate": "forge-b.json", "--json": True}, 0),
    ("comm-trace", {"traces": ["tb4=clean.ptx"], "--json": True}, 2),
    # Kernels
    ("verify-ptx", {"path": "clean.ptx", "--ptxas-log": "ptxas.log", **EMIT}, 1),
    ("reg-pressure", {"path": "ptxas.log", **EMIT}, 1),
    ("spec-tau", {"path": "spec.json", **EMIT}, 0),
    ("split-crossover", {"path": "crossover.json", "--json": True}, 0),
    ("split-crossover", {"path": "crossover.json", **EMIT}, 0),
    ("msl-lint", {"path": "k.metal", "--threads": "64", "-D": ["N=2"], **EMIT}, 0),
    ("msl-lint", {"path": "nothing.json"}, 2),
    ("metal-nax", {"path": "k.metallib", **EMIT}, 0),
    ("gate", {"case": "gate.json", "--null-calibration": True, **EMIT}, 0),
    ("locate-error", {"reference": "ref.json", "candidate": "cand.json", "--atol": "0.1", "--rtol": "0.1", "--fail-on-regression": True, **EMIT}, 3),
    ("hawkeye list", {}, 0),
    ("hawkeye validate", {}, 0),
    ("hawkeye show", {"chip": thk.CELL, "strategy": thk.STRAT}, 0),
    ("hawkeye show", {"chip": "no-such-chip", "strategy": thk.STRAT}, 2),
    ("hawkeye check", {"chip": thk.CELL, "strategy": thk.STRAT, "receipt": "hawkeye.json"}, 0),
    ("hawkeye check", {"chip": thk.CELL, "strategy": thk.STRAT, "receipt": "slow.json"}, 1),
    ("hawkeye check", {"chip": thk.CELL, "strategy": thk.STRAT, "receipt": "bench.json"}, 2),
    # Models
    ("inspect-quant", {"path": "m.gguf", **EMIT}, 0),
    ("dead-scan", {"path": "model", "--fail-pct": "5", "--near-rms": "0.001", "--near-fail-pct": "50", **EMIT}, 1),
    ("sharpness", {"model": "model", "texts": "missing.txt", **EMIT}, 2),
    ("train-health", {"path": "health.json", **EMIT}, 0),
    ("parity logprob", {"generator": "gen.json", "trainer": "trainer.json", "--tol-nats": "2", "--json": True}, 1),
    ("kv-cert-probe", {"path": "kvcert.json", **EMIT}, 1),
    ("kvqsa-probe", {"path": "kvqsa.json", **EMIT}, 0),
    ("kvqsa-probe", {"path": "nothing.json"}, 2),
    ("prefix-cache-probe", {"path": "prefix.json", **EMIT}, 0),
    ("mtp-audit", {"path": "head.gguf", "--server-cmd": SERVER, "--block": "40", "--fingerprint": True, **EMIT}, 1),
    ("mtp-audit", {"path": "head.gguf", "--server-cmd": SERVER.replace("--cpu-moe", "--spec-type draft-mtp"), "--json": True}, 0),
    ("mtp-audit", {"path": "m.gguf", "--parent": "head.gguf", "--json": True}, 1),
    ("mtp-audit", {"path": "head.gguf", "--url": "http://127.0.0.1:1/head.gguf", "--samples": "1", "--sample-kib": "1", "--budget-s": "2",
                   "--expect": "0123456789abcdef"}, 2),
    # No Git repo in the copied app fixtures. The causal tests exercise a real repo.
    ("causal-verify", {"base": "BASE", "--head": "HEAD", "--repo": ".", "--test-path": ["tests"],
                       "--cmd": "python -m pytest tests", "--red-contains": "test_regression",
                       "--green-contains": "1 passed", "--red-exit-code": "1", "--timeout": "10", **EMIT}, 2),
    # xray
    ("xray", {"paths": ["cuda-profile.json"], "--term": True}, 0),
    ("xray", {"paths": ["synthetic.litertlm"], "--drafter-tok-s": ["20", "27"], "--ane-resident-bytes": "4096", "--json": True}, 0),
    ("xray", {"paths": ["coopmat.spvasm"], "--matrix-shape": ["9", "17", "5"], "--json": True}, 0),
    ("xray", {"paths": ["gpu.jsonl"], "--mlx-markers": "markers.jsonl", "--mlx-memory": "memory.json"}, 0),
    ("xray", {"paths": ["cuda-profile.json"], "--summary": True, "--top": "2", "--out": "out.json"}, 0),
    ("xray", {"paths": ["roofline.json", "nothing.txt"], "--bundle": "bundle.json", **COST, "--json": True}, 0),
    ("xray", {"paths": ["roofline.json"], "--facts": ["ftlc-facts.json"], "--bounds-gate": "5", "--json": True}, 0),
    ("xray", {"paths": ["physical.json"], "--bounds-gate": "5", "--json": True}, 3),
    ("xray", {"--diff": ["before.json", "after.json"], "--compare": True, "--ci-gate": "5", "--top": "2", "--out": "diff.md"}, 3),
    ("xray", {"--diff": ["agx.log", "agx.log"], "--counter-gate": "5"}, 0),
    ("xray", {"--validate": "cuda-profile.json"}, 0),
    ("xray", {"--audit-weights": "model", "--audit-baseline": "model", "--audit-emit-manifest": "manifest.json", "--audit-z": "5",
              "--audit-cos-z": "5", "--audit-cos-abs": "0.4", "--json": True}, 0),
    ("xray", {"--audit-gguf": ["m.gguf"], "--audit-kv-min-bpw": "3", "--json": True}, 1),
    ("xray", {"--audit-hf": "org/model"}, 2),  # there is no network
    ("xray", {"--audit-range": ["http://127.0.0.1:1/m.safetensors"], "--range-max-mib": "1"}, 1),
    ("xray", {"--attest": "profile.json", "--attest-key": "seed.json", "--attest-kernel": "rmsnorm_kernel", "--out": "out.json"}, 0),
    ("xray", {"--attest-verify": "signed.json"}, 0),
    ("xray", {"--vulkan-stats": ["pipeline-stats-llama.log"], "--workset-bytes": "1000", "--l3-bytes": "2000", "--json": True}, 1),
    ("xray", {"--vulkan-decode": "vulkan-decode.json", "--json": True, "--out": "out.json"}, 0),
    ("xray", {"--metal-air-cert": ["missing.air"]}, 2),
    ("xray", {"--stream-float-audit": "model", "--include-configs": True, "--json": True}, 0),
    ("xray", {"--weight-axes": "m.gguf", "--json": True}, 0),
    ("xray", {"--superblock-lint": "m.gguf", "--json": True}, 0),
    ("xray", {"--audit-kernels": "model", "--json": True}, 0),
    ("xray", {"--residual-census": "m.gguf", "--json": True}, 1),
)


def guard_runs():
    """Each guard on the example with a finding of tests/test_guard_endings.py, with all of its options."""
    for name, parser in tge.guard_parsers().items():
        _, broken, options = tge.GUARDS[name]
        place, = [a.dest for a in parser._actions if not a.option_strings]
        file = broken[0] if isinstance(broken, tuple) else "receipt.json"
        yield f"guard {name}", {place: f"guards/{name}/{file}", **options, "--json": True}, 1


RUNS += tuple(guard_runs())


@contextlib.contextmanager
def stand_ins():
    """Programs for Chrome and ssh, an empty HOME, and no network."""
    with tempfile.TemporaryDirectory() as tmp:
        programs = Path(tmp, "bin")
        programs.mkdir()
        scripts = {"ssh": "#!/bin/sh\necho 'ssh: no such host' >&2\nexit 255\n", **dict.fromkeys(build.CHROMES, f"#!{sys.executable}{CHROME}")}
        for name, script in scripts.items():
            (programs / name).write_text(script)
            (programs / name).chmod(0o755)
        nowhere = "http://127.0.0.1:1"
        with mock.patch.dict(os.environ, {"PATH": f"{programs}{os.pathsep}{os.environ['PATH']}", "HOME": tmp, "PYTHONPATH": str(ROOT),
                                          "http_proxy": nowhere, "https_proxy": nowhere, "no_proxy": "127.0.0.1"}):
            for name in ("COREGLASS_LAB_ROOT", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
                os.environ.pop(name, None)
            # urlopen reads the proxies once, at the first request of the process, and keeps them for all later ones.
            urllib.request.install_opener(None)
            try:
                yield
            finally:
                urllib.request.install_opener(None)


def shell(folder, *args, **options):
    """The command as a user types it. It gets os.environ, as a run of the app does. By default a process inherits the
    environment of C, where readline, which pytest imports, sets COLUMNS and Python does not see it."""
    return subprocess.run([sys.executable, "-m", "coreglass", *args], cwd=folder, env=dict(os.environ), stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=120, **options)


def steady(text, folder):
    """Without what differs between two runs of one command: its folder, the time of day and how long it took."""
    for name in {str(folder), str(folder.resolve())}:
        text = text.replace(name, "FOLDER")
    text = re.sub(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(:\d\d)?(\.\d+)?(Z|[+-]\d\d:?\d\d| UTC)?", "TIME", text)
    return re.sub(r'"(wall_s|seconds|elapsed_s|duration_s)": [\d.e-]+', r'"\1": SECONDS', text)


def written(folder, before):
    """{name: content} of the files that a run made or changed."""
    found = {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file() and p.relative_to(folder).parts[0] != "logs"}
    return {name: steady(content.decode(errors="replace"), folder) for name, content in found.items() if before.get(name) != content}


class MadeBy(unittest.TestCase):
    """The Receipt types screen names the command line that makes a receipt. X-Ray must read what that command line makes."""

    def made(self, folder, command, values, given):
        """The file that a run of the command makes with the options `given`: that of --emit, or what it prints."""
        values = {k: v for k, v in values.items() if k not in ("--emit", "--json", "--out")}
        if set(given) - {"--emit", "--json"} - values.keys():
            return None  # this run is another use of the command: `roofline --model` needs a run with a model
        path = folder / "made.json"
        path.unlink(missing_ok=True)
        values |= {"--emit": path.name} if "--emit" in given else {"--json": True}
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()), contextlib.suppress(SystemExit):
            cli.main(app_tools.argv(self.parser, command, values))
        if "--emit" not in given:
            path.write_text(out.getvalue())
        return path if path.is_file() else None

    def test_xray_reads_what_the_named_command_line_makes(self):
        """Four guards were named with --json. That prints the verdict of the guard, which xray refuses as "unrecognized
        receipt format": it reads the receipt of --emit, or the file that the guard checks."""
        self.parser = build_parser()
        runs = [(command, values) for command, values, code in (*tcr.RUNS, *RUNS) if code != 2]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cli, "build_parser", return_value=self.parser):
            folder = Path(tmp)
            files(folder)
            tcr.put(folder, tcr.FILES)
            self.addCleanup(os.chdir, os.getcwd())
            os.chdir(folder)
            checked = 0
            for kind, (_, made_by) in app_tools.RECEIPTS.items():
                if not made_by.startswith("coreglass "):
                    continue
                words = made_by.split()[1:]
                command, given = " ".join(w for w in words if not w.startswith("-")), [w for w in words if w.startswith("-")]
                kinds = set()
                for values in (values for name, values in runs if name == command):
                    # also without the switches of the run: `gate --null-calibration` prints another receipt than `gate`
                    for typed in (values, {k: v for k, v in values.items() if v is not True}):
                        path = self.made(folder, command, typed, given)
                        record = path and xray.parse(str(path))
                        kinds.add(record["kind"] if record else None)
                checked += 1
                with self.subTest(receipt=kind, made_by=made_by):
                    self.assertIn(kind, kinds, f"xray does not read a file of `{made_by}` as {kind}")
            self.assertGreater(checked, 6)

    def test_xray_reads_the_file_that_a_guard_checks(self):
        """Two receipts are the input of a guard and not its output. xray knows them by their "schema"."""
        with tempfile.TemporaryDirectory() as tmp:
            for kind, guard in (("iso-claim", "iso"), ("quant-manifest", "quant-manifest")):
                clean, _, _ = tge.GUARDS[guard]
                path = Path(tmp) / f"{guard}.json"
                path.write_text(json.dumps({"schema": f"coreglass/{kind}/v1", **clean}))
                with self.subTest(receipt=kind):
                    self.assertIn(f"\"schema\": \"coreglass/{kind}/v1\"", app_tools.RECEIPTS[kind][1])
                    self.assertIn(f"coreglass guard {guard} ", app_tools.RECEIPTS[kind][1])
                    self.assertEqual(xray.parse(str(path))["kind"], kind)
                    with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as end:
                        cli.main(["guard", guard, str(path)])
                    self.assertEqual(end.exception.code, 0)  # the guard takes the file with its schema


class StandIns(unittest.TestCase):
    def test_the_dead_proxy_ends_with_them(self):
        """The tests that run after this file in the same process ask an app too."""
        urllib.request.install_opener(None)  # as in a process that has made no request
        with stand_ins(), gui.served() as (_, port):
            self.assertEqual(gui.call(port, "/api/tools")[0], 200)
            with self.assertRaises(urllib.error.URLError):
                urllib.request.urlopen("http://192.0.2.1/", timeout=5)  # the proxy refuses it, and no packet goes out
        with gui.served() as (_, port):
            self.assertEqual(gui.call(port, "/api/tools")[0], 200)


class Runs(unittest.TestCase):
    maxDiff = 2000

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.input = Path(folder.name)
        files(cls.input)
        cls.before = {str(p.relative_to(cls.input)): p.read_bytes() for p in cls.input.rglob("*") if p.is_file()}

    def fresh(self, folder):
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(self.input, folder)

    def test_a_run_from_the_app_ends_like_the_same_run_from_a_shell(self):
        parser = build_parser()
        with stand_ins(), gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for command, typed, code in RUNS:
                values = {k: str(port) if v == "PORT" else v for k, v in typed.items()}
                with self.subTest(command=command, values=values):
                    here, there = app.tools.folder, Path(tmp, "s" * max(1, len(str(app.tools.folder)) - len(tmp) - 1))
                    # Both folders' paths end up inside both outputs. Equal lengths keep word-wrap in the terminal
                    # rendering identical, because steady() can equalize the words but not the line breaks that the
                    # differing lengths of the random temp names cause on one host and not another.
                    self.fresh(here)
                    self.fresh(there)
                    status, job = gui.call(port, "/api/tools/run", {"command": command, "values": values}, {KEY: app.key})
                    self.assertEqual(status, 200, job)
                    typed_in = shell(there, *app_tools.argv(parser, command, values), check=False)
                    for _ in range(2400):
                        done = app.tools.status(job["id"])
                        if not done["running"]:
                            break
                        time.sleep(0.05)
                    out = app.tools.jobs[job["id"]]["out"].read_text()
                    self.assertEqual((done["code"], steady(out, here), steady(done["errors"], here)),
                                     (typed_in.returncode, steady(typed_in.stdout, there), steady(typed_in.stderr, there)))
                    self.assertEqual(typed_in.returncode, code, typed_in.stderr[-600:])
                    self.assertNotIn("Traceback", typed_in.stderr)
                    made = written(there, self.before)
                    self.assertEqual(written(here, self.before), made)
                    self.assert_images(there, made, float(values.get("--scale", 2)))
                    if code < 2 and "--emit" in values:
                        self.assertIn(values["--emit"], made)

    def assert_images(self, folder, made, scale):
        """Each PNG is drawn from the SVG beside it, in its size and at the scale that was asked for."""
        for name in [n for n in made if n.endswith(".png")]:
            drawn, svg = json.loads(made[name]), (folder / name).with_suffix(".svg").read_bytes()
            width, height = re.search(rb'viewBox="0 0 (\d+) (\d+)"', svg).groups()
            self.assertEqual((drawn["svg"], drawn["window"], float(drawn["scale"])),
                             (hashlib.sha256(svg).hexdigest(), f"{width.decode()},{height.decode()}", scale), name)

    def test_the_runs_that_ask_for_a_png_make_one(self):
        """So that the test above compares images, and not two empty folders."""
        asked = [(c, v) for c, v, code in RUNS if code == 0 and (v.get("--png") or str(v.get("--out", "")).endswith(".png"))]
        self.assertEqual({c for c, _ in asked}, {"build", "compare", "export"})
        self.assertEqual({v["--view"] for c, v in asked if c == "export"}, {"xray", "diff", "replay", "compare"})
        with stand_ins(), tempfile.TemporaryDirectory() as tmp:
            for command, values in asked:
                with self.subTest(command=command, values=values):
                    folder = Path(tmp, "png")
                    self.fresh(folder)
                    shell(folder, *app_tools.argv(build_parser(), command, values), check=True)
                    self.assertTrue([n for n in written(folder, self.before) if n.endswith(".png")])

    def test_the_export_buttons_give_the_png_of_the_command(self):
        """The same drawing, in the same window and at the same scale. DATA stands for the folder of the app: an image shows
        a relative path as it was typed, and of an absolute one the file name."""
        views = (("view=xray&name=before.json", "--view xray --name DATA/xray/before.json"),
                 ("view=diff&before=before.json&after=after.json&gate=5&top=3",
                  "--view diff --before DATA/xray/before.json --after DATA/xray/after.json --gate 5 --top 3"),
                 ("view=run&name=run.jsonl", "--view run --name DATA/captures/run.jsonl"),
                 ("view=compare&names=run.jsonl,again.jsonl", "--view compare --names DATA/captures/run.jsonl,DATA/captures/again.jsonl"),
                 ("view=compare&names=elsewhere/run.jsonl%23LLM=before/main,again.jsonl=after/Q4=K",
                  "--view compare --names DATA/captures/run.jsonl#LLM=before/main,DATA/captures/again.jsonl=after/Q4=K"))
        with stand_ins(), gui.served() as (_, port):
            for folder, names in (("xray", ("before.json", "after.json")), ("captures", [n for n in self.before if n.startswith(("run.", "again."))])):
                (appmod.DATA / folder).mkdir(exist_ok=True)
                for name in names:
                    (appmod.DATA / folder / name).write_bytes(self.before[name])
            for query, line in views:
                with self.subTest(query):
                    status, made = gui.call(port, f"/api/export?{query}&fmt=png")
                    self.assertEqual(status, 200, made)
                    options = [word.replace("DATA", str(appmod.DATA)) for word in line.split()]
                    shell(appmod.DATA, "export", *options, "--out", "cli.png", check=True)
                    self.assertEqual(json.loads((appmod.DATA / made["png"].lstrip("/")).read_text()), json.loads((appmod.DATA / "cli.png").read_text()))

    def test_every_option_of_every_command_has_a_run(self):
        used = {}
        for command, values, _ in (*tcr.RUNS, *RUNS):
            used.setdefault(command, set()).update(values)
        missing = {command: sorted(app_tools.options(parser).keys() - used.get(command, set())) for command, parser in gui.cli(build_parser())
                   if command not in used or app_tools.options(parser).keys() - used[command]}
        self.assertEqual(missing, {}, "Add runs of these commands with these options to RUNS")


if __name__ == "__main__":
    unittest.main()
