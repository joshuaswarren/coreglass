# Coreglass

[![Sponsor](https://img.shields.io/badge/Sponsor-%E2%9D%A4-pink)](https://github.com/sponsors/joshuaswarren)

Coreglass shows where local inference loses speed on Apple Silicon under Linux.
It is a desktop app for Omarchy and other Linux desktops.
It records live counters from the target laptops, runs marked workloads on them, and renders shareable frames.
It also writes a ranked summary that an LLM can read.

![Coreglass hero frame](docs/hero.png)

## The projects

Part of the Omarchy on Apple Silicon ecosystem:

- [omarchy-mlx](https://github.com/joshuaswarren/omarchy-mlx) — MLX on the Apple GPU under Linux, and Core ML models on the Neural Engine.
- [omarchy-ane](https://github.com/joshuaswarren/omarchy-ane) — Linux driver for the Apple Neural Engine: DRM kernel modules and libane.
- [mil-hwx-compiler](https://github.com/joshuaswarren/mil-hwx-compiler) — compiles Core ML MIL into ANE programs on Linux (M1/M2 targets).
- [metal2vk](https://github.com/joshuaswarren/metal2vk) — translates Metal compute kernels to Vulkan SPIR-V with open tools.
- [mesa-1](https://github.com/joshuaswarren/mesa-1) — Mesa fork carrying the Honeykrisp Vulkan driver work for Apple silicon.
- [omarchy-cluster](https://github.com/joshuaswarren/omarchy-cluster) — one local model split across Macs on macOS and Omarchy Linux.
- [omarchy-apple-dev](https://github.com/joshuaswarren/omarchy-apple-dev) — build and ship iOS apps from Omarchy Linux, no Xcode or Mac.
- [omarchy-egpu](https://github.com/joshuaswarren/omarchy-egpu) — eGPU setup, diagnostics and measured local-inference results on Omarchy Linux.
- [ane-linux-experiments](https://github.com/joshuaswarren/ane-linux-experiments) — Neural Engine on Linux: verified primitives, receipt-backed macOS parity.
- [ane-baremetal](https://github.com/joshuaswarren/ane-baremetal) — runs a Neural Engine program on bare metal, loaded over the m1n1 debug USB, no OS.
- [omarchy-inference-fleet](https://github.com/joshuaswarren/omarchy-inference-fleet) — reproducible, pinned single-node MLX inference baselines.
- [remnic](https://github.com/joshuaswarren/remnic) — local-first memory and context for AI agents.
- Platform upstream: [omarchy-mac](https://github.com/omacom/omarchy-mac) — Omarchy on Apple Silicon Macs.

## Install

Python 3.11 or later. No dependencies. The viewer runs on x86_64 and arm64 Linux.
Chrome or Chromium is optional and only makes PNG files.

```sh
git clone https://github.com/joshuaswarren/coreglass ~/src/coreglass
uv tool install ~/src/coreglass        # or: cd ~/src/coreglass && python3 -m coreglass …
coreglass install                     # adds Coreglass to the app launcher (Super+Space on Omarchy)
```

The viewer reaches each target by SSH alias. Targets need Python 3 only; nothing is installed on them.
List your targets in `~/.config/coreglass/hosts.toml`. Start from [hosts.example.toml](hosts.example.toml).
A built-in `local` target ("This machine") is always present unless your file defines its own
`ssh = "local"` entry, so a fresh install can profile the machine Coreglass runs on.

On a machine with no outbound network, set `COREGLASS_AIR_GAPPED=1` (or true/yes/on): every HTTP
address that leaves the machine is refused before any bytes move — the Hugging Face forensics
audit, the range-health and mtp-audit remote probes and an export from a remote app URL all fail
fast with a clean message, a redirect to an outbound address is refused the same way, and the
requests it still allows use no proxy, because a proxy is an outbound hop. Loopback stays allowed,
so the dashboard's own state check and a locally served engine keep working.

`python3 -m tools.ci.airgap_audit --out out/airgap-audit-receipt.json` audits that from the
outside: every Coreglass-side entry point that `coreglass.airgap` guards runs under
`COREGLASS_AIR_GAPPED=1` in a child process whose audit hook records each socket connect, send
and name lookup, and the JSON receipt lists the external calls (none, when the guard holds). An
external call exits 1; a control run with the guard off, whose three deliberate attempts the hook
must record, keeps a blind audit from passing (exit 2). The hook watches the audited process
itself: a process a scenario spawns is refused and recorded, and a socket opened in C is not
traced, which is why the `airgap_audit_coreglass` CI job runs the audit inside an empty network
namespace (`--require-isolated-network`) and publishes the receipt. `servestep.py` is out of
scope: it runs on the target as its own process, and its live endpoint is a `hosts.toml` choice,
not a Coreglass call.

The same CI job then runs SelfForge, Remnic, Darkhorse, Coreglass and NeuralSplice together in one
network namespace with no way out, with SelfForge's `tools/airgap_stack_smoke.py`, and
`python3 -m tools.ci.airgap_stack_receipt RUN.json --coreglass-audit out/airgap-audit-receipt.json`
writes one receipt for the stack, `out/airgap-stack-receipt.json` (`coreglass/airgap-stack-receipt/v1`).
A counted outbound call exits 1. A project whose receipt is missing, has no count or did not pass
exits 2, and so does a missing run. Darkhorse is private: the job reads it with a read-only deploy key
in the `DARKHORSE_DEPLOY_KEY` secret, and without that secret the job fails.

## The app

Launch Coreglass from the app launcher, or run `coreglass` with no arguments.
It opens in its own window and drives everything from the keyboard.

![The Coreglass app replaying a probe on an M1: P cores, E cores, GPU matmul, then the ANE at 68% busy](docs/app.png)

| Key | Action |
|---|---|
| `1` to `9` | pick a target |
| `l` / `r` | watch it live / run the probe (P cores, E cores, GPU matmul, LLM, ANE) |
| `m` / `f` / `esc` | mark the timeline / full screen / stop |
| `ctrl` + `enter` | run the form that you type in |
| `↑` `↓` then `enter` | pick a capture and replay it |
| `b` | build shareable frames from the capture |
| `space` / `c` | mark a capture / share a comparison frame (marked captures, or this run's engines) |
| `e` / `j` / `d` | export the open view as an image / as JSON / as Markdown |
| `t` | switch between the synthwave look and your current Omarchy theme |
| `/` | find a command or option under **Tools** |

**Tools** has a form for every command and every option of the CLI. It shows the command line that it runs, and results as
tables. The commands that it ran are listed above the search, so you can close a form and come back to its result, or stop it.
Without a `--port`, `live` and `run` get a port that the app does not hold, and `export --view live` shows the app that it is in.
**Screens** put the main options of a few commands next to each other, by question: shader counters before and after,
the four receipt checks, or cost. **Types** next to X-Ray lists the receipts that `xray` reads.
An option that takes a target offers the targets of the list on the left; an ssh alias can be typed as well.
**Stop** on a running command is Ctrl-C: the command finishes its work, so `live` prints what it recorded and `ledger run`
frees the machine that it reserved. The button then reads **Kill**, which ends the command at once.

Captures and frames live in `~/.local/share/coreglass/`.
`coreglass app --no-window --port 8777` serves the app to a browser instead. Open the address that it prints: the key after
the `#` allows that window to run commands. Other users of the machine do not have the key.

**Save output** under the result of a command writes what the command printed to a file, as `> FILE` does in a shell. The
next form offers that file, so the JSON of `tco` goes into `tco-diff`. **JSON** and **Markdown** in the header write the
open receipt or diff as `xray` prints it, and open the files of a comparison or of a capture with frames. When a command
ends badly the page names the signal or the traceback, and a probe, live view or replay that fails keeps its reason and
its log on the page.

## Quick start

Every command and option is listed in [docs/CLI.md](docs/CLI.md), generated from the same catalog the app's screens render.

```sh
coreglass hosts                      # reachable? arch, model, load, GPU lock, MLX per target
coreglass doctor m2max               # which profilers are live there (AGX, ANE, RADV, Xe, CUDA, Metal, CPU) and how to capture
coreglass live m2max                 # live dashboard at http://127.0.0.1:8777/
coreglass run m2max                  # capture + P-core, E-core, GPU, LLM, and ANE probe steps, with marks
coreglass phases captures/<capture>.jsonl                      # per-phase means of that run
coreglass build reference captures/<capture>.jsonl -o out/x --png   # reference = bundled measurements
coreglass live x --replay captures/<capture>.jsonl --speed 4   # play a capture back
```

`coreglass run` refuses a busy target. Busy means a held GPU lock, load1 at or above 0.5, or a running benchmark.
A `local` target is the machine you work on, so load does not refuse a run there: the run starts, and the manifest
records the load as a caution. Set `quiet = true` on a `local` target to keep the load gate.
For a run with nobody at the keyboard, add `--headless --wait 3h`. It waits until the target is free, then runs.
Add your own steps with `--step 'LABEL=CMD'`. A `--gpu-step` runs under the host GPU lock.
Each run writes the capture and a `.run.json` manifest. The manifest holds step times, exit codes, and preflight state.

## Live capture

The live view streams per-core CPU load, cluster clocks, power rails, temperatures, and GPU activity.
It samples at 10 Hz.
The sampler is read-only and needs no root. Press `m` to mark an event, `p` to save the dashboard as a 3200×1800 PNG.

![Capture on an M1: P-core load, E-core load, an MLX matmul on the GPU, then ANE busy time from ane_stats](docs/capture.png)

Today the GPU row is the firmware interrupt rate. That shows activity, not busy time.
The ANE row and tile show measured busy time on targets whose driver exports `ane_stats`.
On other targets they say why the data is missing. `agx_stats` does the same for the GPU.
The probe drives the ANE when the target's entry sets `ane_cmd` (see [hosts.example.toml](hosts.example.toml)).

Set `llm_model` to an MLX model directory, and the probe also runs a real LLM request. It records prefill and
decode speed, time to first token, token gaps, and energy per token. It also records the workload's CPU time per
token by thread.
It also records disk reads, faults, and kernel warnings. List several `llm_runs` (see [hosts.example.toml](hosts.example.toml)).
The probe sends the same request through each engine: mlx-lm in process, `mlx_lm.server`, oMLX, or an
already-running OpenAI-compatible server (`engine = "endpoint"`). Each engine
runs with any Python and patch set you point it at. Then `coreglass phases` and the app show the engines side by side.

## macOS targets over SSH (live oMLX + Metal)

You can run Coreglass on an Omarchy or Linux box and point it over SSH at an Apple Silicon Mac — nothing needs to be installed on the Mac beyond Python 3 and key-based SSH.

Add a target in `~/.config/coreglass/hosts.toml` pointing `engine = "endpoint"` at your already-running `oMLX` server so Coreglass measures the live server (with MTP, prompt caching, etc.) instead of spawning a second model instance:

```toml
[mac-omlx]
ssh = "my-mac"
quiet = false
cpu_steps = false

[[mac-omlx.llm_runs]]
label = "oMLX live"
engine = "endpoint"
url = "http://127.0.0.1:8000"
# model = "Qwen4-35B-A3B"        # optional: auto-detected from /v1/models
# api_key_env = "OMLX_API_KEY"   # optional: env var on the Mac if API key auth is enabled
prompt_tokens = 2048
gen_tokens = 128
```

Then from Linux:

```sh
coreglass doctor mac-omlx         # confirms macOS Metal GPU + metal-xray availability
coreglass live mac-omlx           # live dashboard: per-core CPU, available RAM, Apple GPU % & memory
coreglass run mac-omlx --set llm_prompt_tokens=20000  # probe live oMLX and capture GPU/CPU alongside token timings
coreglass phases captures/<capture>.jsonl             # prefill/decode tok/s, TTFT, cached tokens, GPU busy per phase
```

What works without root on macOS: per-core CPU load (`host_processor_info`), available memory (`vm_stat`), Apple Silicon GPU device/renderer/tiler utilization and GPU memory (`ioreg -c IOAccelerator`), and live streaming TTFT/prefill/decode token telemetry against your running `oMLX` server (including multi-token MTP chunks and reasoning deltas). Power rails, temperatures, and CPU clocks have no unprivileged macOS source and render as `n/a`. For per-kernel Metal shader timing, capture with `metal-xray` on the Mac and pass the receipt to `coreglass xray`.
[docs/DESIGN.md](docs/DESIGN.md) has the full data coverage map. It lists what is still missing and why, and the
producer contract for the GPU and ANE drivers. [docs/RESULTS.md](docs/RESULTS.md) has measured results. It covers
an M1, an M1 Max, and an M2 Max on one software stack, four LLM engines each.
[docs/BY-FEATURE.md](docs/BY-FEATURE.md) lists each measured feature against macOS where a same-Mac pair exists.
Every row names its driver commit and its source record.

## Daily ledger

`coreglass ledger run` runs one frozen suite on every target and on an optional macOS reference.
The suite covers two models, mlx-lm and oMLX, GPU matmul, and ANE, with three reps each.
It then rewrites [docs/LEDGER.md](docs/LEDGER.md), one row per Mac, stack, and day.
Each cell shows the change against the previous day and against the best day.
Any regression over 1% is listed with the commit range that could explain it.
Copy [ledger.example.toml](ledger.example.toml) to `~/.config/coreglass/ledger.toml` to define the suite.

A row names the mlx wheel and the Vulkan driver it measured. The REGRESSION column lists the
metrics where main trails the same Mac's release stack. The CORRECTNESS column shows each check's greedy token
digest; main must match release, and every rep must agree. Each metric cell holds the median, then the change
against the previous day and the best earlier day.
A contaminated row is one another workload shared, or one whose GPU never went quiet. It stays on the page,
flagged, and is never a baseline or a reference. `coreglass ledger mark` flags one by hand.
Each rep also records the SMC power rails (total system, AC input, heatpipe) at the sampler rate for the whole run.
The capture keeps every raw sample. The ledger row keeps the loaded mean of each rail. The POWER STATE column marks a
row NOISY when its reps ran in two power states, more than 20% apart on system power. A noisy row stays on the page
and is never a baseline or a regression.

A lab that shares a Mac can reserve it for one rep. Set `quiet_set` and `quiet_clear` on the target (see
[ledger.example.toml](ledger.example.toml)):

```toml
quiet_set = "lab-guard hold m2max"      # other GPU jobs on that Mac wait while the rep measures
quiet_clear = "lab-guard release m2max" # the Mac is released after the rep, also when the rep fails
```

`quiet_set` runs before each rep and `quiet_clear` after it, also when the rep fails or `quiet_set` times out.
A failed `quiet_set` is logged and the rep still runs; the idle-power gate then rejects a rep that ran on a busy
machine.

`coreglass ledger run --only HOST` and `--no-reference` scope a run. `--stack LABEL` measures only those stacks and
skips the server cells. `--cells-only` runs just the server cells (`[[cells]]` in ledger.toml: A/B runs of one
environment switch on a live server). Each cell stores raw output under `~/.local/share/coreglass/captures/`:
per pair and variant the benchmark's stdout and stderr and the server's log, plus exact received transport bytes.
The row's `artifacts` field names the `.run.json` manifest. Captures are never overwritten.
Cleanup drains the server before exporting files. If the shutdown grace expires, the manifest marks the capture
incomplete and names the preserved temporary directory; cleanup does not snapshot or remove those files.
A failed or interrupted run keeps what arrived. A run whose raw output cannot be written records no row. `--late` marks
rows measured after the day's 10:00 UTC run. `coreglass ledger mark <date> <chip> <stack> <reason>` flags one row
as contaminated. `coreglass ledger add <host> <stack> <captures>` merges a row from finished captures that a run
never merged. `coreglass ledger render` rewrites docs/LEDGER.md from docs/ledger.json.

The macOS reference comparison is retired. The reference Mac serves live models, so its rows came back
contaminated. docs/LEDGER.md keeps the old percentage table as history.

## Comparison frames

![oMLX on an M1 under Omarchy: upstream mlx-lm vs mlx-lm with Omarchy's Vulkan patches, same model and prompt](docs/compare.png)

```sh
coreglass compare captures/<run>.jsonl --png --anonymize                 # every engine in one run
coreglass compare 'captures/<a>.jsonl#LLM=before' 'captures/<b>.jsonl#LLM=after' --png   # one step across runs
```

Each call writes one 1600×900 frame (`compare.png` at 3200×1800) plus `compare.json` and `compare.md`. The frame
shows decode, time to first token, prefill, energy per token, and host CPU per token for two to four variants. It
marks the winner and each variant's change against the first one. One request per variant cannot show run-to-run
noise, so a decode gap under 3% reads "no clear difference". In the app, press `c` on a run with several engines,
or mark captures with `space` and press `c`.

## Lab receipts

`coreglass ingest-lab --root <artifacts dir>` parses lab-notebook artifacts into a measured `coreglass/v1` bundle. It
writes `bundles/local/lab.json` by default (`-o -` for stdout). `coreglass build` then merges it with the reference.
[docs/DESIGN.md](docs/DESIGN.md) lists the receipt formats.

## Profile a kernel against compute, DRAM, and occupancy limits

```sh
coreglass kernel-roofline dispatches.json --emit kernel-report.json
coreglass xray kernel-report.json
```

Use one `coreglass/kernel-roofline/v1` capture per device, backend (`cuda`, `vulkan`, or `metal`), and
compute precision/pipeline. `calibration` supplies sustained `peak_gflops` and off-chip `dram_gbps`, with
`prov` and `source` for the calibration. Report `work_flops` for the exact timed workload (count an FMA as
two FLOPs if the compute calibration does). Give each dispatch a unique `name` and a `workload` ID. If
`baseline` names a dispatch, speedup is reported only for candidates with matching workload IDs and FLOPs.

- **CUDA:** set `ncu_csv` to a single-launch `ncu --page details --csv` export next to the capture, with the
  launch duration, both DRAM byte directions (or the total), and the available occupancy and stall metrics.
  Warp stall ratios remain **warp cycles per issue-active cycle**; they are not a fraction of launch time.
- **Vulkan:** normalize GPU timestamp query time and vendor performance counters for the same dispatch or
  isolated replay to `gpu_us`, `dram_bytes`, and the available occupancy/issue fields. Counter names from
  `VK_KHR_performance_query` are vendor-specific; a timestamp-only Vulkan trace or pipeline executable
  statistics do not furnish achieved occupancy or DRAM traffic.
- **Metal:** normalize an isolated dispatch in the same way. `isolated_metal_json` also accepts a gpudebug
  capture whose timing and counters cover only that one kernel workload. It preserves the sampled-core
  scope, occupancy manager target, register pressure influence, temp/uniform registers and hardware
  limiter-minus-utilization points. A frame with other GPU work is not a kernel capture. gpudebug exports
  without dispatch DRAM bytes cannot place a point on the combined roof; use normalized input with traffic
  from the same measured scope for a complete point.

See [the normalized Vulkan example](tests/fixtures/receipts/kernel-roofline.json) for the receipt shape.
Give residency limits a common unit within a dispatch (blocks/SM, workgroups/CU or threadgroups/core, for
example) and give a set of stall counters one common denominator. A low **reported** register limit names
a tuning opportunity, not a throughput prediction; ties and other recorded limits remain visible.
The compute/DRAM floor uses work and off-chip traffic against the calibrated peaks. Compare the floor with
measured GPU duration without scaling either by occupancy. Missing traffic leaves the combined roof
unmeasured; explicitly measured zero traffic is valid.

The [public RTX 5070 GEMM captures](tests/fixtures/ncu-rtx5070-NOTICE.txt) illustrate why: the register-blocked
kernel ran **3.23× as fast by profiled GPU duration** with about **45% fewer DRAM bytes**, despite achieved
occupancy falling from 66.61% to 62.70%. Those are launch observations, not model-serving speedup or causal
attribution.

## X-ray receipts

`coreglass xray <receipt> [<receipt> ...]` is the fleet's one-stop profiler summary. Point it at the JSON/text
receipts the x-ray tools already emit and it prints bottleneck attribution (GPU / CPU / ANE / host share), roofline
headroom (largest factor first), one timeline row per traced device, and compile statistics:

```sh
coreglass xray cuda-analyze.json metal-analyze.json cpu-receipt.json shaderdb.log census/analysis-ctx512.json
coreglass xray gpu-profile.ndjson ane-run.log plan.json      # a Vulkan trace, ANE timings, an ANE compile plan
coreglass xray --validate report.json                       # check a saved report against the JSON contract
coreglass xray llmprobe.json --device rx9070                # measured tok/s + modeled tokens/$ multipliers
coreglass xray --diff m5.json rx.json --device apple_m5 --device rx9070 --compare   # which one is cheaper per token
coreglass xray --diff old.log new.log --compare --counter-gate 5   # registers, spills, occupancy per kernel; exit 3 if worse
```

A file that cannot be read is listed under "Skipped" with the reason, and the others are reported. When no file could be
read, the command prints the report and exits `2`.

**Vulkan cooperative matrices (WMMA).** Pass a `.spv` binary or `spirv-dis` text to count
`VK_KHR_cooperative_matrix` loads, stores, multiply-adds and length queries. Each compute entry
counts reachable sites once, even in a loop or a shared helper. The MMA percentage is the share
of those four kinds of sites, not the share of GPU time.

```sh
coreglass xray tests/fixtures/receipts/coopmat.spvasm --matrix-shape 9 17 5
```

`--matrix-shape M N K` supplies the dense GEMM problem, not the instruction tile. For the fixture's
8×16×4 tile, rounding each axis up gives 16×32×8: 765 useful MACs out of 4,096, or 18.68% tile
utilization. Each tile shape is modeled separately. Without the problem size, xray only reports
the static mix, tile shapes and work. Specialization-dependent tiles stay unknown.

**Compare Apple Silicon dispatches by layer.** Run
`python3 -m coreglass xray tests/fixtures/receipts/apple-layers.json` for a synthetic example, and add
`--json` for the numbers. Use [the example](tests/fixtures/receipts/apple-layers.json) as a template for a
`coreglass/apple-layers/v1` capture.

Use one `device`, `workload` and `prov` (`measured`, `replay` or `demo`) per file, and give each layer a unique
`name`. Each `metal`, `vulkan` or `ane` entry needs a `source` and a positive `dispatch_us` for the same work:
device execution time for one dispatch, with the same timing statistic across backends, excluding host and
transfer time. Omit a backend that did not run. X-Ray compares only entries of the same layer, so a layer where
Metal wins and the next where Vulkan wins never borrows the other's clock. A GPU/ANE ratio of 1.5 means the GPU
took 50% longer; the signed difference is GPU time minus ANE time. An unknown field, a duplicate or nameless
layer, an unknown backend and an empty `layers` list are refused rather than half-reported.

- Compare `sram_bytes` with `sram_limit_bytes` at the same scope, such as one GPU threadgroup or one ANE tile.
  On the GPU, compare `registers_per_thread` with `register_limit_per_thread`. Limits indicate risk.
  Supply `spill_bytes` only when a counter reports it: scratch allocation alone cannot establish a spill.
- Supply off-chip `dram_bytes` for that dispatch and the backend's sustained `dram_gbps` in decimal GB/s.
  X-Ray divides bytes by microseconds and 1,000 for achieved GB/s. The transfer floor in microseconds is bytes
  divided by sustained GB/s and 1,000. A missing limit leaves the rate without a ceiling.

**Offline Vulkan decode comparison.** Run
`python3 -m coreglass xray tests/fixtures/receipts/vulkan-decode-compare.json` to replay the reported
7.59 vs 53.48 tok/s (7.05×, about 113 ms/token apart). The reference engine and workload are unconfirmed;
the replay does not identify a bottleneck. Use `--json` for structured output.

A `coreglass/vulkan-decode-compare/v1` JSON receipt has `prov` (`measured`, `replay`, or `demo`),
`baseline`, and `reference`. Each arm gives an `engine` and a `source` identifying its evidence. Supply
either `tok_s` for a descriptive comparison or a `capture` with `start_ns`, `end_ns`, `tokens`
(generated tokens in the steady decode window, excluding prefill and the first token), and an embedded
`trace` in the existing `vulkan-trace/1` format. For example, a synthetic arm looks like this:

```json
{
  "engine": "omarchy-mlx",
  "source": "synthetic capture",
  "workload": {"device": "fixture GPU", "driver": "fixture ICD", "model": "model revision",
               "quantization": "Q4 format", "prompt_id": "tokenized prompt hash",
               "decode_config": "context=2048, batch=1, greedy, no speculation"},
  "capture": {"start_ns": 0, "end_ns": 100000000, "tokens": 2,
              "trace": {"schema": "vulkan-trace/1", "dropped_spans": 0,
                        "spans": [{"track": "gpu", "name": "vkCmdDispatch matvec",
                                   "ts_ns": 10000000, "dur_ns": 50000000}]}}
}
```

Run one receipt per reference (for example, one SandRunes pair and one TensorFold pair). To rank timing
differences, X-Ray requires the six `workload` fields shown above to be nonempty and identical,
the same generated token count, and usable GPU dispatches on both sides.
Use device-timed `gpu` spans named `vkCmdDispatch…` calibrated into the same clock as their decode window;
do not use CPU API-call durations. Overlaps count once, and spans are clipped at the window boundaries.
The report ranks signed baseline-minus-reference deltas for dispatch coverage and the remaining wall time.
That remainder is **not** a measurement of host overhead or GPU idle time; this comparison cannot identify
bandwidth, driver, or kernel causes without more evidence. Nothing is compiled or run.

**MLX Vulkan serving.** Read the handoff's `stock-timing.jsonl` to compare per-wave median TTFT, aggregate
decode (excluding first tokens), failures, and sampled memory headroom, including failed 32K/4 waves.
For a GPU capture, join the matching `profile_generate.py` sidecar by host submit time to rank prefill
and decode work. `prefill_done` marks the first token. X-ray clips host waits, invalidation and submit
costs to each phase. The `q` records split out close-to-queue and queue-submit time **inside** submit;
don't add them to it. A wait can overlap GPU work and is not a count of GPU stall cycles.
Serving memory samples are not phase-aligned or proof of a Vulkan OOM.

```sh
coreglass xray stock-timing.jsonl --json
coreglass xray gpu.jsonl --mlx-markers markers.jsonl --json
```

For `vulkan-trace/1`, use a single host or CPU span named `prefill` or `ttft` for each window
on the trace clock. X-ray reports time covered by Vulkan waits, the longest wait and call count,
queue submits, compute pipeline creation, GPU dispatches and explicit GPU waits. Overlapping calls
within one category count once toward its duration. A missing window or category is not a measured zero.

**Native NVIDIA counters.** X-ray also reads the long-form CSV from Nsight Compute directly. Ask `ncu` for raw
counter names in the details page (use `ncu --query-metrics` to check which ones the GPU exposes):

```sh
metrics=gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed
metrics=$metrics,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,sm__maximum_warps_per_active_cycle_pct
metrics=$metrics,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
ncu --csv --page details --metrics "$metrics" -- ./benchmark > ncu.csv
coreglass xray ncu.csv
```

SM and DRAM throughput stay separate. Add the `launch__occupancy_limit_{registers,shared_mem,warps,blocks,barriers}`
metrics supported by the GPU to see the lowest reported cap on resident blocks. Warp-state rows show warp cycles
spent in a state per issue-active cycle, not percentages. Use them alongside scheduler issue utilization: long scoreboard
waits can point to exposed memory latency, but are not proof that device memory bandwidth is saturated. Each
launch is shown separately; these replayed counters are not whole-application timings.

**Apple and Radeon shader A/B.** `coreglass shader-profile capture.json --emit report.json` joins each
native disassembly to its own GPU counter capture. Use the same GPU and equivalent work on both sides:

```json
{
  "arch": "gfx1201",
  "baseline": {"kernel": "gemv(float*)", "dispatch": 3, "symbol": "_Z4gemvPf",
               "disassembly": "before.asm", "counters": "before_counter_collection.csv"},
  "candidate": {"kernel": "gemv(float*)", "dispatch": 3, "symbol": "_Z4gemvPf",
                "disassembly": "after.asm", "counters": "after_counter_collection.csv"}
}
```

- **Radeon `gfx1201`:** keep addresses from `llvm-objdump -d --mcpu=gfx1201 KERNEL.co`. Use `rocprofv3`
  with `--output-format csv` and `--pmc` to capture supported metrics such as `OccupancyPercent`,
  `VALUBusy`, `MemUnitBusy`, `FETCH_SIZE`, and `SQ_WAIT_CNT_ANY_sum`. Check availability and the
  pass combination with `rocprofv3-avail`. Supply the exact `Kernel_Name` and `Dispatch_Id` from
  one `counter_collection.csv` per arm. An agent ID only identifies a GPU within that capture;
  verify the same physical GPU was used. Counters from separate passes are not stitched together.
  For compiler-confirmed spills, add `metadata` pointing to the matching single-kernel AMDHSA
  metadata block from `llvm-readelf --notes` (include `.name` and the spill counts).
- **Metal `g14` through `g18`** (suffixes such as `g18g` are accepted): use one shader's address-bearing
  AGX disassembly and a matching single-shader Metal GPU Debugger JSON export with `shader` and
  `counters` sections. The report separates the limiter and utilization of the same ALU pipe
  from memory-request stalls and register-pressure influences. NAX and aggregate instruction
  limits are reported separately; the selected ALU pipe need not be the overall bottleneck.
  Frame GPU time is not kernel time.
- **Live collection:** add `"collector": ["./collect.sh", "{out}"]` to a trusted manifest and pass
  `--live`. Coreglass invokes that argv in the manifest directory, with a fresh output directory
  substituted for `{out}` and a 120-second timeout. The wrapper runs your profiler(s) and writes
  the named artifacts into `{out}`; a plain manifest read never executes it. No GPU or vendor
  tools are needed when comparing saved captures.

Static wait and private-memory PCs are not dynamic cycle counts or proof of spills. On Radeon, SQ wait
counters are summed across SQs; `FETCH_SIZE` reports [off-chip read traffic in KiB](https://github.com/ROCm/rocm-systems/blob/0c7532ef0dd96d4b489f38c6c51aba4b411e5fc5/projects/rocprofiler-sdk/skills/rocprofv3/references/counter-collection.md#what-the-counters-mean).
A reported zero stays visible but does not produce a read rate on gfx1201. On Apple, memory-request stall influence
is not a bandwidth measurement. Neither target uses HBM. An increase in confirmed spills or
a measured occupancy drop of at least 10 points alongside increased register allocation exits `1`: check
launch geometry and shared memory before attributing the drop to registers alone. Open the emitted report
with `coreglass xray report.json` or the X-Ray app.
For `sm_80`, `sm_121`, or another GPU supported by the installed Nsight Compute, collect `SourceCounters`
and export the instruction view from the saved capture:

```sh
ncu --import capture.ncu-rep --page source --print-source sass --csv > source.csv
coreglass xray ncu.csv source.csv
```

X-Ray shows the sum over exported PCs and the top five SASS PCs **per counter and source table**.
All-cycle warp samples and samples from cycles with no issue overlap; do not add them or interpret
them as cycles or wall time. The sampled PC may be a waiter rather than the instruction that created
the dependency. PTX/source lines and virtual registers are not hardware PC or bank assignments.

When the Source export includes [theoretical L2 sectors](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#source-metrics),
X-Ray ranks global, ideal global, excessive global and local sectors separately. `--summary` points to the
SASS PC with the most reported excess so you can check coalescing and alignment. These are modeled sectors,
not DRAM bytes or proof of bandwidth saturation. Missing columns stay unknown.

The Nsight Details view keeps shared-memory load/store conflicts separate; the Source view keeps
excess shared wavefronts and supported LDSM/STSM/LDGSTS conflict counters separate. It reports register-file
bank conflicts only when the producer exports an explicit `register_file_bank_conflicts` count, not from
L1TEX traffic, spills or register numbering.

`--device NAME` puts modeled throughput-per-dollar multipliers next to every measured `tok/s` attribution row
(`coreglass/tco/v1`): the raw rate stays `prov: measured`, and the row gains a `tco` object with tokens-per-dollar
and the effective cluster-cost multiplier against the H100/GB300 references, taken at the same tok/s: it is a
cost-per-hour ratio, and the reference's own speed is not measured (a top-level `tco` block states the
assumptions once; `--tco-ref`, `--amortization-hours` must be >= 1, `--usd-per-kwh` must be >= 0, and both
override the defaults). NAME takes a TCO device key or the exact hardware-profile name/stem listed in the cost
table (`apple_m1`/`apple_m2`/`apple_m5`, their Pro, Max and Ultra desktop tiers such as `m5-max` or `m1-ultra`,
`b60`, `rx9070`, `rx7600`, `gb10`, `rtx_5060_ti`); a variant the table does not price (an M1 Pro, M3 Pro or M3 Max,
an H100 PCIe/NVL) is refused instead of borrowing its family's base price, and a receipt with no positive tok/s row gets an empty, flagged block rather than a fabricated multiplier.
Without `--device`, a receipt's own device/chip metadata resolves the profile when it matches.

With `--diff`, both rates are measured, so the multiplier is a real comparison: tokens per dollar after / before.
Name one device when both sides ran on it, or two (before, then after). A faster device can still cost more per
token, and the diff says so. `--ci-gate` never judges these modeled numbers. To gate on them, save each side with
`xray --device NAME --json` (or `eval --device`, or `tco --json`) and run
`coreglass tco-diff before.json after.json --fail-on-regression 5`. `tco-diff` pairs rows by device and label, and
exits 3 when nothing was measured on both sides. It also reads price lists
(`{"devices": [{"device", "price_usd", "decode_tok_s", "watts"}]}`), where the metric is tok/s per dollar of purchase
price.

Apple tiers use the US launch price of the base Mac with that chip and Apple's published maximum wall power. The other
entries are approximate street prices, so a comparison between the two groups favors the second. A configuration with
more memory costs much more than the base one. The report states each price it used under `tco.assumptions.devices`.

**Kernel counters.** `--diff` also compares compiler statistics kernel by kernel: Vulkan (RADV, Honeykrisp and Intel
shader stats, and the pipeline statistics of these and NVIDIA drivers), Metal (metal-xray's AIR profile) and CUDA
(`analyze`, `ptxas -v`, SASS, Tile IR). More registers, spills, scratch, local memory or estimated cycles, and lower
occupancy, waves, warps or threads, read as worse. Instruction count, code size and shared memory are shown but not
judged, because unrolling and larger tiles raise them on purpose. For Honeykrisp, `--diff` also shows changes in
preamble instructions, native instructions, native immediate loads and texture operations without judging them.

For Vulkan compute shaders, compare the SPIR-V before the driver compiles it:

```bash
spirv-dis before.spv -o before.spvasm
spirv-dis after.spv -o after.spvasm
coreglass xray after.spvasm --json
coreglass xray --diff before.spvasm after.spvasm --compare
```

`kernels[].counters` counts `OpControlBarrier` and `OpMemoryBarrier` sites separately. Each compute entry point
counts each function it calls, directly or indirectly, once. The workgroup and subgroup counts use the execution
scope, not the memory scope. If a scope depends on a specialization constant, X-Ray omits the split for that entry.
A change in these counts does not trip the counter gate. The counts tell you where to look, not how long threads waited.

- `--counter-gate PCT` exits 3 when a counter got worse by more than PCT percent (points for a counter that is a
  percentage), when a kernel spills for the first time, or when neither the paired kernels nor the measured Metal
  scopes have a shared numeric counter. For example, ptxas registers and SASS-only instruction counts on the same
  kernel do not form a comparison. `--ci-gate` keeps judging times and rates only. The app's X-Ray diff has a box for
  each gate and lists the counters that moved.
- Kernels are paired by name or source hash. Mesa does not name shaders, so several of the same stage are paired in
  capture order, and only when both captures hold equally many. What could not be paired is listed as not compared.
- `coreglass xray --diff vulkan.log metal-analyze.json --compare` shows **Vulkan SPIR-V vs Metal AIR** for
  compiler statistics and a metal-xray AIR profile. After same-tool matches, it pairs unique kernel names, or
  the only kernel in each report. Occupancy moves in percentage points. Register pressure compares Vulkan
  allocation with AIR's live-register estimate in 32-bit units (two AGX half-registers, one VGPR or one NVIDIA
  GPR). Xe GRFs and counts of unknown width stay in native units with no delta. These estimates do not count
  toward either gate. Omit `--compare` for `kernel_counters.cross_backend` in JSON.
- Pipeline statistics do have names. For llama.cpp, no driver debug build or flag is needed:

  ```bash
  GGML_VK_PIPELINE_STATS=mul_mat llama-bench -m model.gguf 2> new.log   # every pipeline with mul_mat in its name
  coreglass xray --diff old.log new.log --compare --counter-gate 5
  ```

  llama.cpp prints the first executable of a pipeline. Intel's driver can build one per SIMD width;
  `fossilize-replay --enable-pipeline-stats stats.csv` lists them all. When two threads compile at once, llama.cpp's
  lines mix. Those pipelines are left out and named, because the log does not say which line belongs to which.

**Metal 4 AIR.** `coreglass xray --metal-air-cert kernel.ll --json` reports `units[].instruction_mix`
per kernel. It counts each directly reachable function once. SIMD-group matrix multiplies and Metal 4
`matmul2d` runs are separate fractions of the compute sites (ALU plus both matrix paths).
ALU/memory divides arithmetic, bitwise, comparison and multiply-add sites by loads, stores and atomics.
A vector instruction counts once. Matrix loads and stores count as memory, not matrix multiplies.

`coreglass xray analyze.json` uses the counts carried by `metal-xray` instead. Compile statistics show
matrix and tensor hits per entry-function basic block. These producer counts can include staging
and fold helpers per call; `mma_ops` already includes tensor hits. The loop ratio divides weighted ALU
ops (including conversions) by global and threadgroup loop loads and stores. Neither input measures time spent waiting:
threadgroup barriers mark potential stalls, including sites that may repeat in loops. Missing inputs or
zero denominators leave ratios unavailable. These metrics do not change the certification verdict.

`--validate` runs the structured contract behind that output (`coreglass/xray_schema.py`,
`coreglass/xray-schema/v1`): a saved `--json` report goes through the report contract and a bare receipt
through the per-receipt one, and every finding names its JSON path. Exit is 1 on an error (a missing section, a
`prov` or `share` outside its domain, a row whose `src` is not in `sources`, an inference the report never marked
`modeled`) and 0 with warnings only. `--json` prints the same verdict as machine-readable findings for a CI gate.

`coreglass xray model.litertlm` reads only the LiteRT-LM v1 header. For the
[Gemma 4 E4B Core AI layout](https://huggingface.co/KamilPyc/gemma-4-E4B-it-coreai/tree/main/recipe),
the ANE payload estimate counts the decoder and MTP drafter, not word tables, the drafter's
auxiliary model, vision, or alignment gaps. It's a file budget, not measured residency.
Supply your own matched decode rates (off, on) and resident bytes when available, for example:

```bash
coreglass xray model.litertlm --drafter-tok-s 20 27 --ane-resident-bytes 3000000000 --json
```

These example inputs give `1.35x`, not a benchmark of the linked model. Without measurements,
residency and speedup stay null. `litertlm[]` in the JSON report keeps system metadata,
section offsets, exact byte totals and ratios per file. Each entry can be saved separately
as a `coreglass/litertlm/v1` receipt; the app imports that snapshot instead of copying weights.

Recognized receipts (sniffed by content, any mix in one call):

| Producer | Receipt | What it contributes |
|---|---|---|
| LiteRT-LM | `.litertlm` or `coreglass/litertlm/v1` JSON | decoder, drafter, vision and support budgets, Core AI ANE footprint and paired drafter speedup |
| cuda-xray | `analyze --out` (`cuda-xray-analyze/1`) | per-kernel registers, spill loads/stores, local memory, occupancy and labeled heuristics; the SASS instruction census (global/shared load and store widths, async/TMA/PDL/atomics/SHFL by class, tensor-op and FP8 classes) with its narrow-global-load share; the occupancy cliff as headroom (registers to cut for another block per SM); `unavailable_fields` as evidence unknowns |
| cuda-xray | `ptxas -v` / `nvcc -Xptxas=-v` stderr and `cuobjdump --dump-sass` text | per-kernel registers, smem/cmem/lmem/stack, barriers, spill bytes and SASS instr/local-op counts |
| cuda-xray | `dossier --out` (`cuda-xray-dossier/1`) | SOL saturation per axis, max SOL %, gate status, verified app e2e share |
| cuda-xray | world model (`cuda-xray-world-model/1`) | per-attempt SOL headroom history and KEEP/REJECT verdicts |
| metal-xray | `analyze --output-format json` | AIR register/threadgroup/barrier proxies, modeled mem/compute/launch regime split; disjoint TG-SRAM peak/reclaimable, private alloca, PSO threads/TG cap (reflection), bank-conflict arrays and their padding suggestions, MMA/SIMD/Metal 4 tensor ops; loop/CFG shape, per-loop access classification and per-iteration byte volumes, barriers and atomics by space, the FP32/FP16/int/transcendental mix with shares; compile provenance and unspecialized-function-constant flags |
| cpu-xray | live receipt (`host` + `memory_probe` + `static_discovery`) | stream GB/s, MLP probe and the pointer-chase latency ladder behind it (ns/load per tier, producer cliff ratios); host topology, cache sizes and PMU availability; hotspot shares and Amdahl speedup ceilings; live `live_*` exec counters. A `static_scan` receipt ranks as `modeled` with no measured share — a source score is not CPU work |
| cpu-xray | `pprof` markdown report | per-function attributed/flat/cumulative sample % table (discovery evidence) |
| omarchy-mlx | decode A/B logs: `decode_steady.py`, or a script that starts it once per arm (`== decode 3 arm f load ...`) | ms, dispatches and submissions per token of each arm; the ratio of the arms by the medians and by the fastest runs. A run more than 2% over the fastest of its arm is flagged as slowed, with the load and chip temperature at its start. When such runs change which arm wins, the report says that there is no winner |
| Mesa AGX / Xe / RADV | driver stderr: `* shader:` stat lines (`AGX_MESA_DEBUG=shaderdb`; `INTEL_DEBUG=cs` dumps); `RADV_DEBUG=shaderstats` radv_pipeline.c blocks (`<name>:` + `*** SHADER STATS ***` + `Name: value` rows) | per-shader spills and register pressure in each ISA's own terms: AGX gprs, alu, uniforms, threads, preamble; Intel GRF registers, sends, cycles, compacted code size; RADV VGPRs and SGPRs kept apart, spilled registers, LDS, scratch, max waves and the ACO rows (VALU, SALU, VMEM, SMEM, latency, inverse throughput). ALU instruction share in headroom |
| Vulkan compute | `coreglass xray shader.spvasm` or `.spv` with `spirv-dis` on PATH. A `vulkan-compile-stats/1` pipeline can also carry assembly in `spirv` and its `subgroup_size`. | Static subgroup operations, control vs memory barriers and peak live SSA values per entry point. Lane fill uses the specified subgroup width or shows 32 and 64 as what-if cases. These are not measured occupancy, stalls or allocated registers. |
| llama.cpp | Vulkan perf logger: stderr with `GGML_VK_PERF_LOGGER=1` | GPU time per op on any Vulkan driver, GFLOP/s of each matmul shape, GB/s of matrix that one-row matmuls read (with the fastest shape next to it), and the most that the fixed cost of a dispatch can be. `--diff` compares the time per dispatch, so the runs can differ in length |
| llama.cpp, Fossilize | Vulkan pipeline statistics (`VK_KHR_pipeline_executable_properties`): stderr with `GGML_VK_PIPELINE_STATS=<name part>`, or the CSV of `fossilize-replay --enable-pipeline-stats` | the same counters as the row above, per named pipeline, for RADV, Intel, Honeykrisp (including AGX3 wait carriers, control-flow drains, loop CF drains, staging copies, and loop copies) and NVK; the register count for NVIDIA's own driver. A driver that reports no spills is listed as unknown, not as spill-free; other drivers are refused by name |
| coreglass | `vk-bottleneck` report (`coreglass/vk-bottleneck/v1`, `coreglass vk-bottleneck --emit`) | Honeykrisp / Vulkan Trace-vs-Physical-Bound bottleneck report correlating GPU traces (`MLX_OMARCHY_GPU_PROFILE`, `GGML_VK_PERF_LOGGER`, `HK_FRAME_ANATOMY`) and AGX2/AGX3 shader/pipeline stats against a hardware roof (`m5-max`, etc.): DRAM bandwidth and compute/NAX saturation, GPU busy/host gaps, workgroup grid starvation, and AGX GPR occupancy cliffs |
| omarchy-mlx | census `analysis-*.json` | per-kernel GPU-time shares, GPU busy fraction, host+submit share per token |
| omarchy-mlx | GPU profile stream (`MLX_OMARCHY_GPU_PROFILE=<path>`, NDJSON) | one GPU span per Vulkan dispatch: time per kernel, GPU busy share of the trace, host cost of begin / submit / join. FLOP/s of the prefill matmuls by shape and weight GB/s of the one-row decode matmuls, each as a range where the buffer sizes leave the shape open. Dispatches whose start and end tick are equal, with the evidence for the time they took: recent Honeykrisp profiles have this for the first dispatch of every submission, so the GPU looks idle while it works. For the EXL3 GEMV: GB/s of trellis per call, with a chain of K-slabs as one read, and the workgroups for each compute unit. For the fused sandwich RMSNorm: time per boundary. The share of GPU time in dispatches with fewer workgroups than the GPU has compute units (RX 9070, RX 9070 XT, Arc Pro B60, RTX 5060 Ti) |
| omarchy-mlx | `scripts/exl3_kslab_ab_bench.py --out`, `scripts/rms_norm_sandwich_ab_bench.py --out` | K-slabs against a single pass, judged by the noise of the control shapes, and whether the single pass loses read rate above the slab limit at all; the fused norm against the separate ops. Medians come from the samples |
| metal-xray | `timeline.jsonl` (`sushi.timeline.v1`) | GPU dispatches by kernel, CPU, SSD and memory lanes. A `gpu.pass` counts only outside its dispatches; `gpu.wait*` and `gpu.idle` are shown but are not busy time |
| metal-xray, Perfetto | Chrome trace JSON (`stream.pftrace.json`, `{"traceEvents": [...]}`) | spans per process or category |
| cuda-xray | `profile --out` (`cuda-xray-profile/1`) | per-kernel time, GPU busy share, idle gaps, SOL per kernel, launches/s against the DRAM roofline floor with the achieved bandwidth and the extra bytes read, dominant warp stall with the stall-to-transform hint, L1/L2 hit and DRAM bytes |
| cuda-xray | app wall receipt (`cuda-xray-app-wall-receipt/1`) | verified wall time of a whole process, outside and inside it |
| cuda-xray | `analyze-trace --out` (`cuda-xray-trace-analysis/1`) | hotspots with their share and source match |
| omarchy-ane | resident decode `timings.tsv` (`qwen_m2_decode.py`: prompt, step, program, CALL wall ms, exec ms) | per-CALL device exec against the host round-trip around it, per-program exec, steps/s with the host round-trip removed as the ceiling |
| omarchy-ane | `ane-run --time` log lines, `--time-raw` file, `omarchy-ane.parakeet-encoder-islands.v1` receipt JSON | per-call ANE exec time: median, p99, tail and drift flags, calls/s headroom; encoder-islands: per-variant encoder wall + summed ANE exec_ms, submission counts, hidden/transcript divergence flags |
| omarchy-ane, aurora | `ane_timeline` / `agx_timeline` debugfs ring dump (`sudo sh -c 'cat …'`, lines `seq submit_ns start_ns end_ns tasks rc [tmst [aux]]`, newest first; one device per dump) | three timeline rows per ring: exec (start to end), dispatch (submit to start, the in-driver submit path), and the host gap between calls (end to next submit): busy share of the ring window, median/p99 of each, dispatch share of a call, wrap and rc != 0 flags; exec time per ANE clock level when the driver prints the `aux` column |
| linux-aurora, omarchy-ane | `agx_stats` / `ane_stats` sysfs dump (the producer-contract `key value` lines: `busy_ns`, `jobs`, `pstate`, `power_mw`, `util1..4`, `dvfs_level`, `boost_held`) | cumulative engine busy + completed jobs, performance state, firmware power and utilization gauges, ANE clock level and CPU boost; an unidentified-engine flag when the shared keys name no device; `--diff` two dumps for the busy delta |
| mil-hwx-compiler | `h13_run_linux.py --benchmark-json` | ANE submit time against host transfer and readback, per program |
| mil-hwx-compiler | `--dry-run` plan JSON, `compiled target=…` lines, ANEC and ANEP package manifests | ANE compile counters: artifacts, programs, task descriptors, program/constant/scratch bytes, surface bindings and logical/allocated bytes, driver slots. Plans and ANEC manifests also show MIL fusion and SRAM/DMA diagnostics (below). |
| coreglass | `hawkeye-check` receipt (`coreglass/hawkeye-check/v1`) | naive vs optimized kernel speedup plus the cell's profiler counters; verdict recomputed from the matrix |
| coreglass | `attunekv --emit` receipt (`coreglass/attunekv/v1`), or the handoff event itself (`coreglass/attunekv-event/v1`) | AttuneKV handoff: message positions to recompute, KV bytes to keep, output change of the eviction, tokens to forward, and coverage of later attention against the best choice in hindsight |
| neuralsplice | JSON lines of `tools/attune_hf.py` | measured handoffs against a full prefill: KL, changed and right replies per arm; flags an arm that a random choice matches, missing cases, and a splice that does not give the full prefill |
| cuda-xray | `llmprobe --out` (`cuda-xray-llmprobe/1`) | paired ABBA endpoint probe: per-arm decode tok/s, TTFT and wall medians, primary-metric verdict and refusal/parity/drift flags |
| cuda-xray | `pick --out` (`cuda-xray-pick/3`) | palindromic ABBA variant pick: per-candidate paired speedup vs baseline with significance, winner verdict and refusal flags |
| cuda-xray | pick cache `pick.json` (`cuda-xray-pick-cache/3`) | per-SM index of cached pick winners |
| cuda-xray | `diff-test` receipt (`cuda-xray-diff-receipt/3`) | parity outcome, pick eligibility and bug-category flags for a variant set |
| cuda-xray | `tile-ir --out` (`cuda-xray-tile-ir/1`) | Tile IR / cubin visibility: per-kernel Tile IR provenance, target-SM coverage, registers/spill/SASS footprint per cubin entry |
| cuda-xray | `safe-kernel --out` (`cuda-xray-safe-kernel/1`) | safe-kernel gate: zero-spill cubin and cuBLASLt output parity verdicts (derived fail-closed when unreported), parity margin and share of cuBLASLt throughput |
| metal-xray | `shader-profile` report (`{"kind": "shader_profile"}`) | per-kernel GPU seconds and shares measured by the shader profiler for a launched process |
| metal-xray | `dispatch-profile` receipt (`metal_xray.dispatch_profile.v1`) | per-kernel GPU time and share from a dispatch swizzle, static threadgroup SRAM against the chip's pool, threadgroups per dispatch against the GPU cores, and the under-filled-grid warning |
| metal-xray | `stream-xray` report (`{"kind": "stream_xray"}`) | a window's critical path — GPU busy vs SSD/CPU stall shares — plus SSD read bandwidth against the NVMe ceiling, top GPU events, Metal 4 kernels and findings |
| Instruments | `xcrun xctrace export` XML of the `metal-gpu-counter-intervals` table | Apple GPU counters over time: Neural Accelerator (NAX) throughput, register pressure and occupancy. Counts only compute work when the file also holds `metal-gpu-intervals` |
| Xcode Metal debugger | counter table exported as CSV | the same counters per encoder, so each encoder gets its own limit |
| gpudebug (macOS 27) | JSON `{"counters": {"<group>--<counter>": {"average", "min", "max", "unit"}}}`, optional `shader` and `frame` | the same counters for one captured dispatch, plus registers and spilled bytes |
| optbench | `optbench_apple_eval.py --out` / `optbench_v5_eval.py --out` receipt JSONL (`dataset` names an `OptBench*` suite) | solve count and rate, per-tier token spend and wall time, the failed-task share of a run's tokens as headroom, and a flag for parity-exact candidates that missed the speed floor |
| any tracer | per-rank launch list (`coreglass/splitk-trace/v1`) | ordered kernel launches per TP rank; flags a memset-class launch immediately before a split_k>1 GEMM (the autotune injection signature) and whether every rank shows it (TP-consensus) or only some (divergence) |
| omarchy-mlx | stderr capture with `SDPA-ONEDISP refuse=` lines (`MLX_OMARCHY_SDPA_ONEDISP=1` + `MLX_OMARCHY_SDPA_ONEDISP_DEBUG=1`) | per-clause refusal census for the one-dispatch decode-SDPA gate, with the gate-value signature behind each veto |

**Apple ANE MIL fusion and spills.** `coreglass xray plan.json manifest.json` groups programs by
`operation`. In a chain, `tasks` counts descriptors, not source ops: one tiled matmul can have several.
`fused` lists consumer **result names**. If an enriched receipt also gives `fusedOps` (an ordered list
of operation names per program), xray shows the sequence. Missing fusion data does not mean zero fusion.

- A tensor written by one program and read by another is a candidate for fusion. The DMA estimate
  counts `logicalBytes` once per write and read binding, including fan-out. Padded `allocationBytes`
  are separate. Neither these sizes nor scratch workspace prove a spill.
- Optional `sramBytes` above a positive `sramBudgetBytes` (program override or receipt default)
  flags **risk**. Only `dmaSpillBytes` reports a spill. It is not added to `dmaReadBytes` or
  `dmaWriteBytes`. Each byte total requires complete counts; xray assumes no chip-specific budget.

**Apple GPU counters (M5 Neural Accelerators, register pressure, occupancy).** Instruments records
nothing unless a counter set is chosen: in Recording Options pick *Performance Limiters*, save it as a
template, and record with that template.

```bash
xcrun xctrace export --input run.trace --output counters.xml \
  --xpath '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-counter-intervals"]'
coreglass xray counters.xml                            # what limits this kernel
coreglass xray --diff before.xml after.xml --compare   # what limits it now, and what moved
```

`gpudebug` prints one counter at a time, so that JSON is assembled from its per-counter statistics.
On G18, X-Ray also exposes the difference of matching per-unit limiter and utilization counters as
points of the unit's peak. Compiler register counts and register-pressure influence are separate from
bank-conflict events. If the producer supplies `register_file_bank_conflicts` or
`threadgroup_memory_bank_conflicts` with an explicit count/event unit, the reported average is shown
in the corresponding domain. Unavailable bank counts are not inferred or substituted with zero.

- A *limiter* counts the time a unit was busy or stalled, a *utilization* only the work it did. The
  difference is the stall. A high Neural Accelerator limiter with a small stall means the matrix units are
  fed. A large stall means they wait for data.
- A *pressure influence* says what lowers occupancy: registers, L1 or memory. Spilled bytes with a zero
  register influence are not what limits occupancy.
- Low occupancy alone is not a problem: matrix kernels on an M5 run near 17%.
- `--diff` marks only NAX utilization, pressure influences and spills as better or worse. `--ci-gate`
  still judges times and rates, never these percentages.
- The cut-offs (5% influence, 10% limiter, 10-point stall) are heuristics from published M5 profiles.

A timeline row has the span count, the time covered by spans (overlap counts once), the window from first start to
last end, and the median and p99 span. The omarchy-mlx stream follows the rule of that project's own analyzer: on
Honeykrisp a dispatch that follows another in its submission runs from that one's end to its own end.

GPU ticks in an omarchy-mlx stream become time only through the stream's `period_ns` (Vulkan `timestampPeriod`),
which differs per driver. A stream without a usable `period_ns` gets no GPU spans. A stream with two or more joined
submissions is checked against the host clock: the GPU time between the last ticks of the first and last joined
submissions must fit what the host clock allows, from the later submit minus the earlier join return to the later
join return minus the earlier submit. Queued or late-joined work only widens that window, so it never fails a
correct period. More than 2x outside it, the first flag of the report names the period the host clock implies. GPU
busy time longer than the profiled host window is flagged as impossible.

`coreglass doctor [target]` (alias `probe`) lists each profiling backend as live, partial or absent on a target,
the missing piece for a partial one, and the capture command for a live one. It runs the read-only `hosts`
preflight; `--json` prints the table for scripts. On a Mac it names the chip and reports Metal, the ANE and any
MoltenVK driver; none of them has to be installed.

In a terminal, `coreglass xray` prints aligned tables fitted to the window (`--top N` rows each) and a kernel
timeline: one row per kernel, showing when in the captured window it ran. A receipt that holds only totals shows
"not captured" there. A pipe or `-o report.md` still gets the full markdown; `--term` forces the tables.

`coreglass xray --context-meter MODEL` draws a memory bar for a GGUF file or a safetensors directory: weights plus
an F16 KV cache of `--context` tokens (default 8192) against this machine's memory, and the largest context that
fits. On macOS the limit is `iogpu.wired_limit_mb` when it is set, otherwise the GPU limit Metal reports, which is
lower than total RAM. Elsewhere it is total RAM. `--memory-gb` checks another machine. Exit code 1 means it does not
fit; 2 means it cannot tell (unknown KV size or weights of unknown type).
In the app, the **Speed and memory of a model** screen has this meter, and the speed limits of `roofline --model`.

For a GGUF file the KV cache follows what each layer keeps, by the rules of llama.cpp. A layer with a sliding window
keeps its last tokens only, and a recurrent layer keeps a state of fixed size and no KV cache. The banks are listed. A
window that coreglass does not know is named in the assumptions, and every token is counted then.

To find which cache layer to keep at higher precision, run
`coreglass locate-error ref.json quant.json --json`. Capture the same named **post-residual**
checkpoints in both runs. In the quantized trace, add `quantized_nll` with the teacher-forced
mean negative log likelihood for each prompt. For each layer, rerun the same targets with only
that layer's keys or recurrent state restored and record `restored_nll`. Use 32 prompts for
calibration. This single-prompt example shows the format:

```json
{"layers":[{"name":"key.3","values":[2,1]}]}
```

```json
{"quantized_nll":{"p1":2.1},"layers":[{"name":"key.3","values":[2,1.1],
 "restored_nll":{"p1":1.9},
 "direction":{"head_dim":2,"query_dot_direction":1,"key_error_parallel":[0.2,-0.1]}}]}
```

`kv_restoration` ranks layers by mean loss reduction per prompt. A negative gain means
restoration hurt. The report also shows squared error divided by reference energy. For
one attention head, optionally supply the query and each token's key error projected
onto the same unit direction (the normalized mean key). The report gives the population
variance of their products scaled by `1/sqrt(head_dim)`. Omit `direction` for recurrent
states. Neither score changes the first divergence or the `--fail-on-regression` verdict.

For GLM-5 to GLM-5.4 the config alone is enough. `hf:OWNER/NAME` fetches that one file and no weights:

```sh
coreglass xray --context-meter hf:zai-org/GLM-5.4 --context 1048576 --memory-gb 1024
```

```text
  █ weights    726.64 GiB
  loop       78 stored layers, 106 layer passes for each token: layers 26-53 run 2 times on one copy of their weights
  ▒ KV cache    93.00 GiB  (93.0 KiB/token, modeled)
         56.25 GiB  prelude and coda, 50 layers
         31.50 GiB  loop cycle 1, 28 layers
          3.94 MiB  loop cycle 2, 28 layers, last 128 tokens only
          5.25 GiB  index keys, 21 layers
        124.50 GiB  in total if the runtime keeps every token of every cycle
```

GLM-5.4 is a Loop Transformer. A looped layer counts once in memory and once for each cycle in the weights that a token
reads. Its first cycle keeps the whole KV cache. A later cycle reads that cache again and adds a window of its own. A
path to a `config.json` works too, and `roofline --model` and `fused-pass model` take the same names. Other model types
are refused: their shapes are not known from the config.

For a GGUF model that `gguf-split` wrote in parts, name any one of them. All parts are read, and a missing one is an error.

`--json` prints the report dict (`coreglass/xray-report/v2`: `attribution`, `headroom`, `timeline`, `compile`,
`flags`, `skipped`, `evidence` — an anti-fabrication envelope of `observations` / `inferences` / `unknowns` /
`limitations`: raw receipt facts, modeled rows, things the parser saw but cannot interpret (unmodeled GPU/ANE
opcodes print verbatim, never guessed), and truncation or analysis-not-run bounds); `--bundle out.json` also writes a `coreglass/v1`
bundle of the headroom rows so `coreglass build` renders them as findings. `-o file` writes the report to a file.
`--diff BEFORE AFTER` diffs two receipts - or two saved `--json` reports - side by side
(`coreglass/xray-diff/v1`): attribution rows ranked by absolute value delta with a regression/improvement
direction tag, share shifts, rows new or removed between the runs, and per-unit value totals. `--top N`
bounds each list; `--compare` prints the diff as a markdown table instead of JSON.
`--ci-gate PCT` exits 3 when the worst `regression` row grew more than PCT percent of its
before value — the RSI-1/CI red flag on a speedup loop. The gate is evaluated over all diff
rows before `--top` truncation. A matched row counts by the adverse move as a percent of its
baseline (a 0→nonzero move counts as infinite, direction-aware so rate drops trip it too).
`new`/`removed` rows are listed in the diff for review but never trip the gate: they have no
matched baseline to measure a percent against, and kernel renames would read as infinite
regressions. `changed` and `improvement` rows never trip the gate either.
On metal-xray receipts the diff also names the compile-shape cliffs behind a regression
(Workbook #359, quench transfer): an explicit `register spill` counter appearing or growing, a
`PSO max threads/TG` drop (metal-xray's own register-spill occupancy cliff), a threadgroup-SRAM
growth that crosses an Apple7/8 residency tier (4/3/2/1 TGs/core at 8/10.9/16/32 KiB), and a
`shader code size` cliff (≥4x and ≥32 KiB — the quench kernel whose fix landed as the
mirror-image cliff: 217 KB code / 2,928 B spill → 6.6 KB / 0 spill). Each alarm is a diff row
under `alarms` (CLI JSON and markdown, the app's diff view) with its cause named, and a matched
alarm re-tags its delta row as that regression so `--ci-gate` trips on the shape, not just the
milliseconds. Shape rows are paired by kernel name; duplicate observations of the same metric
for one kernel and rows without a kernel name are listed as unchecked, not treated as cliffs.
Older saved reports without kernel names on their shape rows can be re-ingested from the original receipts.
An improvement cliff never alarms.
`xray --audit-weights DIR` is a zero-GPU weight audit, not a receipt parse: it SHA-256s every
weight artifact under DIR (safetensors shards, bin/ckpt/pt/pth/gguf blobs, the safetensors index),
honors git-LFS pointer files by their promised `oid sha256` instead of hashing the stub, and audits
the W_E/W_U control boundary — per-row L2 norms of the embedding and unembedding matrices plus
sibling-row cosines between them, scored with a median/MAD robust z (rows stream from the
safetensors, so multi-GB shards need no big allocation; `--audit-z`, `--audit-cos-z`,
`--audit-cos-abs` tune the thresholds). `--audit-baseline DIR_OR_MANIFEST` diffs the digests against a
second model dir or a saved `coreglass/weights-manifest/v1` (`--audit-emit-manifest` writes one).
Clean-room: standard library only, F64/F32/F16/BF16/int dtypes.

`--summary` prints the ranked bottleneck view instead (`coreglass/xray-summary/v1`), bounded by `--top N`
(default 10): the top attribution
shares, the largest headroom factors, and the busiest device tracks, each tagged with the receipt that produced
it — the shape an agent or script asks "what is the bottleneck" in.
On Apple Silicon, `coreglass xray ane_stats vulkan-trace.json --summary` keeps the ANE `power_mw` gauge as a
measured `mW` row and the Vulkan GPU spans as timeline/headroom rows in that same JSON. A Vulkan trace carries no
power samples, so xray never invents watts for it; only the driver-stats receipt supplies the ANE power row.
Every row carries `prov` (`measured` for parsed counters, `modeled` for derived headroom with the rule stated) and
`src`. Unrecognized files are listed under "Skipped", never guessed at.

A `coreglass/hawkeye-check/v1` receipt (naive vs optimized kernel times plus the profiler counters that prove a
strategy engaged) ingests as `hawkeye:check`; when the receipt names a matrix cell the verdict is recomputed from
its numbers, never taken from the receipt's own flags.

### Compare Vulkan decode and 32K prefill without a build

```sh
gfxrecon-convert --format jsonl --output run.jsonl run.gfxr
python3 -m coreglass xray --vulkan-decode decode.json --json
```

Use an existing GFXReconstruct capture and converter. Coreglass reads the
[JSONL export](https://github.com/LunarG/gfxreconstruct/blob/dev/tools/convert/README.md)
with Python alone. Drop `--json` for a table. The first run sets the speedup baseline.

Example manifest (demo data, not a benchmark):

```json
{
  "workload": "same device, model, quantization, context, and batch",
  "runs": [
    {
      "engine": "omarchy-mlx", "decode_tokens": 64, "decode_seconds": 8,
      "trace": {"file": "run.jsonl", "submit_blocks": [1200, 1620]},
      "bandwidth": {"dram_bytes": 400000000000, "peak_gbps": 200},
      "prefill": {"tokens": 32768, "seconds": 8, "gpu_busy_seconds": 5,
                  "trace": {"file": "run.jsonl", "submit_blocks": [20, 1199]}}
    },
    {"engine": "SandRunes", "decode_tokens": 64, "decode_seconds": 2,
     "prefill": {"tokens": 32768, "seconds": 4, "gpu_busy_seconds": 3}},
    {"engine": "TensorFold", "decode_tokens": 64, "decode_seconds": 2.5,
     "prefill": {"tokens": 32768, "seconds": 5}}
  ]
}
```

Use steady decode totals, with prompt processing and warmup excluded. Match the
workload across engines. Trace files are relative to the manifest. Give the
first and last decode submit block `index` (inclusive), not `sub_index`. Start the
capture early enough to include every command-buffer recording used by those
submits. The window must not include unrelated GPU work. Coreglass counts one
op per submitted dispatch and one barrier per `vkCmdPipelineBarrier[2][KHR]`
call, including repeated submissions and secondary command buffers. It does not
count workgroups, barrier descriptors, or GPU stall time.

Supply DRAM bytes read plus written over the measured decode interval and a
bandwidth ceiling for the same device. Effective GB/s is bytes per wall second
divided by one billion. Efficiency is effective GB/s divided by the ceiling.
Values over 100% are not clipped: check that the byte counters and ceiling use
the same scope. Omit `trace` or `bandwidth` when not captured; the report shows
those columns as missing. Counts and bandwidth identify differences, not how
much time each difference caused.

For 32K prefill, add a `prefill` object per engine: `tokens` must be exactly
32,768 prompt tokens, and `seconds` is measured prefill wall time for that one
prompt, excluding startup, warmup and decode. Match batch, prompt/cache state,
and the rest of the workload across engines. Optional `trace` and `bandwidth`
use the same fields as decode but must cover only that prefill window.

Optional `gpu_busy_seconds` is the **union** of device-busy intervals clipped
to that same prefill window; do not sum overlapping intervals or use TTFT.
When both runs supply it, the report splits each signed wall-time gap
(candidate minus baseline) into time covered by those intervals and remaining
wall time. The remainder is not necessarily host time. Missing prefill stays
missing; if the first engine lacks prefill evidence no other engine is
promoted to baseline.
## Remote weight inspection

`coreglass tensor-xray` inventories tensors in Hugging Face Safetensors and little-endian GGUF v2/v3 files.
Pass a `.safetensors.index.json` file to compare a checkpoint or LoRA adapter across all its shards.
Coreglass reads headers with HTTP byte ranges and refuses a server that returns the whole weight file.
Add `--against REV` to compare tensor names, shapes, dtypes, and metadata across revisions.
`HF_TOKEN` can authenticate the initial Hugging Face request, and air-gapped mode blocks the command.

```sh
coreglass tensor-xray OWNER/REPO model.safetensors --revision main --against candidate --json
```

Install the `tensor-xray` extra (`pip install -e '.[tensor-xray]'` from this checkout) for optional NumPy sampling.
`--tensor NAME --sample-values N` reads a bounded prefix from that tensor, not the checkpoint. For a diff, the shapes
must match; `--against-file` and `--against-tensor` can name the matching tensor in another file. Sampling supports
Safetensors F64/F32/F16/BF16, integer and bool dtypes, and GGUF F64/F32/F16/BF16, integer, Q4_0, Q4_K and Q8_0 tensors.
It compares stored order and cannot detect changes beyond the sampled prefix. For LoRA, select a stored factor
such as `proj.lora_A.weight`; the command does not reconstruct the merged update.

## Eval receipts

`coreglass eval` scores how far inference work sits from its roofline and whether a long stream keeps up —
the two numbers a dynamic swarm controller scales on. Any mix of three inputs in one call:

```sh
coreglass eval roofline.json xray-report.json            # offline: score saved receipts
coreglass eval --stream captures/step.json --json        # + streaming RTF buckets and VRAM drift
coreglass eval --host m2max --json                       # run the host's configured LLM probe, isolated
```

Every scored row is `y` (a measured value) against `y*` (its roofline ceiling: the Proofline latency floor, or
an X-ray headroom ceiling). The receipt names each row's `distance = y - y_star`, signed by `sense`: cost rows
(latency) sit at or above the floor, share rows (utilization) at or below the ceiling, so a negative share
distance is unspent budget, not a regression. `NANOCLIMB_SCORE` collapses the rows for scaling:
`100 * mean(clamp(y*/y, 0, 1))` for cost rows, `y/y*` for share rows — 100 means every row is on its roofline.
It is a provisional repo baseline (the workbook's named research dossiers are not in
`docs/research/dossiers/` yet); scale on the per-row distances, not the score alone.

`--host NAME` goes through the same gates as `coreglass run` (preflight, held GPU lock, load refusal) and runs
the host's configured LLM probe steps under the host's `gpu_lock`. `--stream FILE` scores a saved step receipt
(the llmstep/servestep stdout line with `token_unix`); llmstep also records a per-token `mem_gb` series when
the MLX build exposes the metal counters. Streaming counters (`coreglass/streaming/v1`) bucket the stamps into
`--bucket-s` windows (default 60 s) and report `rtf = gap * R` per bucket (`--realtime-tok-s`, default 10
tok/s) — p50/p95 over buckets, overall including idle gaps — plus VRAM drift counters against the first memory
sample. RTF <= 1 keeps up with real time; an `rtf_overall` well above the bucket values names a stall the
per-minute buckets hide. Unscoreable receipts land in `skipped` with a reason; the score of zero rows is
`null`, never zero. When no row was scored and there is no stream, the command prints that receipt and exits `2`.

## Hawkeye matrix

`coreglass/hawkeye` ships the Hawkeye unit-test matrix (after Tschand et al., "Hawkeye: Hardware-Aware GPU Kernel
Optimization with Minimal Supervision", NeurIPS 2026): ten recurring kernel-optimization strategies crossed with
the chips the fleet profiles — NVIDIA SM120, AMD RX 9070 (RDNA4), Intel Arc Pro B60 (Xe2), and two Apple Borealis
SKUs. Each cell under `coreglass/hawkeye/matrix/<chip>/<strategy>/` pairs a naive kernel (the strategy's floor)
with an expert reference kernel, a `config.json` naming the profiler metric that proves engagement plus the
expected gain, and a `guide.md` on the protocol.

```sh
coreglass hawkeye list                     # chips x strategies coverage table
coreglass hawkeye show nvidia-sm120 mma-unit
coreglass hawkeye validate                 # every cell's config + files
coreglass hawkeye check nvidia-sm120 mma-unit check.json   # score a receipt
```

Cells are `status: reference`, `verification: unverified` until someone runs them on the chip — the matrix never
claims a run it did not have. The app shows the same grid under **Hawkeye** (`k`), including a receipt scorer per
cell. `coreglass xray` ingests the same `hawkeye-check` receipts.

## Integrity guards

`coreglass guard` runs the checks that catch claims and packages a profiler summary never sees:

```sh
coreglass guard recompiles model.py dynamo.log --limit 8 --emit tcr.json
coreglass guard iso claim.json
coreglass guard quant-manifest manifest.json
coreglass guard spec-cliff sweep.json        # Workbook #179
coreglass guard ne00 widths.json             # Workbook #179
coreglass guard dflash-copy trace.json       # Workbook #179
coreglass guard vulkan-ts profile.json       # Workbook #181
coreglass guard gdn-split case.json          # Workbook #181
coreglass guard spark-sync receipt.json      # Workbook #181
coreglass guard fp16-promote k.metal         # Workbook #186
coreglass guard vision-enc config.json       # Workbook #186
coreglass guard kv-bf16 receipt.json         # Workbook #179
coreglass guard moe-war trace.json           # Workbook #181
coreglass guard affine-scale spec.json       # Workbook #186
coreglass guard spde manifest.json           # Workbook #183
coreglass guard bench-card card.json         # Workbook #216
coreglass guard license-lint manifest.json   # Workbook #216
coreglass guard sycl-prof src/               # Workbook #217
coreglass guard spec-ctx report.json         # Workbook #217
coreglass guard staging-reset receipt.json   # Workbook #218
coreglass guard slc-rotation receipt.json    # Workbook #359 (or --weight-bytes to plan)
coreglass xray --audit-gguf q2.gguf q3.gguf  # Workbook #180/#183
```

A guard exits 0 when it is clean, 1 on a finding, and 2 when it cannot judge: a file that it cannot read, a receipt without
the fields that it checks, or folders without a source file.

- `guard recompiles` is the torch.compile integer-attribute recompile-storm detector. On `.py` source it
  flags `self.<attr> <cmp> <int>` inside `torch.compile`'d functions and `nn.Module` methods — dynamo
  specializes on the attribute value, so each distinct int costs a recompile (the `self.layer_idx == 0`
  pattern that collapses a compiled model to eager speed; the fix is a boolean flag set once). On a
  dynamo recompiles/guard-failure log it flags code objects at the recompile limit and names every
  integer-attribute guard. `--emit` writes a `coreglass/torch-compile-report/v1` receipt for `xray`.
- `guard iso` checks a speedup-claim record (`baseline`/`candidate` or `arms`, each with `tokens` and
  optional `wall_s`/`wall_ms`). An iso-token comparison with no wall-clock parity fails, as does a
  claim whose realized wall-clock throughput falls short of the advertised speedup.
- `guard quant-manifest` verifies a selective-quantization manifest (`layers`/`tensors` rows or a flat
  `name: dtype` map): FP8/INT4-family dtypes on conv projections, candidate selectors or norms are
  violations, a protected tensor with no dtype is unverified, and an empty manifest fails closed.
- `guard ptx` is the TensorLean static bug-pattern gate for CUDA source and PTX — a sub-second
  pre-merge scan covering the three sm_120/sm_121 hazard classes from the `lean/PtxSem` model:
  signed 32-bit index/stride arithmetic feeding addressing (`mul.lo`/`mad.lo` wrap at 2^31, the
  `token * kv_stride` failure at 1M context); async-proxy pairing hazards (`tcgen05.mma`/`cp` with no
  `tcgen05.commit`, `alloc` without `dealloc`, `cp.async.bulk`/`st.bulk` without
  `commit_group`/`wait_group`, `complete_tx` copies issued before `expect_tx`, mbarrier waits with no
  producer, generic-proxy stores feeding async-proxy reads without `fence.proxy.async`, and
  `elect.sync` mixed with `%laneid` election); and boundary checks (division by an unguarded
  KV/sequence bound, unaligned scale buffers on vector/bulk paths, KV dereference with no
  empty-context check). `--emit` writes a `coreglass/ptx-gate-report/v1` receipt.
- `guard spec-cliff` reads a B=1..16 spec-verify sweep (`{"batch": B, "ms": T}` rows) and flags
  the first draft width whose verify-pass wall time regresses ≥15% over the fastest smaller
  width — verify should hold ~flat while the pass stays parallel; missing widths fail closed.
- `guard ne00` reads a kernel width sweep (`{"ne0": N, "ms"|"tok_s"}`) and flags widths below
  the top alignment class (ne0 % 256) that run >20% slower per element than the interpolated
  aligned baseline — the width where a kernel leaves its vector path.
- `guard dflash-copy` is the DFlash prefill host-copy canary: any `memcpy`/`h2d`/`d2h` trace
  event overlapping the marked prefill window (or tagged `phase: prefill`) is a serialization
  finding — prefill must stay on-device.
- `guard vulkan-ts` is the Mesa Honeykrisp/KosmicKrisp timestamp guard: query pools must stay
  below 4096 queries, and zero or duplicated timestamps are pool-wrap evidence that requires a
  recorded per-dispatch command-buffer fallback to keep timings trustworthy.
- `guard gdn-split` verifies Gated-DeltaNet split invariance: outputs at ≥2 distinct split
  factors must be bitwise identical (a `ulp_bound` relaxes to ULP distance).
- `guard spark-sync` flags DGX Spark (GB10) receipts missing `CU_CTX_SCHED_BLOCKING_SYNC` —
  asynchronously retired launches make wall timings undercount.
- `guard fp16-promote` scans MLX/Metal source for the #186 promotion class: fp16/half
  scale declarations multiplying into fp32 accumulators (`fp16-scale-in-fp32-acc`) and
  per-element scale promotes inside accum expressions (`per-element-scale-promote`).
- `guard vision-enc` verifies the vision encoder carries `use_ij_pos_encoding` (or an
  explicit `pos_encoding: ij`) — a missing flag silently falls back to learned 1-D
  positions and scrambles patch coordinates; no vision section fails closed.
- `guard kv-bf16` is the sm_120/sm_121 verify-path KV dtype check: KV must stay bf16 —
  fp16 loses mantissa, fp8/int loses verify parity; a missing field fails closed.
- `guard moe-war` reads a MoE trace (`{"events": [{op, buffer, t0, t1, queue}]}`) and
  flags expert-buffer writes that follow an in-flight read with no barrier — the
  KosmicKrisp write-after-read hazard class.
- `guard affine-scale` is the #186 bf16-vs-fp16 affine-scale detector: a scale/bias
  dtype mix, or a bf16 scale feeding fp16 weights, re-interprets the exponent split
  silently; a missing `scale_dtype` fails closed.
- `guard spde` is the #183 sub-4-bit SPDE safety check on tensor manifests: prompt-
  critical tensors (embeddings, norms/head, attn K/V) below the 4 bpw floor — or with
  no readable bpw/type — are flagged; an empty manifest fails closed.
- `guard bench-card` enforces #216 benchmark discipline on a card JSON (or
  `{"cards": [...]}`): decode throughput must be separated into cold fresh-prose vs
  reused/edit decode — a bare undifferentiated `decode_tok_s` fails — and every card
  must disclose `lookup_corpus: none|public|private` so a retrieval-assisted number
  can never pass as a pure model number.
- `guard license-lint` is the #216 license provenance firewall: it reads license
  strings, `{name: license}` maps, or `{"models"/"dependencies": [...]}` manifests
  and flags AGPL-3.0 (network copyleft), LGPL-3.0 (weak copyleft), MITNC-1.0
  (non-commercial rider), and the Mistral-MaaS family of non-OSI
  research/non-production terms. Entries with no declared license fail too.
- `guard sycl-prof` is the #217 SYCL profiling lint: `enable_profiling` queue
  properties (in-order queues get the stronger finding — Level Zero V2 appends
  timestamp commands to every launch on the hot path) and `get_profiling_info`
  reads are flagged in `.cpp/.cc/.cxx/.hpp/.hh/.h` sources; a `coreglass: allow`
  comment suppresses a deliberate profiling build.
- `guard spec-ctx` is the #217 report-field check on a report JSON (or
  `{"reports"/"cards": [...]}`): decode must be labelled plain vs speculative —
  a bare `decode_tok_s` fails and a speculative number without a paired plain
  baseline fails — and every report must quote both `context_configured` and
  `context_filled` (nested `context: {configured, filled}` accepted); a bare
  `context` count fails, and filled > configured is impossible.
- `guard staging-reset` is the #218 Strata v0.2.36.1 regression check: a receipt
  with a prompt ≥ 8192 tokens must record an explicit staging-slot reset (a
  non-zero `bytes_after_prompt` means the slot was not drained) and post-prompt
  decode must hold within 10% of the pre-prompt baseline — the un-reset slot
  silently degraded post-long-prompt decode.
- `guard slc-rotation` is the #359 hot-cache guard (quench transfer): a decode
  microbenchmark that re-reads one weight buffer every pass runs SLC-resident
  and reports cache bandwidth as tok/s. A receipt must declare
  `weight_buffer_rotation` (`buffers` ≥ 8, `weight_bytes`, `slc_bytes`)
  whose rotated footprint exceeds the SLC, or it fails closed.
  With `--weight-bytes B [--buffers N] [--slc-bytes S]` it plans the rotation
  instead of gating a receipt.
- `guard macos-thermal` also runs the #359 pre-rep abort guard: a sample in the
  `serious` or `critical` NSProcessInfo thermal state (or a thermlog row that
  shows one mid-run) fails the guard — a benchmark that starts throttled must
  be aborted, never recorded (`--abort-at N` moves the threshold; the daily
  ledger's macOS reference already aborts such reps before they run).

`xray --audit-gguf` is GGUF header intake + quant audits with no GPU and no weight reads —
the v2/v3 header (metadata KV + tensor infos) is parsed with the standard library alone
(Workbook #180/#183, ISTA GSQ-RCO). A model in parts (`-00001-of-00009.gguf`) is read whole,
whichever part is named:

- every tensor whose `ne[0]` is not a multiple of the 256-wide K-quant block is flagged —
  it can only run at a reduced/fallback type;
- across several files of one model ordered by measured average bpw, every shared tensor must
  be monotone non-decreasing in bits — a higher-budget file silently demoting a tensor is the
  IQ3_XXS prompt-injection regression class;
- K/V projection tensors (`attn_k`/`attn_v`/`attn_kv`/`k_proj`/`v_proj`/`kv_proj`) below
  ~4 bpw are warned. Exit 1 on findings, `--json` for the `coreglass/gguf-audit/v1` report.

Each prints its findings, exits `1` on any violation, and takes `--json`. `xray` ingests
`coreglass/torch-compile-report/v1`, `coreglass/iso-claim/v1`, `coreglass/quant-manifest/v1` and
`coreglass/ptx-gate-report/v1` receipts and surfaces the same findings as flags.

## Repeat-run statistics

Three commands separate a real difference from run-to-run noise (Workbook #295):

```sh
# How noisy is one setup? Limits come from the measured moving range.
coreglass spc latency.json --baseline 20

# Is B faster than A? Runs A B A B ... on each load, 8 pairs per load.
coreglass abab --a './bench --kernel old {load}' --b './bench --kernel new {load}' \
  --load short.txt --load long.txt --load code.txt --load chat.txt \
  --metric tok_s --metric-regex 'decode: ([0-9.]+) tok/s' --better higher --emit abab.json

# Does the win hold on every load?
coreglass race-audit abab.json
```

- `spc` takes a run-ordered JSON list, or `{"metric": NAME, "values": [...]}`, of at least 8 points. It
  reports 3-sigma limits, the smallest difference that is not noise, Western Electric rules 1-4
  (`we1` to `we4`) and moving-range jumps (`mr`). In simulation, 19% of stable 20-point series and 32% of
  stable 30-point series raise at least one finding, so repeat a flagged series before you act on it.
- `abab` compares each B run with the A run before it and the A run after it. The verdict is `b-better` or
  `b-worse` only when both 95% intervals agree. It is `drift` when they point in opposite directions, and `noise`
  otherwise. Each load needs 5 or more pairs. A failed or timed-out run stops the benchmark, and no receipt is
  written. `--samples` summarizes recorded pairs:
  `{"better": "higher", "loads": [{"load": NAME, "pairs": [[a, b], ...]}]}`. Pass the same command as `--a`
  and `--b` to measure how the machine treats equal arms.
- `race-audit` recomputes every win from the pairs. It exits `0` only when B wins with a Wilson 95% interval
  above the threshold on each of 4 or more loads, and no load has more than 25% flips. A flip is a run that
  reverses the load's winner. Ties count as half a win.

`--negative-control` on any of the three runs known-bad inputs and one honest input, and exits `1` if one is misjudged.
`abab --selftest` goes further (Workbook #355): it writes fresh errors into an honest seeded run — B-regressions of
several magnitudes, one confined to a single load, and an equal-arm drift — and pushes each copy through the real
`abab` and `race-audit` code. A detector change that silently stops catching a planted error fails the selftest.
A planted regression that does not flip the ordering is expected to stay clean: the gate judges which arm won, not
what B's numbers were.

## Speculative-decode receipts

`spec-tau` reports a speculative-decode run stratified by realized acceptance (Workbook #355): a pooled figure is
pooled over very different rounds, and a band where drafting loses can hide under bands where it wins:

```json
{"schema": "coreglass/spec-tau/v1", "prov": "measured",
 "plain_tokens": 1200, "plain_ms": 6000,
 "rounds": [{"offered": 4, "accepted": 4, "draft_ms": 3, "verify_ms": 12, "samples": 40}]}
```

Each round names the drafts it offered, the tokens the target kept, and the time to draft and to verify; `samples` lets
one row stand for repeated identical rounds. `draft_ms` is required, because without it a losing band can pass. Write
`0` when the drafts are free or `verify_ms` already covers the whole round.
`spec-tau` splits rounds into fixed acceptance bands (rejected/weak/good/near-perfect),
reports committed tokens per ms of each band against `plain_tokens/plain_ms` of the no-draft arm, and exits `1` when
a band loses to plain decode — doubly so when the pooled figure still claims a win (`mean-hides-loss`). A band
without rounds is listed as `no rounds` and is not a finding. Without the plain arm the report notes that payment
cannot be checked.

## Register pressure across GPU architectures

`reg-pressure` lints a compiler log's per-shader registers against the architecture's own occupancy model, no GPU
needed (Workbook #356). It reads `AGX_MESA_DEBUG=shaderdb` (Apple/Asahi), `INTEL_DEBUG=cs` (Xe/Xe2),
`RADV_DEBUG=shaderstats` (AMD GFX10.3+) and `ptxas -v`/`cuobjdump -res-usage` (NVIDIA) in one pass:

```sh
RADV_DEBUG=shaderstats ./my-app 2> compile.log
coreglass reg-pressure compile.log
```

The checks are the hardware's own limits, not tunables: Intel's 128-GRF small/large-register line (grf > 128 halves
the Vector Engine's 8 resident threads), RADV's 768 wave64-VGPRs per SIMD under its 16-wave cap, NVIDIA's 64 Ki
registers per SM under the warp cap of the `sm_` in the log: 48 on `sm_86`, `sm_87`, `sm_89`, `sm_110`, `sm_120` and
`sm_121`, 32 on `sm_75` and `sm_107`, and 64 on the others in NVIDIA's table. An `sm_` that is not in it is reported
as `incomplete`. Any spill or scratch the compiler reports is a finding; registers that cost resident warps are named
with the count they leave. On AGX there is no public occupancy table, so the command reports registers and flags only
what the compiler itself spilled rather than inventing a threshold.

## Training and eval health

`train-health` checks one JSON receipt with any of these four sections (Workbook #303/#304):

```json
{
  "run": {"wall_s": 475200, "active_s": 435283, "tokens": 5.5e12, "active_params": 3.6e9,
          "gpus": 1024, "peak_flops_per_gpu": 989.4e12},
  "checkpoint_losses": {"docs": [{"id": "a.py", "category": "code", "losses": [0.41, 0.40, 0.39]},
                                 {"id": "b.py", "category": "code", "losses": [0.52, 0.51, 0.50]},
                                 {"id": "c.py", "category": "code", "losses": [0.47, 0.46, 0.38]}]},
  "responses": {"think_in_prompt": false, "texts": [{"text": "<think>...", "finish_reason": "stop"}]},
  "scores": {"metric": "AIME", "better": "higher", "reference": [75.4, 71.7], "candidate": [72.9]}
}
```

- `run` reports goodput (active time / wall time) and MFU, from an estimate of `6 * active parameters * tokens` FLOPs.
  The last four fields are optional together. Use the peak for the precision you train in.
- `checkpoint_losses` flags a document whose loss drops 5% or more beyond its category median between two consecutive
  checkpoints. That suggests the training data contains the document or a close copy. It is a reason to check, not
  proof. A category needs 3 or more documents, and contamination of half a category hides itself. Use `null` for a
  missing loss.
- `responses` counts responses that open `<think>` and never close it, and how many of those hit the token limit. It does
  not change the exit code. Set `think_in_prompt` when the chat template opens the tag.
- `scores` compares a score with the spread of 2 or more runs of the unchanged reference model. `inside-noise` does not
  show that nothing was lost. Two reference runs give a very wide floor, so use 4 or more.

It exits `1` on a finding and `2` on bad input.

`coreglass sharpness MODEL TEXTS` measures how far the output moves when Gaussian noise of sigma 1e-5 is added to and
subtracted from the weights, over 10 random directions. It is diagnostic only and never fails a model. It needs mlx-lm, a
local unquantized model and about twice the model's float32 size in memory. `TEXTS` holds one text per line.

## Inference across several Macs

Both commands read logs and need no GPU (Workbook #321).

```sh
AGX_MESA_DEBUG=shaderdb ./my-shader-compiler 2> compile.log
coreglass agx-stats compile.log --expect 12
coreglass comm-trace tb4=rank0.log tb4=rank1.log rdma=other-link.json
```

- `agx-stats` lists registers, threads, scratch and spills of every AGX shader that Mesa compiled, offline or in a
  Vulkan app. It exits `1` on a spill, on a line it cannot read, or when `--expect` does not match. Use `--expect`: a
  shader that the compiler refuses prints no line. Mesa prints the main program only, so a spill in the preamble does
  not show.
- `comm-trace` shows p50, p99 and maximum latency and the payload rate for exchanges of 64 KiB or less and for larger
  ones, per link and rank. It reads the stderr of an [AGX Mesh](https://github.com/zachcolem/agx-mesh) rank that ran
  with `GGML_AGX_COMM_STATS=2`. You name the link, because the log does not. It refuses an incomplete trace.
  For any other link, write JSON:

```json
{"schema": "coreglass/comm-trace/v1", "rank": 0,
 "exchanges": [{"start_us": 0.0, "end_us": 41.3, "bytes": 65536}]}
```

## M6 Mac mini: Linux vs macOS

[tools/m6_mini_bench.py](tools/m6_mini_bench.py) runs the eight M4 comparison categories locally.
Boot the **same M6 mini** twice, keeping the display mode, cooling, power settings and peripherals fixed.
Use a quiet, dedicated machine; on shared targets follow the [GPU lock and preflight rules](AGENTS.md#rules-for-runs-on-shared-machines)
and run the measurement as a `--gpu-step`. This standalone tool does not acquire the lock itself.

On both boots use Python 3.11+, matching benchmark builds on `PATH`, the same 1920×1080 clip
(e.g. H.264) and the same single-file GGUF that fits in GPU memory:

| Category | Work measured |
|---|---|
| VA-API decode | `ffprobe` checks the clip; `ffmpeg` decodes 1,800 frames to null, VA-API on Linux vs VideoToolbox on macOS (fps). Override the Linux render node with `--vaapi-device`. |
| Energy | Wall joules at idle, real-time 1080p decode, and all-core load (one Python factorial loop per logical CPU). Each phase warms up for 5 s, then samples for 30 s at 1 Hz. |
| fio NVMe | `fio` sequential direct write then read, 1 MiB blocks, bytes/s. Use an existing directory on the internal NVMe with over 2 GiB free. Only a new temporary file is tested and it is removed afterwards. |
| llama.cpp Vulkan | `llama-bench` tg128 tokens/s, five repeats, Vulkan0 on Linux vs Metal (MTL0) on macOS. Use the same llama.cpp commit. |
| STREAM | Validated Triad MB/s. Install the OpenMP STREAM binary as `stream`, with identical array size and build flags. |
| CoreMark / 7-Zip | Validated `coremark` iterations/s and `7zz b` (or `7z b`) total MIPS. |
| Speedometer / JetStream | BrowserBench Speedometer 3.1 and JetStream 2.2 scores. |
| MotionMark | BrowserBench MotionMark 1.3.1 score. |

Start `chromedriver --port=9515` in another terminal on each boot, with matching Chrome/Chromium
installed and access to `browserbench.org`. Leave the full-screen browser in front. Plug **only the mini**
into the same power meter. `--watts-cmd` is run without a shell once per second and must return the current
watts as a number or a Shelly `apower` JSON object in under a second. Replace `meter.local` with your
plug's address or use your own meter reader.

```sh
# Run once per boot from the checkout. Keep both JSON files across the reboot.
mkdir -p captures
./tools/m6_mini_bench.py run --video clip.mp4 --model model.gguf --nvme-dir "$HOME" \
  --watts-cmd 'curl -fsS http://meter.local/rpc/Switch.GetStatus?id=0' \
  -o "captures/m6-$(uname -s).json"

# On either OS (or another machine), with both captures:
./tools/m6_mini_bench.py compare --linux captures/m6-Linux.json --macos captures/m6-Darwin.json \
  -o captures/m6-comparison.json
```

Omit `-o` for JSON on stdout. The comparison receipt contains both runs, `metric_percentages` and
eight `percentages`. **100 is macOS parity; higher favors Linux.** Each score is 100 × Linux/macOS,
inverted for joules (100 × macOS/Linux). Multi-test categories use the geometric mean of their ratios.
A failed test, missing or invalid measurement, or mismatched inputs (including file hashes, chip, CPU
count, llama.cpp commit, browser major version, viewport or MotionMark refresh rate) stops the comparison
with a nonzero exit instead of publishing a partial score.

## Benchmark receipts

`bench-receipt` checks a benchmark average before you publish it (Workbook #320). A cell is one benchmark on one base
model, run one or more times:

```json
{
  "schema": "coreglass/bench-receipt/v1", "benchmark": "post-training",
  "cells": [{"id": "gsm8k/base-4b", "weight": 1, "runs": [
    {"id": "r1", "score": 0.61, "audit": {"tampering": "clear", "judge": "judge-model"}},
    {"id": "r2", "score": 0.67, "audit": {"tampering": "flagged", "judge": "judge-model",
                                          "evidence": "the answer reads the tests", "review": "pending"}}]}]
}
```

- **Spread:** the standard deviation of the average is `sqrt(sum(w^2 * s^2))` over the cells, as in
  [PostTrainBench v1.3](https://posttrainbench.com/blog/posttrainbench-1-3/). It assumes the cells vary independently.
  It describes one run of every cell; the standard error describes the average of all runs. Every cell needs 2 or more
  runs. Weights are scaled to add up to 1.
- **Tampering:** a flagged run needs evidence and waits for a person. It stays in the average until its `review` is
  `confirmed`, which needs a `reviewer` and takes the run out, or `dismissed`. A run without an audit is reported as not
  audited.

It exits `1` on a finding and `2` on bad input.

## Mixed batches and requantization

Two gates for an engine that batches streams and keeps weights or caches as quantized codes (Workbook #332). Both read
receipts and files. Neither runs a model.
In the app, the **Receipt checks** screen has both, with every option. It shows the findings first, and then the tables
with the stream, the tensor or the sealed unit of each finding marked.

`batch-parity` checks that each stream decodes the same in a mixed batch as it does alone. A batch is mixed when its
members change while it runs: a stream joins, a stream finishes, a long prompt is prefilled among decoders.

```json
{
  "schema": "coreglass/batch-parity/v1", "engine": "my-engine", "tolerance_nats": 0.001,
  "solo": [{"id": "a", "tokens": [5, 9, 2, 7], "logprobs": [-0.1, -0.4, -0.2, -0.3], "again": {"tokens": [5, 9, 2, 7]}},
           {"id": "b", "tokens": [3, 3]}],
  "batches": [{"id": "mixed", "streams": [
    {"id": "a", "start": 0, "tokens": [5, 9, 2, 7], "logprobs": [-0.1, -0.4, -0.2, -0.3]},
    {"id": "b", "start": 1, "tokens": [3, 3]}]}]
}
```

- **Steps:** `start` is the batch step of a stream's first token, at one token per step. Give `steps`, the step of each
  token, for a stream that makes several tokens in a step. `joined` is the earlier step at which its prompt entered the
  batch. `solo` names the solo run when it is not the stream's own id, and `mode` its sampling mode.
- **Tokens and logprobs:** token ids must match exactly. Logprobs are gated against `tolerance_nats` or `--tol-nats`.
  With neither, the changes are reported and not gated. A logprob that is not finite is always a finding.
- **Place:** each token is at a boundary (another stream joined or left at this token, or this stream entered a running
  batch), in a steady batch, or alone in the batch. A finding names the place of the first difference:
  `token 24 differs (solo 13, batch 4), at step 24, as b joined`. The report gives the largest logprob change in each
  place, over the tokens before the first one that differs. It also counts the switches between decoding alone and
  sharing the batch, where an engine with a separate path for a lone stream changes paths.
- **Coverage:** it exits `1` unless a stream kept decoding while another joined, and one while another left. A batch
  whose members never change shows nothing about boundaries.
- **Control:** `again` is a second solo run. If two solo runs differ, a difference in the batch says nothing about
  batching, and that is the finding.

`requant-audit` looks for codes that were decoded and written again with no record of it:

```json
{
  "schema": "coreglass/requant-receipt/v1",
  "tensors": [{"id": "kv/layer0", "bits": 8, "groups": [[-127, 3, 18, -44], [90, -127, 0, 12]]}],
  "ledger": {
    "checkpoints": [
      {"id": "step23", "units": [{"id": "a/page0", "format": "int8", "scale": 0.027, "digest": "9f2c"}]},
      {"id": "step24", "label": "b joined", "units": [{"id": "a/page0", "format": "int8", "scale": 0.027, "digest": "51ab"}]}],
    "events": []
  }
}
```

This receipt fails: `a/page0` has another digest after `b` joined, and no event declares it.

- **Lattice:** `groups` are the stored codes of each quantization group. Codes that came from fewer bits sit on a coarse
  lattice. For a group that uses m codes over a span of S, the chance that no two used codes are closer than g, if they
  were placed at random, is `C(S-(m-1)(g-1)-1, m-2) / C(S-1, m-2)`. Fisher's method combines the groups, and the tensor
  is a finding below 1e-6. Real data clumps, which makes the test conservative. A group needs 3 used codes.
- **Empty and uneven codes:** a rescale within one width leaves empty codes (finer scale) or codes that hold two old
  ones (coarser scale). A code counts as empty only between two codes that each hold `ln(codes tested / 1e-6)` elements
  or more, which is 14 to 30 for most tensors. The report says which tensors have too few. It does not see a scale
  that was halved exactly.
- **Ledger:** a sealed unit (a full KV page, a loaded tensor) keeps its `format`, `scale`, `zero` and `digest` from one
  checkpoint to the next, and stays present, unless an event declares a `requant` or an `evict` for it at that
  checkpoint. This check is exact. A file and what an engine serves from it are two checkpoints. Without digests it
  compares format and scale only. An event for a change that did not happen is also a finding.
- **Declared:** a tensor with a `requant` note is reported as declared and does not fail.

A coarse lattice shows how few bits the codes hold. It does not show who rewrote them: a QAT export or a table of
evenly spaced values leaves the same lattice.

It also reads model files:

```text
$ coreglass requant-audit model.gguf                       # codes of the Q8_0, Q4_K, IQ4_XS and IQ4_NL tensors
$ coreglass requant-audit model.gguf --resident-bytes BYTES
$ coreglass requant-audit exl3-model-dir                   # EXL3 tensors against the labels beside them
$ coreglass requant-audit new.gguf --before old.gguf       # every tensor against an earlier copy
```

- **GGUF codes:** it tests up to `--blocks` blocks of 32 codes (default 1024) of every Q8_0, Q4_K, IQ4_XS and IQ4_NL
  tensor, whole and in halves, because the formats that llama.cpp requantizes from keep one scale for 32 or 16
  codes. An IQ4 code is a place in a table of 16 values that are not evenly spaced. Its gaps are measured between
  table values, and the chance is counted over the subsets of the table. A Q8_0 tensor whose groups hold only what
  Q8_0 makes of that table is named as made from IQ4.
- **`--resident-bytes`** compares the bytes of weights an engine holds after loading with the bytes of the file's
  tensors, and lists what each repack of one type would save. An engine that repacks Q8_0 tensors to Q4_0 as it loads
  holds less than the file. So does one that leaves tensors out.
- **EXL3:** an EXL3 tensor is stored in safetensors as `<key>.trellis`, int16 `[in/16, out/16, 16 x bits]`, so its
  shape gives its bits per weight. exllamav3's converter writes the same number for each tensor of the main model
  to `quantization_config.json`, the mean without the output layer to `bits`, rounded to 0.01, and the output layer
  to `head_bits`. Four things are findings: a trellis with other bits than its row, a mean of the listed tensors
  below `bits`, an output layer below `head_bits`, and a listed tensor with no trellis. A trellis that the file
  holds and the labels do not list is counted: the tensors of a side model have no row. The codes of a trellis are
  states of a decoder and the weights are stored rotated, so no lattice test applies to them.
- **`--before`** takes an earlier copy of the GGUF file or of the safetensors model. Each tensor is a sealed unit with
  its type and shape as the format and the SHA-256 of its bytes as the digest. A tensor of another type or shape, a
  tensor of other bytes and a tensor that is gone are findings. This is the only check that sees a rewrite at the
  same width, such as Q4_K written again from IQ4_XS, or a trellis written again with the same bits.

On bartowski's GGUF files of Qwen3-0.6B and SmolLM2-135M and on 8 EXL3 models it reports nothing. After
`llama-quantize --allow-requantize` on the Qwen3-0.6B files it reports every tensor whose source had fewer bits than
its new type: Q4_K and IQ4_XS written as Q8_0, and Q2_K and Q3_K written as Q4_K or IQ4_XS. It reports no tensor whose
source had the same bits or more, such as Q4_K written as IQ4_XS. Those need `--before`.

The tests run a toy batched engine with int8 KV pages. With the fault switched on, it writes the pages of running
streams again through 4 bits whenever a stream joins:

```text
$ coreglass batch-parity parity.json
toy: 1 of 3 batched streams match their solo run
  they decoded across 3 joins and 3 leaves, in batches of 1, 2, 3; 2 entered a running batch
  switches from decoding alone to sharing the batch: 1; from sharing to alone: 1
  largest logprob change in nats, tolerance 0: boundary 0.015 over 5 tokens, steady 0.0243 over 30 tokens, alone 0 over 35 tokens
  no second solo run: whether the engine repeats itself alone is not shown
  FINDING token-mismatch: mixed/a: token 24 differs (solo 13, batch 4), at step 24, as b joined
  FINDING logprob-mismatch: mixed/b: the logprob of token 6 moves by 0.015 nats, at step 30, as c joined
$ coreglass requant-audit requant.json
3 tensors, 2944 codes read: 2 on a coarse lattice
  empty and uneven codes not tested in 3 tensors: too few elements per code
ledger: 23 sealed units over 60 checkpoints, 16 declared changes, 8 silent
  FINDING coarse-lattice: a/kv: used codes are 18 or more apart in 7 of 12 groups (chance 1e-79), as a 4-bit source leaves them; the label says 8 bits
  FINDING silent-requant: a/page0 at step24 (b joined): codes rewritten under the same format and scale, and no requant event declares it
  ...
```

Both exit `1` on a finding and `2` on bad input.

## Attention backward pass

`attn-grad` checks an attention backward pass for two faults that a forward test does not show (Workbook #335). It
reads a receipt. It runs no model.
In the app, it is on the **Receipt checks** screen, which marks the sweep that holds a score matrix and each gradient
that differs from its copy's.

The first fault is a backward pass that falls back to the unfused graph and holds every score at once. The receipt
gives the peak memory of one forward and backward call at a short length and at a long one. Memory that grows as
the lengths do has no score matrix in it. Growth above that by half of what one score matrix adds is the finding,
and the report gives the least number of score matrices the pass holds. A sweep is refused when the short run
already holds enough to hide a score matrix: measure a longer length.

The second fault is a batch slice that gets another gradient than a copy of the same values gets. A slice is a
view that starts partway into its buffer, and an engine that applies the offset twice reads the rows of another
batch. The receipt gives each gradient for the view and for the copy, and a second run of the copy (`again`) to
show that the engine repeats itself.

```json
{
  "schema": "coreglass/attn-grad/v1", "engine": "my-engine",
  "sweeps": [
    {"id": "window512-bf16", "batch": 1, "heads": 8, "itemsize": 2,
     "short": {"q_len": 4096, "k_len": 4096, "peak_bytes": 171966464},
     "long": {"q_len": 16384, "k_len": 16384, "peak_bytes": 687865856}}
  ],
  "slices": [
    {"id": "b1", "offset": 16384,
     "grads": {"q": {"copy": [0.25, -1.5], "view": [0.25, -1.5], "again": [0.25, -1.5]}}}
  ]
}
```

`itemsize` is the bytes in one score. `offset` is the element of its buffer at which the view starts, and a receipt
in which every view starts at 0 is refused. The two gradients must be the same numbers. `--tol X`, or `tolerance`
in the receipt, allows a difference of X times the largest gradient of the copy. A value that is not finite is a
finding under any tolerance.

The tests run a toy attention with each fault switched on. Without the fused path it builds the scores and the
weights of every query before the backward pass. With the offset fault it finds each row of a view by adding the
offset of the view twice:

```text
$ coreglass attn-grad unfused.json
toy: 0 of 1 length sweeps show a backward pass that holds no score matrix
  L8-64: 8x8 to 64x64, peak 2.8 KiB to 78.0 KiB, 56.0 KiB more than the lengths grow; one score matrix at the long length is 32.0 KiB
  9 of 9 gradients of a batch slice match the copy's (the same numbers), at offsets 0, 24, 48
  no second run of a copy: whether the engine repeats itself is not shown
  FINDING score-matrix: L8-64: from 8x8 to 64x64 the peak grows 56.0 KiB more than the lengths do, and one score matrix at the long length is 32.0 KiB: the backward pass holds at least 2.0 of them
$ coreglass attn-grad double-offset.json
toy: 1 of 1 length sweeps show a backward pass that holds no score matrix
  L8-64: 8x8 to 64x64, peak 1.9 KiB to 15.0 KiB, no more than the lengths grow; one score matrix at the long length is 32.0 KiB
  3 of 9 gradients of a batch slice match the copy's (the same numbers), at offsets 0, 24, 48
  no second run of a copy: whether the engine repeats itself is not shown
  FINDING slice-mismatch: b1.q: the view at offset 24 differs from its copy in 24 of 24 values, first at value 0, by up to 1.37; it is the gradient of the copy of b2
  ...
```

It exits `1` on a finding and `2` on bad input.

## One row at every batch size

`b-sweep` checks that a matmul gives a row the same number at every batch size B (Workbook #334). It reads a receipt.
It runs no model. In the app, it is on the **Receipt checks** screen.

One output of a matmul is a sum of K products, and a floating-point sum depends on the order. An engine that adds in
another order at another batch size gives the same row another number. Most weights hide this in the last bit. Terms
that cancel show it.

The receipt has the K terms of one output, and that output in each row of a batch whose rows all hold the same input.
`coreglass b-sweep --probe 512` prints a receipt with such terms. Put them in the weights, use ones as the input, and
add the outputs of the engine as `runs`. A second run at B=1 shows that the engine repeats itself. In the app, the form
shows that receipt with these steps, and **Save output** writes it to a file that the same form checks later.

```json
{
  "schema": "coreglass/b-sweep/v1", "engine": "my-engine",
  "cases": [
    {"id": "gemv", "dtype": "fp32", "terms": [16777216, 1, 1, 1, -16777216, 1, 1, 1],
     "runs": [{"b": 1, "out": [3]}, {"b": 1, "out": [3]}, {"b": 2, "out": [3, 3]}, {"b": 4, "out": [6, 6, 6, 6]}]}
  ]
}
```

```console
$ coreglass b-sweep receipt.json
my-engine: 2 of 6 rows give the number of B=1 (batch sizes: 2, 4)
  gemv: K=8 fp32, cancellation 5.59e+06x, 3 different sums in 8 orders; B=1 is 3 (order: first to last, blocks of 4)
  FINDING batch-size: gemv: at B=4, 4 of 4 rows differ from B=1. Row 0 is 6 (order: last to first, 4 lanes, 4 lanes in pairs); B=1 is 3 (order: first to last, blocks of 4)
```

The command adds the terms from first to last, from last to first, in pairs, in 2 to 64 lanes and in blocks of 2 to 64.
It names the orders that give each number. Several orders can give the same one: use more terms to tell them apart. A
kernel can also add in an order that is not in the list, and the report says so. Terms that give one sum in every order
are a finding: they cannot show a change of order.

It exits `1` on a finding and `2` on bad input.

## Energy by engine on a Mac

`ane-energy` reads the energy of the Neural Engine, CPU, GPU and DRAM from the IOReport counters of macOS (Workbook
#334). It needs no root, and `python3` on the Mac. In the app, it is the **Energy by engine** screen.

```sh
coreglass ane-energy --host my-mac --seconds 10                      # what the Mac uses now
coreglass ane-energy --host my-mac --run './my-coreml-test' --expect-ane --save receipt.json
coreglass ane-energy receipt.json                                    # read it again
```

```console
Apple M1 Ultra, macOS 26.6.2: 28.9 s, read without root
  command: osascript -l JavaScript -e 'ObjC.import("Vision"); ObjC.import("Foundation"); …
  ANE  0.376 J  0.01301 W
  CPU  206.3 J  7.135 W
  GPU  1097 J  37.94 W
  DRAM 253.9 J  8.784 W
  ANE in DRAM: read 2,475 MB, written 549.9 MB
  ANE on the fabric: read 6,379 MB, written 3,051 MB
```

- The numbers are for the whole Mac, not for one process. W is the mean of the window, with the start of the command.
- The last two lines are what the Neural Engine alone read and wrote. The fabric also reaches the system cache, so its
  count is higher.
- An engine without a counter is `not captured`. One whose counter did not move is `below one step`. Neither is 0.
- `--expect-ane` makes an ANE that used nothing a finding: the work ran on another engine, or the counter of this chip
  does not count.

It was tested on an M1 Ultra. Apple does not document these counters, and nobody checked them against a power meter
here.

## Binary point of the ANE accumulator

`ane-binary-point` reads a sweep of `ANEBinaryPoint` (Workbook #334). This private MIL attribute asks for B fractional
bits in the fixed-point accumulator that adds the K products of a matmul output. It reads a receipt. It runs no model
and needs no Mac. In the app, it is on the **ANE accumulator** screen.

A small B rounds small products to zero, and a large B leaves no room for the sum.
[ane-native](https://github.com/paoloanzn/ane-native/blob/main/docs/api-guide.md#set-the-accumulator-binary-point)
documents both for an M4 on macOS 26.7.1: steps of 2^-B, and overflow when a sum reaches 2^(31-B). It also says that
other compilers or devices may ignore the attribute. The command takes these limits as its model, so they are
`modeled`, and the outputs of the receipt are `measured`.

An M1 under Linux was measured to add in the same way, and to hide one overflow: products that overflow in both
directions give 0, not an infinity. There, `[2048, 126 ones, -2048]` is 126 at B=16 and 0 at B=20 in every K order. The
report calls that `overflow-zero`. The outputs are in `tests/fixtures/ane/binary-point-m1.json`, from one matmul form.

```json
{
  "schema": "coreglass/ane-binary-point/v1", "engine": "ane-native", "chip": "M4",
  "cases": [
    {"id": "sixteenths", "lhs": [0.0625, 0.0625, 0.0625, 0.0625], "rhs": [0.25, 0.25, 0.25, 0.25],
     "runs": [{"b": 4, "out": 0}, {"b": 6, "out": 0.0625}, {"b": 31, "out": 0.0625}]},
    {"id": "ones", "lhs": [0, 1, 1, 2], "rhs": [0.25, 0.25, 0.25, 0.25],
     "runs": [{"b": 4, "out": 1}, {"b": 6, "out": 1}, {"b": 31, "out": Infinity}]}
  ]
}
```

`lhs` and `rhs` are the K factors of one output, as the fp16 numbers that the engine multiplied. `b` is the setting, or
`null` for a run without the attribute. A run may name its `order` of the K products. The outputs above are those that
ane-native gives for its example. They were not measured for Coreglass.

A receipt can also hold a whole matmul: `"matmul": {"reference": [...], "runs": [{"b": 16, "out": [...]}]}`, with the
reference in double precision. The report gives the relative error at each B, as the Frobenius norm of the difference over
the norm of the reference, next to the error that rounding to fp16 alone gives. `--max-error E` gates it at the setting in
use, or at the compiler's choice when none is given.

```text
$ coreglass ane-binary-point means.json --use 31
ane-native on M4: 1 of 3 settings give the exact sum in every case (fractional bits: 6)
  limits are modeled: steps of 2^-B and overflow at 2^(31-B), as ane-native documents for an M4 on macOS 26.7.1 and as measured on an M1 under Linux
  sixteenths: K=4, exact sum 0.0625
    B=4: 0 (rounded)
    B=6: 0.0625 (exact)
    B=31: 0.0625 (exact)
  ones: K=4, exact sum 1
    B=4: 1 (exact)
    B=6: 1 (exact)
    B=31: inf (overflow)
  FINDING setting: ones: at B=31, the setting in use, the output is inf: the sum overflows the accumulator
```

| Finding | Meaning |
|---|---|
| `setting` | the output at the setting in use (`--use B`, or `use` in the receipt) is not the exact sum |
| `ignored` | the output is the exact sum at a B that cannot give it |
| `unexplained` | the output is neither the exact sum nor one that the B can give |
| `order` | another K order gives another sum, and no partial sum can overflow |
| `repeat` | two runs of one order differ |
| `no-setting`, `no-sweep` | no B is exact in every case, or no B was run in every case |
| `setting-not-run` | a case has no run at the setting in use |
| `error`, `error-not-run` | the matmul is over `--max-error` or overflows at the setting in use, or has no run there |
| `cannot-show` | every B of the sweep can give the exact sum, so an ignored setting would look the same |

A loss at a B that you do not use is no finding: a sweep is there to show it. How a product between two steps is rounded
is not documented, so the command accepts the step on either side, and 0 for a product under two steps. An M1 and an M2 Max
drop some of those. A sum in the middle of two fp16 numbers may be either: the two chips round it away from zero. On another chip than the M4 and M1, `ignored` and
`unexplained` can also mean that its accumulator has other limits.

It exits `1` on a finding and `2` on bad input.

## ANE vision decode receipt

`ane-vision-decode` gates the receipt of one vision-model decode step on the M1 8 GiB VM (G26). It reads a
`coreglass/ane-vision-decode/v1` JSON receipt, runs no model and needs no Mac. It exits `1` on a finding and `2` on
bad input.

| Gate | Receipt field | Passes when |
|---|---|---|
| machine | `machine.chip`, `machine.vm`, `machine.configured_memory_bytes` | an Apple M1 (not Pro, Max or Ultra), a VM, 8 GiB configured |
| step | `step.name` | the name is a vision decode |
| path | `execution.path` (or `engine_path`, `backend`, also on `step`) | the ANE path: `ane`, `Apple Neural Engine`, `neural engine` |
| fallbacks | `execution.cpu_fallbacks`, `fallback_events`, `cpu_fallback_ms` | zero fallbacks, no fallback event, no CPU fallback time |
| latency | `latency.mean_ms`, `samples_ms` | the mean is strictly below `--budget-ms` (200 by default, else the receipt's `budget_ms`), and so is every sample |
| provenance | `prov` | `measured` |

```sh
coreglass ane-vision-decode tests/fixtures/ane/vision-decode-m1-vm.json
coreglass ane-vision-decode receipt.json --budget-ms 200
```

```console
ANE vision decode on Apple M1 (T8103) (M1 8 GiB VM guest (m1-8g-vm runner), 8 GiB): gemma-4-E4B-it-coreai vision encoder / vision-decode
  path ane: mean 154.78 ms over 20 executions, budget 200 ms, headroom 45.22 ms (22.6%), 0 CPU fallbacks
  PASS measured
  PASS m1
  PASS vm
  PASS memory_8gib
  PASS vision_decode
  PASS ane_path
  PASS zero_cpu_fallback
  PASS latency_under_budget
```

A receipt whose `mean_ms` does not match its `samples_ms`, whose `fallback_events` disagree with `cpu_fallbacks`, or
whose sample count disagrees with `execution.executions` is refused as bad input. The example above is the fixture the
tests use; its numbers are an example receipt, not a measurement taken by Coreglass.

The offline check `python3 -m tools.ci.ane_vision_decode_receipt` runs this gate as a child inside an empty network
namespace (`unshare --net`, whose only interface must be `lo`) under strace, or a Python audit hook when strace is not
installed, and writes a `coreglass/ane-vision-verify/v1` receipt: the checked receipt's sha256, the interface list,
the count of outbound socket calls (must be 0) and every gate. The workflow job `ane-vision-decode-receipt` runs it and
uploads the verdict.

## GPU telemetry for programs

`gpu-rpc` serves the GPU readings of a capture as [JSON-RPC 2.0](https://www.jsonrpc.org/specification), one message per
line on stdin and stdout (Workbook #319). It only reads and opens no port. It reads the capture once, at the start.

```sh
echo '{"jsonrpc":"2.0","id":1,"method":"gpu.summary","params":{"gpu":"nvidia:0","start":10,"end":20}}' |
  coreglass gpu-rpc captures/run.jsonl
```

| Method | Arguments | Result |
|---|---|---|
| `block.inspect` | none | the contract version, and every method with its `args_schema` and `output_schema` |
| `gpu.list` | none | the GPUs and which readings each has |
| `gpu.sample` | `gpu`, optional `t` | all readings at or before `t` seconds, or the last ones |
| `gpu.summary` | `gpu`, optional `start` and `end` | count, mean, minimum and maximum of each reading |

A reading that the capture does not have is `null` with the note `not captured`. Replies leave out the host name, kernel
and process names. The callable-block idea comes from the Rex terminal; the contract needs no Rex and contains none of
its code.

## Kernel race and timing checks

Five commands check a GPU kernel before and after it is measured (Workbook #298, #300, #312). The first one and
`metal-nax` need no GPU.

```sh
# Threadgroup memory that is written again while other threads still read it, and kernels over 16 KiB of it.
coreglass msl-lint kernels.metal                    # --threads 128 and -D TILE=64 fill in host-side values
coreglass metal-nax default.metallib                # operand types and tile shapes of every matmul2d module

# Does a kernel that wins alone also win in the whole decode? Both files are abab receipts.
coreglass race-diverge kernel.json decode.json --share 0.03

# Cost of one stage: dispatch it 5 times and take (5x - 1x) / 4.
coreglass stage-repeat stages.json

# Does the memory place of a buffer cost L2 or SLC hits? Which L2 eviction policies ran?
coreglass cache-place placements.json               # also ncu.csv and kernel.ptx

# Delay threads at random. A changed output means a missing barrier.
coreglass jitter-race --cmd './bench --kernel new' --control './bench --kernel new-without-barrier'
```

- `msl-lint` evaluates the index expressions for every thread instead of matching patterns, so a tree reduction passes
  and a reused array does not. An error is certain from the source; a warning depends on a value that is not in it. It
  does not follow pointers, helper functions that take an array, or indices read from buffers. It counts those accesses
  as "not decided", so no finding does not mean no race. A condition on a value from a buffer is tried with the values
  around its constants, and the finding names the values that race. A name that `#if` needs and the file does not
  define is false, as in the compiler, and the report lists the blocks that this leaves out. The 16 KiB limit is a rule
  of thumb, the 32 KiB one is the device limit of an M5 Max. It exits `1` on errors only.
- `race-diverge` reports `transfers`, `reversed`, `not-shown`, `isolated-unclear` or, with the kernel's `--share` of the
  decode time, `shrinks`: the decode shows less than half of what the isolated race predicts.
- `stage-repeat` reads `{"unit": "ms", "repeat": 5, "stages": [{"stage": "moe", "x1": [...], "xn": [...]}]}` with three or
  more runs each. The repeats find their data in cache, so the cost is a lower bound.
- `cache-place` reads `{"cache": "L2", "placements": [{"page": 0, "times": [...]}]}`, 16 or more places. It picks the best place on one half
  of the runs and reports its gain from the other half, because the best of many noisy numbers always looks good.
- `jitter-race` sets `COREGLASS_JITTER_SEED` and `COREGLASS_JITTER_NS`; your kernel must turn them into delays. It says
  `no-race-seen` only when the same delays break the control. Otherwise a pass is `unproven`.

## Self-speculative decoding passes

`coreglass fused-pass` shows how many next-round drafts one verify-and-draft pass can carry (Workbook #328). The method is
FuseSpec ([arXiv 2612.37709](https://arxiv.org/abs/2612.37709)): one pass over the target model verifies a proposal and
drafts the next one from `M` likely prefixes. More drafts give a longer acceptance length (tau) but a slower pass.

```sh
# Without a GPU: where each bundled GPU stops being memory-bound, for M 1-8, 1-8 requests and 1K-32K of context.
coreglass fused-pass model model.gguf --device m5-max --device gb10 --device rx9070

# Measure your engine. The command reads COREGLASS_FUSED_M, _REQUESTS, _CONTEXT and _PROPOSAL and prints one line
# {"round_ms": 14.2, "tau": 3.9}. A cell that fails is recorded and the sweep goes on.
coreglass fused-pass run --cmd './bench-fused' --device 'M5 Max' --model Qwen3.5-9B --baseline --out m5.json

# Compare devices, and print every M.
coreglass fused-pass report m5.json gb10.json --curves

# Throughput ceilings of another GPU, with the tau you measured.
coreglass fused-pass model model.gguf --device gb10 --tau m5.json
```

The points of Figure 3 of the paper (Qwen3-14B, GB200), from `tests/fixtures/fused-pass/fusespec-fig3.json`:

```text
context  requests  ridge M   shape  cliffs at M  longest tau  fastest  tok/s each  tok/s all
   1024         1        4  stairs      3, 6, 8          M=8      M=2        1372       1372
  the longest tau is not the fastest in 1 of 1 rows. Largest loss: context 1024, 1 request, where M=8 accepts 10.8% more than M=2 but gives 28.4% fewer tok/s
```

- **Ridge M** is the last `M` whose pass stays within 15% (`--ridge-pct`) of the fastest pass at a smaller `M`, the rule
  of `guard spec-cliff`. A `+` means that the sweep ended before the limit.
- A **step** of 3% or less is free (`--free-pct`), a larger one is paid. A paid step that costs at least twice the step
  before it is a **cliff**. A curve is `flat`, `stairs` or a `ramp`, where every draft is paid. A step inside the spread of
  repeated runs counts as neither.
- **Hybrid models** (Gated DeltaNet, such as Qwen3.5 and Qwen3.8) keep a recurrent state for each draft, while all drafts
  share one KV cache. In Figure 9 of the paper the hybrid is the only ramp. `fused-pass model` gives the time of that
  state and the request count from which it alone makes the first extra draft paid.
- For GLM-5.4 a pass reads the looped layers' weights once for each cycle, and each row reads only the KV positions its
  sparse attention picks.
- `fused-pass model` gives floors from peak rates, not predictions. It does not check that the model fits. It does not model kernel launches or the shapes a
  kernel is tuned for, so a cliff that comes from those shows only in a measured sweep.
- The command exits `1` when the sweep has holes or failed cells.

In the app, the **Fused pass** screen has the three commands. It shows the findings first, then the ridge and the cliffs of
each slice, with the round at each `M` folded below. The **GGUF header** screen has `inspect-gguf`.

## Solve rate within a token budget

`coreglass budget-cdf attempts.json` compares two models by the share of attempts that each solves within a budget of
output tokens (Workbook #331). It prints the curve's value at each `--budget`, the plain solve rate, the median solved
attempt and the tokens per solved attempt.
In the app, the **Token budget** screen has the same options, draws the curves, and shows the findings of the guard first.

```json
{"arms": ["base", "adapter"], "attempts_per_task": 3, "budgets": [30000],
 "attempts": [{"setting": "high", "task": "t1", "arm": "base", "solved": true, "tokens": 46100},
              {"setting": "high", "task": "t1", "arm": "adapter", "solved": null}]}
```

- Use one file per benchmark. `"solved": null` is an attempt that was never graded, such as a sandbox failure.
- The curve uses only the tasks with every attempt graded in every setting. The guard compares each difference on those
  tasks with the same difference on all graded tasks, and reports `sign-flip` when the other model leads. It does the
  same for each list in an optional `"subsets": {"hard": ["t1"]}`, and for the tokens per solved attempt on the tasks
  that both models solve.
- A task graded for one model only is in no comparison. The report names it as `one-arm-only`, because a sandbox that
  breaks on one model's hard tasks removes exactly those. A task never graded for either model is counted, not reported.
- A tie on one of the two sets is not a flip. A flip can also be noise: read the 95% interval beside it, which is paired
  by task. The command exits `1` on findings.
- The guard checks the budgets in the report and no others. Without `--budget` these are the quartiles of what a solved
  attempt cost, so name the budget that matters to you.

## Checks for a compressed model

Two checks for a model that was pruned, merged or converted (Workbook #333). Both exit `1` on findings and take `--json`.

`coreglass hard-strata scores.json` compares it with the original on each group of benchmarks. Most benchmarks are
easier than the hard reasoning ones, so one mean over all of them can stay high while those collapse:

```
$ coreglass hard-strata nested-moe.json --floor 0.8
mean score in percent against teacher; floor 80% of it
64 experts:
  all      9 benchmarks   73.1 ->  60.6  (-12.5)  keeps  82.9%
  other    7 benchmarks   78.5 ->  71.2  (-7.4)  keeps  90.6%
  hard     2 benchmarks   54.2 ->  23.6  (-30.6  95% -36.8 to -24.3)  keeps  43.6%  BELOW FLOOR
hidden-loss: 64 experts keeps 82.9% of teacher over all benchmarks but 43.6% on hard, below the floor of 80%
```

These are the published scores of Nested-MoE (arXiv:2612.37744) for Qwen3.5-35B-A3B. The input is

```json
{"arms": ["teacher", "64 experts"],
 "benchmarks": [{"benchmark": "GPQA-Diamond", "stratum": "hard", "samples": 198, "chance": 25,
                 "scores": {"teacher": 75.25, "64 experts": 37.88}},
                {"benchmark": "MMStar", "stratum": "other", "scores": {"teacher": 78.71, "64 experts": 74.43}}]}
```

- Scores are percentages. You choose the strata; choose them before you see the candidate's scores. The floor is 90% of
  the original's score unless you set `--floor`. A stratum that keeps exactly the floor passes: the means are worked
  out on the scores as they are written, not in binary floating point.
- `samples` gives a 95% interval. It treats the two runs as independent, so it is too wide rather than too narrow.
- `chance` is what guessing scores. `at-chance` means the candidate does no better, and a score well below it usually
  means missing or cut-off answers. `no-headroom` means the original itself only guesses, so the benchmark cannot show a loss.
- `reversed` is a candidate that leads overall but trails on a stratum. `not-scored` names a benchmark that one side lacks.

`coreglass moe-prune-audit eval.json` checks how a pruned MoE performs outside its
specialty and how much its score depends on calibration. This synthetic example
exercises all three checks. Run `coreglass moe-prune-audit --negative-control` to
check the audit without an input file.
Set `prov` to `measured`, `replay`, `modeled` or `demo` to identify the source of the counts.

```json
{"model":"example","prov":"demo","domains":["sql","math"],
 "arms":[{"arm":"cartridge","home":"sql","cells":[
   {"domain":"sql","prompts":10,"solved":9,"solved_cal":9,"think_loop":0},
   {"domain":"math","prompts":10,"solved":1,"solved_cal":4,"think_loop":6}]}],
 "calibration":{"donor_prompts":20,"method":"mean donor logit offset","shipped":false}}
```

- `think_loop` counts the prompts of a cell that ended in an unclosed `<think>` loop. A rate above `--loop-max` (default
  50%) is a finding; the home cell is the reference, so the finding says out-of-domain versus in-domain. An arm that
  records no loop counts is `think-unmeasured`: the check is missing, not fine.
- `home` names the diagonal of its arm; `null` marks a reference arm that has none. A cell more than
  `--drop-min` points (default 50) below its arm's home score is `off-diagonal-drop`; with `chance`, a score no better
  than guessing is `at-chance` if the home score beats that baseline. A domain without a cell is
  `not-scored`, and a home without its cell is `no-diagonal`.
- `solved_cal` grades the same prompts again with the calibration bias vector applied. A gain above `--cal-gap` points
  (default 20) is `calibration-dependent`: the headline must ship the vector to hold, and `shipped: false` is named as
  the blocker. Calibrated cells without a `calibration` block are `cal-unattributed`; a declared calibration without a
  calibrated run is `cal-unmeasured`.
- Scores come from the counts as they are written, in exact fractions; a cartridge that keeps exactly `--drop-min`
  points passes, and a loop rate of exactly `--loop-max` passes.

`coreglass mtp-audit MODEL --parent ORIGINAL` tells whether the multi-token-prediction (MTP) head is still there. Many
tools load a model without it and save it that way. The answers stay the same, but speculative decoding with the head no
longer works, and the export looks smaller than pruning made it. It reads headers and `config.json` only.

- `dropped`: the config declares a head that the file does not have. `partial`: it has fewer MTP layers than declared.
- `dropped-from-parent`: the head and its config entry are both gone, or the original never declared it. Only `--parent`
  can show this.
- `undeclared`: the tensors are there but the config says 0.
- MODEL is a safetensors directory or a GGUF file. A model with missing shards is refused, because a missing head would
  prove nothing. That the head is present does not show that it works.

Two more questions about the head of a GGUF file (Workbook #338). Both are in the app on the **MTP head** screen.

`coreglass mtp-audit MODEL.gguf --url URL` tells whether the head of a local file is the one that is published at URL now,
without a download and without hashing the file. It reads the published file with HTTP Range requests: the header, and
the first 64 KiB of 8 tensors of the head block (`blk.40.*` in Qwen4-35B-A3B). All requests together get 1 second
(`--budget-s`); when that is over the command stops with exit `2` and says how far it came.

- The fingerprint covers the names, types and shapes of all head tensors and the sampled bytes. `stale`: the local head
  has another fingerprint, and the finding names the tensors that differ. Bytes outside the samples are not read, so
  equal fingerprints do not prove equal files.
- Without MODEL, URL is the model: the checks above run on its header, and the fingerprint is printed. `--expect HEX`
  makes another fingerprint a finding (`fingerprint`), from a local file or from URL. `--fingerprint` prints it for a
  local file.
- `--block N` names the head block when its tensors are not called `nextn` or `mtp`. `--samples` and `--sample-kib`
  change what is sampled; two fingerprints compare only when both were made with the same values.
- A file in parts (`-00001-of-00002.gguf`) is read part by part, from the server as from disk. A server that does not
  answer Range requests with 206 is refused, so the file is never downloaded.
- One second is short for a model with a large vocabulary. The header of a Qwen4-35B-A3B file has more than 8 MiB, and the
  check took 2.4 to 23 s on two busy machines. Give `--budget-s 30` for such a file; the two cards of the app that take
  an address have that filled in.
- The address of a file's page on Hugging Face (`/blob/`) is read as the address of the file (`/resolve/`).

`coreglass mtp-audit MODEL.gguf --server-cmd 'llama-server -m MODEL.gguf --cpu-moe --spec-type draft-mtp'` checks a
llama-server command line against the head. The command does not run: the result is modeled from the options, by what
llama.cpp documents in `docs/speculative.md` and what
[discussion #33910](https://github.com/ggml-org/llama.cpp/discussions/33910) found for build b13024. The rules for the order
of options, for variables and for types come from the source of that build.

- `mtp-skipped`: the file has a head and the command has no `--spec-type draft-mtp`, so the server does not draft with
  it.
- `cpu-mtp`: `--cpu-moe`, `--n-cpu-moe N` or an `-ot` override keeps tensors of the head on the CPU while the head
  drafts. `--cpu-moe` names no block, so it takes the head's experts too; `--n-cpu-moe N` does when N is past the head
  block. The first override that matches a tensor wins, so `-ot 'blk\.40\.ffn_\w+=CUDA0'` helps only in front of
  `--cpu-moe`. `--n-cpu-ffn N` does to the dense FFN tensors of a head what `--n-cpu-moe N` does to experts. With
  `-md FILE` or `--spec-draft-hf REPO` the draft file is what drafts, and `--spec-draft-cpu-moe` is the option that is
  flagged.
- `mtp-missing`: the command asks for `draft-mtp`, the file has no head and no draft file is named. With `-hf` there is
  a note instead, also for a file with a head: llama-server drafts with a head file of the repository when there is one.
- Variables in front of the command (`LLAMA_ARG_CPU_MOE=1 llama-server ...`) count, and llama-server reads them before all
  options: no `-ot` comes ahead of `LLAMA_ARG_CPU_MOE`. Variables that are set elsewhere are not seen.
- llama-server may stand behind another program: `env`, `sudo`, `numactl`, `cd DIR &&`, or `docker run -e NAME=VALUE`
  with `llama-server` or the image `llama.cpp:server`. Only its own options and variables count, not those of the program
  in front, or of a command after `;`, `|` or `&&`. A command without llama-server is refused with exit 2.
- Each `--spec-type` adds to the ones before it, and `--spec-default` adds `ngram-mod`, which is not the MTP head. With
  `-md FILE` and no type, llama-server takes the type from that file, so the result is `unknown`.
- The command is read as a POSIX shell reads it. Put a pattern or a Windows path in single quotes. It may have several
  lines with a backslash at the end of each, and comments. A line break without the backslash would end the command in a
  shell: the check reads on, and a note says so.

## Is a memory system worth its tokens?

`coreglass memory-pareto eval.json` checks an evaluation of memory systems for agents (Workbook #357). It asks two
questions: do the questions need the memory at all, and does a system earn the tokens that it stores?

```
$ coreglass memory-pareto eval.json
QA over 2 of 3 questions. Left out: 1 with credit for an empty memory, 0 not tried with one, 0 without a score for each system
  full     1,000 tokens  QA 100.0% (66.7% before the check)  on the frontier
  compact    400 tokens  QA  50.0% (66.7% before the check)  on the frontier
  bulky    1,500 tokens  QA  50.0% (66.7% before the check)  dominated by full, compact
empty-memory-leak: credit with an empty memory on 1 of 3 questions, 0 allowed: q2. Such a question tests what the answer model knows and not the memory, and is left out of the QA
dominated: bulky gets a QA of 50.0% for 1,500 tokens, and full gets 100.0% for 1,000
```

These numbers are made up. Before the check all three systems look equal, so only the cheapest one would be on the
frontier. The input is

```json
{"systems": [{"system": "full", "tokens": 1000}, {"system": "compact", "tokens": 400}, {"system": "bulky", "tokens": 1500}],
 "questions": [{"question": "q0", "empty": 0, "scores": {"full": 1, "compact": 1, "bulky": 1}},
               {"question": "q1", "empty": 0, "scores": {"full": 1, "compact": 0, "bulky": 0}},
               {"question": "q2", "empty": 1, "scores": {"full": 0, "compact": 1, "bulky": 1}}]}
```

- `empty` is the score of the same answer model on the question with an empty memory. MemoraX W1 (arXiv:2612.37536)
  discards each question that gets any credit this way, and so does this. `--max-leaks N` allows N of them, so that a CI
  job fails when a change adds more. They are in no mean in any case.
- `tokens` is the size of the serialized memory that the answers came from. Count it with one tokenizer for all systems.
- A system is on the Pareto frontier when no other one has at least its QA for at most its tokens, and is better in one of
  the two. `--candidate SYSTEM`, or `"candidate"` in the file, names the one that must be there. Without it, each
  dominated system is a finding.
- What was not measured never passes: `leak-not-checked` is a question without `empty`, `not-scored` one that a system has
  no score for, and `no-token-count` a system without `tokens`. `nothing-counted` means that no question is left.
- Scores are from 0 to 1. NaN, infinity and a number that is too large for a float end with exit `2`, and so does any
  other input that cannot be read. Findings end with exit `1`.
- The report has no interval. With few questions a small lead can be noise.

## Was the failure the agent's, the protocol's, or their fit's?

`coreglass mas-fault trace.json` attributes a multi-agent run's failure to a fault layer (Workbook #378). The input
pairs the task's contract — its agents, the handoffs between them with the context keys each requires, its tool
contracts, and what the final answer must look like — with the run's trace. Five evidence channels are scored without
any LLM call: `Y` (the final answer), `Y^m` (each step's own expectation), `K` (each handoff's `d_e^miss`, the share
of required context keys the last delivery on that edge did not carry), `F` (tool calls), and `J` (judge flags).

```
$ coreglass mas-fault trace.json
MAS fault layers, earliest surviving signal first; d_e^miss floor 0.15
attribution: P (protocol) — K at planner->coder
  K planner->coder         d_miss 0.500  1/2 keys, 1 delivery(ies)  FAULT
  K planner->coder  handoff planner->coder carries a d_e^miss of 0.500 (1 of 2 required keys: constraints) *
  suppressed as already-explained: 1 signal(s)
fault: handoff planner->coder carries a d_e^miss of 0.500 (1 of 2 required keys: constraints) -> P (protocol)
```

One fault is counted once: identical signals merge, and a step's own failure that a missing-context handoff already
explains is suppressed as a symptom. The earliest surviving layer gives the attribution: `K` means `P` (the protocol
dropped context — a `d_e^miss` of `--miss F` or more, 0.15 by default), an undeclared edge or a malformed call means
`X` (agent and protocol do not fit), a step's or the final's own failure means `A` (the agent), and a failure or judge
flag that no channel explains ends in `U` (abstain). Exit `1` on findings, `2` on input that cannot be read.

## Is a slow collective rank stagger, the link, or something else?

`coreglass rank-timeline trace.json` reads a multi-GPU per-rank trace (`coreglass/rank-trace/v1`: `link_bytes_per_s`
plus per-rank ordered `compute`/`collective`/`host_stall`/`idle` spans) and decomposes every shared collective's
window into the rank-arrival stagger, the ring all-reduce byte floor, and what neither explains — launch latency,
protocol cost, and stalls folded into the collective spans.

```
$ coreglass rank-timeline trace.json --svg timeline.svg
Rank timeline: synthetic 4-rank all-reduce — 1 finding(s)
rank 0: compute 200 us, collective 2700 us, host stall 0 us, idle 0 us over [0, 2900] us
rank 1: compute 290 us, collective 200 us, host stall 2410 us, idle 0 us over [0, 2900] us
allreduce.1 (4 ranks): window 2755 us = stagger 2405 + wire floor 100 + unattributed 250 us [stagger-dominated]. ...
  Last arrival: rank 1 at 2500 us (spread 2405 us)
```

The dominant piece names the status — `stagger-dominated`, `wire-dominated`, `unattributed`, or `below-bound` (the
traced window beats the byte floor) — and the last arrival names the straggler. `--svg` draws one row per rank with
each collective's arrival spread banded across all rows. Exit `1` on findings, `2` on input that cannot be read.

## Why does omarchy-mlx trail or lead SandRunes / TensorFold on Vulkan decode?

`coreglass vk-decode-xray` runs a zero-compile cross-engine Vulkan decode bottleneck breakdown and
Trace-vs-Physical-Bound audit across `omarchy-mlx` (`MLX_OMARCHY_GPU_PROFILE` NDJSON, `analysis-*.json`,
`decode_steady.py`), `SandRunes` (`SANDRUNE_PROF=1` / `GGML_VK_PERF_LOGGER=1`, `GGML_VK_PIPELINE_STATS`,
`sandrune bench` / `llama-bench`), and `TensorFold` (`engines/vulkan_tf` GPU-timestamped microbenches,
decode summaries, usage JSON, and `vulkan-trace/1`).

```sh
coreglass vk-decode-xray --baseline omarchy-mlx=mlx-profile.ndjson --reference sandrunes=sandrune-prof.log --reference tensorfold=vulkan-tf.log --gpu m5-max --model model.gguf --context 4096 --markdown --emit report.json
coreglass xray report.json
```

It normalizes kernels across all three engines into nine canonical decode stages, separates GPU-active time from
host/queue/sync bubbles, checks each arm against hardware DRAM/compute/launch physical floors (flagging
`below-physical-bound`, `timing-integrity-gap`, `shader-spill`, `host-bubble-dominated`, `launch-tax-dominated`,
`sub-roof-dram-bandwidth`, `non-gemv-tax`, and `workload-mismatch`), and ranks actionable tuning levers. Exit `1`
on findings, `2` on invalid inputs.

## Why did the optimizer refuse a transformation?

Capture the decision at the compiler pass, then inspect or compare the captures offline:

```sh
coreglass optimizer-facts --facts=facts.json
coreglass optimizer-facts --facts=after.json --baseline=before.json --json --emit=diff.json
coreglass xray diff.json
coreglass xray --facts=facts.json --bounds-gate 5
```

Accepts both **Coreglass producer captures** (`coreglass/optimizer-facts/v1`) and native
[FTLC `--facts=facts.json`](https://github.com/rysana-os/ftlc/blob/master/docs/command-line.md#speed)
(`{"ftlc_facts": 1, "opt": N, "functions": [...]}`) captures. Native FTLC facts normalize non-inlined
`calls`, non-vectorized `loops` (with nested pass refusals), effect barriers (`may_throw`, `allocates`,
`syscall`), and register `spill_slots` into canonical refusal records; stdlib `"runtime": true` functions
are skipped by default unless `--include-runtime` is set. Record a refusal where a pass makes its decision;
Coreglass neither reruns the pass nor guesses the reason from the resulting kernel.

```json
{
  "schema": "coreglass/optimizer-facts/v1",
  "producer": "example-gpu-compiler",
  "prov": "demo",
  "refusals": [
    {"kernel": "decode_qkv", "pass": "vectorization", "site": "load-k",
     "reason": "alignment-unproven", "detail": "16-byte loads require alignment; only 4 bytes proven"}
  ]
}
```

`pass` names the transformation, such as `fusion`, `vectorization`, `swizzle`, or `tiling`. Use a stable
`site` within each kernel and pass (for example, a named loop or operand), not a changing IR index. Each
`(kernel, pass, site)` has one refusal per capture; give distinct opportunities distinct sites.
`reason` is a short machine-readable blocker; `detail` is the compiler's explanation. Record an explicit
empty `refusals` list when no refusals were captured. Compare the same producer's captures; a changed reason
or detail at the same site is reported as one change. A missing refusal is **no longer reported**, not proof the
optimization applied. A valid report exits 0 even when it contains refusals. Invalid input exits 2.

## Verify that regression tests catch the bug

`coreglass causal-verify BASE` (Workbook #351) applies only the diff under explicitly selected test paths to a
detached checkout of the baseline. It runs the same command there and on a pristine checkout of `HEAD`; the caller's
checkout isn't used. For example, with the base set to the merge base of the branch:

```sh
coreglass causal-verify "$(git merge-base origin/main HEAD)" \
  --test-path tests/test_clamp.py \
  --cmd 'python -m pytest -q tests/test_clamp.py -k test_negative_clamp' \
  --red-contains 'AssertionError: negative input must clamp to zero' \
  --green-contains '1 passed' --json
```

RED requires the expected exit code (default 1; use `--red-exit-code 101` with Cargo) and a literal failure marker in
the last 32 KiB of output. Choose a marker specific to the regression, not to compilation or test setup. The marker
matches printed output, but pytest also echoes the failing source line, so text copied from the assert in the test can
match that echo without a real exception; prefer a marker that only the failing run prints, and with pytest start it
with `AssertionError: `. GREEN requires exit 0 plus a literal success marker (`--green-contains`) that proves the test
ran, because a skipped test also exits 0 (pytest prints `1 skipped`, unittest `OK (skipped=1)`); ask for something only
a passing run emits, such as pytest's `1 passed`. Use the same file and test selector in both runs, and set the test
paths, command, and markers outside the candidate patch. The command runs real code with your privileges: use only
trusted repositories and tests, or run the gate in an external sandbox. Use a checkout with complete history.

Put `Causal-Mode: strict|advisory|exempt` in the final Git trailer block (choose one value). Strict is the default
without declarations and the strictest declared mode wins across `BASE..HEAD`. A descendant cannot weaken its
ancestor's declaration. An `exempt` declaration needs a nonempty `Causal-Justification:` trailer in the same
commit and records a skip, not a verification. Strict findings exit 1; advisory findings are reported but exit 0.
Bad trailers exit 2 regardless of mode. Worktree errors, process launch errors, and test timeouts also exit 2.


## Output

| File | Reader | Content |
|---|---|---|
| `index.html` | human | all frames, PNG/SVG export, ranked lever table |
| `frames/*.svg`, `frames/*.png` | social, docs | one 1600×900 frame each (`--png --scale 2` gives 3200×1800) |
| `summary.json` | LLM, scripts | `coreglass/summary/v1`: host, ranked findings, gaps in capture |
| `summary.md` | LLM, chat | the same ranking as a Markdown table |

Frames: `hero` · `time` · `bandwidth` · `util` · `flow` · `gaps`. A build with a live capture adds `capture`.
Every number carries provenance: `measured`, `replay`, `modeled`, or `demo`. The `--demo` flag adds synthetic
per-core texture to modeled heatmaps and stamps every frame `DEMO`. The `--anonymize` flag removes host names,
kernel strings, and capture file names before you post frames in public.

Fonts: Inter and JetBrains Mono, subset and embedded (SIL Open Font License, `coreglass/fonts/`).

## Tests

```sh
python3 -m unittest discover -s tests
```

Agents: read [AGENTS.md](AGENTS.md).

## Support

Every bit of support helps keep coreglass alive and free. If you are able, [sponsor on GitHub](https://github.com/sponsors/joshuaswarren) or send a Lightning donation to `joshuaswarren@strike.me` to directly fund continued development and new integrations.

[![Sponsor](https://img.shields.io/badge/Sponsor-%E2%9D%A4-pink?style=for-the-badge)](https://github.com/sponsors/joshuaswarren)

If financial support is not an option, you can still make a big difference: [star the repo](https://github.com/joshuaswarren/coreglass), share it, or recommend it to a colleague. Word of mouth is how most people find coreglass.
