# Coreglass design

Coreglass shows where local inference loses speed on Apple Silicon under Linux.
It reads performance receipts, ranks the levers, and renders six frames, plus a seventh from a live capture.
A human opens one HTML file. An LLM reads one JSON summary.

## Goals

1. Show where time goes: prefill, decode, host, queue, GPU, ANE, sync.
2. Show the constraints: bandwidth, memory, power, queue length, lab gates.
3. Show data flow through host, Vulkan queue, GPU, ANE, and unified memory.
4. Show the speed of each component against two references: macOS and the measured ceiling.
5. Show GPU, ANE, and CPU occupancy as heatmaps.
6. Make every frame a shareable image that tells one story at thumbnail size.

## Rules

Every number has provenance. The `prov` field is one of `measured`, `replay`, `modeled`, `demo`. The
footer of each frame shows a chip for each kind of data in that frame.

The `measured` value is parsed from a receipt by `coreglass ingest-lab`.

The `replay` value is measured elsewhere and typed into a bundle (the committed fixture).

The `modeled` value is derived from measurements by a rule that the frame states.

The `demo` value is synthetic texture from `--demo`. Every frame then carries a red `DEMO` chip.

No stand-in data without a label. A missing input renders as "not captured". It is never filled with a
plausible value.

Standard library only. Python 3.11, no runtime dependencies, no JavaScript build. Chrome is optional and
only makes PNG files.

Frames are products. Each frame is a 1600×900 SVG with a fixed layout. The headline number is at least
64 px, so it stays legible at 400 px wide.

## Data flow

```mermaid
flowchart LR
  N[lab receipts] -->|coreglass ingest-lab| L[bundles/local/lab.json]
  F[coreglass/fixtures/*.json, keyword reference] --> M
  G[coreglass app: window + local HTTP API] -->|drives| T
  G -->|build| M
  T[target host: sampler.py over SSH] -->|coreglass live| D[live dashboard, SSE]
  Z[coreglass ledger run: one frozen suite per day] -->|coreglass run per rep| T
  Z -->|merge each row| J[docs/ledger.json]
  J -->|coreglass ledger render| Y[docs/LEDGER.md]
  T -->|coreglass live| C[captures/*.jsonl]
  C -->|ingest.capture| M
  L --> M[model.load: merge + provenance check]
  M --> A[model.findings: ranked levers]
  M --> V[views: 6 SVG frames]
  A --> S[summary.json / summary.md]
  V --> H[index.html]
  S --> H
  V -->|--png, headless Chrome| P[frames/*.png]
```

## Bundle format (`coreglass/v1`)

A bundle is one JSON object. The `coreglass build a.json b.json` command merges bundles from left to
right. List sections concatenate. A later record with the same `id`, `op`, or `label` replaces the earlier
one. So a measured ingest replaces the replayed fixture value for the same item. The `host` section merges
key by key. Other keys are replaced.

| Section | Shape | Used by |
|---|---|---|
| `host` | `alias, chip, soc, os, kernel, gpu_cores, ane_cores, cpu_p, cpu_e, dram_gbs_spec` | all frames |
| `metrics[]` | `id, component, label, value, ceiling, unit, ref{label,value}` | hero, bandwidth, flow |
| `kernels[]` | `op, null_gbs, contig_gbs` or `kernel_gbs[lo,hi]`, `bound` | bandwidth |
| `request` | `label, caption, phases[{name, lane, ms, prov, note}]` | time |
| `token` | `label, total_ms, n, parts[{name, lane, ms}]` | time, util, flow, hero |
| `staircase[]` | `d1_ms, token_ms` (injected host delay vs token time) | time |
| `paired[]` | `id, component, host, label, linux_ms, macos_ms` | gaps, util, flow |
| `ablations[]` | `id, component, host, knob, metric, delta_pct, takeaway` | gaps, flow |
| `queues[]` | `id, component, label, observed_ms, budget_ms` | hero, flow |
| `limits[]` | `label, value, limit, unit, status` | gaps |
| `power[]` | `label, series[[t_s, W]], unit, metric, host` | gaps |
| `capture` | host, model, kernel, hz, seconds, n, per-core rows, stats, clocks, max_ghz, marks, `run` phases, prov, src (written by `ingest.capture` from a live capture; its power series goes to the top-level `power[]`) | hero, util, capture, summary |
| `sources[]` | strings: the receipt path or citation behind each input | summary |
| `not_captured[]` | strings (a plain list: a later bundle replaces the whole list) | gaps, summary |

`lane` is one of `cpu`, `queue`, `gpu`, `ane`, `sync`, `mem`. The lane sets the color.
Records that carry numbers also carry `prov` and `src` (a receipt path or a citation).

## Findings

The `model.findings` stage turns the bundle into levers. Each lever has a `factor`: how much faster or
smoother the item gets if the gap closes. The list is sorted by factor.

| Kind | Factor | `proven_factor` |
|---|---|---|
| `headroom` | ceiling / achieved | macOS / achieved, if a macOS reference exists |
| `os-gap` | Linux ms / macOS ms | same |
| `geometry` | contiguous GB/s / real-geometry GB/s | none |
| `host-overhead` | token ms / GPU ms | none |
| `constraint` | observed / budget | none |
| `ablation` | 1 + abs(delta %) | none |

A `constraint` factor measures harm (for example desktop stutter), not throughput.
The kind is always shown next to the factor.

`summary.json` is `coreglass/summary/v1`. It holds the host, the ranked findings, the capture's run phases and per-step results as `run`, `not_captured`, `sources`, the bundle digest, and a legend that states each factor rule. `summary.md` is the same ranking as a Markdown table, plus the run phases.

## Frames

| Frame | Question it answers |
|---|---|
| `hero` | What are the four biggest stories, and what are the top levers? |
| `time` | Where does a request spend time? What is inside one decode token? How much host slack exists? |
| `bandwidth` | How fast is each component and kernel against macOS and the ceiling? |
| `util` | Which cores work and which wait during decode? How does the ANE encoder compare with macOS? |
| `flow` | How does one token move through host, queue, GPU, and memory? Where does the ANE connect? |
| `gaps` | What does macOS already prove? What did the knobs do? Which limits bind? What is not captured? |
| `capture` | What did one live run measure on the target, phase by phase? (added when the build has a capture) |

With a live capture in the build, the `util` and `hero` heatmaps show measured per-core CPU rows. They
also show the GPU firmware event row. Without one, they are modeled. The decode heatmap then places the
measured token split on a time axis. It shows CPU during build and submit. It shows GPU during the wait,
at the measured share of the bandwidth ceiling. The ANE heatmap spreads equal work over the measured
Linux and macOS latencies. Per-core variation in a modeled heatmap appears only with `--demo`.

## Live capture

```sh
python3 -m coreglass live m2max                   # dashboard at http://127.0.0.1:8777/
python3 -m coreglass build reference captures/<file>.jsonl -o out/capture --png
```

`--headless` records without a dashboard, `--hz` sets the sample rate (default 10), `--seconds` stops the stream, and the target can be `local` to sample the viewer itself.

The `coreglass live` command sends `sampler.py` over SSH (`python3 -u -`), so the target needs only
Python 3 and no install. The sampler is read-only and needs no root. It prints one JSON line per tick:

| Field | Source | Meaning |
|---|---|---|
| `meta` (line 1) | `/proc/device-tree/model`, cpufreq policies, hwmon, `/proc/interrupts` | host, clusters (E/P0/P1 by max clock; several clusters at the lowest clock are E0/E1), rails, IRQ names |
| `cpu[i]` | `/proc/stat` | busy fraction of core `i` over the tick |
| `khz{cluster}` | `scaling_cur_freq` | cluster clock |
| `w{rail}`, `c{sensor}` | hwmon `power*_input`, `temp*_input` | SMC power rails (W), temperatures (°C); a sensor that refuses the read is absent from the sample |
| `irq{name}` | `/proc/interrupts` | events/s on the GPU firmware mailbox (`<gpu base + 0x8000>.mbox-recv`) and any ANE line |
| `psi`, `mem_gb` | `/proc/pressure/*`, `/proc/meminfo` | pressure and free memory |
| `sys` | `/proc/stat`, `/proc/vmstat`, `/proc/diskstats` | context switches/s, run queue, blocked tasks, major faults/s, swap pages/s, disk read/write MB/s |
| `eng{name}` | `agx_stats`, `ane_stats` | driver busy fraction and jobs/s per device, keyed `gpu0`/`ane0`/`ane1`/… by sysfs device index (see "Producer contract") |
| `gpu{card}` | DRM sysfs (`gpu_busy_percent`, `mem_info_vram_*`) for amdgpu/xe/i915/nouveau; `nvidia-smi` gauges refreshed ~1 Hz | per-eGPU busy %, VRAM, temp, power, SM clock |
| `proc` | the pid in `/tmp/coreglass-watch.pid`; `/proc/<pid>/stat`, `task/*/schedstat` | the workload's CPU cores busy and run-queue wait, top threads, faults/s, RSS |

Lines that are not samples: `{"mark": …}` (a step boundary or a key press). There is also
`{"tokens": {"label": …, "t": [...]}}` (each generated token, on the sampler clock).

On macOS targets the same line format holds with a read-only, unprivileged source set: `cpu` comes from
`host_processor_info` (per-core USER/SYSTEM/IDLE/NICE ticks), `mem_gb` approximates available memory
from `vm_stat` (free + inactive + speculative + purgeable pages, ~1 Hz refresh), `gpu` (`metal:0`) reads
Apple Silicon GPU utilization (`Device Utilization %`, `Renderer Utilization %`, `Tiler Utilization %`) and
GPU system memory (`In use system memory`, `Alloc system memory`) from `ioreg -r -d 1 -c IOAccelerator`
(~1 Hz background refresh), and `model` comes from `sysctl hw.model`. `khz`, `w`/`c` rails, `irq`, `psi`,
`sys`, `proc`, and `eng` (the producer contract lives in Linux sysfs) have no unprivileged macOS source
and are emitted empty. The macOS cluster reports `max_khz` 0 (clock unknown), so ingested bundles carry
no clock series and `max_ghz` is null. Per-kernel Metal shader profiling uses `metal-xray` receipts read
by `coreglass xray`.

The server records every line to `captures/<host>-<UTC>.jsonl`. It fans the lines out over Server-Sent
Events. It also accepts `POST /mark?label=…`, which writes a mark into the capture. The dashboard is one
1600×900 canvas, so `p` saves any moment as a shareable 3200×1800 PNG.

First receipt: on an M2 Max, a pinned busy loop showed P busy 1.000 / E 0.016 and E 1.000 / P 0.005.
An MLX fp16 matmul loop raised the GPU firmware IRQ rate from 4.1/s to 26.0/s and the heatpipe rail
from 4.15 W to 57.02 W.

## Data coverage: what Linux LLM performance work needs

One `coreglass run` with `llm_model` set answers these questions. The `coreglass phases` output prints
them. `summary.json` and `summary.md` carry them for an LLM. The app shows them under the capture.

| Question | Data | Source | Status |
|---|---|---|---|
| How fast is a real request? | prefill tok/s, TTFT, decode tok/s, token gap p50/p99, model load s | LLM step (`llmstep.py`, mlx_lm) | measured |
| Which serving engine is faster here? | the same numbers per engine, side by side; `coreglass compare` frame | `llm_runs` steps (`llmstep.py` in process, `servestep.py` for `mlx_lm.server` and oMLX) | measured, one request at a time |
| What does a token cost the host? | workload CPU ms per token, top threads, run-queue wait, context switches/s | `proc`, `sys` | measured |
| What does a token cost in energy? | J per token = mean system rail over the decode window / decode tok/s | hwmon rails + token times | measured |
| How close is decode to the memory ceiling? | weight bytes read per second = weights GB × decode tok/s | model size × decode rate | modeled (ignores KV-cache reads) |
| Is the CPU, the disk, or memory in the way? | per-core busy, cluster clocks, disk MB/s, faults, swap, PSI | `cpu`, `khz`, `sys`, `psi` | measured |
| Did the driver complain? | kernel warnings and errors during each step | `journalctl -k -p warning` per step, in the manifest | measured |
| How busy is the GPU? | busy fraction, jobs/s, power state | `agx_stats` | waiting on the linux-aurora GPU driver; today the firmware IRQ rate stands in |
| How busy is the ANE? | busy fraction, jobs/s | `ane_stats` | measured where the driver exports it; the probe step needs `ane_cmd` |
| GPU memory bandwidth, cache, and per-kernel time | DRAM bytes, kernel timestamps | no Linux counter yet | not captured: needs an uncore PMU driver or Vulkan timestamp queries in MLX |
| Per-process GPU time | `drm-engine-*` in fdinfo | the linux-aurora GPU driver has no fdinfo usage keys | not captured |
| Same request on macOS | the same numbers under macOS | the `reference` bundle | replay, from the lab |

First LLM receipt, M1 with Qwen3.5 4-bit, 512-token prompt and 128 generated tokens: prefill 408 tok/s,
TTFT 1,450 ms, and decode 42.2 tok/s. The token gap was p50 23 ms / p99 60 ms. Energy was 0.385 J per
token. Workload CPU time was 14.4 ms per token.

## The app

`coreglass` with no arguments runs the app server (`app.run`). It is a local standard-library HTTP server and one
page of plain JavaScript (`apppage.py`), with no build step. The window opens through
`omarchy-launch-webapp`, then `chromium --app`, then the default browser.
The Tools view is made from the argparse parser of the CLI (`app_tools.py`), so a new option has a control at once. It starts
each command as a process of its own. Stop sends that process and its group SIGINT, as Ctrl-C in a terminal does, and kills
it and all that it started after 150 s or a second Stop. The dedicated screens are plain data (`app_screens.py`). `tests/test_gui_parity.py`
fails when a command, an option or a receipt type is missing in the app, and CI runs it on every pull request.
The `coreglass install` command writes a `.desktop` entry and the icon, so the app shows in the
launcher.
What a shell does for the CLI is in `app_output.py`: a result as a file (`Tools.save`, the `> FILE` of a shell) and words
for the way a command ended. Its script is put around functions of the page. The server
answers every request, also one that fails inside the app: the page gets the reason, and the output of the app gets the
traceback.

| Route | Purpose |
|---|---|
| `GET /api/state` | mode (idle, live, run, replay), target, capture, log tail |
| `GET /api/hosts`, `/api/captures`, `/api/phases?name=` | target preflight, capture list, per-phase means |
| `GET /live?embed=1` | the live canvas, fed by the same hub as `coreglass live` |
| `GET /events` | the SSE stream that feeds both dashboards |
| `POST /api/live`, `/api/run`, `/api/replay`, `/api/stop` | start or stop one session at a time |
| `POST /api/build`, `/api/theme` | build frames for a capture; switch theme |
| `POST /api/compare` | share a comparison frame (marked captures, or this run's engines) |

Captures and built frames go to `$XDG_DATA_HOME/coreglass/{captures,out}`. The theme choice goes to
`~/.config/coreglass/app.json`. `synthwave` is the default look. The `omarchy` look reads the active
theme's `colors.toml` from `~/.local/state/omarchy/current/theme/` (or
`~/.config/omarchy/current/theme/`). It maps the file onto the same palette keys, so the frames follow
the user's theme too.

## Hosts and remote runs

The viewer (any x86_64 or arm64 Linux machine with Python 3.11+) drives the targets over SSH.
Targets live in `~/.config/coreglass/hosts.toml` (copy `hosts.example.toml`). A bare SSH alias also
works on the command line. A built-in `local` target (`ssh = "local"`, probed in place with no ssh)
is always synthesized unless the file already defines an `ssh = "local"` entry, so the host list is
never empty on a fresh install.

```toml
[m2max]
ssh = "m2max-linux"                        # SSH alias, key auth
gpu_lock = "/tmp/gpu.lock"                 # flock that serializes GPU work on the target
mlx_python = "/opt/mlx-venv/bin/python"    # optional, enables the MLX probe step
busy_patterns = ["my-benchmark"]           # optional, processes that mean "busy, do not start"
```

The `coreglass hosts` command runs a read-only preflight on each target. It checks hostname, arch,
model, load1, whether the GPU lock is held (non-blocking `flock` test), and processes matching
`busy_patterns`. It also checks whether `mlx_python` exists, and which driver stats files (`agx_stats`,
`ane_stats`) are readable.

The `coreglass run <host>` command refuses when the preflight finds a held GPU lock, load1 ≥ 0.5, or a
busy process, unless `--force`. On a `local` target (`ssh = "local"`) load1 does not refuse: a machine in use
never reads below 0.5, so the run starts and the manifest lists the load under `cautions`. `quiet = true` on
that target keeps the gate, and the ledger sets it for every rep. The `--wait TIME` flag polls that preflight every 60 s and starts as soon
as no blocker remains. At the deadline the run checks once more and refuses. On a host with `gpu_turn`, a
held lock does not block. The run submits one ticket to that FIFO wrapper (`<gpu_turn> -- bash -s`). Its
command is the GPU work itself: a short quiet baseline followed by every GPU step with start/end markers.
The capture starts when the ticket does. Marks follow the markers. The lock is free the moment the script
ends. CPU steps run after the ticket, outside the lock, unless the host sets `cpu_steps = false`. Inside the ticket, CPU load does not block. The
manifest records load1. The run then starts a capture and waits an idle baseline. It runs each step over
SSH with a host's `env` exported first (for example `VK_DRIVER_FILES`, which pins the Vulkan driver MLX
loads), with a mark before and after. Outside a turn, `--gpu-step` wraps the command in
`flock -w 60 <gpu_lock>`. With no steps it runs the built-in probe. The probe spins every P core. It
spins every E core (cluster map from the sampler). It runs an MLX 4096×4096 fp16 matmul loop when
`mlx_python` is set. It runs a real LLM request (`llmstep.py`: warmup, then `llm_prompt_tokens` prompt and
`llm_gen_tokens` generated tokens) when `llm_model` is also set. It runs an ANE step when `ane_cmd` is
set. The ANE step loops `ane_cmd` for the step length under `gpu_lock` and, when set,
`flock -w 60 <ane_lock>`. After each step the run stores the target's kernel warnings and errors in the
manifest. A step that prints a `{"coreglass_result": …}` line gets its result stored too. Each `llm_runs`
entry is one step, labeled by `label`, with its own `python` and `env`. In-process runs use `llmstep.py`.
Server runs use `servestep.py`. It starts the server on a free loopback port and points the sampler at
the server pid. It waits for `/v1/models`, sends an 8-token warmup, then streams one completion with the
same prompt and length. TTFT and token times come from the stream. Token counts come from the server's
`usage` when it reports them. The server's process group is always stopped afterward.

The `coreglass run --set KEY=VALUE` flag overrides one `hosts.toml` key for that run. The value reads as TOML when it parses as TOML (`llm_prompt_tokens=8192`, `env={VK_DRIVER_FILES="/x.json"}`), and as a plain string otherwise.

The `coreglass compare` command turns 2 to 4 of those results (from one run or several) into one
shareable frame, with `compare.json` and `compare.md` for LLM readers.

Each run writes `captures/<host>-<UTC>.jsonl` and `<same>.run.json` (`coreglass/run/v1`). The manifest
holds the host entry, preflight, any blockers overridden, per-step label, command, exit code, wall and
capture times, output tails, and the Coreglass commit.

A ledger server cell stores artifacts under `captures/cells-<label>-<UTC>-<unique>/`.
Each variant retains benchmark stdout, benchmark stderr, and the server's combined stdout/stderr log.
The directory also retains the received transport streams as bytes before decoding a separate parse view.
The adjacent `.run.json` manifest (`coreglass/cell-run/v1`) records the ticket exit status and stack identifiers.
It includes the Coreglass commit, command, script hash, and each part's status, size, and SHA256.
The ledger row's `artifacts` field references this manifest relative to the capture store.

The cleanup trap drains the server before exporting files, including on early exit or handled signals.
It polls after TERM for 15 seconds, then sends KILL and polls for one more second without an unbounded wait.
If the TERM grace expires, it does not export or remove the temporary files.
The manifest records `incomplete: true` and `preserved_work` with that directory, even if KILL stops the server.
This preserves files without claiming a complete shutdown log. It does not grant further target access or cleanup.
Unique allocation and exclusive manifest creation prevent evidence overwrites.
Received sections use base64; incomplete or malformed sections remain marked in the manifest.
A disconnected transport cannot recover bytes that never arrived.
An evidence-write failure prevents the run from producing a ledger row.

The `coreglass live <any> --replay <capture> --speed N` command plays a capture through the dashboard,
marks included.

Verified 2026-10-02 from an x86_64 viewer against an M1, an M1 Max, and an M2 Max laptop. The viewer
itself also ran on the M1 (aarch64, Python 3.14, Chromium PNG export).

## Per-core GPU and ANE data: why not yet, and how (implementation spec)

This section is the brief for driver work. Coreglass already consumes the interface in
"Producer contract" below. When a driver exports it, the dashboard and frames switch from the IRQ proxy
to measured busy time with no Coreglass change.

### Why the data is missing today

Neither driver exports busy time. Measured on an M1 Max (2026-10-02):

The linux-aurora GPU driver has no fdinfo `drm-engine-*` or `drm-cycles` keys. Its debugfs has only
`clients`, `gem_names`, and `name`. Runtime PM reports `unsupported` for the GPU device.

The ANE device (`/sys/class/accel/accel0`) stays runtime-PM `active` all the time. Its genpd domains
(`ane_sys`, `ane_set0`..`ane_set5`) stay on. Neither shows work.

The only live engine signal is the GPU firmware mailbox interrupt rate
(`<gpu base + 0x8000>.mbox-recv` in `/proc/interrupts`). It rises 6x under an MLX matmul. It is an
activity proxy, not busy time.

### GPU, cheapest first

1. Firmware stats → device busy time (do first). The AGX firmware already sends `Utilization`
   (`util1`..`util4`), `PowerState` (`pstate`, `active`, `poweroff`), `PowerOn`/`PowerOff`
   (`on_time`/`off_time`), `FwBusy` (`busy`), `AvgPower`, and `Temperature` messages. The linux-aurora GPU
   driver decodes them and only debug-logs them: `StatsChannel::poll` in the driver's `channel.rs`, message
   layout in `fw/channels.rs` (`StatsMsg`), log class `StatsCh` = bit 18 of the `debug_flags` module
   parameter. Work: keep the latest values and cumulative counters in the device, export them per the
   producer contract, and validate field meaning against a controlled MLX load. Kernel work lands in
   linux-aurora (aurora-silicon/linux, base `aurora-wip`).
2. Per-core work assignment. Mesa (joshuaswarren/mesa-1) lowers `load_core_id` to `AGX_SR_CORE_ID`
   (in the compiler's `agx_compile.c`, `agx_opcodes.py` special register 20). An instrumented MLX kernel
   can count workgroups per core, bracketed by Vulkan timestamp queries. Honeykrisp disables
   `VK_KHR_shader_clock` (`hk_physical_device.c`), so per-workgroup intervals need a proven clock source
   first. This measures assignment, not idle time.
3. Hardware counters. True per-core occupancy needs the AGX performance counter blocks. No public map
   exists. Route: macOS Metal counter sets (`MTLCounterSet`) captured next to an m1n1 hypervisor trace.

### ANE, cheapest first

1. Per-submission timeline (do first). In omarchy-ane, `ane_submit` (`ane/src/ane_drv.c`) is
   synchronous behind `engine_lock`. The `ane_tm.c` code reads the TM event timestamp (`TM_IRQ_TMST`) and
   discards it. Work: a preallocated ring with submit, TM push, completion, the TM timestamp, task count, and result,
   plus the cumulative counters in the producer contract. No allocation or formatting in the hot path.
   M2 (T6021) uses the firmware/RTKit path and needs the same counters from its CSNE command path.
2. Per-task counters. Public RE notes claim 24 per-task-descriptor counters behind an enable flag.
   Unverified. Validate on macOS before porting.
3. Per-NE-core data. No evidence yet. HWX descriptors carry no core mask, so per-core occupancy
   cannot be inferred from task shapes and timing.

### Producer contract

Each driver exports one read-only sysfs file (mode 0444, no root needed) on its platform device:

| Engine | Path | Owner |
|---|---|---|
| GPU | `/sys/class/drm/card*/device/agx_stats` (the card bound to the linux-aurora GPU driver) | linux-aurora GPU driver |
| ANE | `/sys/class/accel/accel*/device/ane_stats` | omarchy-ane |

The sampler reads every match, not just the first: `card0` samples as `gpu0`, `accel0`/`accel1` as
`ane0`/`ane1`, so a dual-ANE host reports both engines.

Format: one `key value` pair per line, ASCII, integers only. Unknown keys are allowed and passed
through. Coreglass reads these keys:

| Key | Type | Meaning |
|---|---|---|
| `busy_ns` | cumulative u64 | nanoseconds the engine executed work since boot (GPU: firmware busy/active time; ANE: sum of submit-to-completion) |
| `jobs` | cumulative u64 | completed submissions since boot |
| `pstate` | gauge | current performance state index (GPU) |
| `power_mw` | gauge | firmware average power in milliwatts, if the firmware reports it |
| `util1` .. `util4` | gauge | raw firmware `Utilization` fields, unscaled, until their meaning is validated |
| `gpu_ane_overlap_pct` | gauge | percent of the sampled window where GPU and ANE were both executing work, 0-100; written by whichever engine can see both timelines |
| `host_fence_stall_ms` | cumulative u64 | milliseconds the host blocked on engine fences since boot (the pipeline-bubble total; rate = delta / dt) |
| `transient_ane_bank_mib` | gauge | MiB of SRAM bank space the ANE pipeline currently holds for transient intermediates |
| `prefix_block_granularity` | gauge | KV prefix-cache block granularity the ANE pipeline was compiled for, in driver-defined units |
| `dvfs_level` | gauge | clock level the ANE driver currently asks the power manager for; -1 when it holds none, which is also what an idle, powered-down ANE reads |
| `boost_held` | gauge | 1 while the ANE driver holds its CPU-cluster boost |

Cumulative counters never reset while the device is bound. A reader at any rate computes
`busy = Δbusy_ns / Δt` and `jobs/s = Δjobs / Δt` without missing work between reads. The ring-buffer
timeline for item 1 of each engine goes in debugfs lines
`seq submit_ns start_ns end_ns tasks rc [tmst [aux]]`, newest submission first, for per-submission views.
A driver may append columns, never insert or reorder them; xray skips the ones it does not know when the
header names the ring. omarchy-ane's `aux` is the clock level it held at submit + 1, and 0 when it held none;
xray then reports exec time per level.
omarchy-ane registers the ANE ring at `/sys/kernel/debug/ane/ane_timeline` (die 0) or
`/sys/kernel/debug/<device>/ane_timeline`. `doctor` may describe a remote target and debugfs is
root-only (0700), so it inspects neither: the capture command it prints lets the root shell on the
target pick the node at capture time (die 0 first, then the device node; exit 1 with "no ANE ring on
this kernel" when there is none), with the `MLX_OMARCHY_GPU_PROFILE` capture as the alternative.
aurora-linux has no `agx_timeline` producer yet, so doctor never suggests one. A `sudo sh -c 'cat …'` dump of the ring parses as an xray timeline receipt
(`coreglass xray ane.timeline`), split into exec spans (start to end), the in-driver dispatch
interval (submit to start), and the host gap between calls (one submission's end to the next
submit). The sysfs file is what the live sampler polls at 10 Hz.

Acceptance for each producer:

1. The file exists, is readable without root, and matches the format above. The `coreglass hosts`
   command lists it under `stats` (`agx_stats`, `ane_stats`, plus `drm:<driver>` for the card's DRM
   driver — `asahi`/`apple` on Apple Silicon under Asahi Linux, `aurora` under the Aurora kernel the
   m5 runs — and `vulkan:honeykrisp` when the Honeykrisp ICD is installed, by name or as Mesa's
   `libvulkan_asahi.so` behind `asahi_icd.<arch>.json` beside an Apple GPU (distro Mesa ships that file
   on every host), so local profiling on an m5 shows its GPU instead of hiding it).
2. Run `coreglass run <host>` with the built-in probe (set `ane_cmd` for the ANE step). Then run
   `coreglass phases captures/<file>.jsonl`. `gpu_busy` (or `ane_busy`) reads ≥ 0.9 in the matmul (or
   ANE encoder) phase and ≤ 0.05 in the idle phase.
3. `busy_ns` advances by no more than wall time per tick, and `jobs` matches the submissions the workload
   made (± 1).
4. Reads add no measurable overhead to a decode benchmark (same tok/s within run-to-run noise).

## Real data: what plugs in today

`coreglass ingest-lab --root <artifacts dir>` (or `$COREGLASS_LAB_ROOT`) reads these receipt formats:

| Artifact | Parser | Bundle section |
|---|---|---|
| `*HostProfile*/<run>/hp-sanity.json` (else the largest `hp-*.json`) | `ingest.host_profile` | `request`, `host.kernel` |
| `*HostProfile*/<run>/host-split.json` | `ingest.host_profile` | `token` |
| `*HostProfile*/<run>/staircase.jsonl` | `ingest.host_profile` | `staircase` |
| `*GemvBw*/<window>/<op>.ndjson` (`k: "pat"`, `null_*` and `contiguous_*` arms) | `ingest.gemv_window` | `kernels` |
| `*GemvBw*/<window>/env.txt` (`load1=`, `psi_cpu_avg10=`) | `ingest.gemv_window` | `limits` |
| `AneSpeed/<run>/enc-*.log` (`exec ms over N calls: ... median X`) | `ingest.ane_run` | `paired` |
| `AneSpeed/<run>/power-*.tsv` (`t  total_uW  heatpipe_uW`) | `ingest.ane_run` | `power` |

Without flags, ingest picks the newest HostProfile run and the newest GemvBw window.
An ANE run needs its macOS pair, because a Linux latency alone is not a gap:

```sh
python3 -m coreglass ingest-lab --root <artifacts dir> \
  --ane <artifacts dir>/AneSpeed/<run> \
  --ane-macos-ms 89 --ane-host "M2 Max" --ane-id ane.encoder.m2max
python3 -m coreglass build fixtures/apple-silicon-linux-2026-10-02.json bundles/local/lab.json -o out/lab --png
```

### Add an adapter

1. Write a function `adapter(run_dir, root) -> dict` that returns a partial `coreglass/v1` bundle.
2. Set `prov: "measured"` and `src` (path relative to the artifacts root) on each record.
3. Call it from `ingest.ingest`, and add a CLI flag if the run cannot be found by glob.
4. Add one test in `tests/test_coreglass.py` that parses a small real-format sample.

### Next adapters (not built)

The `omarchy-mlx/scripts/collect_deep.py` archives (`schema_version` 1; sections `quick`,
`environment`, `correctness`, `benchmark`, `profile`, and start/end `thermal`) plug in. The
`benchmark.matmul[].tflops` value gives a compute ceiling. The `thermal` section fills the thermal gap.

The `AneSpeed/<run>/freq-*.tsv` files hold CPU cluster clocks during ANE runs, for the idle-state
ablations.

The HostProfile `perf` reports (`report-dso.txt`, `report-sym.txt`) hold host time by library.

The last one is a macOS side of each paired run, parsed from its own receipt instead of
`--ane-macos-ms`.

## X-ray profiler receipts (`coreglass xray`)

`coreglass xray <receipt> [...]` (`coreglass/xray.py`, with the parser, report, diff, rendering and vendor
analyzers in `coreglass/xray_*.py`) is a separate path from bundle ingest: it reads the
profiler receipts the fleet's `*-xray` tools emit and prints one bottleneck-attribution + roofline-headroom
summary (`coreglass/xray-report/v2`; see README "X-ray receipts" for the receipt table). Timeline traces
(omarchy-mlx GPU profile streams, `sushi.timeline.v1`, Chrome traces) decode to one span shape (track, name,
start, duration); one aggregator turns spans into a `timeline` row per track, attribution rows per span name,
and a busy-share headroom row for device tracks. `matmul_rate.py` adds the FLOP rate of prefill matmuls and the weight
bandwidth of decode matmuls to omarchy-mlx profiles. The profile records no shapes, so it derives every shape that the
element count, the workgroup counts, the allocator-rounded buffer sizes and the decode calls on the same weights allow.
The row holds the lowest rate, with the highest in `at_most`. `--diff` calls such a row better or worse only when both
sides know the shape equally well or the ranges do not overlap. Per-call latency receipts (ane-run, mil-hwxc benchmark) and
compile statistics (mil-hwxc plan, shaderdb) land in the same `timeline` and `compile` sections. `--summary [N]`
adds the ranked bottleneck view (`coreglass/xray-summary/v1`): top attribution shares, largest headroom factors,
and busiest device tracks, each tagged with the receipt that produced it. It does not go through
`coreglass/v1`; `--bundle` converts only the headroom rows into `metrics` for `coreglass build`. Every row carries
three provenance tags: `tool` keeps its v2 value (the `tool:kind` flavor on attribution and headroom rows, the
bare name on timeline and compile rows), `tool_name` is the bare tool name (`cuda-xray`, `metal-xray`) for
grouping, and `tool_kind` is the receipt flavor (`cuda-xray:analyze`, `metal-xray:stream-xray`) for uniform
filtering across all row types. The report's `evidence`
block is the anti-fabrication envelope: `observations` are raw receipt facts (ANE op names print verbatim —
their semantics are not modeled), `inferences` are the `prov: modeled` rows, `unknowns` are things a parser saw
but cannot interpret (every SASS mnemonic outside the LDL/STL/BAR model prints verbatim, and a kernel with no
dump-sass section is "analysis not run", never zero instructions), and `limitations` name truncation bounds and
skipped receipts. The rules are
the same as everywhere else: raw counters are `prov: measured`, derived percentages name their rule and are
`prov: modeled`, and a missing ceiling renders as "no ceiling" — never a plausible fill.

`coreglass xray --json` keeps compiler resources on each `kernels` entry, including kernels outside the display limit.
`occupancy.pct` is a model. Vulkan reports the driver's subgroups per SIMD or names the register model.
Metal reports the lowest workload `occupancy_factor` as a percentage. A dispatch's `lane_fill_pct` counts lanes
used in its sample workgroup. Neither lane fill nor the PSO thread limit measures runtime occupancy.

`shared_memory` gives bytes per workgroup and the memory space (LDS, workgroup or threadgroup).
Metal prefers PSO reflection to an AIR estimate. `pct_of_limit` needs a reported per-threadgroup limit.
`warnings` contains `register-spill` for positive compiler spill counts. The units stay separate in `counters`:
`spilled_registers`, `spill_ops` or `spill_bytes`. Scratch space alone does not prove a spill.

`coreglass xray --validate REPORT.json` (`coreglass/xray_schema.py`, `coreglass/xray-schema/v1`) checks that
shape mechanically instead of trusting it: a saved report goes through the report contract, anything else that
parses as a receipt goes through the per-receipt one. It reports `{path, severity, message}` findings at the
offending JSON path and exits 1 on any `error` (warnings never fail). Errors are structural — a missing section,
a wrong type, a `prov` outside `measured|modeled|replay|demo|reflection`, a `share` outside `[0, 1]`, a row whose
`src` is missing from `sources`, an `evidence.inferences` entry the report did not mark `prov: modeled`, busy
time past its own window. Warnings are advisory: an attribution key one receipt emits twice, a report with no
rows. The three target parsers (`cuda-xray analyze`, `metal-xray analyze`, `cpu-xray` live receipt) are held to
it by `tests/test_xray_counters.py`, which also pins the counters each producer emits and this parser had been
dropping — the SASS census and the occupancy cliff (cuda-xray), the loop/CFG shape and per-iteration byte
volumes (metal-xray), the latency ladder and the `static_score` provenance of a source scan (cpu-xray).

### Dispatch counters in `coreglass xray`

Honeykrisp `HK_FRAME_ANATOMY` on M5 Max (G17C) marks a whole stream with `matrix=1`.
`nax_stream_dispatches` counts all dispatches on those streams, including non-matrix work.
`nax_stream_time_ns` sums the streams with two valid GPU stamps. Neither measures NAX utilization.
For that, use Metal `gpudebug` counters. A `profiles` object maps run names to separate debugger exports.
Each run keeps its own Neural Accelerator utilization, limiter and difference in percentage points.

For instrumented `vulkan-trace/1` GPU spans, place measurements in `spans[].counters`.
X-Ray sums `dispatch_stall_cycles`, `nax_active_cycles` and `nax_stall_cycles` per dispatch name.
Supply per-dispatch deltas, not cumulative readings. `subgroup_occupancy_pct` is a percentage from 0 to 100.
The report gives its arithmetic mean over dispatches that reported it. Missing counters stay absent.
A gap between timestamps does not measure a stall. In each Honeykrisp compute kernel, `occupancy.subgroups_per_core`
models resident SIMD32 groups against the 32-group limit per core. This limit comes from compiler statistics.

On ARM64, `perf stat` text, CSV and JSON accept named SME events and Arm C1-SME2 `CME_*` events.
X-Ray keeps `CME_CYCLES` separate from CPU cycles. The DP0, DP1 and LD dispatch stall counts can overlap.
C1 membench CSV reports median cycles and L1D refills per load for each mode and footprint at full PMU coverage.

## Trace versus physical bounds (`coreglass physical-bounds`)

`coreglass physical-bounds PROFILE.json --emit report.json` checks a normalized `coreglass/physical-bounds/v1`
profile offline. At least one row is required across the `collectives`, `rooflines`, `swizzles`, `prefix_kv`, `macos_memory` and `repeat_jitter`
arrays. Any array may be omitted. Each row can have a `name`. See the
[synthetic profile](../tests/fixtures/receipts/physical-bounds.json) for a complete example.

You can also give `physical-bounds` a `coreglass/rank-trace/v1` trace directly. For each collective shared by at
least two traced ranks, it uses the window from first arrival to last completion, the measured arrival spread,
and the trace's byte counts and rate. Capture all participants with a common clock. Rank-level host stall totals
are not copied into a collective's window. The same `repeat_jitter` array can accompany the trace.

- **Collectives:** Supply `ranks` (at least two), the `observed_us` duration of one collective, and the one-way
  `link_bytes_per_s` ceiling available to the rank on the modeled path (not the sum of send and receive rates).
  For ring all-reduce, `payload_bytes` is the full input tensor on one rank, expressed in the wire representation;
  reduce-scatter plus all-gather sends `2 × (ranks − 1) / ranks × payload_bytes` per rank. For another algorithm or
  a known TX byte count on the limiting rank, give `wire_bytes_per_rank` instead. The byte floor is TX bytes divided
  by the matching rate. It excludes startup, synchronization, protocol latency, and contention. Below the floor,
  check the inputs and trace scope. At **5× or above**, check attribution before blaming communication: a long span
  does not separate real link time from rank stagger or host stall. If available, report `rank_arrival_spread_us`
  (synchronized rank timestamps) and `host_stall_us` within the same observed window. Neither is inferred from the
  gap, and the two may overlap; the check never adds or subtracts them.
- **Shared prefix (`prefix_kv`):** Supply `prefix_kv_bytes` for one copy of the common keys and values,
  `agents`, `agents_per_read`, `dram_bytes_per_s` and the prefix kernel's `observed_us`. The grouped
  floor assumes one read per group, including a partial group. The per-slot floor assumes one read
  per agent. Neither includes private tails or merge work. Above 100% of the grouped roof, check
  whether the cache served some reads. The ratio of the two floors is not a measured speedup.
- **macOS process (`macos_memory`):** Record the live `phys_footprint_bytes` sample separately from
  the process high-water mark `ru_maxrss_bytes`. A missing counter is a finding. Optional
  `first_load_ms` and `specialization_ms` are separate intervals that can overlap. Use one named
  row per process so a cold load cannot be confused with a later inference sample.
- **Roofline:** Give `flops` and total read plus write `hbm_bytes` for the same workload window, and device ceilings
  `peak_flops_per_s` (same precision and FLOP-counting convention) and `hbm_bytes_per_s`. FLOP/B below the device
  ridge (`peak_flops_per_s / hbm_bytes_per_s`) indicates an HBM-bound model; above it indicates compute-bound.
  At the ridge the ceilings meet. Use HBM traffic, not tensor capacity or bytes served by caches. A modeled regime
  is not evidence of achieved utilization. When optional `observed_us` is also given, the check computes the
  physical roofline floor (`max(flops / peak_flops_per_s, hbm_bytes / hbm_bytes_per_s)`) and flags
  `below-bound` (`< 1×`) or `check-attribution` (`>= trace_gap_threshold`, default `5×`).
- **X-Ray automatic anomaly gate (`--bounds-gate`):** `coreglass xray` evaluates `physical_bounds.gate_report`
  across physical-bounds, rank-timeline, mem-cliff, roofline, kernel-roofline, DRAM-floor launch rates,
  and cross-receipt model-roofline vs measured decode throughput joins, emitting `bounds_gate`
  (`coreglass/bounds-gate/v1`) whenever at least one physical bound is checked. A bandwidth comparison
  against an empirical reference (such as EXL3 read rate) is not a physical bound by itself. Decode
  floor/throughput pairs join only when both sides carry the same model, context, and device metadata;
  unidentifiable or mismatched pairs are skipped rather than compared. The aggregate report carries that
  identity in `workloads`, keyed by receipt source path, so a saved report can be gated again.
  `--bounds-gate MULT` exits `3` when any anomaly fires or when no physical-bound check could be evaluated.
- **Swizzle:** Give `global_k`, `tp`, and `block_k` for an equally **K-sharded** kernel. Divide K by TP *before*
  rounding up to `BLOCK_K`; efficiency is useful local K divided by padded local K. The report shows both the local
  padding and the same tile's TP=1 efficiency. A 1536-wide K at TP=16 with `BLOCK_K=256` uses 96 of 256 lanes
  (37.5%, vs 100% at TP=1). The guard flags efficiency below `min_swizzle_efficiency` (top-level fraction,
  default `0.8`). It does not model uneven K shards, N sharding, or how effectively a kernel skips padded work.

- **Repeat jitter:** For each cohort give at least three `repeats` of the same workload and load, each containing the
  device-timed `gpu_compute_us` (the same GPU work per repeat, excluding host gaps) and end-to-end `wall_rps` from
  that same repeat. Compare the two sample coefficients of variation (`100 × sample standard deviation / mean`),
  not pooled GPU and wall timings. The check flags `wall-only-jitter` when GPU compute CV is at most **0.7%** but
  wall RPS CV is at least **5%**. The synthetic receipt exercises a **0.7% vs 24%** split. If both vary, it does
  not label the jitter wall-only. Optional measured `host_stall_us` on individual repeats is reported separately
  with coverage; the split alone does not prove a host stall or explain a particular one.

Exit codes are 0 for no findings, 1 for a trace, padding, or wall-only jitter finding, and 2 for an unreadable or
invalid profile.
`--json` prints the modeled report. Both the input and emitted JSON can be opened with `coreglass xray`.

## Memory saturation and cache cliffs (`coreglass mem-cliff`)

`coreglass mem-cliff PROFILE.json --emit report.json` checks a normalized `coreglass/mem-trace/v1`
profile offline: a device `peak_bytes_per_s` DRAM roof, a `cache` label (`L2`, `SLC`, ...), and one row per
profiled kernel. Each row gives `duration_us`, the `demand_bytes` the kernel asked the cache hierarchy for
(the L2/SLC demand-side traffic a Metal, CUDA, or Vulkan profiler reports), and the `dram_bytes` that actually
reached DRAM for the same window. A measured `hit_rate` (0..1) may be given instead of the estimate. See the
[synthetic profile](../tests/fixtures/receipts/mem-trace.json) for a complete example.

- **Saturation:** `achieved_bytes_per_s = dram_bytes / duration` against the peak roof. At **85% or above**
  the row is `saturated` — the bound is bandwidth, and only less DRAM traffic helps. Above the roof the row is
  `above-roof`, which names a counter-scope or calibration problem, not a speedup.
- **Hit rate:** `1 - dram_bytes / demand_bytes` is the share the cache served; DRAM traffic above demand
  (write allocate, dirty evictions, another engine in the window) floors the estimate at zero. A row the cache
  rescues (`hit_rate` ≥ 0.5) below the roof is `cache-rescued`; a row under the roof the cache does not serve is
  `memory-light` — its bound is elsewhere.
- **The cliff:** rows carrying `working_bytes` are swept in size order. The first footprint whose hit rate
  collapses (a ≥ 0.25 absolute fall, or below 0.2 after a footprint that held ≥ 0.5) is `cache_cliff_at`, and the
  largest footprint that still hit is the effective cache capacity estimate — the tile size an RSI lane works
  against. A sweep that never hit has no cliff: the working set never fit.

Statuses and the cliff are findings; exit codes are 0 for no findings, 1 on a finding, and 2 for an unreadable
or invalid profile. Both the input and emitted JSON open with `coreglass xray`.
## Per-rank timelines and rank stagger (`coreglass rank-timeline`)

`coreglass rank-timeline TRACE.json --emit report.json --svg timeline.svg` reads a `coreglass/rank-trace/v1`
per-rank trace: `link_bytes_per_s` plus `ranks`, each carrying its ordered, non-overlapping `spans` of
`compute`, `collective`, `host_stall`, and `idle` (spans carry `start_us`/`end_us`; a collective span also names
its collective and carries `payload_bytes` or `wire_bytes_per_rank`, the same two byte keys as
`physical-bounds`). Every rank that joins a named collective must carry the same byte count on a distinct rank.

Each shared collective is decomposed at rank resolution: per-rank arrival times, the arrival spread (last minus
first arrival, the rank stagger), the ring all-reduce byte floor over the member count, the window end to end,
and what remains — launch latency, protocol cost, and stalls folded into the collective spans. The dominant piece
names the status: `stagger-dominated` (the late arrival alone covers the wire floor), `wire-dominated`,
`unattributed` (neither stagger nor the floor covers it), or `below-bound` (the traced window beats the floor,
which contradicts the trace scope or the byte count). The last arrival names the straggler rank. Per-rank totals
split compute, collective, host stall, and idle. See the
[synthetic trace](../tests/fixtures/receipts/rank-trace.json) for a complete example.

`--svg` writes the timeline: one row per rank, spans colored by class, and every collective's arrival spread
banded across all rows so the straggler reads at a glance. Exit codes are 0 for no findings, 1 for a
below-bound, stagger-dominated, or unattributed collective, and 2 for an unreadable or inconsistent trace.
`--json` prints the report; both the input and emitted JSON can be opened with `coreglass xray`.

## Eval receipts (`coreglass eval`)

`coreglass eval` (`coreglass/eval.py`) scores roofline distance and stream quality for dynamic swarm scaling
(`coreglass/eval/v1`). Every scored row is `y` against `y_star` with a signed `distance = y - y_star` and a
`sense`: roofline receipts (`coreglass/roofline/v1`) contribute cost rows (`y` = `measured_ms`, `y_star` =
`floor_ms`), X-ray reports contribute share rows (headroom `value` vs `ceiling`), so a negative share distance
is unspent budget, not a regression. `NANOCLIMB_SCORE` is the documented aggregate:
`100 * mean(clamp(y*/y, 0, 1))` for cost rows and `y/y*` for share rows. It is a repo baseline — the workbook's
named research dossiers are not in `docs/research/dossiers/` yet; a later dossier supersedes it in the open,
with the per-row distances kept either way.

`--host NAME` reuses the run path's isolation (preflight, blockers, `gpu_lock`) to run the target's configured
LLM probe steps and scores each run with `coreglass/streaming/v1` (`coreglass/streaming.py`): minute buckets of
token stamps (`--bucket-s`, default 60 s; a token exactly on an edge starts the next bucket and an idle minute
stays an empty row), `rtf = gap * R` per bucket (`--realtime-tok-s`, default 10 tok/s; nearest-rank p50/p95 by
the same quantile rule as xray), overall RTF over the whole stream, and VRAM drift counters against the first
sample of llmstep's per-token `mem_gb` series (empty when the MLX build lacks the metal counters).
Unrecognized receipts land in `skipped` with a reason, and the score of zero rows is `null`, never zero.

## Shareable output

The `--png --scale 2` flags write 3200×1800 PNG files through headless Chrome.

The `--anonymize` flag removes host names, kernel strings, and capture file names from every frame and
summary.

In the page, `←`/`→` change the frame, `p` saves a 2× PNG, `s` saves the SVG, and `w` shows all frames
in one column. "Copy LLM summary" copies the Markdown summary.

The frame IDs are URL fragments (`index.html#gaps`), so a link opens one frame.

## Privacy

The repository is public. Targets live in the user's `~/.config/coreglass/hosts.toml`, and lab
receipts stay wherever `--root` points. The `bundles/local/`, `captures/`, and `out/` directories are git-ignored, because they hold host
names and measured data. Committed images are built with `--anonymize`.
