# Every command and option

Generated from `build_parser()` with `tools/gen-cli-docs.py` — the same catalog the app's screens
render, so this page cannot name an option the CLI does not take. `tests/test_cli_docs.py` fails when a
row here drifts from the catalog. Every command also takes `--json` where a receipt is printed, and
`--help` always names every option of that command.

## Capture and share

### `app`

open the Coreglass app window (default)

| option | kind | default | what it does |
|---|---|---|---|
| `--port` | number | `8777` | port of the app on 127.0.0.1 (default 8777) |
| `--no-window` | flag | - | serve only; open http://127.0.0.1:<port>/ yourself |

### `install`

add Coreglass to the app launcher (desktop entry + icon)

No options.

### `hosts`

preflight each target: reachable, arch, model, quiet, GPU lock, MLX

| option | kind | default | what it does |
|---|---|---|---|
| ``names` (argument)` | text | `-` | hosts.toml names or ssh aliases (default: every configured host) |

### `doctor`

which profiling backends are live on a target (Honeykrisp AGX, ANE, RADV, Xe, CUDA, Metal, CPU), why the others are not, and the capture command `xray` reads

| option | kind | default | what it does |
|---|---|---|---|
| ``target` (argument)` | text | `local` | hosts.toml name, ssh alias, or 'local' (default) |
| `--json` | flag | - | print the backend table as JSON |

### `probe`

another name of doctor: which profiling backends are live on a target (Honeykrisp AGX, ANE, RADV, Xe, CUDA, Metal, CPU), why the others are not, and the capture command `xray` reads

| option | kind | default | what it does |
|---|---|---|---|
| ``target` (argument)` | text | `local` | hosts.toml name, ssh alias, or 'local' (default) |
| `--json` | flag | - | print the backend table as JSON |

### `run`

capture a host while running steps on it; refuses unless the host is quiet

| option | kind | default | what it does |
|---|---|---|---|
| ``host` (argument)` | text | `-` | hosts.toml name or ssh alias |
| `--step` | text | `-` | shell step on the target |
| `--gpu-step` | text | `-` | step run under the GPU lock |
| `--probe` | flag | - | add the built-in P/E spin + MLX matmul steps (default when no steps are given) |
| `--seconds` | number | `10` | length of each built-in probe step |
| `--baseline` | number | `8` | idle seconds before the first and after the last step |
| `--gap` | number | `4` | idle seconds between steps |
| `--hz` | number | `10` | samples per second (default 10) |
| `--port` | number | `8777` | port of the dashboard on 127.0.0.1 (default 8777) |
| `--headless` | flag | - | record only, no dashboard |
| `--force` | flag | - | run even if the host is busy or its GPU lock is held |
| `--wait` | text | `0` | wait up to TIME (e.g. 600, 45m, 3h) for a busy host to become ready, then run |
| `--record` | file | `-` | capture path (default captures/<host>-<UTC>.jsonl) |
| `--set` | text | `-` | override one hosts.toml key for this run; VALUE is TOML when it parses as TOML (e.g. llm_prompt_tokens=8192, env={VK_DRIVER_FILES="/x.json"}), else a plain string |

### `live`

stream counters from a host (or replay a capture) into the live dashboard

| option | kind | default | what it does |
|---|---|---|---|
| ``host` (argument)` | text | `-` | hosts.toml name, ssh alias, or 'local'; ignored with --replay |
| `--hz` | number | `10` | samples per second (default 10) |
| `--record` | file | `-` | capture path (default captures/<host>-<UTC>.jsonl) |
| `--port` | number | `8777` | port of the dashboard on 127.0.0.1 (default 8777) |
| `--seconds` | number | `-` | stop after this many seconds |
| `--headless` | flag | - | record only, no dashboard |
| `--replay` | file | `-` | play a recorded capture .jsonl through the dashboard instead |
| `--speed` | number | `1.0` | replay speed multiplier |

### `phases`

per-phase means of a capture (idle baseline + each run step): CPU, GPU, engine busy, power; the producer acceptance check

| option | kind | default | what it does |
|---|---|---|---|
| ``capture` (argument)` | file | `-` | captures/<file>.jsonl (uses <file>.run.json for step windows when present) |
| `--json` | flag | - | print the means as JSON |

### `build`

render bundles to out/index.html, frames/*.svg|png, summary.{json,md}

| option | kind | default | what it does |
|---|---|---|---|
| ``bundles` (argument)` | text | `-` | `reference`, coreglass/v1 JSON bundles, and *.jsonl captures, merged in order |
| `--theme` | choice | `synthwave` | colors of the frames: synthwave, or your current Omarchy theme (default synthwave); one of `synthwave`, `omarchy` |
| `--out` | text | `out` | folder for index.html, the frames and the summary (default out) |
| `--demo` | flag | - | add synthetic per-core texture; every frame is stamped DEMO |
| `--png` | flag | - | also screenshot each frame with headless Chrome |
| `--scale` | number | `2` | PNG device scale (2 = 3200x1800) |
| `--print` | flag | - | print the markdown summary to stdout |
| `--anonymize` | flag | - | drop host names, kernel strings, and capture file names (for frames posted in public) |

### `compare`

one shareable frame comparing 2-4 LLM results: engines in one run, or the same step across runs (versions, before/after a code change)

| option | kind | default | what it does |
|---|---|---|---|
| ``specs` (argument)` | file | `-` | a capture adds every LLM result it has; #STEP picks one (e.g. '#serve omlx'); =LABEL names it |
| `--out` | text | `out/compare` | folder for compare.svg, compare.json and compare.md (default out/compare) |
| `--title` | text | `-` | frame title (default: 'Inference engines on Linux' or 'Before and after') |
| `--theme` | choice | `synthwave` | colors of the frames: synthwave, or your current Omarchy theme (default synthwave); one of `synthwave`, `omarchy` |
| `--png` | flag | - | also write compare.png (3200x1800) with headless Chrome |
| `--anonymize` | flag | - | show chip names instead of host names and kernels |

### `export`

export any Coreglass view to a shareable PNG or SVG image

| option | kind | default | what it does |
|---|---|---|---|
| `--view` | choice | `-` | live\|run\|replay\|compare\|xray\|diff; one of `live`, `run`, `replay`, `compare`, `xray`, `diff` |
| `--name` | text | `-` | run/replay capture or xray receipt (path or captures/ name) |
| `--names` | text | `-` | compare view: comma-separated CAPTURE[#STEP][=LABEL] specs |
| `--before` | file | `-` | diff view: before receipt |
| `--after` | file | `-` | diff view: after receipt |
| `--gate` | number | `-` | diff view: flag regressions over PCT% |
| `--counter-gate` | number | `-` | diff view: flag a kernel counter that got worse by more than PCT%, as `xray --diff --counter-gate` does |
| `--top` | number | `-` | xray/diff view: the most rows of each list (default 15 for xray, 10 for diff) |
| `--app` | text | `http://127.0.0.1:8777` | running app's URL (live view source, default http://127.0.0.1:8777) |
| `--out` | file | `-` | image to write; a .png also leaves the .svg beside it |
| `--scale` | number | `2.0` | PNG raster scale (default 2.0) |
| `--theme` | choice | `synthwave` | colors of the image: synthwave, or your current Omarchy theme (default synthwave); one of `synthwave`, `omarchy` |

### `ingest-lab`

parse lab-notebook artifacts into a measured bundle

| option | kind | default | what it does |
|---|---|---|---|
| `--out` | text | `bundles/local/lab.json` | '-' for stdout |
| `--root` | text | `-` | lab artifacts directory (default: $COREGLASS_LAB_ROOT) |
| `--host-profile` | file | `-` | HostProfile run dir (default: newest with host-split.json) |
| `--gemv` | text | `-` | GemvBw window dir (default: newest with q.ndjson) |
| `--ane` | text | `-` | ANE run dir with enc-*.log (needs --ane-macos-ms) |
| `--ane-macos-ms` | number | `-` | time of the same encoder on macOS in ms, to pair with the --ane run |
| `--ane-label` | text | `ANE encoder` | label of the --ane record (default ANE encoder) |
| `--ane-host` | text | `?` | machine that made the --ane run, as the record names it (default ?) |
| `--ane-id` | text | `-` | record id; reuse a fixture id (e.g. ane.encoder.m2max) to replace that replay |

### `action-loop`

G26 deterministic desktop action loop: read a screen image with local tesseract, click the OCR match with xdotool, and print a coreglass/action-loop/v1 latency receipt (exit 1 when the loop misses its sub-second budget). No network.

| option | kind | default | what it does |
|---|---|---|---|
| ``screen` (argument)` | text | `-` | screen capture to read |
| `--text` | text | `-` | label to find and click (case-insensitive) |
| `--json` | flag | - | print the coreglass/action-loop/v1 receipt instead of the table |
| `--out` | text | `-` | write the receipt to a file instead of stdout |

## Receipts and counters

### `xray`

unified cross-vendor profiler ingest: one summary of GPU/CPU/ANE bottleneck attribution, roofline headroom, timelines and compile statistics from profiler receipts (cuda-xray, metal-xray and cpu-xray JSON, AGX/Xe shaderdb dumps, omarchy-mlx census and GPU profile streams, Chrome traces, Vulkan timeline/compile-stat receipts, Vulkan pipeline statistics from llama.cpp or Fossilize, ane-run timings, mil-hwxc plans and benchmarks)

| option | kind | default | what it does |
|---|---|---|---|
| ``paths` (argument)` | file | `-` | receipt file(s) or .litertlm bundles (header only); unrecognized ones are reported |
| `--matrix-shape` | number | `-` | one SPIR-V .spv or spirv-dis input: model dense GEMM tile utilization for VK_KHR_cooperative_matrix |
| `--drafter-tok-s` | number | `-` | one .litertlm: matched decode tok/s without and with the drafter; report ON / OFF |
| `--ane-resident-bytes` | number | `-` | one .litertlm: measured ANE residency in bytes, separate from the Core AI payload estimate |
| `--mlx-markers` | file | `-` | join one omarchy-mlx GPU profile to its profile_generate.py prefill/decode markers |
| `--mlx-memory` | file | `-` | add sampled system headroom from omarchy-mlx qualify_backend_context.py |
| `--json` | flag | - | print the report dict instead of markdown (implied by --summary) |
| `--summary` | flag | - | print the ranked bottleneck summary (coreglass/xray-summary/v1 JSON) instead of the report; pair with --top |
| `--term` | flag | - | print the terminal tables and kernel timeline even into a pipe; a terminal gets them by default, a pipe or -o gets the full markdown |
| `--context-meter` | file | `-` | memory bar for a GGUF file, a safetensors directory, or a GLM-5 to GLM-5.4 config.json (hf:zai-org/GLM-5.4 fetches only that file): weights plus a KV cache of --context tokens against this machine's memory, and the largest context that fits; coreglass/context-meter/v1 JSON with --json; exit 1 when it does not fit, 2 when it cannot tell |
| `--context` | number | `8192` | with --context-meter: KV cache length (default 8192) |
| `--memory-gb` | number | `-` | with --context-meter: memory limit in GiB, for a machine other than this one |
| `--top` | number | `10` | bound each ranked list in terminal/--summary/--diff output (default 10; must be >= 1) |
| `--diff` | file | `-` | diff two receipts or saved --json reports side by side (coreglass/xray-diff/v1 JSON): ranked value deltas, share shifts, new and removed attribution rows |
| `--compare` | flag | - | with --diff: print the diff as a markdown table instead of JSON |
| `--ci-gate` | number | `-` | with --diff: exit 3 when the worst 'regression' row grew more than PCT percent of its before value (CI/RSI-1 gate). Evaluated over all matched deltas before --top truncation; 'new'/'removed' rows are listed in the diff but out of gate scope (no baseline for a percent) |
| `--counter-gate` | number | `-` | with --diff: exit 3 when a kernel counter got worse by more than PCT percent of its before value (PCT points for a counter that is a percentage), or when no kernel could be compared. Judges registers, spills, scratch, occupancy and estimated cycles from Vulkan, Metal and CUDA compiler statistics, and the measured Metal counters |
| `--bounds-gate` | number | `-` | Trace-vs-Physical-Bound anomaly gate (Workbook #388): exit 3 when any trace beats its physical floor, exceeds a hardware roof, trips stagger/padding/wall-jitter guards, or exceeds MULT times its physical floor, or when no physical-bound check was evaluated |
| `--facts` | file | `-` | attach a native FTLC facts.json or coreglass/optimizer-facts/v1 refusal capture to the report (Workbook #389) |
| `--out` | text | `-` | write the report to a file instead of stdout (markdown, or JSON with --summary/--diff) |
| `--device` | text | `-` | stamp each measured tok/s attribution row with modeled tokens-per-dollar and effective cluster-cost multipliers: a TCO device key (apple_m5, rx_9070, ...) or a hardware-profile name/stem ('Apple M5', rx7600, GB10, ...). When omitted, a receipt's own device metadata resolves the profile if it matches. With --diff: tokens per dollar next to tok/s on both sides; give it twice (BEFORE, then AFTER) when the sides ran on different devices |
| `--tco-ref` | choice | `-` | TCO reference device (repeatable; default H100 + GB300); one of `apple_m1`, `apple_m1_max`, `apple_m1_ultra`, `apple_m2`, `apple_m2_max`, `apple_m2_pro`, `apple_m2_ultra`, `apple_m3_ultra`, `apple_m4_max`, `apple_m4_pro`, `apple_m5`, `apple_m5_max`, `apple_m5_pro`, `apple_m5_ultra`, `arc_b60`, `gb10`, `gb300_nvl72`, `h100_sxm`, `rtx_5060_ti`, `rx_7600`, `rx_9070` |
| `--amortization-hours` | number | `26280` | TCO write-off window (default 26280 = 3y 24/7) |
| `--usd-per-kwh` | number | `0.15` | electricity price for TCO (default 0.15) |
| `--validate` | file | `-` | check one saved xray-report/v2 report or a single receipt against the structured schema contract (coreglass/xray-schema/v1): required keys, types, prov/share domains and cross-section invariants. Prints findings; exit 1 on any error (warnings do not fail) |
| `--bundle` | file | `-` | also write a coreglass/v1 bundle of the headroom rows for `coreglass build` |
| `--audit-weights` | file | `-` | zero-GPU weight audit of a HF/local model directory: SHA-256 (or git-LFS oid) provenance for every shard, plus the W_E/W_U control-boundary row-norm and sibling-cosine outlier audit over safetensors (clean-room, stdlib only; coreglass/weights-audit/v1 JSON with --json) |
| `--audit-baseline` | file | `-` | with --audit-weights: diff DIR's weight digests against a baseline model directory or a saved coreglass/weights-manifest/v1 file |
| `--audit-emit-manifest` | file | `-` | with --audit-weights: also write DIR's coreglass/weights-manifest/v1 |
| `--audit-z` | number | `6.0` | robust median/MAD z threshold for row-norm outliers (default 6.0) |
| `--audit-cos-z` | number | `6.0` | robust z threshold for sibling-cosine outliers (default 6.0) |
| `--audit-cos-abs` | number | `0.5` | absolute \|cos\| that flags a W_E/W_U sibling row outright (default 0.5) |
| `--audit-gguf` | file | `-` | zero-GPU GGUF header intake + quant audits (Workbook #180/#183): ne[0]%256 quant-fallback rows, cross-budget tensor monotonicity between files, and sub-4-bit K/V warnings; coreglass/gguf-audit/v1 JSON with --json; exit 1 on findings |
| `--audit-hf` | file | `-` | zero-download HF API forensics (Workbook #199): silent shard-overwrite detector (newest weight-shard commit post-dating README.md), config.json nested base-diff detector (e.g. vision_config.rope_parameters leaf edits), and speculative drafter-tap layer collision check vs edited/abliterated layer sets; coreglass/hf-forensics/v1 JSON with --json; exit 1 on findings |
| `--attest` | file | `-` | export an Ed25519-signed kernel-profile attestation (ISA, spill and occupancy) with a canonical little-endian float64 digest; coreglass/kernel-attest/v1 JSON with --json |
| `--attest-key` | text | `-` | with --attest: 32-byte Ed25519 seed as hex, or JSON seed_hex |
| `--attest-kernel` | text | `-` | with --attest: sign one named kernel instead of the whole profile |
| `--attest-verify` | file | `-` | check a kernel-attest/v1 document; exit 1 if the signature or canonical digest does not match |
| `--vulkan-decode` | file | `-` | compare decode and optional 32K prefill from Vulkan JSONL traces and measured totals (no build); --out must be a new file |
| `--vulkan-stats` | file | `-` | parse Mesa RADV_DEBUG=shaderstats and VK_LAYER_KHRONOS_validation logs (Workbook #202): per-shader VGPRs/SGPRs/LDS/Spilled==0/Scratch==0B and Wave32/Wave64, validation severity counts, plus a working-set L3/Infinity-Cache hot-set aliasing flag; coreglass/vulkan-stats/v1 JSON with --json; exit 1 on findings |
| `--workset-bytes` | number | `-` | with --vulkan-stats: resident bytes of the benchmark working set (the L3 hot-set flag arms when this fits inside --l3-bytes) |
| `--l3-bytes` | number | `100663296` | with --vulkan-stats: GPU L3/Infinity Cache size for the hot-set flag (default 100663296) |
| `--audit-kv-min-bpw` | number | `4.0` | with --audit-gguf: minimum bits-per-weight allowed on K/V projection tensors before a warning (default 4.0) |
| `--audit-range` | text | `-` | zero-download HTTP-Range tensor-slice health probes (WB #287/#16341): sign-bit dead-neuron rows, MoE router starvation/skew/duplicates with strided expert sampling, 1+w-aware RMSNorm gamma, outlier channels, and 64/96/128 GB UMA vram_fit with declared hybrid-SSM state; coreglass/range-health/v1 JSON; exit 1 when a probe fails outright |
| `--range-max-mib` | number | `4.0` | with --audit-range: MiB of tensor slices to read from each file (default 4). The report says how many tensors were left out |
| `--metal-air-cert` | file | `-` | Metal AIR certification (Workbook #206, port of SelfHostedSI/ZeroULP air_cert.py, Apache-2.0): .metal sources are compiled on the host via xcrun metal -S -emit-llvm (-fno-fast-math -ffp-contract=off), .ll/.air files are checked directly — fast-math flags on FP instructions, air.fast_* and llvm.fmuladd.* intrinsics, fast-math fn attributes, air.compile.fast_math_* options, and NAX matmul2d relaxed_precision in all three encodings; coreglass/metal-air-cert/v1 JSON with --json; exit 1 on findings |
| `--stream-float-audit` | file | `-` | streaming integer-only BF16/F16 bit audit of a .safetensors shard or model directory (Workbook #206, port of SelfHostedSI/ModelReceipt float_audit.c, Apache-2.0): zero/subnormal/normal/high-scale/inf/nan class counts, sparse-subnormal row-cluster flagging on 2-D tensors, gate_proj<->down_proj pairing, and the mr-leaf-v1 tensor Merkle root; coreglass/stream-float-audit/v1 JSON with --json; exit 1 on findings |
| `--include-configs` | flag | - | with --stream-float-audit on a model directory: hash the standard companion files, flag weight-capable files next to the shards, and fold mr-config-v1 config leaves into a bundle_merkle_root_sha256 |
| `--weight-axes` | file | `-` | 3-axis weight accounting (Workbook #209): partition a GGUF or safetensors model's weight bytes into trunk vs MTP vs Engram/auxiliary and report each axis's share; coreglass/weight-axes/v1 JSON with --json |
| `--superblock-lint` | file | `-` | data-level quality lint over IQ3_XXS/IQ4_XS superblocks (Workbook #209): zero/negative/non-finite f16 super-scales and all-zero sub-block scales that silently flatten a 256-element block; coreglass/superblock-lint/v1 JSON with --json; exit 1 on findings |
| `--audit-kernels` | file | `-` | dead-kernel / unwired-module linker audit (Workbook #209): CUDA __global__, Metal kernel, OpenCL, GLSL compute and SPIR-V OpEntryPoint entry points counted against dispatch call sites anywhere in the tree; coreglass/kernel-link/v1 JSON with --json; exit 1 on findings |
| `--residual-census` | file | `-` | residual-write census helper (Workbook #210): per-layer count of attn/MLP/MoE/aux residual-stream writers in a GGUF or safetensors model, with missing-writer and layer-gap findings; coreglass/residual-census/v1 JSON with --json; exit 1 on findings |

### `roofline`

model a GPU throughput ceiling and latency floor without a GPU

| option | kind | default | what it does |
|---|---|---|---|
| `--gpu` | text | `-` | calibrated GPU key or Proofline JSON file |
| `--list` | flag | - | list the bundled GPU calibrations |
| `--flops` | number | `-` | workload FLOP count (required for calculation) |
| `--bytes` | number | `-` | total bytes read and written (required for calculation) |
| `--stages` | number | `-` | serial stages, for profiles with tau_graph in seconds |
| `--measured-ms` | number | `-` | compare an observed latency against the modeled floor |
| `--model` | file | `-` | GGUF file, safetensors model directory, GLM-5 config.json or hf:OWNER/NAME for its config.json: derive the decode/prefill memory-roofline from its header (zero-GPU) |
| `--context` | number | `-` | prompt length for the prefill bound and KV table (default 8192) |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `split-crossover`

which engine each phase of a split run favors, joined from two roofline receipts: does the narrow-vs-wide crossover reach at this shape (Workbook #5 / combination 11); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/split-crossover/v1 receipt: {ane: roofline receipt, gpu: roofline receipt, measured: {prefill_ms: {engine: ms}, decode_ms: {engine: ms}, _split_ms: ms}} |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `physical-bounds`

check collective trace attribution, device roofline, TP swizzle padding, and GPU vs wall-clock repeat jitter; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/physical-bounds/v1 profile or coreglass/rank-trace/v1 per-rank trace |
| `--json` | flag | - | print the JSON report |
| `--emit` | file | `-` | also write the JSON report for coreglass xray |

### `vk-bottleneck`

Honeykrisp / Vulkan shader & pipeline-stat + Trace-vs-Physical-Bound automatic bottleneck report (M5 Max / Apple Silicon & cross-vendor Vulkan tuning); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``paths` (argument)` | file | `-` | Vulkan/Honeykrisp trace or compiler-stat file(s): MLX_OMARCHY_GPU_PROFILE NDJSON, GGML_VK_PERF_LOGGER, GGML_VK_PIPELINE_STATS, Fossilize CSV, AGX_MESA_DEBUG=shaderdb, RADV_DEBUG=shaderstats, INTEL_DEBUG=cs, HK_FRAME_ANATOMY, or vulkan-trace/1 |
| `--gpu` | file | `-` | calibrated GPU key (e.g. m5-max, m1-ultra, rx9070, b60) or Proofline .json file; auto-detected from receipt device metadata when omitted |
| `--gpu-cores` | number | `-` | override GPU core / compute-unit count for grid-starvation analysis |
| `--model` | file | `-` | optional GGUF file, safetensors dir, or GLM-5 config.json for zero-GPU model roofline ceilings |
| `--context` | number | `8192` | with --model: context length for KV/prefill roofline ceilings (default 8192) |
| `--top` | number | `10` | maximum rows per ranked bottleneck/kernel/shader table (default 10) |
| `--json` | flag | - | print the JSON report (coreglass/vk-bottleneck/v1) |
| `--emit` | file | `-` | also write the JSON report for coreglass xray |

### `mem-cliff`

per-kernel DRAM saturation vs the peak roof, estimated L2/SLC hit rates, and the working-set cliff; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/mem-trace/v1 profile |
| `--json` | flag | - | print the JSON report |
| `--emit` | file | `-` | also write the JSON report for coreglass xray |

### `rank-timeline`

per-rank compute/collective/host-stall timeline of a multi-GPU trace: rank-stagger vs byte-floor decomposition, JSON and SVG export; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/rank-trace/v1 per-rank trace |
| `--json` | flag | - | print the JSON report |
| `--emit` | file | `-` | also write the JSON report for coreglass xray |
| `--svg` | file | `-` | write the per-rank timeline as SVG |

### `agx-stats`

registers, scratch and spills of every AGX shader in a compiler log (AGX_MESA_DEBUG=shaderdb), no GPU needed (Workbook #321); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | stderr of the compile, offline or in a Vulkan app |
| `--expect` | number | `-` | how many shaders must be in the log; a refused shader prints no line |
| `--json` | flag | - | print the report as JSON |

### `ane-energy`

energy of the Neural Engine, CPU, GPU and DRAM of a Mac from IOReport, read without root (Workbook #334); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/ane-energy/v1 receipt |
| `--host` | text | `-` | read a Mac instead: a hosts.toml name, an ssh alias or local; it needs python3 |
| `--seconds` | number | `-` | with --host: shortest window to measure (default 5) |
| `--run` | text | `-` | with --host: shell command to run on that Mac during the window, with no time limit |
| `--save` | file | `-` | with --host: write the receipt |
| `--expect-ane` | flag | - | the work was meant for the Neural Engine: no ANE energy is a finding |
| `--json` | flag | - | print the report as JSON |

### `ane-vision-decode`

gate the ANE-offloaded vision model decode step (G26): on the Apple M1 8 GiB VM, on the ANE path, zero CPU fallback, mean latency strictly below the budget (200 ms by default); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/ane-vision-decode/v1 receipt |
| `--budget-ms` | number | `-` | the largest allowed mean latency in ms, exclusive (default: the receipt's budget_ms, else 200) |
| `--json` | flag | - | print the report as JSON |

### `gpu-rpc`

serve the GPU readings of a capture as JSON-RPC 2.0 on stdin and stdout, one message per line, read-only (Workbook #319)

| option | kind | default | what it does |
|---|---|---|---|
| ``capture` (argument)` | file | `-` | capture whose GPU readings to serve |

### `bench-receipt`

benchmark average with the standard deviation carried over from every cell, and a tampering audit per run (Workbook #320); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/bench-receipt/v1 receipt |
| `--json` | flag | - | print the report as JSON |

### `forge-profile`

summarize an ANEMLL Forge GPU profile, or compare two (prefill and decode speedup, thermal verdict)

| option | kind | default | what it does |
|---|---|---|---|
| ``profile` (argument)` | file | `-` | profile_results.json, or a posted summary with a ```json block; the baseline when comparing |
| ``candidate` (argument)` | file | `-` | second profile; prints CANDIDATE speedups over PROFILE |
| `--json` | flag | - | print the report as JSON |

### `hawkeye list`

chips x strategies coverage table

No options.

### `hawkeye show`

one cell's config, check contract and guide

| option | kind | default | what it does |
|---|---|---|---|
| ``chip` (argument)` | text | `-` | chip of the cell: nvidia-sm120, amd-rx9070-rdna4, intel-arc-b60-xe2, apple-borealis-g17c, apple-borealis-g18g |
| ``strategy` (argument)` | text | `-` | strategy of the cell: mma-unit, quantized-precision, shared-memory-layout, vectorized-memory, async-pipelines, producer-consumer, epilogue-pipeline, warp-wave-reduction, multi-unit-coordination, persistent-scheduling |

### `hawkeye validate`

validate every cell's config.json and files

No options.

### `hawkeye check`

score a hawkeye-check receipt against a cell

| option | kind | default | what it does |
|---|---|---|---|
| ``chip` (argument)` | text | `-` | chip of the cell: nvidia-sm120, amd-rx9070-rdna4, intel-arc-b60-xe2, apple-borealis-g17c, apple-borealis-g18g |
| ``strategy` (argument)` | text | `-` | strategy of the cell: mma-unit, quantized-precision, shared-memory-layout, vectorized-memory, async-pipelines, producer-consumer, epilogue-pipeline, warp-wave-reduction, multi-unit-coordination, persistent-scheduling |
| ``receipt` (argument)` | file | `-` | hawkeye-check receipt JSON to score |

## Cost and evaluation

### `tco`

throughput-per-dollar: tokens/$ and the effective cluster-cost multiplier vs H100/GB300 for a device

| option | kind | default | what it does |
|---|---|---|---|
| `--tok-s` | number | `-` | measured decode rate to price |
| `--device` | choice | `-` | device the rate was measured on; one of `apple_m1`, `apple_m1_max`, `apple_m1_ultra`, `apple_m2`, `apple_m2_max`, `apple_m2_pro`, `apple_m2_ultra`, `apple_m3_ultra`, `apple_m4_max`, `apple_m4_pro`, `apple_m5`, `apple_m5_max`, `apple_m5_pro`, `apple_m5_ultra`, `arc_b60`, `gb10`, `gb300_nvl72`, `h100_sxm`, `rtx_5060_ti`, `rx_7600`, `rx_9070` |
| `--ref` | choice | `-` | reference device (repeatable; default H100 + GB300); one of `apple_m1`, `apple_m1_max`, `apple_m1_ultra`, `apple_m2`, `apple_m2_max`, `apple_m2_pro`, `apple_m2_ultra`, `apple_m3_ultra`, `apple_m4_max`, `apple_m4_pro`, `apple_m5`, `apple_m5_max`, `apple_m5_pro`, `apple_m5_ultra`, `arc_b60`, `gb10`, `gb300_nvl72`, `h100_sxm`, `rtx_5060_ti`, `rx_7600`, `rx_9070` |
| `--amortization-hours` | number | `26280` | hours over which the price of the device is spread (default 26280, 3 years) |
| `--usd-per-kwh` | number | `0.15` | price of electricity in USD per kWh (default 0.15) |
| `--json` | flag | - | print the coreglass/tco/v1 receipt |

### `tco-diff`

throughput-per-dollar TCO regression diff between two receipts (a price list, or JSON from tco, eval --device or xray --device; Joshua #15800): per-device decode_tok_s, tok/$ and J/tok deltas across Apple Silicon, Arc B60, RX 9070, RTX 5060 Ti and GB10, plus a worst-regression CI gate

| option | kind | default | what it does |
|---|---|---|---|
| ``baseline` (argument)` | file | `-` | receipt of the run to compare against |
| ``candidate` (argument)` | file | `-` | receipt of the run under test |
| `--json` | flag | - | print the coreglass/tco-diff/v1 report instead of the markdown table |
| `--fail-on-regression` | number | `-` | exit 3 when the worst regression row fell more than PCT percent (matched devices only; 'new'/'removed' rows stay informational), or when no device was measured on both sides |
| `--out` | text | `-` | write the report to a file instead of stdout (markdown, or JSON with --json) |

### `eval`

host-isolated eval: NANOCLIMB_SCORE, roofline distance (y - y*), streaming RTF p50/p95 and VRAM drift

| option | kind | default | what it does |
|---|---|---|---|
| ``paths` (argument)` | file | `-` | roofline or xray receipt(s) to score (coreglass/roofline/v1, coreglass/xray-report/v2) |
| `--host` | text | `-` | run the host's configured LLM probe on this isolated hosts.toml target (same blocker gates as run) |
| `--stream` | file | `-` | saved step receipt with token_unix (+mem_gb) for RTF/VRAM counters; repeatable |
| `--realtime-tok-s` | number | `10.0` | real-time reference rate R: rtf = gap * R (default 10.0) |
| `--bucket-s` | number | `60.0` | RTF bucket length in seconds (default 60.0) |
| `--prompt-tokens` | number | `-` | override the host's llm_prompt_tokens |
| `--gen-tokens` | number | `-` | override the host's llm_gen_tokens |
| `--force` | flag | - | eval despite blockers (held GPU lock, load, running engine) |
| `--device` | choice | `-` | stamp measured decode tok/s with tokens-per-dollar + cluster-cost multipliers for this device; one of `apple_m1`, `apple_m1_max`, `apple_m1_ultra`, `apple_m2`, `apple_m2_max`, `apple_m2_pro`, `apple_m2_ultra`, `apple_m3_ultra`, `apple_m4_max`, `apple_m4_pro`, `apple_m5`, `apple_m5_max`, `apple_m5_pro`, `apple_m5_ultra`, `arc_b60`, `gb10`, `gb300_nvl72`, `h100_sxm`, `rtx_5060_ti`, `rx_7600`, `rx_9070` |
| `--tco-ref` | choice | `-` | TCO reference device (repeatable; default H100 + GB300); one of `apple_m1`, `apple_m1_max`, `apple_m1_ultra`, `apple_m2`, `apple_m2_max`, `apple_m2_pro`, `apple_m2_ultra`, `apple_m3_ultra`, `apple_m4_max`, `apple_m4_pro`, `apple_m5`, `apple_m5_max`, `apple_m5_pro`, `apple_m5_ultra`, `arc_b60`, `gb10`, `gb300_nvl72`, `h100_sxm`, `rtx_5060_ti`, `rx_7600`, `rx_9070` |
| `--amortization-hours` | number | `26280` | TCO write-off window (default 26280 = 3y 24/7) |
| `--usd-per-kwh` | number | `0.15` | electricity price for TCO (default 0.15) |
| `--emit` | file | `-` | write the coreglass/eval/v1 receipt here |
| `--json` | flag | - | print the eval receipt as JSON |

### `hard-strata`

does a mean score hide a loss on hard reasoning? Compares each stratum of benchmarks with the whole set (Workbook #333); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | {"arms": [BASE, CANDIDATE, ...], "benchmarks": [{"benchmark", "stratum", "scores"}]} |
| `--floor` | number | `-` | share of the base's score that every stratum must keep (default 0.9) |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `moe-prune-audit`

pruned-MoE audit: OOD <think> loop rate, off-diagonal domain drop, and raw-vs-calibrated logit offset of a carved cartridge's eval counts; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | {"model": NAME, "domains": [NAME, ...], "arms": [ARM, ...]} with per-domain {"prompts": N, "solved": N, "solved_cal": N, "think_loop": N, "chance": P} cells |
| `--loop-max` | number | `0.5` | share of prompts that may end in an unclosed <think> loop (default 0.5) |
| `--drop-min` | number | `50.0` | points an off-diagonal cell may fall below the arm's home score (default 50.0) |
| `--cal-gap` | number | `20.0` | raw -> calibrated gain that makes a headline calibration-dependent (default 20.0) |
| `--negative-control` | flag | - | run the built-in known-bad and honest receipts; exit 1 if one is misjudged |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `memory-pareto`

is a memory system worth its tokens? Leaves out the questions that get credit with an empty memory, then compares QA and serialized memory tokens (Workbook #357); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | {"systems": [{"system", "tokens"}], "questions": [{"question", "empty", "scores"}]}, with scores from 0 to 1; "empty" is the score with an empty memory |
| `--candidate` | text | `-` | the system that must be on the Pareto frontier (default: "candidate" of the file, else every system) |
| `--max-leaks` | number | `0` | questions that may get credit with an empty memory; more is a finding (default 0). They are left out of the QA in any case |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `mas-fault`

did a multi-agent run fail inside one agent, in the protocol, or at their fit? Scores the five evidence channels of a trace against the task's own contract (final answer, step outputs, handoff context, tool calls, judge flags), suppresses signals an earlier fault already explains, and attributes A/P/X/U (Workbook #378); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | {"task": {"agents", "handoffs"?, "tools"?, "final"?}, "trace": {"steps", "final"?}} |
| `--miss` | number | `-` | share of a handoff's required context keys that may be missing before the edge is a protocol fault (default 0.15) |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `looped-moe`

looped-MoE candidate vs baseline: the graph-baseline guard, prefill amortization, and loop-count NLL monotonicity; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | {"baseline": RUN, "candidate": RUN, "prompt_tokens": N} with RUN = {"name", "execution", "prefill_s", "decode_s_per_token", "loop_count", "nll_by_loop" (candidate)} |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

## Models and quantization

### `inspect-gguf`

header-only GGUF checks (Workbook #176): QAT/metadata mismatch, Muse-Glimmer RMSNorm bf16(w+1) canary, NVFP4 token_embd scale guard

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | optional GGUF file for header checks (canary always runs) |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `inspect-quant`

header-only quant inspector (<2s, Workbook #171c): crushed <Q8_0 bookends, IQ4_XS attention (M6 Vulkan crash), decode-slow BF16 lm_head; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | GGUF file or safetensors model directory |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `quant-pareto`

compare mixed precision with BF16 on RAM, tok/s, pass@1, Best@3 and Worst@3; show the frontier and layer sensitivity (exit 1 on findings)

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | JSON with baseline, variants (layer precisions), questions (attempts and resources by variant) and optional ablations. Use per-question ram_gib and tok_s for paired intervals; a cost given once per variant contributes only to point estimates. |
| `--draws` | number | `2000` | clustered bootstrap draws shared by every variant and metric (minimum 100, default 2000) |
| `--seed` | number | `1` | seed of the draws, so two runs give the same CI (default 1) |
| `--margin-score` | number | `0.02` | practical margin for the pass deltas, as a share from 0 to 1: a CI wholly inside it is an equivalence, a CI that crosses it is inconclusive (default 0.02) |
| `--margin-ram` | number | `0.5` | practical margin for RAM in GiB (default 0.5) |
| `--margin-toks` | number | `2.0` | practical margin for tok/s (default 2.0) |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `requant-audit`

were quantized codes written twice with no record of it? Codes on a coarse lattice, empty codes, and sealed units that changed between checkpoints (Workbook #332); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/requant-receipt/v1 receipt; a GGUF file, whose Q8_0, Q4_K, IQ4_XS and IQ4_NL tensors are read; or a safetensors file or directory, whose EXL3 tensors are compared with config.json and quantization_config.json beside them |
| `--blocks` | number | `1024` | blocks of 32 codes read from each tensor of a GGUF file (default 1024) |
| `--before` | file | `-` | an earlier copy of the GGUF file or safetensors model: each tensor whose type, shape or bytes changed, or that is gone, is a finding |
| `--resident-bytes` | number | `-` | with a GGUF file: bytes of weights the engine holds after it loaded the file |
| `--json` | flag | - | print the report as JSON |

### `train-health`

training goodput and 6ND MFU, >=5%% checkpoint loss-drop contamination alerts, unclosed <think> rate, and score change vs reference run noise (Workbook #303/#304); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | one or more of the sections run, checkpoint_losses, responses, scores |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `sharpness`

diagnostic only: forward KL after +/- Gaussian weight noise (sigma 1e-5, 10 directions); needs mlx-lm (Workbook #304)

| option | kind | default | what it does |
|---|---|---|---|
| ``model` (argument)` | file | `-` | local, unquantized MLX model directory |
| ``texts` (argument)` | file | `-` | UTF-8 file with one text per line |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `attn-grad`

does the attention backward pass hold a full score matrix, and does a batch slice get the gradient its copy gets? (Workbook #335); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/attn-grad/v1 receipt |
| `--tol` | number | `-` | largest difference allowed between a view's gradient and its copy's, as a fraction of the copy's largest gradient; without it and without tolerance in the receipt, they must be the same numbers |
| `--json` | flag | - | print the report as JSON |

### `mtp-audit`

did an export drop the multi-token-prediction (MTP) head, is the head of a GGUF file the published one, and does a llama-server command draft with it? (Workbooks #333 and #338); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | safetensors model directory, or a .gguf file. Without it, --url is the model |
| `--parent` | file | `-` | the model it was made from; finds a head that was removed together with its config entry |
| `--url` | text | `-` | http(s) address of the .gguf file as it was published. It is read with Range requests: the header and the first bytes of some head tensors, never the file. With MODEL, a head that is not the published one is a finding |
| `--block` | number | `-` | number of the GGUF block that holds the head (blk.N.*), for a file whose head tensors are not named nextn or mtp |
| `--fingerprint` | flag | - | also print the fingerprint of the head of a local .gguf file: the names, types and shapes of its tensors, and the first bytes of some. --url and --expect do this by themselves |
| `--expect` | text | `-` | fingerprint that the head must have, or its first 8 or more hex digits; another one is a finding |
| `--samples` | number | `8` | head tensors of which bytes are read for the fingerprint (default 8; 0 reads names, types and shapes only). Two fingerprints compare only with the same --samples and --sample-kib |
| `--sample-kib` | number | `64` | KiB that are read at the start of each of those tensors (default 64) |
| `--budget-s` | number | `1.0` | seconds that all requests to --url get together (default 1.0). When they are over, the command stops with exit 2 and says how far it came |
| `--server-cmd` | text | `-` | a llama-server command line, in quotes, to check against the head of a .gguf file, also behind env, sudo, numactl or docker run -e. It is not run. Findings: no --spec-type draft-mtp for a file that has a head, and --cpu-moe, --n-cpu-moe, --n-cpu-ffn or -ot that keep the head's tensors on the CPU |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `tensor-xray`

inspect Hugging Face weight headers and compare small tensor prefixes

| option | kind | default | what it does |
|---|---|---|---|
| ``repo` (argument)` | text | `-` | Hugging Face model repository |
| ``file` (argument)` | file | `-` | repo-relative .safetensors, .safetensors.index.json or .gguf file |
| `--revision` | text | `main` | source revision (default: main); pin a commit for repeatability |
| `--against` | text | `-` | compare with this revision |
| `--against-repo` | text | `-` | with --against, use a different repo |
| `--against-file` | file | `-` | with --against, use a different file |
| `--tensor` | text | `-` | sample this tensor's prefix; omit for header-only inspection |
| `--against-tensor` | text | `-` | with --against, align the sample to this same-shape tensor |
| `--sample-values` | number | `4096` | maximum values in the prefix, rounded down to whole quantization blocks (default: 4096) |
| `--json` | flag | - | print the JSON report |
| `--emit` | file | `-` | also write the JSON report |

## KV cache and decode

### `attunekv`

AttuneKV receiver-aware KV handoff (Workbook #327, arXiv:2612.37607): which transferred message positions one receiver token says to recompute and to keep, the output change of the eviction, bytes kept and tokens forwarded; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | JSON handoff event (schema coreglass/attunekv-event/v1) |
| `--demo` | number | `-` | run on a seeded toy cache instead of a file (numbers are marked demo) |
| `--recompute` | number | `-` | share of message positions to recompute (default: the event's, else 0.10) |
| `--retention` | number | `-` | share of message positions to keep by score (default: the event's, else 0.50) |
| `--score` | choice | `-` | retention score (default: the event's, else removal); one of `removal`, `attention`, `vatp` |
| `--sweep` | flag | - | also tabulate recompute 0 to 0.20 against retention 0.25 to 1 |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `kv-cert-probe`

per-layer KV certificate fallback-rate and warm-vs-priming break-even probe (Workbook #191): flags high-fallback early layers to auto-exclude; 10b-K/6b-V asymmetric tile bytes; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | JSON telemetry receipt (schema coreglass/kv-cert-telemetry/v1) |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `kvqsa-probe`

hybrid SWA/Global KV sanity + QSA sparse-attention diagnostics (#15733): swa_full KV bloat, Hadamard rotation cosine drift, indexer-vs-gather bandwidth accounting, packed-INT4 phase regression (#15724); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | JSON telemetry receipt (schema coreglass/kvqsa-telemetry/v1) |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `prefix-cache-probe`

prefix-cache delta-exactness and snapshot-staleness probe: cached snapshot+delta must equal uncached, snapshots keyed by generation and engine id; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | JSON telemetry receipt (schema coreglass/prefix-cache-telemetry/v1) |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `batch-parity`

does each stream decode the same in a mixed batch as alone, across the joins and leaves of the batch? (Workbook #332); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/batch-parity/v1 receipt |
| `--tol-nats` | number | `-` | largest logprob change allowed; without it and without tolerance_nats in the receipt, logprob changes are reported and only token ids are gated |
| `--json` | flag | - | print the report as JSON |

### `budget-cdf`

attempts solved within a token budget, for two models, with a guard for task subsets that change who leads (Workbook #331); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | {"arms": [BASE, CANDIDATE], "attempts": [{"setting", "task", "arm", "solved", "tokens"}]} |
| `--budget` | number | `-` | budget to compare at; repeat for more (default: "budgets" of the file, else the quartiles) |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `parity logprob`

ArtRL GDN parity: max |delta_logp| and %% steps over the nats tolerance (Inductor RoPE / fused GDN gate drift)

| option | kind | default | what it does |
|---|---|---|---|
| ``generator` (argument)` | file | `-` | generator logprobs JSON list or JSONL |
| ``trainer` (argument)` | file | `-` | trainer logprobs JSON list or JSONL |
| `--tol-nats` | number | `5.0` | \|delta_logp\| fail threshold in nats (default 5) |
| `--json` | flag | - | print the report as JSON |

### `fused-pass report`

read measured sweeps, one or more devices

| option | kind | default | what it does |
|---|---|---|---|
| ``sweeps` (argument)` | file | `-` | {"device", "model", "cells": [{"m", "b_req", "context", "round_ms", "tau"}]}, or a list of them |
| `--curves` | flag | - | also print every M |
| `--ridge-pct` | number | `15.0` | slowest round on the ridge, over the fastest one at a smaller M (default 15) |
| `--free-pct` | number | `3.0` | dearest step that still counts as free (default 3) |
| `--json` | flag | - | print the report as JSON |
| `--emit` | file | `-` | also write the JSON receipt |

### `fused-pass run`

measure a sweep: run a command for each cell

| option | kind | default | what it does |
|---|---|---|---|
| `--cmd` | text | `-` | reads COREGLASS_FUSED_M, _REQUESTS, _CONTEXT and _PROPOSAL; prints {"round_ms": MS, "tau": T} |
| `--device` | text | `-` | name of the GPU, written into the sweep |
| `--model` | text | `-` | name of the model, written into the sweep |
| `--out` | file | `-` | write the sweep here |
| `--passes` | number | `2` | runs of each cell (default 2); every second one takes M downwards against drift |
| `--baseline` | flag | - | also run M=0, one plain decode step, for the speedup |
| `--recurrent-layers` | number | `-` | recurrent layers of a hybrid model |
| `--timeout` | number | `600.0` | for one cell (default 600) |
| `--drafts` | text | `(1, 2, 3, 4, 5, 6, 7, 8)` | M (default 1-8) |
| `--requests` | text | `(1, 2, 3, 4, 5, 6, 7, 8)` | concurrent requests in one pass (default 1-8) |
| `--contexts` | text | `(1024, 2048, 4096, 8192, 16384, 32768)` | tokens of context (default 1024 to 32768, doubling) |
| `--proposal` | number | `16` | rows of one proposal (default 16) |
| `--curves` | flag | - | also print every M |
| `--ridge-pct` | number | `15.0` | slowest round on the ridge, over the fastest one at a smaller M (default 15) |
| `--free-pct` | number | `3.0` | dearest step that still counts as free (default 3) |
| `--json` | flag | - | print the report as JSON |
| `--emit` | file | `-` | also write the JSON receipt |

### `fused-pass model`

roofline floors from a model file, without a GPU

| option | kind | default | what it does |
|---|---|---|---|
| ``model` (argument)` | file | `-` | a .gguf file, a safetensors directory, a GLM-5 config.json or hf:OWNER/NAME for its config.json |
| `--device` | text | `-` | a bundled profile (b60, gb10, m1-ultra, m5-max, rtx3090, rx9070) or a .json one; repeat for more (default: all bundled) |
| `--tau` | file | `-` | take tau from this measured sweep, for tok/s ceilings |
| `--drafts` | text | `(1, 2, 3, 4, 5, 6, 7, 8)` | M (default 1-8) |
| `--requests` | text | `(1, 2, 3, 4, 5, 6, 7, 8)` | concurrent requests in one pass (default 1-8) |
| `--contexts` | text | `(1024, 2048, 4096, 8192, 16384, 32768)` | tokens of context (default 1024 to 32768, doubling) |
| `--proposal` | number | `16` | rows of one proposal (default 16) |
| `--curves` | flag | - | also print every M |
| `--ridge-pct` | number | `15.0` | slowest round on the ridge, over the fastest one at a smaller M (default 15) |
| `--free-pct` | number | `3.0` | dearest step that still counts as free (default 3) |
| `--json` | flag | - | print the report as JSON |
| `--emit` | file | `-` | also write the JSON receipt |

### `spec-tau`

speculative-decode report stratified by realized acceptance tau: which acceptance bands pay, and whether the pooled mean hides a losing band (Workbook #355); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/spec-tau/v1 receipt: rounds with offered/accepted/draft_ms/verify_ms, plus plain_tokens/plain_ms of the no-draft baseline |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `vk-decode-xray`

automated omarchy-mlx vs SandRunes / TensorFold Vulkan decode bottleneck breakdown and Trace-vs-Physical-Bound report; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``inputs` (argument)` | text | `-` | a coreglass/vk-decode-xray-input/v1 manifest JSON, or one or more ENGINE=PATH / PATH trace files (first is baseline, rest are references) |
| `--baseline` | file | `-` | baseline decode trace or benchmark receipt (for example omarchy-mlx=profile.ndjson) |
| `--reference` | file | `-` | reference decode trace or benchmark receipt to compare against (repeatable, for example sandrunes=sandrune-prof.log or tensorfold=vulkan-tf.log) |
| `--gpu` | file | `-` | hardware calibration profile name (m5-max, m2-max, m1-pro, m1-ultra, rx9070, ...) or JSON path |
| `--bw-gbs` | number | `-` | override hardware sustained DRAM bandwidth roof in GB/s |
| `--peak-tflops` | number | `-` | override hardware peak compute roof in TFLOP/s |
| `--tau-us` | number | `-` | per-dispatch Vulkan launch/submission floor in microseconds for launch-tax bounding |
| `--model` | file | `-` | GGUF file or safetensors model directory for zero-GPU per-token active byte and FLOP floors |
| `--context` | number | `-` | decode context length for KV cache traffic when --model is set (default 8192) |
| `--active-bytes-gb` | number | `-` | explicit active bytes read per decoded token in GB when no --model header is supplied |
| `--tokens` | number | `-` | generated decode token count for normalizing window-level traces to ms/token |
| `--markdown` | flag | - | print the shareable Markdown breakdown instead of compact terminal text |
| `--json` | flag | - | print the JSON report |
| `--emit` | file | `-` | also write the JSON report for coreglass xray |

## Kernels

### `verify-ptx`

gate PTX on barriers, WGMMA ordering and spill risks; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | PTX assembly with one or more .entry kernels |
| `--ptxas-log` | file | `-` | check compiled register and spill counts from ptxas -v |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `locate-error`

bisect two JSON traces to find the first numerical divergence

| option | kind | default | what it does |
|---|---|---|---|
| ``reference` (argument)` | file | `-` | array of numbers, tensors or {name, values} checkpoints |
| ``candidate` (argument)` | file | `-` | same checkpoint order as the reference |
| `--atol` | number | `1e-05` | absolute tolerance (default 1e-05) |
| `--rtol` | number | `1e-05` | relative tolerance on the reference (default 1e-05) |
| `--fail-on-regression` | flag | - | exit 3 on divergence |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `gate`

pre-bench kernel verifier (Workbook #142): LOCAL:0 zero spill + SMEM ceiling, <=1 ULP accuracy, bitwise determinism, top-20 logprob forward-KL vs BF16, and c=1 vs c=N batch invariance; exit 1 on a failed check

| option | kind | default | what it does |
|---|---|---|---|
| ``case` (argument)` | file | `-` | gate-case JSON (schema coreglass/gate-case/1) |
| `--null-calibration` | flag | - | run the case on synthesized null arms (candidate := reference): the gate must pass, so a FAIL flags a miscalibrated case file or harness (Workbook #203); coreglass/gate-null/v1 receipt |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `kernel-roofline`

profile GPU dispatches against calibrated compute and DRAM roofs, with occupancy, register residency and stalls

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/kernel-roofline/v1 capture |
| `--json` | flag | - | print the JSON report |
| `--emit` | file | `-` | also write the JSON report for coreglass xray |

### `dead-scan`

dead-row scan over local safetensors weights: bit-exact +0.0/-0.0 dead rows and near-zero RMS plateau per 2-D tensor; quant dtypes reported not-measurable, never 0%%; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | .safetensors file or model directory |
| `--fail-pct` | number | `0.0` | dead-row % at/above which a tensor is a finding (default 0: any dead row fails) |
| `--near-rms` | number | `0.0001` | row RMS below which a row counts as near-zero (default 1e-4) |
| `--near-fail-pct` | number | `-` | optional near-zero % fail bar |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `metal-nax`

offline G17G NAX op census over a .metallib container (Joshua #16531): wrapped AIR bitcode modules, MPP tensor_ops matmul2d cooperative ops, simdgroup_matrix signatures; zero GPU

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | .metallib file |
| `--json` | flag | - | print the receipt as JSON |
| `--emit` | file | `-` | write a JSON receipt for coreglass xray |

### `ane-binary-point`

which ANEBinaryPoint settings of the Neural Engine's accumulator give a matmul its exact sum, and is the setting applied? (Workbook #334); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/ane-binary-point/v1 receipt |
| `--use` | number | `-` | the fractional bits that your program sets (4 to 31), instead of `use` in the receipt: an output that is not the exact sum there is a finding |
| `--max-error` | number | `-` | the largest relative error against the double-precision reference that the matmul may have at that setting (the compiler's choice when none is given), instead of `max_error` in the receipt |
| `--json` | flag | - | print the report as JSON |

### `msl-lint`

static check of Metal source: threadgroup memory that is reused without a barrier, and kernels over 16 KiB of it (Workbook #298/#300); exit 1 on errors

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | .metal source, or a metal-xray dispatch-profile .json |
| `--threads` | number | `-` | threads per threadgroup (default: the most that keep every index inside its array) |
| ``-D` (argument)` | text | `-` | value of a macro or a template parameter; repeat for more |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `race-diverge`

does a kernel's win in an isolated race show in the whole decode? Compares two abab receipts (Workbook #298); exit 1 unless it does

| option | kind | default | what it does |
|---|---|---|---|
| ``isolated` (argument)` | file | `-` | abab receipt of the kernel alone |
| ``decode` (argument)` | file | `-` | abab receipt of the whole decode |
| `--share` | number | `-` | kernel's part of the decode time (0 to 1), to predict the size of the gain |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `stage-repeat`

cost of one GPU stage from runs that dispatch it 5 times: (5x - 1x) / 4 with an interval (Workbook #300); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | {"unit": "ms", "repeat": 5, "stages": [{"stage": NAME, "x1": [...], "xn": [...]}]} |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `cache-place`

does the memory place of a buffer cost cache hits? Placement search, ncu eviction-policy counters or PTX (Workbook #312); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | placement search .json, ncu .csv or .json, or .ptx |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `jitter-race`

find a missing barrier: run a kernel with random thread delays and compare its output (Workbook #312); exit 1 unless a control proves the delays work

| option | kind | default | what it does |
|---|---|---|---|
| `--cmd` | text | `-` | command under test; reads COREGLASS_JITTER_SEED and COREGLASS_JITTER_NS |
| `--control` | text | `-` | the same kernel with a barrier removed; the delays must break it |
| `--runs` | number | `30` | delayed runs (default 30) |
| `--delay-ns` | number | `2000` | longest delay (default 2000) |
| `--seed` | number | `1` | first seed (default 1) |
| `--output-regex` | text | `-` | compare only the matches in the output (default: all of stdout) |
| `--timeout` | number | `600.0` | limit per run (default 600) |
| `--samples` | file | `-` | judge recorded output digests instead |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `b-sweep`

does a matmul give a row the same number at every batch size, and which summation order over K gave another one? (Workbook #334); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | a coreglass/b-sweep/v1 receipt |
| `--probe` | number | `-` | print a receipt without runs instead, with K terms that cancel: run them through the engine and add its outputs |
| `--dtype` | choice | `-` | with --probe: arithmetic of the sum (default fp32); one of `fp32`, `fp16` |
| `--json` | flag | - | print the report as JSON |

### `reg-pressure`

arch-aware register-pressure lint of a compiler log (AGX_MESA_DEBUG=shaderdb, INTEL_DEBUG=cs, RADV_DEBUG=shaderstats, ptxas -v), no GPU needed (Workbook #356); exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | stderr of the compile or the cuobjdump/ptxas resource dump |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `optimizer-facts`

explain optimizer refusals by kernel, pass and site, and compare compiler captures (Workbook #389)

| option | kind | default | what it does |
|---|---|---|---|
| `--facts` | file | `-` | read a Coreglass optimizer-facts/v1 or native FTLC facts.json capture |
| `--baseline` | file | `-` | compare against a capture from the same producer |
| `--include-runtime` | flag | - | for native FTLC facts.json captures: include runtime standard-library functions |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

### `shader-profile`

Compare native shader disassembly and live counters on Apple G14-G18 or AMD gfx1201

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | JSON manifest naming the baseline and candidate disassembly and native counter captures |
| `--live` | flag | - | Run the manifest collector once to produce fresh artifacts in a temporary directory |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

## Repeat runs and statistics

### `abab`

run two commands A B A B ... on the same load and summarize the paired gains as a coreglass/abab/v1 receipt (Workbook #295)

| option | kind | default | what it does |
|---|---|---|---|
| `--a` | text | `-` | reference shell command |
| `--b` | text | `-` | candidate shell command |
| `--load` | text | `-` | load name; replaces an unquoted {load} in both commands. Repeat for more loads |
| `--pairs` | number | `8` | A B pairs per load (default 8, minimum 5) |
| `--warmup` | number | `1` | discarded runs of each arm before the pairs of each load (default 1) |
| `--metric` | text | `-` | metric name in the receipt (default wall_s) |
| `--metric-regex` | text | `-` | read the metric from the last match in the output (one capture group) instead of the wall time |
| `--better` | choice | `-` | direction of the metric (default lower for wall time; required with --metric-regex); one of `higher`, `lower` |
| `--timeout` | number | `600.0` | limit per run (default 600) |
| `--samples` | file | `-` | summarize recorded ABAB pairs instead of running commands |
| `--selftest` | flag | - | planted-error selftest (Workbook #355): write regressions into an honest seeded run and check that abab and race-audit still catch each one; exit 1 on a miss |
| `--negative-control` | flag | - | run the built-in known-bad and honest inputs; exit 1 if one is misjudged |
| `--emit` | file | `-` | also write the JSON receipt |
| `--json` | flag | - | print the JSON receipt |

### `abab-stop`

did this ABAB series already decide at the fewest pairs? Per-load verdicts (as abab) and the prospective pair count for 0.8 power; stop only when every load is b-better inside its budget; exit 1 when the benchmark must keep running or cannot decide (RSI-1: most of a benchmark's cost is runs no gate needs)

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | recorded pairs, {"better": "higher"\|"lower", "loads": [{"load": NAME, "pairs": [[a, b], ...]}]} |
| `--max-pairs` | number | `16` | largest pair count the power check may call for (default 16, minimum 5) |
| `--emit` | file | `-` | also write the JSON receipt |
| `--json` | flag | - | print the JSON receipt |

### `race-audit`

does B's win over A hold across loads? Wilson 95%% win-rate interval and flip budget over ABAB receipts (Workbook #295); exit 1 unless B stably wins

| option | kind | default | what it does |
|---|---|---|---|
| ``paths` (argument)` | file | `-` | coreglass/abab/v1 receipts, 4 or more loads in total |
| `--threshold` | number | `0.5` | win rate that the interval must clear (default 0.5) |
| `--flip-budget` | number | `0.25` | largest share of a load's runs that may reverse its winner (default 0.25) |
| `--negative-control` | flag | - | run the built-in known-bad and honest inputs; exit 1 if one is misjudged |
| `--emit` | file | `-` | also write the JSON receipt |
| `--json` | flag | - | print the JSON receipt |

### `spc`

I-MR control chart over repeat runs (Workbook #295): measured 3-sigma limits, Western Electric rules 1-4, noise threshold; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | run-ordered list of numbers, or {"metric": NAME, "values": [...]} |
| `--baseline` | number | `-` | set the limits from the first N points only (default: all; minimum 8) |
| `--negative-control` | flag | - | run the built-in known-bad and honest inputs; exit 1 if one is misjudged |
| `--emit` | file | `-` | also write the JSON receipt |
| `--json` | flag | - | print the JSON receipt |

### `abba-stats`

Winner's Curse stats for a best-of-N ABBA pick (Workbook #203): expected winner inflation sigma*sqrt(2 ln N) and the Bonferroni best-vs-runner-up bar; --advantage flags an apparent win inside selection noise; coreglass/abba-stats/v1; exit 1 on findings

| option | kind | default | what it does |
|---|---|---|---|
| `--trials` | number | `-` | number of benchmark candidates the winner was picked from (>= 2) |
| `--sigma` | number | `-` | per-arm measurement stddev in the metric's units |
| `--advantage` | number | `-` | measured best-vs-runner-up gap in the same units as --sigma; flagged when below the Winner's Curse bar |
| `--alpha` | number | `0.05` | family-wise significance level split over the comparisons (default 0.05) |
| `--json` | flag | - | emit the abba-stats/v1 JSON report |
| `--out` | text | `-` | also write the report to a file |

## Ledger

### `ledger run`

measure every target and stack, then the macOS reference

| option | kind | default | what it does |
|---|---|---|---|
| `--only` | text | `-` | hosts.toml name (repeatable) |
| `--no-reference` | flag | - | skip the macOS reference |
| `--stack` | text | `-` | only this stack (repeatable); skips the server cells |
| `--cells-only` | flag | - | only the server cells ([[cells]] in ledger.toml) |
| `--late` | flag | - | mark rows as measured after the day's 10:00 UTC run |

### `ledger mark`

mark one row contaminated (kept on the page, never a baseline or reference)

| option | kind | default | what it does |
|---|---|---|---|
| ``date` (argument)` | text | `-` | ledger day, e.g. 2026-10-06 |
| ``chip` (argument)` | text | `-` | the row's Mac, as on the page (e.g. 'M1 Ultra') |
| ``stack` (argument)` | text | `-` | the row's stack (e.g. 'macOS reference') |
| ``reason` (argument)` | text | `-` | why the row is contaminated; the ledger page shows it on the row |

### `ledger add`

merge a row from finished ledger captures that a run never merged

| option | kind | default | what it does |
|---|---|---|---|
| ``host` (argument)` | text | `-` | hosts.toml name |
| ``stack` (argument)` | text | `-` | stack label from ledger.toml |
| ``captures` (argument)` | file | `-` | captures/ledger-*.jsonl (with their .run.json) |

### `ledger render`

rewrite docs/LEDGER.md from docs/ledger.json

No options.

## System

### `cgroup`

cgroup v2 memory profiler: two-rung memory.current + memory.peak sampling and a headroom memory.max sizer

| option | kind | default | what it does |
|---|---|---|---|
| ``root` (argument)` | file | `-` | cgroup v2 directory to read (memory.current, memory.peak) |
| `--seconds` | number | `60.0` | sample for this long (default 60) |
| `--hz` | number | `1.0` | sample rate in Hz (default 1) |
| `--size` | flag | - | one-shot two-rung read + headroom sizing, no sampling |
| `--headroom` | number | `1.3` | memory.max = peak x this factor (default 1.3) |
| `--json` | flag | - | print the report as JSON |

### `comm-trace`

latency of exchanges between Macs, for payloads up to 64 KiB and above, per link and rank (Workbook #321)

| option | kind | default | what it does |
|---|---|---|---|
| ``traces` (argument)` | file | `-` | stderr of an AGX Mesh rank with GGML_AGX_COMM_STATS=2, or coreglass/comm-trace/v1 JSON |
| `--json` | flag | - | print the report as JSON |

### `check-specs`

check the spec pack in specs/ by machine: ULP and rounding contracts, GPU spill and occupancy ceilings, and Neural Engine timeout and register bounds, against themselves, against the constants in the code, and against a file of measurements; no GPU needed; exit 1 on violations

| option | kind | default | what it does |
|---|---|---|---|
| ``evidence` (argument)` | file | `-` | a coreglass/spec-evidence/v1 file of observations to judge; without it only the pack is checked |
| `--specs` | file | `-` | the folder of spec files; without it, the specs/ folder of the checkout |
| `--json` | flag | - | print the report as JSON |

### `causal-verify`

prove selected regression tests fail without the code change (Workbook #351); run only trusted tests or use an external sandbox

| option | kind | default | what it does |
|---|---|---|---|
| ``base` (argument)` | text | `-` | baseline commit, a strict ancestor of HEAD |
| `--head` | text | `HEAD` | candidate commit (default HEAD) |
| `--repo` | file | `.` | Git repository (default current folder) |
| `--test-path` | file | `-` | literal repo-relative test file or directory to copy as a diff; repeat for more |
| `--cmd` | text | `-` | same targeted test command for both worktrees, quoted, no implicit shell |
| `--red-contains` | text | `-` | literal marker of the expected regression failure in the last 32 KiB of test output; pytest echoes the failing source line, so prefer a marker only the exception prints, e.g. start it with 'AssertionError: ', over text copied from the assert in the test |
| `--green-contains` | text | `-` | literal proof that the run on HEAD executed the test and passed (e.g. pytest's "1 passed") in the last 32 KiB of test output; exit 0 alone is also what a skipped test prints |
| `--red-exit-code` | number | `1` | expected normal RED exit status, 1–125 (default 1; Cargo typically uses 101) |
| `--timeout` | number | `120.0` | per-phase test timeout (default 120.0 seconds) |
| `--json` | flag | - | print the JSON receipt |
| `--emit` | file | `-` | also write the JSON receipt |

## Guards

### `guard recompiles`

torch.compile integer-attribute recompile-storm detector: scan .py source statically, or a dynamo recompiles log at runtime

| option | kind | default | what it does |
|---|---|---|---|
| ``paths` (argument)` | file | `-` | .py source (static scan) or dynamo recompiles log text |
| `--limit` | number | `8` | recompiles per code object that count as a storm (dynamo cache_size_limit; default 8) |
| `--emit` | file | `-` | also write a coreglass/torch-compile-report/v1 receipt for `coreglass xray` |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard iso`

Iso-Time vs Iso-Token guard: warn when a speedup claim is iso-token only, with no wall-clock throughput parity

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | claim JSON (baseline/candidate or arms, each with tokens and optional wall_s/wall_ms) |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard quant-manifest`

selective-quantization manifest guard: conv projections, candidate selectors and norms must stay BF16/FP32

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | manifest JSON (layers/tensors entries or a flat name->dtype map) |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard ptx`

Workbook #88 TensorLean static PTX/kernel bug-pattern gate: int32 index wrap near 2^31, sm_120/sm_121 async-proxy sync hazards, unaligned scale and empty-KV boundaries

| option | kind | default | what it does |
|---|---|---|---|
| ``paths` (argument)` | file | `-` | .cu/.cuh/.h/.hpp/.cc/.cpp/.ptx files or directories |
| `--emit` | file | `-` | also write a coreglass/ptx-gate-report/v1 receipt |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard spec-cliff`

Workbook #179 spec-verify cliff: find the first draft width B in a 1..16 sweep whose per-token verify cost regresses

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | sweep JSON: [{"batch": B, "ms": T}] or {"rows": [...]} |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard ne00`

Workbook #179 ne[0] width-alignment drop detector: unaligned innermost widths slower than the aligned median

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | width-sweep JSON: [{"ne0": N, "ms"\|"tok_s"}] |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard dflash-copy`

Workbook #179 DFlash host-copy prefill canary: host<->device copies inside the prefill window

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | trace JSON: {"events": [...]} or a bare event list |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard vulkan-ts`

Workbook #181 Honeykrisp/KosmicKrisp Vulkan timestamp guard: query pool <4096, per-dispatch CB fallback on zero/duplicate timestamps

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | profile-spec JSON (query_pool_size, timestamps) |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard gdn-split`

Workbook #181 GDN split-invariance: outputs must be bitwise identical across split factors

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | case JSON: {"outputs": [{"split", "tensor"}]} |
| `--preset` | choice | `-` | pin the case to the Qwen GDN launch contract: block_size=528 on every arm, exactly one num_splits=1 reference arm; one of `qwen-528` |
| `--ulp` | number | `0` | relax the bitwise check to an N-ULP bound |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard spark-sync`

Workbook #181 DGX Spark CU_CTX_SCHED_BLOCKING_SYNC check: async launches make wall timings undercount

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | receipt JSON (device, env, ctx_flags) |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard fp16-promote`

Workbook #186 fp16-scale -> fp32-matmul promotion detector: fp16 scales in fp32 accumulation, per-element promote inside loops

| option | kind | default | what it does |
|---|---|---|---|
| ``paths` (argument)` | file | `-` | kernel source files (.metal/.cu/.cpp/.h/...) |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard vision-enc`

Workbook #186 use_ij_pos_encoding vision check: the encoder needs the i,j grid flag or it falls back to learned 1-D positions

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | model/vision config JSON |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard kv-bf16`

Workbook #179 sm_120/sm_121 verify-path KV dtype check: KV must stay bf16

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | receipt JSON (kv_dtype/kv_cache_dtype) |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard moe-war`

Workbook #181 MoE write-after-read hazard: expert-buffer writes with no barrier after in-flight reads

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | trace JSON: {"events": [...]} or a bare list |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard affine-scale`

Workbook #186 bf16-vs-fp16 affine scale detector: mixed half dtypes in the dequant pair

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | kernel spec JSON (scale_dtype, bias_dtype, ...) |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard dequant-roofline`

Workbook #262 dequant-redundancy roofline: decompressed output re-read by the next matmul, and CUDA/Metal event-vs-HW timer attribution split

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | kernel trace JSON: {"kernels": [...]} |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard lora-fusion-break`

Workbook #260 LoRA fusion-breaking dequant/recast split detector

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | per-layer launch JSON: {"kernels": [...]} |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard spde`

Workbook #183 sub-4-bit SPDE safety: prompt-critical tensors below 4 bpw (embeddings, norms/head, attn K/V)

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | tensor manifest JSON: {"tensors": [...]} or list |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard bench-card`

Workbook #216 benchmark-card discipline: cold fresh-prose vs reused/edit decode must be separated, and lookup_corpus (none|public|private) disclosed

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | benchmark card JSON or {"cards": [...]} |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard license-lint`

Workbook #216 license provenance firewall: flags AGPL-3.0, LGPL-3.0, MITNC-1.0 copy traps and Mistral-MaaS non-OSI terms

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | license manifest JSON: strings, {name: lic} map, or {"models"/"dependencies": [...]} |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard sycl-prof`

Workbook #217 SYCL enable_profiling lint: profiling queues/events pay Level Zero V2 per-launch overhead on the hot path

| option | kind | default | what it does |
|---|---|---|---|
| ``paths` (argument)` | file | `-` | SYCL C++ sources or directories to scan |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard cuda-barrier`

Workbook #246 static CUDA barrier and shared-memory hazard lint

| option | kind | default | what it does |
|---|---|---|---|
| ``paths` (argument)` | file | `-` | CUDA sources or directories to scan |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard nan`

Workbook #294 static kernel audit: -ffast-math-unsafe isnan(), unclamped 0x7fffffff router sentinels, and NaN-swallowing min/clamp/fminf/fmaxf across MSL/CUDA/WGSL/GLSL sources

| option | kind | default | what it does |
|---|---|---|---|
| ``paths` (argument)` | file | `-` | kernel sources or directories to scan |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard weight-residency`

Workbook #294 Pre-Ready Weight Residency Gate: wired bytes verified against expected before Request #1, speculative decode OFF during the measurement

| option | kind | default | what it does |
|---|---|---|---|
| ``paths` (argument)` | file | `-` | residency receipt JSON files |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard spec-ctx`

Workbook #217 report-field check: decode must be labelled plain vs speculative, and both context_configured and context_filled must be quoted

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | report JSON or {"reports"/"cards": [...]} |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard staging-reset`

Workbook #218 staging-slot reset parity: after a >=8k-token prompt the slot must be reset and post-prompt decode must hold baseline (Strata v0.2.36.1 regression)

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | receipt JSON (prompt_tokens, staging_slot, baseline/post decode tok/s) |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard anec-quant`

Workbook #224 (@anemll) ANEC manifest lint: HWX silent FP16 fallback, FP8 scale groups >64, and zero-point=-128 saturation

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | ANEC manifest JSON (mil-hwxc *-anec-package) |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard macos-thermal`

Workbook #224 macOS silent-throttle guard: PMU/CLPC speed-limit + GPU clock evidence and AC-wattage sag under a nominal thermal state

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | probe capture: {samples: [...]} JSON or raw CGT_*/thermlog text |
| `--abort-at` | choice | `2` | abort when a sample's NSProcessInfo thermal state is at or above this (0 nominal, 1 fair, 2 serious, 3 critical; Workbook #359 default 2 — the quench `thermal >= 2` rule); one of `0`, `1`, `2`, `3` |
| `--json` | flag | - | print the verdict and the findings as JSON |

### `guard slc-rotation`

Workbook #359 (DeeStiz/quench) hot-cache guard: a decode microbenchmark that re-reads one weight buffer runs SLC-resident and reports cache bandwidth as tok/s — require an 8-buffer weight rotation in the receipt, or plan one

| option | kind | default | what it does |
|---|---|---|---|
| ``path` (argument)` | file | `-` | receipt JSON with weight_buffer_rotation block(s) — a path decides; the plan options below are for planning without one |
| `--weight-bytes` | number | `-` | plan mode: one weight buffer's bytes |
| `--buffers` | number | `8` | plan mode: rotation depth (default 8) |
| `--slc-bytes` | number | `-` | plan mode: SLC size for the exceeds-SLC check |
| `--json` | flag | - | print the verdict and the findings as JSON |
