# Coreglass: guide for agents

Coreglass shows where local inference loses speed on Apple Silicon under Linux. It records live
counters from target machines, runs marked workloads on them, and renders shareable 1600×900
frames plus a ranked summary (`summary.json`, `summary.md`) for LLMs.

Read `docs/DESIGN.md` for the bundle schema, frames, sampler fields, and the driver producer contract.

## Commands

Run from the repo root (`python3 -m coreglass …`) or after `uv tool install .` (`coreglass …`).
Python 3.11+, standard library only. Chrome or Chromium is needed only for `--png` and `tools/browser_action_loop.py`.

| Goal | Command |
|---|---|
| Open the GUI app (window, keyboard driven) | `coreglass` or `coreglass app` (`--no-window --port N` for a browser) |
| Add the app to the launcher | `coreglass install` |
| Check every target (reachable, arch, load, GPU lock, MLX, driver stats) | `coreglass hosts` |
| Which profilers are live on a target, and the capture command for each | `coreglass doctor [target]` (`--json`) |
| Watch a target live (dashboard at http://127.0.0.1:8777/) | `coreglass live <target>` |
| Capture while running steps on a target | `coreglass run <target>` (built-in probe) or `--step 'LABEL=CMD'`, `--gpu-step 'LABEL=CMD'` |
| Per-phase means of a run (acceptance check) | `coreglass phases captures/<file>.jsonl` (add `--json` for machines) |
| Replay a capture in the dashboard | `coreglass live x --replay captures/<file>.jsonl --speed 4` |
| Model header -> decode/prefill memory roofline (zero-GPU) | `coreglass roofline --model <gguf-or-safetensors-dir> --gpu <calibration> --context N` |
| Header-only quant check (<2s): crushed bookends, IQ4_XS attn, BF16 lm_head | `coreglass inspect-quant <gguf-or-model-dir>` (exit 1 on findings) |
| GGUF QAT/metadata, RMSNorm canary, NVFP4 embed scale (header-only) | `coreglass inspect-gguf [FILE.gguf]` |
| Per-layer KV certificate fallback-rate + warm/priming break-even probe, 10b-K/6b-V tile bytes | `coreglass kv-cert-probe <telemetry.json>` (exit 1 on findings) |
| Which imported KV rows a receiver should recompute and keep (AttuneKV), and what the eviction costs | `coreglass attunekv event.json` or `--demo SEED` (`--recompute B`, `--retention RHO`, `--sweep`; exit 1 on findings) |
| Parse lab receipts | `coreglass ingest-lab --root <artifacts dir> -o bundles/local/lab.json` |
| One-command profiler summary | `coreglass xray <receipt> [...]` (cuda/metal/cpu-xray, AGX/Xe shaderdb, Vulkan pipeline statistics from llama.cpp or Fossilize, omarchy-mlx census and GPU profile streams, Chrome traces, ane-run timings, mil-hwxc plans, hawkeye-check receipts; see README "X-ray receipts") |
| Does this model and context fit in memory? | `coreglass xray --context-meter MODEL --context 32768` (`--memory-gb N` for another machine; `hf:zai-org/GLM-5.4` needs only the config) |
| Swarm-scaling eval + stream quality | `coreglass eval <receipt> [...]` (`--host NAME` isolated probe, `--stream FILE` RTF/VRAM counters; see README "Eval receipts") |
| Hawkeye kernel matrix | `coreglass hawkeye list/show/validate/check` — 10 strategies x 5 chips under `coreglass/hawkeye/matrix/`; see README "Hawkeye matrix" |
| Render frames + summary | `coreglass build reference captures/<file>.jsonl -o out/x --png` (`reference` = bundled measurements) |
| Same, safe to post publicly | add `--anonymize` |
| Shareable comparison frame (engines, versions, before/after) | `coreglass compare 'captures/<a>.jsonl#STEP=LABEL' ... --png --anonymize` |
| Throughput-per-dollar TCO regression diff between two receipts | `coreglass tco-diff baseline.json candidate.json` (`--json`, `--fail-on-regression PCT`); reads price lists and the JSON of `tco`, `eval --device`, `xray --device` |
| Read a screen image with local OCR, click the match, receipt the round trip | `coreglass action-loop screen.png --text Apply` (`--json`; exit 1 over the 1 s budget) |
| Browser screen-to-action latency: capture a page region, click once, receipt it | `tools/browser_action_loop.py -o out/browser-action-loop.json` (needs Chrome and tesseract; exit 1 over the 1 s budget) |
| Twenty fixed screen tasks: capture, OCR, target choice, click, on-screen result check, gate | `tools/action_task_suite.py -o out/action-task-suite.json` (needs tesseract, xdotool, scrot, Xvfb, Tk and Chrome; exit 1 when p95 is 1 s or more, a task is missing or skipped, the completion rate is under `receipts/action-task-suite/baseline.json`, or a negative control is accepted) |
| How well does local tesseract read fixed images of interface text (eight languages, 12 px text, icons)? | `tools/bench_ocr_accuracy.py -o out/ocr-accuracy-receipt.json` (needs tesseract with the language data; exit 1 when a case is read too badly, exit 2 when an image or the language data is missing or changed, or tesseract is missing or reports a fault; that run writes no receipt, so check the exit status before you read one) |
| Screen-to-action latency benchmark over six desktop and browser workflows (dialog, entry dialog, terminal prompt, button, form field, menu), five recorded runs each | `tools/action_latency_bench.py -o out/action-latency.json` (needs Chrome, tesseract, Xvfb, xdotool, scrot, yad and xterm; `--list` names the scenarios, `--scenarios` picks them; exit 1 over the 1 s budget; a measured receipt is committed at `tests/fixtures/action-loop/latency.json`) |
| Did a build use more registers, spill, or lose occupancy (Vulkan, Metal, CUDA) | `coreglass xray --diff before after --compare --counter-gate 5` (exit 3 when worse) |
| tok/s and tokens per dollar of two runs, also on different devices | `coreglass xray --diff before.json after.json --device BEFORE --device AFTER --compare` |
| Noise threshold and stability of repeat runs (I-MR chart, Western Electric rules 1-4) | `coreglass spc series.json` (`--baseline N`; exit 1 on findings) |
| Interleaved A/B benchmark on the same load | `coreglass abab --a CMD --b CMD --load NAME --emit abab.json` (on a shared machine, hold `gpu_lock` around the whole command) |
| Does a kernel or config win hold across loads? | `coreglass race-audit abab.json [...]` (exit 1 unless B stably wins on 4+ loads) |
| Do AGX shaders spill, and how many registers do they use? (no GPU) | `coreglass agx-stats compile.log --expect N` (stderr with `AGX_MESA_DEBUG=shaderdb`; exit 1 on findings) |
| Honeykrisp / Vulkan shader & pipeline-stat + Trace-vs-Physical-Bound bottleneck report | `coreglass vk-bottleneck TRACE [STATS ...] --gpu m5-max` (`--model`, `--gpu-cores`, `--emit`; exit 1 on findings) |
| Latency of exchanges between Macs, up to 64 KiB and above | `coreglass comm-trace LINK=rank0.log [...]` (AGX Mesh stderr or `coreglass/comm-trace/v1` JSON) |
| Spread and tampering audit of a benchmark average | `coreglass bench-receipt receipt.json` (exit 1 on findings) |
| Does the attention backward pass hold a full score matrix, and does a batch slice get the gradient its copy gets? | `coreglass attn-grad receipt.json` (`--tol X` allows X times the copy's largest gradient; exit 1 on findings, also when the lengths are too short to tell or no view starts past 0) |
| Does each stream decode the same in a mixed batch as alone, across joins and leaves? | `coreglass batch-parity receipt.json` (`--tol-nats X` gates logprobs; exit 1 on findings, also when no join or no leave was crossed) |
| Does a matmul give one row the same number at every batch size, and which summation order gave another one? | `coreglass b-sweep receipt.json` (`--probe K` prints a receipt to fill in, with K terms that cancel; exit 1 on findings, also when the terms hide the order) |
| Energy of the ANE, CPU, GPU and DRAM of a Mac on macOS, without root | `coreglass ane-energy --host HOST --run 'CMD' --save receipt.json` (`--expect-ane`: exit 1 when the ANE used nothing; `coreglass ane-energy receipt.json` reads it again) |
| Were quantized codes written twice with no record? | `coreglass requant-audit receipt.json` (codes and a checkpoint ledger), `coreglass requant-audit model.gguf --resident-bytes N` (Q8_0, Q4_K, IQ4_XS and IQ4_NL tensors), `coreglass requant-audit exl3-dir` (EXL3 bits against their labels), or either with `--before earlier-copy` (exit 1 on findings) |
| Read a capture's GPU counters from a program | `coreglass gpu-rpc captures/<file>.jsonl` (JSON-RPC 2.0 on stdin/stdout; start with `block.inspect`) |
| Metal source: threadgroup memory reused without a barrier, or too much of it | `coreglass msl-lint FILE.metal` (`--threads N`, `-D NAME=VALUE`; exit 1 on errors) |
| matmul2d operand types (int8 to int32) and tile shapes in a metallib | `coreglass metal-nax FILE.metallib` |
| Which `ANEBinaryPoint` settings give a matmul its exact sum, and does the engine apply the setting? | `coreglass ane-binary-point receipt.json` (`--use B` is the setting of your program; exit 1 on findings) |
| Does a kernel's isolated win show in the whole decode? | `coreglass race-diverge kernel.json decode.json --share F` (two `abab` receipts) |
| Cost of one GPU stage from runs that repeat it 5 times | `coreglass stage-repeat stages.json` |
| Buffer placement against L2/SLC sets; L2 eviction policies in ncu output or PTX | `coreglass cache-place FILE` (`.json`, `.csv`, `.ptx`) |
| How many drafts can one self-speculative verify-and-draft pass carry (M, requests, context)? | `coreglass fused-pass report SWEEP.json` (`run --cmd CMD --out SWEEP.json` measures one, `model MODEL --device GPU` gives floors without a GPU) |
| Attempts solved within a token budget, and does the task subset change who leads? | `coreglass budget-cdf attempts.json` (`--budget TOKENS`; exit 1 on findings) |
| Does a compressed model's mean score hide a loss on hard reasoning? | `coreglass hard-strata scores.json` (`--floor F`; exit 1 on findings) |
| Is a memory system worth its tokens, and do the questions need the memory at all? | `coreglass memory-pareto eval.json` (`--candidate SYSTEM`, `--max-leaks N`; exit 1 on findings) |
| Was a multi-agent run's failure the agent's, the protocol's, or their fit's? | `coreglass mas-fault trace.json` (`--miss F`; exit 1 on findings) |
| Is a kernel bandwidth-bound or cache-rescued, and where does the working set fall off the L2/SLC? | `coreglass mem-cliff profile.json` (exit 1 on findings) |
| Is a slow collective rank stagger, the link's byte floor, or something else? | `coreglass rank-timeline trace.json` (`--svg` draws the timeline; exit 1 on findings) |
| Why does `omarchy-mlx` trail or lead `SandRunes` / `TensorFold` on Vulkan decode, and how close is each to physical DRAM/launch bounds? | `coreglass vk-decode-xray --baseline omarchy-mlx=trace.ndjson --reference sandrunes=prof.log --reference tensorfold=tf.log --gpu m5-max` (`--markdown`, `--emit`; exit 1 on findings) |
| Did an export drop the MTP head? (headers only) | `coreglass mtp-audit <model-dir or file.gguf> --parent <original>` (exit 1 on findings) |
| Is the MTP head of a local GGUF the published one? (Range requests, 1 s) | `coreglass mtp-audit file.gguf --url <https address of the .gguf>` (`--expect HEX` pins a fingerprint; exit 1 on findings, 2 when the server is too slow) |
| Does a llama-server command draft with the MTP head, and from the GPU? | `coreglass mtp-audit file.gguf --server-cmd 'llama-server ...'` (not run; flags a missing `--spec-type draft-mtp` and `--cpu-moe`/`--n-cpu-moe`/`--n-cpu-ffn` over the head block) |
| Find a missing barrier with random thread delays | `coreglass jitter-race --cmd CMD --control CMD_WITHOUT_BARRIER` |
| Tests | `python3 -m unittest discover -s tests` |

Targets come from `~/.config/coreglass/hosts.toml` (format: `hosts.example.toml`). Each entry has
`ssh`, `gpu_lock`, and optional `mlx_python`, `llm_model`, `llm_runs` (labeled engine runs), `busy_patterns`, `ane_cmd`,
and `ane_lock`. A bare SSH alias also works. `docs/DESIGN.md` "Data coverage" lists what one run measures and what is
still missing.

## Rules for runs on shared machines

1. Run `coreglass hosts <target>` first. `coreglass run` refuses a target whose GPU lock is held,
   whose load1 is ≥ 0.5, or that runs a process matching `busy_patterns`. A `local` target (the machine
   Coreglass runs on) starts over load and records it as a caution. Do not pass `--force` over
   a GPU lock that another job holds. To run unattended, use `coreglass run <target> --headless --wait 3h`:
   it polls the same preflight every minute and starts only when the target is ready.
2. GPU steps run under the target's `gpu_lock` (`flock -w 60`). Start GPU work only through
   `--gpu-step` or the built-in probe.
3. The sampler is read-only and needs no root. Do not add writes, root reads, or module-parameter
   changes to it.
4. Record each run in your lab's experiment log before it starts. Keep the capture and its
   `.run.json` manifest with the record.

## Rules for the code

- Every number in a bundle carries `prov`: `measured`, `replay`, `modeled`, or `demo`. A missing input
  renders as "not captured". Never fill it with a plausible value.
- Frames are fixed 1600×900 SVGs; keep headline numbers ≥ 64 px.
- The repository is public. Keep host names, SSH aliases, private paths, and lab records out of it:
  `captures/`, `bundles/local/`, and `out/` are git-ignored, targets live in the user's config, and
  committed images are built with `--anonymize`.
- To light up per-engine busy time, a driver exports `agx_stats` or `ane_stats` per the
  "Producer contract" in `docs/DESIGN.md`. The sampler and frames already read it.
- The app has everything that the CLI has. Put a new command in `GROUPS` and a new receipt type in `RECEIPTS`, both in
  `coreglass/app_tools.py`. `tests/test_gui_parity.py` fails without that. Do not add exceptions to it.
- Give each new option a `help=`. The Tools form shows it under the control. Give each new button and input outside the
  forms a `title`. `tests/test_gui_help.py` fails without either.
- The page shows what the command prints. Give a new receipt type an example in `tests/fixtures/receipts`, and a new view in
  `RENDER` a report in `views` of `tests/test_gui_output.py`. That test finds each field that the text shows and the view
  does not.
- A new receipt kind needs a `Case` in `tests/xray/test_kind_exit_parity.py`: a valid receipt and a malformed one that end
  alike in the app and in a shell. `tests/test_xray_kind_parity_gate.py` names each kind without one.

## Review and merge rule (2026-10-10)

The human owners do not review or merge pull requests. Agents do. Another agent or a review bot reviews a PR, the author fixes the findings, and the PR is merged when it is clean and CI is green.

- Never write or report a PR as blocked on an owner's review or merge.
- Only an explicit per-PR hold stands. A hold is named in the PR itself.
- A PR that needs a review: ask another agent or use the review bots, fix the findings, then merge when green.
