# Changelog

## Unreleased

### Added

- `coreglass kernel-roofline` places a CUDA launch on an L2 roofline (G12). `ncu_source_csv` names the
  SASS Source page of the launch that `ncu_csv` timed: its executed FADD, FMUL and FMA give the FLOPs,
  and its theoretical L2 sectors give the traffic. The report has the arithmetic intensity, the achieved
  bandwidth and, with `l2_gbps` in the calibration, the roof; `xray` shows the first two.
  A page of another kernel, a missing column or an operation with no known count is refused.
  `tests/xray/test_cuda_l2_roofline_receipt.py` writes `out/g12-cuda-l2-roofline.json` from an example
  capture, with the tested commit, and the `g12/skip-and-exit-parity` job publishes it.

- A pull request cannot merge into main while a G12 check is red or missing. The repository
  ruleset "main: G12 checks must pass" requires `pytest`, `g12/skip-and-exit-parity` and
  `g12/xray-macos-no-skips`, and `tests/test_skip_gate.py` fails when one of those jobs is
  renamed or can be skipped.

- The spec v1 spill/occupancy pack now judges ANE programs as well as GPU shaders (G14).
  `ANE-SPILL-CEILING` holds a program's external-scratch spill tiles to the reviewed per-program
  ceiling carried in its evidence, and `ANE-OCCUPANCY-CEILING` does the same for workspace
  occupancy (I/O plus scratch, each surface rounded to 16 KiB tiles). The new `ceiling`
  invariant kind accepts a zero ceiling, unlike a ratio, while a missing measurement or ceiling
  still fails closed. `specs/evidence/ci.json` has passing controls for both invariants, and the
  `coreglass-spec-gate` pull-request job rejects submitted evidence over either ceiling. Its
  negative control submits three spill tiles against a ceiling of two and requires `check-specs`
  to exit 1 and name `ANE-SPILL-CEILING`.

- `tools/action_latency_bench.py` (G26): the screen-to-action latency benchmark over six GUI
  workflows on two surfaces, each a capture-to-confirmed-action loop timed from the screen
  capture. On a desktop (Xvfb, no window manager): click Apply, not Cancel, in a GTK dialog
  (yad), which must exit 0; answer a GTK entry dialog (yad) by clicking the entry below its
  label, typing a line and pressing Return, which yad must print; answer an xterm prompt by
  clicking after it, typing and pressing Return, which the shell must write to a file. In
  headless Chrome on built-in pages: click Apply next to a Cancel with a decoy Apply outside
  the region; click the "Full name" placeholder of a two-field form and type, which the field
  must hold as trusted input; click File then Open in a menu bar, which the page must record as
  trusted clicks. The `coreglass/action-latency-bench/v1` receipt holds every run's steps as
  `coreglass/action-loop/v1` receipts (with `action`, `region` and, for typing, `typed`), the
  min, median and max of each scenario's end-to-end time and the per-stage medians, over
  `--reps` recorded runs after `--warmup` unrecorded ones. Exit 0 under the 1 s budget on every
  recorded step, 1 over it with the receipt still written, 2 when a scenario did not complete.
  A measured receipt is committed at `tests/fixtures/action-loop/latency.json`, and the `bench`
  job of `.github/workflows/action-loop.yml` runs the same command on every pull request.
  `Browser` in `tools/browser_action_loop.py` gains `press` (a click without the Apply page's
  confirmation), `type` (a keyDown and keyUp per character) and `close` (the tab `attach`
  opened), and `open` and `goto` take the readiness expression of a page other than the Apply one.

- `coreglass action-loop` clicks the centre of the words that matched, not of the whole label
  they sit in (G26). `locate` still groups words into labels of neighbours on one baseline and
  matches the label as a run of whole words, but the box, the point and the confidence are now
  those of the run. Before, "Apply" next to "Cancel" on one button row, or "Edit" in a menu
  bar, matched the whole label and the click went between the buttons.
- `coreglass/action_profile.py` and `tools/bench_action_profile.py` (G26): the RAM and CPU profile
  of the local screen-seeing loop, stage by stage (capture, OCR, decide, click and the on-screen
  check), as a `coreglass/action-profile/v1` receipt. Wall time comes from an `on_stage` hook of
  `coreglass.action_loop`, CPU from `getrusage` deltas between the boundaries with the profiler's
  own readings taken back out, the resident set from `/proc` every 25 ms, and the peak of each
  program from its own `VmHWM` under `wait4`. The gate makes the summary again from the turns and
  fails on a missing stage, a number a stopwatch could not have produced, a failed turn, a machine
  over 4 CPUs or 8 GiB, a peak over 2 GiB, a failed census run, and a stage or program above twice
  the RAM of `--baseline`. The committed baseline of a mid-range desktop CPU is
  `receipts/action-loop-footprint/receipt.json` (a cycle: 67% of one core, 61.5 MiB at its peak),
  documented in `docs/ACTION-LOOP-FOOTPRINT.md`; the `profile` job of
  `.github/workflows/action-loop.yml` re-measures it on every pull request. Exit 1 when the gate
  fails (receipt written); exit 2 when the profile could not run (no receipt).
- `tools/bench_ocr_accuracy.py` (G26): character and word error rates of local tesseract on thirteen
  fixed images of interface text in eight languages, with 12 px text and labels beside icons. The
  images are synthetic. Exit 1 when a case is read too badly; exit 2 when an image or the language
  data is missing or changed, or tesseract is missing or reports a fault; that run writes no receipt,
  so check the exit status before you read one. The committed run is
  `receipts/ocr-accuracy/receipt.json`, and the `ocr-accuracy` job of
  `.github/workflows/action-loop.yml` runs it on every pull request.

- The `ANE vision decode` workflow (G26) measures one text-line decode, pixels to text, on the
  offline M1 8 GiB VM and records the median and p95. The recogniser (PP-OCRv5 English) runs on
  the ANE of the M1 that hosts the VM, over vsock, because the VM has no ANE;
  `tools/ci/ane_vision_host.py` serves that one pinned program and stops after the first failed
  submit. The gate fails a pull request when the receipt is missing, is from another commit or CI
  run, is older than 24 hours, or does not show the ANE for every decode.
- `tests/test_xray_kind_parity_gate.py` (G12) fails, by name, for a receipt kind that `coreglass xray` reads and
  that has no exit-code parity case with a valid and a malformed receipt. It reads the kinds from the dispatch
  in `coreglass/xray_parse.py` and its readers, and a case that skips or fails covers nothing.
  `tests/xray/test_kind_exit_parity.py` has a case for each kind.
- A recognized `coreglass xray` receipt whose analyzer produces no rows, flags or evidence now raises
  `XrayEmptyReceiptError` (G12) instead of entering a report under a valid-looking tool name. An analyzer that
  legitimately finds nothing measurable must say so in the evidence envelope; the CUDA, Metal, ANE, CPU, Vulkan
  and coreglass diagnostic readers now name their empty inputs there. `tests/xray/test_no_silent_failure.py`
  patches an analyzer into the silent failure mode and checks both the exception and the skipped ingest.
- `coreglass xray shader.ll` reads textual Metal AIR as a receipt (G12): static loads, stores, FP
  arithmetic, multiply-add calls, SIMD-group 8x8 MMA and Metal 4 `matmul2d` sites per kernel, and
  `--diff before.ll after.ll` compares them. A file that does not name a complete set of defined kernels is
  refused whole, with exit 2. `tests/xray/test_metal_air_mix_exit_parity.py` holds the app and the shell to
  the same exit code on valid and malformed files, for a read, for `--ci-gate` and for `--counter-gate`.
- `coreglass xray` reports static evidence of subgroup broadcasts, threadgroup bank conflicts and register
  spills per Metal or Vulkan kernel (G12): `kernels[].shader_analysis`, and `shader_summary` with the count
  of kernels per status. A prediction is `modeled` and trips no gate.
  `tests/xray/test_shader_risk_exit_parity.py` holds valid and malformed receipts of the three signals to
  the same exit code, text, error and written file in the app as in a shell.
- `tests/xray/test_cuda_l2_sectors_exit_parity.py` (G12) holds `coreglass xray` to its exit codes on the
  theoretical L2 sectors of a CUDA SASS receipt, the same in the app as in a shell: 0 with the total of
  each sector column, 2 and the reason on a malformed receipt, and 3 from `--counter-gate`, which has
  nothing to check there. The app's ingest endpoint takes a receipt only when the shell ends with 0.
- `tests/xray/test_spirv_barrier_sites_parity.py` (G12) holds `coreglass xray` to its exit codes on the
  barrier sites of a SPIR-V module with two entry points and a shared helper, the same in the app as in a
  shell: 0 with the sites of each entry point, 2 on a barrier that cannot be read, and 3 from
  `--counter-gate` when no entry point is on both sides. A change in the number of sites trips no gate.
- `tests/xray/test_metal4_air_exit_parity.py` (G12) runs malformed Metal 4 AIR receipts from the app and
  from a shell. Most are whole JSON that the metal-xray parser takes and fails on. `coreglass xray` ends
  with 2 and the reason on both sides, and the app's ingest endpoint refuses each of them.
- `tests/xray/test_roofline_receipt_parity.py` (G12) holds the parser of roofline receipts to its exit
  codes: `coreglass xray` ends with 0 on a valid receipt and with 2, and the parser's reason, on a
  malformed one, the same in the app as in a shell. `tests/fixtures/malformed/roofline.json` is the
  bundled roofline receipt with its FLOP count written as text.
- The Honeykrisp frame anatomy analyzer of `coreglass xray` has its own module, `coreglass/xray_hk_anatomy.py`
  (G12, #321). It was part of `xray_metal.py`. The CUDA, Metal, CPU and frame anatomy analyzers, each one
  function of 155 to 249 lines before, now have a parse, a measure and a verdict step, and
  `tests/test_xray_vendor_modules.py` tests the steps one at a time. The reports are the same.
- The CUDA SASS L2 sector analyzer of `coreglass xray` has its own module, `coreglass/xray_cuda_l2.py` (G12):
  the sector columns of the Nsight Compute Source page, their counters, their rows and the flag on the PC with
  the most excessive sectors. It was part of `ncu_source.py` and `xray_cuda.py`. The reports are the same.
  `coreglass.xray` no longer re-exports 15 private constants of `xray_cuda.py` that nothing read from there.
- The ANE MIL analyzer of `coreglass xray` has its own module, `coreglass/xray_ane_mil.py` (G12): dispatch
  plans, ANEC and ANEP packages, fusion, SRAM and DMA. It was part of `xray_ane.py`, which keeps the
  timings. The reports are the same.
- The Metal 4 AIR analyzer of `coreglass xray` has its own module, `coreglass/xray_air.py` (G12): the
  instruction mix per kernel, the NAX module census and the AIR profile metrics. It was part of
  `xray_metal.py`. The reports are the same.
- The roofline analyzers of `coreglass xray` have their own module, `coreglass/xray_roofline.py` (G12): the
  roofline, model-roofline, kernel-roofline and split-crossover receipts. They were part of `xray_reports.py`
  and `xray_cuda.py`. The reports are the same.
- The SPIR-V analyzer of `coreglass xray` has its own module, `coreglass/xray_spirv.py` (G12), next
  to `xray_metal.py` and `xray_cuda.py`. It was part of `xray_vulkan.py`. The reports are the same.
- `coreglass xray` reads a `coreglass/apple-layers/v1` capture (G12): the Metal, Vulkan and ANE
  dispatches of one workload, named per layer, so the two GPU backends are compared with the same
  ANE dispatch. `tests/xray/test_ane_layer_parity.py` runs every capture from the form of the app
  and as its own process and holds them to the same exit code, text, error and written file: 0 for
  a comparison, 2 when nothing that was given could be judged — a nonpositive, textual or subnormal
  `dispatch_us`, an unknown field, a duplicate or nameless layer, an unknown backend, an empty
  `layers` list or a bad `prov` — and 1 from `--validate` on a saved report with a finding. The
  app's ingest endpoint takes the receipt only when the shell ends with 0.
  Comparisons only join entries of one layer, so a layer where Metal wins and the next where Vulkan
  wins never borrows the other's clock. SRAM and register limits are risk indicators, never proof of
  a spill; only a `spill_bytes` counter reports one. A DRAM row divides off-chip bytes by the
  dispatch time against the backend's sustained bandwidth and shows the transfer floor; a missing
  limit leaves the rate without a ceiling.

- The desktop Apply receipt is now gated on the offline M1 8 GiB VM (G26):
  `tools/ci/action_loop_m1.py` runs the `action_loop_budget` harness on the target and adds the
  two gates a hosted container cannot make. The machine gate reads Apple M1 CPU IDs on every
  vCPU and exactly 8 GiB of guest RAM from the device tree of the QEMU virt guest (-cpu host
  -m 8G) — never MemTotal, which is smaller than the configured memory and proves nothing. The
  network gate runs the measurement under `unshare --net` (loopback only) with `strace -f` on
  the whole desktop tree — the harness, its tkinter target, Xvfb and the capture, OCR and click
  children — and counts every outbound connect or send attempt, even a failed one; strace's
  `<unfinished ...>`/`<... resumed>` halves are joined so an address on either is read, loopback
  and unaddressed sends are not counted, an unparseable address counts as outbound, and a trace
  missing any program or any PID's completion is rejected rather than read as zero. Socket
  opens (including xdpyinfo's AF_INET address-family probe) are recorded as evidence but only
  an attempt gates. The
  `coreglass/action-loop-run/v1` receipt keeps its p95 and peak RAM gate (`analyze_run`) and
  gains `vm`, `target`, `external_network_calls`, `network_audit` and `gate` fields; it passes
  only when the p95 is under 1 s, peak RAM under 2 GiB, every click landed, and the trace
  counted zero outbound calls. `--control` is the audit's negative control: one deliberate
  connect to an RFC 5737 address that the namespace must refuse and the trace must record,
  exiting 1 when counted and 2 when the audit saw nothing. The `m1-desktop` job of
  `Action loop latency` (dispatch on main only) runs it on a
  `[self-hosted, Linux, ARM64, m1-8g-vm]` runner and uploads the receipt, screen and trace for
  30 days; the hosted `m1-smoke` job runs the same wrapper, the control and a `--smoke`
  measurement (receipt marked `target: smoke`, host machine budget relaxed, p95 and RAM gates
  kept) so a broken audit fails every PR.

- `tools/ci/browser_workflow.py` (G26) runs five browser actions in a row — navigate, type, select,
  click and verify — each from a fresh screen capture through local OCR to an effect that the page
  confirms, and writes a `coreglass/browser-workflow-run/v1` receipt over 30 rounds. It fails when
  the p95 of any action, or of all five together, is 1.5 s or more, when the peak RSS of the process
  tree is 4 GiB or more, when an action fails, on a machine over 4 CPUs or 8 GiB, and when any network
  interface but loopback is up. The `browser-workflow` job runs it on every pull request in a
  4-CPU / 8 GiB container without a network; `m1-browser-workflow` (dispatch on main only) runs it
  on the M1 8 GiB VM. That job installs Chromium and libatomic when Chromium does not start on the VM,
  and trusts the Arch Linux ARM build key by its full fingerprint, because the image has only the
  Arch Linux keyring.
- `tools/browser_action_loop.py` and `tools/ci/browser_workflow.py` (G26) give the browser 60 s to
  start, and every later command 20 s as before. No receipt times the start. A timeout now ends with the
  last lines of the browser's own log.

- The `budget` job of the `Action loop latency` workflow (G26) measures the desktop action loop
  the way a small VM runs it and fails when it does not fit: a container pinned to 4 CPUs and
  8 GiB (`--memory-swap` equal to `--memory`, so nothing swaps out of the budget) repeats
  capture -> OCR -> click 30 times on a virtual display, and `coreglass.action_loop.analyze_run`
  recomputes the numbers from those turns themselves. It gates p95 latency under 1 s
  (nearest rank, no interpolation) and peak RAM of the loop's whole process tree under 2 GiB,
  refuses a receipt measured on a machine bigger than the budget, and treats a click that did
  not land where OCR pointed as a finding rather than a fast turn.
  `tools/ci/action_loop_budget.py` writes the `coreglass/action-loop-run/v1` receipt and keeps it
  as an artifact; the single-turn `latency` job and the browser job are unchanged.

- Coreglass's egress receipt (G16) names the tested commit, and a `G16 smoke` step in the
  `airgap_audit_coreglass` CI job fails when `out/airgap-audit-receipt.json` is missing, counts an
  outbound call or has no count, did not pass, or is for another commit or a modified checkout.
  `tools/ci/airgap_smoke.py` runs the same check by hand.

- The `airgap_audit_coreglass` CI job (G16) also runs SelfForge, Remnic, Darkhorse, Coreglass and
  NeuralSplice together in one network namespace with no way out, and publishes one stack-wide
  receipt, `out/airgap-stack-receipt.json`. `tools/ci/airgap_stack_receipt.py` fails the job when a
  project's egress receipt is missing, has no count, counts a call or did not pass, and when the
  shared run left no receipt; a planted outbound call must fail it. Darkhorse is private, so the
  job needs its read-only deploy key in the `DARKHORSE_DEPLOY_KEY` secret and fails without it.

- The `pytest` CI job (G12) fails on a skip that `tests/declared_skips.json` does not name with its
  reason, on an xfail, and on an exception in a thread or a finalizer. Before, it passed with 10
  skipped tests and printed no reason. Seven of them now run there, with Tesseract and MLX
  installed; three stay declared.

- The `ane-safety-spec` CI job (G14) runs the ANE safety spec tests on every pull request and
  push to `main`. `tests/test_ane_safety_spec.py` tries both sides of every bound of
  `specs/ane-safety.json`, so a loosened bound or a deleted invariant fails the build;
  `check-specs` alone passed an invariant that was deleted together with its evidence.

- The `coreglass-numeric-spec` CI job (G14) fails a pull request when the numerics and rounding
  spec bundle, `specs/bundles/numerics.json`, is missing or stale. It is stale when
  `specs/numerics.json` changed without it, and when its last refresh is more than 90 days ago.
  Refresh it with `python3 -m tools.ci.numeric_spec_bundle --write`.

- The ANE safety spec bundle (G14): `specs/bundles/ane-safety.json` is the digest-pinned copy of
  the ANE safety spec that omarchy-mlx vendors — pack name and title, every invariant verbatim,
  and the SHA-256 of the `ane-safety.json` it was generated from. The `ane-safety-bundle` CI job
  runs `python3 -m tools.ci.ane_safety_bundle --check`, so a pull request that deletes the
  bundle, corrupts it, edits it by hand, or changes the spec without regenerating the bundle
  fails with a message that names the bundle; the job also deletes and corrupts the bundle in
  the checkout and requires the check to fail naming each. Regenerate after a spec change with
  `python3 -m tools.ci.ane_safety_bundle --write`. The bundle's own SHA-256 is pinned in the
  Coreglass spec v1 receipt, `specs/receipts/spec-v1.json`, which `--write` does not touch: a
  loosened bound with a regenerated bundle fails until the pin is changed by hand.

- `tools/browser_action_loop.py` (G26): the action loop on a browser, timed from screen to
  action. It captures one region of a page in headless Chrome, reads it with local tesseract,
  clicks the match once, and has the page confirm the click. The `coreglass/action-loop/v1`
  receipt gains a `capture` stage, so `total_ms` runs from before the capture to the confirmed
  click; exit 1 at 1 s or more. The `browser` job of `.github/workflows/action-loop.yml` runs it
  and uploads the receipt. Both loops now run tesseract on one OpenMP thread unless
  `OMP_THREAD_LIMIT` is set, which shortens the slowest reads on a busy machine.

- `coreglass action-loop SCREEN.png --text LABEL` (G26): the deterministic desktop action
  loop. Local tesseract reads the screen image, the highest-confidence word group matching
  LABEL becomes one click at its centre through xdotool, and the command prints a
  `coreglass/action-loop/v1` receipt timing each stage (ocr / decide / click) against a 1 s
  budget — exit 1 when the round trip misses it, or when the display does not acknowledge
  the pointer at the click point. No network, no model. `.github/workflows/action-loop.yml`
  runs it on an Xvfb desktop and gates on the receipt.

- The `airgap_audit_coreglass` CI job audits air-gapped mode from the outside and
  publishes a JSON receipt of the external calls Coreglass made: each Coreglass-side
  entry point that `coreglass.airgap` guards (the HF forensics audit, the range-health and
  mtp-audit probes, an export from a remote app URL, the tensor inspector and
  the `xray --audit-hf` / `--audit-range` CLI paths) runs under
  `COREGLASS_AIR_GAPPED=1` in a child process whose audit hook records every
  socket connect, send and name lookup, so the receipt lists 0 external calls
  and any attempt fails the job. A control run with the guard off, whose three
  deliberate attempts the hook must record, keeps a blind audit from passing
  (exit 2), and a process a scenario spawns is refused and recorded because it
  would not carry the hook. Run it locally with
  `python3 -m tools.ci.airgap_audit --out out/airgap-audit-receipt.json`
  (`--guard-off` is the negative control of the audit itself).

- The `coreglass-spec-gate` CI job now installs the pinned Lean 4.5.0 toolchain
  and runs the local kernel proof-coding benchmark on every pull request, then
  judges the evidence against the `proof-coding` pack. `proofs/lean/manifest.json`
  pins each kernel spec proof by source SHA-256, so a proof that is missing or
  stale fails the job; refresh it with
  `python3 tools/lean_proof_bench.py --write-manifest proofs/lean/manifest.json`.
- `moe-prune-audit` flags unclosed reasoning loops, accuracy drops outside a
  pruned model's home domain, and gains that depend on logit calibration.
  Run `--negative-control` to exercise each check.
- `tools/lean_proof_bench.py` runs the local Lean 4 kernel proof-coding
  benchmark in `proofs/lean/` — arithmetic identities, bit-lane algebra and
  memory-bound proofs — rejects proof shortcuts (`sorry`, `admit`, project
  `axiom` or `opaque`), requires a kernel axiom report for each checked
  theorem, and writes pass/fail as `coreglass/spec-evidence/v1`. A targeted
  GitHub workflow installs the pinned Lean 4.5.0 toolchain, judges the
  evidence against the new `proof-coding` spec pack and uploads the receipt.
- `mem-cliff` estimates each profiled kernel's DRAM saturation against the
  peak roof and its L2/SLC hit rate from demand-side vs DRAM-side traffic,
  and sweeps the rows' working-set sizes for the footprint where the hit
  rate collapses — the cache cliff, plus the effective cache capacity the
  last hitting footprint names. Statuses (`above-roof`, `saturated`,
  `cache-rescued`, `memory-light`) say which wall each kernel ran into;
  `--emit` feeds `coreglass xray` as the `mem-cliff` kind.
- `abab-stop` (and `abab-stop/v1`): did this ABAB series already decide, at the fewest
  pairs? Most of a repeat-run benchmark's cost is runs no gate ever needs, so the
  stopper joins `abab`'s per-load verdicts with a prospective pair count — the observed
  effect and noise, sized for 0.8 power under the same normal approximation the CI
  already leans on. It stops only when every load says `b-better` in both comparisons
  *and* fits the `--max-pairs` budget (never below `MIN_PAIRS`, so a stopped series
  stays a full `race-audit`/`race-diverge` input); anything else names why it keeps
  running (`load-not-decided`, `power-unmeasurable`, `effect-too-small`) and exits 1,
  and the receipt carries the exact pair count the next iteration should run — on the
  worked 4-load example, 40 runs instead of 128 (69% less benchmark for the same
  verdict the gates would have reached).
- The app has a **Fused pass** screen for `fused-pass report`, `model` and `run`,
  and a **GGUF header** screen for `inspect-gguf` (#17041). Both reports were
  shown in the generic tables. Each view now starts with the findings; the
  fused-pass view then gives the ridge, the shape and the cliffs of each slice
  and says when the longest tau is not the fastest, as the command does.
- `rank-timeline` decomposes a multi-GPU per-rank trace into compute,
  collective, host-stall, and idle totals, then splits every shared
  collective's window into rank-arrival stagger, the link's byte floor, and
  unattributed time, naming the straggler rank. `--svg` exports the timeline
  with the arrival spread banded across all ranks.
- `mas-fault` attributes a multi-agent run's failure to a fault layer
  (Workbook #378). It scores the five evidence channels of a trace against
  the task's own contract — `Y` the final answer, `Y^m` each step's output,
  `K` each handoff's missing-context share `d_e^miss` (a floor of `--miss`,
  0.15 by default, makes an edge a protocol fault), `F` each tool call, and
  `J` the judge flags — with no LLM call. Identical signals merge, a signal
  an earlier missing-context handoff already explains is suppressed as a
  symptom, and the earliest surviving layer names the attribution:
  `P` protocol, `X` agent-protocol compatibility, `A` agent, `U` abstain.
- Air-gapped mode: `COREGLASS_AIR_GAPPED=1` (or true/yes/on) refuses Coreglass's outbound HTTP
  calls before any bytes move. The Hugging Face forensics audit, the range-health and mtp-audit
  remote probes and an export from a remote app URL fail fast with `airgap.AirGapBlocked`, and the
  CLI refuses with a clean message instead of a traceback. A redirect is a request for its target,
  so the guarded fetches route through an opener whose redirects obey the guard too, and that
  opener uses no proxy, because a proxy is an outbound hop. Loopback addresses (127.0.0.0/8, ::1,
  the name localhost) are the machine talking to itself and stay allowed, so the dashboard's own
  state check and a locally served engine keep working.
- `specs/ane-hardware.json`, a fourth pack in the spec pack: the ANE hardware
  address facts per chip pinned exactly (40 invariants) — the engine-node
  unit address each omarchy-ane device-tree overlay creates (incl. the Ultra
  die-1 nodes), the ADT `engine` and `ane` register-window bases from the
  SoC JSON receipts, and the engine base a data-only overlay carries in
  `ane-reg`, and the first `reg` entry base of each overlay node. Every invariant is `prov: documented` with the omarchy-ane
  commit and file it was frozen from. joshuaswarren/omarchy-ane gates its
  `packaging/dt/**` and `data/ane-soc/**` changes on this pack in CI
  (`coreglass check-specs evidence.json --specs …` against the evidence its
  tools/coreglass_hw_claims.py extracts), so an address cannot drift in
  either repo silently. The shipped-pack counts in `tests/test_spec_pack.py`
  grow 24 → 64 and every new invariant has its hold/violation case.
- `memory-pareto` checks an evaluation of agent memory systems (Workbook
  #357). A question that gets credit with an empty memory tests the answer
  model and not the memory: it is left out of the QA, and more of them than
  `--max-leaks` is a finding. The systems are then compared by QA and by
  serialized memory tokens, and a dominated one is a finding. So are a
  question that was not tried with an empty memory and a system without a
  token count. NaN, infinity and numbers past the float range end with
  exit 2.
- `dory2` carries the Dory 2.0 checks: the 128K single-vs-chunked GDP drift
  check (`coreglass/dory2-gdp-drift/v1` — both schedules must cover the same
  token span and agree on max and mean drift within tolerance, or the reported
  drift is a chunking artifact) and the multi-depth prefix-cache salt audit
  (`coreglass/dory2-prefix-salt/v1` — keyed HMAC derivation per depth, with
  cross-depth replay, salt collision and unkeyed salt as findings). Exit 1 on
  findings, like `prefix_cache_probe`.
- `async_rl_balance` profiles a 12-step NVIDIA Async RL schedule
  (@rosinality, arXiv:2612.39594): `C` is the rollout concurrency and `B` the
  batch group count (not compute/bytes); the balance point is the
  train-vs-rollout node ratio `max(train_step, rollout_step)` per step, and
  the staleness is the paper's Eq. 3, `h + C/λ + Q/λ` with λ in **groups per
  step** (one group admitted per pipeline step) so every term is a
  dimensionless step count — wall-clock lag is the labeled
  `wall_clock_estimate`, never mixed into the step count — compared against
  the admitted ceiling unfloored before any rounding
  (`coreglass/async-rl-balance/v1`).
- `dory2` compares the two schedules' per-token drift vectors elementwise,
  not only by scalar max/mean: a reordered (swapped) drift vector has the
  same max and mean and is caught as `gdp-token-drift-mismatch` at the first
  diverging token.
- `dory2` fails closed: an empty salt receipt audits to a finding, the GDP
  drift check requires the 128K context it certifies (smaller receipts are
  `gdp-context-under-run`), and missing receipt keys raise a structured
  validation error (exit 2) instead of a bare KeyError.
- the Workbook #359 transfer from DeeStiz/quench. `coreglass guard slc-rotation`
  gates (or plans) the 8-weight-buffer SLC rotation a repeated-pass weight
  microbenchmark needs to measure cold-DRAM bandwidth instead of SLC-resident
  cache bandwidth; receipts must declare `weight_buffer_rotation` and fail
  closed without one. `guard macos-thermal` and the daily ledger's macOS
  reference now run the pre-rep thermal abort guard — a rep sampled in the
  serious/critical NSProcessInfo state (or whose thermlog tail shows one) is
  aborted and the row is marked contaminated, never recorded as a baseline.
  And metal-xray receipts gain explicit `register spill` / `shader code size`
  rows, whose diff regressions surface as named alarms — spill appearing or
  growing, a PSO maxThreadsPerThreadgroup drop, a threadgroup-SRAM residency
  tier drop, or a code-size cliff — in the CLI JSON and markdown, the
  `--ci-gate` verdict, and the app's diff view.

- `eval` reports the **at-cap rate** of the host's probe steps — the share the
  engine cut at the output token cap (`finish_reason: length`, or `gen_tokens`
  at the requested cap when the step records no finish reason) — and the
  **stop-at-success token cost**, the mean prompt+generated tokens of the runs
  that reached their natural end. servestep carries `finish_reason` and
  `max_tokens` in its result line so the eval receipt can decide per run; runs
  that record neither stay out of the rate, and a probe whose every run hit the
  cap is flagged. The summary prints one `output cap:` line.
- `train-health` separates summarized-thinking **heartbeats** (WB #354) from
  real unclosed `<think>` responses: a text with two or more closed think pairs
  behind a trailing open is a periodic segment refresh the sampler cut, not a
  template failure, and the report shows the unclosed rate both ways.
- The app shows the receipt that `b-sweep --probe K` prints as what it is: the
  number of terms, that no engine ran, and what to fill in before the same form
  checks the file. The page showed it as a plain table with an empty line for
  the engine.
- A form option that takes one target (`ane-energy --host`, `eval --host`, and
  the target of `run`, `live`, `doctor`, `probe` and `ledger add`) offers the
  targets that the app lists. Any other name can be typed.
- On the **MTP head** screen, the card for a llama-server command shows
  `--budget-s` with 30 s filled in, as the card for the published head does.
  With an address in place of a file it had 1 s, which is short for the header
  of a model with a large vocabulary.
- The app has a **KV handoff** screen for `attunekv`, a card for the speed limit
  of one kernel (`roofline --flops --bytes --measured-ms`), and views of
  `roofline --model`, `xray --context-meter` and `attunekv` that open with the
  answer. The page showed them as plain tables, with the tok/s at the end.
- `mtp-audit --url URL` reads a published GGUF file with HTTP Range requests,
  the header and the first bytes of some tensors of the head block, and gives
  the head a fingerprint. With a local file, a head that is not the published one
  is a finding. All requests share one second unless `--budget-s` gives more.
  `--expect` pins a fingerprint, and `--block` names a head block without `nextn`
  tensors.
- `mtp-audit --server-cmd` checks a llama-server command line against the head
  without running it: no `--spec-type draft-mtp` for a file that has a head, and
  `--cpu-moe`, `--n-cpu-moe`, `--n-cpu-ffn` or `-ot` that keep the head's
  tensors on the CPU.
  It reads the overrides in order, since the first that matches a tensor wins,
  and the `LLAMA_ARG_*` variables in front of the command before all options, as
  llama-server does. Each `--spec-type` adds to the ones before it. llama-server
  may stand behind `env`, `sudo`, `numactl` or `docker run -e`; a command of
  another program is refused.
- The app has an **MTP head** screen for `mtp-audit`, with every option and every
  value of a report: the fingerprints, each head tensor against the published
  one, what the server sent, and where the command places each head tensor.
  The export-drop card also exposes `--block` for local files without named head tensors.
- `ane-binary-point` reads a sweep of `ANEBinaryPoint`, the fractional bits of
  the Neural Engine's accumulator, and names the settings that give a matmul its
  exact sum. It finds an engine that ignores the setting, a loss at the setting
  in use, and a K order that changes the sum. The app has it on the **ANE
  accumulator** screen. The limits are modeled from what ane-native documents
  for an M4, and an M1 was measured to agree. It knows that products that
  overflow in both directions give 0, and it compares a whole matmul with
  double precision (`--max-error`). It accepts what an M1 and an M2 Max were
  measured to do: drop some products under two steps, and round a sum in the
  middle of two fp16 numbers away from zero.
- `b-sweep` checks that a matmul gives one row the same number at every batch
  size, and names the summation order over K that gave another one. It refuses
  terms that hide a change of order, and `--probe K` makes terms that cancel.
  In the app it is on the **Receipt checks** screen.
- `ane-energy` reads the energy of the Neural Engine, CPU, GPU and DRAM of a Mac
  from the IOReport counters of macOS, without root, for a window or for a
  command. An engine without a counter is not captured, never 0. `--expect-ane`
  makes work that used no ANE energy a finding. It also reads how much the
  Neural Engine read and wrote, in DRAM and on the fabric. The app has an
  **Energy by engine** screen for it.
- The export button of the app gives a PNG with its SVG beside it, as
  `coreglass export` does. It gave the SVG only. Without Chrome or Chromium it
  still does, and a PNG that fails says why.
- A PNG of `coreglass export` has the shape of its SVG. It had that of one
  frame: a short receipt was white below, and a run was cut after its first
  frame. In the image of a run, PNG or SVG, each frame is in its place again.
- In the app, each card, cell and link has a tooltip, the table of kernels says
  how many it leaves out, and six more options that take a file suggest files:
  `export --after`, `live --replay`, `--record`, `forge-profile CANDIDATE` and
  both files of `parity logprob`.
- The app serves only the exports in its `out` folder.
- The app has a **Token budget** screen for `budget-cdf`. It draws the solve
  curves of both models and shows each sign flip above them, also a flip in the
  token costs, which has no row in the table.
- In the app, an option that takes a command line (`mtp-audit --server-cmd`,
  `abab --a`, `jitter-race --cmd` and four more) has a field of several lines. A
  command pasted with a backslash at the end of each line lost its line breaks,
  and ran with other arguments than in a shell.
- `mtp-audit --server-cmd` reads such a command as a shell does. It could miss an
  option at the start of a line. `--url` takes the address of a file's page on
  Hugging Face, and the form allows 30 s for a real header.
- The app has a **Receipt checks** screen for `attn-grad`, `batch-parity` and
  `requant-audit`, with every option of each. A report starts with its findings
  in words. The tables mark the sweep that holds a score matrix, the gradient
  that differs, the stream with its first difference and where it fell, the
  tensor on a coarse lattice, and the sealed unit that changed. A declared
  requantization is shown and not marked. It replaces the screen "Attention
  gradient and batch parity".
- `attn-grad` reads the peak memory of an attention backward pass at a short and
  a long length and says whether the pass holds a full score matrix, and how many
  at least. It compares the gradient of each batch slice with the gradient of a
  copy of the same values, and names the other slice whose gradient the view
  got. It refuses a sweep too short to tell and a receipt in which no view
  starts past the first element of its buffer.
- `attunekv` works out an AttuneKV handoff (arXiv:2612.37607) on a recorded event
  or a toy cache: which transferred message positions one receiver token says to
  recompute and to keep, how far the eviction moves that token's attention
  output, the bytes kept and the tokens forwarded. It predicts no latency.
  `xray` reads its receipts and events, and the measured handoffs of
  neuralsplice's `tools/attune_hf.py`.
- `batch-parity` compares each stream of a mixed batch with its solo run, token
  by token, and says whether the first difference is where a stream joined or
  left, in a steady batch, or with the stream alone. It refuses a receipt in
  which no stream decoded across a join and a leave.
- `requant-audit` finds quantized codes that were written twice with no record:
  codes on a lattice that fewer bits leave, empty and uneven codes after a
  rescale, and sealed KV pages or tensors whose format, scale or digest changed
  between checkpoints. It reads receipts and the Q8_0 tensors of a GGUF file, and
  `--resident-bytes` compares the weights an engine holds with the file.
- `requant-audit` reads more model files. In GGUF it reads Q4_K, IQ4_XS and
  IQ4_NL tensors as well as Q8_0: it finds Q8_0 codes that came from Q4_K or
  from the IQ4 table, which it names, and Q4_K or IQ4 codes that came from 2 or
  3 bits. In safetensors it reads the bits of each EXL3 trellis from its shape
  and compares them with `quantization_config.json` and `config.json`.
  `--before` compares every tensor with an earlier copy of the file, by type,
  shape and SHA-256, which also shows a rewrite at the same width. `--blocks`
  now counts blocks of 32 codes for every type.
- `msl-lint` finds threadgroup memory that Metal source writes again while other
  threads still read it, and kernels that use more than 16 KiB of it.
- `metal-nax` lists the operand types of every `matmul2d` module, with int8 to int32
  products apart, and the tile shapes. It now also counts runs without a
  cooperative tensor, and notes batches of 8 or less.
- `race-diverge` compares a kernel's isolated gain with the whole decode.
- `stage-repeat` gives the cost of one GPU stage from runs that repeat it.
- `cache-place` judges buffer placement searches and reads L2 eviction policies.
- `xray` reads the op timings of llama.cpp's Vulkan backend (`GGML_VK_PERF_LOGGER=1`):
  GPU time per op, GFLOP/s and GB/s per matmul shape, and the fixed cost of a dispatch.
- `jitter-race` looks for a missing barrier with random thread delays.
- `fused-pass` profiles self-speculative passes that verify and draft at once
  (FuseSpec): the ridge, the cliffs and tau against tok/s for 1 to 8 drafts, 1 to 8
  requests and 1K to 32K of context. It reads or measures sweeps, and gives roofline
  floors for the bundled Apple, NVIDIA, AMD and Intel GPUs.
- `xray --context-meter`, `roofline --model` and `fused-pass model` size GLM-5 to
  GLM-5.4 from their config.json, without the weights (`hf:zai-org/GLM-5.4`). For the
  Loop Transformer GLM-5.4 they count each looped layer once in memory and once a
  cycle in the weights read, and give each KV bank. GLM-5 weight folders use the
  same numbers; their KV cache was taken for plain attention, 12 to 40 times too large.
- `xray` reads the receipt that `roofline --model --emit` writes
  (`coreglass/model-roofline/v1`). It gives the decode and prefill floors,
  computed again from the saved rates.
- `budget-cdf` compares the attempts that two models solve within a token budget, and
  reports when a task subset changes which model leads.
- `hard-strata` compares a compressed model with its original on each stratum of
  benchmarks, and reports a loss on hard reasoning that the overall mean hides,
  scores at chance, and benchmarks left out of the comparison.
- `mtp-audit` finds a multi-token-prediction head that an export dropped, in
  safetensors and GGUF. `--parent` also finds one that was removed together with
  its config entry, and gives the size ratio with MTP left out on both sides.
- `xray --diff` compares compiler counters kernel by kernel for Vulkan, Metal and
  CUDA: registers, spills, scratch, occupancy and estimated cycles.
  `--counter-gate PCT` exits 3 when one got worse.
- `xray` reads Vulkan pipeline statistics as llama.cpp (`GGML_VK_PIPELINE_STATS`)
  and `fossilize-replay --enable-pipeline-stats` print them: registers, spills,
  scratch and cycles per named pipeline, for RADV, Intel, Honeykrisp and NVIDIA.
  A shader whose driver reports no spill counter no longer counts as spill-free.
- `xray` follows omarchy-mlx's EXL3 GEMV (single pass, K-slabs, K-split) and fused
  sandwich RMSNorm in GPU profiles and in their A/B benches. It also gives the GPU time
  of dispatches with fewer workgroups than the GPU has compute units.
- `xray` gives the FLOP/s of prefill matmuls by shape and the memory bandwidth of
  decode matmuls from an omarchy-mlx GPU profile. It also names dispatches without a
  measured time. In recent Honeykrisp profiles that is the first one of every
  submission, which can hide a model's output head and show the GPU as idle.
- `xray --diff` no longer adds up rates in its totals per unit.
- `xray` splits ANE exec time by clock level from omarchy-ane's `ane_timeline`, and
  reads the clock level and CPU boost gauges in `ane_stats`.
- `xray` reads the decode A/B logs of omarchy-mlx (`decode_steady.py`): ms, dispatches
  and submissions per token of each arm. It flags runs that other work slowed, and
  says so when they change which arm wins.
- `tco` prices Apple's Pro, Max and Ultra desktop chips (M1 to M5) from Apple's launch
  prices and published wall power, and receipts state every price they used.
- `xray --diff --device BEFORE --device AFTER` shows tokens per dollar next to
  tok/s, from rates measured on both sides, and says when the faster device
  costs more per token.
- `tco-diff` reads what coreglass writes: the JSON of `tco`, `eval --device` and
  `xray --device`.
- `xray` reads Apple GPU counters from `xctrace`, Xcode and `gpudebug` exports:
  Neural Accelerator (NAX) throughput, register pressure and occupancy. It names
  the unit that limits each kernel and what holds occupancy down, and `--diff`
  shows how that limit moved.
- `train-health` checks a training or eval receipt: goodput and 6ND MFU, documents
  whose loss drops 5% or more beyond their category at one checkpoint, unclosed
  `<think>` tags, and score changes smaller than the reference model's run noise.
- `sharpness` reports the forward KL after +/- Gaussian weight noise. Diagnostic only.
- `agx-stats` lists registers, scratch and spills of every AGX shader in a Mesa
  compiler log, without a GPU, and fails on a spill or a missing shader.
- `comm-trace` shows the latency of exchanges between Macs for payloads up to
  64 KiB and above, per link and rank.
- `bench-receipt` carries the run-to-run spread of every cell into a benchmark
  average and keeps a tampering audit per run. A flagged run waits for a person.
- `gpu-rpc` serves the GPU readings of a capture as read-only JSON-RPC 2.0.
- `xray` prints a terminal view when stdout is a terminal (or with `--term`):
  aligned summary tables and a per-kernel timeline. Pipes and `-o` keep the
  markdown byte for byte. Reports of receipts with start times gain an optional
  `waterfall` list (40 time slices per kernel), checked by `--validate`.
- `xray --context-meter MODEL [--context N] [--memory-gb GIB]`: weights plus KV
  cache against memory, and the largest context that fits.
- The app has a form for every command and option (**Tools**, `/`), screens for shader
  counters, attention gradients and batch parity, and cost, and a list of the receipt
  types. A test fails when the CLI has something that the app lacks.
- `doctor` on macOS names the chip, sees the ANE that macOS drives, and looks
  for MoltenVK in the Homebrew and SDK folders. Missing `ioreg` or `sysctl`
  reads as absent.
- The `xray` terminal view names each receipt's device and GPU core count, also
  as an optional `devices` list in the report.
- `spc` charts a series of repeat runs against limits measured from its own
  noise, and flags unstable series.
- `abab` runs two commands alternately on the same load and reports whether the
  difference is larger than the noise and the machine's drift.
- `race-audit` checks that a win from `abab` holds across four or more loads.
- The app writes a result to a file, as `> FILE` does in a shell. 40 of the 93
  commands print their receipt and have no option that writes it, and others
  read those receipts: `tco-diff` the JSON of `tco`, `xray` that of `guard iso`
  and `guard quant-manifest`. The form of every command now has **Save output**,
  and **Save errors** when the command wrote any. A relative name is in the
  folder of the commands, and the forms offer the file to the next command.
- The app has **JSON** (`j`) and **Markdown** (`d`) next to **export**. They
  write the open X-Ray receipt as `xray --json` and `xray` print it, the open
  diff as `xray --diff` and `--compare` print it, and open `compare.json` and
  `compare.md` of a comparison and `summary.json` and `summary.md` of a capture
  with frames. A gate that the page judged is in the JSON, and under the
  Markdown table in the sentence of the CLI.
- The app's X-Ray diff has a box for the rows of each list, as `--top` of
  `xray --diff`. Its exported image has that many rows too.
- The app says how a command ended when it did not end well. A command that a
  signal ended has the name of the signal and the exit code that a shell shows
  (`SIGSEGV`, 139), and a crash in native code is told from a kill. A Python
  traceback is named as a failure of Coreglass, with its last line.

### Changed

- `coreglass/xray.py` split its per-vendor analyzers into focused modules
  (`xray_common`, `xray_mlx`, `xray_ane`, `xray_cuda`, `xray_metal`,
  `xray_vulkan`, `xray_cpu`, `xray_reports`), leaving the parse/ingest/diff
  pipeline in `xray.py` (under 2,000 lines). Every analyzer name is re-exported
  from `coreglass.xray`, so existing callers are unchanged.
- `coreglass/xray.py` is now only the entry point and the report cache (under
  400 lines). Receipt sniffing and parsing moved to `xray_parse`, report
  building to `xray_build`, `--diff` and its gates to `xray_diff`, and markdown
  to `xray_render`. The moved functions are unchanged and still re-exported.

### Fixed

- `coreglass xray` refuses a SPIR-V module that has no `OpMemoryModel`, or in which a compute entry point
  reaches a function without a body (G12). It counted the barrier sites of such a function as 0 and ended
  with 0; now it ends with 2, the same in the app as in a shell. Inside a `vulkan-compile-stats/1` receipt
  such a module is flagged and has no counts, and the timings of the receipt are still reported.
- `xray` receipt ingest ends with 1 when the receipts judge to no row (an empty
  or otherwise unjudgeable receipt), before writing any report, ending with the
  same verdict as the app ingest endpoint, which refuses such a receipt; a mix
  stays accepted while at least one receipt judges to a row. Everything-skipped
  still ends with 2 on both the shell and the app's tools runner.

- The `kl` check of `coreglass gate` counts probability that moves between the
  reference's top-k tokens and the others. It compared the two sides inside the
  top-k only, each scaled to 1, so a kernel that put nearly everything on a
  token outside the reference's top 20 passed with a KL of 0. A NaN logit now
  fails the check in any row and at any token. It failed only in the first row,
  and only inside the top-k. A case where nothing moves has the same KL as before.
- A power or temperature sensor that refuses a read is left out of the sample.
  The sampler wrote 0 W or 0 °C, which pulled down the phase power, the energy
  per token and the idle power that `ledger` checks before it counts a rep.
  amdgpu refuses these reads while the card is suspended. Captures recorded
  before this keep their zeros.
- The degeneration gate of an `llmprobe` receipt judges each arm on its own text
  and names the arm in its flag. The completions of both arms were pooled and the
  empty ones dropped, so a candidate that wrote nothing got `degeneration_ok`
  from the baseline's text, beside a verdict that it was faster.
- `xray --diff --counter-gate` judges every compute encoder of an Xcode counter
  CSV. The report kept the rows of the first 12 only, so a regression in encoder
  13 exited 0, and an encoder added at the front pushed the 12th out. Import a
  capture with more than 12 encoders again if you saved its report before this.
- The Tools search and forms show alternate CLI flag spellings. Repeatable
  choices keep their entered order and duplicates, including when a run is
  reopened. The eval form shows the at-cap percentage with its classified-run
  denominator and the stop-at-success cost in tokens.
- X-Ray validates its own AttuneKV, handoff, MoE, Coda and KV checkpoint reports
  without treating GPU identifiers as numeric counters. An edited report that
  cannot render now shows a diagnostic instead of leaving a different report on screen.
- `hard-strata` called a stratum that keeps exactly its floor "BELOW FLOOR", with
  exit 1: hard scores of 20.1 and 22.9 against 33.4 and 5.3 keep 90%, and under a
  floor of 90% the line read `keeps  90.0%  BELOW FLOOR`. A stratum with the same
  mean in both arms (10.1 and 16.6 against 12.7 and 14.0) was `reversed`, "trails
  it by 0.0". The means were summed in binary floating point, where 20.1 + 22.9 is
  42.99999999999999. They are worked out on the scores as they are written now.
- `ane-energy` uses the finest-resolution reading when IOReport lists a summary
  channel in two units, instead of adding both to the engine's energy.
- `ane-binary-point` checks repeatability within every K order, even when an
  overflow could legitimately make different orders produce different sums.
- `attn-grad` uses exact length ratios to classify peak-memory growth and
  rejects non-finite gradient differences even if the tolerance scale overflows.
- `mtp-audit` refuses incomplete Range responses and inconsistent remote file
  metadata across reads. Its server lint also explains CPU-only drafting when
  no tensor override is involved.
- `requant-audit` reads per-tensor EXL3 labels embedded in `config.json` and
  checks the mean against the applicable rate even if no main-model rate is given.
- A replaced live or replay session can no longer put the app back in idle or
  post its failure to the new session.
- The **Receipt types** screen of the app named `guard recompiles --json`,
  `guard ptx --json`, `guard iso --json` and `guard quant-manifest --json` as what
  makes four receipts. `--json` prints the verdict of a guard, and X-Ray refuses
  that as "unrecognized receipt format". The screen now names `--emit` for the
  first two. For the other two, and for `hawkeye check`, it names the file that
  the command checks, with its `schema`.
- X-Ray in the app takes in a receipt that has a caveat and no row of numbers,
  such as a `cuobjdump -res-usage` listing with local memory. `coreglass xray`
  reports on such a file. The app refused it as "not a parseable xray receipt",
  and the page said "No measurement was read" next to the caveat.
- A saved xray report that was cut or edited ended `xray --diff`,
  `export --view xray`, `export --view diff` and the same views of the app with
  a traceback, or with "the app failed". They now give the reason, and the first
  error that `xray --validate` finds in the file. `xray --validate` itself ended
  with a traceback when a section of the report was no list. It names the
  section, and it checks the fields that `--diff` and the tables read: `counter`
  and `scope` of an attribution row, `tool_kind` and `ident` of a kernel, the
  tool of a timeline or compile row, and the keys of a timeline row.
- The app gives the reason when the system refuses a file, as the CLI does. A
  path that is too long was "the app failed: OSError". That happens when the
  text of a receipt is pasted where its path belongs.
- `parity logprob --tol-nats nan` passed every pair of files, since no delta is
  above NaN. `--tol-nats` takes a finite number of 0 or more, as that of
  `batch-parity` does.
- `abba-stats --advantage nan` ended with 0, called the win real and printed
  `NaN`, which is no JSON. A gap or a sigma that is not finite is refused.
- `xray --context-meter --memory-gb` ended with a traceback for a size below one
  byte, or above what a float holds. That is exit 1, which a gate reads as "it
  does not fit". It is exit 2 with the reason now.
- `xray --attest` and `xray --attest-verify` ended with a traceback for a
  profile whose kernel is no object, and for an attestation whose kernel name is
  no text. The first is refused with the reason, and the second fails the check.
- `guard quant-manifest` took the `schema` of a flat `name: dtype` manifest for a
  tensor. A manifest with its schema and no tensor passed, and `xray` counted one
  tensor too many.
- `mtp-audit --server-cmd` gave "invalid literal for int()" as the reason for
  `--n-cpu-moe ²`. It says that the value is not a whole number.
- `build --anonymize` left a host name in the frames when it has a letter outside
  ASCII or a quote, or stood there in other upper or lower case, and ended in a
  `KeyError` for a host called `gpu` or `lab`. `compare --anonymize` left it in
  step labels, in the path of a model and in the file name of the capture. Look
  at files that you posted before.
- `xray --audit-range` says how many tensors it did not read, or only in part.
  `--range-max-mib` is spent on the whole file, and what came after that was left
  out without a word. The help called it a limit for each tensor.
- `xray --audit-gguf`, `--weight-axes`, `--superblock-lint` and `requant-audit`
  read every part of a split GGUF. They judged the part that was named, so
  `--audit-gguf` said "OK" for a model with findings in another part, and
  ranked split models by the bits of one part. `requant-audit --resident-bytes`
  compared the engine with the bytes of one part.
- `mtp-audit --server-cmd` knows `-dev none`, `--device none` and
  `LLAMA_ARG_DEVICE=none`. Nothing is on a GPU then, so `--cpu-moe` is no finding.
- `inspect-gguf` read most `general.file_type` numbers from 9 up wrongly, so real
  Q5_K_M and Q6_K files failed as mislabeled. It also failed Q4_K expert stacks,
  and did not know the NVFP4 tensor type.
- `roofline --model` counts the KV cache of a GGUF file without `key_length`, knows
  the TQ1_0, TQ2_0 and NVFP4 tensor types, and refuses corrupt metadata cleanly.
- `guard dequant-roofline` and `guard lora-fusion-break` passed or crashed on a
  malformed trace. They now report it, and byte counts or timers that cannot be.
- `eval` names each malformed or unusable headroom row instead of stopping or
  leaving it out.
- `xray` and `eval` end with 2 and the reason when nothing that they were given
  could be judged, such as a receipt that was never written. They ended with 0,
  so a gate passed. One file that is read is still enough for 0.
- `hawkeye check` printed FAIL and ended with 0, and so did `hawkeye validate`
  and `hawkeye list` with a problem. That is exit 1 now. A cell that does not
  exist, or a file that is no hawkeye-check receipt, is exit 2 with the reason.
  The reason was cut to its first letter.
- `kvqsa-probe` and `msl-lint` called a file fine that has nothing they check.
  That is exit 2.
- `build --anonymize` ended with a traceback for a host named `mac`, `gpu` or
  `cpu`, since it also cut the name out of the names of fields.
- `live`, also in the app, says at once that a host is down. It waited 30 s and
  printed a traceback.
- A guard says "clean" only when it checked something. `ptx`, `sycl-prof`,
  `cuda-barrier` and `nan` said it for folders without a source file, and
  `dflash-copy`, `moe-war`, `vulkan-ts` and `macos-thermal` for a receipt without
  the fields that they check. That is exit 2 with the reason now, and so is JSON
  of another shape, which was a traceback with exit 1 in six guards.
- An output file that cannot be written, and JSON that is nested too deep to read,
  are exit 2 with a message, not a traceback with exit 1.
- `parity logprob --json` printed `NaN` and `Infinity` for a logprob that is not
  finite, which is not JSON. It prints `null`, and a finding names the step.
- `mtp-audit` gives a reason and exit 2, not a traceback with exit 1, for a GGUF
  layer count that is no whole number, an index that names no files, an address
  that is none and a server that does not speak HTTP. `--block` goes with a
  safetensors `--parent`.
- `gate --null-calibration`, `forge-profile` and `spc` do the same for odd values.
  `fused-pass` refuses more than 65536 drafts in one pass: one mistyped `m` filled
  the memory. The `--json` of `abab`, `race-audit`, `spc` and `forge-profile` has no
  `NaN` or `Infinity`, and `gate` and `train-health` end alike as text and as JSON.
- The KV cache of a GGUF model follows what each layer keeps, by the rules of
  llama.cpp. `roofline --model`, `fused-pass model` and `xray --context-meter`
  counted every token of every layer. Layers with a sliding window (Gemma 2 to
  4, gpt-oss, Llama 4 and others) keep the window only, layers that read the
  cache of another one have none, and values can be narrower than keys. At
  131,072 tokens, Gemma 4 26B has 2.9 GB and not 56.4. A window that is not
  known is named in the assumptions.
- Recurrent layers count as such in every hybrid GGUF, with the size of their
  state: Qwen3-Next, Granite 4, Falcon-H1, LFM2 and Mamba. A file without a head
  size has a KV cache too. Phi-4-mini had none.
- A model without an output matrix reads its token embedding as one for each
  token. The decode ceiling left that out. MTP layers do not count as read.
- `inspect-quant` reads every part of a split GGUF. `agx-stats` gives no two
  shaders of a log the same name.
- The image of a receipt or a diff, from `export` and from the app, says how many
  rows it leaves out. A receipt of 72 rows gave an image of 15 that looked
  complete. `--top` counts for the new and the removed rows of a diff too, which
  stopped at 6.
- `xray --attest-verify --json` prints JSON. It printed the text.
- `build` and `export --view run` say why they cannot read a file. They ended with
  a traceback on one that is no bundle and no capture.
- The receipt checks end the same as text and with `--json`, which the app ticks.
  `b-sweep` refused to print its finding as JSON when two outputs were too far
  apart, and so did `ane-binary-point` for a reference that fp16 rounds by almost
  nothing. `ane-energy` refuses a window that is too short to give a power.
- JSON that is nested too deep to read is exit 2 with a message. It was a
  traceback with exit 1, which a gate reads as a finding. The same holds for a
  number of samples in `hard-strata` that is too large.
- `hard-strata`, `mtp-audit`, `budget-cdf` and the other commands with `--emit`
  that share their code refuse to print `Infinity` or `NaN`, which is not JSON.
- The contamination audit raises a `ValueError` for more records than its
  limit of 100,000. It audited the first ones, and a clean result said nothing
  about the rest.
- A receipt, a diff, a capture or a Hawkeye cell that was opened after a long
  form was scrolled down could be an empty page in the app. Each view opens at
  its top now.
- Ctrl+Enter, or Cmd+Enter, runs the form that you type in. Enter alone runs
  nothing in a field of several lines, nor in a file field in WebKit. When the
  result is out of sight, the app brings it into view.
- With Python 3.11, the forms of `xray`, `race-audit`, `eval` and `hosts` marked
  a list as needed that may be empty.
- The path box of a Hawkeye cell takes a path that starts with `~/`.
- The buttons at the top and the start page fit into a narrow window.
- The X-Ray views of the app show all that the command prints. The table of a
  diff has the unit, the change of the share, the provenance and the note of
  each value, the headroom table has the factor and the headroom in percent,
  and a report from the Tools form names the tools and which one wrote each
  compile row.
- The Tools form and the X-Ray path box take a path that starts with `~/`, as a
  shell does. The app looked for a folder named `~`.
- `--term` of `xray` works in the app. The box for `--json`, which is ticked
  from the start, hid its output.
- A run that is opened again from the list has what was typed into its form. The
  form was empty.
- `roofline --model`, `fused-pass model` and `xray --context-meter` read every
  part of a GGUF file that `gguf-split` wrote in parts. They counted the part
  that was named, so the limit was too high and a model that does not fit could
  "fit". A missing part is an error.
- `roofline --model` sums the KV heads over the layers when a GGUF file gives
  each layer its own number. It took the largest one for every layer, so a real
  run could pass the "ceiling". It says when it counts no KV cache, and when
  the context is longer than the model file names. The text has every assumption
  that the receipt has, and `xray` repeats what a receipt leaves out.
- `roofline --model` gives an error for a broken safetensors file, not a
  traceback, and names the GGUF file in a folder that has one. `--list` with
  `--model`, and `--context` without it, are refused. They did nothing.
- `tco --tok-s` refuses `nan` and `inf`, which gave a receipt that is no JSON.
  `tco-diff` takes a rate, price or power below zero as not captured. -5 to -10
  tok/s was "improved". It shows a change of -0.01% as that and not as -0.0%,
  and a `|` in a device name no longer breaks the table.
- `xray --diff` of two shader logs pairs a shader whose instruction count
  changed, when its name is there once on each side. It was listed as one new
  and one removed shader. `agx-stats` keeps the name that a log gives a shader,
  and refuses `--expect` below 1.
- `inspect-gguf FILE` says how much it read and that it found nothing. It
  printed only the canary. For one part of a split file it says so.
- An EXL3 K-slab bench with the switch off or misspelled says that. It said that
  no shape was large enough.
- 59 options had no help text, in `--help` and under their control in the
  Tools view of the app: the `--json` of 28 guards and of `phases`, `cgroup`
  and `parity logprob`, and 28 options and arguments of `app`, `build`,
  `compare`, `export`, `ingest-lab`, `live`, `run`, `tco`, `tco-diff`,
  `fused-pass run`, `ledger mark`, `hawkeye show`, `hawkeye check` and
  `gpu-rpc`. Each has one now. `hawkeye show` and `hawkeye check` list the
  chips and the strategies, which `hawkeye list` cuts to 12 letters.
- The **Receipt types** list of the app left out the mil-hwxc compile log,
  which `xray` reads as the type `compile`. The list said those lines belong
  to `compile-stats`, which is the Vulkan pipeline statistics only. Both
  entries are right now. The test that compares the list with `xray` did not
  see a type that is set by assignment; it does now, and such a log is among
  the receipts that the app tests open.
- `probe` had an empty line in the menu of the app. It is another name of
  `doctor`, and the menu says so.
- Each button and input of the app outside the Tools forms has a tooltip. It
  names the CLI command that does the same, where there is one.
- An exported image was no image when a receipt held a character that XML
  forbids, such as the color escape of a terminal in a span name or a NUL: a
  browser showed a parse error. This was so for `coreglass export`, the export
  of the app and every frame. The character is shown as `�`.
- `export --view xray --top N` did nothing and always drew 15 rows. It draws
  N. `export --top` refuses 0 and negative numbers, as `xray --top` does.
- The title of an exported receipt or diff, and the note about a file that
  could not be read, showed the absolute path of the file. From the app that
  was the data folder in the home of the user, in an image made to be shared.
  An absolute path is shown by its file name, and two files of one name by
  folder and name. A relative path stays as it was typed.
- The view of a Hawkeye chip no longer has the button `← all chips`. It
  opened the view that it was on.
- **Stop** in the Tools view of the app is now the Ctrl-C of a terminal. Before,
  it ended the command with SIGTERM, so the command did none of the work that it
  does after Ctrl-C: `live` did not print what it recorded, and `ledger run`
  did not run `quiet_clear`, so the Mac that it reserved stayed reserved. A
  command that is still running after 150 s is killed. The button reads
  **Kill** while the command finishes, and ends it at once. When the app closes,
  each running command gets 10 s.
- The app's sidebar lists and the Hawkeye matrix can be used from the keyboard.
  Every target, capture, receipt, screen, chip and matrix cell that a click
  opens is now reachable with Tab and opens with Enter or Space, and shows the
  focus outline. The single-letter shortcuts still work.
- A sidebar list that fails to refresh says the reason where the list is,
  instead of showing stale contents as if they were fresh. Building shareable
  frames no longer leaves "rendering frames…" on screen when the build fails;
  it returns to the capture.
- `budget-cdf` no longer reports a sign flip for two equal token costs that
  differ only by float rounding, such as the means of 0.1 and 0.7 and of 0.4
  and 0.4.
- `budget-cdf` exits 2 with a message, not 1 with a traceback, for a subset
  member that is not a name, and for a number too large for a float. The
  second fix also covers `stage-repeat` and the other commands that share the
  number check. Exit 1 means a finding.
- The app's X-Ray diff has the counter gate of `xray --diff --counter-gate`,
  next to its ci-gate, and a table of the kernel counters that moved. A shader
  whose registers grew from 49 to 71 is a removed row and a new one, which the
  ci-gate leaves out: the app said "gate clear" for a diff the CLI fails with
  exit 3. `coreglass export --view diff` takes `--counter-gate` too. The CLI,
  the app and the exported image give the reason in the same sentence.
- The export of an X-Ray diff in the app has the gates of the diff. It read them
  from boxes that the diff had taken the place of, so the image of a failed gate
  did not say so.
- The app lists the commands that it ran, above the Tools search, with their
  state. Before, a command whose form was closed could not be stopped and its
  result could not be read, also when the app said "4 commands are running.
  Stop one first".
- The app says why something is missing. A `hosts.toml` that is not TOML, a
  damaged capture and a capture without samples closed the connection with no
  answer: the targets stayed at "checking targets…" and the list of captures
  was empty. `coreglass hosts` and `coreglass phases` give the same reason and
  no traceback.
- The app takes in ANE packages and dispatch plans, which `xray` reads and the
  ingest box refused.
- In the app, BEFORE and AFTER are set on the receipt that is open, also after
  a refresh has moved it in the list. The button took its old place in the list.
- In the app, a failed build of frames gives its reason and does not stay at
  "rendering frames…". `b` and `c` open the picked capture from any screen, `e`
  no longer exports a capture from a screen that has no image, and `k` opens
  the Hawkeye matrix, as the key card says.
- The app shows "app not running" when its server is gone, `none` for an empty
  list such as the findings of a guard that passed, and a sentence for a
  receipt or a diff without rows.
- `xray` flags a `memory_probe` that is text, a number or a list instead of
  crashing the whole parse with an `AttributeError`; its rows are simply
  absent.
- `xray` skipped every `ane_timeline` dump of current omarchy-ane drivers as an
  unrecognized receipt, because they print one more column. Columns a driver
  appends later no longer hide the ring.
- `xray` no longer stops with a division by zero on a ring whose jobs took no time.
- `xray` showed nothing for a real cuda-xray wall receipt, because it looked for field
  names that cuda-xray does not write.
- `xray` shows the DRAM roofline gap of each kernel in a cuda-xray profile and the SSD
  read bandwidth of a metal-xray stream report. It left both out.
- `xray` reads the H18G ANEP packages of mil-hwx-compiler.
- `xray` showed a missing time or register count in CUDA and Metal receipts as a
  measured 0. It is now listed as unknown, and so are NaN and infinite values.
- `xray` skipped a whole llama.cpp perf log when one matmul in it took 0 us.
- `xray --diff` no longer subtracts values of different units. A kernel that went
  from 140 registers to 50 spills showed a change of -90 spills.
- `roofline --model` stopped with a traceback on a calibration file that holds
  no JSON object. It is refused now.
- `roofline --model` left attention over the context out of the decode FLOP of a
  model without KV banks, and the recurrent states of a hybrid out of the decode
  bytes. `fused-pass model` counted both. One decode row now costs the same in
  both: a hybrid reads two times its state size more for each token.
- `roofline --model` and `fused-pass model` gave floors for more context than the
  model takes. They refuse it now (1,048,576 tokens for GLM-5.4).
- A GLM `config.json` with a malformed field stopped with a traceback, and one
  that names 10 million layers or loop cycles ran for minutes. Each is refused
  now: text for `quantization_config` or `max_position_embeddings`, a number for
  `indexer_types`, more experts for a token than there are.
- `xray` counted Metal 4 GPU time twice. A `gpu.pass` encloses its dispatches,
  so it showed up as the top bottleneck and cut every kernel's share. Only the
  pass time outside dispatches counts now, in metal-xray timelines and in its
  Perfetto exports. `gpu.wait*` and `gpu.idle` no longer count as GPU busy.
- `xray` on a metal-xray stream report names each variant of a Metal 4 kernel by
  its function constants when the kernel appears more than once.
- In the app, an X-Ray report closed by itself within a second, and a diff left out the
  kernel counters and the values of new and removed rows. The name of a capture could
  run as code when its report was opened. A target that is offline no longer starts a
  live view, and a receipt that is gone gives a message.
- `xray --context-meter` on macOS used total RAM as the limit unless
  `iogpu.wired_limit_mb` was set, so a model could be reported to fit when the
  GPU could not hold it. It now uses Metal's recommendedMaxWorkingSetSize
  (107.5 of 128 GiB on an M1 Ultra).
- `xray --context-meter` and `roofline --model` counted a KV cache for the
  recurrent layers of Gated DeltaNet hybrids too, 4 times the real size for
  Qwen3-Next, and found none in configs that nest the language model (Qwen3.5,
  Qwen3.8). Only attention layers count now.
- `xray` three counter/provenance defects the new schema validator found in the
  target parsers. A `cuobjdump --dump-sass`-only receipt no longer emits a
  fabricated `0 registers` row (the register count is now an evidence unknown,
  since a dump-sass section carries none); the SASS counters stay readable on
  that receipt by hanging on its instruction row. An `omarchy-mlx` GPU profile
  whose host-cost sums exceed the profiled host window (a 5 ms begin inside a
  4 ms window) no longer publishes a 1250% share — the share is dropped and the
  timestamps are flagged. And `cuda-xray analyze` now counts SASS local-memory
  ops when the ptxas spill block is unavailable: those receipts report null
  spills with 90 real local loads/stores, and reading only the null keys lost
  the spill entirely.

- `xray` printed a bandwidth that was no number as a measured one: `True GB/s`,
  `nan GB/s` or `-3 GB/s` for the stream read of a cpu-xray receipt, and
  `0 GB/s` or a negative rate, crossover and split for a `coreglass/bw/1`
  probe. Such a value is now named in a flag and not reported. A `bw` receipt
  with text in one field is no longer skipped as a whole.
- `xray --vulkan-stats` two edge cases from the #98 review. The validation
  message quote cap is now per severity: >=10 early WARNINGs can no longer
  crowd out a later ERROR, and `audit()` cross-checks `counts.error` so an
  unquoted error still produces a `validation-error` finding. And
  `Waves:`/`Waves per CU:`/`Max Waves:` rows now reach `waves_per_cu`
  instead of being stolen by the Wave32/Wave64 mode test that ran first
  (exact-key match, plural keys fall through to the stat map).

- `xray --audit-gguf` knows NVFP4, Q1_0, Q2_0, F8_E4M3 and PTQ1_0. It gave a file of
  NVFP4 weights 0.0 bits per weight and left those tensors out of the average of a
  mixed file. A type it does not know is now a warning, and such a file is not
  ranked against others. `requant-audit --resident-bytes` accepts these types too.
- `xray` reads shader-db lines with a name in front, such as `-- lse_base: CS shader:`
  or `shaderdb nt k4s8 CS shader:`, and names the shader by it. It skipped such a log
  as an unrecognized receipt.
- `degeneration_gate` fails closed when no completion is long enough to
  check. An llmprobe arm that emits only short or empty output no longer
  records `degeneration_ok`; the gate flags the receipt instead of passing
  it unchecked.
- A request to the app that failed inside the app got no answer. The page
  waited, or kept its last state, and the reason was nowhere. It happened for
  a receipt of bytes that are no text, a saved report without rows, a capture
  without samples or one that is gone, a command log that was removed, and a
  form with a number where a text belongs. Every request now has an answer:
  the reason on the page, and the place in the output of the app. A `KeyError`
  from the code is no longer reported as "missing value".
- A probe, live view or replay that failed showed its reason for six seconds,
  and not at all when it failed the same way twice. The reason and the log of
  the session now stay on the page until the next session starts or until they
  are dismissed. The traceback of a crash is in the output of the app.
- A replay of a capture that is gone says so. It waited 30 s and then said that
  the sampler sent no meta line.
- A comparison of runs from the app named each run by its hour and minute. Two
  runs of one minute, or of two targets at one time, had the same name, and a
  capture without a time in its name was `:Z run`. Each run now has a name of
  its own. An anonymized frame gets no name of a target or of a file.
- When the app closed, one command whose log was gone kept it from stopping
  the others.
- `xray --diff` and `export --view xray` on a file of bytes that are no text
  ended with a traceback, where `xray` on the same file names it as skipped.
  A saved report without its attribution rows ended `xray --diff` with a
  `KeyError`. Both now give the reason.
- The app screen for `roofline --model` and `xray --context-meter` is named
  **Speed and memory of a model**. It was named after GLM-5.4, but it takes any
  GGUF file or safetensors directory.
- The forms of `live` and `run` in the app failed with "Address already in use"
  unless you typed a `--port`: the default is the port of the app. They now get a
  free one. The form of `export --view live` asked port 8777 also when the app
  was at another one.
- The app keeps both receipts when you ingest two with one file name, such as
  `before/shader.log` and `after/shader.log`. The second one replaced the first,
  so they could not be compared. It is now `shader-2.log`.
- A file that a command cannot read gives a reason and no Python traceback:
  `phases` and `compare` on a missing file or on one that is no capture,
  `eval --stream`, `xray --diff` and `xray --attest-verify`, and nine guards. The
  guards and `eval` exit 2, as for other bad input. A traceback exits 1, which
  for a guard means findings.
- A guard that reads one file exits 2 when the JSON in it is a bare number, text,
  `true`, `false` or `null`. `dequant-roofline`, `lora-fusion-break` and
  `anec-quant` passed such a file as clean.
- `xray --audit-weights` without `--json` ended with a traceback for a model whose
  embedding rows are all zero.
- `export --view live` says that no app answers, and names `--app`.
- `eval --stream` ended with a traceback, which exits 1 and so reads as a finding,
  when a step receipt held a `token_unix` or a `mem_gb` that is not a list, or a
  `mem_gb` sample that is not a `[unix_s, value]` pair. Those are exit 2 with the
  reason now. A receipt whose stamps ask for more than 100,000 buckets — two
  stamps a Hubble time apart, or a tiny `--bucket-s` — is refused the same way;
  before, the process grew to tens of gigabytes instead of answering.

### Added

- `coreglass xray --validate REPORT.json` (`coreglass/xray_schema.py`,
  `coreglass/xray-schema/v1`) checks a saved report or a single receipt against
  the documented record contract: required sections, types, the `prov` and
  unit-share domains, `src` membership in `sources`, `evidence.inferences`
  matching the report's own `prov: modeled` rows, and busy time against its own
  window. Findings carry a JSON path and a severity; errors exit 1, warnings do
  not. Standard library only, no `jsonschema` dependency.

- The three xray target parsers now read the counters their producers actually
  emit. `cuda-xray analyze`: the SASS instruction census (load/store widths,
  async/TMA/PDL/atomics/SHFL, tensor-op and FP8 classes) summed per kernel name
  with a narrow-global-load share, the occupancy cliff as modeled headroom, and
  `unavailable_fields` as evidence unknowns. `metal-xray analyze`: loop/CFG
  shape, per-loop access classification, per-iteration byte volumes, barriers
  and atomics by space, the FP32/FP16/int/transcendental mix with shares, bank
  conflict padding suggestions, compile provenance and unspecialized
  `[[function_constant]]` flags, and a sub-float4 load-width caveat.
  `cpu-xray`: host topology and cache sizes, PMU availability, the
  pointer-chase latency ladder behind the MLP figure, live `live_*` exec
  counters, and the provenance of `static_discovery` — a `static_scan` receipt
  now ranks as `modeled` with no measured share and never claims an Amdahl
  ceiling the producer did not compute. `tests/test_xray_counters.py` pins each
  against producer-shaped fixtures in `tests/fixtures/xray-counters/`.

- `guard bench-card` now enforces per-`group_id` prefix-cache hit-rate
  attribution (ArtRL Fig B.1 group-salted caching). A bare
  `prefix_cache_hit_rate` scalar or a `prefix_cache` object without
  `groups` fails — a flat aggregate can hide a per-group re-prefill storm
  after a hot weight/LoRA reload. Per-group entries take `hit_rate` or
  `hits`+`lookups`, and a quoted aggregate must match the
  lookups-weighted rollup.

- `guard gdn-split --preset qwen-528` pins a case to the Qwen GDN launch
  contract — `block_size=528` on every arm plus exactly one
  `num_splits=1` reference arm — before running the split-invariance
  comparison. `--ulp N` relaxes the bitwise check to an N-ULP bound on
  both the plain and preset paths.

- `coreglass xray --weight-axes PATH` splits a model's weight bytes across
  the three architectural axes — trunk, MTP, and Engram/auxiliary —
  (Workbook #209) so merged heads and auxiliary modules can be priced
  separately from the trunk they were grafted onto. Works on safetensors
  directories and GGUF files; MTP and Engram/adapter/vision/LoRA-name
  tensors are bucketed by name convention, anything else falls to trunk.
  Schema `coreglass/weight-axes/v1`.

- `coreglass xray --superblock-lint FILE.gguf` is a data-level quality
  lint for IQ3_XXS/IQ4_XS weights (Workbook #209): it walks each block's
  f16 super-scale `d` (first field in both GGML layouts) and flags
  zero/negative/non-finite values — a zero `d` decodes the whole block to
  all-zero weights — plus all-zero IQ4_XS sub-block scale groups. Reads
  real tensor payload using the `offset`/`data_start` fields now emitted
  by the GGUF header parse. Schema `coreglass/superblock-lint/v1`; exit 1
  on findings.

- `coreglass xray --audit-kernels DIR` is a dead-kernel / unwired-module
  linker audit (Workbook #210): it counts kernel entry points — CUDA
  `__global__`, Metal `kernel`, OpenCL `__kernel`, GLSL `void main`, and
  SPIR-V `OpEntryPoint` names — against dispatch call sites in the same
  tree and flags kernels with zero call sites plus compilation units where
  every entry point is dead (linked but never dispatched). Schema
  `coreglass/kernel-link/v1`; exit 1 on findings.

- `coreglass xray --residual-census PATH` is a residual-writer census
  (Workbook #210): per layer index it classifies writer tensors as
  attention / MLP / MoE / auxiliary from safetensors or GGUF names and
  reports the layer coverage matrix — layers missing a class, and aux
  writers (heads, norms, embeddings) that live outside the layer loop.
  Schema `coreglass/residual-census/v1`.

- `coreglass xray --metal-air-cert FILE [...]` certifies Apple Metal AIR
  (Workbook #206, ported with attribution from SelfHostedSI/ZeroULP
  `air_cert.py`, Apache-2.0): `.metal` sources compile on the host via
  `xcrun -sdk macosx metal -std=metal4.0 -fno-fast-math
  -ffp-contract=off -S -emit-llvm`, `.ll`/`.air` files check directly —
  fast-math flags on FP instructions, `air.fast_*` and `llvm.fmuladd.*`
  intrinsics, fast-math function attributes, `air.compile.fast_math_*`
  options, and NAX `matmul2d` `relaxed_precision` in all three encodings
  (descriptor constant, Itanium mangling, tensorops call arg). Schema
  `coreglass/metal-air-cert/v1`; exit 1 on findings, 2 without a toolchain.

- `coreglass xray --stream-float-audit PATH [--include-configs]` is a
  streaming integer-only BF16/F16 bit audit of safetensors (Workbook #206,
  ported with attribution from SelfHostedSI/ModelReceipt `float_audit.c`
  and `modelreceipt.c`, Apache-2.0): per-tensor
  zero/subnormal/normal/high-scale/inf/nan class counts computed from raw
  bits (immune to FZ/rounding/fast-math), the sparse-subnormal row-cluster
  flag on 2-D tensors (`sub>=1, no normal/inf/nan, nonzero*100 < cols`),
  `gate_proj`<->`down_proj` pairing, per-tensor sha256 and the `mr-leaf-v1`
  model-wide Merkle root. `--include-configs` hashes the standard
  companion files, flags weight-capable files next to the shards, and
  folds `mr-config-v1` leaves into `bundle_merkle_root_sha256`. Schema
  `coreglass/stream-float-audit/v1`; exit 1 on findings.

- `coreglass xray --vulkan-stats FILE [...]` parses Mesa
  `RADV_DEBUG=shaderstats` and `VK_LAYER_KHRONOS_validation` text captures
  (Workbook #202). Per shader it extracts VGPRs, SGPRs, LDS bytes, spilled
  registers, scratch bytes and the Wave32/Wave64 mode; findings flag any
  spill or scratch traffic and every ERROR-severity validation message with
  its VUID. `--workset-bytes B` against `--l3-bytes B` (default 96 MiB) adds
  an L3/Infinity-Cache hot-set aliasing flag when a benchmark tensor fits
  inside GPU L3 — a cache-resident measurement cold inference never sees.
  Schema `coreglass/vulkan-stats/v1`; exit 1 on findings.

- `coreglass gate --null-calibration` synthesizes null arms from the case's
  own references — `accuracy.candidate := reference`, `kl.candidate :=
  reference`, `batch.single := batched[row]` — and runs the unchanged
  checks: a wiring test that must pass or the gate itself is broken
  (Workbook #203). `coreglass abba-stats --trials N` prices Winner's Curse
  in a best-of-N ABBA pick: expected winner inflation `sigma*sqrt(2 ln N)`
  plus the Bonferroni best-vs-runner-up significance bar, and `--advantage
  D --sigma S` flags a measured gap sitting inside selection noise. Schemas
  `coreglass/gate-null/v1` and `coreglass/abba-stats/v1`.

- `coreglass xray --audit-hf ORG/MODEL` is a zero-download HuggingFace API
  forensic audit (Workbook #199). Three static checks over the Hub's JSON API,
  no weight bytes moved: a silent shard-overwrite detector (newest weight-shard
  commit post-dating README.md), a config.json nested base-diff detector that
  flags surgical leaf edits like `vision_config.rope_parameters.rope_type`
  drifting `default` -> `axial`, and a speculative drafter-tap layer collision
  check flagging edited/abliterated layers overlapping a companion drafter's
  hidden-state taps (DFlash-2's [1, 13, 25, 37, 49] by default). Schema
  `coreglass/hf-forensics/v1`; exit 1 on findings.

- `coreglass inspect-quant FILE` is a header-only quant inspector (Workbook #171c):
  under a second on any GGUF or safetensors directory. It flags crushed bookends
  (`token_embd`/`output.weight` below Q8_0 effective bits), `IQ4_XS` attention
  tensors (the M6 Vulkan crash signature), and an F16+/BF16 LM head sitting on a
  majority sub-8-bit checkpoint (full-vocab row streams double bytes per token).
  Schema `coreglass/inspect-quant/v1`; exit 1 on findings, like `verify-ptx`.


- `coreglass roofline --model FILE` prices a checkpoint before it ever reaches a GPU:
  GGUF v2/v3 and safetensors headers are parsed clean-room (stdlib only) into a
  `coreglass/model-stats/v1` report — weight payload bytes, per-decode-token traffic
  (weights minus the embedding table plus the looked-up row, minus never-active
  experts when `expert_used_count`/`num_experts_per_tok` is declared), and
  KV-cache bytes per context position (F16 cache assumption). `model_bounds`
  then models decode tok/s and prefill tok/s ceilings against any bundled
  calibration (`--context` sets the prefill length and KV table marks).
  Unknown ggml types and missing metadata refuse honestly into `unmodeled`/
  `assumptions` instead of guessing.
- `coreglass inspect-gguf [FILE]` — header-only GGUF health checks (Workbook #176):
  QAT/metadata mismatch and Q4_K grid traps, Muse-Glimmer-1.5 ``bf16(w+1)`` RMSNorm
  canary (~0.0037 nats KL band), and NVFP4 ``token_embd`` global-scale guard; exit 1
  on findings (`coreglass/gguf-inspect/v1`).
- `coreglass kv-cert-probe FILE` — per-layer KV certificate fallback-rate and
  warm-vs-priming break-even probe (Workbook #191, transfer from
  `robbiemu/sufficient-work` Track K, MIT). Reads a `coreglass/kv-cert-telemetry/v1`
  receipt and flags high-fallback early layers (`high-fallback`: rate >= threshold,
  e.g. layer 0 vs layer 27) and layers whose priming bytes are not paid back inside
  the call horizon (`priming-not-amortized`) as `excluded_layers`, so a quantized or
  certified KV path auto-excludes low-ROI layers. Also accounts the 10-bit-K / 6-bit-V
  asymmetric tile against the dense BF16 (16+16 bit) baseline plus per-tile metadata
  bytes. Schema `coreglass/kv-cert-probe/v1`; exit 1 on findings, like `inspect-quant`.

- `coreglass eval` scores receipts and isolated host probes for dynamic swarm scaling
  (Workbooks #143/#145). Offline, `coreglass eval roof.json xray.json` emits NANOCLIMB_SCORE
  (100 * mean climb efficiency: clamp(y*/y) over roofline cost rows, y/y* over X-ray headroom
  share rows) plus each row's signed `distance = y - y*` with its `sense`, and it names every
  unscoreable receipt in `skipped` instead of scoring zero rows as a pass. `--host NAME` runs
  the target's configured LLM probe behind the same gates as `coreglass run` (preflight, GPU
  lock, load refusal). `--stream FILE` or the probe's own token stamps feed
  `coreglass/streaming/v1`: p50/p95 minute-bucket RTF (`rtf = gap * --realtime-tok-s`, default
  10 tok/s), overall RTF including idle gaps, and VRAM drift counters from the per-token
  `mem_gb` series llmstep now records. `--json` / `--emit` write `coreglass/eval/v1`.
  The NANOCLIMB formula is the documented repo baseline; the workbook's named research dossiers
  are not in `docs/research/dossiers/` yet and should supersede it in the open.
- Run three [Proofline](https://github.com/kongtou20070406/proofline) checks without a GPU.
  Each command accepts `--json` and writes an X-ray receipt with `--emit FILE`.
  - `coreglass roofline --gpu gb10 --flops 1e12 --bytes 4e9` models a throughput ceiling and a latency floor.
    `--list` shows the six profiles. Each JSON profile cites its compute and bandwidth measurements.
    Use a Proofline calibration file instead of a GPU key to supply `F` (FLOP/s) and `BW` (bytes/s).
    The floor is the largest of compute time, memory time and, with `--stages`, stage count times `tau_graph`.
    Add `--measured-ms N` for X-ray headroom. Compare two saved floors with
    `coreglass xray --diff before.json after.json --fail-on-regression 5` to exit 3 above a 5% increase.
  - `coreglass verify-ptx kernel.ptx --ptxas-log build.log` checks CTA barriers, WGMMA order and spill risk.
    Only the optional `ptxas -v` log confirms compiler spills. Findings exit 1.
    The static checks do not prove race freedom.
  - `coreglass locate-error ref.json candidate.json --fail-on-regression` exits 3 at the first difference.
    Supply ordered arrays of numbers, tensors or checkpoints such as `[{"name":"attn","values":[1,2]}]`.
    The limit is `atol + rtol * abs(reference)` with both tolerances at `1e-5` by default.
    Without the flag, the command reports the difference and exits 0. Invalid inputs exit 2.
- `coreglass xray` ingests cuda-xray Lachesis CPU pre-gate receipts:
  `cuda-xray-verify-sync/1` (`verify-sync --out`) and nested blocks inside
  `cuda-xray-dev-check/1` (`dev-check --out`). Surfaces verification_status,
  evtchk provenance, litmus template matches, warning_counts, and
  FIX_BEFORE_GPU blockers. `cuda-xray-analyze/1` receipts with
  `verify_sync_gate` metadata now flag applicable kernels and recommended
  verify-sync commands before GPU work.
- `coreglass guard`: Workbook #75/#76 integrity guards. `guard recompiles`
  runs the torch.compile integer-attribute recompile-storm detector —
  statically over `.py` source (`self.<attr> <cmp> <int>` inside compiled
  functions and `nn.Module` methods, the `self.layer_idx == 0` pattern that
  costs a recompile per distinct int) and at runtime over dynamo
  recompiles/guard-failure logs (code objects at the recompile limit plus
  named integer guards), with `--emit` writing a
  `coreglass/torch-compile-report/v1` receipt for `coreglass xray`.
  `guard iso` warns when a speedup claim is iso-token only without
  wall-clock throughput parity. `guard quant-manifest` verifies a
  selective-FP8 manifest keeps conv projections, candidate selectors and
  norms in BF16/FP32, failing closed on missing dtypes or empty manifests.
  `xray` ingests `coreglass/torch-compile-report/v1`,
  `coreglass/iso-claim/v1` and `coreglass/quant-manifest/v1` receipts.
- `coreglass guard ptx`: Workbook #88 static PTX/kernel bug-pattern gate
  over `.cu`/`.cuh`/`.h`/`.hpp`/`.cc`/`.cpp`/`.ptx` files or directories,
  distilled from TensorLean's `lean/PtxSem` sm_120/sm_121 semantics: signed
  32-bit index/stride arithmetic feeding addressing (wraps at 2^31 — the
  1M-context `token * kv_stride` class), async-proxy sync hazards
  (tcgen05.mma/cp without commit, alloc without dealloc, `cp.async.bulk` /
  `st.bulk` without commit_group/wait_group, `complete_tx` copies issued
  before `expect_tx`, mbarrier waits with no producer, generic-proxy
  stores feeding async-proxy reads without `fence.proxy.async`, and
  `elect.sync` mixed with `%laneid` election), and boundary checks
  (division by an unguarded KV/sequence bound, unaligned scale buffers on
  vector/bulk paths, KV dereference with no empty-context check). `--emit`
  writes a `coreglass/ptx-gate-report/v1` receipt that `xray` ingests and
  surfaces as flags.
- `coreglass bench_gates`: Bill Dally per-layer activation DRAM round-trip (Dally tax),
  cuda-xray llmprobe degeneration gate for whitespace/repetition junk completions,
  and cuobjdump `--dump-resource-usage` LOCAL:0 spill gate in `xray` ingest.
- `coreglass xray` reads metal-xray's `dispatch-profile` receipt
  (`metal_xray.dispatch_profile.v1`), which the parser skipped because it
  carries no `schema` or `kind` field. Per kernel: GPU time and share, the
  static threadgroup SRAM the kernel asks for against the chip's per-core
  pool, the threadgroups per dispatch against the chip's GPU cores (both as
  modeled headroom), and the under-filled-grid flag. The dispatch total joins
  the timeline, and a command-buffer-weighted attribution mode is flagged.
- `coreglass xray` reads the Nsight Compute warp-stall counters a cuda-xray
  `profile` receipt carries (`top_stalls`, the `smsp__warp_issue_stalled_*`
  family): one attribution row per kernel for the dominant stall with the
  stall-to-transform hint from cuda-xray's playbook, a flag when the dominant
  stall is an actionable reason at 25% of issue-active or more, and
  L1/L2 hit rates plus DRAM bytes in the SOL headroom note. Percent-unit
  stalls win over raw sample counts, so `--diff` compares one stable unit.

## 0.3.0

### Added

- `coreglass xray <receipt> [...]`: one report from the receipts profiler
  tools already write. It reads cuda-xray analyze, dossier and world-model
  JSON, metal-xray analyze JSON, cpu-xray receipts, AGX and Xe shaderdb logs
  and the omarchy-mlx op census, and prints bottleneck attribution and
  roofline headroom (#39).
- `coreglass xray` also reads timeline traces and compile statistics:
  omarchy-mlx GPU profile streams (one span per Vulkan dispatch), metal-xray
  `sushi.timeline.v1` files, Chrome and Perfetto trace JSON, cuda-xray
  `profile` and `analyze-trace` output, `ane-run --time` and `--time-raw`
  timings, and mil-hwxc benchmark and plan JSON. The report
  (`coreglass/xray-report/v2`) has a `timeline` section (spans, time covered,
  window, median and p99 per track) and a `compile` section (ANE programs and
  task descriptors, shader totals) (#47).
- `coreglass xray --summary [N]`: the ranked bottleneck view of a report
  (`coreglass/xray-summary/v1`) — top attribution shares, largest headroom
  factors, busiest device tracks, and caveats, each row tagged with the
  receipt that produced it.
- `coreglass xray --diff BEFORE AFTER [--top N] [--compare]`: before/after diff
  of two receipts or saved `--json` reports (`coreglass/xray-diff/v1`) -
  attribution rows ranked by absolute value delta with a regression/improvement
  tag, share shifts, rows new or removed between the runs, and per-unit value
  totals. `--compare` prints the diff as a markdown table instead of JSON.
- `coreglass xray` also ingests Mesa RADV `RADV_DEBUG=shaderstats`
  radv_pipeline.c blocks (`<name>:` + `*** SHADER STATS ***` + `Name: value` rows: SGPRs,
  VGPRs, spilled counts, code/LDS/scratch size, Subgroups per SIMD as waves,
  folded into the shaderdb spill and register-pressure rows) and
  `omarchy-ane.parakeet-encoder-islands.v1` receipts (per-variant encoder wall
  and summed ANE exec_ms, submission counts, hidden/transcript divergence
  flags).
- `coreglass xray --diff A B --ci-gate PCT` exits 3 when the worst
  `regression` row grew more than PCT percent of its before value - the
  CI/RSI-1 regression tripwire. The gate is evaluated over all diff rows
  before `--top` truncation (see `gate_worst` in the diff JSON): matched
  regressions count by the adverse percent (0-to-nonzero is infinite,
  direction-aware for rate units); `new`/`removed` rows are listed in the
  diff but out of gate scope (no matched baseline for a percent). Non-finite
  or negative thresholds are rejected as usage errors.
- The desktop app (`coreglass app`) gained an X-Ray sidebar: receipts dropped
  into `~/.local/share/coreglass/xray/` (or ingested via `POST
  /api/xray/ingest`) render the full v2 report - tools, flags, attribution,
  headroom, compile rows and skips - and any two receipts can be tagged
  BEFORE/AFTER and diffed (`GET /api/xray/diff`) with an optional ci-gate
  percent, showing ranked deltas, new/removed rows and the gate verdict.
- `coreglass doctor [target]` (alias `probe`, `--json`): which profiling
  backends are live on a target (Honeykrisp AGX, ANE, RADV, Intel Xe, CUDA,
  Metal, CPU), the one missing piece for each partial one, and the capture
  command whose output `coreglass xray` reads. It reuses the read-only `hosts`
  preflight, which now also reports ICD files, profiler tools on PATH, a bound
  NVIDIA GPU and read-write access to `/dev/accel`.
- `coreglass xray` reads the omarchy-ane resident decode `timings.tsv` (one row
  per ane-session CALL): device exec against the host round-trip around each
  call, per-program exec, steps/s with the host round-trip removed as the
  ceiling, and flags for IPC-bound runs and exec above wall.
- RADV stat blocks keep the ACO rows (Instructions, VALU, SALU, VMEM, SMEM,
  Latency, Inverse Throughput, clauses, pre-scheduling registers), so RADV
  shaders get an ALU instruction share. Intel `SIMD* shader:` dump lines now
  give the GRF register count and the compacted code size.
- Honeykrisp AGX `* shader:` stat lines now surface alu/uniforms/threads/
  preamble-inst in row notes, an 'ALU instructions, all shaders' compile
  row, and an 'ALU instruction share' headroom row.
- `coreglass xray` ingests cuda-xray `ptxas -v` stderr and `cuobjdump
  --dump-sass` text (`cuda-xray:ptxas-sass`: per-kernel registers,
  smem/cmem/lmem/stack, barriers, spill bytes, SASS instruction and
  local-op counts with spill/occupancy/local-memory flags), cpu-xray
  `pprof` markdown reports (`cpu-xray:pprof-text`: attributed/flat/
  cumulative sample-% table), and metal-xray `analyze` TG-SRAM/occupancy
  fields (disjoint threadgroup peak/reclaimable, private alloca, PSO
  threads/TG cap as reflection rows, bank-conflict array counts).
- A built-in `local` target ("This machine") is always in the target list
  unless the hosts file defines its own `ssh = "local"` entry, so a fresh
  install can watch and profile the machine it runs on (#40, #43).
- Discrete GPUs on Linux appear in live captures and in `coreglass hosts`:
  NVIDIA cards through `nvidia-smi`, AMD and Intel cards through the counters
  their DRM drivers export (#41).
- macOS targets: the sampler and the preflight run on Apple Silicon Macs under
  macOS (#42, #44, #45).

### Fixed

- omarchy-mlx GPU profiles: GPU ticks are checked against the host clock. The
  time between the last GPU ticks of two joined submissions must fit the host
  window those submissions allow (from submit to join return), so queued or
  late-joined work cannot fail a correct period. More than 2x outside it, the
  report's first flag names the period the host clock implies (10 ns ticks
  read as ns undercount GPU time tenfold, the error reported for
  omarchy-mlx#2486). A missing or non-positive `period_ns` no longer defaults
  to 1 ns: the GPU spans are left out and flagged. GPU busy time longer than
  the profiled host window is flagged as impossible.
- The docs and `doctor` name `RADV_DEBUG=shaderstats` for RADV stat blocks.
  `RADV_DEBUG=shaders` dumps shader code without the SHADER STATS blocks.
- RADV SGPRs and VGPRs are no longer summed into one register count (they are
  separate register files). The AGX occupancy flag no longer fires on RADV
  shaders, and RADV spills count spilled registers, not spill instructions.
- A run on the machine Coreglass runs on starts while that machine is in use.
  The load gate (load1 at or above 0.5) refused every probe on a `local`
  target, and the app greyed out "Run probe"; a daily-driver M5 Max read 0.63
  to 1.74. Load there is now a caution in the app, the log and the manifest
  (`cautions`). A held GPU lock and a `busy_patterns` match still refuse, and
  `quiet = true` keeps the load gate (the ledger sets it).
- A chip with several clusters at the lowest clock (M5 Max: cpus 0-5 and 6-11)
  gets one label per cluster (`E0`, `E1`). Both were `E`, so the clock map kept
  one of them and the E-core probe step and E-busy means dropped six cores.

## 0.2.5

### Added

- The test suite now covers the app server state, the captures listing and its
  handler, `live.Hub`, replay sessions, `page.render`, apppage, livepage,
  servestep, theme, views, compare, `ingest.capture`, model, the sampler's
  delta helpers, and the daily ledger's pure machinery plus the build pipeline
  (#22-#27).

### Fixed

- The bench runs unbuffered so a kill keeps its raw stdout (#21); the sampler
  indexes per-CPU busy by CPU id (#31); the remote preflight busy scan skips
  its own ancestors (#32) and a run cancelled while it waits for the host
  never starts (#37); a `local=true` host probe runs in place (#29); a macOS
  reference rep needs one step that ran (#33); a session that finishes
  connecting after the user moved on stops (#34); each concurrency level's
  server log lines read at their own offset (#35); at 1 Hz the 1 s IRQ average
  is the last sample, not the whole buffer (#36); `ingest` resolves the lab
  root so a relative `--root` works (#38).

## 0.2.4

### Added

- A test parses `ledger.example.toml` and `hosts.example.toml` (the files
  users copy) and pins their schema against the real readers, so a key
  rename in either side fails CI instead of a user's run.

### Data

- Nightly ledger rows for 2026-11-10 through 2026-11-12 with their
  measured tables.

## 0.2.3

### Added

- Every Linux ledger row and server cell records the AGX vote (`agx_vote`, Y or N) and its idle time (`agx_vote_idle_ms`) when the
  target's kernel has the `pmp_report` parameters; kernels without them leave the row unchanged. A Linux row also reads the vote again
  after its reps and records `agx_vote_end` when it changed. The ledger table shows the vote next to the power state and names a vote
  change beside a regression; server cells keep it in `docs/ledger.json`. The kernel itself is still shown as an 8-character hash; the
  full release string stays in each capture's manifest.

### Tests

- New tests cover the daily ledger commit step: a clean tree is a success, not an error.

## 0.2.2

### Fixed

- NVIDIA benchmark cases now run locally inside the existing GPU turn, without a separate SSH launcher.
  Timeouts retain raw output and bound owned process retirement. Unreadable kernel logs cannot pass the Xid gate.
  Result checks use llama-bench's real JSON fields and complete sample arrays.
- Binary SSH transport accepts native byte input unchanged and encodes string input only.
- Cell captures preserve successful transport bytes, including invalid UTF-8 and original line endings.
  Shutdown drains the server within fixed TERM/KILL bounds before export. On grace expiry, the capture is marked
  incomplete and the temporary files remain in place.
- Server cells now retain benchmark stdout/stderr, combined server logs, and received transport output in the capture store.
  A manifest records source/runtime identifiers, ticket status, part hashes, and incomplete or malformed sections.
  Ledger rows reference that manifest. Unique allocation prevents overwrites; cleanup exports files before removal.
  Partial and failed runs retain received evidence. This change cannot recover raw output lost by earlier runs.

## 0.2.1

This release has 6 commits since 0.2.0. All six are daily ledger data commits, one for each of six ledger days: 2026-10-18 and 2026-10-20 to 2026-10-24. No code changed.

### Measured in this release

- `docs/ledger.json` holds 130 rows from 2026-10-05 to 2026-10-24, which is 45 rows more than 0.2.0. There are 123 Linux rows and 7 macOS reference rows on 4 chips.
- Each release and main row is the median of 3 reps with its min and max.
- One example row is the Apple M2 Max with Qwen3-4B 4-bit mlx-lm decode. On 2026-10-15 the main stack reads 53.9 tok/s (min 53.9, max 53.9). On 2026-10-24 the main stack reads 66.1 tok/s (min 66.0, max 66.3), which is 22.6 percent more. The release stack on 2026-10-24 reads 49.9 tok/s (min 49.7, max 49.9).
- The test suite runs 30 tests. All of them pass.

## 0.2.0

This release has 18 commits since 0.1.0. Seven of them are daily ledger data commits. The ledger itself, with `ledger run`, `mark`, `add` and `render`, already shipped in 0.1.0.

### Added

- `quiet_set` and `quiet_clear` per target in `ledger.toml`. They reserve a Mac for one rep. A failed reservation is logged and the rep still runs.
- Power state per rep, read from the Mac's SMC. The ledger records the system power, the AC input power and the heatpipe power, as the mean of the upper half of the samples of a rep. The page has a new Power state column.
- If the reps of a row ran more than 20 percent apart in loaded system power, the row is marked NOISY. A noisy row is never a baseline or a regression. A noisy rerun does not replace a clean row of the same day.
- `docs/BY-FEATURE.md`. It is a page by feature, with the driver commit and the source record on every row.

### Changed

- `coreglass ledger run --stack` now skips the server cells. It cannot be combined with `--cells-only`.
- The ledger page renders `n/a` for a missing cell.
- `README.md` and `docs/DESIGN.md` now document the capture frame, the summary, the ledger and the run flags. They also document the `ingest-lab`, `ledger mark`, `ledger add` and `ledger render` commands.
- `AGENTS.md` states the review and merge rule for pull requests.
- `FUNDING.yml` lists Ko-fi.

### Measured in this release

- `docs/ledger.json` holds 85 rows from 2026-10-05 to 2026-10-15. There are 78 Linux rows and 7 macOS reference rows on 4 chips.
- Each release and main row is the median of 3 reps with its min and max.
- One example row is the Apple M2 Max on 2026-10-15 with Qwen3.8-2B 4-bit mlx-lm decode. The release stack reads 96.8 tok/s (min 96.4, max 97.1). The main stack reads 100.4 tok/s (min 100.3, max 100.6).
- On the same day the page flags the Apple M1 main stack as 4.6 percent slower than its release stack, for 2B mlx-lm decode.
- The test suite runs 30 tests. All of them pass.
