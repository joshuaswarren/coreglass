# Spec pack

Invariants of the numerics, the GPU register files and the Neural Engine, written so that a machine can check them.
`coreglass check-specs` reads every `*.json` file of this folder.

```sh
coreglass check-specs                      # the pack against itself and against the code
coreglass check-specs evidence.json        # and a file of measurements against the pack
coreglass check-specs evidence.json --json # the report as JSON
```

It exits 0 when nothing is violated, 1 on a violation and 2 when a file cannot be read. It needs no GPU and no
Neural Engine. The folder is not in the wheel: outside a checkout, give it with `--specs`.

## The files

| file | what it holds |
|---|---|
| `numerics.json` | bit parity of repeated runs, ULP tolerances, the top-k KL ceiling, how fp16 and fp32 round, what a bf16 number is, and the range of the Neural Engine's accumulator |
| `proof-coding.json` | the local Lean 4 kernel proof-coding benchmark: at least three proof files, no proof shortcuts, and every file passing |
| `gpu-registers.json` | no spills on Apple7 to Apple10 and later, NVIDIA and AMD; the shared-memory budget; the registers that keep every resident warp on NVIDIA by compute capability, and every wave on AMD; ANE program spill and workspace occupancy against their reviewed per-program ceilings |
| `ane-safety.json` | the timeout range of the H13 driver and its recovery after a timeout, the watchdog of the hang test, the power gate on reads of the engine window, and the offsets that are never touched |
| `ane-hardware.json` | the ANE hardware address facts per chip, pinned exactly: the engine-node unit address each omarchy-ane device-tree overlay creates (incl. the Ultra die-1 nodes), the first `reg` entry base of those nodes (what the kernel consumes; it legitimately differs from the unit address on the M1/M2 overlays), the ADT `engine` and `ane` register-window bases from the SoC JSON receipts, and the engine base a data-only overlay carries in `ane-reg`. joshuaswarren/omarchy-ane gates its `packaging/dt/**` and `data/ane-soc/**` changes on this pack in CI, so an address cannot drift in either repo silently |

No Apple GPU family has an occupancy ceiling here, because none is published. `GPU-OCC-APPLE` says so, and an
observation that states one is a violation.

The ANE kernel ceilings are not one hardware-wide number. Following omarchy-ane's kernel gate, spill is external
scratch and occupancy is the total I/O plus scratch allocation, each surface rounded to 16 KiB tiles; code and weights
are not workspace. Evidence gives the measured tiles and the reviewed ceiling of that program, so
`ANE-SPILL-CEILING` and `ANE-OCCUPANCY-CEILING` can judge programs from any repo without Coreglass knowing their
paths or individual budgets. Counts and ceilings must be nonnegative integers. Consumers should derive the counts
from the candidate program and take the ceilings from independently reviewed budgets, not from the candidate.
A missing measurement or ceiling fails; it is never zero. A zero ceiling is valid.

## An invariant

```json
{
  "id": "GPU-SMEM-BUDGET",
  "kind": "limits",
  "statement": "A kernel uses at most 48 KiB of shared memory (CUDA) or threadgroup memory (Metal).",
  "prov": "policy",
  "source": "coreglass/gate.py, check 1 (static); smem_budget when the case gives none",
  "metrics": {"smem_bytes": {"min": 0, "max": 49152}},
  "code": {"coreglass.gate:DEFAULT_SMEM_BUDGET": "@metrics.smem_bytes.max"}
}
```

- `prov` is where the number comes from: `documented` (a vendor's or a project's document), `measured` (on
  hardware), `modeled` (worked out, and matched by a measurement) or `policy` (a choice of this project).
- `source` names the document, file or command. A number without one is refused.
- `code` ties a constant of coreglass to a field of the invariant. When the two differ, the check fails with a
  `drift` violation.
- A field that the kind does not have is refused, so a misspelt bound cannot pass as no bound.

| kind | what holds | an observation gives |
|---|---|---|
| `limits` | each metric is within `min`, `max`, `above` or `below` | `values`, and `class` when the invariant has `members` |
| `relation` | `left` is at most `max_ratio` times `right` | `values` |
| `ceiling` | `left` is at most the reviewed ceiling `right` (zero included) | `values` |
| `ulp` | two lists are within `max_ulp` ULPs, or of the same bits with `bitwise` | `dtype`, `candidate`, `reference` |
| `rounding` | a number is stored as the nearest of its format, ties to even | `input` as a hexadecimal float, `bits` |
| `representable` | each number is one of the format | `numbers` |
| `fixed-point` | `b` is in range and the sum is under 2^(31-b) | `b`, `sum` |
| `occupancy` | the register count leaves every resident warp or wave | `class`, `registers` |
| `no-ceiling` | nothing states a ceiling for these classes | `class` |
| `sequence` | the lines of a log come in order, and none is forbidden | `lines` |
| `bitfield` | a field of each of a count of register words has a value | `words` |
| `forbidden-access` | no listed offset or path is touched | `accesses`, `paths` |

## Evidence

```json
{
  "schema": "coreglass/spec-evidence/v1",
  "observations": [
    {"invariant": "GPU-OCC-NVIDIA", "class": "sm_120", "registers": 48},
    {"invariant": "GPU-SPILL-APPLE", "class": "apple9", "values": {"spills": 0, "fills": 0}},
    {"invariant": "ANE-SPILL-CEILING", "values": {"spill_tiles": 0, "spill_ceiling_tiles": 0}},
    {"invariant": "ANE-TM-TIMEOUT-RANGE", "values": {"tm_timeout_ms": 5000}}
  ]
}
```

The first observation fails: 48 registers leave 42 of the 48 warps of an sm_120. A metric that is absent was not
measured and fails; it is never taken as 0. An observation that the invariant cannot judge, such as a compute
capability without a known cap, fails as `unjudged`.

## CI

### Cross-repository coverage

[`receipts/spec-gate-coverage.json`](receipts/spec-gate-coverage.json) lists the five G14
repos and the jobs that enforce Coreglass spec families. Each entry records the
workflow, its GitHub Actions job ID (not the display label), and the full Coreglass
commit SHA. Coreglass checks its own revision under test, so `pin_source: self`
records the audited baseline SHA rather than changing the workflow to test old specs.

```sh
python3 -m pip install PyYAML==6.0.3   # CI tooling only, not a Coreglass runtime dependency
python3 -m unittest -v tools.ci.test_spec_gate_coverage
python3 -m tools.ci.check_spec_gate_coverage
```

The checker reads the local Coreglass workflow and the other four repos' `main`
workflows. Update the manifest when a gate or upstream pin changes. It exits
nonzero for broken claims, such as missing workflows, bypassable jobs, or pin
drift. An empty gate list is a valid declaration and prints **not enforced**.
The count includes repos with at least one verified gate, even if some families
are missing. The family labels describe what each job checks; they do not claim
that every invariant has hardware evidence. The checker audits workflow
configuration, not branch protection, past CI results, or pack freshness.

### Pack freshness

Coverage proves a repo has a pin; [`tools/ci/check_spec_pin_currency.py`](../tools/ci/check_spec_pin_currency.py)
proves the pin is current. It hashes the bundle — every `*.json` under `specs/` except the audit
receipts in `specs/receipts/`, identified by git blob SHA-1, the same naming the trees API uses —
reads each repo's pin from its live `main` workflows, and resolves the bundle at the pinned commit.
A pin whose bundle differs is **stale**, a repo that declares no pin is **missing** (the
`spark-pubmed-navigator` case until its gate declares `COREGLASS_PIN`), gates of one repo that pin
different commits are **divergent**, and a pin that cannot be resolved (commit gone, rate limit,
truncated tree) is **unknown**. Any repo of the five that is not current fails the job, and the
receipt at `out/spec-pin-currency.json` is written even then.

```sh
python3 -m pip install PyYAML==6.0.3
python3 -m unittest -v tools.ci.test_spec_pin_currency   # offline, on pull requests in python-tests.yml
python3 -m tools.ci.check_spec_pin_currency --specs <coreglass main checkout>/specs
```

The offline tests run on every pull request in `python-tests.yml`; they plant stale, missing,
divergent and unknown pins and require the checker to refuse each one. The live check runs in
`.github/workflows/spec-pin-currency.yml` on pushes to `main`, once a day, and through
`workflow_dispatch` — never on a pull request, because its result does not depend on the pull
request and a failing pin would red every PR here without the PR being able to fix it. The
current bundle is a checkout of `main`: consumers cannot pin a pull request, and after a bundle
change lands the job stays red on `main` until the pin bumps land in the consumer repos, which
the daily run and a manual dispatch re-check. Two repos may pin different commits and still
pass: the goal binds the bundle bytes, not the commit. Coreglass itself is always current; it
defines the bundle the other four are judged against.

### Coreglass checks

On pull requests and pushes to `main`, CI runs these checks from a full checkout before pytest:

```sh
python3 -m coreglass check-specs --specs specs specs/evidence/ci.json
python3 -m tools.ci.check_spec_evidence
```

The first file contains synthetic controls, not hardware measurements. The second command checks tracked
`coreglass/spec-evidence/v1` JSON anywhere in the tree. Put new evidence in `specs/evidence/` or use the
suffix `.spec-evidence.json` so even malformed files are rejected. Run `git add` before checking locally.

The `ane-safety-spec` job runs the ANE safety tests by themselves, and the second command above. It fails when an unsafe
value passes, when a bound of `ane-safety.json` is loosened by a whole unit, and when an invariant is deleted. It does not
read the statement and source texts. The bounds are held a second time in `tests/test_ane_safety_spec.py` and in `CASES` of
`tests/test_spec_pack.py`, and `specs/evidence/ci.json` has an observation of each invariant: change them together. The job
has no Neural Engine and does not test a driver.

```sh
python3 -m unittest -v tests.test_ane_safety_spec tests.test_spec_pack
```

The `ane-safety-bundle` job guards `specs/bundles/ane-safety.json`, the digest-pinned copy of the ANE safety spec that
`omarchy-mlx` vendors: the pack name and title, every invariant verbatim, and the SHA-256 of the `ane-safety.json` the
bundle was generated from. A pull request that deletes the bundle, corrupts it, edits it by hand, or changes
`ane-safety.json` without regenerating the bundle fails the job, and every failure names the bundle. Its negative
controls delete and corrupt the bundle in the checkout and require the check to exit 1 naming each. Regenerate after a
spec change, and read the bundle with no flags:

```sh
python3 -m tools.ci.ane_safety_bundle --write
python3 -m tools.ci.ane_safety_bundle --check
```

The job also holds the SHA-256 of the bundle file to the Coreglass spec v1 receipt, `specs/receipts/spec-v1.json`.
`--write` does not touch the receipt, so a pull request that loosens a bound and regenerates the bundle still fails, and
so does one that deletes the receipt. To revise spec v1 on purpose, change the `sha256` in the receipt by hand in the
same pull request; the failure prints the new digest, and the diff shows the reviewer that the pin moved.

The bundle lives in `specs/bundles/` so the pack globs stay one level deep: `check-specs` and the workflow's spec-pack
version step read `specs/*.json` only, and would judge a bundle in `specs/` as a pack. `tests/test_ane_safety_bundle.py`
holds both sides: the committed bundle is fresh and byte-identical to a regenerated one, and each way of breaking it —
missing, corrupt, stale, hand-edited, reformatted — is one finding that names the bundle.

The `coreglass-numeric-spec` job guards `specs/bundles/numerics.json`, the dated copy of the numerics and rounding spec:
every invariant of `numerics.json` verbatim, its SHA-256, and the day of the last refresh. The job fails when the bundle
is missing, when `numerics.json` changed without it, when it was edited by hand, and when the last refresh is more than
90 days ago. After that day every pull request fails until one refreshes the bundle; a warning starts 14 days before.
Refresh it after a change of the spec, or after you have read the spec again and it still holds:

```sh
python3 -m tools.ci.numeric_spec_bundle --write
python3 -m tools.ci.numeric_spec_bundle --check
```

`--write` dates the bundle today (UTC). It stops with exit code 2 when a rounding vector is wrong or a bound differs from
the constant in the code. The window is `REFRESH_DAYS` in `tools/ci/numeric_spec_bundle.py`.

When the Lean proof files, their runner or their invariant change, the Lean proof bench workflow installs the pinned
Lean 4 toolchain, executes the kernel proof-coding suite, and judges the generated evidence before uploading it as a
receipt. The same local run is:

```sh
python3 tools/lean_proof_bench.py --out out/lean-proof-evidence.json
python3 -m coreglass check-specs --specs specs out/lean-proof-evidence.json
```

The runner exits 0 only when every proof file passes. Per-file pass/fail, the kernel axiom report and the aggregate
`PROOF-LEAN4-KERNEL-PASS` values are in the evidence JSON.

The `coreglass-spec-gate` job runs the same benchmark on every pull request against the committed
`proofs/lean/manifest.json`, which pins every `.lean` proof in `proofs/lean/` by the SHA-256 of its source, and then
verifies the emitted proof receipt with `--verify-receipt`: a missing, stale, or incomplete proof manifest or receipt
fails the job. Refresh the manifest in the commit that changes the proofs:

```sh
python3 tools/lean_proof_bench.py --write-manifest proofs/lean/manifest.json
python3 tools/lean_proof_bench.py --verify-receipt out/lean-proof-evidence.json --manifest proofs/lean/manifest.json
```

For a kernel such as `add.cu`, commit `add.cu.spec-evidence.json` alongside it. Use the evidence format above
with top-level `prov` set to `measured` and `source_sha256` set to the lowercase SHA-256 of the source bytes.
Include `NUM-ULP-ACCURACY` (output against reference) and `NUM-BIT-DETERMINISM` (two runs on the same input).
CI judges these observations against the pack's ULP limit. It does not run kernels or authenticate the
capture. A standalone `coreglass gate` case can still override its own `tolerance_ulp`.

Only unchanged Hawkeye examples from #63 may omit measurements. Their sidecars are still checked if present.
Marking a cell `run-verified` requires evidence for both kernels. The gate covers `.cu`, `.cuh`, `.hip`,
`.comp`, `.metal`, `.cl`, `.wgsl`, `.glsl`, `.sycl` and Hawkeye's SYCL `.cpp` sources.

## The report

```json
{
  "schema": "coreglass/spec-check/v1",
  "specs": "specs",
  "packs": [{"file": "gpu-registers.json", "pack": "gpu-registers", "invariants": 7}],
  "invariants": 24,
  "evidence": "evidence.json",
  "observations": [{"observation": 0, "invariant": "GPU-OCC-NVIDIA", "ok": false}],
  "violations": [{"kind": "evidence", "invariant": "GPU-OCC-NVIDIA", "where": "observations[0]",
                  "detail": "48 registers leave 42 of 48 resident; up to 40 leave all"}],
  "ok": false
}
```

`kind` is `pack` (the spec file is wrong), `drift` (the code has another value), `evidence` (a measurement is out of
bound) or `unjudged`.
