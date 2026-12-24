"""Host-isolated eval: NANOCLIMB_SCORE, xray roofline distances and streaming RTF counters.

`coreglass eval` answers one question for dynamic swarm scaling: how far is this host's
inference work from its roofline, and is a long stream keeping up? Three inputs, any
combination:

- X-ray receipts (`coreglass/roofline/v1` and `coreglass/xray-report/v2`) score offline:
  every scored row is `y` (measured value) against `y*` (its roofline ceiling: the
  roofline latency floor, or the headroom ceiling). `distance = y - y_star` is signed by
  `sense`: cost rows (latency) run at or above the floor, share rows (utilization) at or
  below the ceiling, so negative share distances mean unspent budget, not regression.
- `--receipt PATH ...` scores saved receipts without touching a GPU.
- `--host NAME` runs the host's configured LLM probe steps on an isolated target through
  the same preflight gates as `coreglass run` (preflight, GPU lock, load blocker), then
  scores the streamed request with `streaming.rtf_summary` and `streaming.vram_drift`.

NANOCLIMB_SCORE aggregates the rows for a scaling controller: 100 * mean(climb), where
climb = y*/y for cost rows and y/y* for share rows, clamped to [0, 1]. 100 means every
scored row sits on its roofline; lower means budget left to climb away. It is a repo
baseline (Workbook #143) defined here so consumers have one stable formula; the named
research dossiers for this workbook are not in docs/research/dossiers yet, and a later
dossier should supersede it in the open, with the old score kept as a field.
"""

import json
import math
import shlex
import time
from pathlib import Path

from . import bench_gates, remote, roofline, streaming, tco

EVAL_SCHEMA = "coreglass/eval/v1"
FORMULA = "100 * mean(clamp(y_star / y, 0, 1) for cost rows, y / y_star for share rows)"
_XRAY_SCHEMA = "coreglass/xray-report/v2"


def _num(value):
    """A finite non-bool number, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if value == value and -1e308 < value < 1e308 else None


def distance_rows(report, src):
    """Scored `y` vs `y_star` rows from one receipt. Rows without both sides drop;
    `skipped` names them so a silent score of zero rows cannot pass as a good one."""
    rows, skipped = [], []
    schema = report.get("schema")
    if schema == roofline.SCHEMA:
        profile = report.get("profile")
        # Only floor-only receipts lack the inputs needed to recompute the result.
        if {"flops", "bytes", "stages"} & report.keys() or isinstance(profile, dict) and {"F", "BW"} & profile.keys():
            try:
                report = roofline.from_receipt(report)
            except ValueError as exc:
                return [], [f"{src}: invalid roofline inputs: {exc}"]
            profile = report["profile"]
        floor, measured = _num(report.get("floor_ms")), _num(report.get("measured_ms"))
        label = str((profile.get("name") if isinstance(profile, dict) else None) or src)
        if floor and floor > 0 and measured and measured > 0:
            rows.append(_row(label, measured, floor, "ms", src, report.get("prov"), "cost"))
        else:
            skipped.append(f"{src}: roofline receipt without --measured-ms has no y to score")
    elif schema == _XRAY_SCHEMA:
        headroom = report.get("headroom")
        if not isinstance(headroom, list) or not headroom:
            skipped.append(f"{src}: xray report has no headroom rows")
            headroom = []
        for i, h in enumerate(headroom):
            if not isinstance(h, dict):
                skipped.append(f"{src}: headroom[{i}] is not an object")
                continue
            value, ceiling = _num(h.get("value")), _num(h.get("ceiling"))
            if value is None or value < 0 or ceiling is None or ceiling <= 0:
                skipped.append(f"{src}: headroom {h.get('label')!r} lacks a usable value or ceiling")
            elif value > 0:
                rows.append(_row(str(h.get("label")), value, ceiling, str(h.get("unit") or ""),
                                 src, h.get("prov"), "share"))
    else:
        skipped.append(f"{src}: schema {schema!r} is not scoreable")
    return rows, skipped


def _row(label, y, y_star, unit, src, prov, sense):
    distance = y - y_star
    climb = (y_star / y if sense == "cost" else y / y_star)
    return {"label": label, "sense": sense, "y": y, "y_star": y_star,
            "distance": distance, "unit": unit,
            "climb": round(min(1.0, max(0.0, climb)), 4), "prov": prov or "modeled", "src": src}


def nanoclimb(rows):
    """NANOCLIMB_SCORE over distance rows: 100 * mean(climb), or None with no rows."""
    if not rows:
        return None
    return round(100.0 * sum(r["climb"] for r in rows) / len(rows), 2)


def score_receipts(paths):
    """Score saved xray/roofline receipts (`paths` of Path or str) into the eval dict."""
    rows, sources, skipped = [], [], []
    for raw in paths:
        path = Path(raw)
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            skipped.append(f"{path}: {type(exc).__name__}: {exc}")
            continue
        if not isinstance(report, dict):
            skipped.append(f"{path}: not a JSON object")
            continue
        rowset, skipset = distance_rows(report, str(path))
        rows += rowset
        skipped += skipset
        if rowset:
            sources.append(str(path))
    return {"schema": EVAL_SCHEMA, "prov": "modeled",
            "nanoclimb": {"score": nanoclimb(rows), "formula": FORMULA, "rows": len(rows)},
            "roofline_distance": rows, "sources": sources, "skipped": skipped}


def llm_steps(host):
    """The host's configured LLM probe steps (llmstep/servestep commands only, no spins,
    matmul or ANE loops), in `probe_steps` order with the same gpu flag."""
    scripts = (remote.LLMSTEP.read_text(), remote.SERVESTEP.read_text())
    return [(label, cmd, gpu) for label, cmd, gpu in remote.probe_steps(host, {"clusters": []}, 0)
            if any(script in cmd for script in scripts)]


def host_eval(name, *, force=False, prompt_tokens=None, gen_tokens=None, realtime_tok_s=10.0,
              log=lambda msg: None):
    """Run the host's LLM probe steps on an isolated target and return
    (runs, streaming_rows, skipped, host name). Isolation matches `coreglass run`: preflight, then
    the same blocker list (held GPU lock, load, engine already running); `--force`
    overrides exactly like run does. Each step runs under the host's gpu_lock."""
    host = {**remote.resolve(name)}
    if prompt_tokens is not None:
        host["llm_prompt_tokens"] = int(prompt_tokens)
    if gen_tokens is not None:
        host["llm_gen_tokens"] = int(gen_tokens)
    pf = remote.preflight(host)
    in_turn = (bool(host.get("gpu_turn")) or remote.in_gpu_turn(host["ssh"])) and not force
    problems = remote.blockers(pf, host, in_turn=in_turn)
    if problems and (not force or not pf["reachable"]):
        raise SystemExit(f"{host['name']}: refusing to eval: {'; '.join(problems)} "
                         "(use --force to override)")
    for note in remote.cautions(pf, host):
        log(note)
    steps = llm_steps(host)
    if not steps:
        raise SystemExit(f"{host['name']}: no LLM probe configured (set llm_model, llm_runs or "
                         "llm_url in hosts.toml, or pass receipts instead)")
    env = "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in host.get("env", {}).items())
    runs, streaming_rows, skipped = [], [], []
    for label, cmd, gpu in steps:
        if gpu and not host.get("gpu_lock"):
            raise SystemExit(f"{host['name']}: LLM run '{label}' needs gpu_lock in the hosts file")
        script = remote._flock_wrap(host["gpu_lock"], cmd) if gpu else cmd
        log(f"{label} …")
        p = remote.ssh(host, "bash -s", env + script, timeout=3600)
        res = next((json.loads(ln) for ln in reversed(p.stdout.splitlines())
                    if ln.startswith(remote.RESULT)), None)
        tail = (p.stderr or p.stdout).strip().splitlines()[-120:]
        if p.returncode or not res:
            raise SystemExit(f"{host['name']}: LLM run '{label}' failed rc={p.returncode}: "
                             f"{tail[-1] if tail else 'no coreglass_result line'}")
        tokens = res.get("token_unix") or []
        mem = res.get("mem_gb") or []
        runs.append({"label": label, "host": host["name"], "rc": p.returncode,
                     "result": res["coreglass_result"], "tokens": len(tokens), "mem_samples": len(mem),
                     "end_unix": round(time.time(), 3)})
        streaming_rows.append({"label": label, "rtf": streaming.rtf_summary(tokens, realtime_tok_s),
                               "vram_drift": streaming.vram_drift(mem) if mem else None})
        if not tokens:
            skipped.append(f"{label}: no token stamps; RTF counters stay None")
    return runs, streaming_rows, skipped, host["name"]


def _context_integrity(runs):
    """The four context fields off a host run's results plus the integrity gate.

    Rates come from the runs' ``ooc_before_submit`` booleans (any run with the
    four declared fields contributes); receipts whose runs carry none of them
    return None — unknown stays unknown, it is never normalized to clean."""
    limits, compaction, injected, ooc, submits = [], [], [], 0, 0
    seen = False
    for run in runs:
        result = run.get("result") or {}
        if not any(k in result for k in ("context_limit", "compaction_enabled",
                                         "remaining_tokens_injected", "ooc_before_submit")):
            continue
        seen = True
        # validate per run: a null or out-of-range observation is skipped, so it can
        # neither invent a clean value nor mask a known one from another run
        limit = result["context_limit"] if "context_limit" in result else None
        if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
            limits.append(limit)
        compaction_flag = result.get("compaction_enabled") if "compaction_enabled" in result else None
        if isinstance(compaction_flag, bool):
            compaction.append(compaction_flag)
        injected_n = result.get("remaining_tokens_injected") if "remaining_tokens_injected" in result else None
        if isinstance(injected_n, int) and not isinstance(injected_n, bool) and injected_n >= 0:
            injected.append(injected_n)
        ooc_flag = result.get("ooc_before_submit")
        if isinstance(ooc_flag, bool):
            submits += 1
            ooc += 1 if ooc_flag else 0
    if not seen:
        return None
    # a single known limit only when every known limit agrees; conflicting known
    # limits flag in either order (wA's finding) instead of whichever came first
    agreed = limits[0] if limits and len(set(limits)) == 1 else None
    conflict = None
    if len(set(limits)) > 1:
        conflict = f"context_limit conflicts across runs: {' vs '.join(str(v) for v in sorted(set(limits)))}"
    fields = {
        # a field no run measured stays None; it is never normalized to a clean False/0
        "context_limit": agreed,
        "compaction_enabled": any(compaction) if compaction else None,
        "remaining_tokens_injected": sum(injected) if injected else None,
        # exact rate: the gate must see 1/20001, not its rounded-to-zero display form
        "ooc_before_submit_rate": (ooc / submits) if submits else None,
    }
    ok, reasons, normalized = bench_gates.context_integrity_gate(fields)
    if conflict:
        ok, reasons = False, list(reasons) + [conflict]
    return {"ok": ok, "reasons": reasons, **normalized}


def _output_cap(runs):
    """At-cap % and the stop-at-success token cost off a host run's results.

    A run is at-cap when its step recorded ``finish_reason == "length"`` — the engine
    cut the generation at the output token cap. A step that records no finish_reason
    but does record its requested ``max_tokens`` decides from ``gen_tokens >= max_tokens``
    (a server that honoured the cap cut the answer there) — only when ``gen_tokens``
    was observed. Runs that record neither stay out of the rate: unknown stays
    unknown, it is never normalized to clean.

    The stop-at-success cost is the mean prompt+generated tokens over the runs that
    finished ``"stop"`` and observed both counts — a missing prompt count stays
    unknown too, it is never normalized to zero."""
    at_cap = stop = decided = 0
    stop_tokens = []
    for run in runs:
        result = run.get("result") or {}
        finish = result.get("finish_reason")
        if (finish is None and result.get("max_tokens") is not None
                and result.get("gen_tokens") is not None):
            finish = "length" if result["gen_tokens"] >= result["max_tokens"] else "stop"
        if not isinstance(finish, str):
            continue
        decided += 1
        if finish == "length":
            at_cap += 1
        elif finish == "stop":
            stop += 1
            if result.get("gen_tokens") is not None and result.get("prompt_tokens") is not None:
                stop_tokens.append(result["gen_tokens"] + result["prompt_tokens"])
    return {"runs": len(runs), "decided": decided, "at_cap": at_cap,
            "at_cap_rate": at_cap / decided if decided else None, "stop_runs": stop,
            "stop_cost_runs": len(stop_tokens),
            "stop_success_tokens_mean": round(sum(stop_tokens) / len(stop_tokens), 1)
            if stop_tokens else None}


ATTENTION_KLD_TOL_NATS = 0.05   # f32-attention yardstick: mean per-row KLD
ATTENTION_MASS_TOL = 1e-3       # a probability row must sum to 1 within this


def _distribution_problem(row, mass_tol):
    """Why `row` is not a probability distribution, or None when it is one."""
    if not isinstance(row, (list, tuple)) or not row:
        return "empty or non-list row"
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v) and v >= 0 for v in row):
        return "non-finite or negative probability"
    mass = math.fsum(row)
    if abs(mass - 1.0) > mass_tol:
        return f"mass {mass:.6g} is not 1 within {mass_tol:g}"
    return None


def f32_attention_kld(ref_rows, cand_rows, *, eps=1e-12,
                      tol=ATTENTION_KLD_TOL_NATS,
                      mass_tol=ATTENTION_MASS_TOL) -> dict:
    """KLD yardstick between an f32-attention reference and a candidate.

    `ref_rows`/`cand_rows` are paired lists of probability rows (attention
    weights or logits softmaxed upstream — this does not re-softmax). KLD is
    ref||cand in nats per row; the yardstick is mean + max over rows. A row
    pair whose lengths differ is a finding, not a silently skipped row, and so
    is a row that is not a distribution (empty, non-finite, negative, or mass
    off 1 by more than `mass_tol`): KLD is only defined between distributions."""
    findings, klds = [], []
    n = max(len(ref_rows or []), len(cand_rows or []))
    for i in range(n):
        try:
            ref, cand = ref_rows[i], cand_rows[i]
        except IndexError:
            findings.append(f"row {i}: unpaired row — ref/cand row counts "
                            f"differ ({len(ref_rows or [])} vs "
                            f"{len(cand_rows or [])})")
            continue
        if len(ref) != len(cand):
            findings.append(f"row {i}: length mismatch {len(ref)} vs "
                            f"{len(cand)}")
            continue
        problems = [f"{side} {problem}" for side, row in (("ref", ref), ("cand", cand))
                    if (problem := _distribution_problem(row, mass_tol))]
        if problems:
            findings.append(f"row {i}: " + "; ".join(problems))
            continue
        klds.append(math.fsum(p * math.log(p / max(q, eps))
                              for p, q in zip(ref, cand) if p > 0))
    mean = sum(klds) / len(klds) if klds else None
    return {"schema": "coreglass/attention-kld/v1",
            "rows": len(klds),
            "kld_mean_nats": mean,
            "kld_max_nats": max(klds) if klds else None,
            "tol_nats": tol,
            "ok": not findings and mean is not None and mean <= tol,
            "findings": findings}


def build_provenance_banner(build) -> "str | None":
    """Unmerged-build banner for eval receipts. `build` is a provenance dict —
    {"sha"/"commit", "branch", "merged", "dirty", "unmerged"}. Returns the
    banner string when the build is known-unmerged or dirty, else None; a
    build that asserts nothing merges cannot banner itself out."""
    if not isinstance(build, dict):
        return None
    unmerged = build.get("unmerged") is True or build.get("merged") is False
    dirty = build.get("dirty") is True
    if not (unmerged or dirty):
        return None
    sha = build.get("sha") or build.get("commit") or "unknown-sha"
    branch = build.get("branch")
    label = f"{sha}@{branch}" if branch else str(sha)
    mark = "unmerged build" if unmerged else "dirty build"
    if unmerged and dirty:
        mark = "unmerged+dirty build"
    return (f"UNMERGED-BUILD PROVENANCE: {mark} {label} — these eval results "
            f"are not mainline-representative; do not quote as trunk numbers")


def eval_receipt(scored, stream=None, realtime_tok_s=10.0, bucket_s=streaming.BUCKET_S,
                 tco_device=None, tco_refs=tco.DEFAULT_REFS, tco_kw=None,
                 build=None):
    """One `coreglass/eval/v1` dict from `score_receipts` output plus an optional
    (runs, streaming_rows, skipped, host) host-eval tuple. tco_device adds a
    modeled throughput-per-dollar block over the measured decode tok/s.
    `build` stamps a build-provenance block; an unmerged/dirty build adds the
    banner to `flags` so the receipt cannot pass as mainline evidence."""
    out = dict(scored)
    if build is not None:
        out["provenance"] = {"build": dict(build)}
        banner = build_provenance_banner(build)
        if banner:
            out["provenance"]["banner"] = banner
            out["flags"] = list(out.get("flags") or []) + [banner]
    if stream:
        runs, streaming_rows, skipped, host = stream
        out["host"] = host
        out["host_runs"] = runs
        out["streaming"] = {"prov": "measured", "realtime_tok_s": realtime_tok_s,
                            "bucket_s": bucket_s, "runs": streaming_rows}
        out["skipped"] = list(out.get("skipped") or []) + skipped
        context = _context_integrity(runs)
        if context is not None:
            out["context_integrity"] = context
            if not context["ok"]:
                out["flags"] = list(out.get("flags") or []) + [
                    f"context integrity: {reason}" for reason in context["reasons"]]
        out["output_cap"] = _output_cap(runs)
        if out["output_cap"]["decided"] and out["output_cap"]["at_cap"] == out["output_cap"]["decided"]:
            cap = out["output_cap"]
            out["flags"] = list(out.get("flags") or []) + [
                (f"every scored run hit the output token cap ({cap['at_cap']} of {cap['decided']}): "
                 "raise --gen-tokens, the probe measures truncation, not a full answer")]
    if tco_device is not None:
        refs = tco_refs or tco.DEFAULT_REFS
        tco_rows = []
        if stream:
            for run in runs:
                rate = (run.get("result") or {}).get("decode_tok_s")
                tco_rows.append({"label": run.get("label"), **tco.tco_row(
                    rate, tco_device, refs=refs, **(tco_kw or {}))})
        out["tco"] = tco.tco_receipt(tco_rows, refs=refs, **(tco_kw or {}))
        if not tco_rows:
            out["flags"] = list(out.get("flags") or []) + [
                "--device given but no measured decode_tok_s rows: tco block is empty"]
    if not (out.get("nanoclimb") or {}).get("rows"):
        out["flags"] = list(out.get("flags") or []) + ["no scoreable rows: nanoclimb score is None"]
    return out


def summary_lines(receipt):
    """The short human view (one line per section; '-' when a section is absent)."""
    lines = []
    score = (receipt.get("nanoclimb") or {}).get("score")
    rows = receipt.get("roofline_distance") or []
    lines.append(f"nanoclimb {score if score is not None else '-'}"
                 f" ({len(rows)} scored row{'s' if len(rows) != 1 else ''})")
    worst = max((r for r in rows), key=lambda r: abs(r["distance"]), default=None)
    if worst:
        lines.append(f"roofline distance: worst |y - y*| {abs(worst['distance']):g} {worst['unit']}"
                     f" (y - y* = {worst['distance']:+g} {worst['unit']}, {worst['label']}, {worst['sense']})")
    stream = receipt.get("streaming")
    if stream:
        for run in stream.get("runs") or []:
            rtf = run.get("rtf") or {}
            line = (f"streaming {run.get('label')}: {rtf.get('tokens', 0)} tokens,"
                    f" {rtf.get('buckets', 0)} bucket(s), rtf p50 {rtf.get('rtf_p50')}"
                    f" p95 {rtf.get('rtf_p95')} overall {rtf.get('rtf_overall')}")
            drift = run.get("vram_drift")
            if drift:
                line += (f"; vram drift up +{drift['drift_max_up_gb']} GB,"
                         f" end {drift['drift_end_gb']:+g} GB ({drift['samples']} samples)")
            lines.append(line)
    tco_block = receipt.get("tco")
    if tco_block is not None:
        for row in tco_block.get("rows") or []:
            lines.append(f"tco {tco.summary_line(row)}")
        if not tco_block.get("rows"):
            lines.append("tco -")
    cap = receipt.get("output_cap")
    if cap is not None:
        rate = "not measured" if cap["at_cap_rate"] is None else f"{cap['at_cap_rate']:.1%}"
        line = f"output cap: at-cap {cap['at_cap']} of {cap['decided']} ({rate})"
        mean = cap["stop_success_tokens_mean"]
        cost_runs = cap.get("stop_cost_runs")  # older receipts did not record the sample size
        if mean is not None or cost_runs is not None:
            cost = "not measured" if mean is None else f"{mean:.1f}".removesuffix(".0") + " tok mean"
            line += f", stop-at-success cost {cost}"
            if cost_runs is not None:
                line += f" ({cost_runs} of {cap['stop_runs']} stop runs measured)"
        lines.append(line)
    context = receipt.get("context_integrity")
    if context is not None:
        lines.append("context: limit {} compaction {} injected {} ooc-before-submit {}".format(
            context.get("context_limit") if context.get("context_limit") is not None else "-",
            context.get("compaction_enabled") if context.get("compaction_enabled") is not None else "-",
            context.get("remaining_tokens_injected") if context.get("remaining_tokens_injected") is not None else "-",
            context.get("ooc_before_submit_rate") if context.get("ooc_before_submit_rate") is not None else "-"))
        for reason in context.get("reasons") or []:
            lines.append(f"context integrity: {reason}")
    for skip in receipt.get("skipped") or []:
        lines.append(f"skipped: {skip}")
    return lines
