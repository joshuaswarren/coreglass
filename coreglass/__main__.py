"""coreglass app | build | compare | ingest-lab | xray | eval | live | hosts | doctor | run | phases   (python -m coreglass --help)"""

import argparse
import json
import math
import shutil
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

from . import airgap, app, attunekv, build as builder, cgroup, compare, context_meter, doctor, export, forge_profile, fused_pass, gguf_audit, guards, hawkeye, hf_forensics, ingest, ledger, live, parity, range_health, remote, tco_diff, weights_audit, xray, xray_term
from . import abba_stats, action_loop, agx_mesh, bench_gates, bench_receipt, eval as evaluator, gpu_rpc, tco, float_audit, gate, gguf_inspect, inspect_quant, kernel_attest, kernel_link_audit, kv_cert_probe, kvqsa_probe, locate_error, prefix_cache_probe, dead_scan, metal_nax, mac_thermal, metal_air_cert, model_stats, reg_pressure, repeatability, residual_census, roofline, sharpness, spec_tau, streaming, train_health, verify_ptx, vulkan_stats, weight_axes
from . import ane_binary_point, ane_energy, ane_vision_decode, attn_grad, b_sweep, batch_parity, budget_cdf, cache_place, causal_verify, hard_strata, jitter_race, kernel_roofline, looped_moe, mas_fault, memory_pareto, msl_lint, moe_prune_audit, mtp_audit, quant_pareto, requant_audit, stage_repeat
from . import honeykrisp_bottleneck, mem_cliff, optimizer_facts, physical_bounds, rank_timeline, shader_profile, split_crossover, vk_decode_xray


def build(args):
    r = builder.build(args.bundles, args.out, args.demo, args.png, args.scale, args.anonymize, args.theme)
    print(f"{r['out']}/index.html  ({len(r['frames'])} frames, {r['findings']} findings, bundle {r['digest']})")
    print(r["markdown"] if args.print else f"{r['out']}/summary.md")


def ingest_lab(args):
    bundle = ingest.ingest(args.root, args.host_profile, args.gemv, args.ane, ane_macos_ms=args.ane_macos_ms,
                           ane_label=args.ane_label, ane_host=args.ane_host, ane_id=args.ane_id)
    text = json.dumps(bundle, indent=1)
    if args.out == "-":
        sys.stdout.write(text + "\n")
    else:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        print(f"{args.out}: {', '.join(bundle['sources']) or 'no receipts found'}")


def _abba_stats_cmd(args, parser):
    try:
        report = abba_stats.stats(args.trials, sigma=args.sigma,
                                  advantage=args.advantage, alpha=args.alpha)
    except ValueError as exc:
        parser.error(f"abba-stats: {exc}")
    out = json.dumps(report, indent=1) if args.json else abba_stats.stats_text(report)
    if args.out:
        Path(args.out).write_text(out)
    print(out)
    raise SystemExit(0 if report["ok"] else 1)


def _repeat_cmd(args, parser, tool):
    if args.emit and not Path(args.emit).parent.is_dir():
        parser.error(f"--emit: no directory {Path(args.emit).parent}")
    try:
        if getattr(args, "selftest", False):
            report = repeatability.abab_selftest()
        elif args.negative_control:
            report = repeatability.negative_control(tool)
        elif tool == "spc":
            if not args.path:
                parser.error("give a series JSON, or --negative-control")
            report = repeatability.spc(json.loads(Path(args.path).read_text(encoding="utf-8")),
                                       baseline=args.baseline)
        elif tool == "race-audit":
            if not args.paths:
                parser.error("give one or more ABAB receipts, or --negative-control")
            report = repeatability.race_audit(
                [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.paths],
                threshold=args.threshold, flip_budget=args.flip_budget)
        elif args.samples:
            if args.a or args.b or args.load:
                parser.error("--samples cannot be combined with --a, --b or --load")
            report = repeatability.abab(json.loads(Path(args.samples).read_text(encoding="utf-8")))
        else:
            if not (args.a and args.b and args.load):
                parser.error("give --a, --b and --load, or --samples, or --negative-control")
            if args.metric_regex and not args.better:
                parser.error("--metric-regex needs --better higher|lower")
            report = repeatability.run_abab(
                args.a, args.b, args.load, pairs=args.pairs, warmup=args.warmup,
                metric=args.metric or ("metric" if args.metric_regex else "wall_s"),
                regex=args.metric_regex, better=args.better or "lower", timeout=args.timeout)
        out = json.dumps(report, indent=1, allow_nan=False)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    if args.emit:
        Path(args.emit).write_text(out + "\n", encoding="utf-8")
    print(out if args.json else repeatability.text(report))
    raise SystemExit(0 if report.get("ok", True) else 1)


def _abab_stop_cmd(args, parser):
    """Print the abab-stop verdict; exit 1 when the benchmark has not decided."""
    try:
        report = repeatability.abab_stop(json.loads(Path(args.path).read_text(encoding="utf-8")),
                                         max_pairs=args.max_pairs)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(f"abab-stop: {exc}")
    out = json.dumps(report, indent=1, allow_nan=False)
    if args.emit:
        Path(args.emit).write_text(out + "\n", encoding="utf-8")
    print(out if args.json else repeatability.text(report))
    raise SystemExit(0 if report.get("ok", True) else 1)


def _nothing_read(command, skipped):
    """End with 2 after the report: nothing that was given could be judged, and 0 would tell a gate that all is well."""
    more = f" (and {len(skipped) - 1} more)" if len(skipped) > 1 else ""
    print(f"coreglass {command}: error: nothing to report on. {skipped[0]}{more}", file=sys.stderr)
    raise SystemExit(2)


def _vulkan_decode_cmd(args, parser):
    from . import vulkan_decode

    allowed = {"command", "fn", "paths", "vulkan_decode", "json", "out"}
    if args.paths or any(value != parser.get_default(key) for key, value in vars(args).items() if key not in allowed):
        parser.error("--vulkan-decode cannot be combined with receipt paths or other X-ray options")
    try:
        path = args.vulkan_decode
        report = vulkan_decode.compare(path)
        encoded = json.dumps(report, indent=1, allow_nan=False)
        out = encoded if args.json else vulkan_decode.describe(report)
        if args.out:
            output = Path(args.out)
            with output.open("x", encoding="utf-8") as f:
                f.write(out + "\n")
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(f"vulkan-decode: {exc}")
    print(out)


def _xray_cmd(args, parser):
    metrics = {"drafter_tok_s": args.drafter_tok_s, "ane_resident_bytes": args.ane_resident_bytes}
    metrics = {key: value for key, value in metrics.items() if value is not None}
    if args.matrix_shape and (len(args.paths) != 1 or args.diff or args.validate or args.mlx_markers or
                              args.vulkan_decode or args.facts or metrics):
        parser.error("--matrix-shape requires one cooperative matrix SPIR-V shader")
    if metrics and (len(args.paths) != 1 or args.diff or args.validate or args.mlx_markers or args.vulkan_decode):
        parser.error("--drafter-tok-s and --ane-resident-bytes require one .litertlm file")
    if args.vulkan_decode:
        return _vulkan_decode_cmd(args, parser)
    if args.mlx_memory and not args.mlx_markers:
        parser.error("--mlx-memory requires --mlx-markers")
    if args.mlx_markers and (len(args.paths) != 1 or args.diff):
        parser.error("--mlx-markers requires one raw omarchy-mlx GPU profile")
    if args.mlx_markers and args.facts:
        parser.error("--facts cannot be combined with --mlx-markers")
    if args.attest or args.attest_verify:
        if args.paths or args.diff or args.bundle or args.summary or args.compare or args.ci_gate is not None:
            parser.error("--attest cannot be combined with receipt paths, --diff, --bundle, "
                         "--summary, --compare or --ci-gate")
        try:
            if args.attest_verify:
                doc = json.loads(Path(args.attest_verify).read_text(encoding="utf-8"))
                ok = kernel_attest.check(doc)
                said = "attestation ok" if ok else "attestation failed"
                print(json.dumps({"kind": "attest-verify", "ok": ok, "findings": [] if ok else [said]}, indent=1) if args.json else said)
                raise SystemExit(0 if ok else 1)
            if not args.attest_key:
                parser.error("--attest requires --attest-key")
            doc = kernel_attest.attest(
                kernel_attest.load_profile(Path(args.attest)),
                kernel_attest.load_seed(Path(args.attest_key)),
                only=args.attest_kernel,
            )
        except (kernel_attest.AttestError, OSError, ValueError) as exc:  # ValueError: no JSON, or bytes that are no text
            parser.error(f"attest: {exc}")
        out = json.dumps(doc, indent=1) if args.json else kernel_attest.attest_text(doc)
        if args.out:
            Path(args.out).write_text(out + "\n")
        print(out)
        raise SystemExit(0)
    if args.audit_weights:
        if args.paths or args.diff or args.bundle or args.summary or args.compare or args.ci_gate is not None:
            parser.error("--audit-weights cannot be combined with receipt paths, --diff, --bundle, "
                         "--summary, --compare or --ci-gate")
        try:
            report = weights_audit.audit(args.audit_weights, baseline=args.audit_baseline,
                                         z_min=args.audit_z, cos_abs=args.audit_cos_abs,
                                         cos_z=args.audit_cos_z)
        except weights_audit.AuditError as exc:
            parser.error(f"audit: {exc}")
        if args.audit_emit_manifest:
            Path(args.audit_emit_manifest).write_text(
                json.dumps(weights_audit.manifest(args.audit_weights), indent=1))
        out = json.dumps(report, indent=1) if args.json else weights_audit.audit_text(report)
        if args.out:
            Path(args.out).write_text(out)
        print(out)
        return
    if args.audit_gguf:
        if args.paths or args.diff or args.bundle or args.summary or args.compare or args.ci_gate is not None:
            parser.error("--audit-gguf cannot be combined with receipt paths, --diff, --bundle, "
                         "--summary, --compare or --ci-gate")
        try:
            report, text = gguf_audit.run(args.audit_gguf,
                                          kv_min_bpw=args.audit_kv_min_bpw)
        except gguf_audit.GgufError as exc:
            parser.error(f"audit: {exc}")
        out = json.dumps(report, indent=1) if args.json else text
        if args.out:
            Path(args.out).write_text(out)
        print(out)
        raise SystemExit(0 if report["ok"] else 1)
    if args.audit_range:
        if args.paths or args.diff or args.bundle or args.summary or args.compare or args.ci_gate is not None:
            parser.error("--audit-range cannot be combined with receipt paths, --diff, --bundle, "
                         "--summary, --compare or --ci-gate")
        try:
            doc, text = range_health.run(args.audit_range,
                                         max_probe_bytes=int(args.range_max_mib * 2**20))
        except (range_health.RangeUnsupported, airgap.AirGapBlocked, OSError, ValueError) as exc:
            parser.error(f"audit-range: {exc}")
        out = text if not args.json else json.dumps(doc, indent=1)
        if args.out:
            Path(args.out).write_text(out)
        print(out)
        raise SystemExit(0 if doc["ok"] else 1)
    if args.audit_hf:
        if args.paths or args.diff or args.bundle or args.summary or args.compare or args.ci_gate is not None:
            parser.error("--audit-hf cannot be combined with receipt paths, --diff, --bundle, "
                         "--summary, --compare or --ci-gate")
        try:
            report = hf_forensics.audit(args.audit_hf)
        except (hf_forensics.ForensicsError, airgap.AirGapBlocked) as exc:
            parser.error(f"audit: {exc}")
        out = json.dumps(report, indent=1) if args.json else hf_forensics.audit_text(report)
        if args.out:
            Path(args.out).write_text(out)
        print(out)
        raise SystemExit(0 if report["ok"] else 1)
    if args.vulkan_stats:
        if args.paths or args.diff or args.bundle or args.summary or args.compare or args.ci_gate is not None:
            parser.error("--vulkan-stats cannot be combined with receipt paths, --diff, --bundle, "
                         "--summary, --compare or --ci-gate")
        try:
            report = vulkan_stats.audit(args.vulkan_stats,
                                        workset_bytes=args.workset_bytes,
                                        l3_bytes=args.l3_bytes)
        except (ValueError, OSError) as exc:
            parser.error(f"vulkan-stats: {exc}")
        out = json.dumps(report, indent=1) if args.json else vulkan_stats.audit_text(report)
        if args.out:
            Path(args.out).write_text(out)
        print(out)
        raise SystemExit(0 if report["ok"] else 1)
    if args.metal_air_cert:
        if args.paths or args.diff or args.bundle or args.summary or args.compare or args.ci_gate is not None:
            parser.error("--metal-air-cert cannot be combined with receipt paths, --diff, --bundle, "
                         "--summary, --compare or --ci-gate")
        try:
            report = metal_air_cert.audit(args.metal_air_cert)
        except (metal_air_cert.CertError, OSError) as exc:
            parser.error(f"metal-air-cert: {exc}")
        out = json.dumps(report, indent=1) if args.json else metal_air_cert.audit_text(report)
        if args.out:
            Path(args.out).write_text(out)
        print(out)
        raise SystemExit(0 if report["ok"] else 1)
    if args.stream_float_audit:
        if args.paths or args.diff or args.bundle or args.summary or args.compare or args.ci_gate is not None:
            parser.error("--stream-float-audit cannot be combined with receipt paths, --diff, --bundle, "
                         "--summary, --compare or --ci-gate")
        try:
            report = float_audit.audit(args.stream_float_audit,
                                       include_configs=args.include_configs)
        except (float_audit.AuditError, OSError) as exc:
            parser.error(f"stream-float-audit: {exc}")
        out = json.dumps(report, indent=1) if args.json else float_audit.audit_text(report)
        if args.out:
            Path(args.out).write_text(out)
        print(out)
        raise SystemExit(0 if report["ok"] else 1)
    if args.include_configs:
        parser.error("--include-configs needs --stream-float-audit")
    if args.weight_axes:
        try:
            report = weight_axes.axes(args.weight_axes)
        except (ValueError, OSError, model_stats.StatsError,
                float_audit.AuditError) as exc:
            parser.error(f"weight-axes: {exc}")
        out = json.dumps(report, indent=1) if args.json else weight_axes.axes_text(report)
        if args.out:
            Path(args.out).write_text(out)
        print(out)
        raise SystemExit(0 if report["ok"] else 1)
    if args.context_meter:
        if args.paths or args.diff or args.bundle or args.summary or args.compare or args.ci_gate is not None:
            parser.error("--context-meter cannot be combined with receipt paths, --diff, --bundle, "
                         "--summary, --compare or --ci-gate")
        try:
            report = context_meter.meter(args.context_meter, args.context, args.memory_gb)
        except (ValueError, OSError, model_stats.StatsError, weights_audit.AuditError) as exc:
            parser.error(f"context-meter: {exc}")
        out = json.dumps(report, indent=1) if args.json else context_meter.text(report)
        if args.out:
            Path(args.out).write_text(out)
        print(out)
        raise SystemExit({True: 0, False: 1, None: 2}[report["ok"]])
    if args.superblock_lint:
        try:
            report = weight_axes.superblock_lint(args.superblock_lint)
        except (ValueError, OSError, model_stats.StatsError) as exc:
            parser.error(f"superblock-lint: {exc}")
        out = json.dumps(report, indent=1) if args.json else weight_axes.lint_text(report)
        if args.out:
            Path(args.out).write_text(out)
        print(out)
        raise SystemExit(0 if report["ok"] else 1)
    if args.audit_kernels:
        try:
            report = kernel_link_audit.audit(args.audit_kernels)
        except (ValueError, OSError) as exc:
            parser.error(f"audit-kernels: {exc}")
        out = json.dumps(report, indent=1) if args.json else kernel_link_audit.audit_text(report)
        if args.out:
            Path(args.out).write_text(out)
        print(out)
        raise SystemExit(0 if report["ok"] else 1)
    if args.residual_census:
        try:
            report = residual_census.census(args.residual_census)
        except (ValueError, OSError, model_stats.StatsError,
                float_audit.AuditError) as exc:
            parser.error(f"residual-census: {exc}")
        out = json.dumps(report, indent=1) if args.json else residual_census.census_text(report)
        if args.out:
            Path(args.out).write_text(out)
        print(out)
        raise SystemExit(0 if report["ok"] else 1)
    if args.validate is not None:
        if args.diff or args.paths or args.facts or args.bounds_gate is not None:
            parser.error("--validate takes one saved report or receipt JSON, not receipt "
                         "paths, --facts, --bounds-gate or --diff")
        for flag in ("bundle", "summary"):
            if getattr(args, flag, None):
                parser.error(f"--validate cannot be combined with --{flag}")
        try:
            path = Path(args.validate)
            doc = None if xray.litertlm.is_bundle(path) else json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            parser.error(f"--validate: {exc}")
        from coreglass import xray_schema
        # A saved report is a report; anything else that parses as a receipt goes through
        # the record contract, so both halves of the shape are checkable from the CLI.
        if isinstance(doc, dict) and doc.get("schema") == xray.REPORT_SCHEMA:
            findings = xray_schema.report_findings(doc)
        else:
            try:
                rec = xray.parse(Path(args.validate))
            except Exception as exc:  # noqa: BLE001 — an unparseable file is a finding
                parser.error(f"--validate: cannot parse as a report or receipt: {exc}")
            if rec is None:
                parser.error(f"--validate: unrecognized report or receipt format: {args.validate}")
            findings = xray_schema.receipt_findings(rec)
        out = (json.dumps(xray_schema.summarize(findings), indent=1) if args.json
               else xray_schema.text(findings))
        if args.out:
            Path(args.out).write_text(out)
        print(out)
        raise SystemExit(0 if not xray_schema.has_errors(findings) else 1)
    if args.diff and (args.paths or args.facts):
        parser.error("--diff BEFORE AFTER cannot be combined with receipt paths or --facts")
    ingest_paths = [*args.paths, *(str(p) for p in (args.facts or []))]
    if not args.diff and not ingest_paths:
        parser.error("receipt paths, --facts, or --diff BEFORE AFTER required "
                     "(`coreglass doctor` lists what this machine can capture)")
    if args.compare and not args.diff:
        parser.error("--compare only applies to --diff")
    if args.ci_gate is not None and not args.diff:
        parser.error("--ci-gate only applies to --diff")
    if args.counter_gate is not None and not args.diff:
        parser.error("--counter-gate only applies to --diff")
    if args.bounds_gate is not None and args.diff:
        parser.error("--bounds-gate applies to a report, not --diff")
    if args.ci_gate is not None and \
            not (math.isfinite(args.ci_gate) and args.ci_gate >= 0):
        parser.error("--ci-gate must be a finite non-negative percent")
    if args.diff and args.tco_ref:
        parser.error("--tco-ref applies to a report, not --diff: a diff compares its two measured sides")
    if len(args.device or []) > (2 if args.diff else 1):
        parser.error("--device takes one name for a report; with --diff one name for both sides, "
                     "or two: BEFORE then AFTER")
    tco_kw = {"amort_hours": args.amortization_hours, "usd_per_kwh": args.usd_per_kwh}
    if args.diff:
        report = None
        if args.bundle or args.summary or args.json:
            parser.error("--diff cannot be combined with --bundle, --summary or --json")
        for side in args.diff:
            if not Path(side).is_file():
                parser.error(f"--diff: no such file: {side}")
        before = xray.load_report(args.diff[0])
        after = xray.load_report(args.diff[1])
        for side, report_d in (("before", before), ("after", after)):
            if not report_d["attribution"] and report_d.get("skipped"):
                reasons = "; ".join(s.get("error", "?") for s in report_d["skipped"])
                parser.error(f"--diff {side}: no attribution rows parsed ({reasons})")
        with xray.reading(*args.diff):  # a saved report that was cut or edited fails in here
            try:
                d = xray.diff(before, after, args.top, tco_kw=tco_kw,
                              devices=(args.device[0], args.device[-1]) if args.device else None)
            except ValueError as exc:
                parser.error(str(exc))
            out = xray.diff_markdown(d) if args.compare else json.dumps(parity.strict(d), indent=1, allow_nan=False)
            failed = []
            worst = xray.diff_gate(d) if args.ci_gate is not None else None
            if worst and worst[0] > args.ci_gate:
                pct, row = worst
                failed.append(f"ci-gate: '{xray.diff_label(row)}' regressed "
                              f"{pct:.1f}% of its {row.get('unit')} baseline "
                              f"(threshold {args.ci_gate}%)\n")
            if args.counter_gate is not None:
                why = xray.counter_gate_failure(d, args.counter_gate)
                if why:
                    failed.append(f"counter-gate: {why}\n")
        if failed:
            if args.out:
                Path(args.out).write_text(out)
            print(out)
            sys.stderr.write("".join(failed))
            raise SystemExit(3)
    else:
        try:
            options = dict(device=args.device[0] if args.device else None, refs=args.tco_ref,
                           tco_kw=tco_kw, bounds_gap=args.bounds_gate)
            if args.mlx_markers:
                report = xray.ingest_mlx_phases(args.paths[0], args.mlx_markers, args.mlx_memory, **options)
            else:
                report = xray.ingest(ingest_paths, litertlm_metrics=metrics, matrix_shape=args.matrix_shape, **options)
        except ValueError as exc:
            parser.error(str(exc))
        if len(report["skipped"]) != len(ingest_paths) and not xray.judges_to_a_row(report):
            reasons = "; ".join(f"{s['src']}: {s['error']}" for s in report["skipped"])
            # exit-code parity with the app ingest endpoint, which refuses a receipt that
            # judges to no row; a report is not written for it. Everything skipped still
            # ends with 2 at the bottom, as the app's tools runner does.
            raise SystemExit(f"not a parseable xray receipt: {reasons or ', '.join(ingest_paths)}")
        if args.bundle:
            Path(args.bundle).write_text(json.dumps(xray.to_bundle(report), indent=1))
        if args.summary:
            out = json.dumps(xray.summarize(report, args.top), indent=1)
        else:
            if args.json:
                out = json.dumps(report, indent=1)
            elif args.term or (sys.stdout.isatty() and not args.out):
                out = xray_term.render(report, args.top, shutil.get_terminal_size((100, 24)).columns)
            else:
                out = xray.markdown(report)
    if args.out:
        Path(args.out).write_text(out)
        if report is None:
            print(f"{args.out}: diff of {len(before['attribution'])} x {len(after['attribution'])} "
                  f"attribution rows")
        else:
            print(f"{args.out}: {len(report['attribution'])} attribution rows, "
                  f"{len(report['headroom'])} headroom rows, "
                  f"{len(report['timeline'])} timeline rows, {len(report['compile'])} compile rows, "
                  f"{len(report['tools'])} receipts")
    else:
        sys.stdout.write(out if out.endswith("\n") else out + "\n")
    if report is not None and len(report["skipped"]) == len(ingest_paths):
        _nothing_read("xray", [f"{s['src']}: {s['error']}" for s in report["skipped"]])
    if report is not None and args.bounds_gate is not None:
        gate = report.get("bounds_gate") or physical_bounds.gate_report(report, gap_threshold=args.bounds_gate)
        if why := physical_bounds.bounds_gate_failure(gate):
            sys.stderr.write(why + "\n")
            raise SystemExit(3)


def _preflight_cmd(args):
    """Save the machine-readable receipt before returning a failing gate status."""
    status = 0
    try:
        if args.command == "roofline":
            context_given = args.context is not None and args.context != roofline.DEFAULT_CONTEXT
            if args.list:
                if context_given or any(v is not None for v in (args.flops, args.bytes, args.measured_ms, args.stages,
                                                                args.emit, args.model)):
                    args.parser.error("--list takes only --json")
                devices = {k: roofline.load_profile(k) for k in roofline.profiles()}
                print(json.dumps(devices, indent=1) if args.json else
                      "\n".join(f"{k}: {p['name']} ({p['tensor_gemm_dtype']})" for k, p in devices.items()))
                return
            profile = roofline.load_profile(args.gpu)
            if args.model is not None:
                if any(v is not None for v in (args.flops, args.bytes, args.measured_ms, args.stages)):
                    args.parser.error("--model replaces --flops/--bytes/--measured-ms/--stages")
                stats = model_stats.model_stats(args.model)
                report = roofline.model_bounds(profile, stats, context=args.context if context_given else roofline.DEFAULT_CONTEXT)
                message = roofline.describe_model(report)
            else:
                if context_given:
                    args.parser.error("--context only applies to --model")
                report = roofline.calculate(profile, args.flops, args.bytes, stages=args.stages,
                                            measured_ms=args.measured_ms)
                chip = report["profile"]["name"]
                precision = profile.get("tensor_gemm_dtype", "precision unspecified")
                message = (f"{chip} ({precision}): modeled {report['bound']} limit, "
                           f"{report['ceiling_tflops']:.6g} TFLOP/s ceiling, {report['floor_ms']:.6g} ms floor\n"
                           f"Intensity {report['arithmetic_intensity']:.6g} FLOP/B, "
                           f"ridge {report['ridge_flops_per_byte']:.6g} FLOP/B")
                if args.measured_ms is not None:
                    message += f"\nMeasured {args.measured_ms:g} ms, speedup ceiling {report['speedup_ceiling']:.4g}x"
        elif args.command == "verify-ptx":
            log = args.ptxas_log
            report = verify_ptx.verify(args.path.read_text(), str(args.path),
                                       ptxas_log=log.read_text() if log else None, log_path=str(log))
            message = "\n".join(f"{f['file']}:{f['line']} {f['rule']}: {f['detail']}"
                                for f in report["findings"]) or "verify-ptx: clean"
            status = 0 if report["ok"] else 1
        elif args.command == "gate":
            report = (gate.null_calibration_run(args.case) if args.null_calibration
                      else gate.run(args.case))
            message = gate.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "inspect-quant":
            report = inspect_quant.inspect(args.path)
            lines = [f["tensor"] + " " + f["rule"] + ": " + f["detail"]
                     for f in report["findings"]]
            message = "\n".join(lines) or "inspect-quant: clean"
            status = 0 if report["ok"] else 1
        elif args.command == "inspect-gguf":
            try:
                report = gguf_inspect.inspect(args.path)
            except gguf_inspect.InspectError as exc:
                args.parser.error(str(exc))
            lines = [f"{f.get('rule')}: {f['detail']}" for f in report["findings"]]
            canary = report["rmsnorm_canary"]
            lines.insert(0, canary["detail"])
            if header := report["header"]:
                part, parts = header.get("part", (1, 1))
                lines.append(f"{Path(header['file']).name}: {header['tensors']} tensors, {header['metadata_keys']} metadata "
                             f"keys, {len(report['findings']) or 'no'} finding{'' if len(report['findings']) == 1 else 's'}"
                             + (f"; part {part} of {parts}, the other parts were not read" if parts > 1 else ""))
            message = "\n".join(lines)
            status = 0 if report["ok"] else 1
        elif args.command == "kv-cert-probe":
            report = kv_cert_probe.inspect(args.path)
            message = kv_cert_probe.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "attunekv":
            report = attunekv.inspect(args.path, demo=args.demo, with_sweep=args.sweep,
                                      recompute_fraction=args.recompute,
                                      retention_fraction=args.retention, retention_score=args.score)
            message = attunekv.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "kvqsa-probe":
            report = kvqsa_probe.inspect(args.path)
            message = kvqsa_probe.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "prefix-cache-probe":
            report = prefix_cache_probe.inspect(args.path)
            message = prefix_cache_probe.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "dead-scan":
            report = dead_scan.inspect(args.path, near_rms=args.near_rms,
                                       fail_pct=args.fail_pct,
                                       near_fail_pct=args.near_fail_pct)
            message = dead_scan.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "metal-nax":
            report = metal_nax.inspect(args.path)
            message = metal_nax.describe(report)
            status = 0
        elif args.command == "train-health":
            report = train_health.inspect(args.path)
            message = train_health.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "agx-stats":
            report = agx_mesh.shader_stats(args.path, expect=args.expect)
            message = agx_mesh.describe_shaders(report)
            status = 0 if report["ok"] else 1
        elif args.command == "comm-trace":
            report = agx_mesh.comm_report(args.traces)
            message = agx_mesh.describe_comm(report)
        elif args.command == "bench-receipt":
            report = bench_receipt.inspect(args.path)
            message = bench_receipt.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "ane-binary-point":
            report = ane_binary_point.inspect(args.path, use=args.use, max_error=args.max_error)
            message = ane_binary_point.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "attn-grad":
            report = attn_grad.inspect(args.path, tol=args.tol)
            message = attn_grad.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "b-sweep":
            if (args.path is None) == (args.probe is None):
                raise ValueError("give either a receipt or --probe K")
            if args.probe is None and args.dtype:
                raise ValueError("--dtype goes with --probe; a receipt names the dtype of each case")
            if args.probe is not None:
                report = b_sweep.probe(args.probe, args.dtype or "fp32")
                message = json.dumps(report, indent=1)
            else:
                report = b_sweep.inspect(args.path)
                message = b_sweep.describe(report)
                status = 0 if report["ok"] else 1
        elif args.command == "ane-energy":
            if (args.path is None) == (args.host is None):
                raise ValueError("give either a receipt or --host")
            if args.host is None and (args.run or args.save or args.seconds is not None):
                raise ValueError("--seconds, --run and --save go with --host")
            if args.host is None:
                receipt = json.loads(args.path.read_text())
            else:
                if args.save and (args.save.is_dir() or not args.save.parent.is_dir()):
                    raise ValueError(f"--save: {args.save} is not a file path that can be written")
                receipt = ane_energy.capture(args.host, 5.0 if args.seconds is None else args.seconds, args.run)
                if args.save:
                    args.save.write_text(json.dumps(receipt, indent=1) + "\n")
            report = ane_energy.check(receipt, expect_ane=args.expect_ane)
            message = ane_energy.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "ane-vision-decode":
            report = ane_vision_decode.inspect(args.path, budget_ms=args.budget_ms)
            message = ane_vision_decode.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "batch-parity":
            report = batch_parity.inspect(args.path, tol=args.tol_nats)
            message = batch_parity.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "requant-audit":
            report = requant_audit.inspect(args.path, blocks=args.blocks, resident_bytes=args.resident_bytes,
                                           before=args.before)
            message = requant_audit.describe(report)
            status = 0 if report["ok"] else 1
        elif args.command == "sharpness":
            report = sharpness.inspect(args.model, args.texts)
            message = sharpness.describe(report)
        else:
            report = locate_error.locate(json.loads(args.reference.read_text()), json.loads(args.candidate.read_text()),
                                         atol=args.atol, rtol=args.rtol)
            message = locate_error.describe(report)
            if not report["ok"] and args.fail_on_regression:
                status = 3
        payload = json.dumps(report, indent=1, allow_nan=False)  # also for the text, which must end like --json
        if args.emit:
            args.emit.write_text(payload + "\n")
        print(payload if args.json else message)
    except (OSError, ValueError, OverflowError, RecursionError, model_stats.StatsError, gguf_inspect.InspectError,
            float_audit.AuditError, weights_audit.AuditError) as exc:  # RecursionError: JSON that is nested too deep to read
        args.parser.error(str(exc))
    if status:
        raise SystemExit(status)


def _gpu_rpc_cmd(args):
    def write(reply):
        sys.stdout.write(reply)
        sys.stdout.flush()

    try:
        gpu_rpc.serve(args.capture, sys.stdin, write)
    except (OSError, ValueError) as exc:
        args.parser.error(str(exc))


def _emit_report(args, parser, make, describe):
    """Run one report command: print it, write ``--emit``, exit 1 when it has a finding."""
    if args.emit and (args.emit.is_dir() or not args.emit.parent.is_dir()):
        parser.error(f"--emit: {args.emit} is not a file path that can be written")
    try:
        report = make()
        out = json.dumps(report, indent=1, allow_nan=False)
    except (OSError, ValueError, OverflowError, RecursionError, airgap.AirGapBlocked) as exc:  # LintError and JSONDecodeError are ValueErrors
        parser.error(str(exc))
    if args.emit:
        args.emit.write_text(out + "\n", encoding="utf-8")
    print(out if args.json else describe(report))
    raise SystemExit(0 if report["ok"] else 1)


def _check_specs(args, parser):
    """Check the spec pack, and an evidence file against it: print the report, exit 1 when it has a violation."""
    from . import spec_check

    try:
        report = spec_check.check(args.specs, args.evidence)
        out = json.dumps(report, indent=2)
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))
    print(out if args.json else spec_check.describe(report))
    raise SystemExit(0 if report["ok"] else 1)


def _define(text):
    name, eq, value = text.partition("=")
    if not name.isidentifier() or not eq:
        raise argparse.ArgumentTypeError("expected NAME=VALUE")
    return name, value


def _whole_numbers(text):
    """``1-8``, ``1024,32768`` or a mix, as a sorted tuple."""
    out = set()
    for part in text.split(","):
        low, dash, high = part.partition("-")
        if not low.strip().isdigit() or (dash and not high.strip().isdigit()):
            raise argparse.ArgumentTypeError(f"{text!r} is not a list like 1-8 or 1024,32768")
        out.update(range(int(low), int(high if dash else low) + 1))
    if not out or min(out) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} holds no numbers above 0")
    return tuple(sorted(out))


def _fused_sweeps(args, parser):
    """The sweeps of one ``fused-pass`` call: read from files, measured, or modeled."""
    if args.fused_cmd == "report":
        return [doc for path in args.sweeps for doc in fused_pass.load(path)]
    grid = {"drafts": args.drafts, "requests": args.requests, "contexts": args.contexts, "proposal": args.proposal}
    if args.fused_cmd == "model":
        try:
            stats = model_stats.model_stats(args.model)
        except (model_stats.StatsError, weights_audit.AuditError) as exc:
            raise ValueError(str(exc)) from None
        tau = fused_pass.tau_curve(fused_pass.load(args.tau)) if args.tau else None
        return [fused_pass.model_sweep(roofline.load_profile(d), stats, tau=tau, **grid)
                for d in args.device or roofline.profiles()]
    if args.out.is_dir() or not args.out.parent.is_dir():
        parser.error(f"--out: {args.out} is not a file path that can be written")

    def save(sweep):
        args.out.write_text(json.dumps(sweep, indent=1) + "\n", encoding="utf-8")
        last = sweep["cells"][-1]
        print(f"measured context {last['context']}, b_req {last['b_req']}", file=sys.stderr)

    return [fused_pass.run(args.cmd, args.device, args.model, passes=args.passes, baseline=args.baseline, save=save,
                           recurrent_layers=args.recurrent_layers, timeout=args.timeout, **grid)]


def _jitter_report(args, parser):
    if args.samples:
        if args.cmd or args.control:
            parser.error("--samples cannot be combined with --cmd or --control")
        return jitter_race.inspect(args.samples)
    if not args.cmd:
        parser.error("give --cmd, or --samples")
    return jitter_race.verify(args.cmd, args.control, runs=args.runs, delay_ns=args.delay_ns, first_seed=args.seed,
                              regex=args.output_regex, timeout=args.timeout)


def _kernel_roofline_parser(sub):
    kr = sub.add_parser("kernel-roofline", help="profile GPU dispatches against calibrated compute and DRAM roofs, "
                                               "with occupancy, register residency and stalls")
    kr.add_argument("path", type=Path, metavar="CAPTURE.json", help="a coreglass/kernel-roofline/v1 capture")
    kr.add_argument("--json", action="store_true", help="print the JSON report")
    kr.add_argument("--emit", type=Path, metavar="REPORT.json", help="also write the JSON report for coreglass xray")
    kr.set_defaults(fn=lambda a: _emit_report(a, kr, lambda: kernel_roofline.inspect(a.path), kernel_roofline.describe))


def _physical_bounds_report(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(doc, dict) and doc.get("schema") == rank_timeline.SCHEMA:
        doc = {**doc, "schema": physical_bounds.SCHEMA, "collectives": rank_timeline.collective_bound_inputs(doc)}
    return physical_bounds.analyze(doc)


def _vk_decode_xray_cmd(args, parser):
    if args.emit and (args.emit.is_dir() or not args.emit.parent.is_dir()):
        parser.error(f"--emit: {args.emit} is not a file path that can be written")
    try:
        report = vk_decode_xray.inspect_inputs(
            args.inputs,
            baseline=args.baseline,
            references=args.reference,
            gpu=args.gpu,
            bw_gbs=args.bw_gbs,
            peak_tflops=args.peak_tflops,
            tau_us=args.tau_us,
            model_path=args.model,
            context=args.context,
            active_bytes_gb=args.active_bytes_gb,
            tokens=args.tokens,
        )
        out = json.dumps(report, indent=1, allow_nan=False)
    except (OSError, ValueError, OverflowError, RecursionError, airgap.AirGapBlocked) as exc:
        parser.error(str(exc))
    if args.emit:
        args.emit.write_text(out + "\n", encoding="utf-8")
    if args.json:
        print(out)
    elif args.markdown:
        print(vk_decode_xray.render_markdown(report))
    else:
        print(vk_decode_xray.describe(report))
    raise SystemExit(0 if report["ok"] else 1)


def _vk_decode_xray_parser(sub):
    vkd = sub.add_parser(
        "vk-decode-xray",
        help="automated omarchy-mlx vs SandRunes / TensorFold Vulkan decode bottleneck breakdown and "
             "Trace-vs-Physical-Bound report; exit 1 on findings",
    )
    vkd.add_argument(
        "inputs", nargs="*", metavar="INPUT",
        help="a coreglass/vk-decode-xray-input/v1 manifest JSON, or one or more ENGINE=PATH / PATH "
             "trace files (first is baseline, rest are references)",
    )
    vkd.add_argument(
        "--baseline", metavar="ENGINE=PATH",
        help="baseline decode trace or benchmark receipt (for example omarchy-mlx=profile.ndjson)",
    )
    vkd.add_argument(
        "--reference", action="append", default=[], metavar="ENGINE=PATH",
        help="reference decode trace or benchmark receipt to compare against (repeatable, for example "
             "sandrunes=sandrune-prof.log or tensorfold=vulkan-tf.log)",
    )
    vkd.add_argument(
        "--gpu", metavar="PROFILE",
        help="hardware calibration profile name (m5-max, m2-max, m1-pro, m1-ultra, rx9070, ...) or JSON path",
    )
    vkd.add_argument(
        "--bw-gbs", type=float, metavar="GB_S",
        help="override hardware sustained DRAM bandwidth roof in GB/s",
    )
    vkd.add_argument(
        "--peak-tflops", type=float, metavar="TFLOPS",
        help="override hardware peak compute roof in TFLOP/s",
    )
    vkd.add_argument(
        "--tau-us", type=float, metavar="US",
        help="per-dispatch Vulkan launch/submission floor in microseconds for launch-tax bounding",
    )
    vkd.add_argument(
        "--model", type=Path, metavar="MODEL",
        help="GGUF file or safetensors model directory for zero-GPU per-token active byte and FLOP floors",
    )
    vkd.add_argument(
        "--context", type=int, metavar="TOKENS",
        help="decode context length for KV cache traffic when --model is set (default 8192)",
    )
    vkd.add_argument(
        "--active-bytes-gb", type=float, metavar="GB",
        help="explicit active bytes read per decoded token in GB when no --model header is supplied",
    )
    vkd.add_argument(
        "--tokens", type=int, metavar="N",
        help="generated decode token count for normalizing window-level traces to ms/token",
    )
    vkd.add_argument(
        "--markdown", action="store_true",
        help="print the shareable Markdown breakdown instead of compact terminal text",
    )
    vkd.add_argument("--json", action="store_true", help="print the JSON report")
    vkd.add_argument("--emit", type=Path, metavar="REPORT.json", help="also write the JSON report for coreglass xray")
    vkd.set_defaults(fn=lambda a: _vk_decode_xray_cmd(a, vkd))
def _vk_bottleneck_parser(sub):
    vb = sub.add_parser("vk-bottleneck", help="Honeykrisp / Vulkan shader & pipeline-stat + Trace-vs-Physical-Bound "
                                              "automatic bottleneck report (M5 Max / Apple Silicon & cross-vendor "
                                              "Vulkan tuning); exit 1 on findings")
    vb.add_argument("paths", nargs="+", type=Path, metavar="RECEIPT",
                    help="Vulkan/Honeykrisp trace or compiler-stat file(s): MLX_OMARCHY_GPU_PROFILE NDJSON, "
                         "GGML_VK_PERF_LOGGER, GGML_VK_PIPELINE_STATS, Fossilize CSV, AGX_MESA_DEBUG=shaderdb, "
                         "RADV_DEBUG=shaderstats, INTEL_DEBUG=cs, HK_FRAME_ANATOMY, or vulkan-trace/1")
    vb.add_argument("--gpu", "--profile", metavar="PROFILE",
                    help="calibrated GPU key (e.g. m5-max, m1-ultra, rx9070, b60) or Proofline .json file; "
                         "auto-detected from receipt device metadata when omitted")
    vb.add_argument("--gpu-cores", type=_positive_int, metavar="N",
                    help="override GPU core / compute-unit count for grid-starvation analysis")
    vb.add_argument("--model", type=Path, metavar="MODEL",
                    help="optional GGUF file, safetensors dir, or GLM-5 config.json for zero-GPU model roofline ceilings")
    vb.add_argument("--context", type=_positive_int, default=roofline.DEFAULT_CONTEXT, metavar="TOKENS",
                    help=f"with --model: context length for KV/prefill roofline ceilings (default {roofline.DEFAULT_CONTEXT})")
    vb.add_argument("--top", type=_positive_int, default=10, metavar="N",
                    help="maximum rows per ranked bottleneck/kernel/shader table (default %(default)s)")
    vb.add_argument("--json", action="store_true", help="print the JSON report (coreglass/vk-bottleneck/v1)")
    vb.add_argument("--emit", type=Path, metavar="REPORT.json", help="also write the JSON report for coreglass xray")
    vb.set_defaults(fn=lambda a: _emit_report(
        a, vb,
        lambda: honeykrisp_bottleneck.inspect(a.paths, gpu=a.gpu, gpu_cores=a.gpu_cores,
                                              model=a.model, context=a.context, top=a.top),
        honeykrisp_bottleneck.describe))


def _physical_bounds_parser(sub):
    pb = sub.add_parser("physical-bounds", help="check collective trace attribution, device roofline, TP swizzle padding, "
                                              "and GPU vs wall-clock repeat jitter; exit 1 on findings")
    pb.add_argument("path", type=Path, metavar="PROFILE.json",
                    help="a coreglass/physical-bounds/v1 profile or coreglass/rank-trace/v1 per-rank trace")
    pb.add_argument("--json", action="store_true", help="print the JSON report")
    pb.add_argument("--emit", type=Path, metavar="REPORT.json", help="also write the JSON report for coreglass xray")
    pb.set_defaults(fn=lambda a: _emit_report(a, pb, lambda: _physical_bounds_report(a.path), physical_bounds.describe))


def _mem_cliff_parser(sub):
    mc = sub.add_parser("mem-cliff", help="per-kernel DRAM saturation vs the peak roof, estimated L2/SLC hit rates, "
                                          "and the working-set cliff; exit 1 on findings")
    mc.add_argument("path", type=Path, metavar="PROFILE.json", help="a coreglass/mem-trace/v1 profile")
    mc.add_argument("--json", action="store_true", help="print the JSON report")
    mc.add_argument("--emit", type=Path, metavar="REPORT.json", help="also write the JSON report for coreglass xray")
    mc.set_defaults(fn=lambda a: _emit_report(a, mc, lambda: mem_cliff.inspect(a.path), mem_cliff.describe))


def _rank_timeline_cmd(args, parser):
    """`rank-timeline`: the JSON report contract of _emit_report, plus a --svg timeline export."""
    for field, opt in (("--emit", args.emit), ("--svg", args.svg)):
        if opt and (opt.is_dir() or not opt.parent.is_dir()):
            parser.error(f"{field}: {opt} is not a file path that can be written")
    try:
        report = rank_timeline.inspect(args.path)
        out = json.dumps(report, indent=1, allow_nan=False)
        image = rank_timeline.render_svg(report)
    except (OSError, ValueError, OverflowError, RecursionError, airgap.AirGapBlocked) as exc:
        parser.error(str(exc))
    if args.emit:
        args.emit.write_text(out + "\n", encoding="utf-8")
    if args.svg:
        args.svg.write_text(image + "\n", encoding="utf-8")
    print(out if args.json else rank_timeline.describe(report))
    raise SystemExit(0 if report["ok"] else 1)


def _rank_timeline_parser(sub):
    rt = sub.add_parser("rank-timeline", help="per-rank compute/collective/host-stall timeline of a multi-GPU trace: "
                                              "rank-stagger vs byte-floor decomposition, JSON and SVG export; "
                                              "exit 1 on findings")
    rt.add_argument("path", type=Path, metavar="TRACE.json", help="a coreglass/rank-trace/v1 per-rank trace")
    rt.add_argument("--json", action="store_true", help="print the JSON report")
    rt.add_argument("--emit", type=Path, metavar="REPORT.json", help="also write the JSON report for coreglass xray")
    rt.add_argument("--svg", type=Path, metavar="TIMELINE.svg", help="write the per-rank timeline as SVG")
    rt.set_defaults(fn=lambda a: _rank_timeline_cmd(a, rt))


def _looped_moe_parser(sub):
    """`looped-moe` (Workbook #374 direction)."""
    lm = sub.add_parser("looped-moe", help="looped-MoE candidate vs baseline: the graph-baseline guard, prefill "
                                           "amortization, and loop-count NLL monotonicity; exit 1 on findings")
    lm.add_argument("path", type=Path, metavar="RUNS.json",
                    help='{"baseline": RUN, "candidate": RUN, "prompt_tokens": N} with RUN = {"name", "execution", '
                         '"prefill_s", "decode_s_per_token", "loop_count", "nll_by_loop" (candidate)}')
    lm.add_argument("--json", action="store_true", help="print the JSON receipt")
    lm.add_argument("--emit", type=Path, metavar="RECEIPT.json", help="also write the JSON receipt")
    lm.set_defaults(fn=lambda a: _emit_report(a, lm, lambda: looped_moe.inspect(a.path), looped_moe.describe))


def _moe_prune_audit_parser(sub):
    """Audit a pruned model's per-domain evaluation counts."""
    mp = sub.add_parser("moe-prune-audit", help="pruned-MoE audit: OOD <think> loop rate, off-diagonal domain drop, "
                                                "and raw-vs-calibrated logit offset of a carved cartridge's eval "
                                                "counts; exit 1 on findings")
    mp.add_argument("path", type=Path, nargs="?", metavar="EVAL.json",
                    help='{"model": NAME, "domains": [NAME, ...], "arms": [ARM, ...]} with per-domain '
                         '{"prompts": N, "solved": N, "solved_cal": N, "think_loop": N, "chance": P} cells')
    mp.add_argument("--loop-max", type=float, default=moe_prune_audit.LOOP_MAX, metavar="SHARE",
                    help="share of prompts that may end in an unclosed <think> loop (default %(default)s)")
    mp.add_argument("--drop-min", type=float, default=moe_prune_audit.DROP_MIN, metavar="POINTS",
                    help="points an off-diagonal cell may fall below the arm's home score (default %(default)s)")
    mp.add_argument("--cal-gap", type=float, default=moe_prune_audit.CAL_GAP, metavar="POINTS",
                    help="raw -> calibrated gain that makes a headline calibration-dependent (default %(default)s)")
    mp.add_argument("--negative-control", action="store_true",
                    help="run the built-in known-bad and honest receipts; exit 1 if one is misjudged")
    mp.add_argument("--json", action="store_true", help="print the JSON receipt")
    mp.add_argument("--emit", type=Path, metavar="RECEIPT.json", help="also write the JSON receipt")

    def run(a):
        if a.negative_control:
            report = repeatability.negative_control("moe-prune-audit")
            print(json.dumps(report, indent=1, allow_nan=False) if a.json else repeatability.text(report))
            raise SystemExit(0 if report["ok"] else 1)
        if not a.path:
            mp.error("give an eval receipt, or --negative-control")
        _emit_report(a, mp, lambda: moe_prune_audit.inspect(a.path, loop_max=a.loop_max, drop_min=a.drop_min,
                                                            cal_gap=a.cal_gap),
                     moe_prune_audit.describe)

    mp.set_defaults(fn=run)


def _optimizer_facts_parser(sub):
    facts = sub.add_parser("optimizer-facts", help="explain optimizer refusals by kernel, pass and site, and compare "
                                                  "compiler captures (Workbook #389)")
    facts.add_argument("--facts", required=True, type=Path, metavar="FACTS.json",
                       help="read a Coreglass optimizer-facts/v1 or native FTLC facts.json capture")
    facts.add_argument("--baseline", type=Path, metavar="BEFORE.json",
                       help="compare against a capture from the same producer")
    facts.add_argument("--include-runtime", action="store_true",
                       help="for native FTLC facts.json captures: include runtime standard-library functions")
    facts.add_argument("--json", action="store_true", help="print the JSON receipt")
    facts.add_argument("--emit", type=Path, metavar="RECEIPT.json", help="also write the JSON receipt")
    facts.set_defaults(fn=lambda a: _emit_report(
        a, facts, lambda: optimizer_facts.inspect(a.facts, a.baseline, include_runtime=a.include_runtime),
        optimizer_facts.describe))


def _budget_parser(sub):
    """`budget-cdf` (Workbook #331)."""
    bc = sub.add_parser("budget-cdf", help="attempts solved within a token budget, for two models, with a guard for task "
                                           "subsets that change who leads (Workbook #331); exit 1 on findings")
    bc.add_argument("path", type=Path, metavar="ATTEMPTS.json",
                    help='{"arms": [BASE, CANDIDATE], "attempts": [{"setting", "task", "arm", "solved", "tokens"}]}')
    bc.add_argument("--budget", type=_positive_float, action="append", metavar="TOKENS",
                    help="budget to compare at; repeat for more (default: \"budgets\" of the file, else the quartiles)")
    bc.add_argument("--json", action="store_true", help="print the JSON receipt")
    bc.add_argument("--emit", type=Path, metavar="RECEIPT.json", help="also write the JSON receipt")
    bc.set_defaults(fn=lambda a: _emit_report(a, bc, lambda: budget_cdf.inspect(a.path, a.budget), budget_cdf.describe))


def _tensor_xray_parser(sub):
    from . import tensor_xray

    tx = sub.add_parser("tensor-xray", help="inspect Hugging Face weight headers and compare small tensor prefixes")
    tx.add_argument("repo", metavar="OWNER/REPO", help="Hugging Face model repository")
    tx.add_argument("file", metavar="FILE", help="repo-relative .safetensors, .safetensors.index.json or .gguf file")
    tx.add_argument("--revision", default="main", help="source revision (default: %(default)s); pin a commit for repeatability")
    tx.add_argument("--against", metavar="REV", help="compare with this revision")
    tx.add_argument("--against-repo", metavar="OWNER/REPO", help="with --against, use a different repo")
    tx.add_argument("--against-file", metavar="FILE", help="with --against, use a different file")
    tx.add_argument("--tensor", metavar="NAME", help="sample this tensor's prefix; omit for header-only inspection")
    tx.add_argument("--against-tensor", metavar="NAME", help="with --against, align the sample to this same-shape tensor")
    tx.add_argument("--sample-values", type=_positive_int, default=tensor_xray.DEFAULT_SAMPLE, metavar="N",
                    help="maximum values in the prefix, rounded down to whole quantization blocks (default: %(default)s)")
    tx.add_argument("--json", action="store_true", help="print the JSON report")
    tx.add_argument("--emit", type=Path, metavar="REPORT.json", help="also write the JSON report")
    tx.set_defaults(fn=lambda a: _emit_report(a, tx, lambda: tensor_xray.inspect(
        a.repo, a.file, revision=a.revision, against=a.against, against_repo=a.against_repo, against_file=a.against_file,
        tensor=a.tensor, against_tensor=a.against_tensor, sample_values=a.sample_values), tensor_xray.describe))


def _compression_parsers(sub):
    """`hard-strata` and `mtp-audit` (Workbooks #333 and #338)."""
    hs = sub.add_parser("hard-strata", help="does a mean score hide a loss on hard reasoning? Compares each stratum of "
                                            "benchmarks with the whole set (Workbook #333); exit 1 on findings")
    hs.add_argument("path", type=Path, metavar="SCORES.json",
                    help='{"arms": [BASE, CANDIDATE, ...], "benchmarks": [{"benchmark", "stratum", "scores"}]}')
    hs.add_argument("--floor", type=_positive_float, metavar="F",
                    help=f"share of the base's score that every stratum must keep (default {hard_strata.FLOOR})")
    ma = sub.add_parser("mtp-audit", help="did an export drop the multi-token-prediction (MTP) head, is the head of a GGUF "
                                          "file the published one, and does a llama-server command draft with it? "
                                          "(Workbooks #333 and #338); exit 1 on findings")
    ma.add_argument("path", type=Path, nargs="?", metavar="MODEL",
                    help="safetensors model directory, or a .gguf file. Without it, --url is the model")
    ma.add_argument("--parent", type=Path, metavar="ORIGINAL",
                    help="the model it was made from; finds a head that was removed together with its config entry")
    ma.add_argument("--url", metavar="URL",
                    help="http(s) address of the .gguf file as it was published. It is read with Range requests: the "
                         "header and the first bytes of some head tensors, never the file. With MODEL, a head that is "
                         "not the published one is a finding")
    ma.add_argument("--block", type=_non_negative_int, metavar="N",
                    help="number of the GGUF block that holds the head (blk.N.*), for a file whose head tensors are not "
                         "named nextn or mtp")
    ma.add_argument("--fingerprint", action="store_true",
                    help="also print the fingerprint of the head of a local .gguf file: the names, types and shapes of its "
                         "tensors, and the first bytes of some. --url and --expect do this by themselves")
    ma.add_argument("--expect", metavar="HEX",
                    help="fingerprint that the head must have, or its first 8 or more hex digits; another one is a finding")
    ma.add_argument("--samples", type=_non_negative_int, default=mtp_audit.SAMPLES, metavar="N",
                    help="head tensors of which bytes are read for the fingerprint (default %(default)s; 0 reads names, "
                         "types and shapes only). Two fingerprints compare only with the same --samples and --sample-kib")
    ma.add_argument("--sample-kib", type=_positive_int, default=mtp_audit.SAMPLE_BYTES >> 10, metavar="K",
                    help="KiB that are read at the start of each of those tensors (default %(default)s)")
    ma.add_argument("--budget-s", type=_positive_float, default=mtp_audit.BUDGET_S, metavar="S",
                    help="seconds that all requests to --url get together (default %(default)s). When they are over, the "
                         "command stops with exit 2 and says how far it came")
    ma.add_argument("--server-cmd", metavar="COMMAND",
                    help="a llama-server command line, in quotes, to check against the head of a .gguf file, also behind "
                         "env, sudo, numactl or docker run -e. It is not run. Findings: no --spec-type draft-mtp for a file "
                         "that has a head, and --cpu-moe, --n-cpu-moe, --n-cpu-ffn or -ot that keep the head's tensors on "
                         "the CPU")
    for parser in (hs, ma):
        parser.add_argument("--json", action="store_true", help="print the JSON receipt")
        parser.add_argument("--emit", type=Path, metavar="RECEIPT.json", help="also write the JSON receipt")
    hs.set_defaults(fn=lambda a: _emit_report(a, hs, lambda: hard_strata.inspect(a.path, a.floor), hard_strata.describe))
    ma.set_defaults(fn=lambda a: _emit_report(a, ma, lambda: mtp_audit.inspect(
        a.path, a.parent, url=a.url, block=a.block, fingerprint=a.fingerprint, expect=a.expect, samples=a.samples,
        sample_bytes=a.sample_kib << 10, budget_s=a.budget_s, server_cmd=a.server_cmd), mtp_audit.describe))


def _memory_parser(sub):
    """`memory-pareto` (Workbook #357)."""
    mp = sub.add_parser("memory-pareto", help="is a memory system worth its tokens? Leaves out the questions that get credit "
                                              "with an empty memory, then compares QA and serialized memory tokens "
                                              "(Workbook #357); exit 1 on findings")
    mp.add_argument("path", type=Path, metavar="EVAL.json",
                    help='{"systems": [{"system", "tokens"}], "questions": [{"question", "empty", "scores"}]}, with scores '
                         "from 0 to 1; \"empty\" is the score with an empty memory")
    mp.add_argument("--candidate", metavar="SYSTEM",
                    help="the system that must be on the Pareto frontier (default: \"candidate\" of the file, else every "
                         "system)")
    mp.add_argument("--max-leaks", type=_non_negative_int, default=0, metavar="N",
                    help="questions that may get credit with an empty memory; more is a finding (default %(default)s). "
                         "They are left out of the QA in any case")
    mp.add_argument("--json", action="store_true", help="print the JSON receipt")
    mp.add_argument("--emit", type=Path, metavar="RECEIPT.json", help="also write the JSON receipt")
    mp.set_defaults(fn=lambda a: _emit_report(
        a, mp, lambda: memory_pareto.inspect(a.path, a.candidate, a.max_leaks), memory_pareto.describe))


def _quant_parser(sub):
    """`quant-pareto`: mixed-precision quantization against BF16, paired by question."""
    qp = sub.add_parser("quant-pareto", help="compare mixed precision with BF16 on RAM, tok/s, pass@1, Best@3 and "
                                             "Worst@3; show the frontier and layer sensitivity (exit 1 on findings)",
                        description="Use the same questions and three binary attempts per variant. Give related questions "
                                    "a common cluster name. A question without one forms its own cluster. The 95% CIs "
                                    "are pointwise, not a simultaneous guarantee across the sweep. Optional ablations "
                                    "must change exactly one layer.",
                        formatter_class=argparse.RawDescriptionHelpFormatter, epilog="Example:\n" + quant_pareto.EXAMPLE)
    qp.add_argument("path", type=Path, metavar="EVAL.json",
                    help="JSON with baseline, variants (layer precisions), questions (attempts and resources by variant) "
                         "and optional ablations. Use per-question ram_gib and tok_s for paired intervals; a cost given "
                         "once per variant contributes only to point estimates.")
    qp.add_argument("--draws", type=_positive_int, default=quant_pareto.DRAWS, metavar="N",
                    help="clustered bootstrap draws shared by every variant and metric (minimum 100, default %(default)s)")
    qp.add_argument("--seed", type=_non_negative_int, default=quant_pareto.SEED, metavar="N",
                    help="seed of the draws, so two runs give the same CI (default %(default)s)")
    qp.add_argument("--margin-score", type=float, default=quant_pareto.MARGIN_SCORE, metavar="F",
                    help="practical margin for the pass deltas, as a share from 0 to 1: a CI wholly inside it is an "
                         "equivalence, a CI that crosses it is inconclusive (default %(default)s)")
    qp.add_argument("--margin-ram", type=float, default=quant_pareto.MARGIN_RAM, metavar="GIB",
                    help="practical margin for RAM in GiB (default %(default)s)")
    qp.add_argument("--margin-toks", type=float, default=quant_pareto.MARGIN_TOKS, metavar="N",
                    help="practical margin for tok/s (default %(default)s)")
    qp.add_argument("--json", action="store_true", help="print the JSON receipt")
    qp.add_argument("--emit", type=Path, metavar="RECEIPT.json", help="also write the JSON receipt")
    qp.set_defaults(fn=lambda a: _emit_report(a, qp, lambda: quant_pareto.inspect(
        a.path, draws=a.draws, seed=a.seed, margin_score=a.margin_score, margin_ram=a.margin_ram,
        margin_toks=a.margin_toks), quant_pareto.describe))


def _agent_parsers(sub):
    """`mas-fault` (Workbook #378)."""
    mf = sub.add_parser("mas-fault", help="did a multi-agent run fail inside one agent, in the protocol, or at their "
                                          "fit? Scores the five evidence channels of a trace against the task's own "
                                          "contract (final answer, step outputs, handoff context, tool calls, judge "
                                          "flags), suppresses signals an earlier fault already explains, and "
                                          "attributes A/P/X/U (Workbook #378); exit 1 on findings")
    mf.add_argument("path", type=Path, metavar="TRACE.json",
                    help='{"task": {"agents", "handoffs"?, "tools"?, "final"?}, "trace": {"steps", "final"?}}')
    mf.add_argument("--miss", type=_positive_float, metavar="F",
                    help=f"share of a handoff's required context keys that may be missing before the edge is a "
                         f"protocol fault (default {mas_fault.MISS})")
    mf.add_argument("--json", action="store_true", help="print the JSON receipt")
    mf.add_argument("--emit", type=Path, metavar="RECEIPT.json", help="also write the JSON receipt")
    mf.set_defaults(fn=lambda a: _emit_report(a, mf, lambda: mas_fault.inspect(a.path, a.miss), mas_fault.describe))


def _causal_parser(sub):
    cv = sub.add_parser("causal-verify", help="prove selected regression tests fail without the code change "
                                             "(Workbook #351); run only trusted tests or use an external sandbox")
    cv.add_argument("base", metavar="BASE", help="baseline commit, a strict ancestor of HEAD")
    cv.add_argument("--head", default="HEAD", metavar="REF", help="candidate commit (default %(default)s)")
    cv.add_argument("--repo", type=Path, default=Path("."), metavar="DIR", help="Git repository (default current folder)")
    cv.add_argument("--test-path", action="append", default=[], metavar="PATH",
                    help="literal repo-relative test file or directory to copy as a diff; repeat for more")
    cv.add_argument("--cmd", metavar="COMMAND",
                    help="same targeted test command for both worktrees, quoted, no implicit shell")
    cv.add_argument("--red-contains", metavar="TEXT",
                    help="literal marker of the expected regression failure in the last 32 KiB of test output; pytest "
                         "echoes the failing source line, so prefer a marker only the exception prints, e.g. start "
                         "it with 'AssertionError: ', over text copied from the assert in the test")
    cv.add_argument("--green-contains", metavar="TEXT",
                    help="literal proof that the run on HEAD executed the test and passed (e.g. pytest's \"1 passed\") "
                         "in the last 32 KiB of test output; exit 0 alone is also what a skipped test prints")
    cv.add_argument("--red-exit-code", type=_positive_int, default=1, metavar="N",
                    help="expected normal RED exit status, 1–125 (default %(default)s; Cargo typically uses 101)")
    cv.add_argument("--timeout", type=_positive_float, default=causal_verify.DEFAULT_TIMEOUT, metavar="SECONDS",
                    help="per-phase test timeout (default %(default)s seconds)")
    cv.add_argument("--json", action="store_true", help="print the JSON receipt")
    cv.add_argument("--emit", type=Path, metavar="RECEIPT.json", help="also write the JSON receipt")
    cv.set_defaults(fn=lambda a: _emit_report(a, cv, lambda: causal_verify.verify(
        a.repo, a.base, a.head, test_paths=a.test_path, command=a.cmd, red_contains=a.red_contains,
        green_contains=a.green_contains, red_exit_code=a.red_exit_code, timeout=a.timeout),
        causal_verify.describe))


def _race_parsers(sub):
    """Commands of Workbook #298, #300 and #312."""
    ml = sub.add_parser("msl-lint", help="static check of Metal source: threadgroup memory that is reused without a "
                                         "barrier, and kernels over 16 KiB of it (Workbook #298/#300); exit 1 on errors")
    ml.add_argument("path", type=Path, metavar="FILE", help=".metal source, or a metal-xray dispatch-profile .json")
    ml.add_argument("--threads", type=_positive_int, metavar="N",
                    help="threads per threadgroup (default: the most that keep every index inside its array)")
    ml.add_argument("-D", dest="defines", type=_define, action="append", default=[], metavar="NAME=VALUE",
                    help="value of a macro or a template parameter; repeat for more")
    ml.set_defaults(fn=lambda a: _emit_report(
        a, ml, lambda: msl_lint.inspect(a.path, threads=a.threads, defines=dict(a.defines)), msl_lint.describe))

    rd = sub.add_parser("race-diverge", help="does a kernel's win in an isolated race show in the whole decode? "
                                             "Compares two abab receipts (Workbook #298); exit 1 unless it does")
    rd.add_argument("isolated", type=Path, metavar="ISOLATED.json", help="abab receipt of the kernel alone")
    rd.add_argument("decode", type=Path, metavar="DECODE.json", help="abab receipt of the whole decode")
    rd.add_argument("--share", type=_positive_float, metavar="F",
                    help="kernel's part of the decode time (0 to 1), to predict the size of the gain")
    rd.set_defaults(fn=lambda a: _emit_report(
        a, rd, lambda: repeatability.divergence(*(json.loads(p.read_text(encoding="utf-8"))
                                                  for p in (a.isolated, a.decode)), share=a.share), repeatability.text))

    sr = sub.add_parser("stage-repeat", help="cost of one GPU stage from runs that dispatch it 5 times: "
                                             "(5x - 1x) / 4 with an interval (Workbook #300); exit 1 on findings")
    sr.add_argument("path", type=Path, metavar="STAGES.json",
                    help='{"unit": "ms", "repeat": 5, "stages": [{"stage": NAME, "x1": [...], "xn": [...]}]}')
    sr.set_defaults(fn=lambda a: _emit_report(a, sr, lambda: stage_repeat.inspect(a.path), stage_repeat.describe))

    cp = sub.add_parser("cache-place", help="does the memory place of a buffer cost cache hits? Placement search, "
                                            "ncu eviction-policy counters or PTX (Workbook #312); exit 1 on findings")
    cp.add_argument("path", type=Path, metavar="FILE", help="placement search .json, ncu .csv or .json, or .ptx")
    cp.set_defaults(fn=lambda a: _emit_report(a, cp, lambda: cache_place.inspect(a.path), cache_place.describe))

    fup = sub.add_parser("fused-pass", help="how many next-round drafts can one self-speculative verify-and-draft pass "
                                            "carry? Ridge, cliffs and tau against tok/s over drafts, requests and context "
                                            "(Workbook #328); exit 1 when the sweep has holes")
    fsub = fup.add_subparsers(dest="fused_cmd", required=True)
    fre = fsub.add_parser("report", help="read measured sweeps, one or more devices")
    fre.add_argument("sweeps", type=Path, nargs="+", metavar="SWEEP.json",
                     help='{"device", "model", "cells": [{"m", "b_req", "context", "round_ms", "tau"}]}, or a list of them')
    fru = fsub.add_parser("run", help="measure a sweep: run a command for each cell")
    fru.add_argument("--cmd", required=True, metavar="CMD",
                     help='reads COREGLASS_FUSED_M, _REQUESTS, _CONTEXT and _PROPOSAL; prints {"round_ms": MS, "tau": T}')
    fru.add_argument("--device", required=True, metavar="NAME", help="name of the GPU, written into the sweep")
    fru.add_argument("--model", required=True, metavar="NAME", help="name of the model, written into the sweep")
    fru.add_argument("--out", required=True, type=Path, metavar="SWEEP.json", help="write the sweep here")
    fru.add_argument("--passes", type=_positive_int, default=2, metavar="N", help="runs of each cell (default 2); every second one "
                                                                        "takes M downwards against drift")
    fru.add_argument("--baseline", action="store_true", help="also run M=0, one plain decode step, for the speedup")
    fru.add_argument("--recurrent-layers", type=_positive_int, metavar="N", help="recurrent layers of a hybrid model")
    fru.add_argument("--timeout", type=_positive_float, default=600.0, metavar="S", help="for one cell (default 600)")
    fmo = fsub.add_parser("model", help="roofline floors from a model file, without a GPU")
    fmo.add_argument("model", type=Path, metavar="MODEL", help="a .gguf file, a safetensors directory, a GLM-5 config.json "
                                                                     "or hf:OWNER/NAME for its config.json")
    fmo.add_argument("--device", action="append", metavar="GPU",
                     help=f"a bundled profile ({', '.join(roofline.profiles())}) or a .json one; repeat for more "
                          "(default: all bundled)")
    fmo.add_argument("--tau", type=Path, metavar="SWEEP.json", help="take tau from this measured sweep, for tok/s ceilings")
    for parser in (fru, fmo):
        parser.add_argument("--drafts", type=_whole_numbers, default=fused_pass.DRAFTS, metavar="LIST", help="M (default 1-8)")
        parser.add_argument("--requests", type=_whole_numbers, default=fused_pass.REQUESTS, metavar="LIST",
                            help="concurrent requests in one pass (default 1-8)")
        parser.add_argument("--contexts", type=_whole_numbers, default=fused_pass.CONTEXTS, metavar="LIST",
                            help="tokens of context (default 1024 to 32768, doubling)")
        parser.add_argument("--proposal", type=_positive_int, default=fused_pass.PROPOSAL, metavar="B",
                            help="rows of one proposal (default 16)")
    for parser in (fre, fru, fmo):
        parser.add_argument("--curves", action="store_true", help="also print every M")
        parser.add_argument("--ridge-pct", type=_positive_float, default=fused_pass.RIDGE_PCT, metavar="PCT",
                            help="slowest round on the ridge, over the fastest one at a smaller M (default 15)")
        parser.add_argument("--free-pct", type=float, default=fused_pass.FREE_PCT, metavar="PCT",
                            help="dearest step that still counts as free (default 3)")
        parser.add_argument("--json", action="store_true", help="print the report as JSON")
        parser.add_argument("--emit", type=Path, metavar="RECEIPT.json", help="also write the JSON receipt")
        parser.set_defaults(fn=lambda a, parser=parser: _emit_report(
            a, parser, lambda: fused_pass.analyze(_fused_sweeps(a, parser), a.ridge_pct, a.free_pct),
            lambda report: fused_pass.describe(report, a.curves)))

    jr = sub.add_parser("jitter-race", help="find a missing barrier: run a kernel with random thread delays and compare "
                                            "its output (Workbook #312); exit 1 unless a control proves the delays work")
    jr.add_argument("--cmd", metavar="CMD", help="command under test; reads COREGLASS_JITTER_SEED and COREGLASS_JITTER_NS")
    jr.add_argument("--control", metavar="CMD", help="the same kernel with a barrier removed; the delays must break it")
    jr.add_argument("--runs", type=_positive_int, default=jitter_race.DEFAULT_RUNS, metavar="N",
                    help="delayed runs (default 30)")
    jr.add_argument("--delay-ns", type=_positive_int, default=jitter_race.DEFAULT_DELAY_NS, metavar="NS",
                    help="longest delay (default 2000)")
    jr.add_argument("--seed", type=_positive_int, default=1, metavar="N", help="first seed (default 1)")
    jr.add_argument("--output-regex", metavar="RE", help="compare only the matches in the output (default: all of stdout)")
    jr.add_argument("--timeout", type=_positive_float, default=600.0, metavar="SEC", help="limit per run (default 600)")
    jr.add_argument("--samples", type=Path, metavar="DIGESTS.json", help="judge recorded output digests instead")
    jr.set_defaults(fn=lambda a: _emit_report(a, jr, lambda: _jitter_report(a, jr), jitter_race.describe))

    for parser in (ml, rd, sr, cp, jr):
        parser.add_argument("--json", action="store_true", help="print the JSON receipt")
        parser.add_argument("--emit", type=Path, metavar="RECEIPT.json", help="also write the JSON receipt")


_GUARD_JSON = "print the verdict and the findings as JSON"
OBJECT_GUARDS = {"vulkan-ts", "gdn-split", "spark-sync", "affine-scale"}  # they read one JSON object. The others also take a list
# Without one of these there is nothing to judge, and these guards said "clean". The others report it as a finding.
GUARD_READS = {"dflash-copy": {"events"}, "moe-war": {"events"}, "vulkan-ts": {"query_pool_size", "queries", "timestamps"}}
def _hawkeye(command, *args):
    """Exit 1 is a cell or a receipt with a problem, exit 2 one that cannot be judged."""
    try:
        code = command(*args)
    except SystemExit as exc:
        print(f"coreglass hawkeye: error: {exc}", file=sys.stderr)
        code = 2
    if code:
        raise SystemExit(code)


_HAWKEYE_CHIP = f"chip of the cell: {', '.join(hawkeye.chip_ids())}"
_HAWKEYE_STRATEGY = f"strategy of the cell: {', '.join(hawkeye.strategy_ids())}"


def _sources(paths, suffixes, parser):
    """The files to scan: each file that is named, and those with one of `suffixes` in each folder."""
    found = []
    for p in map(Path, paths):
        if p.is_dir():
            found += [f for f in sorted(p.rglob("*")) if f.suffix in suffixes]
        elif p.is_file():
            found.append(p)
        else:
            parser.error(f"no such file: {p}")
    if not found:  # "clean" would say that something was checked
        parser.error(f"nothing to check: no {', '.join(suffixes)} file in {', '.join(map(str, paths))}")
    return found


def _guard_cmd(args, parser):
    """coreglass guard <check>: exit 1 is a finding, and exit 2 is a file that the guard cannot judge."""
    try:
        findings = _guard_findings(args, parser)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(f"{args.path if 'path' in args else ', '.join(args.paths)}: not what guard {args.guard_cmd} reads "
                     f"({type(exc).__name__}: {exc})")
    if args.json:
        print(json.dumps({"kind": args.guard_cmd, "ok": not findings,
                          "findings": findings}, indent=1))
    elif findings:
        for f in findings:
            print(f"FAIL {f}")
    else:
        print(f"{args.guard_cmd}: clean")
    raise SystemExit(1 if findings else 0)


def _guard_findings(args, parser):
    findings = []
    if args.guard_cmd == "recompiles":
        code_objects = []
        static_hits = []
        for p in args.paths:
            path = Path(p)
            if not path.is_file():
                parser.error(f"no such file: {p}")
            text = path.read_text(errors="replace")
            if p.endswith(".py"):
                for f in guards.scan_int_attr_guards(text, p):
                    hit = (f"{f['file']}:{f['line']} {f['func']}: "
                           f"{f['expr']} — {f['note']}")
                    static_hits.append(hit)
                    findings.append(hit)
            else:
                records = guards.recompile_records(text)
                code_objects += records
                ok, reasons = guards.recompile_storm(
                    text, limit=args.limit, records=records)
                findings += reasons
        if args.emit:
            receipt = {"schema": "coreglass/torch-compile-report/v1",
                       "recompile_limit": args.limit,
                       "static_findings": static_hits,
                       "code_objects": [
                           {"name": r["name"], "recompiles": r["recompiles"],
                            "guard_failures": [{"reason": g}
                                               for g in r["guard_failures"]]}
                           for r in code_objects]}
            Path(args.emit).write_text(json.dumps(receipt, indent=1))
    elif args.guard_cmd == "ptx":
        scanned = _sources(args.paths, guards._PTX_SRC_EXT, parser)
        records = []
        for f in scanned:
            text = f.read_text(errors="replace")
            for rec in guards.ptx_static_guard(text, str(f)):
                records.append(rec)
                findings.append(f"{rec['file']}:{rec['line']} "
                                f"{rec['rule']}: {rec['detail']}")
        if args.emit:
            receipt = {"schema": "coreglass/ptx-gate-report/v1",
                       "files": [str(f) for f in scanned],
                       "ok": not records,
                       "findings": records}
            Path(args.emit).write_text(json.dumps(receipt, indent=1))
    elif args.guard_cmd == "fp16-promote":
        for p in args.paths:
            path = Path(p)
            if not path.is_file():
                parser.error(f"no such file: {p}")
            text = path.read_text(errors="replace")
            for rec in guards.scan_fp16_scale_promotion(text, str(path)):
                findings.append(f"{rec['file']}:{rec['line']} {rec['rule']}: "
                                f"{rec['detail']}")
    elif args.guard_cmd == "macos-thermal":
        path = Path(args.path)
        if not path.is_file():
            parser.error(f"no such file: {args.path}")
        text = path.read_text(errors="replace")
        try:
            d = json.loads(text)
        except json.JSONDecodeError:
            d = None
        if isinstance(d, dict):
            samples = d.get("samples") or [d]
        elif isinstance(d, list):
            samples = d
        else:
            samples = [mac_thermal.parse_probe(text)]
        if not any(s.get(key) not in (None, []) for s in samples if isinstance(s, dict) for key in mac_thermal.EVIDENCE):
            parser.error(f"{args.path}: nothing to check: no sample has {', '.join(mac_thermal.EVIDENCE)}")
        findings += mac_thermal.analyze(samples)
        # Workbook #359 (DeeStiz/quench): the pre-rep abort guard on the same
        # samples — a serious/critical state means the run was throttled before
        # it started, so the receipt it would produce must not exist.
        guard = mac_thermal.thermal_guard(samples, abort_at=args.abort_at)
        findings += guard["reasons"] + guard["flags"]
    elif args.guard_cmd == "slc-rotation":
        if args.path is not None:  # the receipt decides; --weight-bytes is plan mode
            findings += _slc_gate(args, parser)
        elif args.weight_bytes is not None:
            _slc_plan(args)  # prints its own plan and exits by it
        else:
            parser.error("slc-rotation needs a receipt path (gate), or --weight-bytes "
                         "without a path (plan mode)")
    elif args.guard_cmd == "sycl-prof":
        scanned = _sources(args.paths, guards._SYCL_SRC_EXT, parser)
        for f in scanned:
            text = f.read_text(errors="replace")
            for rec in guards.sycl_profiling_lint(text, str(f)):
                findings.append(f"{rec['file']}:{rec['line']} {rec['rule']}: "
                                f"{rec['detail']}")
    elif args.guard_cmd == "cuda-barrier":
        scanned = _sources(args.paths, guards._CUDA_BARRIER_EXT, parser)
        for f in scanned:
            text = f.read_text(errors="replace")
            for rec in guards.cuda_barrier_lint(text, str(f)):
                findings.append(f"{rec['file']}:{rec['line']} {rec['rule']}: "
                                f"{rec['detail']}")
    elif args.guard_cmd == "nan":
        scanned = _sources(args.paths, guards._NAN_KERNEL_EXT, parser)
        for f in scanned:
            text = f.read_text(errors="replace")
            for rec in guards.nan_static_guard(text, str(f)):
                findings.append(f"{rec['file']}:{rec['line']} {rec['rule']}: "
                                f"{rec['detail']}")
    elif args.guard_cmd == "weight-residency":
        for p in args.paths:
            path = Path(p)
            if not path.is_file():
                parser.error(f"no such file: {p}")
            try:
                d = json.loads(path.read_text())
            except (json.JSONDecodeError, OSError,
                    UnicodeDecodeError) as e:
                parser.error(f"{p}: not readable JSON ({e})")
            _ok, reasons = guards.weight_residency_gate(d)
            findings += [f"{p}: {r}" for r in reasons]
    else:
        path = Path(args.path)
        if not path.is_file():
            parser.error(f"no such file: {args.path}")
        try:
            d = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as e:
            parser.error(f"{args.path}: not readable JSON ({e})")
        if not isinstance(d, dict) and (not isinstance(d, list) or args.guard_cmd in OBJECT_GUARDS):
            parser.error(f"{args.path}: expected a JSON object{'' if args.guard_cmd in OBJECT_GUARDS else ' or list'}, "
                         f"got {type(d).__name__}")
        if isinstance(d, dict) and (keys := GUARD_READS.get(args.guard_cmd)) and not keys & d.keys():
            parser.error(f"{args.path}: nothing to check: it has no {' or '.join(sorted(keys))}")
        if args.guard_cmd == "iso":
            _ok, reasons = guards.iso_token_guard(d)
        elif args.guard_cmd == "spec-cliff":
            _ok, reasons = guards.spec_verify_cliff(
                d if isinstance(d, list) else d.get("rows", d.get("sweep", [])))
        elif args.guard_cmd == "ne00":
            _ok, reasons = guards.ne00_alignment_drops(
                d if isinstance(d, list) else d.get("rows", []))
        elif args.guard_cmd == "dflash-copy":
            _ok, reasons = guards.dflash_hostcopy_canary(
                d if isinstance(d, list) else d.get("events", []))
        elif args.guard_cmd == "vulkan-ts":
            _ok, reasons = guards.vulkan_timestamp_guard(d)
        elif args.guard_cmd == "gdn-split":
            if getattr(args, "preset", None) == "qwen-528":
                _ok, reasons = guards.gdn_parity_preset(
                    d, ulp_bound=getattr(args, "ulp", 0))
            else:
                _ok, reasons = guards.gdn_split_invariance(
                    d, ulp_bound=getattr(args, "ulp", 0))
        elif args.guard_cmd == "spark-sync":
            _ok, reasons = guards.spark_blocking_sync(d)
        elif args.guard_cmd == "vision-enc":
            _ok, reasons = guards.ij_pos_encoding_guard(d)
        elif args.guard_cmd == "kv-bf16":
            _ok, reasons = guards.kv_bf16_guard(d)
        elif args.guard_cmd == "moe-war":
            _ok, reasons = guards.moe_war_guard(
                d if isinstance(d, list) else d.get("events", []))
        elif args.guard_cmd == "affine-scale":
            _ok, reasons = guards.affine_scale_guard(d)
        elif args.guard_cmd == "dequant-roofline":
            _ok, reasons = guards.dequant_redundancy_guard(d)
        elif args.guard_cmd == "lora-fusion-break":
            _ok, reasons = guards.lora_fusion_break_guard(d)
        elif args.guard_cmd == "spde":
            _ok, reasons = guards.spde_sub4_guard(d)
        elif args.guard_cmd == "bench-card":
            _ok, reasons = guards.bench_card_guard(d)
        elif args.guard_cmd == "license-lint":
            _ok, reasons = guards.license_lint(d)
        elif args.guard_cmd == "spec-ctx":
            _ok, reasons = guards.spec_context_guard(d)
        elif args.guard_cmd == "staging-reset":
            _ok, reasons = guards.staging_reset_guard(d)
        elif args.guard_cmd == "anec-quant":
            _ok, reasons = True, guards.anec_quant_lint(d)
        else:
            _ok, reasons = guards.quant_manifest_guard(d)
        findings += reasons
    return findings


def _slc_gate(args, parser):
    path = Path(args.path)
    if not path.is_file():
        parser.error(f"no such file: {args.path}")
    try:
        d = json.loads(path.read_text(errors="replace"))
    except json.JSONDecodeError as exc:
        parser.error(f"{path}: not JSON: {exc}")
    _ok, reasons = bench_gates.slc_rotation_gate(d)
    return reasons


def _slc_plan(args):
    plan = bench_gates.slc_rotation_plan(args.weight_bytes, buffers=args.buffers,
                                         slc_bytes=args.slc_bytes)
    # Fail closed like the gate: an unknown SLC size can never be shown
    # defeated, so it is not ok and the plan says "unknown" (w71 #261).
    unknown = plan["exceeds_slc"] is None
    ok = bool(plan["defeats_slc"]) and not unknown
    if args.json:
        finding = None
        if unknown:
            finding = "the SLC size is unknown — pass --slc-bytes; an unknown SLC size can never be shown defeated"
        elif not ok:
            finding = (f"the rotation does not defeat the SLC: {plan['buffers']} x "
                       f"{plan['weight_bytes']:g} B = {plan['total_bytes']:g} B"
                       + (f" <= SLC {plan['slc_bytes']:g} B"
                          if plan["slc_bytes"] is not None else
                          f" with only {plan['buffers']} buffers (< {bench_gates.SLC_ROTATION_BUFFERS})"))
        print(json.dumps({"kind": "slc-rotation", "ok": ok, "plan": plan,
                          "findings": [finding] if finding else []}, indent=1))
    else:
        print(f"buffers: {plan['buffers']} x {plan['weight_bytes']:g} B "
              f"= {plan['total_bytes']:g} B rotated footprint")
        print("SLC: " + (f"{plan['slc_bytes']:g} B" if plan["slc_bytes"] is not None
                         else "unknown — pass --slc-bytes for the exceeds-SLC check"))
        if unknown:
            print("defeats the SLC: unknown — pass --slc-bytes; an unknown SLC "
                  "size can never be shown defeated")
        elif ok:
            print(f"defeats the SLC: pass i reads buffer i % {plan['buffers']} — "
                  "cold-DRAM bandwidth, not SLC bandwidth")
        else:
            print("does NOT defeat the SLC — deepen the rotation (>= 8 buffers) "
                  "or grow the buffers")
    raise SystemExit(0 if ok else 1)


def _parity_cmd(args, parser):
    """coreglass parity logprob — Workbook #217 ArtRL GDN parity gate."""
    try:
        report = parity.logprob_parity(args.generator, args.trainer,
                                       tol_nats=args.tol_nats)
    except (OSError, KeyError, TypeError, ValueError) as e:
        parser.error(f"{e}")
    if args.json:
        print(json.dumps(parity.strict(report), indent=1, allow_nan=False))
    elif report["ok"]:
        print(f"{args.parity_cmd}: parity")
    else:
        for f in report.get("findings", []):
            print(f"FAIL {f}")
        print(f"FAIL {report['n_over']}/{report['n']} steps past "
              f"{report['tol_nats']} nats "
              f"(max |delta_logp| {report['max_abs_delta_nats']:.3f})")
    raise SystemExit(0 if report["ok"] else 1)


def _cgroup_cmd(args):
    """coreglass cgroup [DIR] — two-rung profile + headroom sizer."""
    if args.size:
        rung = cgroup.read_two_rung(args.root)
        report = cgroup.size_with_headroom(
            rung["peak_bytes"], headroom=args.headroom)
        report["profile"] = rung
    else:
        if not math.isfinite(args.hz) or args.hz <= 0:
            raise SystemExit(
                f"cgroup: --hz must be a positive finite number, got {args.hz}")
        if not math.isfinite(args.seconds) or args.seconds < 0:
            raise SystemExit(
                f"cgroup: --seconds must be a finite non-negative number, got {args.seconds}")
        report = cgroup.profile(args.root, seconds=args.seconds,
                                hz=args.hz)
        report["sizing"] = cgroup.size_with_headroom(report["peak_bytes"],
                                                   headroom=args.headroom)
    if args.json:
        print(json.dumps(report, indent=1))
    else:
        if args.size:
            print(f"peak {report['peak_bytes']} B -> "
                  f"memory.max {report['recommended_max_bytes']} "
                  f"({report['headroom']}x)" if report["ok"]
                  else f"sizing refused: {report['findings']}")
        else:
            print(f"{report['samples']} samples at {report['hz']} Hz, "
                  f"peak {report['peak_bytes']} B, "
                  f"sampled max {report['current_max_bytes']} B")
    raise SystemExit(0 if report.get("ok", True) else 1)


def _forge_profile_cmd(args):
    """coreglass forge-profile PROFILE [CANDIDATE]: summarize one Forge profile, or compare two."""
    try:
        profiles = [forge_profile.load(p) for p in (args.profile, args.candidate) if p is not None]
        if len(profiles) == 2:
            report, render = forge_profile.compare(*profiles), forge_profile.render_markdown
        else:
            report, render = forge_profile.summarize(*profiles), forge_profile.render_summary
        out, text = json.dumps(report, indent=1, allow_nan=False), render(report)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        args.parser.error(f"forge-profile: {exc}")
    print(out if args.json else text)


def _action_loop_cmd(args, parser):
    """coreglass action-loop SCREEN.png --text TEXT — local OCR in, one desktop click out."""
    try:
        action_loop.require_binaries()
        receipt = action_loop.run_action_loop(args.screen, args.text)
    except action_loop.ActionLoopError as exc:
        parser.error(f"action-loop: {exc}")
    out = json.dumps(receipt, indent=1) if args.json else action_loop.markdown(receipt)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(out + "\n")
        print(f"{args.out}: {receipt['total_ms']} ms "
              f"({'under' if receipt['ok'] else 'over'} the {receipt['budget_ms']:.0f} ms budget)")
    else:
        print(out)
    if not receipt["ok"]:
        raise SystemExit(1)


def _tco_diff_cmd(args, parser):
    """coreglass tco-diff BASELINE CANDIDATE — throughput-per-dollar regression diff."""
    if args.fail_on_regression is not None and (
            not math.isfinite(args.fail_on_regression) or args.fail_on_regression < 0):
        parser.error("--fail-on-regression needs a finite percent >= 0")
    try:
        report = tco_diff.diff(tco_diff.load_receipt(args.baseline),
                               tco_diff.load_receipt(args.candidate))
    except tco_diff.ReceiptError as exc:
        parser.error(f"tco-diff: {exc}")
    out = json.dumps(report, indent=1) if args.json else tco_diff.markdown(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(out + "\n")
        print(f"{args.out}: worst regression "
              f"{report['worst_regression_pct'] if report['worst_regression_pct'] is not None else 'none'}")
    else:
        print(out)
    worst = report["worst_regression_pct"]
    if args.fail_on_regression is not None:
        if not report["compared"]:
            sys.stderr.write("tco-diff: no device was measured on both sides, so the gate checked nothing\n")
            raise SystemExit(3)
        limit = args.fail_on_regression
        # A percentage equal to the limit can land slightly above it in floating point.
        if worst is not None and -worst - limit > limit * 1e-12:
            raise SystemExit(3)


def _export_cmd(args):
    """coreglass export --view ... --out FILE.png|svg"""
    spec = {"view": args.view}
    if args.view == "live":
        try:
            spec["state"] = export.live_state(args.app)
        except airgap.AirGapBlocked as exc:
            raise SystemExit(f"export: {exc}") from None
    elif args.view in ("run", "replay"):
        if not args.name:
            raise SystemExit("export --view run|replay needs --name")
        spec["capture"] = args.name
    elif args.view == "compare":
        if not args.names:
            raise SystemExit("export --view compare needs --names")
        spec["names"] = args.names.split(",")
    elif args.view == "xray":
        if not args.name:
            raise SystemExit("export --view xray needs --name")
        spec.update(name=args.name, top=args.top)
    elif args.view == "diff":
        if not (args.before and args.after):
            raise SystemExit("export --view diff needs --before and --after")
        spec.update(before=args.before, after=args.after, gate=args.gate, counter_gate=args.counter_gate, top=args.top)
    written = export.export(spec, args.out, scale=args.scale, theme_name=args.theme)
    print("\n".join(f"{k} {v}" for k, v in written.items()))


def _parsed(kind, text):
    """argparse would name the Python function that failed, not what it wanted."""
    try:
        return kind(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid {kind.__name__} value: {text!r}") from None


def _positive_int(text):
    n = _parsed(int, text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def _non_negative_int(text):
    n = _parsed(int, text)
    if n < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return n


def _positive_float(text):
    value = _parsed(float, text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a finite number > 0")
    return value


def _non_negative_float(text):
    value = _parsed(float, text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return value


def _bounds_gap_float(text):
    value = _parsed(float, text)
    if not math.isfinite(value) or value <= 1.0:
        raise argparse.ArgumentTypeError("must be a finite multiplier > 1")
    return value


def duration(text):
    """Seconds from '600', '45m', or '3h'."""
    scale = {"s": 1, "m": 60, "h": 3600}.get(text[-1:].lower())
    try:
        return float(text[:-1]) * scale if scale else float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a duration: {text!r} (use 600, 45m, or 3h)") from None


def setting(text):
    """KEY=VALUE with VALUE read as TOML when it parses (numbers, lists, inline tables), else as a string."""
    key, sep, raw = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"not KEY=VALUE: {text!r}")
    try:
        return key, tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        return key, raw


def _stream_rows(path, rate, bucket_s):
    """One streaming row from a saved step receipt (the llmstep/servestep stdout line)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object, got {type(data).__name__}")
    tokens, mem = data.get("token_unix") or [], data.get("mem_gb") or []
    skipped = [] if tokens else [f"{path}: no token stamps; RTF counters stay None"]
    row = {"label": data.get("label") or Path(path).stem,
           "rtf": streaming.rtf_summary(tokens, rate, bucket_s),
           "vram_drift": streaming.vram_drift(mem) if mem else None}
    return row, skipped


def _tco_cmd(args):
    """Price one measured tok/s on a device and against the TCO refs."""
    kw = {"amort_hours": args.amortization_hours, "usd_per_kwh": args.usd_per_kwh}
    refs = args.ref or list(tco.DEFAULT_REFS)
    receipt = tco.tco_receipt([tco.tco_row(args.tok_s, args.device, refs=refs, **kw)],
                              refs=refs, **kw)
    if args.json:
        sys.stdout.write(json.dumps(receipt, indent=1) + "\n")
    else:
        sys.stdout.write(tco.summary_line(receipt["rows"][0]) + "\n")


def _eval_cmd(args):
    """Score receipts offline, run an isolated host probe, or both; print text or the
    coreglass/eval/v1 JSON, and write the same receipt to --emit."""
    parser = args.parser
    if args.realtime_tok_s <= 0:
        parser.error("--realtime-tok-s must be positive")
    if args.bucket_s <= 0:
        parser.error("--bucket-s must be positive")
    if not (args.paths or args.host or args.stream):
        parser.error("give receipt(s) to score, --host NAME for an isolated probe, or --stream FILE")
    if args.host is None and (args.prompt_tokens is not None or args.gen_tokens is not None):
        parser.error("--prompt-tokens/--gen-tokens apply only with --host")
    receipt = evaluator.score_receipts(args.paths or [])
    stream = None
    if args.host:
        stream = evaluator.host_eval(args.host, force=args.force, prompt_tokens=args.prompt_tokens,
                                     gen_tokens=args.gen_tokens, realtime_tok_s=args.realtime_tok_s)
    tco_kw = {"amort_hours": args.amortization_hours, "usd_per_kwh": args.usd_per_kwh}
    out = evaluator.eval_receipt(receipt, stream, args.realtime_tok_s, args.bucket_s,
                                 tco_device=args.device, tco_refs=args.tco_ref,
                                 tco_kw=tco_kw)
    offline = []
    for path in args.stream or []:
        try:
            row, skipped = _stream_rows(path, args.realtime_tok_s, args.bucket_s)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            parser.error(f"--stream {path}: {type(exc).__name__}: {exc}")
        offline.append(row)
        out["skipped"] = list(out.get("skipped") or []) + skipped
    if offline:
        base = out.get("streaming")
        if base:
            base["runs"] = list(base.get("runs") or []) + offline
        else:
            out["streaming"] = {"prov": "measured", "realtime_tok_s": args.realtime_tok_s,
                                "bucket_s": args.bucket_s, "runs": offline}
    if args.emit:
        args.emit.write_text(json.dumps(out, indent=1) + "\n")
    if args.json:
        sys.stdout.write(json.dumps(out, indent=1) + "\n")
    else:
        sys.stdout.write("\n".join(evaluator.summary_lines(out)) + "\n")
    if not out["nanoclimb"]["rows"] and not out.get("streaming"):
        _nothing_read("eval", out["skipped"] or [f"{path}: no row to score" for path in args.paths])


def build_parser():
    """The whole command line. The app makes its forms from it."""
    ap = argparse.ArgumentParser(prog="coreglass", description="Apple-Silicon inference studio for Linux. "
                                 "Run with no command to open the app.")
    sub = ap.add_subparsers(dest="command")
    ap.set_defaults(fn=lambda a: app.run())

    a = sub.add_parser("app", help="open the Coreglass app window (default)")
    a.add_argument("--port", type=int, default=8777, help="port of the app on 127.0.0.1 (default %(default)s)")
    a.add_argument("--no-window", action="store_true", help="serve only; open http://127.0.0.1:<port>/ yourself")
    a.set_defaults(fn=lambda a: app.run(a.port, not a.no_window))

    ins = sub.add_parser("install", help="add Coreglass to the app launcher (desktop entry + icon)")
    ins.set_defaults(fn=lambda a: app.install_desktop())

    b = sub.add_parser("build", help="render bundles to out/index.html, frames/*.svg|png, summary.{json,md}")
    b.add_argument("bundles", nargs="+", help="`reference`, coreglass/v1 JSON bundles, and *.jsonl captures, merged in order")
    b.add_argument("--theme", choices=("synthwave", "omarchy"), default="synthwave",
                   help="colors of the frames: synthwave, or your current Omarchy theme (default %(default)s)")
    b.add_argument("-o", "--out", default="out", help="folder for index.html, the frames and the summary (default %(default)s)")
    b.add_argument("--demo", action="store_true", help="add synthetic per-core texture; every frame is stamped DEMO")
    b.add_argument("--png", action="store_true", help="also screenshot each frame with headless Chrome")
    b.add_argument("--scale", type=float, default=2, help="PNG device scale (2 = 3200x1800)")
    b.add_argument("--print", action="store_true", help="print the markdown summary to stdout")
    b.add_argument("--anonymize", action="store_true", help="drop host names, kernel strings, and capture file names "
                                                            "(for frames posted in public)")
    b.set_defaults(fn=build)

    c = sub.add_parser("compare", help="one shareable frame comparing 2-4 LLM results: engines in one run, or the "
                                       "same step across runs (versions, before/after a code change)")
    c.add_argument("specs", nargs="+", metavar="CAPTURE[#STEP][=LABEL]",
                   help="a capture adds every LLM result it has; #STEP picks one (e.g. '#serve omlx'); =LABEL names it")
    c.add_argument("-o", "--out", default="out/compare", help="folder for compare.svg, compare.json and compare.md (default %(default)s)")
    c.add_argument("--title", help="frame title (default: 'Inference engines on Linux' or 'Before and after')")
    c.add_argument("--theme", choices=("synthwave", "omarchy"), default="synthwave",
                   help="colors of the frames: synthwave, or your current Omarchy theme (default %(default)s)")
    c.add_argument("--png", action="store_true", help="also write compare.png (3200x1800) with headless Chrome")
    c.add_argument("--anonymize", action="store_true", help="show chip names instead of host names and kernels")
    c.set_defaults(fn=lambda a: print(compare.compare(a.specs, a.out, a.title, a.png, 2.0, a.anonymize, a.theme)))

    i = sub.add_parser("ingest-lab", help="parse lab-notebook artifacts into a measured bundle")
    i.add_argument("-o", "--out", default="bundles/local/lab.json", help="'-' for stdout")
    i.add_argument("--root", help=f"lab artifacts directory (default: ${ingest.LAB_ROOT_ENV})")
    i.add_argument("--host-profile", help="HostProfile run dir (default: newest with host-split.json)")
    i.add_argument("--gemv", help="GemvBw window dir (default: newest with q.ndjson)")
    i.add_argument("--ane", help="ANE run dir with enc-*.log (needs --ane-macos-ms)")
    i.add_argument("--ane-macos-ms", type=float, help="time of the same encoder on macOS in ms, to pair with the --ane run")
    i.add_argument("--ane-label", default="ANE encoder", help="label of the --ane record (default %(default)s)")
    i.add_argument("--ane-host", default="?", help="machine that made the --ane run, as the record names it (default %(default)s)")
    i.add_argument("--ane-id", help="record id; reuse a fixture id (e.g. ane.encoder.m2max) to replace that replay")
    i.set_defaults(fn=ingest_lab)

    x = sub.add_parser("xray", help="unified cross-vendor profiler ingest: one summary of GPU/CPU/ANE bottleneck "
                                    "attribution, roofline headroom, timelines and compile statistics from "
                                    "profiler receipts (cuda-xray, metal-xray and cpu-xray JSON, AGX/Xe shaderdb "
                                    "dumps, omarchy-mlx census and GPU profile streams, Chrome traces, Vulkan "
                                    "timeline/compile-stat receipts, Vulkan pipeline statistics from llama.cpp "
                                    "or Fossilize, ane-run timings, mil-hwxc plans and benchmarks)")
    x.add_argument("paths", nargs="*", metavar="RECEIPT", help="receipt file(s) or .litertlm bundles (header only); unrecognized ones are reported")
    x.add_argument("--matrix-shape", type=_positive_int, nargs=3, metavar=("M", "N", "K"),
                   help="one SPIR-V .spv or spirv-dis input: model dense GEMM tile utilization for VK_KHR_cooperative_matrix")
    x.add_argument("--drafter-tok-s", type=float, nargs=2, metavar=("OFF", "ON"),
                   help="one .litertlm: matched decode tok/s without and with the drafter; report ON / OFF")
    x.add_argument("--ane-resident-bytes", type=int, metavar="N",
                   help="one .litertlm: measured ANE residency in bytes, separate from the Core AI payload estimate")
    x.add_argument("--mlx-markers", metavar="JSONL",
                   help="join one omarchy-mlx GPU profile to its profile_generate.py prefill/decode markers")
    x.add_argument("--mlx-memory", metavar="JSON",
                   help="add sampled system headroom from omarchy-mlx qualify_backend_context.py")
    x.add_argument("--json", action="store_true", help="print the report dict instead of markdown "
                                                       "(implied by --summary)")
    x.add_argument("--summary", action="store_true",
                   help="print the ranked bottleneck summary (coreglass/xray-summary/v1 JSON) instead of the "
                        "report; pair with --top")
    x.add_argument("--term", action="store_true",
                   help="print the terminal tables and kernel timeline even into a pipe; a terminal gets them by "
                        "default, a pipe or -o gets the full markdown")
    x.add_argument("--context-meter", metavar="MODEL",
                   help="memory bar for a GGUF file, a safetensors directory, or a GLM-5 to GLM-5.4 config.json "
                        "(hf:zai-org/GLM-5.4 fetches only that file): weights plus a KV cache of --context "
                        "tokens against this machine's memory, and the largest context that fits; "
                        "coreglass/context-meter/v1 JSON with --json; exit 1 when it does not fit, 2 when it "
                        "cannot tell")
    x.add_argument("--context", type=_positive_int, metavar="TOKENS", default=8192,
                   help="with --context-meter: KV cache length (default %(default)s)")
    x.add_argument("--memory-gb", type=_positive_float, metavar="GIB",
                   help="with --context-meter: memory limit in GiB, for a machine other than this one")
    x.add_argument("--top", type=_positive_int, metavar="N", default=10,
                   help="bound each ranked list in terminal/--summary/--diff output (default 10; must be >= 1)")
    x.add_argument("--diff", nargs=2, metavar=("BEFORE", "AFTER"),
                   help="diff two receipts or saved --json reports side by side "
                        "(coreglass/xray-diff/v1 JSON): ranked value deltas, share shifts, "
                        "new and removed attribution rows")
    x.add_argument("--compare", action="store_true",
                   help="with --diff: print the diff as a markdown table instead of JSON")
    x.add_argument("--ci-gate", "--fail-on-regression", type=float, metavar="PCT", default=None,
                   help="with --diff: exit 3 when the worst 'regression' row grew "
                        "more than PCT percent of its before value (CI/RSI-1 gate). "
                        "Evaluated over all matched deltas before --top truncation; "
                        "'new'/'removed' rows are listed in the diff but out of "
                        "gate scope (no baseline for a percent)")
    x.add_argument("--counter-gate", type=_non_negative_float, metavar="PCT", default=None,
                   help="with --diff: exit 3 when a kernel counter got worse by more than PCT percent of its "
                        "before value (PCT points for a counter that is a percentage), or when no kernel could "
                        "be compared. Judges registers, spills, scratch, occupancy and estimated cycles from "
                        "Vulkan, Metal and CUDA compiler statistics, and the measured Metal counters")
    x.add_argument("--bounds-gate", type=_bounds_gap_float, metavar="MULT", default=None,
                   help="Trace-vs-Physical-Bound anomaly gate (Workbook #388): exit 3 when any trace beats its "
                        "physical floor, exceeds a hardware roof, trips stagger/padding/wall-jitter guards, or "
                        "exceeds MULT times its physical floor, or when no physical-bound check was evaluated")
    x.add_argument("--facts", type=Path, action="append", metavar="FACTS.json",
                   help="attach a native FTLC facts.json or coreglass/optimizer-facts/v1 refusal capture to the report "
                        "(Workbook #389)")
    x.add_argument("-o", "--out", help="write the report to a file instead of stdout "
                                       "(markdown, or JSON with --summary/--diff)")
    x.add_argument("--device", metavar="NAME", action="append",
                   help="stamp each measured tok/s attribution row with modeled tokens-per-dollar "
                        "and effective cluster-cost multipliers: a TCO device key (apple_m5, rx_9070, ...) "
                        "or a hardware-profile name/stem ('Apple M5', rx7600, GB10, ...). "
                        "When omitted, a receipt's own device metadata resolves the profile if it matches. "
                        "With --diff: tokens per dollar next to tok/s on both sides; give it twice "
                        "(BEFORE, then AFTER) when the sides ran on different devices")
    x.add_argument("--tco-ref", action="append", metavar="NAME", choices=tco.device_names(), default=None,
                   help="TCO reference device (repeatable; default H100 + GB300)")
    x.add_argument("--amortization-hours", type=_positive_int, default=tco.AMORTIZATION_HOURS,
                   help="TCO write-off window (default %(default)s = 3y 24/7)")
    x.add_argument("--usd-per-kwh", type=_non_negative_float, default=tco.USD_PER_KWH,
                   help="electricity price for TCO (default %(default)s)")
    x.add_argument("--validate", metavar="REPORT.json",
                   help="check one saved xray-report/v2 report or a single receipt against the "
                        "structured schema contract (coreglass/xray-schema/v1): required keys, "
                        "types, prov/share domains and cross-section invariants. Prints findings; "
                        "exit 1 on any error (warnings do not fail)")
    x.add_argument("--bundle", metavar="OUT.json", help="also write a coreglass/v1 bundle of the headroom rows "
                                                       "for `coreglass build`")
    x.add_argument("--audit-weights", metavar="DIR",
                   help="zero-GPU weight audit of a HF/local model directory: SHA-256 (or git-LFS "
                        "oid) provenance for every shard, plus the W_E/W_U control-boundary "
                        "row-norm and sibling-cosine outlier audit over safetensors (clean-room, "
                        "stdlib only; coreglass/weights-audit/v1 JSON with --json)")
    x.add_argument("--audit-baseline", metavar="DIR_OR_MANIFEST",
                   help="with --audit-weights: diff DIR's weight digests against a baseline "
                        "model directory or a saved coreglass/weights-manifest/v1 file")
    x.add_argument("--audit-emit-manifest", metavar="OUT.json",
                   help="with --audit-weights: also write DIR's coreglass/weights-manifest/v1")
    x.add_argument("--audit-z", type=float, default=6.0, metavar="Z",
                   help="robust median/MAD z threshold for row-norm outliers (default 6.0)")
    x.add_argument("--audit-cos-z", type=float, default=6.0, metavar="Z",
                   help="robust z threshold for sibling-cosine outliers (default 6.0)")
    x.add_argument("--audit-cos-abs", type=float, default=0.5, metavar="C",
                   help="absolute |cos| that flags a W_E/W_U sibling row outright (default 0.5)")
    x.add_argument("--audit-gguf", metavar="FILE", nargs="+",
                   help="zero-GPU GGUF header intake + quant audits (Workbook #180/#183): "
                        "ne[0]%%256 quant-fallback rows, cross-budget tensor monotonicity "
                        "between files, and sub-4-bit K/V warnings; coreglass/gguf-audit/v1 "
                        "JSON with --json; exit 1 on findings")
    x.add_argument("--audit-hf", metavar="ORG/MODEL",
                   help="zero-download HF API forensics (Workbook #199): silent shard-overwrite "
                        "detector (newest weight-shard commit post-dating README.md), config.json "
                        "nested base-diff detector (e.g. vision_config.rope_parameters leaf edits), "
                        "and speculative drafter-tap layer collision check vs edited/abliterated "
                        "layer sets; coreglass/hf-forensics/v1 JSON with --json; exit 1 on findings")
    x.add_argument("--attest", metavar="PROFILE.json",
                   help="export an Ed25519-signed kernel-profile attestation "
                        "(ISA, spill and occupancy) with a canonical little-endian "
                        "float64 digest; coreglass/kernel-attest/v1 JSON with --json")
    x.add_argument("--attest-key", metavar="SEED",
                   help="with --attest: 32-byte Ed25519 seed as hex, or JSON seed_hex")
    x.add_argument("--attest-kernel", metavar="NAME",
                   help="with --attest: sign one named kernel instead of the whole profile")
    x.add_argument("--attest-verify", metavar="ATTEST.json",
                   help="check a kernel-attest/v1 document; exit 1 if the signature "
                        "or canonical digest does not match")
    x.add_argument("--vulkan-decode", type=Path, metavar="MANIFEST.json",
                   help="compare decode and optional 32K prefill from Vulkan JSONL traces and measured totals (no build); "
                        "--out must be a new file")
    x.add_argument("--vulkan-stats", metavar="FILE", nargs="+",
                   help="parse Mesa RADV_DEBUG=shaderstats and VK_LAYER_KHRONOS_validation "
                        "logs (Workbook #202): per-shader VGPRs/SGPRs/LDS/Spilled==0/Scratch==0B "
                        "and Wave32/Wave64, validation severity counts, plus a working-set "
                        "L3/Infinity-Cache hot-set aliasing flag; coreglass/vulkan-stats/v1 "
                        "JSON with --json; exit 1 on findings")
    x.add_argument("--workset-bytes", type=int, default=None, metavar="B",
                   help="with --vulkan-stats: resident bytes of the benchmark working set "
                        "(the L3 hot-set flag arms when this fits inside --l3-bytes)")
    x.add_argument("--l3-bytes", type=int, default=vulkan_stats.DEFAULT_L3_BYTES, metavar="B",
                   help="with --vulkan-stats: GPU L3/Infinity Cache size for the hot-set flag "
                        f"(default {vulkan_stats.DEFAULT_L3_BYTES})")
    x.add_argument("--audit-kv-min-bpw", type=float, default=gguf_audit.DEFAULT_KV_MIN_BPW,
                   metavar="B", help="with --audit-gguf: minimum bits-per-weight allowed on "
                                     "K/V projection tensors before a warning (default 4.0)")
    x.add_argument("--audit-range", metavar="URL", nargs="+",
                   help="zero-download HTTP-Range tensor-slice health probes (WB #287/#16341): "
                        "sign-bit dead-neuron rows, MoE router starvation/skew/duplicates with "
                        "strided expert sampling, 1+w-aware RMSNorm gamma, outlier channels, and "
                        "64/96/128 GB UMA vram_fit with declared hybrid-SSM state; "
                        "coreglass/range-health/v1 JSON; exit 1 when a probe fails outright")
    x.add_argument("--range-max-mib", type=float, default=range_health.DEFAULT_MAX_PROBE_BYTES / 2**20,
                   metavar="M", help="with --audit-range: MiB of tensor slices to read from each file (default 4). The "
                                     "report says how many tensors were left out")
    x.add_argument("--metal-air-cert", metavar="FILE", nargs="+",
                   help="Metal AIR certification (Workbook #206, port of "
                        "SelfHostedSI/ZeroULP air_cert.py, Apache-2.0): .metal sources are "
                        "compiled on the host via xcrun metal -S -emit-llvm "
                        "(-fno-fast-math -ffp-contract=off), .ll/.air files are checked "
                        "directly — fast-math flags on FP instructions, air.fast_* and "
                        "llvm.fmuladd.* intrinsics, fast-math fn attributes, "
                        "air.compile.fast_math_* options, and NAX matmul2d "
                        "relaxed_precision in all three encodings; "
                        "coreglass/metal-air-cert/v1 JSON with --json; exit 1 on findings")
    x.add_argument("--stream-float-audit", metavar="PATH",
                   help="streaming integer-only BF16/F16 bit audit of a .safetensors "
                        "shard or model directory (Workbook #206, port of "
                        "SelfHostedSI/ModelReceipt float_audit.c, Apache-2.0): "
                        "zero/subnormal/normal/high-scale/inf/nan class counts, "
                        "sparse-subnormal row-cluster flagging on 2-D tensors, "
                        "gate_proj<->down_proj pairing, and the mr-leaf-v1 tensor "
                        "Merkle root; coreglass/stream-float-audit/v1 JSON with "
                        "--json; exit 1 on findings")
    x.add_argument("--include-configs", action="store_true",
                   help="with --stream-float-audit on a model directory: hash the "
                        "standard companion files, flag weight-capable files next to "
                        "the shards, and fold mr-config-v1 config leaves into a "
                        "bundle_merkle_root_sha256")
    x.add_argument("--weight-axes", metavar="PATH",
                   help="3-axis weight accounting (Workbook #209): partition a "
                        "GGUF or safetensors model's weight bytes into trunk vs "
                        "MTP vs Engram/auxiliary and report each axis's share; "
                        "coreglass/weight-axes/v1 JSON with --json")
    x.add_argument("--superblock-lint", metavar="FILE.gguf",
                   help="data-level quality lint over IQ3_XXS/IQ4_XS superblocks "
                        "(Workbook #209): zero/negative/non-finite f16 "
                        "super-scales and all-zero sub-block scales that "
                        "silently flatten a 256-element block; "
                        "coreglass/superblock-lint/v1 JSON with --json; exit 1 "
                        "on findings")
    x.add_argument("--audit-kernels", metavar="DIR",
                   help="dead-kernel / unwired-module linker audit (Workbook "
                        "#209): CUDA __global__, Metal kernel, OpenCL, GLSL "
                        "compute and SPIR-V OpEntryPoint entry points counted "
                        "against dispatch call sites anywhere in the tree; "
                        "coreglass/kernel-link/v1 JSON with --json; exit 1 on "
                        "findings")
    x.add_argument("--residual-census", metavar="PATH",
                   help="residual-write census helper (Workbook #210): per-layer "
                        "count of attn/MLP/MoE/aux residual-stream writers in a "
                        "GGUF or safetensors model, with missing-writer and "
                        "layer-gap findings; coreglass/residual-census/v1 JSON "
                        "with --json; exit 1 on findings")
    x.set_defaults(fn=lambda a: _xray_cmd(a, x))

    roof = sub.add_parser("roofline", help="model a GPU throughput ceiling and latency floor without a GPU")
    device = roof.add_mutually_exclusive_group(required=True)
    device.add_argument("--gpu", "--profile", help="calibrated GPU key or Proofline JSON file")
    device.add_argument("--list", action="store_true", help="list the bundled GPU calibrations")
    roof.add_argument("--flops", type=float, help="workload FLOP count (required for calculation)")
    roof.add_argument("--bytes", type=float, help="total bytes read and written (required for calculation)")
    roof.add_argument("--stages", type=_positive_int, help="serial stages, for profiles with tau_graph in seconds")
    roof.add_argument("--measured-ms", type=float, help="compare an observed latency against the modeled floor")
    roof.add_argument("--model", type=Path, help="GGUF file, safetensors model directory, GLM-5 config.json or "
                                                "hf:OWNER/NAME for its config.json: derive the "
                                                "decode/prefill memory-roofline from its header (zero-GPU)")
    roof.add_argument("--context", type=int,
                      help=f"prompt length for the prefill bound and KV table (default {roofline.DEFAULT_CONTEXT})")

    ptx = sub.add_parser("verify-ptx", help="gate PTX on barriers, WGMMA ordering and spill risks; exit 1 on findings")
    ptx.add_argument("path", type=Path, help="PTX assembly with one or more .entry kernels")
    ptx.add_argument("--ptxas-log", type=Path, help="check compiled register and spill counts from ptxas -v")

    loc = sub.add_parser("locate-error", help="bisect two JSON traces to find the first numerical divergence")
    loc.add_argument("reference", type=Path, help="array of numbers, tensors or {name, values} checkpoints")
    loc.add_argument("candidate", type=Path, help="same checkpoint order as the reference")
    loc.add_argument("--atol", type=float, default=1e-5, help="absolute tolerance (default %(default)s)")
    loc.add_argument("--rtol", type=float, default=1e-5, help="relative tolerance on the reference (default %(default)s)")
    loc.add_argument("--fail-on-regression", action="store_true", help="exit 3 on divergence")

    gt = sub.add_parser("gate", help="pre-bench kernel verifier (Workbook #142): LOCAL:0 zero spill + SMEM "
                                     "ceiling, <=1 ULP accuracy, bitwise determinism, top-20 logprob "
                                     "forward-KL vs BF16, and c=1 vs c=N batch invariance; exit 1 on a failed check")
    gt.add_argument("case", type=Path, help="gate-case JSON (schema coreglass/gate-case/1)")
    gt.add_argument("--null-calibration", action="store_true",
                    help="run the case on synthesized null arms (candidate := reference): the gate "
                         "must pass, so a FAIL flags a miscalibrated case file or harness "
                         "(Workbook #203); coreglass/gate-null/v1 receipt")

    ab = sub.add_parser("abba-stats", help="Winner's Curse stats for a best-of-N ABBA pick "
                                           "(Workbook #203): expected winner inflation "
                                           "sigma*sqrt(2 ln N) and the Bonferroni best-vs-runner-up "
                                           "bar; --advantage flags an apparent win inside selection "
                                           "noise; coreglass/abba-stats/v1; exit 1 on findings")
    ab.add_argument("--trials", type=int, required=True, metavar="N",
                    help="number of benchmark candidates the winner was picked from (>= 2)")
    ab.add_argument("--sigma", type=float, default=None, metavar="S",
                    help="per-arm measurement stddev in the metric's units")
    ab.add_argument("--advantage", type=float, default=None, metavar="D",
                    help="measured best-vs-runner-up gap in the same units as --sigma; "
                         "flagged when below the Winner's Curse bar")
    ab.add_argument("--alpha", type=float, default=abba_stats.DEFAULT_ALPHA, metavar="A",
                    help="family-wise significance level split over the comparisons (default 0.05)")
    ab.add_argument("--json", action="store_true", help="emit the abba-stats/v1 JSON report")
    ab.add_argument("-o", "--out", help="also write the report to a file")
    ab.set_defaults(fn=lambda a: _abba_stats_cmd(a, ab))

    sc = sub.add_parser("spc", help="I-MR control chart over repeat runs (Workbook #295): measured 3-sigma "
                                    "limits, Western Electric rules 1-4, noise threshold; exit 1 on findings")
    sc.add_argument("path", nargs="?", metavar="SERIES.json",
                    help='run-ordered list of numbers, or {"metric": NAME, "values": [...]}')
    sc.add_argument("--baseline", type=_positive_int, metavar="N",
                    help="set the limits from the first N points only (default: all; minimum 8)")
    ba = sub.add_parser("abab", help="run two commands A B A B ... on the same load and summarize the paired "
                                     "gains as a coreglass/abab/v1 receipt (Workbook #295)")
    ba.add_argument("--a", metavar="CMD", help="reference shell command")
    ba.add_argument("--b", metavar="CMD", help="candidate shell command")
    ba.add_argument("--load", action="append", metavar="NAME",
                    help="load name; replaces an unquoted {load} in both commands. Repeat for more loads")
    ba.add_argument("--pairs", type=_positive_int, default=repeatability.DEFAULT_PAIRS, metavar="N",
                    help="A B pairs per load (default 8, minimum 5)")
    ba.add_argument("--warmup", type=_non_negative_int, default=1, metavar="N",
                    help="discarded runs of each arm before the pairs of each load (default 1)")
    ba.add_argument("--metric", metavar="NAME", help="metric name in the receipt (default wall_s)")
    ba.add_argument("--metric-regex", metavar="RE",
                    help="read the metric from the last match in the output (one capture group) "
                         "instead of the wall time")
    ba.add_argument("--better", choices=("higher", "lower"),
                    help="direction of the metric (default lower for wall time; required with --metric-regex)")
    ba.add_argument("--timeout", type=_positive_float, default=600.0, metavar="SEC",
                    help="limit per run (default 600)")
    ba.add_argument("--samples", metavar="SAMPLES.json",
                    help="summarize recorded ABAB pairs instead of running commands")
    asp = sub.add_parser("abab-stop", help="did this ABAB series already decide at the fewest pairs? "
                                           "Per-load verdicts (as abab) and the prospective pair count for "
                                           "0.8 power; stop only when every load is b-better inside its "
                                           "budget; exit 1 when the benchmark must keep running or cannot "
                                           "decide (RSI-1: most of a benchmark's cost is runs no gate needs)")
    asp.add_argument("path", type=Path, metavar="SAMPLES.json",
                     help='recorded pairs, {"better": "higher"|"lower", "loads": [{"load": NAME, "pairs": [[a, b], ...]}]}')
    asp.add_argument("--max-pairs", type=_positive_int, default=16, metavar="N",
                     help="largest pair count the power check may call for (default 16, minimum 5)")
    asp.add_argument("--emit", metavar="RECEIPT.json", help="also write the JSON receipt")
    asp.add_argument("--json", action="store_true", help="print the JSON receipt")
    asp.set_defaults(fn=lambda a: _abab_stop_cmd(a, asp))
    ba.add_argument("--selftest", action="store_true",
                    help="planted-error selftest (Workbook #355): write regressions into an honest seeded run and "
                         "check that abab and race-audit still catch each one; exit 1 on a miss")
    ra = sub.add_parser("race-audit", help="does B's win over A hold across loads? Wilson 95%% win-rate "
                                           "interval and flip budget over ABAB receipts (Workbook #295); "
                                           "exit 1 unless B stably wins")
    ra.add_argument("paths", nargs="*", metavar="ABAB.json", help="coreglass/abab/v1 receipts, 4 or more loads in total")
    ra.add_argument("--threshold", type=float, default=repeatability.DEFAULT_THRESHOLD, metavar="P",
                    help="win rate that the interval must clear (default 0.5)")
    ra.add_argument("--flip-budget", type=float, default=repeatability.DEFAULT_FLIP_BUDGET, metavar="F",
                    help="largest share of a load's runs that may reverse its winner (default 0.25)")
    for tool, rp in (("spc", sc), ("abab", ba), ("race-audit", ra)):
        rp.add_argument("--negative-control", action="store_true",
                        help="run the built-in known-bad and honest inputs; exit 1 if one is misjudged")
        rp.add_argument("--emit", metavar="RECEIPT.json", help="also write the JSON receipt")
        rp.add_argument("--json", action="store_true", help="print the JSON receipt")
        rp.set_defaults(fn=lambda a, tool=tool, rp=rp: _repeat_cmd(a, rp, tool))

    iq = sub.add_parser("inspect-quant", help="header-only quant inspector (<2s, Workbook #171c): "
                                             "crushed <Q8_0 bookends, IQ4_XS attention (M6 Vulkan crash), "
                                             "decode-slow BF16 lm_head; exit 1 on findings")
    iq.add_argument("path", type=Path, help="GGUF file or safetensors model directory")
    ig = sub.add_parser("inspect-gguf", help="header-only GGUF checks (Workbook #176): QAT/metadata mismatch, "
                                             "Muse-Glimmer RMSNorm bf16(w+1) canary, NVFP4 token_embd scale guard")
    ig.add_argument("path", nargs="?", type=Path,
                    help="optional GGUF file for header checks (canary always runs)")
    _tensor_xray_parser(sub)
    kvp = sub.add_parser("kv-cert-probe", help="per-layer KV certificate fallback-rate and warm-vs-priming "
                                               "break-even probe (Workbook #191): flags high-fallback early "
                                               "layers to auto-exclude; 10b-K/6b-V asymmetric tile bytes; "
                                               "exit 1 on findings")
    kvp.add_argument("path", type=Path,
                     help="JSON telemetry receipt (schema coreglass/kv-cert-telemetry/v1)")
    akv = sub.add_parser("attunekv", help="AttuneKV receiver-aware KV handoff (Workbook #327, "
                                          "arXiv:2612.37607): which transferred message positions one "
                                          "receiver token says to recompute and to keep, the output "
                                          "change of the eviction, bytes kept and tokens forwarded; "
                                          "exit 1 on findings")
    akv.add_argument("path", nargs="?", type=Path,
                     help="JSON handoff event (schema coreglass/attunekv-event/v1)")
    akv.add_argument("--demo", type=int, metavar="SEED",
                     help="run on a seeded toy cache instead of a file (numbers are marked demo)")
    akv.add_argument("--recompute", type=float, metavar="B",
                     help="share of message positions to recompute (default: the event's, else 0.10)")
    akv.add_argument("--retention", type=float, metavar="RHO",
                     help="share of message positions to keep by score (default: the event's, else 0.50)")
    akv.add_argument("--score", choices=attunekv.RETENTION_SCORES,
                     help="retention score (default: the event's, else removal)")
    akv.add_argument("--sweep", action="store_true",
                     help="also tabulate recompute 0 to 0.20 against retention 0.25 to 1")
    ksq = sub.add_parser("kvqsa-probe", help="hybrid SWA/Global KV sanity + QSA sparse-attention "
                                             "diagnostics (#15733): swa_full KV bloat, Hadamard "
                                             "rotation cosine drift, indexer-vs-gather bandwidth "
                                             "accounting, packed-INT4 phase regression (#15724); "
                                             "exit 1 on findings")
    ksq.add_argument("path", type=Path,
                     help="JSON telemetry receipt (schema coreglass/kvqsa-telemetry/v1)")
    pcp = sub.add_parser("prefix-cache-probe", help="prefix-cache delta-exactness and snapshot-staleness "
                                                    "probe: cached snapshot+delta must equal uncached, "
                                                    "snapshots keyed by generation and engine id; "
                                                    "exit 1 on findings")
    pcp.add_argument("path", type=Path,
                     help="JSON telemetry receipt (schema coreglass/prefix-cache-telemetry/v1)")
    dsd = sub.add_parser("dead-scan", help="dead-row scan over local safetensors weights: bit-exact "
                                           "+0.0/-0.0 dead rows and near-zero RMS plateau per 2-D "
                                           "tensor; quant dtypes reported not-measurable, never 0%%; "
                                           "exit 1 on findings")
    dsd.add_argument("path", type=Path, help=".safetensors file or model directory")
    dsd.add_argument("--fail-pct", type=float, default=dead_scan.DEFAULT_FAIL_PCT,
                     help="dead-row %% at/above which a tensor is a finding (default 0: any dead row fails)")
    dsd.add_argument("--near-rms", type=float, default=dead_scan.DEFAULT_NEAR_RMS,
                     help="row RMS below which a row counts as near-zero (default 1e-4)")
    dsd.add_argument("--near-fail-pct", type=float, default=None,
                     help="optional near-zero %% fail bar")

    mnx = sub.add_parser("metal-nax", help="offline G17G NAX op census over a .metallib "
                                           "container (Joshua #16531): wrapped AIR bitcode "
                                           "modules, MPP tensor_ops matmul2d cooperative ops, "
                                           "simdgroup_matrix signatures; zero GPU")
    mnx.add_argument("path", type=Path, help=".metallib file")

    th = sub.add_parser("train-health", help="training goodput and 6ND MFU, >=5%% checkpoint loss-drop "
                                             "contamination alerts, unclosed <think> rate, and score change vs "
                                             "reference run noise (Workbook #303/#304); exit 1 on findings")
    th.add_argument("path", type=Path, metavar="RECEIPT.json",
                    help="one or more of the sections run, checkpoint_losses, responses, scores")
    shp = sub.add_parser("sharpness", help="diagnostic only: forward KL after +/- Gaussian weight noise "
                                           "(sigma 1e-5, 10 directions); needs mlx-lm (Workbook #304)")
    shp.add_argument("model", type=Path, help="local, unquantized MLX model directory")
    shp.add_argument("texts", type=Path, help="UTF-8 file with one text per line")

    _race_parsers(sub)
    _kernel_roofline_parser(sub)
    _vk_bottleneck_parser(sub)
    _physical_bounds_parser(sub)
    _vk_decode_xray_parser(sub)
    _mem_cliff_parser(sub)
    _rank_timeline_parser(sub)
    _looped_moe_parser(sub)
    _moe_prune_audit_parser(sub)
    _optimizer_facts_parser(sub)
    _budget_parser(sub)
    _compression_parsers(sub)
    _memory_parser(sub)
    _quant_parser(sub)
    _agent_parsers(sub)
    _causal_parser(sub)
    for parser in (roof, ptx, loc, gt, iq, ig, kvp, akv, ksq, pcp, dsd, mnx, th, shp):
        parser.add_argument("--json", action="store_true", help="print the receipt as JSON")
        parser.add_argument("--emit", type=Path, help="write a JSON receipt for coreglass xray")
        parser.set_defaults(fn=_preflight_cmd, parser=parser)

    ev = sub.add_parser("eval", help="host-isolated eval: NANOCLIMB_SCORE, roofline distance (y - y*), "
                                     "streaming RTF p50/p95 and VRAM drift")
    ev.add_argument("paths", nargs="*", metavar="RECEIPT",
                    help="roofline or xray receipt(s) to score (coreglass/roofline/v1, coreglass/xray-report/v2)")
    ev.add_argument("--host", metavar="NAME", help="run the host's configured LLM probe on this isolated "
                                                   "hosts.toml target (same blocker gates as run)")
    ev.add_argument("--stream", type=Path, action="append", metavar="FILE",
                    help="saved step receipt with token_unix (+mem_gb) for RTF/VRAM counters; repeatable")
    ev.add_argument("--realtime-tok-s", type=float, default=10.0,
                    help="real-time reference rate R: rtf = gap * R (default %(default)s)")
    ev.add_argument("--bucket-s", type=float, default=streaming.BUCKET_S,
                    help="RTF bucket length in seconds (default %(default)s)")
    ev.add_argument("--prompt-tokens", type=_positive_int, help="override the host's llm_prompt_tokens")
    ev.add_argument("--gen-tokens", type=_positive_int, help="override the host's llm_gen_tokens")
    ev.add_argument("--force", action="store_true",
                    help="eval despite blockers (held GPU lock, load, running engine)")
    ev.add_argument("--device", choices=tco.device_names(),
                    help="stamp measured decode tok/s with tokens-per-dollar + "
                         "cluster-cost multipliers for this device")
    ev.add_argument("--tco-ref", action="append", metavar="NAME",
                    choices=tco.device_names(), default=None,
                    help="TCO reference device (repeatable; default H100 + GB300)")
    ev.add_argument("--amortization-hours", type=_positive_int, default=tco.AMORTIZATION_HOURS,
                    help="TCO write-off window (default %(default)s = 3y 24/7)")
    ev.add_argument("--usd-per-kwh", type=_non_negative_float, default=tco.USD_PER_KWH,
                    help="electricity price for TCO (default %(default)s)")
    ev.add_argument("--emit", type=Path, help="write the coreglass/eval/v1 receipt here")
    ev.add_argument("--json", action="store_true", help="print the eval receipt as JSON")
    ev.set_defaults(fn=_eval_cmd, parser=ev)

    tc = sub.add_parser("tco", help="throughput-per-dollar: tokens/$ and the effective "
                                    "cluster-cost multiplier vs H100/GB300 for a device")
    tc.add_argument("--tok-s", type=_positive_float, required=True,
                    help="measured decode rate to price")
    tc.add_argument("--device", required=True, choices=tco.device_names(),
                    help="device the rate was measured on")
    tc.add_argument("--ref", action="append", metavar="NAME", choices=tco.device_names(),
                    default=None, help="reference device (repeatable; default H100 + GB300)")
    tc.add_argument("--amortization-hours", type=_positive_int, default=tco.AMORTIZATION_HOURS,
                    help="hours over which the price of the device is spread (default %(default)s, 3 years)")
    tc.add_argument("--usd-per-kwh", type=_non_negative_float, default=tco.USD_PER_KWH,
                    help="price of electricity in USD per kWh (default %(default)s)")
    tc.add_argument("--json", action="store_true", help="print the coreglass/tco/v1 receipt")
    tc.set_defaults(fn=_tco_cmd, parser=tc)

    lv = sub.add_parser("live", help="stream counters from a host (or replay a capture) into the live dashboard")
    lv.add_argument("host", help="hosts.toml name, ssh alias, or 'local'; ignored with --replay")
    lv.add_argument("--hz", type=float, default=10, help="samples per second (default %(default)s)")
    lv.add_argument("--record", help="capture path (default captures/<host>-<UTC>.jsonl)")
    lv.add_argument("--port", type=int, default=8777, help="port of the dashboard on 127.0.0.1 (default %(default)s)")
    lv.add_argument("--seconds", type=float, help="stop after this many seconds")
    lv.add_argument("--headless", action="store_true", help="record only, no dashboard")
    lv.add_argument("--replay", help="play a recorded capture .jsonl through the dashboard instead")
    lv.add_argument("--speed", type=float, default=1.0, help="replay speed multiplier")
    lv.set_defaults(fn=lambda a: live.run(
        "local" if a.host == "local" else remote.resolve(a.host)["ssh"], a.hz,
        a.record or f"captures/{a.host}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.jsonl",
        a.port, a.seconds, not a.headless, a.replay, a.speed))

    hs = sub.add_parser("hosts", help="preflight each target: reachable, arch, model, quiet, GPU lock, MLX")
    hs.add_argument("names", nargs="*", help="hosts.toml names or ssh aliases (default: every configured host)")
    hs.set_defaults(fn=lambda a: remote.hosts_cmd(a.names))

    dr = sub.add_parser("doctor", aliases=["probe"],
                        help="which profiling backends are live on a target (Honeykrisp AGX, ANE, RADV, Xe, CUDA, "
                             "Metal, CPU), why the others are not, and the capture command `xray` reads")
    dr.add_argument("target", nargs="?", default="local", help="hosts.toml name, ssh alias, or 'local' (default)")
    dr.add_argument("--json", action="store_true", help="print the backend table as JSON")
    dr.set_defaults(fn=lambda a: doctor.doctor_cmd(a.target, a.json))

    cs = sub.add_parser("check-specs", help="check the spec pack in specs/ by machine: ULP and rounding contracts, GPU "
                                            "spill and occupancy ceilings, and Neural Engine timeout and register "
                                            "bounds, against themselves, against the constants in the code, and "
                                            "against a file of measurements; no GPU needed; exit 1 on violations")
    cs.add_argument("evidence", type=Path, nargs="?", metavar="EVIDENCE.json",
                    help="a coreglass/spec-evidence/v1 file of observations to judge; without it only the pack is checked")
    cs.add_argument("--specs", type=Path, metavar="DIR",
                    help="the folder of spec files; without it, the specs/ folder of the checkout")
    cs.add_argument("--json", action="store_true", help="print the report as JSON")
    cs.set_defaults(fn=lambda a: _check_specs(a, cs))

    rn = sub.add_parser("run", help="capture a host while running steps on it; refuses unless the host is quiet")
    rn.add_argument("host", help="hosts.toml name or ssh alias")
    rn.add_argument("--step", action="append", default=[], metavar="LABEL=CMD", help="shell step on the target")
    rn.add_argument("--gpu-step", action="append", default=[], metavar="LABEL=CMD", help="step run under the GPU lock")
    rn.add_argument("--probe", action="store_true", help="add the built-in P/E spin + MLX matmul steps (default "
                                                         "when no steps are given)")
    rn.add_argument("--seconds", type=float, default=10, help="length of each built-in probe step")
    rn.add_argument("--baseline", type=float, default=8, help="idle seconds before the first and after the last step")
    rn.add_argument("--gap", type=float, default=4, help="idle seconds between steps")
    rn.add_argument("--hz", type=float, default=10, help="samples per second (default %(default)s)")
    rn.add_argument("--port", type=int, default=8777, help="port of the dashboard on 127.0.0.1 (default %(default)s)")
    rn.add_argument("--headless", action="store_true", help="record only, no dashboard")
    rn.add_argument("--force", action="store_true", help="run even if the host is busy or its GPU lock is held")
    rn.add_argument("--wait", type=duration, default=0, metavar="TIME",
                    help="wait up to TIME (e.g. 600, 45m, 3h) for a busy host to become ready, then run")
    rn.add_argument("--record", help="capture path (default captures/<host>-<UTC>.jsonl)")
    rn.add_argument("--set", action="append", default=[], type=setting, metavar="KEY=VALUE",
                    help="override one hosts.toml key for this run; VALUE is TOML when it parses as TOML "
                         "(e.g. llm_prompt_tokens=8192, env={VK_DRIVER_FILES=\"/x.json\"}), else a plain string")
    rn.set_defaults(fn=lambda a: remote.run_cmd(
        a.host, [s.split("=", 1) for s in a.step], [s.split("=", 1) for s in a.gpu_step], a.probe, a.hz, a.port,
        not a.headless, a.force, a.baseline, a.gap, a.seconds, a.record, wait=a.wait, overrides=dict(a.set)))

    ph = sub.add_parser("phases", help="per-phase means of a capture (idle baseline + each run step): CPU, GPU, "
                                       "engine busy, power; the producer acceptance check")
    ph.add_argument("capture", help="captures/<file>.jsonl (uses <file>.run.json for step windows when present)")
    ph.add_argument("--json", action="store_true", help="print the means as JSON")
    ph.set_defaults(fn=lambda a: remote.phases_cmd(a.capture, a.json))

    lg = sub.add_parser("ledger", help="daily performance ledger: run the frozen suite (ledger.toml) on every "
                                       "target and update docs/LEDGER.md")
    lsub = lg.add_subparsers(required=True)
    lr = lsub.add_parser("run", help="measure every target and stack, then the macOS reference")
    lr.add_argument("--only", action="append", default=[], metavar="HOST", help="hosts.toml name (repeatable)")
    lr.add_argument("--no-reference", action="store_true", help="skip the macOS reference")
    scope = lr.add_mutually_exclusive_group()
    scope.add_argument("--stack", action="append", default=[], metavar="LABEL",
                       help="only this stack (repeatable); skips the server cells")
    scope.add_argument("--cells-only", action="store_true", help="only the server cells ([[cells]] in ledger.toml)")
    lr.add_argument("--late", action="store_true", help="mark rows as measured after the day's 10:00 UTC run")
    lr.set_defaults(fn=lambda a: ledger.run_cmd(a.only, not a.no_reference, a.stack, cells_only=a.cells_only,
                                                late=a.late))
    ex = sub.add_parser("export", help="export any Coreglass view to a shareable PNG or SVG image")
    ex.add_argument("--view", required=True, choices=export.VIEWS,
                    help="live|run|replay|compare|xray|diff")
    ex.add_argument("--name", help="run/replay capture or xray receipt (path or captures/ name)")
    ex.add_argument("--names", help="compare view: comma-separated CAPTURE[#STEP][=LABEL] specs")
    ex.add_argument("--before", help="diff view: before receipt")
    ex.add_argument("--after", help="diff view: after receipt")
    ex.add_argument("--gate", type=float, metavar="PCT", help="diff view: flag regressions over PCT%%")
    ex.add_argument("--counter-gate", type=_non_negative_float, metavar="PCT",
                    help="diff view: flag a kernel counter that got worse by more than PCT%%, as "
                         "`xray --diff --counter-gate` does")
    ex.add_argument("--top", type=_positive_int, metavar="N",
                    help="xray/diff view: the most rows of each list (default 15 for xray, 10 for diff)")
    ex.add_argument("--app", default="http://127.0.0.1:8777",
                    help="running app's URL (live view source, default %(default)s)")
    ex.add_argument("-o", "--out", required=True, metavar="FILE.png|.svg", help="image to write; a .png also leaves the .svg beside it")
    ex.add_argument("--scale", type=float, default=2.0, help="PNG raster scale (default %(default)s)")
    ex.add_argument("--theme", choices=("synthwave", "omarchy"), default="synthwave",
                    help="colors of the image: synthwave, or your current Omarchy theme (default %(default)s)")
    ex.set_defaults(fn=_export_cmd)

    lm = lsub.add_parser("mark", help="mark one row contaminated (kept on the page, never a baseline or reference)")
    lm.add_argument("date", help="ledger day, e.g. 2026-10-06")
    lm.add_argument("chip", help="the row's Mac, as on the page (e.g. 'M1 Ultra')")
    lm.add_argument("stack", help="the row's stack (e.g. 'macOS reference')")
    lm.add_argument("reason", help="why the row is contaminated; the ledger page shows it on the row")
    lm.set_defaults(fn=lambda a: ledger.mark_cmd(a.date, a.chip, a.stack, a.reason))
    la = lsub.add_parser("add", help="merge a row from finished ledger captures that a run never merged")
    la.add_argument("host", help="hosts.toml name")
    la.add_argument("stack", help="stack label from ledger.toml")
    la.add_argument("captures", nargs="+", help="captures/ledger-*.jsonl (with their .run.json)")
    la.set_defaults(fn=lambda a: ledger.add_cmd(a.host, a.stack, a.captures))
    lsub.add_parser("render", help="rewrite docs/LEDGER.md from docs/ledger.json").set_defaults(
        fn=lambda a: ledger.render_cmd())

    hk = sub.add_parser("hawkeye", help="the Hawkeye 10-strategy x per-chip unit-test matrix: "
                                        "naive + optimized kernels, profiler checks, guides")
    hsub = hk.add_subparsers(dest="hawkeye_cmd", required=True)
    hsub.add_parser("list", help="chips x strategies coverage table").set_defaults(
        fn=lambda a: _hawkeye(hawkeye.list_cmd))
    hs = hsub.add_parser("show", help="one cell's config, check contract and guide")
    hs.add_argument("chip", help=_HAWKEYE_CHIP)
    hs.add_argument("strategy", help=_HAWKEYE_STRATEGY)
    hs.set_defaults(fn=lambda a: _hawkeye(hawkeye.show_cmd, a.chip, a.strategy))
    hsub.add_parser("validate", help="validate every cell's config.json and files").set_defaults(
        fn=lambda a: _hawkeye(hawkeye.validate_cmd))
    hc = hsub.add_parser("check", help="score a hawkeye-check receipt against a cell")
    hc.add_argument("chip", help=_HAWKEYE_CHIP)
    hc.add_argument("strategy", help=_HAWKEYE_STRATEGY)
    hc.add_argument("receipt", help="hawkeye-check receipt JSON to score")
    hc.set_defaults(fn=lambda a: _hawkeye(hawkeye.check_cmd, a.chip, a.strategy, a.receipt))

    g = sub.add_parser("guard", help="Workbook integrity guards: torch.compile "
                                     "integer-attribute recompile storms, Iso-Token vs "
                                     "Iso-Time claim checks, selective-quant manifests, "
                                     "TensorLean static PTX/kernel bug patterns")
    gsub = g.add_subparsers(dest="guard_cmd", required=True)
    gr = gsub.add_parser("recompiles", help="torch.compile integer-attribute "
                                            "recompile-storm detector: scan .py source "
                                            "statically, or a dynamo recompiles log at "
                                            "runtime")
    gr.add_argument("paths", nargs="+", metavar="PATH",
                    help=".py source (static scan) or dynamo recompiles log text")
    gr.add_argument("--limit", type=_positive_int, metavar="N",
                    default=guards.DEFAULT_RECOMPILE_LIMIT,
                    help="recompiles per code object that count as a storm "
                         "(dynamo cache_size_limit; default 8)")
    gr.add_argument("--emit", metavar="RECEIPT.json",
                    help="also write a coreglass/torch-compile-report/v1 receipt "
                         "for `coreglass xray`")
    gr.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gr.set_defaults(fn=lambda a: _guard_cmd(a, gr))
    gi = gsub.add_parser("iso", help="Iso-Time vs Iso-Token guard: warn when a "
                                     "speedup claim is iso-token only, with no "
                                     "wall-clock throughput parity")
    gi.add_argument("path", help="claim JSON (baseline/candidate or arms, each "
                               "with tokens and optional wall_s/wall_ms)")
    gi.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gi.set_defaults(fn=lambda a: _guard_cmd(a, gi))
    gq = gsub.add_parser("quant-manifest", help="selective-quantization manifest "
                                                "guard: conv projections, candidate "
                                                "selectors and norms must stay "
                                                "BF16/FP32")
    gq.add_argument("path", help="manifest JSON (layers/tensors entries or a "
                                 "flat name->dtype map)")
    gq.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gq.set_defaults(fn=lambda a: _guard_cmd(a, gq))
    gp = gsub.add_parser("ptx", help="Workbook #88 TensorLean static PTX/kernel "
                                     "bug-pattern gate: int32 index wrap near "
                                     "2^31, sm_120/sm_121 async-proxy sync "
                                     "hazards, unaligned scale and empty-KV "
                                     "boundaries")
    gp.add_argument("paths", nargs="+", metavar="PATH",
                    help=".cu/.cuh/.h/.hpp/.cc/.cpp/.ptx files or directories")
    gp.add_argument("--emit", metavar="RECEIPT.json",
                    help="also write a coreglass/ptx-gate-report/v1 receipt")
    gp.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gp.set_defaults(fn=lambda a: _guard_cmd(a, gp))
    gc = gsub.add_parser("spec-cliff", help="Workbook #179 spec-verify cliff: "
                                            "find the first draft width B in a "
                                            "1..16 sweep whose per-token verify "
                                            "cost regresses")
    gc.add_argument("path", help="sweep JSON: [{\"batch\": B, \"ms\": T}] or "
                               "{\"rows\": [...]}")
    gc.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gc.set_defaults(fn=lambda a: _guard_cmd(a, gc))
    gn = gsub.add_parser("ne00", help="Workbook #179 ne[0] width-alignment drop "
                                      "detector: unaligned innermost widths "
                                      "slower than the aligned median")
    gn.add_argument("path", help="width-sweep JSON: [{\"ne0\": N, \"ms\"|\"tok_s\"}]")
    gn.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gn.set_defaults(fn=lambda a: _guard_cmd(a, gn))
    gd = gsub.add_parser("dflash-copy", help="Workbook #179 DFlash host-copy "
                                             "prefill canary: host<->device "
                                             "copies inside the prefill window")
    gd.add_argument("path", help="trace JSON: {\"events\": [...]} or a bare event list")
    gd.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gd.set_defaults(fn=lambda a: _guard_cmd(a, gd))
    gv = gsub.add_parser("vulkan-ts", help="Workbook #181 Honeykrisp/KosmicKrisp "
                                           "Vulkan timestamp guard: query pool "
                                           "<4096, per-dispatch CB fallback on "
                                           "zero/duplicate timestamps")
    gv.add_argument("path", help="profile-spec JSON (query_pool_size, timestamps)")
    gv.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gv.set_defaults(fn=lambda a: _guard_cmd(a, gv))
    gg = gsub.add_parser("gdn-split", help="Workbook #181 GDN split-invariance: "
                                           "outputs must be bitwise identical "
                                           "across split factors")
    gg.add_argument("path", help="case JSON: {\"outputs\": [{\"split\", \"tensor\"}]}")
    gg.add_argument("--preset", choices=["qwen-528"], default=None,
                    help="pin the case to the Qwen GDN launch contract: "
                         "block_size=528 on every arm, exactly one "
                         "num_splits=1 reference arm")
    gg.add_argument("--ulp", type=int, default=0, metavar="N",
                    help="relax the bitwise check to an N-ULP bound")
    gg.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gg.set_defaults(fn=lambda a: _guard_cmd(a, gg))
    gs = gsub.add_parser("spark-sync", help="Workbook #181 DGX Spark "
                                            "CU_CTX_SCHED_BLOCKING_SYNC check: "
                                            "async launches make wall timings "
                                            "undercount")
    gs.add_argument("path", help="receipt JSON (device, env, ctx_flags)")
    gs.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gs.set_defaults(fn=lambda a: _guard_cmd(a, gs))
    gf = gsub.add_parser("fp16-promote", help="Workbook #186 fp16-scale -> "
                                             "fp32-matmul promotion detector: "
                                             "fp16 scales in fp32 accumulation, "
                                             "per-element promote inside loops")
    gf.add_argument("paths", nargs="+", metavar="PATH",
                    help="kernel source files (.metal/.cu/.cpp/.h/...)")
    gf.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gf.set_defaults(fn=lambda a: _guard_cmd(a, gf))
    gj = gsub.add_parser("vision-enc", help="Workbook #186 use_ij_pos_encoding "
                                            "vision check: the encoder needs "
                                            "the i,j grid flag or it falls back "
                                            "to learned 1-D positions")
    gj.add_argument("path", help="model/vision config JSON")
    gj.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gj.set_defaults(fn=lambda a: _guard_cmd(a, gj))
    gk = gsub.add_parser("kv-bf16", help="Workbook #179 sm_120/sm_121 verify-path "
                                         "KV dtype check: KV must stay bf16")
    gk.add_argument("path", help="receipt JSON (kv_dtype/kv_cache_dtype)")
    gk.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gk.set_defaults(fn=lambda a: _guard_cmd(a, gk))
    gm = gsub.add_parser("moe-war", help="Workbook #181 MoE write-after-read "
                                         "hazard: expert-buffer writes with no "
                                         "barrier after in-flight reads")
    gm.add_argument("path", help="trace JSON: {\"events\": [...]} or a bare list")
    gm.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gm.set_defaults(fn=lambda a: _guard_cmd(a, gm))
    ga = gsub.add_parser("affine-scale", help="Workbook #186 bf16-vs-fp16 affine "
                                              "scale detector: mixed half dtypes "
                                              "in the dequant pair")
    ga.add_argument("path", help="kernel spec JSON (scale_dtype, bias_dtype, ...)")
    ga.add_argument("--json", action="store_true", help=_GUARD_JSON)
    ga.set_defaults(fn=lambda a: _guard_cmd(a, ga))
    gdr = gsub.add_parser("dequant-roofline", help="Workbook #262 dequant-redundancy "
                                                 "roofline: decompressed output re-read by "
                                                 "the next matmul, and CUDA/Metal event-vs-HW "
                                                 "timer attribution split")
    gdr.add_argument("path", help="kernel trace JSON: {\"kernels\": [...]}")
    gdr.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gdr.set_defaults(fn=lambda a: _guard_cmd(a, gdr))
    glf = gsub.add_parser("lora-fusion-break", help="Workbook #260 LoRA fusion-breaking "
                                                    "dequant/recast split detector")
    glf.add_argument("path", help="per-layer launch JSON: {\"kernels\": [...]}")
    glf.add_argument("--json", action="store_true", help=_GUARD_JSON)
    glf.set_defaults(fn=lambda a: _guard_cmd(a, glf))
    gs = gsub.add_parser("spde", help="Workbook #183 sub-4-bit SPDE safety: "
                                      "prompt-critical tensors below 4 bpw "
                                      "(embeddings, norms/head, attn K/V)")
    gs.add_argument("path", help="tensor manifest JSON: {\"tensors\": [...]} or list")
    gs.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gs.set_defaults(fn=lambda a: _guard_cmd(a, gs))
    gbc = gsub.add_parser("bench-card", help="Workbook #216 benchmark-card "
                                             "discipline: cold fresh-prose vs "
                                             "reused/edit decode must be "
                                             "separated, and lookup_corpus "
                                             "(none|public|private) disclosed")
    gbc.add_argument("path", help="benchmark card JSON or {\"cards\": [...]}")
    gbc.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gbc.set_defaults(fn=lambda a: _guard_cmd(a, gbc))
    gl = gsub.add_parser("license-lint", help="Workbook #216 license provenance "
                                              "firewall: flags AGPL-3.0, "
                                              "LGPL-3.0, MITNC-1.0 copy traps "
                                              "and Mistral-MaaS non-OSI terms")
    gl.add_argument("path", help="license manifest JSON: strings, {name: lic} "
                                 "map, or {\"models\"/\"dependencies\": [...]}")
    gl.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gl.set_defaults(fn=lambda a: _guard_cmd(a, gl))
    gsy = gsub.add_parser("sycl-prof", help="Workbook #217 SYCL enable_profiling "
                                            "lint: profiling queues/events pay "
                                            "Level Zero V2 per-launch overhead "
                                            "on the hot path")
    gsy.add_argument("paths", nargs="+", metavar="PATH",
                     help="SYCL C++ sources or directories to scan")
    gsy.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gsy.set_defaults(fn=lambda a: _guard_cmd(a, gsy))
    gcb = gsub.add_parser("cuda-barrier", help="Workbook #246 static CUDA "
                                               "barrier and shared-memory "
                                               "hazard lint")
    gcb.add_argument("paths", nargs="+", metavar="PATH",
                     help="CUDA sources or directories to scan")
    gcb.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gcb.set_defaults(fn=lambda a: _guard_cmd(a, gcb))
    gnk = gsub.add_parser("nan", help="Workbook #294 static kernel audit: "
                                      "-ffast-math-unsafe isnan(), unclamped "
                                      "0x7fffffff router sentinels, and "
                                      "NaN-swallowing min/clamp/fminf/fmaxf "
                                      "across MSL/CUDA/WGSL/GLSL sources")
    gnk.add_argument("paths", nargs="+", metavar="PATH",
                     help="kernel sources or directories to scan")
    gnk.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gnk.set_defaults(fn=lambda a: _guard_cmd(a, gnk))
    gwr = gsub.add_parser("weight-residency",
                          help="Workbook #294 Pre-Ready Weight Residency "
                               "Gate: wired bytes verified against expected "
                               "before Request #1, speculative decode OFF "
                               "during the measurement")
    gwr.add_argument("paths", nargs="+", metavar="PATH",
                     help="residency receipt JSON files")
    gwr.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gwr.set_defaults(fn=lambda a: _guard_cmd(a, gwr))
    gsc = gsub.add_parser("spec-ctx", help="Workbook #217 report-field check: "
                                           "decode must be labelled plain vs "
                                           "speculative, and both "
                                           "context_configured and "
                                           "context_filled must be quoted")
    gsc.add_argument("path", help="report JSON or {\"reports\"/\"cards\": [...]}")
    gsc.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gsc.set_defaults(fn=lambda a: _guard_cmd(a, gsc))
    gsr = gsub.add_parser("staging-reset", help="Workbook #218 staging-slot "
                                                "reset parity: after a "
                                                ">=8k-token prompt the slot "
                                                "must be reset and post-prompt "
                                                "decode must hold baseline "
                                                "(Strata v0.2.36.1 regression)")
    gsr.add_argument("path", help="receipt JSON (prompt_tokens, staging_slot, "
                                  "baseline/post decode tok/s)")
    gsr.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gsr.set_defaults(fn=lambda a: _guard_cmd(a, gsr))
    gaq = gsub.add_parser("anec-quant", help="Workbook #224 (@anemll) ANEC "
                                           "manifest lint: HWX silent FP16 "
                                           "fallback, FP8 scale groups >64, "
                                           "and zero-point=-128 saturation")
    gaq.add_argument("path", help="ANEC manifest JSON (mil-hwxc *-anec-package)")
    gaq.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gaq.set_defaults(fn=lambda a: _guard_cmd(a, gaq))
    gmt = gsub.add_parser("macos-thermal", help="Workbook #224 macOS silent-"
                                              "throttle guard: PMU/CLPC "
                                              "speed-limit + GPU clock evidence "
                                              "and AC-wattage sag under a "
                                              "nominal thermal state")
    gmt.add_argument("path", help="probe capture: {samples: [...]} JSON or raw "
                                  "CGT_*/thermlog text")
    gmt.add_argument("--abort-at", type=int, default=mac_thermal.STATE_SERIOUS, choices=[0, 1, 2, 3],
                     help="abort when a sample's NSProcessInfo thermal state is at or "
                          "above this (0 nominal, 1 fair, 2 serious, 3 critical; "
                          "Workbook #359 default 2 — the quench `thermal >= 2` rule)")
    gmt.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gmt.set_defaults(fn=lambda a: _guard_cmd(a, gmt))
    gslc = gsub.add_parser("slc-rotation", help="Workbook #359 (DeeStiz/quench) hot-cache "
                                               "guard: a decode microbenchmark that re-reads "
                                               "one weight buffer runs SLC-resident and reports "
                                               "cache bandwidth as tok/s — require an 8-buffer "
                                               "weight rotation in the receipt, or plan one")
    gslc.add_argument("path", nargs="?", help="receipt JSON with weight_buffer_rotation "
                                              "block(s) — a path decides; the plan options "
                                              "below are for planning without one")
    gslc.add_argument("--weight-bytes", type=float, help="plan mode: one weight buffer's bytes")
    gslc.add_argument("--buffers", type=int, default=bench_gates.SLC_ROTATION_BUFFERS,
                      help="plan mode: rotation depth (default 8)")
    gslc.add_argument("--slc-bytes", type=float, help="plan mode: SLC size for the exceeds-SLC check")
    gslc.add_argument("--json", action="store_true", help=_GUARD_JSON)
    gslc.set_defaults(fn=lambda a: _guard_cmd(a, gslc))

    pr = sub.add_parser("parity", help="Workbook #217/#219 parity gates: "
                                       "generator-vs-trainer logprob drift and "
                                       "post-long-prompt staging-slot reset")
    psub = pr.add_subparsers(dest="parity_cmd", required=True)
    pl = psub.add_parser("logprob", help="ArtRL GDN parity: max |delta_logp| "
                                       "and %% steps over the nats tolerance "
                                       "(Inductor RoPE / fused GDN gate drift)")
    pl.add_argument("generator", help="generator logprobs JSON list or JSONL")
    pl.add_argument("trainer", help="trainer logprobs JSON list or JSONL")
    pl.add_argument("--tol-nats", type=_non_negative_float, default=5.0,
                    help="|delta_logp| fail threshold in nats (default 5)")
    pl.add_argument("--json", action="store_true", help="print the report as JSON")
    pl.set_defaults(fn=lambda a: _parity_cmd(a, pl))
    cg = sub.add_parser("cgroup", help="cgroup v2 memory profiler: two-rung "
                                       "memory.current + memory.peak sampling "
                                       "and a headroom memory.max sizer")
    cg.add_argument("root", metavar="DIR",
                    help="cgroup v2 directory to read (memory.current, "
                         "memory.peak)")
    cg.add_argument("--seconds", type=float, default=60.0,
                    help="sample for this long (default 60)")
    cg.add_argument("--hz", type=float, default=1.0,
                    help="sample rate in Hz (default 1)")
    cg.add_argument("--size", action="store_true",
                    help="one-shot two-rung read + headroom sizing, no sampling")
    cg.add_argument("--headroom", type=float, default=1.3,
                    help="memory.max = peak x this factor (default 1.3)")
    cg.add_argument("--json", action="store_true", help="print the report as JSON")
    cg.set_defaults(fn=_cgroup_cmd)

    td = sub.add_parser("tco-diff", help="throughput-per-dollar TCO regression diff between two "
                        "receipts (a price list, or JSON from tco, eval --device or xray --device; "
                        "Joshua #15800): per-device decode_tok_s, "
                        "tok/$ and J/tok deltas across Apple Silicon, Arc B60, RX 9070, "
                        "RTX 5060 Ti and GB10, plus a worst-regression CI gate")
    td.add_argument("baseline", metavar="BASELINE.json", help="receipt of the run to compare against")
    td.add_argument("candidate", metavar="CANDIDATE.json", help="receipt of the run under test")
    td.add_argument("--json", action="store_true",
                    help="print the coreglass/tco-diff/v1 report instead of the markdown table")
    td.add_argument("--fail-on-regression", type=float, metavar="PCT", default=None,
                    help="exit 3 when the worst regression row fell more than PCT percent "
                         "(matched devices only; 'new'/'removed' rows stay informational), "
                         "or when no device was measured on both sides")
    td.add_argument("-o", "--out", help="write the report to a file instead of stdout "
                                      "(markdown, or JSON with --json)")
    td.set_defaults(fn=lambda a: _tco_diff_cmd(a, td))

    fp = sub.add_parser("forge-profile", help="summarize an ANEMLL Forge GPU profile, or compare two "
                                              "(prefill and decode speedup, thermal verdict)")
    fp.add_argument("profile", metavar="PROFILE",
                    help="profile_results.json, or a posted summary with a ```json block; the baseline when comparing")
    fp.add_argument("candidate", metavar="CANDIDATE", nargs="?",
                    help="second profile; prints CANDIDATE speedups over PROFILE")
    fp.add_argument("--json", action="store_true", help="print the report as JSON")
    fp.set_defaults(fn=_forge_profile_cmd, parser=fp)

    ags = sub.add_parser("agx-stats", help="registers, scratch and spills of every AGX shader in a compiler log "
                                           "(AGX_MESA_DEBUG=shaderdb), no GPU needed (Workbook #321); exit 1 on findings")
    ags.add_argument("path", type=Path, metavar="LOG", help="stderr of the compile, offline or in a Vulkan app")
    ags.add_argument("--expect", type=_positive_int, metavar="N",
                     help="how many shaders must be in the log; a refused shader prints no line")
    rp = sub.add_parser("reg-pressure", help="arch-aware register-pressure lint of a compiler log "
                                             "(AGX_MESA_DEBUG=shaderdb, INTEL_DEBUG=cs, RADV_DEBUG=shaderstats, "
                                             "ptxas -v), no GPU needed (Workbook #356); exit 1 on findings")
    rp.add_argument("path", type=Path, metavar="LOG",
                    help="stderr of the compile or the cuobjdump/ptxas resource dump")
    shp = sub.add_parser("shader-profile", help=shader_profile.CLI_HELP)
    shp.add_argument("path", type=Path, metavar="CAPTURE.json", help=shader_profile.MANIFEST_HELP)
    shp.add_argument("--live", action="store_true", help=shader_profile.LIVE_HELP)
    shp.set_defaults(fn=lambda a: _emit_report(a, shp, lambda: shader_profile.inspect(a.path, live=a.live),
                                              shader_profile.describe))
    st = sub.add_parser("spec-tau", help="speculative-decode report stratified by realized acceptance tau: "
                                         "which acceptance bands pay, and whether the pooled mean hides a "
                                         "losing band (Workbook #355); exit 1 on findings")
    st.add_argument("path", type=Path, metavar="RECEIPT.json",
                    help="a coreglass/spec-tau/v1 receipt: rounds with offered/accepted/draft_ms/verify_ms, plus "
                         "plain_tokens/plain_ms of the no-draft baseline")
    for p_ in (rp, st, shp):
        p_.add_argument("--json", action="store_true", help="print the JSON receipt")
        p_.add_argument("--emit", type=Path, metavar="RECEIPT.json", help="also write the JSON receipt")
    rp.set_defaults(fn=lambda a: _emit_report(a, rp, lambda: reg_pressure.inspect(a.path), reg_pressure.describe))
    st.set_defaults(fn=lambda a: _emit_report(a, st, lambda: spec_tau.inspect(a.path), spec_tau.describe))
    xov = sub.add_parser("split-crossover", help="which engine each phase of a split run favors, joined from two "
                                                 "roofline receipts: does the narrow-vs-wide crossover reach at this "
                                                 "shape (Workbook #5 / combination 11); exit 1 on findings")
    xov.add_argument("path", type=Path, metavar="RECEIPT.json",
                     help="a coreglass/split-crossover/v1 receipt: {ane: roofline receipt, gpu: roofline receipt, "
                          "measured: {prefill_ms: {engine: ms}, decode_ms: {engine: ms}, _split_ms: ms}}")
    xov.add_argument("--json", action="store_true", help="print the JSON receipt")
    xov.add_argument("--emit", type=Path, metavar="RECEIPT.json", help="also write the JSON receipt")
    xov.set_defaults(fn=lambda a: _emit_report(a, xov, lambda: split_crossover.inspect(a.path),
                                               split_crossover.describe))
    cmt = sub.add_parser("comm-trace", help="latency of exchanges between Macs, for payloads up to 64 KiB and above, "
                                            "per link and rank (Workbook #321)")
    cmt.add_argument("traces", nargs="+", metavar="LINK=FILE",
                     help="stderr of an AGX Mesh rank with GGML_AGX_COMM_STATS=2, or coreglass/comm-trace/v1 JSON")
    brc = sub.add_parser("bench-receipt", help="benchmark average with the standard deviation carried over from every "
                                               "cell, and a tampering audit per run (Workbook #320); exit 1 on findings")
    brc.add_argument("path", type=Path, metavar="RECEIPT.json", help="a coreglass/bench-receipt/v1 receipt")
    agr = sub.add_parser("attn-grad", help="does the attention backward pass hold a full score matrix, and does a "
                                           "batch slice get the gradient its copy gets? (Workbook #335); exit 1 on "
                                           "findings")
    agr.add_argument("path", type=Path, metavar="RECEIPT.json", help="a coreglass/attn-grad/v1 receipt")
    agr.add_argument("--tol", type=float, metavar="FRACTION",
                     help="largest difference allowed between a view's gradient and its copy's, as a fraction of "
                          "the copy's largest gradient; without it and without tolerance in the receipt, they must "
                          "be the same numbers")
    bpy = sub.add_parser("batch-parity", help="does each stream decode the same in a mixed batch as alone, across the "
                                              "joins and leaves of the batch? (Workbook #332); exit 1 on findings")
    bpy.add_argument("path", type=Path, metavar="RECEIPT.json", help="a coreglass/batch-parity/v1 receipt")
    bpy.add_argument("--tol-nats", type=float, metavar="NATS",
                     help="largest logprob change allowed; without it and without tolerance_nats in the receipt, "
                          "logprob changes are reported and only token ids are gated")
    bsw = sub.add_parser("b-sweep", help="does a matmul give a row the same number at every batch size, and which "
                                         "summation order over K gave another one? (Workbook #334); exit 1 on findings")
    bsw.add_argument("path", nargs="?", type=Path, metavar="RECEIPT.json", help="a coreglass/b-sweep/v1 receipt")
    bsw.add_argument("--probe", type=int, metavar="K",
                     help="print a receipt without runs instead, with K terms that cancel: run them through the engine "
                          "and add its outputs")
    bsw.add_argument("--dtype", choices=tuple(b_sweep.DTYPES), help="with --probe: arithmetic of the sum (default fp32)")
    ane = sub.add_parser("ane-energy", help="energy of the Neural Engine, CPU, GPU and DRAM of a Mac from IOReport, "
                                            "read without root (Workbook #334); exit 1 on findings")
    ane.add_argument("path", nargs="?", type=Path, metavar="RECEIPT.json", help="a coreglass/ane-energy/v1 receipt")
    ane.add_argument("--host", metavar="HOST",
                     help="read a Mac instead: a hosts.toml name, an ssh alias or local; it needs python3")
    ane.add_argument("--seconds", type=float, metavar="S", help="with --host: shortest window to measure (default 5)")
    ane.add_argument("--run", metavar="CMD",
                     help="with --host: shell command to run on that Mac during the window, with no time limit")
    ane.add_argument("--save", type=Path, metavar="OUT.json", help="with --host: write the receipt")
    ane.add_argument("--expect-ane", action="store_true",
                     help="the work was meant for the Neural Engine: no ANE energy is a finding")
    rqa = sub.add_parser("requant-audit", help="were quantized codes written twice with no record of it? Codes on a "
                                               "coarse lattice, empty codes, and sealed units that changed between "
                                               "checkpoints (Workbook #332); exit 1 on findings")
    rqa.add_argument("path", type=Path, metavar="RECEIPT.json|MODEL.gguf|EXL3_DIR",
                     help="a coreglass/requant-receipt/v1 receipt; a GGUF file, whose Q8_0, Q4_K, IQ4_XS and IQ4_NL "
                          "tensors are read; or a safetensors file or directory, whose EXL3 tensors are compared "
                          "with config.json and quantization_config.json beside them")
    rqa.add_argument("--blocks", type=int, default=requant_audit.GGUF_BLOCKS, metavar="N",
                     help="blocks of 32 codes read from each tensor of a GGUF file (default %(default)s)")
    rqa.add_argument("--before", type=Path, metavar="MODEL",
                     help="an earlier copy of the GGUF file or safetensors model: each tensor whose type, shape or "
                          "bytes changed, or that is gone, is a finding")
    rqa.add_argument("--resident-bytes", type=int, metavar="BYTES",
                     help="with a GGUF file: bytes of weights the engine holds after it loaded the file")
    abp = sub.add_parser("ane-binary-point", help="which ANEBinaryPoint settings of the Neural Engine's accumulator give a "
                                                  "matmul its exact sum, and is the setting applied? (Workbook #334); "
                                                  "exit 1 on findings")
    abp.add_argument("path", type=Path, metavar="RECEIPT.json", help="a coreglass/ane-binary-point/v1 receipt")
    abp.add_argument("--use", type=int, metavar="B",
                     help="the fractional bits that your program sets (4 to 31), instead of `use` in the receipt: an "
                          "output that is not the exact sum there is a finding")
    abp.add_argument("--max-error", type=float, metavar="E",
                     help="the largest relative error against the double-precision reference that the matmul may have at "
                          "that setting (the compiler's choice when none is given), instead of `max_error` in the receipt")
    avd = sub.add_parser("ane-vision-decode", help="gate the ANE-offloaded vision model decode step (G26): on the "
                                                   "Apple M1 8 GiB VM, on the ANE path, zero CPU fallback, mean latency "
                                                   "strictly below the budget (200 ms by default); exit 1 on findings")
    avd.add_argument("path", type=Path, metavar="RECEIPT.json", help="a coreglass/ane-vision-decode/v1 receipt")
    avd.add_argument("--budget-ms", type=float, metavar="MS",
                     help="the largest allowed mean latency in ms, exclusive (default: the receipt's budget_ms, else 200)")
    for parser in (ags, cmt, brc, agr, bpy, bsw, ane, rqa, abp, avd):
        parser.add_argument("--json", action="store_true", help="print the report as JSON")
        parser.set_defaults(fn=_preflight_cmd, parser=parser, emit=None)

    grp = sub.add_parser("gpu-rpc", help="serve the GPU readings of a capture as JSON-RPC 2.0 on stdin and stdout, "
                                         "one message per line, read-only (Workbook #319)")
    grp.add_argument("capture", type=Path, metavar="CAPTURE.jsonl", help="capture whose GPU readings to serve")
    grp.set_defaults(fn=_gpu_rpc_cmd, parser=grp)

    al = sub.add_parser("action-loop", help="G26 deterministic desktop action loop: read a "
                        "screen image with local tesseract, click the OCR match with xdotool, "
                        "and print a coreglass/action-loop/v1 latency receipt (exit 1 when the "
                        "loop misses its sub-second budget). No network.")
    al.add_argument("screen", metavar="SCREEN.png", help="screen capture to read")
    al.add_argument("--text", required=True, help="label to find and click (case-insensitive)")
    al.add_argument("--json", action="store_true",
                    help="print the coreglass/action-loop/v1 receipt instead of the table")
    al.add_argument("-o", "--out", help="write the receipt to a file instead of stdout")
    al.set_defaults(fn=lambda a: _action_loop_cmd(a, al))

    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except RecursionError:
        why = "the input is nested too deep to read"
    except OSError as exc:
        if exc.filename is None:  # no file is at fault
            raise
        why = str(exc)
    else:
        return
    # A traceback ends with exit 1, and from a check that means a finding.
    print(f"coreglass: error: {why}", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    main()
