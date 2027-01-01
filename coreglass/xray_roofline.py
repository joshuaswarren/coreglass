"""Roofline receipt analyzers for `coreglass xray`: the latency floor of a workload, the decode and prefill floors of a
model, the per-dispatch roofs of a kernel capture, and the ANE/GPU split by their floors.

Split out of ``xray_reports.py`` and ``xray_cuda.py`` (G12); ``coreglass.xray`` re-exports the entry points. The models
are in ``roofline``, ``kernel_roofline`` and ``split_crossover``; each analyzer runs them again on the saved inputs."""

from coreglass import (
    kernel_roofline,
    roofline,
    split_crossover,
)
from coreglass.xray_common import (
    _att,
    _finite,
    _head,
    _src,
)


def _roofline_report(d, path):
    # Recompute from the saved inputs. A stale or edited floor must not decide a CI gate.
    r = roofline.from_receipt(d)
    name = r["profile"]["name"]
    note = f"{name}: {r['bound']} limit, {r['ceiling_tflops']:.6g} TFLOP/s modeled ceiling"
    src = _src(path)
    out = {"tool": "coreglass", "kind": "roofline", "meta": {"chip": name}, "flags": [], "headroom": [],
           "attribution": [_att("gpu", "roofline latency floor", r["floor_ms"], "ms", src, prov="modeled", note=note)]}
    if "measured_ms" in r:
        out["headroom"].append(_head(f"{name} workloads/s", 1000 / r["measured_ms"], 1000 / r["floor_ms"],
                                     "workloads/s", src, prov="modeled", note=note))
        if r["measured_ms"] < r["floor_ms"]:
            out["flags"].append(f"{name}: observed latency beats the modeled floor; check counts and calibration")
    return out

def _model_roofline_report(d, path):
    # Recompute from the saved inputs, as for a roofline receipt.
    sides = {side: roofline.calculate(d["profile"], d[side]["flops"], d[side]["bytes"]) for side in ("decode", "prefill")}
    name, src = sides["decode"]["profile"]["name"], _src(path)
    out = {"tool": "coreglass", "kind": "model-roofline", "flags": [], "headroom": [], "attribution": [],
           "meta": {"chip": name, "model": d["model"].get("model"), "context": d["context"]}}
    for side, r in sides.items():
        tokens = d["context"] if side == "prefill" else 1
        ceiling = tokens * 1000 / r["floor_ms"] if _finite(tokens) else None
        note = f"{name}: {r['bound']} limit" + (f", {ceiling:.4g} tok/s modeled ceiling" if ceiling else "")
        out["attribution"].append(_att("gpu", f"{side} latency floor", r["floor_ms"], "ms", src, prov="modeled", note=note))
    if left := d["model"].get("unmodeled"):
        more = f"; and {len(left) - 1} more" if len(left) > 1 else ""
        out["flags"].append(f"{name}: the ceiling leaves out a part of the model, so it can be too high: {left[0]}{more}")
    return out

def _kernel_roofline_report(d, path):
    report = kernel_roofline.analyze(d)
    src = _src(path)
    prov = report["capture"]["prov"]
    calibration_prov = report["capture"]["calibration"]["prov"]
    roof_prov = "demo" if "demo" in (prov, calibration_prov) else "replay" if prov == "replay" else "modeled"
    rows, roofs = [], []
    for row in report["dispatches"]:
        name = row["name"]
        rows.append(_att("gpu", f"{name} · GPU duration", row["gpu_us"], "µs", src, prov=prov, note=row["source"]))
        if "l2" in row:
            # Rows and no headroom: L1 can serve a theoretical sector, so this roof is not a physical bound to gate on.
            l2_prov = row["l2"]["prov"]
            scope = f" ({row['l2']['scope']})" if "scope" in row["l2"] else ""
            note = f"Theoretical sectors{scope} x 32 B, which L1 can serve"
            rows.append(_att("gpu", f"{name} · L2 bandwidth", row["l2"]["achieved_gbps"], "GB/s", src, prov=l2_prov,
                             note=f"{note}, per profiled launch time"))
            if row["l2"]["intensity_flops_per_byte"] is not None:
                rows.append(_att("gpu", f"{name} · L2 arithmetic intensity", row["l2"]["intensity_flops_per_byte"],
                                 "FLOP/B", src, prov=l2_prov, note=note))
        if row["roof_gflops"]:
            roofs.append(_head(f"{name} · {row['ideal_roof']} roof", row["achieved_gflops"], row["roof_gflops"],
                               "GFLOP/s", src, prov=roof_prov,
                               note="Compute and off-chip traffic only, not an occupancy scaling estimate"))
    return {"tool": "coreglass", "kind": "kernel-roofline", "attribution": rows, "headroom": roofs,
            "flags": [line.strip() for line in kernel_roofline.describe(report).splitlines()]}

def _split_crossover_report(d, path):
    # The floors again from the side receipts the report embeds, as for a roofline receipt: a
    # stale or edited floor must not decide a CI gate. A floor stays modeled even when the run
    # measured a leg, and a measured leg is a row only when the receipt carries one.
    r = split_crossover.crossover(d["ane"], d["gpu"], measured=d.get("measured"))
    ane, gpu, src = r["engines"]["ane"], r["engines"]["gpu"], _src(path)
    out = {"tool": "coreglass", "kind": "split-crossover", "flags": [], "headroom": [], "attribution": [],
           "meta": {"engines": f"{ane} vs {gpu}", "prov": r["prov"]}}
    for phase in split_crossover.PHASES:
        floor = r["floors"].get(phase)
        if floor:
            component = "ane" if floor["winner"] == ane else "gpu"
            out["attribution"].append(_att(component, f"{phase} roofline floor",
                                           floor["ane_ms"] if component == "ane" else floor["gpu_ms"], "ms",
                                           src, prov="modeled",
                                           note=f"{phase} favors {floor['winner']} "
                                                f"({floor['ratio']:.2f}x the other engine's floor)"))
    measured = d.get("measured")
    if isinstance(measured, dict):
        for phase in split_crossover.PHASES:
            legs = measured.get(f"{phase}_ms")
            named = {engine: ms for engine, ms in legs.items()
                     if isinstance(ms, (int, float)) and not isinstance(ms, bool) and _finite(ms)} \
                if isinstance(legs, dict) else {}
            if named:
                best = min(named, key=named.get)
                component = "ane" if best == ane else "gpu" if best == gpu else "host"
                out["attribution"].append(_att(component, f"measured {phase}", named[best], "ms", src,
                                               note=f"{best} wins the measured {phase}"))
    out["flags"] = [f"{f['kind']}: {f['detail']}" for f in r["findings"]]
    return out
