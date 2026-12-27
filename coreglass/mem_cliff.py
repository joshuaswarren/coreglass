"""Memory-bandwidth saturation and L2/SLC hit-rate estimation for profiled kernels.

A kernel's profiler row says how long it ran; this says which wall it ran into. Each row
pairs the kernel's duration with the bytes it demanded of the cache hierarchy and the
bytes that actually reached DRAM — the counters Metal (SLC), CUDA (L2 / dram__bytes), and
Vulkan (device-local heap traffic) profilers all expose. From those:

  achieved_bytes_per_s = dram_bytes / duration      -> how far up the roof the kernel sits
  saturation           = achieved / peak roof       -> the bandwidth-bound share
  hit_rate             = 1 - dram_bytes / demand    -> what the L2/SLC served from itself

Across a working-set sweep the same split pinpoints the cache cliff automatically: the
first footprint whose hit rate collapses names the point the working set stopped fitting,
and the largest footprint that still hit names the effective cache capacity — which is
what an RSI lane changes tile sizes or residency against.

Statuses: above-roof (achieved over the peak — counter scope or calibration), saturated
(at the roof — the bound is bandwidth), cache-rescued (the cache serves most of the
demand), memory-light (neither — the kernel's bound is elsewhere). A sweep cliff is also
a finding. `analyze` returns the report (`--emit` feeds `coreglass xray`), `describe`
prints it.
"""

import json
from pathlib import Path

from .physical_bounds import _compare, _count, _finite, _number

SCHEMA = "coreglass/mem-trace/v1"
REPORT_SCHEMA = "coreglass/mem-cliff-report/v1"
SATURATED_FRAC = 0.85   # achieved / peak at which a kernel is bandwidth-bound
HIT_RESCUE = 0.5        # cache hit-rate at which the cache does most of the work
CLIFF_DROP = 0.25       # absolute hit-rate fall that marks the cliff knee
CLIFF_OK = 0.2          # a hit rate below this is already through the cliff


def _row(row, at):
    if not isinstance(row, dict):
        raise ValueError(f"{at}: expected an object")
    name = row.get("name", at)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{at}.name: expected a nonempty label")
    duration = _number(row, "duration_us", at)
    demand = _count(row, "demand_bytes", at)
    dram = _count(row, "dram_bytes", at, 0)
    if "hit_rate" in row:
        hit = _number(row, "hit_rate", at, zero=True)
        if _compare(hit, 1) > 0:
            raise ValueError(f"{at}.hit_rate: a fraction, not a percentage (0..1)")
        source = "measured"
    else:
        # The cache's share of demand-side traffic. dram can exceed demand (write
        # allocate, dirty evictions, other engines' traffic in the same window):
        # the estimate floors at zero, and the row's note says why it may read low.
        hit = max(0.0, 1.0 - dram / demand)
        source = "estimated"
    achieved = _finite(dram / duration * 1e6, f"{at} achieved DRAM bytes/s", zero=True)
    saturation = _finite(achieved / row["peak_bytes_per_s"], f"{at} saturation", zero=True)
    if _compare(saturation, 1) > 0:
        status = "above-roof"
        note = "Measured DRAM traffic beats the peak roof; check the peak, the counter scope, and the window."
    elif _compare(saturation, SATURATED_FRAC) >= 0:
        status = "saturated"
        note = "At the bandwidth roof: only less DRAM traffic (bigger tiles, better layout, more cache) helps."
    elif _compare(hit, HIT_RESCUE) >= 0:
        status = "cache-rescued"
        note = "The cache serves most of the demand; the headroom left is demand-side, not DRAM-side."
    else:
        status = "memory-light"
        note = "Neither the roof nor the cache explains this kernel; its bound is elsewhere (compute, latency)."
    out = {"name": name, "duration_us": duration, "demand_bytes": demand, "dram_bytes": dram,
           "achieved_bytes_per_s": achieved, "saturation": saturation,
           "hit_rate": hit, "hit_rate_prov": source, "status": status, "note": note}
    if "working_bytes" in row:
        out["working_bytes"] = _count(row, "working_bytes", at)
    return out


def _cliff(rows):
    """The first sweep point whose hit rate collapses, plus the largest size that held."""
    sweep = sorted((r for r in rows if "working_bytes" in r), key=lambda r: r["working_bytes"])
    cliff = held = prev = None
    for row in sweep:
        rescued = _compare(row["hit_rate"], HIT_RESCUE) >= 0
        if (cliff is None and prev is not None and held is not None and not rescued
                and (prev["hit_rate"] - row["hit_rate"] >= CLIFF_DROP
                     or _compare(row["hit_rate"], CLIFF_OK) <= 0)):
            cliff = row
        if cliff is None and rescued:
            held = row
        prev = row
    return cliff, held


def analyze(doc):
    """Estimate each row's saturation and hit rate, and find the sweep's cache cliff."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"expected a {SCHEMA} object")
    peak = _number(doc, "peak_bytes_per_s", "doc")
    cache_label = doc.get("cache", "cache")
    if not isinstance(cache_label, str) or not cache_label.strip():
        raise ValueError("cache: expected a string label (L2, SLC, ...)")
    rows_in = doc.get("rows")
    if not isinstance(rows_in, list) or not rows_in:
        raise ValueError("rows: expected a nonempty array of profiled kernels")
    rows = [_row({**entry, "peak_bytes_per_s": peak} if isinstance(entry, dict) else entry,
                 f"rows[{i}]") for i, entry in enumerate(rows_in)]
    named = [r["name"] for r in rows]
    if len(set(named)) != len(named):
        raise ValueError("rows: kernel names must be distinct")
    cliff, held_at = _cliff(rows)
    findings = [f"{r['name']}: {r['status']}" for r in rows if r["status"] in ("above-roof", "saturated")]
    if cliff is not None:
        findings.append(f"{cliff['name']}: cache-cliff (hit rate {cliff['hit_rate']:.3f} at "
                        f"{cliff['working_bytes']} bytes)")
    busiest = max(rows, key=lambda r: r["achieved_bytes_per_s"])
    return {"schema": REPORT_SCHEMA, "prov": "measured", "ok": not findings,
            "peak_bytes_per_s": peak, "cache": cache_label.strip(),
            "saturated_frac": SATURATED_FRAC, "hit_rescue": HIT_RESCUE,
            "rows": rows, "max_achieved_bytes_per_s": busiest["achieved_bytes_per_s"],
            "max_saturation": busiest["saturation"], "min_hit_rate": min(r["hit_rate"] for r in rows),
            "cache_cliff_at": None if cliff is None else {"name": cliff["name"],
                                                          "working_bytes": cliff["working_bytes"]},
            "cache_capacity_est_bytes": None if held_at is None else held_at["working_bytes"],
            "findings": findings}


def inspect(path):
    return analyze(json.loads(Path(path).read_text(encoding="utf-8")))


def describe(report):
    title = f"Memory cliffs vs the {report['peak_bytes_per_s'] / 1e9:.6g} GB/s roof: "
    title += "no findings" if report["ok"] else f"{len(report['findings'])} finding(s)"
    lines = [title]
    for r in report["rows"]:
        lines.append(f"{r['name']}: {r['saturation']:.1%} of roof ({r['achieved_bytes_per_s'] / 1e9:.6g} GB/s "
                     f"DRAM), {report['cache']} hit {r['hit_rate']:.1%} ({r['hit_rate_prov']}) "
                     f"[{r['status']}]. {r['note']}")
    if report["cache_cliff_at"]:
        c = report["cache_cliff_at"]
        lines.append(f"cache cliff: {c['name']} at {c['working_bytes']} bytes working set")
    if report["cache_capacity_est_bytes"]:
        lines.append(f"effective cache capacity estimate: {report['cache_capacity_est_bytes']} bytes")
    return "\n".join(lines)
