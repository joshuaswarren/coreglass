"""Throughput-per-dollar: SemiAnalysis-style TCO metrics next to raw tok/s.

`coreglass eval --device NAME` now stamps each measured LLM run with
tokens-per-dollar and an effective cluster-cost multiplier against the
H100/GB300 reference TCO, so a fast tok/s number can be read against what
it costs to deliver: a 9060 tok/s on a card that costs $0.05/hr is not the
same throughput as 9060 tok/s on an H100 slice.

Model (declared, never implied): every device costs
``price_usd / amortization_hours + watts / 1000 * usd_per_kwh``, scaled by
a facility overhead (datacenter parts carry PUE + floor space; desk parts
nearly none). Defaults are a 3-year 24/7 write-off at $0.15/kWh — swap them
with --amortization-hours/--usd-per-kwh, or hand a different card price
through a hosts.toml-style override. Every emitted number carries
``prov: "modeled"``; only the tok/s it derives from is ``measured``.

`effective_cluster_cost_multiplier` is tokens_per_dollar(device) /
tokens_per_dollar(ref): 5.0 means the device delivers five times the
tokens per dollar of the reference — i.e. the reference's per-token cost
is 5x the device's. It says nothing about absolute speed; the raw tok/s
stays in the same row.
"""

from __future__ import annotations

SCHEMA = "coreglass/tco/v1"
AMORTIZATION_HOURS = 3 * 365 * 24
USD_PER_KWH = 0.15

# name: (price_usd, watts, facility_overhead). Prices are current-street
# approximations; overrides belong in caller config, not edits here.
DEVICES = {
    "apple_m1": (400.0, 25.0, 1.10),
    "apple_m2": (500.0, 30.0, 1.10),
    "apple_m5": (700.0, 40.0, 1.10),
    "arc_b60": (500.0, 200.0, 1.10),
    "rx_9070": (550.0, 220.0, 1.10),
    "rx_7600": (270.0, 180.0, 1.10),
    "gb10": (4000.0, 140.0, 1.10),
    "rtx_5060_ti": (430.0, 180.0, 1.10),
    "h100_sxm": (25000.0, 700.0, 1.40),
    "gb300_nvl72": (45000.0, 1400.0, 1.40),
}
DEFAULT_REFS = ("h100_sxm", "gb300_nvl72")


def device_names():
    return sorted(DEVICES)


def cost_per_hour_usd(name, amort_hours=AMORTIZATION_HOURS,
                      usd_per_kwh=USD_PER_KWH):
    if name not in DEVICES:
        raise ValueError(f"unknown device {name!r}; known: {', '.join(device_names())}")
    price, watts, overhead = DEVICES[name]
    return (price / amort_hours + watts / 1000.0 * usd_per_kwh) * overhead


def tokens_per_dollar(tok_s, name, **kw):
    """tok/s -> tokens per hour per $/hr = tokens per dollar."""
    return tok_s * 3600.0 / cost_per_hour_usd(name, **kw)


def tco_row(tok_s, device, refs=DEFAULT_REFS, **kw):
    """One modeled row: device cost + tokens-per-dollar + multipliers vs
    each reference. tok_s <= 0 or None yields None fields, never a
    fabricated efficiency."""
    device = device.strip().lower()
    cph = cost_per_hour_usd(device, **kw)
    tpd = tokens_per_dollar(tok_s, device, **kw) if tok_s and tok_s > 0 else None
    out = {
        "device": device,
        "tok_s": tok_s,
        "cost_per_hour_usd": round(cph, 4),
        "tokens_per_dollar": round(tpd, 1) if tpd is not None else None,
        "prov": "modeled",
        "vs": {},
    }
    for ref in refs:
        ref_cph = cost_per_hour_usd(ref, **kw)
        ref_tpd = tokens_per_dollar(tok_s, ref, **kw) if tok_s and tok_s > 0 else None
        out["vs"][ref] = {
            "cost_per_hour_usd": round(ref_cph, 4),
            "tokens_per_dollar": round(ref_tpd, 1) if ref_tpd is not None else None,
            "effective_cluster_cost_multiplier": (
                round(tpd / ref_tpd, 3) if tpd and ref_tpd else None),
        }
    return out


def tco_receipt(rows, refs=DEFAULT_REFS, amort_hours=AMORTIZATION_HOURS,
                usd_per_kwh=USD_PER_KWH):
    """Receipt wrapper: assumptions are stated once, rows are tco_row dicts."""
    return {
        "schema": SCHEMA,
        "prov": "modeled",
        "assumptions": {
            "amortization_hours": amort_hours,
            "usd_per_kwh": usd_per_kwh,
            "model": ("(price_usd / amortization_hours + watts / 1000 "
                      "* usd_per_kwh) * facility_overhead"),
            "multiplier": ("tokens_per_dollar(device) / "
                           "tokens_per_dollar(ref); >1 = device cheaper per token"),
        },
        "refs": list(refs),
        "rows": rows,
    }


def summary_line(row):
    """Human one-liner for a tco_row: rate, $/hr, tokens/$, multipliers."""
    tpd = row.get("tokens_per_dollar")
    tpd_s = f"{tpd:,.0f} tok/$" if tpd is not None else "-"
    mults = ", ".join(
        f"{ref} x{m['effective_cluster_cost_multiplier']}"
        if m.get("effective_cluster_cost_multiplier") is not None
        else f"{ref} x-"
        for ref, m in (row.get("vs") or {}).items())
    label = row.get("label") or row["device"]
    return (f"{label}: {row.get('tok_s')} tok/s @ ${row['cost_per_hour_usd']}/hr"
            f" -> {tpd_s} ({mults})")
