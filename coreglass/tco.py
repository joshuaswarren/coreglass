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
tokens_per_dollar(ref) with BOTH at the measured device's tok/s. The rate
cancels, so it is the ratio of the two hourly costs: 5.0 means the reference
costs five times as much per hour. The reference was not measured, and a
faster reference delivers more tokens per dollar than this shows.

`compare` is the measured version: two rates, each measured on its own
device, so its multiplier carries both the speed and the cost difference.
`coreglass xray --diff --device BEFORE --device AFTER` prints it.

`coreglass xray --device NAME` stamps the same modeled multipliers next to
every measured `tok/s` attribution row (report block `tco` plus a `tco` object
on the row). NAME may be a DEVICES key or a hardware-profile name / profile
stem ("rx9070", "b60", "GB10", "Apple M5", ...) — `device_for_profile` maps
the exact names the cost table describes and returns None for anything else
(an Apple tier without an entry, a different H100 variant, a card not in the table)
rather than guessing a price onto the wrong part.
"""

from __future__ import annotations

import math
import re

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

# Apple's Pro, Max and Ultra chips, each as the cheapest desktop Mac that had it:
# (US launch price of that base configuration, maximum wall power, Mac). Prices are Apple's
# (press releases and original list prices). Watts are the "Max" rows of Apple's
# support pages 102027 (Mac Studio) and 103253 (Mac mini), measured at the wall with the
# processor fully busy, some on a larger configuration than the base one. Two things to
# know when reading them: later price changes are not in here, and more memory costs a lot
# more. The M1 Pro, M3 Pro and M3 Max came only in laptops, for which Apple gives no such
# power figure, so they stay unpriced.
APPLE_TIERS = {
    "apple_m1_max": (1999.0, 115.0, "Mac Studio (2022)"),
    "apple_m1_ultra": (3999.0, 215.0, "Mac Studio (2022)"),
    "apple_m2_pro": (1299.0, 100.0, "Mac mini (2023)"),
    "apple_m2_max": (1999.0, 145.0, "Mac Studio (2023)"),
    "apple_m2_ultra": (3999.0, 295.0, "Mac Studio (2023)"),
    "apple_m3_ultra": (3999.0, 270.0, "Mac Studio (2025)"),
    "apple_m4_pro": (1399.0, 140.0, "Mac mini (2024)"),
    "apple_m4_max": (1999.0, 145.0, "Mac Studio (2025)"),
    "apple_m5_pro": (1699.0, 145.0, "Mac mini (2026)"),
    "apple_m5_max": (2499.0, 200.0, "Mac Studio (2026)"),
    "apple_m5_ultra": (5499.0, 385.0, "Mac Studio (2026)"),
}
DEVICES.update({name: (price, watts, 1.10) for name, (price, watts, _mac) in APPLE_TIERS.items()})

# Hardware-profile names and profile stems (coreglass/profiles/*.json) mapped
# to DEVICES keys. Each entry lists only the exact names it prices; the whole
# normalised string must match (runs of non-alphanumerics collapse to one
# space). A variant the table does not list — Apple M3 Max, H100 PCIe/NVL —
# matches nothing and resolves to None instead of borrowing its family's
# base-machine price.
PROFILE_ALIASES = {
    "apple_m1": ("apple m1",),
    "apple_m2": ("apple m2",),
    "apple_m5": ("apple m5",),
    "arc_b60": ("intel arc pro b60", "arc pro b60", "arc b60", "b60"),
    "rx_9070": ("amd radeon rx 9070", "radeon rx 9070", "rx 9070", "rx9070"),
    "rx_7600": ("amd radeon rx 7600", "radeon rx 7600", "rx 7600", "rx7600"),
    "gb10": ("nvidia dgx spark gb10", "dgx spark gb10", "dgx spark", "gb10"),
    "rtx_5060_ti": ("nvidia geforce rtx 5060 ti", "geforce rtx 5060 ti",
                    "rtx 5060 ti", "rtx5060ti", "5060 ti", "5060ti"),
    "h100_sxm": ("nvidia h100 sxm", "h100 sxm"),
    "gb300_nvl72": ("nvidia gb300 nvl72", "gb300 nvl72"),
    **{name: (name.removeprefix("apple_").replace("_", " "),) for name in APPLE_TIERS},  # "m5 max"
}


def _normalise(name):
    return re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()


def _profile_lookup():
    lookup = {}
    for device, aliases in PROFILE_ALIASES.items():
        for alias in (*aliases, _normalise(device)):
            lookup[_normalise(alias)] = device
    return lookup


PROFILE_LOOKUP = _profile_lookup()


def device_names():
    return sorted(DEVICES)


def device_for_profile(name):
    """Resolve a hardware-profile name, profile stem, or DEVICES key to the
    DEVICES key whose exact name it matches. Returns None for anything else —
    an unlisted tier or card variant gets no multiplier rather than a price
    borrowed from a cheaper machine."""
    if not isinstance(name, str):
        return None
    low = name.strip().lower()
    if low in DEVICES:
        return low
    return PROFILE_LOOKUP.get(_normalise(name))


def basis(name):
    """What one device's price and watts are, for a receipt's assumptions."""
    price, watts, _overhead = DEVICES[name]
    tier = APPLE_TIERS.get(name)
    return {"price_usd": price, "watts": watts,
            "basis": f"US launch price of the base {tier[2]}, Apple's maximum wall power" if tier
            else "approximate street price and power"}


def price_note(devices):
    """One line for a printed table when an Apple tier is in it, else None."""
    if not set(APPLE_TIERS).intersection(devices):
        return None
    return ("Apple Pro, Max and Ultra prices are the US launch price of the base Mac. "
            "A configuration with more memory costs more per token than shown.")


def cost_per_hour_usd(name, amort_hours=AMORTIZATION_HOURS,
                      usd_per_kwh=USD_PER_KWH):
    if name not in DEVICES:
        raise ValueError(f"unknown device {name!r}; known: {', '.join(device_names())}")
    if (isinstance(amort_hours, bool) or not isinstance(amort_hours, (int, float))
            or not math.isfinite(amort_hours) or amort_hours < 1):
        raise ValueError(f"amortization hours must be >= 1, got {amort_hours!r}")
    if (isinstance(usd_per_kwh, bool) or not isinstance(usd_per_kwh, (int, float))
            or not math.isfinite(usd_per_kwh) or usd_per_kwh < 0):
        raise ValueError(f"usd_per_kwh must be >= 0, got {usd_per_kwh!r}")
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


def _side(tok_s, device, **kw):
    return {"device": device, "tok_s": tok_s,
            "cost_per_hour_usd": round(cost_per_hour_usd(device, **kw), 4),
            "tokens_per_dollar": round(tokens_per_dollar(tok_s, device, **kw), 1)}


def compare(tok_s_before, device_before, tok_s_after, device_after, **kw):
    """Two measured rates, each priced on its own device. `multiplier` is tokens
    per dollar after / before: above 1, the after side is cheaper per token.
    A rate that cannot be priced (zero, negative, non-finite, not a number)
    raises ValueError: compare has no unpriced shape to yield, and dividing
    anyway would crash on zero or fabricate a NaN verdict on poison."""
    for label, tok_s in (("before", tok_s_before), ("after", tok_s_after)):
        overflowed = False
        if isinstance(tok_s, (int, float)) and not isinstance(tok_s, bool):
            # math.isfinite converts to a C double, so a whole number past the
            # float range (a JSON like 10**400) raises OverflowError; that is
            # an unpriceable rate like any other poison, not a crash.
            try:
                overflowed = not math.isfinite(tok_s)
            except OverflowError:
                overflowed = True
        if isinstance(tok_s, bool) or not isinstance(tok_s, (int, float)) \
                or overflowed or tok_s <= 0:
            raise ValueError(f"{label} tok/s must be a finite positive number, got {tok_s!r}")
    rate = tok_s_after / tok_s_before
    value = (tokens_per_dollar(tok_s_after, device_after, **kw)
             / tokens_per_dollar(tok_s_before, device_before, **kw))

    def word(ratio, up, down, same):
        return same if abs(ratio - 1) < 0.0005 else up if ratio > 1 else down

    return {"before": _side(tok_s_before, device_before, **kw),
            "after": _side(tok_s_after, device_after, **kw),
            "tok_s_pct": round(100 * (rate - 1), 2),
            "tokens_per_dollar_pct": round(100 * (value - 1), 2),
            "multiplier": round(value, 4),
            "reading": word(rate, "faster", "slower", "same speed") + ", "
            + word(value, "more", "fewer", "same") + " tokens per $"}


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
            "multiplier": ("tokens_per_dollar(device) / tokens_per_dollar(ref), both at "
                           "the device's measured tok/s: a cost-per-hour ratio, the ref's "
                           "own speed is not measured; >1 = device cheaper per hour"),
            "devices": {name: basis(name) for name in sorted({*refs, *(r["device"] for r in rows)})},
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
