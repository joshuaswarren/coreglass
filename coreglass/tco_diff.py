"""Throughput-per-dollar TCO + regression diff for benchmark receipts (Joshua #15800).

`coreglass tco-diff BASELINE CANDIDATE` answers one question: did the candidate run
deliver more throughput per dollar than the baseline, device by device, across the
fleet targets (Apple Silicon, Arc Pro B60, RX 9070, RTX 5060 Ti, GB10)?

Two kinds of `coreglass/tco/v1` receipt are read, and each keeps its own per-dollar
number. A price list, whose metric is tok/s per dollar of purchase price:

    {"schema": "coreglass/tco/v1", "label": "release-9 optbench",
     "devices": [{"device": "RTX 5060 Ti", "price_usd": 429,
                  "decode_tok_s": 61.2, "watts": 180}]}

And what coreglass itself writes (`tco --json`, `eval --device`, `xray --device --json`):
modeled `rows`, whose metric is tokens per dollar of running cost. One row per device
and label. The two metrics are different units, so a diff of one kind against the other
is judged on tok/s alone, and so is a row whose modeled hourly cost changed between the
receipts: a new price assumption is not a slower machine.

`device` is normalized through the alias table (an unknown name diffs under its own
slug, never dropped). Apple chips and RX 9070 variants keep separate keys: an M1 is not
the baseline of an M5 Max. A device listed twice is kept, as `#2`. `price_usd` is the all-in node price the receipt was booked at;
`decode_tok_s` is the measured decode throughput; `watts` is optional and earns a
joules-per-token column. Missing fields render as "not captured" — a row never
invents a price or a rate.

The diff report is `coreglass/tco-diff/v1`: per-device rows with both sides, the
percent deltas on decode_tok_s and the per-dollar metric, a status word, and the worst
regression. `--fail-on-regression PCT` exits 3 when the worst regression row fell
more than PCT percent — the CI gate over every matched row before display order — and
when no device was measured on both sides, because then the gate checked nothing.
"""

import json
import re
from pathlib import Path

RECEIPT_SCHEMA = "coreglass/tco/v1"
DIFF_SCHEMA = "coreglass/tco-diff/v1"

# Canonical fleet targets. Keys are the slugs the report prints; the alias sets are
# matched against the lowercased device string (word-boundary, longest alias first).
DEVICE_ALIASES = {
    "apple-silicon": ("apple silicon", "apple", "m1", "m2", "m3", "m4", "m5", "m6", "borealis"),
    "arc-b60": ("arc pro b60", "arc b60", "b60", "battlemage"),
    "rx-9070": ("radeon rx 9070", "rx 9070", "rx9070", "rdna4", "gfx1201"),
    "rtx-5060-ti": ("rtx 5060 ti", "rtx5060ti", "5060 ti", "5060ti", "sm120"),
    "gb10": ("dgx spark", "gb10", "spark", "grace blackwell", "sm121"),
}

_DEVICE_ORDER = list(DEVICE_ALIASES)  # fleet order for display; unknown slugs sort after

# The part of a name that makes it a different product, not another spelling.
_APPLE_CHIP = re.compile(r"(?<![a-z0-9])(m\d+)(?![a-z0-9])(?:[ _-]+(pro|max|ultra)(?![a-z0-9]))?")
_RX_TIER = re.compile(r"9070[ _-]+(xt|gre)(?![a-z0-9])")

_DEVICE_FIELDS = ("device", "name", "chip", "gpu", "target")
_PRICE_FIELDS = ("price_usd", "usd", "price", "node_price_usd", "capex_usd")
_TOKS_FIELDS = ("decode_tok_s", "tok_s", "throughput_tok_s", "decode_tokens_per_sec", "tokens_per_second")
_WATTS_FIELDS = ("watts", "power_w", "power_watts", "watt")


def _num(value):
    """A finite non-bool number, else None (bool subclasses int — keep it out)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if value == value and -1e308 < value < 1e308 else None


def _amount(value):
    """A price, a rate or a power. Below zero it is no measurement of one, so it counts as not captured."""
    value = _num(value)
    return value if value is not None and value >= 0 else None


def _slug(text):
    slug = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return slug or "device"


def device_key(name):
    """Canonical slug for a device name: longest alias wins, else a slug of the raw
    name so an unrehearsed device still diffs under its own line. A chip or tier in
    the name stays in the slug (`apple-m5-max`); `apple-silicon` names no chip."""
    low = str(name).lower()
    best = None
    for slug, aliases in DEVICE_ALIASES.items():
        for alias in aliases:
            if (re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", low)
                    and (best is None or len(alias) > len(best[1]))):
                best = (slug, alias)
    if best is None:
        return _slug(name)
    if best[0] == "apple-silicon" and (chip := _APPLE_CHIP.search(low)):
        return "-".join(("apple", *filter(None, chip.groups())))
    if best[0] == "rx-9070" and (tier := _RX_TIER.search(low)):
        return f"rx-9070-{tier[1]}"
    return best[0]


def _order(key):
    """Sort key: fleet order by family, then by name."""
    base = re.split("[/#]", key)[0]
    for i, slug in enumerate(_DEVICE_ORDER):
        family = "apple" if slug == "apple-silicon" else slug
        if base == family or base.startswith(family + "-"):
            return (i, key)
    return (len(_DEVICE_ORDER), key)


def _first(row, fields):
    for f in fields:
        if f in row and row[f] is not None:
            return row[f]
    return None


def _device_row(row, src):
    """Normalize one devices[] entry into {key, device, price_usd, decode_tok_s,
    watts, tok_per_usd, j_per_token}. Absent inputs stay None."""
    raw_name = _first(row, _DEVICE_FIELDS)
    key = device_key(raw_name if raw_name is not None else row.get("id") or row.get("sku") or "?")
    price = _amount(_first(row, _PRICE_FIELDS))
    tok_s = _amount(_first(row, _TOKS_FIELDS))
    watts = _amount(_first(row, _WATTS_FIELDS))
    return {
        "key": key,
        "device": str(raw_name) if raw_name is not None else key,
        "price_usd": price,
        "decode_tok_s": tok_s,
        "watts": watts,
        "tok_per_usd": (tok_s / price) if (tok_s is not None and price and price > 0) else None,
        "j_per_token": (watts / tok_s) if (watts is not None and tok_s and tok_s > 0) else None,
        "src": src,
    }


def _modeled_row(row, src):
    """Normalize one tco.tco_row: tokens per dollar of running cost, no purchase price."""
    label = row.get("label")
    return {
        "key": device_key(row["device"]) + (f"/{label}" if label else ""),
        "device": row["device"] + (f": {label}" if label else ""),
        "price_usd": None,
        "decode_tok_s": _amount(row.get("tok_s")),
        "watts": None,
        "tok_per_usd": None,
        "j_per_token": None,
        "cost_per_hour_usd": _amount(row.get("cost_per_hour_usd")),
        "tokens_per_dollar": _amount(row.get("tokens_per_dollar")),
        "src": src,
    }


def load_receipt(path):
    """One TCO receipt into {label, cost_basis, rows: {key: row}}. It holds a `devices`
    price list, or the `rows` coreglass writes, bare or as the `tco` block of an eval or
    xray report. `schema` is advisory for a price list."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReceiptError(f"{path}: {exc}")
    data = data if isinstance(data, dict) else {}
    block = data if data.get("schema") == RECEIPT_SCHEMA else data.get("tco")
    modeled = block.get("rows") if isinstance(block, dict) else None
    # an xray report also has a `devices` list, but of plain names
    priced = data.get("devices") if isinstance(data.get("devices"), list) else []
    entries = [_device_row(e, f"{path}#{i}") for i, e in enumerate(priced) if isinstance(e, dict)]
    basis = "price"
    if not entries and isinstance(modeled, list):
        basis = "hourly"
        entries = [_modeled_row(e, f"{path}#{i}") for i, e in enumerate(modeled)
                   if isinstance(e, dict) and isinstance(e.get("device"), str)]
    if not entries:
        raise ReceiptError(f"{path}: not a TCO receipt, or one without any device: needs a 'devices' "
                           "price list, or JSON from `tco`, `eval --device` or `xray --device`")
    rows = {}
    for row in entries:
        key, name, n = row["key"], row["device"], 1
        while row["key"] in rows:
            n += 1
            row["key"], row["device"] = f"{key}#{n}", f"{name} #{n}"
        rows[row["key"]] = row
    return {"label": str(data.get("label") or Path(path).name), "prov": data.get("prov"),
            "cost_basis": basis, "rows": rows}


class ReceiptError(Exception):
    pass


def _pct(after, before):
    return (after - before) / before * 100.0 if (after is not None and before not in (None, 0)) else None


def diff(baseline, candidate):
    """Two load_receipt() results into the coreglass/tco-diff/v1 report. Rows keep
    every device either side names; status is regressed/improved/flat on the
    per-dollar delta when both sides are priced alike, else the decode_tok_s delta."""
    rows, worst, compared, notes = [], None, 0, []
    bases = {side.get("cost_basis", "price") for side in (baseline, candidate)}
    basis = bases.pop() if len(bases) == 1 else "mixed"
    metric = {"price": "tok_per_usd", "hourly": "tokens_per_dollar"}.get(basis)
    if basis == "mixed":
        notes.append("the receipts price devices differently (purchase price against running cost): "
                     "judged on tok/s")
    for key in sorted({*baseline["rows"], *candidate["rows"]}, key=_order):
        b, c = baseline["rows"].get(key), candidate["rows"].get(key)
        row = {"device": (c or b)["device"], "key": key, "baseline": b, "candidate": c}
        if b is None or c is None:
            row["status"] = "new" if c is not None else "removed"
            row["deltas"] = {}
        else:
            value_b, value_c = (b.get(metric), c.get(metric)) if metric else (None, None)
            repriced = basis == "hourly" and b.get("cost_per_hour_usd") != c.get("cost_per_hour_usd")
            if repriced:
                notes.append(f"{row['device']}: modeled cost changed from ${b.get('cost_per_hour_usd')}/hr to "
                             f"${c.get('cost_per_hour_usd')}/hr, judged on tok/s")
            if repriced or value_b is None or value_c is None:
                value_b, value_c = b["decode_tok_s"], c["decode_tok_s"]
            d_pct = _pct(value_c, value_b)
            compared += d_pct is not None
            row["deltas"] = {
                "decode_tok_s_pct": _pct(c["decode_tok_s"], b["decode_tok_s"]),
                "tok_per_usd_pct": _pct(c["tok_per_usd"], b["tok_per_usd"]),
                "j_per_token_pct": _pct(c["j_per_token"], b["j_per_token"]),
            }
            if basis == "hourly":
                row["deltas"]["tokens_per_dollar_pct"] = _pct(c["tokens_per_dollar"], b["tokens_per_dollar"])
            if d_pct is None:
                row["status"] = "unmeasured"
            elif d_pct < -1e-9:
                row["status"] = "regressed"
                if worst is None or d_pct < worst:
                    worst = d_pct
            elif d_pct > 1e-9:
                row["status"] = "improved"
            else:
                row["status"] = "flat"
        rows.append(row)
    return {
        "schema": DIFF_SCHEMA,
        "prov": "modeled",
        "baseline": baseline["label"],
        "candidate": candidate["label"],
        "cost_basis": basis,
        "metric": f"{metric} priced rows, decode_tok_s otherwise" if metric else "decode_tok_s",
        "compared": compared,
        "notes": notes,
        "rows": rows,
        "worst_regression_pct": worst,  # The CI gate compares this value to an unrounded threshold.
        "ok": worst is None and compared > 0,
    }


def _f(value, digits=2):
    return "n/c" if value is None else f"{value:,.{digits}f}"


def _pct_s(value):
    if value is None:
        return "n/c"
    return f"{value:+.1g}%" if 0 < abs(value) < 0.05 else f"{value:+.1f}%"  # -0.01% is a change, -0.0% reads as none


def markdown(report):
    """The diff as a compact markdown table for tickets and chat."""
    metric, unit, digits = {"price": ("tok_per_usd", "tok/s per $", 3),
                            "hourly": ("tokens_per_dollar", "tokens/$", 0)}.get(
                                report["cost_basis"], ("", "per $", 0))
    out = [f"### TCO diff: {report['baseline']} vs {report['candidate']}", "",
           (f"| device | base tok/s | cand tok/s | Δ | base {unit} | cand {unit} | Δ "
            "| base J/tok | cand J/tok | status |"),
           "|---|---|---|---|---|---|---|---|---|---|"]
    for row in report["rows"]:
        b, c, d = row["baseline"] or {}, row["candidate"] or {}, row["deltas"]
        flag = {"regressed": "REGRESSED", "improved": "improved", "flat": "flat",
                "new": "new", "removed": "removed", "unmeasured": "unmeasured"}[row["status"]]
        out.append("| {dev} | {bt} | {ct} | {dt} | {btp} | {ctp} | {dtp} | {bj} | {cj} | {st} |".format(
            dev=row["device"].replace("|", "\\|"), bt=_f(b.get("decode_tok_s")), ct=_f(c.get("decode_tok_s")),
            dt=_pct_s(d.get("decode_tok_s_pct")), btp=_f(b.get(metric), digits),
            ctp=_f(c.get(metric), digits), dtp=_pct_s(d.get(f"{metric}_pct")),
            bj=_f(b.get("j_per_token")), cj=_f(c.get("j_per_token")), st=flag))
    w = report["worst_regression_pct"]
    out += ["", (f"worst regression: {_pct_s(w) if w is not None else 'none'} "
                 f"({len(report['rows'])} devices, {report['compared']} compared, metric {report['metric']})")]
    out += [f"note: {n}" for n in report["notes"]]
    return "\n".join(out)
