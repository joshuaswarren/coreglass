"""Throughput-per-dollar TCO + regression diff for benchmark receipts (Joshua #15800).

`coreglass tco-diff BASELINE CANDIDATE` answers one question: did the candidate run
deliver more throughput per dollar than the baseline, device by device, across the
fleet targets (Apple Silicon, Arc Pro B60, RX 9070, RTX 5060 Ti, GB10)?

A receipt is `coreglass/tco/v1` JSON:

    {"schema": "coreglass/tco/v1", "label": "release-9 optbench",
     "devices": [{"device": "RTX 5060 Ti", "price_usd": 429,
                  "decode_tok_s": 61.2, "watts": 180}]}

`device` is normalized through the alias table (an unknown name diffs under its own
slug, never dropped). `price_usd` is the all-in node price the receipt was booked at;
`decode_tok_s` is the measured decode throughput; `watts` is optional and earns a
joules-per-token column. Missing fields render as "not captured" — a row never
invents a price or a rate.

The diff report is `coreglass/tco-diff/v1`: per-device rows with both sides, the
percent deltas on decode_tok_s and tok_per_usd, a status word, and the worst
regression. `--fail-on-regression PCT` exits 3 when the worst regression row fell
more than PCT percent — the CI gate over every matched row before display order.
"""

import json
import re
from pathlib import Path

RECEIPT_SCHEMA = "coreglass/tco/v1"
DIFF_SCHEMA = "coreglass/tco-diff/v1"

# Canonical fleet targets. Keys are the slugs the report prints; the alias sets are
# matched against the lowercased device string (word-boundary, longest alias first).
DEVICE_ALIASES = {
    "apple-silicon": ("apple silicon", "apple", "m1", "m2", "m3", "m4", "borealis"),
    "arc-b60": ("arc pro b60", "arc b60", "b60", "battlemage"),
    "rx-9070": ("radeon rx 9070", "rx 9070", "rx9070", "rdna4", "gfx1201"),
    "rtx-5060-ti": ("rtx 5060 ti", "rtx5060ti", "5060 ti", "5060ti", "sm120"),
    "gb10": ("dgx spark", "gb10", "spark", "grace blackwell", "sm121"),
}

_DEVICE_ORDER = list(DEVICE_ALIASES)  # fleet order for display; unknown slugs sort after

_DEVICE_FIELDS = ("device", "name", "chip", "gpu", "target")
_PRICE_FIELDS = ("price_usd", "usd", "price", "node_price_usd", "capex_usd")
_TOKS_FIELDS = ("decode_tok_s", "tok_s", "throughput_tok_s", "decode_tokens_per_sec", "tokens_per_second")
_WATTS_FIELDS = ("watts", "power_w", "power_watts", "watt")


def _num(value):
    """A finite non-bool number, else None (bool subclasses int — keep it out)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if value == value and -1e308 < value < 1e308 else None


def _slug(text):
    slug = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return slug or "device"


def device_key(name):
    """Canonical slug for a device name: longest alias wins, else a slug of the raw
    name so an unrehearsed device still diffs under its own line."""
    low = str(name).lower()
    best = None
    for slug, aliases in DEVICE_ALIASES.items():
        for alias in aliases:
            if (re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", low)
                    and (best is None or len(alias) > len(best[1]))):
                best = (slug, alias)
    return best[0] if best else _slug(name)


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
    price = _num(_first(row, _PRICE_FIELDS))
    tok_s = _num(_first(row, _TOKS_FIELDS))
    watts = _num(_first(row, _WATTS_FIELDS))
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


def load_receipt(path):
    """One TCO receipt into {label, rows: {key: row}}. A `devices` list is required;
    `schema` is advisory — a receipt without it still parses under the same fields."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReceiptError(f"{path}: {exc}")
    if not isinstance(data, dict) or not isinstance(data.get("devices"), list):
        raise ReceiptError(f"{path}: not a TCO receipt (no 'devices' list)")
    rows = {}
    for i, entry in enumerate(data["devices"]):
        if not isinstance(entry, dict):
            continue
        row = _device_row(entry, f"{path}#{i}")
        rows[row["key"]] = row
    return {"label": str(data.get("label") or Path(path).name), "prov": data.get("prov"),
            "rows": rows}


class ReceiptError(Exception):
    pass


def _pct(after, before):
    return (after - before) / before * 100.0 if (after is not None and before not in (None, 0)) else None


def diff(baseline, candidate):
    """Two load_receipt() results into the coreglass/tco-diff/v1 report. Rows keep
    every device either side names; status is regressed/improved/flat on the
    tok_per_usd delta when both sides are priced, else the decode_tok_s delta."""
    rows, worst = [], None
    keys = sorted({*baseline["rows"], *candidate["rows"]},
                  key=lambda k: (_DEVICE_ORDER.index(k) if k in _DEVICE_ORDER else len(_DEVICE_ORDER), k))
    for key in keys:
        b, c = baseline["rows"].get(key), candidate["rows"].get(key)
        row = {"device": (c or b)["device"], "key": key, "baseline": b, "candidate": c}
        if b is None or c is None:
            row["status"] = "new" if c is not None else "removed"
            row["deltas"] = {}
        else:
            metric_b = b["tok_per_usd"] if (b["tok_per_usd"] is not None and c["tok_per_usd"] is not None) \
                else b["decode_tok_s"]
            metric_c = c["tok_per_usd"] if (b["tok_per_usd"] is not None and c["tok_per_usd"] is not None) \
                else c["decode_tok_s"]
            d_pct = _pct(metric_c, metric_b)
            row["deltas"] = {
                "decode_tok_s_pct": _pct(c["decode_tok_s"], b["decode_tok_s"]),
                "tok_per_usd_pct": _pct(c["tok_per_usd"], b["tok_per_usd"]),
                "j_per_token_pct": _pct(c["j_per_token"], b["j_per_token"]),
            }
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
        "metric": "tok_per_usd priced rows, decode_tok_s otherwise",
        "rows": rows,
        "worst_regression_pct": round(worst, 4) if worst is not None else None,
        "ok": worst is None,
    }


def _f(value, digits=2):
    return "n/c" if value is None else f"{value:.{digits}f}"


def _pct_s(value):
    return "n/c" if value is None else f"{value:+.1f}%"


def markdown(report):
    """The diff as a compact markdown table for tickets and chat."""
    out = [f"### TCO diff: {report['baseline']} vs {report['candidate']}", "",
           "| device | base tok/s | cand tok/s | Δ | base tok/$ | cand tok/$ | Δ | base J/tok | cand J/tok | status |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for row in report["rows"]:
        b, c, d = row["baseline"] or {}, row["candidate"] or {}, row["deltas"]
        flag = {"regressed": "REGRESSED", "improved": "improved", "flat": "flat",
                "new": "new", "removed": "removed", "unmeasured": "unmeasured"}[row["status"]]
        out.append("| {dev} | {bt} | {ct} | {dt} | {btp} | {ctp} | {dtp} | {bj} | {cj} | {st} |".format(
            dev=row["device"], bt=_f(b.get("decode_tok_s")), ct=_f(c.get("decode_tok_s")),
            dt=_pct_s(d.get("decode_tok_s_pct")), btp=_f(b.get("tok_per_usd"), 3),
            ctp=_f(c.get("tok_per_usd"), 3), dtp=_pct_s(d.get("tok_per_usd_pct")),
            bj=_f(b.get("j_per_token")), cj=_f(c.get("j_per_token")), st=flag))
    w = report["worst_regression_pct"]
    out += ["", (f"worst regression: {f'{w:.1f}%' if w is not None else 'none'} "
                 f"({len(report['rows'])} devices, metric {report['metric']})")]
    return "\n".join(out)
