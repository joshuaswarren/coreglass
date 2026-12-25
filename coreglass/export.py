"""Export any Coreglass view to a shareable image.

`render_svg(spec, palette)` builds the SVG for a view; `export(spec, out,
scale)` writes it to `--out` (a .png out also rasters through the build
headless-Chrome path). `spec` is a dict keyed on `view`:

  live    {"view": "live", "state": <GET /api/state dict>}
  run     {"view": "run" | "replay", "capture": <capture path or bundle>}
  compare {"view": "compare", "names": [spec, ...]}
  xray    {"view": "xray", "name": <receipt path>}
  diff    {"view": "diff", "before": <receipt>, "after": <receipt>,
           "gate": optional percent, "counter_gate": optional percent}
"""

import math
import json
import urllib.request
from pathlib import Path

from . import airgap, build, compare, theme, views, xray

VIEWS = ("live", "run", "replay", "compare", "xray", "diff")
W = views.W
ROW = 34


def _page(palette, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" '
            f'width="{W}" height="{h}"><rect width="{W}" height="{h}" '
            f'fill="{palette["bg"]}"/>{body}</svg>')


def _table(palette, title, subtitle, cols, rows, hot=None, note=None):
    """A palette-themed table: cols = [(label, width_chars)]; hot(row) -> bool
    flags a row as a regression (sun_top text)."""
    col_x, x = [], 60
    for _, cw in cols:
        col_x.append(x)
        x += int(cw * 11.5)
    total_h = 150 + max(len(rows), 1) * ROW + (120 if note else 60)
    b = views.t(60, 92, title, 34, palette["text"], 700)
    if subtitle:
        b += views.t(60, 124, subtitle, 15, palette["dim"], 400)
    top = 160
    b += views.r(40, top - 10, W - 80, 34 + len(rows) * ROW + 14, palette["panel"], 10)
    for (lbl, _), cx in zip(cols, col_x):
        b += views.t(cx, top + 16, lbl.upper(), 12, palette["dim"], 700)
    for i, row in enumerate(rows):
        y = top + 34 + i * ROW + 16
        fill = palette["sun_top"] if hot and hot(row) else palette["text"]
        for val, (_, cw), cx in zip(row, cols, col_x):
            s = "" if val is None else str(val)  # views.t escapes once
            if len(s) > cw:
                s = s[:cw - 1] + "…"
            b += views.t(cx, y, s, 14, fill, 400, mono=True)
    if note:
        b += views.t(60, top + 34 + len(rows) * ROW + 44, note, 14, palette["dim"], 400)
    return _page(palette, total_h, b)


def _fmt(v, unit=None):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:g}{' ' + unit if unit else ''}"
    return f"{v}{' ' + unit if unit else ''}"


def _live_svg(spec, palette):
    st = spec["state"]
    rows = [("mode", st.get("mode")), ("target", st.get("target") or "–"),
            ("capture", st.get("capture") or "–"), ("samples", st.get("samples", 0)),
            ("theme", st.get("palette")), ("error", st.get("error") or "–")]
    rows += [(f"log {i + 1}", line) for i, line in enumerate(st.get("log", []))]
    return _table(palette, "Coreglass live session",
                  "exported from the running app", [("key", 14), ("value", 110)],
                  rows)


def _run_svg(spec, palette):
    bundle = build.load([spec["capture"]])
    frames = views.render_all(bundle, palette=palette)
    h = views.H * len(frames)
    parts = []
    for i, (_, svg) in enumerate(frames):
        inner = svg[svg.index(">") + 1:svg.rindex("</svg>")]
        # without a size of its own a frame is as tall as the whole image, and is drawn in the middle of that
        parts.append(f'<svg y="{i * views.H}" width="{views.W}" height="{views.H}" viewBox="0 0 {views.W} {views.H}">{inner}</svg>')
    return _page(palette, h, "".join(parts))


def _shown(*names):
    """The names of receipts for the title of an image. Relative paths stay as they were typed. An absolute path names the
    user and the folders of the machine, and the image is made to be shared: each receipt is then shown by its file name,
    and two files of one name also by their folder."""
    paths = [Path(n) for n in names]
    if not any(p.is_absolute() for p in paths):
        return names
    if len({p.name for p in paths}) < len(paths):
        return tuple(str(Path(p.parent.name, p.name)) for p in paths)
    return tuple(p.name for p in paths)


def _left_out(count):
    return f" · {count} more rows are not shown (coreglass export --top N)" if count else ""


def _xray_svg(spec, palette):
    name = spec["name"]
    rep = spec["report"] if "report" in spec else xray.load_report(Path(name))
    (name,) = _shown(name)
    cols = [("component", 16), ("label", 40), ("value", 12), ("unit", 8),
            ("share", 8), ("prov", 12), ("note", 44)]
    top = spec.get("top") or 15
    every = rep.get("attribution", [])
    rows = [[r.get("component") or "", r.get("label"), _fmt(r.get("value")), r.get("unit") or "",
             ("–" if r.get("share") is None else f"{r['share'] * 100:.1f}%"),
             r.get("prov") or "", r.get("note") or ""]
            for r in every[:top]]
    note = " · ".join(rep.get("flags") or []) or None
    if rep.get("skipped"):
        note = (note + " | " if note else "") + "; ".join(
            f"{_shown(str(s.get('src')))[0]}: {s.get('error')}" for s in rep["skipped"])
    return _table(palette, f"xray · {name}",
                  " · ".join(rep.get("tools") or ["no recognized receipts"]) + _left_out(len(every) - len(rows)), cols, rows,
                  note=note)


def _diff_svg(spec, palette):
    b_name, a_name = spec["before"], spec["after"]
    b_rep = spec["b_report"] if "b_report" in spec else xray.load_report(Path(b_name))
    a_rep = spec["a_report"] if "a_report" in spec else xray.load_report(Path(a_name))
    for side, rep in (("before", b_rep), ("after", a_rep)):
        if not rep["attribution"] and rep.get("skipped"):
            raise SystemExit(f"{side}: no attribution rows parsed")
    b_name, a_name = _shown(b_name, a_name)
    d = xray.diff(b_rep, a_rep, spec.get("top"))
    gate = spec.get("gate")
    if gate is not None:
        if not (isinstance(gate, (int, float)) and math.isfinite(gate) and gate >= 0):
            raise SystemExit("--gate must be a finite non-negative percent")
        worst = xray.diff_gate(d)
        d["gate"] = {"threshold": gate,
                     "tripped": bool(worst and worst[0] > gate),
                     "worst": ({"pct": worst[0], "row": worst[1]} if worst else None)}
    cols = [("label", 34), ("before", 12), ("after", 12), ("delta", 12),
            ("delta %", 10), ("direction", 14)]
    pct = lambda r: "∞" if r.get("delta_pct") is None else f"{r['delta_pct']:g}%"
    rows = [[r.get("label"), _fmt(r.get("before")), _fmt(r.get("after")),
             _fmt(r.get("delta")), pct(r), r.get("direction")] for r in d.get("deltas", [])]
    rows += [[f"+ {r.get('label')} (new)", "–", _fmt(r.get("value")), "–", "–", "new"]
             for r in d.get("new", [])]
    rows += [[f"- {r.get('label')} (removed)", _fmt(r.get("value")), "–", "–", "–", "removed"]
             for r in d.get("removed", [])]
    g = d.get("gate")
    verdict = (f"gate {'TRIPPED' if g['tripped'] else 'clear'}: worst "
               f"{g['worst']['pct']:.1f}% on {g['worst']['row']['label']}" if g and g.get("worst")
               else (f"gate {g['threshold']}%: no regression rows" if g else None))
    counter = spec.get("counter_gate")
    if counter is not None:
        if not (isinstance(counter, (int, float)) and math.isfinite(counter) and counter >= 0):
            raise SystemExit("--counter-gate must be a finite non-negative percent")
        why = xray.counter_gate_failure(d, counter)
        said = f"counter-gate TRIPPED: {why}" if why else f"counter-gate clear at {counter:g}%"
        verdict = f"{verdict} · {said}" if verdict else said
    c = d.get("counts", {})
    return _table(palette, f"xray diff · {b_name} → {a_name}",
                  f"{c.get('matched', 0)} matched · {c.get('changed', 0)} changed · "
                  f"{c.get('new', 0)} new · {c.get('removed', 0)} removed"
                  + _left_out(sum(c.get(k, 0) for k in ("changed", "new", "removed")) - len(rows)),
                  cols, rows, hot=lambda r: r[5] == "regression", note=verdict)


def render_svg(spec, palette=None):
    """The SVG text for one exported view (`spec` as documented at the top)."""
    palette = palette or theme.SYNTHWAVE
    views.use(palette)
    v = spec.get("view")
    if v == "live":
        return _live_svg(spec, palette)
    if v in ("run", "replay"):
        return _run_svg(spec, palette)
    if v == "compare":
        vs = compare.variants(spec["names"], capture_dir=spec.get("capture_dir"))
        return compare.render(vs, palette=palette)
    if v == "xray":
        with xray.reading(spec["name"]):  # a saved report that was cut or edited fails in here
            return _xray_svg(spec, palette)
    if v == "diff":
        with xray.reading(spec["before"], spec["after"]):
            return _diff_svg(spec, palette)
    raise SystemExit(f"export: unknown view {v!r} (one of {', '.join(VIEWS)})")


def export(spec, out, scale=2.0, theme_name="synthwave"):
    """Write the view image to `out`; .png out also leaves the .svg beside it."""
    svg = render_svg(spec, theme.get(theme_name))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".png":
        svg_path = out.with_suffix(".svg")
        svg_path.write_text(svg)
        build.shoot(svg_path, out, scale)
        return {"svg": str(svg_path), "png": str(out)}
    out.write_text(svg)
    return {"svg": str(out)}


def live_state(app_url):
    """GET /api/state from a running coreglass app (the live view's source).

    Outside the try: an air-gap refusal is not a dead app, and keeps its own error."""
    airgap.guard(f"{app_url.rstrip('/')}/api/state")
    try:
        with urllib.request.urlopen(f"{app_url.rstrip('/')}/api/state", timeout=5) as r:
            return json.loads(r.read())
    except (OSError, ValueError) as e:  # ValueError: no URL, or an answer that is no JSON
        raise SystemExit(f"no coreglass app answers at {app_url} ({getattr(e, 'reason', e)}). Start `coreglass app`, or give "
                         "its address with --app") from None
