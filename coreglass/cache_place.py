"""cache-place: does the place of a buffer in memory change its cache hit rate? (Workbook #312)

A last-level cache maps each physical page to a part of its sets. When the pages of a hot buffer
crowd the same sets, lines fall out on every pass although the buffer is smaller than the cache.
The GPU driver picks the physical pages, so a program can only allocate more than it needs, time
several places and keep the fastest. A KernelBench-Mega submission does this on an RTX PRO 6000:
64 start pages of 2 MiB, a 16-way L2 with 65,536 sets, up to 5% between places.

Two inputs:

* **A placement search** (JSON): the repeated times of each place. The best of 64 noisy numbers
  always looks good, so the places are ranked on one half of the repeats and the gain is read
  from the other half.
* **Eviction policy use**: the documented Nsight Compute counters of explicit ``evict_first``,
  ``evict_last`` and ``evict_normal`` accesses (CSV or JSON), or the policies in PTX source.
"""

import csv
import io
import json
import math
import re
import statistics
from pathlib import Path

from .repeatability import _number

SCHEMA = "coreglass/cache-place/v1"
POLICY_SCHEMA = "coreglass/evict-policy/v1"
MIN_PLACES, MIN_REPEATS = 16, 4  # fewer places cannot show a repeating order beyond chance
Z99 = 2.576

# docs.nvidia.com/nsight-compute/ProfilingGuide, "L2 Cache Eviction Metrics"
_METRIC = re.compile(r"smsp__sass_inst_executed_memdesc_explicit_(hitprop|missprop)_evict_"
                     r"(first|last|normal_demote|normal)(?:\.sum)?$")
_PTX_CREATE = re.compile(r"createpolicy\.(?:fractional|range)(?:\.L2::evict_(?:first|last|normal|unchanged))*[^;]*;")
_PTX_POLICY = re.compile(r"L2::evict_(first|last|normal|unchanged)")
_PTX_ACCESS = re.compile(r"\b(ld|st)((?:\.[\w:]+)+)\s*([^;]*);")


# --- placement search -----------------------------------------------------


def _ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2
        i = j + 1
    return ranks


def _spearman(a, b):
    x, y = _ranks(a), _ranks(b)
    mx, my = statistics.fmean(x), statistics.fmean(y)
    top = sum((p - mx) * (q - my) for p, q in zip(x, y))
    bottom = math.sqrt(sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y))
    return top / bottom if bottom else 0.0


def _geometry(doc):
    """Ways a perfectly even spread of the resident data would fill, when the cache is described."""
    keys = ("ways", "sets", "line_bytes", "resident_bytes")
    given = [k for k in keys if doc.get(k) is not None]
    if not given:
        return None
    if len(given) < len(keys):
        raise ValueError(f"the cache geometry needs all of {', '.join(keys)}")
    ways, sets, line, resident = (_number(doc[k], k) for k in keys)
    if min(ways, sets, line, resident) <= 0:
        raise ValueError("the cache geometry must be above 0")
    return {"capacity_bytes": ways * sets * line, "ways": ways, "even_ways": resident / (sets * line),
            "fits": resident <= ways * sets * line, "prov": "modeled"}


def placement(doc, prov="measured"):
    """`coreglass/cache-place/v1` from ``{"cache", "unit", "placements": [{"page", "times"}]}``."""
    rows = doc.get("placements") if isinstance(doc, dict) else None
    if not isinstance(rows, list) or len(rows) < MIN_PLACES:
        raise ValueError(f'expected {{"cache": NAME, "placements": [{{"page": N, "times": [...]}}]}} '
                         f"with {MIN_PLACES} or more places")
    places = {}
    for i, row in enumerate(rows):
        page = row.get("page") if isinstance(row, dict) else None
        times = row.get("times") if isinstance(row, dict) else None
        if isinstance(page, bool) or not isinstance(page, int) or page in places:
            raise ValueError(f"placements[{i}]: page must be a whole number that is used once")
        if not isinstance(times, list) or len(times) < MIN_REPEATS:
            raise ValueError(f"page {page}: needs {MIN_REPEATS} or more times")
        places[page] = [_number(t, f"page {page} times[{j}]") for j, t in enumerate(times)]
        if min(places[page]) <= 0:
            raise ValueError(f"page {page}: a time must be above 0")
    pages = list(places)
    pick = [statistics.median(places[p][::2]) for p in pages]
    check = [statistics.median(places[p][1::2]) for p in pages]
    best, worst = pick.index(min(pick)), pick.index(max(pick))
    middle = statistics.median(check)
    rho = _spearman(pick, check)
    repeatable = rho * math.sqrt(len(pages) - 1) > Z99
    gain, spread = 100 * (middle / check[best] - 1), 100 * (check[worst] / check[best] - 1)
    geometry = _geometry(doc)
    findings = []
    if geometry and not geometry["fits"]:
        verdict = "over-capacity"
        findings.append({"kind": "over-capacity",
                         "detail": f"an even spread needs {geometry['even_ways']:.1f} of {geometry['ways']:g} ways: "
                                   "the data does not fit at any place"})
    elif repeatable and spread > 0:
        verdict = "placement-matters"
        findings.append({"kind": "set-conflict",
                         "detail": (f"the slowest place is {spread:.2f}% slower than the fastest in runs that did not "
                                    "pick them, and the order of the places repeats; set conflicts are the likely cause")})
    else:
        verdict = "not-shown"
    return {"schema": SCHEMA, "prov": prov, "cache": doc.get("cache"), "unit": doc.get("unit"),
            "page_bytes": doc.get("page_bytes"), "places": len(pages), "best_page": pages[best],
            "worst_page": pages[worst], "gain_over_median_pct": gain, "spread_pct": spread,
            "rank_correlation": rho, "order_repeats": repeatable, "geometry": geometry, "verdict": verdict,
            "findings": findings, "ok": not findings}


# --- eviction policies ----------------------------------------------------


def _csv_rows(text):
    """``(kernel, metric, value)`` of an ``ncu --csv`` table, in the wide or the one-row-per-metric form."""
    start = re.search(r'^"?ID"?,', text, re.MULTILINE)
    rows = list(csv.DictReader(io.StringIO(text[start.start():] if start else text)))
    for row in rows:
        kernel = row.get("Kernel Name") or "?"
        if row.get("Metric Name"):
            yield kernel, row["Metric Name"], row.get("Metric Value")
        else:
            for key, value in row.items():
                if key and value:
                    yield kernel, key, value


def _json_rows(doc):
    kernels = doc.get("kernels") if isinstance(doc, dict) else None
    if not isinstance(kernels, list):
        raise ValueError('expected {"kernels": [{"name": NAME, "metrics": {METRIC: VALUE}}]}')
    for kernel in kernels:
        for key, value in (kernel.get("metrics") or {}).items():
            yield str(kernel.get("name") or "?"), key, value


def evict_counters(rows):
    """`coreglass/evict-policy/v1`: explicit L2 eviction policies that each kernel executed."""
    kernels = {}
    for kernel, metric, value in rows:
        m = _METRIC.search(metric.strip())
        if not m:
            continue
        try:
            count = float(str(value).replace(",", ""))
        except ValueError:
            continue  # the unit row of the wide table
        if not math.isfinite(count) or count < 0:
            raise ValueError(f"{kernel}: {metric} is {value}")
        table = kernels.setdefault(kernel, {"hit": {}, "miss": {}})
        side = table["hit" if m.group(1) == "hitprop" else "miss"]
        side[m.group(2)] = side.get(m.group(2), 0) + count
    if not kernels:
        raise ValueError("no smsp__sass_inst_executed_memdesc_explicit_* metrics; collect them with "
                         "ncu --metrics or the instruction section")
    out, findings = [], []
    for name, table in kernels.items():
        total = sum(table["hit"].values())
        shares = {k: 100 * v / total for k, v in table["hit"].items()} if total else {}
        out.append({"kernel": name, "hit_policy": table["hit"], "miss_policy": table["miss"], "hit_share_pct": shares})
        if not total:
            findings.append({"kind": "no-explicit-policy", "kernel": name,
                             "detail": "no access used an explicit policy, so the hints in the source did not run"})
        elif shares.get("last") == 100:
            findings.append({"kind": "all-evict-last", "kernel": name,
                             "detail": "every explicit access asks to stay (evict_last), so the policy protects "
                                       "nothing from the kernel's own streams; mark those evict_first"})
    return {"schema": POLICY_SCHEMA, "prov": "measured", "kernels": out, "findings": findings, "ok": not findings}


def evict_ptx(text):
    """`coreglass/evict-policy/v1`: eviction policies in PTX source, and the accesses that name them."""
    text = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL))
    created = {}
    for m in _PTX_CREATE.finditer(text):
        kinds = _PTX_POLICY.findall(m.group(0))
        register = re.search(r"\.b64\s+(%?\w+)", m.group(0))
        if register:
            created[register.group(1)] = kinds[0] if kinds else "?"
    uses, inline = dict.fromkeys(created, 0), {}
    unknown = 0
    for _, modifiers, operands in _PTX_ACCESS.findall(text):
        if "L2::cache_hint" in modifiers:
            register = operands.rsplit(",", 1)[-1].strip()
            if register in uses:
                uses[register] += 1
            else:
                unknown += 1
        elif direct := _PTX_POLICY.search(modifiers):
            inline[direct.group(1)] = inline.get(direct.group(1), 0) + 1
    if not created and not inline and not unknown:
        raise ValueError("no L2 eviction policy in this PTX")
    findings = [{"kind": "unused-policy", "kernel": None,
                 "detail": f"{reg} (evict_{kind}) is created, but no load or store names it"}
                for reg, kind in created.items() if not uses[reg]]
    accesses = dict(inline)
    for register, count in uses.items():
        accesses[created[register]] = accesses.get(created[register], 0) + count
    return {"schema": POLICY_SCHEMA, "prov": "modeled", "policies": created, "accesses": accesses,
            "accesses_with_unknown_policy": unknown, "findings": findings, "ok": not findings}


def inspect(path):
    """Read a placement search (JSON), eviction counters (JSON or ncu CSV) or PTX source."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".ptx":
        return evict_ptx(text)
    if path.suffix == ".csv":
        return evict_counters(_csv_rows(text))
    doc = json.loads(text)
    return placement(doc) if isinstance(doc, dict) and "placements" in doc else evict_counters(_json_rows(doc))


def describe(report):
    if report["schema"] == SCHEMA:
        lines = [f"{report['cache'] or 'cache'}: {report['places']} places, {report['verdict']}",
                 f"  fastest page {report['best_page']}: {report['gain_over_median_pct']:+.2f}% over the median place, "
                 f"{report['spread_pct']:+.2f}% over the slowest (measured on the other half of the runs)",
                 f"  rank correlation of the two halves: {report['rank_correlation']:.2f}"
                 + ("" if report["order_repeats"] else "; the order of the places does not repeat, so these are chance")]
        if report["geometry"]:
            g = report["geometry"]
            lines.append(f"  an even spread fills {g['even_ways']:.1f} of {g['ways']:g} ways (modeled)")
    elif "policies" in report:
        used = ", ".join(f"{n} evict_{k}" for k, n in sorted(report["accesses"].items())) or "none"
        lines = [f"PTX: {len(report['policies'])} policies created; accesses: {used}"]
    else:
        lines = []
        for k in report["kernels"]:
            shares = ", ".join(f"{p} {v:.1f}%" for p, v in sorted(k["hit_share_pct"].items())) or "none"
            lines.append(f"{k['kernel']}: explicit hit policy {shares}")
    lines.extend(f"{f['kind']}: {f['kernel'] + ': ' if f.get('kernel') else ''}{f['detail']}" for f in report["findings"])
    return "\n".join(lines)
