"""Structured JSON contract for `coreglass xray` reports and receipt records.

`coreglass/xray.py` builds two shapes: a per-receipt *record* (`tool`, `kind`,
`attribution`, `headroom`, `flags`, optional `timeline`/`compile`/`meta`/
`evidence`) and the aggregate *report* (`coreglass/xray-report/v2`). Both are
consumed by downstream lanes (`--summary`, `--diff`, `--ci-gate`, `--bundle`,
`--validate`) and by other tools that read a saved report, so a parser that
drops a required key or writes a share of 1.4 breaks them silently — the
report still serializes, it just ranks and diffs nonsense.

This module is the machine-checkable half of that contract. It is a small
hand-rolled validator (standard library only, like the rest of the package)
so it ships without a `jsonschema` dependency, and it reports findings as
`{path, severity, message}` where `path` is a JSONPath-ish pointer into the
document (`$.attribution[3].share`).

Severity split:

- `error`   — a structural violation: a missing report section, a wrong type, a
               value outside its domain (`prov`, `share`, `headroom_pct`), a row
               whose `src` is not in `sources`, a `tool_kind` that does not
               start with its `tool_name`, an `evidence.inferences` entry the
               report did not mark `prov: modeled`, busy time past its own
               window. A report with an error is not safe to gate on.
- `warning` — advisory: one receipt emitting the same attribution key twice
               (those rows fold in `--diff`, so it is usually a duplicated
               counter), a report with no rows at all, an unrecognized
               `evidence` key.

Provenance is an enum here on purpose. `measured`, `modeled`, `replay` and
`demo` are the bundle vocabulary from docs/DESIGN.md; `reflection` is the
extra value xray uses for driver-reported PSO threadgroup reflection (a
number the driver reported about the pipeline, which is neither a runtime
counter nor a model).

Import direction: `xray` never imports this module, so importing `xray` here
to share `REPORT_SCHEMA` is safe. Keep it that way (the CLI imports both).
"""

import math

from coreglass import kernel_counters, physical_bounds, shader_analysis, tco, xray

SCHEMA = "coreglass/xray-schema/v1"

ERROR = "error"
WARNING = "warning"

PROV = ("measured", "modeled", "replay", "demo", "reflection")
COMPONENTS = ("gpu", "cpu", "ane", "ssd", "mem", "host", "kv", "moe")

# The report sections build_report always emits, and their row validators.
_LIST_SECTIONS = ("attribution", "headroom", "timeline", "compile", "skipped")
_EVIDENCE_KEYS = ("observations", "inferences", "unknowns", "limitations")
_NUM = (int, float)


def _is_num(v):
    """A finite JSON number; bool is an int subclass and NaN/inf are not JSON."""
    try:
        return isinstance(v, _NUM) and not isinstance(v, bool) and math.isfinite(v)
    except OverflowError:  # JSON has whole numbers of any size. The readers print and compare a number as a float
        return False


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_str(v, *, nonempty=False):
    if not isinstance(v, str):
        return False
    return bool(v.strip()) if nonempty else True


def _finding(findings, path, message, severity=ERROR):
    findings.append({"path": path, "severity": severity, "message": message})
    return findings


def _field(findings, obj, key, path, *, kinds, required=True, nonempty=False):
    """Check one key against a tuple of predicates; returns the value when it is safe to keep reading."""
    where = f"{path}.{key}"
    if key not in obj or obj[key] is None:
        if required:
            _finding(findings, where, f"missing required key {key!r}")
        return None
    value = obj[key]
    for kind, label in kinds:
        if kind(value):
            return value
    _finding(findings, where, f"expected {label}, got {type(value).__name__}: {value!r}"[:200])
    return None


_STR = ((lambda v: _is_str(v, nonempty=True), "a non-empty string"),)
_STR_ANY = ((lambda v: _is_str(v), "a string"),)
_NUMBER = ((_is_num, "a finite number"),)
_INT = ((_is_int, "an integer"),)
_OBJECT = ((lambda v: isinstance(v, dict), "an object"),)
_LIST = ((lambda v: isinstance(v, list), "a list"),)


def _optional(findings, obj, key, path, check):
    """A key that may be absent or null; when present it must satisfy `check`."""
    if obj.get(key) is None:
        return None
    return check(obj[key], f"{path}.{key}")


def _prov(findings, row, path, *, required=True):
    value = _field(findings, row, "prov", path, kinds=_STR, required=required)
    if value is not None and value not in PROV:
        _finding(findings, f"{path}.prov",
                 f"prov {value!r} is not one of {', '.join(PROV)}")
    return value


def _share(findings, obj, key, path, *, high=1.0):
    value = _optional(findings, obj, key,
                      path, lambda v, p: _field(findings, {key: v}, key, path, kinds=_NUMBER)
                      and v)
    if value is not None and not 0.0 <= value <= high:
        _finding(findings, f"{path}.{key}", f"{key} {value!r} is outside [0, {high}]")
    return value


def attribution_row(findings, row, path):
    if not isinstance(row, dict):
        _finding(findings, path, f"expected an attribution object, got {type(row).__name__}")
        return
    comp = _field(findings, row, "component", path, kinds=_STR)
    if comp is not None and comp not in COMPONENTS:
        _finding(findings, f"{path}.component",
                 f"component {comp!r} is not one of {', '.join(COMPONENTS)}")
    _field(findings, row, "label", path, kinds=_STR)
    unit = _field(findings, row, "unit", path, kinds=_STR)
    # GPU identifiers are displayed in attribution but are not numeric counters or diff deltas.
    _field(findings, row, "value", path, kinds=_STR if unit == "id" else _NUMBER)
    _field(findings, row, "src", path, kinds=_STR)
    _prov(findings, row, path)
    _share(findings, row, "share", path)
    # build_report stamps all three names; a hand-written or legacy row may carry `tool` only.
    _optional(findings, row, "tool", path,
              lambda v, p: _field(findings, {"tool": v}, "tool", path, kinds=_STR))
    _optional(findings, row, "tool_name", path,
              lambda v, p: _field(findings, {"tool_name": v}, "tool_name", path, kinds=_STR))
    kind = _optional(findings, row, "tool_kind", path,
                     lambda v, p: _field(findings, {"tool_kind": v}, "tool_kind", path, kinds=_STR))
    name = row.get("tool_name")
    if isinstance(kind, str) and isinstance(name, str) and not kind.startswith(name + ":"):
        _finding(findings, f"{path}.tool_kind",
                 f"tool_kind {kind!r} does not start with tool_name {name!r} + ':'")
    _optional(findings, row, "note", path,
              lambda v, p: _field(findings, {"note": v}, "note", path, kinds=_STR_ANY))
    for key in ("counter", "scope", "kernel"):  # --diff can pair Metal shape rows by kernel
        _optional(findings, row, key, path, lambda v, p: _field(findings, {key: v}, key, path, kinds=_STR))
    modeled = row.get("tco")
    if modeled is not None:
        if not isinstance(modeled, dict):
            _finding(findings, f"{path}.tco",
                     f"expected a TCO row object, got {type(modeled).__name__}")
        elif modeled.get("prov") != "modeled":
            _finding(findings, f"{path}.tco.prov",
                     f"prov {modeled.get('prov')!r} is not 'modeled'")


def headroom_row(findings, row, path):
    if not isinstance(row, dict):
        _finding(findings, path, f"expected a headroom object, got {type(row).__name__}")
        return
    _field(findings, row, "label", path, kinds=_STR)
    _field(findings, row, "value", path, kinds=_NUMBER)
    _optional(findings, row, "ceiling", path,
              lambda v, p: _field(findings, {"ceiling": v}, "ceiling", path, kinds=_NUMBER))
    _field(findings, row, "unit", path, kinds=_STR)
    _field(findings, row, "src", path, kinds=_STR)
    _prov(findings, row, path)
    # `headroom_pct` is `100 * (ceiling - value) / ceiling`, so it is bounded above by 100
    # but has no floor: a value past its ceiling is negative headroom (an ANEC package
    # whose allocated surfaces are 32x its logical bytes renders -3100%). Bounding it at
    # 0 would reject that legitimate over-budget row. `factor` = ceiling/value is the
    # ratio and is likewise unbounded below 1.
    pct = _optional(findings, row, "headroom_pct", path,
                    lambda v, p: _field(findings, {"headroom_pct": v}, "headroom_pct",
                                        path, kinds=_NUMBER))
    if pct is not None and pct > 100.0:
        _finding(findings, f"{path}.headroom_pct",
                 f"headroom_pct {pct!r} exceeds 100 (100 * (ceiling - value) / ceiling "
                 "cannot pass it for a non-negative value)")
    _optional(findings, row, "factor", path,
              lambda v, p: _field(findings, {"factor": v}, "factor", path, kinds=_NUMBER))
    # A row claiming a ceiling of 100% and a value of 0 renders "0x" in markdown;
    # `_head` guards that, so a factor without a ceiling means a parser bypassed it.
    if row.get("ceiling") is None and row.get("factor") is not None:
        _finding(findings, f"{path}.factor", "factor present without a ceiling")


def timeline_row(findings, row, path):
    if not isinstance(row, dict):
        _finding(findings, path, f"expected a timeline object, got {type(row).__name__}")
        return
    _field(findings, row, "track", path, kinds=_STR)
    for key in ("spans", "busy_ms", "wall_ms", "busy_pct", "median_us", "p99_us"):
        if key not in row:  # the tables read each of them, and show a null as "not measured"
            _finding(findings, f"{path}.{key}", f"missing key {key!r} (null when it was not measured)")
    for key in ("spans",):
        _optional(findings, row, key, path,
                  lambda v, p: _field(findings, {key: v}, key, path, kinds=_INT))
    for key in ("busy_ms", "wall_ms", "median_us", "p99_us"):
        _optional(findings, row, key, path,
                  lambda v, p: _field(findings, {key: v}, key, path, kinds=_NUMBER))
    pct = _share(findings, row, "busy_pct", path, high=100.0)
    busy, wall = row.get("busy_ms"), row.get("wall_ms")
    if _is_num(busy) and _is_num(wall) and wall > 0 and busy > wall * 1.001:
        _finding(findings, f"{path}.busy_ms",
                 f"busy {busy} ms exceeds the window {wall} ms (overlapping spans must count once)")
    if pct is not None and not _is_num(busy):
        _finding(findings, f"{path}.busy_pct", "busy_pct present without a busy_ms")
    _field(findings, row, "src", path, kinds=_STR)
    _prov(findings, row, path)


def compile_row(findings, row, path):
    if not isinstance(row, dict):
        _finding(findings, path, f"expected a compile object, got {type(row).__name__}")
        return
    _field(findings, row, "target", path, kinds=_STR)
    _field(findings, row, "label", path, kinds=_STR)
    _field(findings, row, "value", path, kinds=_NUMBER)
    _field(findings, row, "unit", path, kinds=_STR)
    _field(findings, row, "src", path, kinds=_STR)
    _prov(findings, row, path)


def skipped_row(findings, row, path):
    if not isinstance(row, dict):
        _finding(findings, path, f"expected a skipped object, got {type(row).__name__}")
        return
    _field(findings, row, "src", path, kinds=_STR)
    _field(findings, row, "error", path, kinds=_STR)


def waterfall_row(findings, row, path):
    if not isinstance(row, dict):
        _finding(findings, path, f"expected a waterfall object, got {type(row).__name__}")
        return
    for key in ("track", "name", "src"):
        _field(findings, row, key, path, kinds=_STR)
    for key in ("start_ms", "window_ms", "busy_ms"):
        if not _is_num(row.get(key)):
            _finding(findings, f"{path}.{key}", f"expected a finite number, got {row.get(key)!r}")
    bins = row.get("bins")
    if not isinstance(bins, list) or len(bins) != xray.WATERFALL_BINS \
            or not all(_is_num(b) and 0 <= b <= 1 for b in bins):
        _finding(findings, f"{path}.bins", f"expected {xray.WATERFALL_BINS} fractions in [0, 1]")
    _prov(findings, row, path)


_SHADER_STATUSES = {"subgroup_broadcast": ("reported", "zero", "candidate"),
                    "threadgroup_bank_conflict": ("risk",),
                    "register_spill": ("reported", "zero", "risk")}


def _shader_analysis(findings, row, path):
    hints = _field(findings, row, "shader_analysis", path, kinds=_OBJECT, required=False)
    for kind in hints or {}:
        hint = _field(findings, hints, kind, f"{path}.shader_analysis", kinds=_OBJECT)
        if hint is None:
            continue
        where = f"{path}.shader_analysis.{kind}"
        status = _field(findings, hint, "status", where, kinds=_STR)
        if status not in _SHADER_STATUSES.get(kind, ()):
            _finding(findings, f"{where}.status", "unknown shader analysis status")
        prov = _prov(findings, hint, where)
        if status in ("candidate", "risk") and prov != "modeled":
            _finding(findings, f"{where}.prov", "a shader hypothesis must be modeled")


def kernel_row(findings, row, path):
    if not isinstance(row, dict):
        _finding(findings, path, f"expected a kernel object, got {type(row).__name__}")
        return
    for key in ("kernel", "src"):
        _field(findings, row, key, path, kinds=_STR)
    for key in ("tool_kind", "ident"):  # --diff pairs the kernels of two reports by these
        _optional(findings, row, key, path, lambda v, p: _field(findings, {key: v}, key, path, kinds=_STR))
    occ = _field(findings, row, "occupancy", path, kinds=_OBJECT, required=False)
    if occ is not None:
        where = f"{path}.occupancy"
        _prov(findings, occ, where)
        _field(findings, occ, "basis", where, kinds=_STR)
        for key in ("pct", "lane_fill_pct"):
            _share(findings, occ, key, where, high=100)
    memory = _field(findings, row, "shared_memory", path, kinds=_OBJECT, required=False)
    if memory is not None:
        where = f"{path}.shared_memory"
        _prov(findings, memory, where)
        _field(findings, memory, "space", where, kinds=_STR)
        size = _field(findings, memory, "bytes", where, kinds=_INT)
        if size is not None and size < 0:
            _finding(findings, f"{where}.bytes", "expected a nonnegative byte count")
        limit = _field(findings, memory, "limit_bytes", where, kinds=_INT, required=False)
        if limit is not None and limit <= 0:
            _finding(findings, f"{where}.limit_bytes", "expected a positive byte limit")
        pct = _field(findings, memory, "pct_of_limit", where, kinds=_NUMBER, required=False)
        if pct is not None and (limit is None or limit <= 0 or size is None or not 0 <= size < 2**64
                                or pct != round(100 * size / limit, 1)):
            _finding(findings, f"{where}.pct_of_limit", "expected memory use as a percentage of the limit")
    _shader_analysis(findings, row, path)
    warnings = _field(findings, row, "warnings", path, kinds=_LIST, required=False)
    for i, warning in enumerate(warnings or []):
        if not _is_str(warning, nonempty=True):
            _finding(findings, f"{path}.warnings[{i}]", "expected a warning code")
    counters = _field(findings, row, "counters", path, kinds=_OBJECT)
    for key, value in (counters if isinstance(counters, dict) else {}).items():
        if key not in kernel_counters.COUNTERS:
            _finding(findings, f"{path}.counters.{key}", "unknown kernel counter", WARNING)
        if not _is_num(value):
            _finding(findings, f"{path}.counters.{key}", f"expected a finite number, got {value!r}")


_ROWS = {"kernels": kernel_row, "attribution": attribution_row, "headroom": headroom_row, "waterfall": waterfall_row,
         "timeline": timeline_row, "compile": compile_row, "skipped": skipped_row}


def receipt_findings(rec, *, path="$"):
    """Findings for one `parse()` record: the shape `build_report` folds into the report."""
    findings = []
    if not isinstance(rec, dict):
        _finding(findings, path, f"expected a record object, got {type(rec).__name__}")
        return findings
    _field(findings, rec, "tool", path, kinds=_STR)
    _field(findings, rec, "kind", path, kinds=_STR)
    for key in ("attribution", "headroom", "flags"):
        rows = _field(findings, rec, key, path, kinds=_LIST)
        if rows is None or key == "flags":
            continue
        for i, row in enumerate(rows):
            _ROWS[key](findings, row, f"{path}.{key}[{i}]")
    for key in ("timeline", "compile", "waterfall", "kernels"):
        rows = _optional(findings, rec, key, path,
                         lambda v, p: _field(findings, {key: v}, key, path, kinds=_LIST))
        if rows is None:
            continue
        for i, row in enumerate(rows):
            _ROWS[key](findings, row, f"{path}.{key}[{i}]")
    meta = _optional(findings, rec, "meta", path,
                     lambda v, p: _field(findings, {"meta": v}, "meta", path, kinds=_OBJECT))
    if isinstance(meta, dict):
        for key in meta:
            if not _is_str(key):
                _finding(findings, f"{path}.meta", f"non-string meta key {key!r}")
    evidence = _optional(findings, rec, "evidence", path,
                         lambda v, p: _field(findings, {"evidence": v}, "evidence", path,
                                             kinds=_OBJECT))
    if isinstance(evidence, dict):
        _evidence(findings, evidence, f"{path}.evidence")
    return findings


def _evidence(findings, evidence, path):
    for key in evidence:
        if key not in _EVIDENCE_KEYS:
            _finding(findings, f"{path}.{key}",
                     f"unknown evidence key {key!r}; expected one of {', '.join(_EVIDENCE_KEYS)}",
                     WARNING)
    for key in _EVIDENCE_KEYS:
        rows = evidence.get(key)
        if rows is None:
            continue
        if not isinstance(rows, list):
            _finding(findings, f"{path}.{key}",
                     f"expected a list of strings or objects, got {type(rows).__name__}")
            continue
        for i, row in enumerate(rows):
            if not isinstance(row, (str, dict)):
                _finding(findings, f"{path}.{key}[{i}]",
                         f"expected a string or object, got {type(row).__name__}")


def report_findings(report, *, path="$"):
    """Findings for a full `coreglass/xray-report/v2` document."""
    findings = []
    if not isinstance(report, dict):
        _finding(findings, path, f"expected a report object, got {type(report).__name__}")
        return findings
    schema = _field(findings, report, "schema", path, kinds=_STR)
    if isinstance(schema, str) and schema != xray.REPORT_SCHEMA:
        _finding(findings, f"{path}.schema",
                 f"schema {schema!r} is not {xray.REPORT_SCHEMA!r}")
    tools = _field(findings, report, "tools", path, kinds=_LIST)
    if isinstance(tools, list):
        for i, tool in enumerate(tools):
            if not _is_str(tool, nonempty=True):
                _finding(findings, f"{path}.tools[{i}]", f"expected a tool:kind string, got {tool!r}")
        if not tools:
            _finding(findings, f"{path}.tools", "the report lists no tools", WARNING)
    sources = _field(findings, report, "sources", path, kinds=_LIST)
    if isinstance(sources, list):
        for i, src in enumerate(sources):
            if not _is_str(src, nonempty=True):
                _finding(findings, f"{path}.sources[{i}]", f"expected a path string, got {src!r}")
    for key in _LIST_SECTIONS:
        rows = _field(findings, report, key, path, kinds=_LIST)
        if rows is None:
            continue
        for i, row in enumerate(rows):
            _ROWS[key](findings, row, f"{path}.{key}[{i}]")
            if key in ("timeline", "compile") and isinstance(row, dict):  # build_report names the tool of each row
                _field(findings, row, "tool", f"{path}.{key}[{i}]", kinds=_STR)
    waterfall = _optional(findings, report, "waterfall", path,
                          lambda v, p: _field(findings, {"waterfall": v}, "waterfall", path, kinds=_LIST))
    for i, row in enumerate(waterfall or []):
        waterfall_row(findings, row, f"{path}.waterfall[{i}]")
    kernels = _optional(findings, report, "kernels", path,
                        lambda v, p: _field(findings, {"kernels": v}, "kernels", path, kinds=_LIST))
    for i, row in enumerate(kernels or []):
        kernel_row(findings, row, f"{path}.kernels[{i}]")
    if (not has_errors(findings)
            and report.get("shader_summary") != shader_analysis.summary(kernels or []).get("shader_summary")):
        _finding(findings, f"{path}.shader_summary", "expected status counts from the captured shader kernels")
    devices = _optional(findings, report, "devices", path,
                        lambda v, p: _field(findings, {"devices": v}, "devices", path, kinds=_LIST))
    for i, name in enumerate(devices or []):
        if not _is_str(name, nonempty=True):
            _finding(findings, f"{path}.devices[{i}]", f"expected a device name, got {name!r}")
    # `flags` is a flat list of caveat strings a lane reads first: one non-string and
    # `xray.markdown` raises on it, so the type is part of the contract.
    flags = _field(findings, report, "flags", path, kinds=_LIST)
    for i, flag in enumerate(flags or []):
        if not isinstance(flag, str):
            _finding(findings, f"{path}.flags[{i}]", f"expected a string, got {type(flag).__name__}")
    evidence = _field(findings, report, "evidence", path, kinds=_OBJECT)
    if isinstance(evidence, dict):
        missing = [k for k in _EVIDENCE_KEYS if k not in evidence]
        if missing:
            _finding(findings, f"{path}.evidence",
                     f"missing evidence key(s): {', '.join(missing)}")
        _evidence(findings, evidence, f"{path}.evidence")
    _tco_block(findings, report, path)
    _workloads_block(findings, report, path)
    _bounds_gate_block(findings, report, path)
    _cross_checks(findings, report)
    return findings


def _workloads_block(findings, report, path):
    workloads = _optional(findings, report, "workloads", path,
                          lambda v, p: _field(findings, {"workloads": v}, "workloads", path, kinds=_OBJECT))
    if not isinstance(workloads, dict):
        return
    raw_sources = report.get("sources")
    sources = {src for src in raw_sources if isinstance(src, str)} if isinstance(raw_sources, list) else set()
    for src, workload in workloads.items():
        where = f"{path}.workloads[{src!r}]"
        if not _is_str(src, nonempty=True):
            _finding(findings, where, f"expected a non-empty source path key, got {src!r}")
        elif isinstance(raw_sources, list) and src not in sources:
            _finding(findings, where, f"workload source {src!r} is not listed in sources")
        if not isinstance(workload, dict):
            _finding(findings, where, f"expected a workload object, got {type(workload).__name__}")
            continue
        for key in workload:
            if key not in ("model", "context", "device"):
                _finding(findings, f"{where}.{key}", f"unknown workload key {key!r}", WARNING)
        for key in ("model", "device"):
            if key in workload and not _is_str(workload[key], nonempty=True):
                _finding(findings, f"{where}.{key}", f"expected a non-empty string, got {workload[key]!r}")
        context = workload.get("context")
        if context is not None and (not _is_num(context) or context <= 0):
            _finding(findings, f"{where}.context", f"expected a positive finite number, got {context!r}")


def _bounds_gate_block(findings, report, path):
    block = report.get("bounds_gate")
    if block is None:
        return
    where = f"{path}.bounds_gate"
    if not isinstance(block, dict):
        _finding(findings, where, f"expected a bounds_gate object, got {type(block).__name__}")
        return
    schema = _field(findings, block, "schema", where, kinds=_STR)
    if isinstance(schema, str) and schema != physical_bounds.BOUNDS_GATE_SCHEMA:
        _finding(findings, f"{where}.schema",
                 f"schema {schema!r} is not {physical_bounds.BOUNDS_GATE_SCHEMA!r}")
    if block.get("prov") != "modeled":
        _finding(findings, f"{where}.prov", f"prov {block.get('prov')!r} is not 'modeled'")
    if type(block.get("ok")) is not bool:
        _finding(findings, f"{where}.ok", f"expected a boolean, got {block.get('ok')!r}")
    gap = _field(findings, block, "gap_threshold", where, kinds=_NUMBER)
    if gap is not None and gap <= 1.0:
        _finding(findings, f"{where}.gap_threshold", f"gap_threshold {gap!r} must be > 1")
    checked = _field(findings, block, "checks_evaluated", where, kinds=_INT)
    if checked is not None and checked < 0:
        _finding(findings, f"{where}.checks_evaluated", f"checks_evaluated {checked!r} must be >= 0")
    anomalies = _field(findings, block, "anomalies", where, kinds=_LIST)
    for i, item in enumerate(anomalies or []):
        apath = f"{where}.anomalies[{i}]"
        if not isinstance(item, dict):
            _finding(findings, apath, f"expected an anomaly object, got {type(item).__name__}")
            continue
        for key in ("kind", "severity", "label", "src", "detail"):
            _field(findings, item, key, apath, kinds=_STR)
        for key in ("ratio", "threshold"):
            _field(findings, item, key, apath, kinds=_NUMBER, required=False)


def _tco_block(findings, report, path):
    """The optional `tco` receipt: modeled tokens-per-dollar multipliers attached
    next to measured tok/s rows. Multipliers are always `prov: modeled` — a row
    that claims otherwise is an error, and a device outside the declared cost
    table is refused rather than priced by guesswork."""
    block = report.get("tco")
    if block is None:
        return
    if not isinstance(block, dict):
        _finding(findings, f"{path}.tco",
                 f"expected a TCO receipt object, got {type(block).__name__}")
        return
    if block.get("schema") != tco.SCHEMA:
        _finding(findings, f"{path}.tco.schema",
                 f"schema {block.get('schema')!r} is not {tco.SCHEMA!r}")
    if block.get("prov") != "modeled":
        _finding(findings, f"{path}.tco.prov", f"prov {block.get('prov')!r} is not 'modeled'")
    rows = block.get("rows")
    if not isinstance(rows, list):
        _finding(findings, f"{path}.tco.rows", "expected a list of TCO rows")
        return
    for i, row in enumerate(rows):
        rpath = f"{path}.tco.rows[{i}]"
        if not isinstance(row, dict):
            _finding(findings, rpath, f"expected a TCO row object, got {type(row).__name__}")
            continue
        if row.get("device") not in tco.DEVICES:
            _finding(findings, f"{rpath}.device",
                     f"device {row.get('device')!r} is not a TCO device; known: "
                     f"{', '.join(tco.device_names())}")
        if row.get("prov") != "modeled":
            _finding(findings, f"{rpath}.prov", f"prov {row.get('prov')!r} is not 'modeled'")
        for key in ("tok_s", "tokens_per_dollar"):
            value = row.get(key)
            if value is not None and not _is_num(value):
                _finding(findings, f"{rpath}.{key}",
                         f"expected a finite number or null, got {value!r}")
        vs = row.get("vs")
        if not isinstance(vs, dict):
            _finding(findings, f"{rpath}.vs", "expected a reference map object")
            continue
        for ref, m in vs.items():
            if not isinstance(m, dict):
                _finding(findings, f"{rpath}.vs.{ref}", "expected a reference object")
                continue
            mult = m.get("effective_cluster_cost_multiplier")
            if mult is not None and not _is_num(mult):
                _finding(findings, f"{rpath}.vs.{ref}.effective_cluster_cost_multiplier",
                         f"expected a finite number or null, got {mult!r}")


def _rows(holder, key):
    """The list under `key`. A section of another type has its finding from the check of that section."""
    rows = holder.get(key) if isinstance(holder, dict) else None
    return rows if isinstance(rows, list) else []


def _key(*parts):
    """`parts` as the key of a set or a dict. A part that is no text or number is an error of its own check, and cannot
    be a key as it is."""
    return tuple(part if isinstance(part, (str, int, float, type(None))) else repr(part) for part in parts)


def _cross_checks(findings, report):
    """Invariants that span report sections. They read a report that the checks above may have refused, so a section or
    a field of another type than expected is left out here."""
    rows = [r for key in ("attribution", "headroom", "timeline", "compile")
            for r in _rows(report, key) if isinstance(r, dict)]
    known = {src for src in _rows(report, "sources") if isinstance(src, str)}
    if known:
        for i, row in enumerate(rows):
            src = row.get("src")
            if isinstance(src, str) and src and src not in known:
                _finding(findings, f"$.rows[{i}].src",
                         f"src {src!r} is missing from $.sources")
    # build_report lists exactly the prov=modeled rows under evidence.inferences,
    # keyed by the row's `tool` (the tool:kind flavor on attribution and headroom
    # rows, the bare name on timeline and compile rows).
    modeled = {_key(r.get("tool"), r.get("label"))
               for r in rows if r.get("prov") == "modeled"}
    for i, inf in enumerate(_rows(report.get("evidence"), "inferences")):
        if not isinstance(inf, dict):
            continue
        key = _key(inf.get("tool"), inf.get("label"))
        if key not in modeled:
            _finding(findings, f"$.evidence.inferences[{i}]",
                     f"inference {key!r} is not a prov=modeled row in the report")
    # One receipt emitting the same (component, label, tool_kind, unit) twice is a
    # duplicated counter and --diff folds the two together. The same key from two
    # different files is two receipts agreeing (perf-stat repeat runs do this), so
    # the source is part of the key. Advisory only.
    seen = {}
    for i, row in enumerate(_rows(report, "attribution")):
        if not isinstance(row, dict):
            continue
        key = _key(row.get("component"), row.get("label"), row.get("tool_kind") or row.get("tool"),
                   row.get("src"))
        if key in seen and row.get("unit") == seen[key][1]:
            _finding(findings, f"$.attribution[{i}]",
                     f"duplicate attribution key {key!r} with the same unit "
                     f"(first at $.attribution[{seen[key][0]}])", WARNING)
        else:
            seen.setdefault(key, (i, row.get("unit")))


def has_errors(findings):
    return any(f["severity"] == ERROR for f in findings)


def summarize(findings):
    """`coreglass/xray-schema/v1`: the validator's own machine-readable verdict."""
    errors = sum(1 for f in findings if f["severity"] == ERROR)
    warnings = sum(1 for f in findings if f["severity"] == WARNING)
    return {"schema": SCHEMA, "ok": errors == 0,
            "counts": {"error": errors, "warning": warnings},
            "findings": list(findings)}


def text(findings):
    """Human-readable findings, one line each, then a verdict line."""
    counts = summarize(findings)["counts"]
    if not findings:
        return f"xray schema: ok — no findings ({SCHEMA})\n"
    lines = [f"{f['severity']}: {f['path']}: {f['message']}" for f in findings]
    lines.append(f"xray schema: {counts['error']} error(s), {counts['warning']} warning(s) ({SCHEMA})")
    return "\n".join(lines) + "\n"
