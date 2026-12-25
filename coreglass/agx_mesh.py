"""Offline checks for inference split across Apple GPUs (Workbook #321).

* ``shader_stats``: registers, scratch and spills of every AGX shader in a compiler log. Mesa's
  ``agx_compile_shader_nir`` prints one line per shader when ``AGX_MESA_DEBUG=shaderdb`` is set, in a
  Vulkan app (Honeykrisp) and in an offline kernel generator alike. No GPU is needed.
* ``comm_report``: how long exchanges between Macs take, for small (64 KiB or less) and large payloads.
  Reads the stderr of an AGX Mesh rank (``GGML_AGX_COMM_STATS=2``), or JSON for any other link.

The formats come from the Mesa and AGX Mesh sources (both MIT). No code is taken from either.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from .repeatability import _number
from .xray import _SHADER_NAME, parse_shaderdb_text

SHADER_SCHEMA = "coreglass/agx-shader-stats/v1"
COMM_SCHEMA = "coreglass/comm-latency/v1"
TRACE_SCHEMA = "coreglass/comm-trace/v1"
SMALL_BYTES = 64 * 1024
P99_MIN = 100  # below this, the 99th percentile is only the slowest exchange

# report key -> parser field. `gprs` and `uniforms` count 16-bit registers.
_FIELDS = {"gprs": "gprs", "uniforms": "uniforms", "threads": "threads", "scratch_bytes_per_thread": "scratch",
           "spills": "spills", "fills": "fills", "instructions": "instrs", "code_bytes": "code_size"}
_NEEDED = ("gprs", "scratch_bytes_per_thread", "spills", "fills")
_STAT_LINE = re.compile(r"\bshader:\s*\d+ instrs\b")

_PREFIX = "[ggml-agx comm direct] "
_BASE = re.compile(r"trace base rank=(\d+) mono_ns=\d+")
_ROW = re.compile(r"trace rank=(\d+) seq=(\d+) .*?\bxchg_start=(-?\d+\.\d) xchg_end=(-?\d+\.\d) .*\bbytes=(\d+)")
_SUMMARY = re.compile(r"rank=(\d+) exchanges=(\d+) ")


def shader_stats(path, expect=None):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    rows = parse_shaderdb_text(text, str(path))
    shaders, findings, taken = [], [], set()
    for row in rows:
        if row["isa"] != "agx":
            continue
        # a log can name each shader; a number tells apart those that share a name
        name, number = row["stage"], len(shaders) + 1
        if name in taken or not _SHADER_NAME.match(row["raw"]):
            while f"{name} {number}" in taken:
                number += 1
            name = f"{name} {number}"
        taken.add(name)
        shader = {"shader": name, "stage": row["stage"],
                  **{key: row["fields"].get(field) for key, field in _FIELDS.items()}}
        shaders.append(shader)
        missing = [key for key in _NEEDED if shader[key] is None]
        if missing:
            findings.append({"kind": "incomplete", "shader": shader["shader"],
                             "detail": f"{shader['shader']}: the line has no {', '.join(missing)}, so it cannot pass"})
        elif shader["spills"] or shader["fills"]:
            findings.append({"kind": "spill", "shader": shader["shader"],
                             "detail": f"{shader['shader']}: {shader['spills']} spills and {shader['fills']} fills, "
                                       f"{shader['scratch_bytes_per_thread']} B of scratch per thread, "
                                       f"{shader['gprs']} registers"})
    unread = sum(bool(_STAT_LINE.search(line)) for line in text.splitlines()) \
        - sum(bool(_STAT_LINE.search(row["raw"])) for row in rows)
    if unread:
        findings.append({"kind": "unread", "detail": f"{unread} shader lines have a prefix or a stage name that "
                                                     "could not be read"})
    if not shaders and not findings:
        raise ValueError(f"{path}: no AGX shader statistics; compile with AGX_MESA_DEBUG=shaderdb and keep stderr")
    if expect is not None and len(shaders) != expect:
        findings.append({"kind": "count", "detail": f"expected {expect} shaders, found {len(shaders)}; a shader that "
                                                    "the compiler refuses prints no statistics"})

    def of(key, pick):
        values = [s[key] for s in shaders if s[key] is not None]
        return pick(values) if values else None

    return {"schema": SHADER_SCHEMA, "prov": "measured", "shaders": shaders,
            "max_gprs": of("gprs", max), "min_threads": of("threads", min),
            "max_scratch_bytes_per_thread": of("scratch_bytes_per_thread", max),
            "spills": of("spills", sum), "fills": of("fills", sum), "findings": findings, "ok": not findings}


def describe_shaders(report):
    def show(value):
        return "not captured" if value is None else f"{value:,}"

    summary = (f"{len(report['shaders'])} AGX shaders: most registers {show(report['max_gprs'])} (16-bit), "
               f"fewest threads {show(report['min_threads'])}, "
               f"most scratch {show(report['max_scratch_bytes_per_thread'])} B per thread, "
               f"{show(report['spills'])} spills, {show(report['fills'])} fills")
    return "\n".join([summary, "  main program only: Mesa does not print the spills of a preamble",
                      *(f"  FINDING {f['kind']}: {f['detail']}" for f in report["findings"])])


def _mesh_log(text, path):
    """(rank, [(start_us, end_us, bytes)]) of one AGX Mesh rank. A partial trace is an error, not a smaller sample."""
    rank = expected = last = None
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.startswith(_PREFIX):
            continue
        data, where = line[len(_PREFIX):], f"{path}:{number}"
        if m := _BASE.fullmatch(data):
            if rank is not None:
                raise ValueError(f"{where}: a second trace starts here; use one file per rank and run")
            rank = int(m[1])
        elif data.startswith("trace "):
            m = _ROW.fullmatch(data)
            if not m or rank is None or expected is not None:
                raise ValueError(f"{where}: cut-off or misplaced trace row")
            if int(m[1]) != rank or (last is not None and int(m[2]) <= last):
                raise ValueError(f"{where}: mixed ranks, or a sequence number that repeats or goes back")
            last = int(m[2])
            rows.append((float(m[3]), float(m[4]), int(m[5])))
        elif (m := _SUMMARY.match(data)) and rank is not None:
            if int(m[1]) != rank or expected is not None:
                raise ValueError(f"{where}: summary of another rank or run")
            expected = int(m[2])
    if rank is None or expected is None:
        raise ValueError(f"{path}: no complete exchange trace; run the rank with GGML_AGX_COMM_STATS=2 and let it exit")
    if expected != len(rows):
        raise ValueError(f"{path}: {len(rows)} exchanges in the trace, {expected} reported; the trace is incomplete")
    return rank, rows


def _json_trace(doc, path):
    if not isinstance(doc, dict) or doc.get("schema") != TRACE_SCHEMA:
        raise ValueError(f"{path}: expected schema {TRACE_SCHEMA!r}")
    rank, exchanges = doc.get("rank"), doc.get("exchanges")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise ValueError(f"{path}: rank must be a whole number, 0 or more")
    if not isinstance(exchanges, list):
        raise ValueError(f"{path}: exchanges must be a list")  # noqa: TRY004 - the CLI reports ValueError as bad input
    rows = []
    for i, row in enumerate(exchanges):
        where = f"{path}: exchanges[{i}]"
        if not isinstance(row, dict):
            raise ValueError(f"{where}: expected an object")  # noqa: TRY004 - the CLI reports ValueError as bad input
        start, end = (_number(row.get(key), f"{where}.{key}") for key in ("start_us", "end_us"))
        size = row.get("bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"{where}.bytes: expected a whole number, 0 or more")
        rows.append((start, end, size))
    return rank, rows


def _busy_us(rows):
    """Time covered by at least one exchange: on several cables, exchanges can overlap."""
    total, reach = 0.0, -math.inf
    for start, end, _ in sorted(rows):
        total += max(0.0, end - max(start, reach))
        reach = max(reach, end)
    return total


def _bucket(rows):
    if not rows:
        return {"count": 0, "bytes": 0, "p50_us": None, "p99_us": None, "max_us": None, "payload_gb_s": None}
    times = sorted(end - start for start, end, _ in rows)
    size, busy = sum(r[2] for r in rows), _busy_us(rows)

    def at(percent):  # nearest rank: always a latency that was really seen
        return round(times[-(-percent * len(times) // 100) - 1], 3)

    return {"count": len(rows), "bytes": size, "p50_us": at(50),
            "p99_us": at(99) if len(rows) >= P99_MIN else None, "max_us": at(100),
            "payload_gb_s": size / busy / 1e3 if busy else None}


def comm_report(sources):
    """`sources` is a list of "LINK=FILE". The label is the caller's: a trace does not say what cable it ran on."""
    traces, seen = [], set()
    for source in sources:
        link, _, path = source.partition("=")
        if not link or not path:
            raise ValueError(f"{source!r}: expected LINK=FILE, for example tb4=rank0.log")
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        rank, rows = _json_trace(json.loads(text), path) if text.lstrip().startswith("{") else _mesh_log(text, path)
        if not rows:
            raise ValueError(f"{path}: the trace has no exchanges")
        if any(end < start for start, end, _ in rows):
            raise ValueError(f"{path}: an exchange ends before it starts")
        if (link, rank) in seen:
            raise ValueError(f"{path}: {link} rank {rank} is given twice; label repeat runs, for example {link}-run2")
        seen.add((link, rank))
        traces.append({"link": link, "rank": rank, "small": _bucket([r for r in rows if r[2] <= SMALL_BYTES]),
                       "large": _bucket([r for r in rows if r[2] > SMALL_BYTES])})
    return {"schema": COMM_SCHEMA, "prov": "measured", "small_max_bytes": SMALL_BYTES, "traces": traces}


def describe_comm(report):
    head = ("link", "rank", "payload", "exchanges", "p50 us", "p99 us", "max us", "GB/s")
    table = [head]
    for trace in report["traces"]:
        for key, label in (("small", "<=64 KiB"), ("large", ">64 KiB")):
            b = trace[key]
            numbers = ("-" if b[k] is None else f"{b[k]:.{digits}f}"
                       for k, digits in (("p50_us", 1), ("p99_us", 1), ("max_us", 1), ("payload_gb_s", 2)))
            table.append((trace["link"], str(trace["rank"]), label, str(b["count"]), *numbers))
    widths = [max(len(row[i]) for row in table) for i in range(len(head))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip() for row in table]
    note = (f"p99 needs {P99_MIN} or more exchanges. GB/s is payload over the time spent exchanging. "
            "Each rank is timed on its own host, so ranks are never added together.")
    return "\n".join([*lines, note])
