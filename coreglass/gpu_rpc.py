"""GPU telemetry as a callable block: JSON-RPC 2.0, one message per line (Workbook #319).

Rex, a terminal, popularized blocks that programs can call: a block lists its methods, and each method
has a schema for its arguments and its result. This is that idea for a Coreglass capture. It is an open
contract over stdin and stdout. It contains no Rex code, needs no Rex, and opens no port.

Every method only reads. A reading that the capture does not have is null with a note, never zero. Replies
leave out the host name, kernel and process names that a capture also holds.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from bisect import bisect_left, bisect_right
from pathlib import Path

CONTRACT = "coreglass/gpu-block/v1"
PARSE, INVALID_REQUEST, NO_METHOD, INVALID_PARAMS = -32700, -32600, -32601, -32602

UNITS = {"busy_pct": "%", "renderer_pct": "%", "tiler_pct": "%", "util_mem_pct": "%", "vram_used_gb": "GiB",
         "vram_alloc_gb": "GiB", "vram_total_gb": "GiB", "power_w": "W", "temp_c": "degC", "sm_mhz": "MHz",
         "jobs_s": "jobs/s"}


def _object(properties, required=None):
    return {"type": "object", "properties": properties, "additionalProperties": False,
            "required": list(properties) if required is None else required}


_NUMBER = {"type": ["number", "null"]}
_ID = {"type": "string", "description": "a gpu id from gpu.list"}
_READING = {"type": "object", "required": ["value", "unit", "prov"], "additionalProperties": False,
            "properties": {"value": _NUMBER, "unit": {"type": "string"}, "prov": {"type": ["string", "null"]},
                           "note": {"type": "string"}}}
_RANGE = {"type": "object", "required": ["n", "mean", "min", "max", "unit", "prov"], "additionalProperties": False,
          "properties": {"n": {"type": "integer"}, "mean": _NUMBER, "min": _NUMBER, "max": _NUMBER,
                         "unit": {"type": "string"}, "prov": {"type": ["string", "null"]},
                         "note": {"type": "string"}}}
METHODS = {
    "block.inspect": {
        "description": "The contract version and every method with its schemas.",
        "args_schema": _object({}),
        "output_schema": _object({"contract": {"type": "string"}, "read_only": {"type": "boolean"},
                                  "methods": {"type": "array", "items": _object({
                                      "name": {"type": "string"}, "description": {"type": "string"},
                                      "args_schema": {"type": "object"}, "output_schema": {"type": "object"}})}})},
    "gpu.list": {
        "description": "The GPUs in the capture and which readings each one has.",
        "args_schema": _object({}),
        "output_schema": _object({"gpus": {"type": "array", "items": _object({
            "id": {"type": "string"}, "driver": {"type": "string"}, "name": {"type": "string"},
            "readings": {"type": "array", "items": {"type": "string"}}})}})},
    "gpu.sample": {
        "description": "All readings of one GPU at time t in seconds, or the last ones.",
        "args_schema": _object({"gpu": _ID, "t": {"type": "number"}}, ["gpu"]),
        "output_schema": _object({"gpu": {"type": "string"}, "t": {"type": "number"},
                                  "readings": _object(dict.fromkeys(UNITS, _READING))})},
    "gpu.summary": {
        "description": "Count, mean, minimum and maximum of each reading from start to end, in seconds, both included.",
        "args_schema": _object({"gpu": _ID, "start": {"type": "number"}, "end": {"type": "number"}}, ["gpu"]),
        "output_schema": _object({"gpu": {"type": "string"}, "samples": {"type": "integer"},
                                  "readings": _object(dict.fromkeys(UNITS, _RANGE))})},
}


class RpcError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _finite(value):
    return isinstance(value, int) and not isinstance(value, bool) or isinstance(value, float) and math.isfinite(value)


def _reading(value):
    """A number a float can hold. Whole numbers pass _finite at any size, but statistics.fmean raises
    OverflowError on one past the float range — inside a request that kills the block — so a counter
    that big is not captured, the same way a non-finite one is."""
    return _finite(value) and (not isinstance(value, int) or abs(value) <= sys.float_info.max)


def _check_args(schema, params):
    if not isinstance(params, dict):
        raise RpcError(INVALID_PARAMS, "params must be an object with named arguments")
    if missing := [name for name in schema["required"] if name not in params]:
        raise RpcError(INVALID_PARAMS, f"missing argument: {', '.join(missing)}")
    if unknown := sorted(set(params) - set(schema["properties"])):
        raise RpcError(INVALID_PARAMS, f"unknown argument: {', '.join(unknown)}")
    for name, value in params.items():
        kind = schema["properties"][name]["type"]
        if not (isinstance(value, str) if kind == "string" else _finite(value)):
            raise RpcError(INVALID_PARAMS, f"{name}: expected a {kind}")


def _reject_constant(name):
    raise ValueError(f"{name} is not JSON")


def _gpus(sample):
    """id -> (driver, name, readings) for the GPUs of one sample."""
    out = {}
    for gpu, g in (sample.get("gpu") or {}).items():
        out[gpu] = g.get("driver") or "", g.get("name") or gpu, {k: g[k] for k in UNITS if _reading(g.get(k))}
    for engine, g in (sample.get("eng") or {}).items():
        if engine.startswith("gpu"):  # the driver's own busy counter; `ane` engines are not GPUs
            readings = {"jobs_s": g.get("jobs_s"), "busy_pct": 100 * g["busy"] if _reading(g.get("busy")) else None}
            out[f"engine:{engine}"] = "agx_stats", engine, {k: v for k, v in readings.items() if _reading(v)}
    return out


class GpuBlock:
    """The block over one capture.

    Two load costs dominated the old init on campaign captures (a 24 h farm run writes
    ~864k sample lines, tens of MB):

    * it built the whole `splitlines(keepends=True)` list of the text and ran `strip()`
      on every line before deciding anything. This init scans with `str.find` instead —
      no list of lines, and a line is only `strip()`ed when it actually starts with
      whitespace — and it skips the `json.loads` of every line that carries no `"cpu"`
      probe at all (meta, marks and token lines never do), measured 1.9x on the decode
      floor and 1.2x end to end at 300k lines;

    * it folded every gpu's `(times, readings)` timeline even though a session usually
      queries one or two gpus of the six the farm reports. The fold is now per gpu and
      on first use (`_of`/`_at` name `_gpu`), so opening a block and listing gpus pays
      none of it, and a session on one gpu folds exactly one timeline — measured 1.26x
      init at 6 gpus, and the fold it skips scales with the gpu count.

    `self.samples` stays fully decoded exactly as before, `_of`/`_at`/replies are
    byte-identical, and both measured claims reproduce with `tools/bench_gpu_rpc_load.py`.
    """

    _PROBE = '"cpu"'

    def __init__(self, capture):
        self.samples, self.gpus = [], {}
        self.series = {}     # gpu -> (times, readings, ordered), folded on first use of that gpu
        self._pending = {}   # gpu -> ([times], [readings]) feeding that fold
        text = Path(capture).read_text(encoding="utf-8")
        loads = json.loads
        pos, ln, sampled = 0, len(text), 0
        pending = self._pending
        while pos < ln:
            nl = text.find("\n", pos)
            end = ln if nl < 0 else nl
            if end > pos and text.find(self._PROBE, pos, end) > 0:
                try:
                    row = loads(text[pos:end])
                except ValueError as error:
                    if end == ln:
                        break  # a running capture is still writing its last line; a finished one parses
                    raise ValueError(f"{capture}:{pos}: not a JSON line ({error})") from error
                if isinstance(row, dict) and "cpu" in row and _finite(row.get("t")):
                    sampled += 1
                    gpus = _gpus(row)
                    self.samples.append((row["t"], {gpu: readings for gpu, (_, _, readings) in gpus.items()}))
                    for gpu, (driver, name, readings) in gpus.items():
                        known = self.gpus.setdefault(gpu, {"id": gpu, "driver": driver, "name": name, "readings": set()})
                        known["readings"] |= set(readings)
                        times, reads = pending.setdefault(gpu, ([], []))
                        times.append(row["t"])
                        reads.append(readings)
            pos = end + 1
        if not sampled:
            raise ValueError(f"{capture}: no samples; expected a capture from coreglass run or live")

    def _gpu(self, gpu):
        """(times, readings, ordered) for one gpu: the fold runs on the first query that
        names it, not at load. A capture is append-ordered by t; a file stitched out of
        order answers the same questions by scanning its rows, identical to the pre-index
        path."""
        s = self.series.get(gpu)
        if s is None:
            times, reads = self._pending[gpu]
            s = self.series[gpu] = (times, reads, all(b >= a for a, b in zip(times, times[1:])))
        return s

    def _of(self, gpu, start=-math.inf, end=math.inf):
        if gpu not in self.gpus:
            raise RpcError(INVALID_PARAMS, f"gpu: no {gpu!r} in this capture; gpu.list names the ones it has")
        times, reads, ordered = self._gpu(gpu)
        if ordered:
            lo, hi = bisect_left(times, start), bisect_right(times, end)
            if hi <= lo:
                raise RpcError(INVALID_PARAMS, f"{gpu} has no sample in that time range")
            return list(zip(times[lo:hi], reads[lo:hi]))
        rows = [(t, r) for t, r in zip(times, reads) if start <= t <= end]
        if not rows:
            raise RpcError(INVALID_PARAMS, f"{gpu} has no sample in that time range")
        return rows

    def _at(self, gpu, t):
        """gpu.sample's answer: the last (t, readings) at or before ``t``."""
        if gpu not in self.gpus:
            raise RpcError(INVALID_PARAMS, f"gpu: no {gpu!r} in this capture; gpu.list names the ones it has")
        times, reads, ordered = self._gpu(gpu)
        if ordered:
            i = bisect_right(times, t) - 1
            if i < 0:
                raise RpcError(INVALID_PARAMS, f"{gpu} has no sample in that time range")
            return times[i], reads[i]
        return self._of(gpu, end=t)[-1]  # file order names the last arrival, not the largest t

    def _call(self, method, args):
        if method == "block.inspect":
            return {"contract": CONTRACT, "read_only": True,
                    "methods": [{"name": name, **spec} for name, spec in METHODS.items()]}
        if method == "gpu.list":
            return {"gpus": [{**g, "readings": [k for k in UNITS if k in g["readings"]]} for g in self.gpus.values()]}
        gpu = args["gpu"]
        if method == "gpu.sample":
            t, readings = self._at(gpu, args.get("t", math.inf))
            return {"gpu": gpu, "t": t, "readings": {
                k: {"value": readings[k], "unit": unit, "prov": "measured"} if k in readings else
                {"value": None, "unit": unit, "prov": None, "note": "not captured"} for k, unit in UNITS.items()}}
        rows = self._of(gpu, args.get("start", -math.inf), args.get("end", math.inf))
        out = {}
        for key, unit in UNITS.items():
            values = [readings[key] for _, readings in rows if key in readings]
            out[key] = {"n": len(values), "mean": statistics.fmean(values), "min": min(values), "max": max(values),
                        "unit": unit, "prov": "measured"} if values else {
                "n": 0, "mean": None, "min": None, "max": None, "unit": unit, "prov": None, "note": "not captured"}
        return {"gpu": gpu, "samples": len(rows), "readings": out}

    def handle(self, request):
        """The response to one request object, or None for a notification."""
        rid = request.get("id") if isinstance(request, dict) else None
        if not (rid is None or isinstance(rid, str) or _finite(rid)):
            rid = request = None
        try:
            if not isinstance(request, dict) or request.get("jsonrpc") != "2.0" \
                    or not isinstance(request.get("method"), str) \
                    or not isinstance(request.get("params", {}), (dict, list)):
                raise RpcError(INVALID_REQUEST, "expected a JSON-RPC 2.0 request")
            if "id" not in request:
                return None  # nothing here has side effects, so a notification has nothing to do
            if request["method"] not in METHODS:
                raise RpcError(NO_METHOD, f"no method {request['method']!r}; block.inspect lists them")
            args = request.get("params", {})
            _check_args(METHODS[request["method"]]["args_schema"], args)
            return {"jsonrpc": "2.0", "id": rid, "result": self._call(request["method"], args)}
        except RpcError as error:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": error.code, "message": str(error)}}

    def handle_text(self, text):
        """The reply line for one line of input (a request or a batch), or None when no reply is due."""
        try:
            message = json.loads(text, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": PARSE, "message": "not valid JSON"}}
        else:
            if isinstance(message, list) and message:
                reply = [r for r in map(self.handle, message) if r is not None] or None
            else:
                reply = self.handle(message)
        return None if reply is None else json.dumps(reply, separators=(",", ":"), allow_nan=False)


def serve(capture, lines, write):
    block = GpuBlock(capture)
    for line in lines:
        if line.strip() and (reply := block.handle_text(line)) is not None:
            write(reply + "\n")
