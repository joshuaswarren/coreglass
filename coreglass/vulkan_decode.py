"""Compare Vulkan decode and 32K prefill using saved traces and measured totals."""

import json
import math
from collections import Counter

_DISPATCH = {"vkCmdDispatch", "vkCmdDispatchIndirect", "vkCmdDispatchBase", "vkCmdDispatchBaseKHR"}
_BARRIER = {"vkCmdPipelineBarrier", "vkCmdPipelineBarrier2", "vkCmdPipelineBarrier2KHR"}
_SUBMIT2 = {"vkQueueSubmit2", "vkQueueSubmit2KHR"}
_SUBMIT = _SUBMIT2 | {"vkQueueSubmit"}
_NOT_CAUSAL = "Dispatch and barrier counts are submitted Vulkan commands, not timings or proof of the bottleneck."
_PREFILL_TOKENS = 32768
_PREFILL_NOTE = "Remaining wall time is not covered by the supplied GPU-busy intervals; it is not necessarily host time."


def _object(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")  # noqa: TRY004 (receipt validation)
    return value


def _label(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value.strip()


def _int(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _positive(value, field):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a positive finite number")
    return value


def _finite_quotient(numerator, denominator, field, scale=1.0):
    try:
        value = numerator / denominator * scale
    except OverflowError as exc:
        raise ValueError(f"{field} must be finite") from exc
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def _array(obj, data, count):
    size = _int(obj.get(count), count)
    values = obj.get(data)
    if values is None and not size:
        return []
    if not isinstance(values, list) or len(values) != size:
        raise ValueError(f"{data} must contain {size} entries")
    return values


def _handle(value):
    if isinstance(value, str) and value.startswith("0x"):
        value = int(value, 16)
    return _int(value, "commandBuffer", 1)


def _submitted_buffers(name, call, index):
    if call.get("return") != "VK_SUCCESS":
        raise ValueError(f"submit block {index} did not succeed")
    args = _object(call.get("args"), name)
    for submit in _array(args, "pSubmits", "submitCount"):
        submit = _object(submit, "submit info")
        if name in _SUBMIT2:
            for info in _array(submit, "pCommandBufferInfos", "commandBufferInfoCount"):
                yield _object(info, "command buffer info").get("commandBuffer")
        else:
            yield from _array(submit, "pCommandBuffers", "commandBufferCount")


def _completed(ready, raw_handle):
    handle = _handle(raw_handle)
    if handle not in ready:
        raise ValueError(f"no completed recording for command buffer {handle}")
    return ready[handle]


def _record_command(name, args, counts, ready):
    if name in _DISPATCH:
        counts["dispatches"] += 1
    elif name in _BARRIER:
        counts["barriers"] += 1
    elif name == "vkCmdExecuteCommands":
        for handle in _array(args, "pCommandBuffers", "commandBufferCount"):
            counts.update(_completed(ready, handle))
    else:
        # shortcut: flag unfamiliar execution forms, add support when a decode trace uses one.
        counts["unsupported"] += 1


def _recording(name, call, args, recording, ready):
    handle = _handle(args.get("commandBuffer"))
    if name == "vkBeginCommandBuffer":
        ready.pop(handle, None)
        recording.pop(handle, None)
        if call.get("return") == "VK_SUCCESS":
            recording[handle] = Counter()
    elif handle not in recording:
        raise ValueError(f"no begin for command buffer {handle}")
    elif name == "vkEndCommandBuffer":
        counts = recording.pop(handle)
        if call.get("return") == "VK_SUCCESS":
            ready[handle] = counts
    else:
        _record_command(name, args, recording[handle], ready)


def _trace_calls(lines, last):
    previous = -1
    for line in lines:
        row = _object(json.loads(line), "GFXReconstruct JSONL row")
        if "function" not in row:
            continue
        index = _int(row.get("index"), "block index")
        if index <= previous:
            raise ValueError("Vulkan function blocks must be in strictly increasing index order")
        if index > last:
            break
        previous = index
        yield index, _object(row["function"], "function")
        if index == last:
            break


def _trace_counts(lines, first, last):
    recording, ready, total = {}, {}, Counter()
    endpoints = {first, last}
    for index, call in _trace_calls(lines, last):
        name = _label(call.get("name"), "Vulkan function name")
        if name in _SUBMIT and index >= first:
            for handle in _submitted_buffers(name, call, index):
                total.update(_completed(ready, handle))
            endpoints.discard(index)
        elif name in ("vkBeginCommandBuffer", "vkEndCommandBuffer") or name.startswith(
            ("vkCmdDispatch", "vkCmdPipelineBarrier", "vkCmdExecuteCommands", "vkCmdExecuteGeneratedCommands")
        ):
            _recording(name, call, _object(call.get("args"), name), recording, ready)
    if endpoints:
        raise ValueError(f"missing successful submit block {min(endpoints)}")
    if total["unsupported"]:
        raise ValueError("submit window contains an unsupported Vulkan dispatch or command execution form")
    return total["dispatches"], total["barriers"]


def _read_trace(trace, root):
    path = root / _label(trace.get("file"), "trace.file")
    blocks = trace.get("submit_blocks")
    if not isinstance(blocks, list) or len(blocks) != 2:
        raise ValueError("trace.submit_blocks must be [first, last] (inclusive GFXReconstruct block indices)")
    first = _int(blocks[0], "first submit block")
    last = _int(blocks[1], "last submit block", first)
    with path.open(encoding="utf-8") as lines:
        return _trace_counts(lines, first, last)


def _bandwidth(raw, seconds):
    if raw is None:
        return None, None
    counters = _object(raw, "bandwidth")
    peak = _positive(counters.get("peak_gbps"), "peak_gbps")
    gbps = _finite_quotient(_int(counters.get("dram_bytes"), "dram_bytes"), seconds, "dram_gbps", 1e-9)
    return gbps, _finite_quotient(gbps, peak, "bandwidth_efficiency_pct", 100)


def _window_metrics(window, root, tokens, seconds):
    trace = window.get("trace")
    dispatches, barriers = (None, None) if trace is None else _read_trace(_object(trace, "trace"), root)
    gbps, efficiency = _bandwidth(window.get("bandwidth"), seconds)
    return {
        "dispatches": dispatches, "barriers": barriers,
        "dispatches_per_token": None if dispatches is None else _finite_quotient(
            dispatches, tokens, "dispatches_per_token"),
        "barriers_per_token": None if barriers is None else _finite_quotient(
            barriers, tokens, "barriers_per_token"),
        "dram_gbps": gbps, "bandwidth_efficiency_pct": efficiency,
        "trace": trace, "bandwidth": window.get("bandwidth"),
    }


def _prefill_profile(raw, root):
    window = _object(raw, "prefill")
    tokens = _int(window.get("tokens"), "prefill.tokens")
    if tokens != _PREFILL_TOKENS:
        raise ValueError(f"prefill.tokens must be exactly {_PREFILL_TOKENS}")
    seconds = _positive(window.get("seconds"), "prefill.seconds")
    busy = window.get("gpu_busy_seconds")
    if busy is not None and (type(busy) not in (int, float) or not 0 <= busy <= seconds):
        raise ValueError("prefill.gpu_busy_seconds must be between zero and prefill.seconds")
    try:
        metrics = _window_metrics(window, root, tokens, seconds)
    except (ValueError, OSError, OverflowError) as exc:
        raise ValueError(f"prefill: {exc}") from exc
    return {
        "tokens": tokens, "seconds": seconds,
        "tok_s": _finite_quotient(tokens, seconds, "prefill.tok_s"),
        "gpu_busy_seconds": busy, "gpu_busy_pct": None if busy is None else _finite_quotient(
            busy, seconds, "prefill.gpu_busy_pct", 100),
        **metrics,
    }


def _profile(run, root):
    run = _object(run, "run")
    engine = _label(run.get("engine"), "engine")
    try:
        tokens = _int(run.get("decode_tokens"), "decode_tokens", 1)
        seconds = _positive(run.get("decode_seconds"), "decode_seconds")
        row = {
            "engine": engine, "prov": "modeled", "decode_tokens": tokens, "decode_seconds": seconds,
            "decode_tok_s": _finite_quotient(tokens, seconds, "decode_tok_s"),
            "decode_ms_per_token": _finite_quotient(seconds, tokens, "decode_ms_per_token", 1000),
            **_window_metrics(run, root, tokens, seconds),
        }
        if run.get("prefill") is not None:
            row["prefill"] = _prefill_profile(run["prefill"], root)
        return row
    except (ValueError, OSError, OverflowError) as exc:
        raise ValueError(f"{engine}: {exc}") from exc


def _prefill_gaps(prefill, baseline):
    prefill["speedup_vs_baseline"] = None if baseline is None else _finite_quotient(
        baseline["seconds"], prefill["seconds"], "prefill.speedup_vs_baseline")
    prefill["gpu_busy_gap_ms_vs_baseline"] = prefill["remaining_gap_ms_vs_baseline"] = None
    busy = prefill["gpu_busy_seconds"]
    base_busy = None if baseline is None else baseline["gpu_busy_seconds"]
    if busy is not None and base_busy is not None:
        busy_gap = busy - base_busy
        prefill["gpu_busy_gap_ms_vs_baseline"] = busy_gap * 1000
        prefill["remaining_gap_ms_vs_baseline"] = (prefill["seconds"] - baseline["seconds"] - busy_gap) * 1000


def compare(path):
    manifest = _object(json.loads(path.read_text(encoding="utf-8")), "manifest")
    workload = _label(manifest.get("workload"), "workload")
    runs = manifest.get("runs")
    if not isinstance(runs, list) or len(runs) < 2:
        raise ValueError("runs must contain a baseline and at least one comparison")
    rows = [_profile(run, path.parent) for run in runs]
    if len({row["engine"] for row in rows}) != len(rows):
        raise ValueError("engine labels must be unique")
    baseline = rows[0]
    for row in rows:
        row["speedup_vs_baseline"] = _finite_quotient(
            row["decode_tok_s"], baseline["decode_tok_s"], "speedup_vs_baseline")
    note = _NOT_CAUSAL
    if any("prefill" in row for row in rows):
        for row in rows:
            prefill = row.setdefault("prefill", None)
            if prefill is not None:
                _prefill_gaps(prefill, baseline.get("prefill"))
        note += " " + _PREFILL_NOTE
    return {"schema": "coreglass/vulkan-decode/v1", "workload": workload, "baseline": baseline["engine"],
            "runs": rows, "note": note}


def _table(rows, fields):
    yield " | ".join(["Engine", *fields.values()])
    for engine, row in rows:
        values = (row.get(key) for key in fields)
        cells = ("not captured" if value is None else f"{value:.2f}" for value in values)
        yield " | ".join([engine, *cells])


def describe(report):
    rows = report["runs"]
    decode_fields = {"decode_tok_s": "tok/s", "speedup_vs_baseline": "speedup (×)",
                     "dispatches_per_token": "dispatches/token", "barriers_per_token": "barriers/token",
                     "dram_gbps": "DRAM GB/s", "bandwidth_efficiency_pct": "BW efficiency (%)"}
    lines = [f"Vulkan decode: {report['workload']} (baseline: {report['baseline']})",
             *_table(((row["engine"], row) for row in rows), decode_fields)]
    if any(row.get("prefill") is not None for row in rows):
        prefill_fields = {"seconds": "seconds", "tok_s": "tok/s", "speedup_vs_baseline": "speedup (×)",
                          "dispatches": "dispatches", "barriers": "barriers", "dram_gbps": "DRAM GB/s",
                          "bandwidth_efficiency_pct": "BW efficiency (%)", "gpu_busy_pct": "GPU busy (%)",
                          "gpu_busy_gap_ms_vs_baseline": "GPU busy Δ (ms)",
                          "remaining_gap_ms_vs_baseline": "remaining wall Δ (ms)"}
        lines.extend(["", "Vulkan 32K prefill",
                      *_table(((row["engine"], row.get("prefill") or {}) for row in rows), prefill_fields)])
    return "\n".join([*lines, report["note"]])
