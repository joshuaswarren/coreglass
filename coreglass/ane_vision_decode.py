"""ane-vision-decode: gate the ANE-offloaded vision model decode step (G26).

A receipt records one vision decode step measured on the M1 8 GiB VM: the machine it ran on, the
step, the engine path that executed it, how many executions fell back to the CPU, and the latency.
The checker passes the receipt only when every gate holds, and names what fails otherwise:

* machine: an Apple M1 (not Pro, Max or Ultra), a VM, 8 GiB configured memory;
* step: a vision decode step;
* path: executed on the ANE, never the CPU;
* fallbacks: zero CPU fallbacks, no fallback event and no time spent on a CPU fallback;
* latency: the mean is strictly below the budget (200 ms by default, `--budget-ms` overrides), and
  every per-execution sample is too, when the receipt lists them;
* provenance: `measured`.

The fixture in `tests/fixtures/ane/vision-decode-m1-vm.json` is the known-good example;
`tools/ci/ane_vision_decode_receipt.py` verifies it in an empty network namespace in CI.
Standard library only; nothing here touches the network, a device or a host.
"""

from __future__ import annotations

import json
from pathlib import Path

from .bench_receipt import _keys, _text
from .repeatability import _number

SCHEMA = "coreglass/ane-vision-decode/v1"
REPORT_SCHEMA = "coreglass/ane-vision-decode-report/v1"
DEFAULT_BUDGET_MS = 200.0
GIB = 1024 ** 3
EXPECTED_MEMORY_BYTES = 8 * GIB

# Spellings of the ANE path a receipt may use. Anything else (cpu, gpu, hybrid) is not the ANE path.
ANE_PATHS = {"ane", "apple neural engine", "neural engine", "neural-engine", "apple-neural-engine"}
_NOT_M1 = ("pro", "max", "ultra")


def _normalise(value):
    return " ".join(value.strip().lower().replace("_", " ").replace("-", " ").split())


def _path_text(execution, step, where="execution"):
    """The engine path from `path`, `engine_path` or `backend`, in `execution` or on the step."""
    found = []
    for holder, at in ((execution, where), (step, "step")):
        for key in ("path", "engine_path", "backend"):
            if key in holder and holder[key] is not None:
                found.append(_text(holder[key], f"{at}.{key}"))
    if not found:
        return None
    distinct = {_normalise(v) for v in found}
    if len(distinct) > 1:
        raise ValueError(f"engine path disagrees between fields: {sorted(distinct)}")
    return found[0]


def _samples(latency):
    """Per-execution latencies, from the first list-valued key the receipt carries."""
    for key in ("samples_ms", "per_execution_ms", "executions_ms", "runs_ms"):
        if key in latency and latency[key] is not None:
            rows = latency[key]
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"latency.{key}: expected a non-empty list")
            return [_number(v, f"latency.{key}[{i}]") for i, v in enumerate(rows)], f"latency.{key}"
    return None, None


def check(doc, *, budget_ms=None):
    """Gate one `coreglass/ane-vision-decode/v1` receipt. Returns the report; raises ValueError
    for a malformed or self-contradicting receipt."""
    _keys(doc, "receipt", ("schema", "prov", "machine", "model", "step", "execution", "latency"),
          ("captured_at", "offline_ci", "notes", "host"))
    if doc["schema"] != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}")
    prov = _text(doc["prov"], "prov")
    findings = []

    # -- machine ---------------------------------------------------------------------------------
    machine = doc["machine"]
    _keys(machine, "machine", ("chip", "vm", "configured_memory_bytes"), ("mem_total_bytes", "logical_cpus"))
    chip = _text(machine["chip"], "machine.chip")
    vm = machine["vm"]
    if isinstance(vm, bool):
        has_vm = vm
    elif isinstance(vm, str):
        has_vm = bool(vm.strip())
    elif vm is None:
        has_vm = False
    else:
        raise ValueError("machine.vm: expected a string or a boolean")
    memory = machine["configured_memory_bytes"]
    if type(memory) is not int:
        raise ValueError("machine.configured_memory_bytes: expected a whole number of bytes")
    norm_chip = _normalise(chip)
    m1 = norm_chip in ("m1", "apple m1", "t8103", "apple t8103") or norm_chip.startswith(
        ("apple m1 (", "m1 (", "apple m1 ", "apple t8103"))
    if not m1 or any(word in norm_chip for word in _NOT_M1):
        findings.append({"kind": "not-m1", "detail": f"chip is {chip!r}: the receipt must be from an Apple M1"})
    if not has_vm:
        findings.append({"kind": "not-vm", "detail": "machine.vm is empty: the receipt must be from the M1 8 GiB VM"})
    if memory != EXPECTED_MEMORY_BYTES:
        findings.append({"kind": "memory-not-8gib", "detail": f"configured memory is {memory} bytes: expected "
                                                              f"{EXPECTED_MEMORY_BYTES} (8 GiB)"})

    # -- model and step --------------------------------------------------------------------------
    model = doc["model"]
    _keys(model, "model", ("name",), ("bundle", "partition", "revision"))
    model_name = _text(model["name"], "model.name")
    step = doc["step"]
    _keys(step, "step", ("name",), ("detail", "partition", "backend", "path", "engine_path"))
    step_name = _text(step["name"], "step.name")
    norm_step = _normalise(step_name)
    if "vision" not in norm_step or "decode" not in norm_step:
        findings.append({"kind": "not-vision-decode", "detail": f"step is {step_name!r}: the receipt must be of a "
                                                                "vision decode step"})

    # -- execution path and fallbacks ------------------------------------------------------------
    execution = doc["execution"]
    _keys(execution, "execution", ("cpu_fallbacks",),
          ("path", "engine_path", "backend", "executions", "fallback_events", "cpu_fallback_ms", "driver"))
    path = _path_text(execution, step)
    norm_path = _normalise(path) if path is not None else ""
    on_ane = norm_path in {_normalise(name) for name in ANE_PATHS}
    if not on_ane:
        findings.append({"kind": "not-ane-path",
                         "detail": f"engine path is {path!r}: the step must run on the ANE path, not {path!r}"})
    fallbacks = execution["cpu_fallbacks"]
    if type(fallbacks) is not int or fallbacks < 0:
        raise ValueError("execution.cpu_fallbacks: expected a non-negative whole number")
    events = execution.get("fallback_events")
    if events is not None:
        if not isinstance(events, list):
            raise ValueError("execution.fallback_events: expected a list")
        if len(events) != fallbacks:
            raise ValueError(f"execution.fallback_events lists {len(events)} events but cpu_fallbacks is {fallbacks}")
    fallback_ms = 0.0
    if execution.get("cpu_fallback_ms") is not None:
        fallback_ms = _number(execution["cpu_fallback_ms"], "execution.cpu_fallback_ms")
        if fallback_ms < 0:
            raise ValueError("execution.cpu_fallback_ms: expected zero or more")
    if fallbacks:
        findings.append({"kind": "cpu-fallback",
                         "detail": f"{fallbacks} of the step's executions fell back to the CPU: the goal requires zero"})
    if fallback_ms > 0:
        findings.append({"kind": "cpu-fallback",
                         "detail": f"{fallback_ms:g} ms ran on a CPU fallback: the goal requires zero"})

    # -- latency ---------------------------------------------------------------------------------
    latency = doc["latency"]
    _keys(latency, "latency", ("mean_ms",),
          ("budget_ms", "p50_ms", "p95_ms", "min_ms", "max_ms", "samples_ms", "per_execution_ms",
           "executions_ms", "runs_ms", "unit", "method"))
    if latency.get("unit") not in (None, "ms"):
        raise ValueError(f"latency.unit: expected 'ms', got {latency['unit']!r}")
    mean_ms = _number(latency["mean_ms"], "latency.mean_ms")
    if mean_ms <= 0:
        raise ValueError("latency.mean_ms: expected more than 0")
    samples, sample_key = _samples(latency)
    executions = execution.get("executions")
    if executions is not None:
        if type(executions) is not int or executions <= 0:
            raise ValueError("execution.executions: expected a positive whole number")
        if samples is not None and len(samples) != executions:
            raise ValueError(f"execution.executions is {executions} but {sample_key} lists {len(samples)} samples")
    if samples is not None:
        if any(v <= 0 for v in samples):
            raise ValueError(f"{sample_key}: every latency must be more than 0 ms")
        listed_mean = sum(samples) / len(samples)
        if abs(listed_mean - mean_ms) > max(0.05, 0.005 * mean_ms):
            raise ValueError(f"latency.mean_ms is {mean_ms:g} but {sample_key} averages {listed_mean:.3f}")
    for key in ("p50_ms", "p95_ms", "min_ms", "max_ms"):
        if latency.get(key) is not None:
            value = _number(latency[key], f"latency.{key}")
            if value <= 0:
                raise ValueError(f"latency.{key}: expected more than 0")
    budget = DEFAULT_BUDGET_MS if latency.get("budget_ms") is None else _number(latency["budget_ms"], "latency.budget_ms")
    if budget_ms is not None:
        budget = _number(budget_ms, "--budget-ms")
    if budget <= 0:
        raise ValueError("budget must be more than 0 ms")
    under = mean_ms < budget
    if not under:
        findings.append({"kind": "latency-over-budget",
                         "detail": f"mean latency {mean_ms:g} ms is not strictly below the {budget:g} ms budget"})
    slow = [v for v in (samples or []) if v >= budget]
    if slow:
        findings.append({"kind": "execution-over-budget",
                         "detail": f"{len(slow)} execution(s) reached {max(slow):g} ms, at or above the {budget:g} ms budget"})

    if prov != "measured":
        findings.append({"kind": "not-measured", "detail": f"prov is {prov!r}: the receipt must be a measured one"})

    checks = {
        "measured": prov == "measured",
        "m1": not any(f["kind"] == "not-m1" for f in findings),
        "vm": has_vm,
        "memory_8gib": memory == EXPECTED_MEMORY_BYTES,
        "vision_decode": not any(f["kind"] == "not-vision-decode" for f in findings),
        "ane_path": on_ane,
        "zero_cpu_fallback": fallbacks == 0 and fallback_ms == 0,
        "latency_under_budget": under and not slow,
    }
    max_sample = max(samples) if samples else None
    return {
        "schema": REPORT_SCHEMA, "prov": prov, "chip": chip,
        "vm": ("VM" if vm else None) if isinstance(vm, bool) else vm,
        "configured_memory_bytes": memory,
        "model": model_name, "step": step_name, "path": path, "executions": executions,
        "cpu_fallbacks": fallbacks, "cpu_fallback_ms": fallback_ms,
        "mean_ms": mean_ms, "max_sample_ms": max_sample,
        "budget_ms": budget, "headroom_ms": budget - mean_ms,
        "headroom_pct": 100.0 * (budget - mean_ms) / budget,
        "checks": checks, "findings": findings, "ok": not findings,
    }


def inspect(path, *, budget_ms=None):
    return check(json.loads(Path(path).read_text(encoding="utf-8")), budget_ms=budget_ms)


def describe(report):
    mem = report["configured_memory_bytes"] / GIB
    vm = report["vm"] if isinstance(report["vm"], str) else "VM"
    lines = [
        f"ANE vision decode on {report['chip']} ({vm}, {mem:g} GiB): {report['model']} / {report['step']}",
        (f"  path {report['path']}: mean {report['mean_ms']:.2f} ms over {report['executions'] or 'unknown'} executions, "
         f"budget {report['budget_ms']:g} ms, headroom {report['headroom_ms']:.2f} ms ({report['headroom_pct']:.1f}%), "
         f"{report['cpu_fallbacks']} CPU fallbacks"),
    ]
    for key, passed in report["checks"].items():
        lines.append(f"  {'PASS' if passed else 'FAIL'} {key}")
    lines += [f"  FINDING {f['kind']}: {f['detail']}" for f in report["findings"]]
    return "\n".join(lines)
