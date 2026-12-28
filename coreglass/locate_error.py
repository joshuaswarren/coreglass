"""Find the first divergent checkpoint in two ordered JSON activation traces."""

import math
import statistics

SCHEMA = "coreglass/locate-error/v1"


def _trace(data, side):
    if isinstance(data, dict):
        data = data.get("layers")
    if not isinstance(data, list) or not data:
        raise ValueError(f"{side}: expected a nonempty array of checkpoints")
    return data


def _layer(trace, i):
    item = trace[i]
    if not isinstance(item, dict):
        return str(i), item
    name = item.get("name", str(i))
    if not isinstance(name, str) or not name.strip() or "values" not in item:
        raise ValueError(f"checkpoint {i} needs values and a nonempty name if supplied")
    return name, item["values"]


def _bisect_first(size, difference):
    """Bisect on 'any difference in the left half?', not on the midpoint value.

    Probe that half backwards. A hit at i discards i and everything to its right,
    including every probe just made. No element needs a second comparison, even
    if the traces converge again. The worst case for raw inputs is linear.
    """
    lo, hi, first = 0, size, None
    while lo < hi:
        mid = (lo + hi) // 2
        for i in range(mid, lo - 1, -1):
            witness = difference(i)
            if witness is not None:
                first, hi = (i, witness), i
                break
        else:
            lo = mid + 1
    return first


def _shape(value):
    shape = []
    while isinstance(value, list):
        shape.append(len(value))
        if not value:
            break
        value = value[0]
    return shape


def _tensor_difference(ref, cand, atol, rtol):
    if isinstance(ref, list) or isinstance(cand, list):
        if not isinstance(ref, list) or not isinstance(cand, list) or len(ref) != len(cand):
            return {"reason": "shape_mismatch", "tensor_index": [],
                    "evidence": {"reference_shape": _shape(ref), "candidate_shape": _shape(cand)}}
        if not ref:
            raise ValueError("empty tensor at a checkpoint")
        first = _bisect_first(len(ref), lambda i: _tensor_difference(ref[i], cand[i], atol, rtol))
        if first is not None:
            index, witness = first
            witness["tensor_index"].insert(0, index)
            return witness
        return None
    if type(ref) not in (int, float) or type(cand) not in (int, float):
        raise ValueError("checkpoint values must be numbers or nested numeric arrays")
    if not math.isfinite(ref) or not math.isfinite(cand):
        return {"reason": "non_finite", "tensor_index": [],
                "reference_value": ref if math.isfinite(ref) else None,
                "candidate_value": cand if math.isfinite(cand) else None}
    delta = abs(ref - cand)
    limit = atol + rtol * abs(ref)
    if not math.isfinite(limit):
        raise ValueError("tolerance exceeds the numeric range")
    if delta > limit:
        return {"reason": "numerical_mismatch", "tensor_index": [], "reference_value": ref,
                "candidate_value": cand, "abs_diff": delta if math.isfinite(delta) else None, "tolerance": limit}
    return None


def _number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("KV calibration needs finite numbers")
    return x


def _losses(losses):
    if not isinstance(losses, dict) or not losses:
        raise ValueError("expected teacher-forced losses keyed by prompt ID")
    for prompt, loss in losses.items():
        if not isinstance(prompt, str) or not prompt.strip() or _number(loss) < 0:
            raise ValueError("expected a prompt ID and nonnegative loss")
    return losses


def _residual_pairs(a, b):
    if isinstance(a, list):
        if not a or not isinstance(b, list) or len(a) != len(b):
            raise ValueError("post-residual tensors must have matching nonempty shapes")
        for x, y in zip(a, b):
            yield from _residual_pairs(x, y)
    else:
        yield _number(a), _number(b)


def _directional_variance(direction):
    if not isinstance(direction, dict) or "query_dot_direction" not in direction:
        raise ValueError("expected a key error projection and query_dot_direction")
    d, errors = direction.get("head_dim"), direction.get("key_error_parallel")
    if type(d) is not int or d < 1 or not isinstance(errors, list) or len(errors) < 2:
        raise ValueError("need a positive head_dim and at least two parallel key errors")
    scale = _number(direction["query_dot_direction"]) / math.sqrt(d)
    return _number(statistics.pvariance(_number(scale * _number(e)) for e in errors))


def _rank_restorations(ref, cand, baseline):
    losses = _losses(baseline)
    if len(ref) != len(cand):
        raise ValueError("KV calibration needs the same checkpoints in both traces")
    ranked = []
    seen = set()
    for i, layer in enumerate(cand):
        name, a = _layer(ref, i)
        other, b = _layer(cand, i)
        if (not isinstance(layer, dict) or "name" not in layer or name != other
                or not isinstance(ref[i], dict) or "name" not in ref[i] or name in seen):
            raise ValueError("expected matching, unique named post-residual checkpoints")
        seen.add(name)
        restored = _losses(layer.get("restored_nll"))
        if restored.keys() != losses.keys():
            raise ValueError(f"{name}: restored prompt IDs differ from the baseline")
        gain = math.fsum(loss - restored[p] for p, loss in losses.items()) / len(losses)
        energy = error = 0.0
        for x, y in _residual_pairs(a, b):
            energy += x * x
            error += (x - y) ** 2
        if not _number(energy):
            raise ValueError(f"{name}: zero post-residual reference energy")
        row = {"layer": name, "gain": _number(gain), "post_residual_nmse": _number(error / energy)}
        if "direction" in layer:
            row["directional_logit_variance"] = _directional_variance(layer["direction"])
        ranked.append(row)
    ranked.sort(key=lambda row: -row["gain"])
    return {"prompts": len(losses), "layers": ranked}


def locate(reference, candidate, *, atol=1e-5, rtol=1e-5):
    """Return a JSON-safe first witness, with zero-based checkpoint and tensor indices."""
    for name, value in (("atol", atol), ("rtol", rtol)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    ref, cand = _trace(reference, "reference"), _trace(candidate, "candidate")

    def difference(i):
        name, a = _layer(ref, i)
        other, b = _layer(cand, i)
        if name != other:
            return {"layer": name, "reason": "layer_mismatch", "evidence": {"candidate_layer": other}}
        witness = _tensor_difference(a, b, atol, rtol)
        if witness is not None:
            witness["layer"] = name
        return witness

    shared = min(len(ref), len(cand))
    first = _bisect_first(shared, difference)
    result = {"schema": SCHEMA, "atol": atol, "rtol": rtol, "reference_checkpoints": len(ref),
              "candidate_checkpoints": len(cand), "first_index": None, "layer": None, "reason": None}
    if first is not None:
        index, witness = first
        result.update(first_index=index, **witness)
    elif len(ref) != len(cand):
        missing = "candidate" if len(ref) > shared else "reference"
        name, _ = _layer(ref if missing == "candidate" else cand, shared)
        result.update(first_index=shared, layer=name, reason="checkpoint_count_mismatch",
                      evidence={"missing_side": missing, "extra_checkpoints": abs(len(ref) - len(cand))})
    result["ok"] = result["first_index"] is None
    if isinstance(candidate, dict) and "quantized_nll" in candidate:
        result["kv_restoration"] = _rank_restorations(ref, cand, candidate["quantized_nll"])
    return result


def _witness(report):
    if report["ok"]:
        return f"{report['reference_checkpoints']} checkpoints agree within tolerance"
    location = "".join(f"[{i}]" for i in report.get("tensor_index", []))
    message = f"checkpoint {report['first_index']} {report['layer']}{location}: {report['reason']}"
    if "reference_value" in report:
        message += f" (reference {report['reference_value']}, candidate {report['candidate_value']})"
    if "tolerance" in report:
        message += f", absolute error {report['abs_diff']}, tolerance {report['tolerance']}"
    return message


def describe(report):
    message = _witness(report)
    if "kv_restoration" not in report:
        return message
    ranking = report["kv_restoration"]
    lines = [message, f"KV restoration over {ranking['prompts']} prompts (positive gain reduces loss):"]
    for row in ranking["layers"]:
        line = (f"{row['layer']}: gain {row['gain']:+.6g}, "
                f"post-residual NMSE {row['post_residual_nmse']:.6g}")
        if "directional_logit_variance" in row:
            line += f", directional logit variance {row['directional_logit_variance']:.6g}"
        lines.append(line)
    return "\n".join(lines)
