"""Weight-perturbation sharpness probe (`coreglass sharpness`, Workbook #304). Diagnostic only.

Adds Gaussian noise of sigma 1e-5 to every weight, then subtracts the same noise, for 10 random directions,
and reports the mean forward KL ``D(original || perturbed)`` of the next-token distributions. Using both signs
cancels the odd-order terms.

The number has no pass mark. In the work it comes from, lower sharpness went with better results on one task
and worse results on another, for the same model.

Clean-room: written from the published definition. Needs mlx-lm to run a model.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

SCHEMA = "coreglass/sharpness/v1"
SIGMA = 1e-5
DIRECTIONS = 10
MAX_TOKENS = 512
CAVEAT = ("diagnostic only: lower is not better or worse. In published tests it helped one task and hurt another "
          "on the same model. Compare it only between runs with the same texts and sigma")


def probe(kl_at, *, directions=DIRECTIONS, sigma=SIGMA):
    """`coreglass/sharpness/v1`. ``kl_at(i, scale)`` is the mean KL with ``scale`` times direction i added."""
    if type(directions) is not int or directions < 2:
        # stderr is a stdev over the directions, which needs at least two
        # points; directions=1 died inside statistics.stdev, and a
        # non-integer died inside range().
        raise ValueError(f"directions must be an integer >= 2, got {directions!r}")
    pairs = [[kl_at(i, sigma), kl_at(i, -sigma)] for i in range(directions)]
    means = [statistics.fmean(pair) for pair in pairs]
    if not all(map(math.isfinite, means)):
        raise ValueError("the model gave a KL that is not finite")
    if not any(means):
        raise ValueError("the perturbation did not change the output, so sharpness was not measured")
    return {"schema": SCHEMA, "diagnostic_only": True, "caveat": CAVEAT, "sigma": sigma, "directions": directions,
            "sharpness": statistics.fmean(means), "stderr": statistics.stdev(means) / math.sqrt(directions),
            "pairs": pairs}


def mlx_kl(model, token_lists, *, directions, seed):
    """``kl_at`` for an MLX model, averaged over every position of ``token_lists``."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    original = tree_flatten(model.parameters())
    if not all(mx.issubdtype(a.dtype, mx.floating) for _, a in original):
        raise ValueError("the weights are quantized; use the unquantized model")
    # A nudge of 1e-5 rounds away in bf16 for almost every weight, so the whole probe runs in float32.
    base = [(name, a.astype(mx.float32)) for name, a in original]
    keys = mx.random.split(mx.random.key(seed), directions)

    def log_probs(weights, ids):
        model.update(tree_unflatten(weights))
        logits = model(mx.array([ids]))
        if logits.dtype != mx.float32:
            raise ValueError(f"the model computes in {logits.dtype}, too coarse for this probe")
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def kl_at(i, scale):
        noise = mx.random.split(keys[i], len(base))
        moved = [(name, a + scale * mx.random.normal(a.shape, key=k)) for (name, a), k in zip(base, noise, strict=True)]
        mx.eval([a for _, a in moved])
        total = 0.0
        try:
            for ids in token_lists:
                ref = log_probs(base, ids)
                mx.eval(ref)
                d = log_probs(moved, ids) - ref
                # Equals sum(p * -d), but every term is positive, so float32 rounding cannot swamp a tiny KL.
                total += mx.sum(mx.exp(ref) * (mx.expm1(d) - d)).item()
        finally:
            model.update(tree_unflatten(original))
        return total / sum(map(len, token_lists))

    return kl_at


def inspect(model_dir, texts_path):
    if not Path(model_dir).is_dir():
        raise ValueError(f"{model_dir}: expected a local model directory")
    texts = [line for line in Path(texts_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        raise ValueError(f"{texts_path}: expected one text per line")
    try:
        from mlx_lm import load
    except ImportError as exc:
        raise ValueError(f"sharpness runs the model with mlx-lm, which this Python cannot import: {exc}") from exc
    model, tokenizer = load(str(model_dir))
    encoded = [tokenizer.encode(text) for text in texts]
    token_lists = [ids[:MAX_TOKENS] for ids in encoded if ids]
    if not token_lists:
        # kl_at normalizes by the total token count; with none that is 0/0.
        raise ValueError(f"{texts_path}: every line encoded to zero tokens")
    report = probe(mlx_kl(model, token_lists, directions=DIRECTIONS, seed=0))
    return {**report, "model": str(model_dir), "texts": len(token_lists), "tokens": sum(map(len, token_lists)),
            "texts_cut": sum(len(ids) > MAX_TOKENS for ids in encoded)}


def describe(report):
    lines = [(f"sharpness {report['sharpness']:.4g} +/- {report['stderr']:.2g} nats per token (mean forward KL, "
              f"sigma {report['sigma']:g}, {report['directions']} directions, both signs)")]
    if "model" in report:
        lines.append(f"{report['model']}: {report['texts']} texts, {report['tokens']} tokens, "
                     f"{report['texts_cut']} texts cut to {MAX_TOKENS} tokens")
    return "\n".join([*lines, report["caveat"]])
