"""Model stats of GLM-5 to GLM-5.4 from their config.json, without a weight file.

Both config types (``glm_moe_dsa`` and ``glm_loop``) describe the same decoder: latent attention (MLA)
with a sparse-attention indexer (DSA) and routed experts. The tensor shapes follow from the config, and
the totals equal the published ones to the byte (tests/test_config_stats.py).

GLM-5.4 (``glm_loop``) is a Loop Transformer. It stores 78 layers and runs 28 of them twice:

    prelude 0-25, loop 26-53 (loop_cycles times), coda 54-77: 106 layer passes for each token

So three numbers that are the same in other models differ here:

* stored weights: each looped layer counts once
* weights read for a token: a looped layer counts once for each cycle
* KV cache: the first cycle keeps every token. A later cycle reads the first cycle's cache at the
  positions its indexer picked, and keeps only its own last ``loop_swa_window`` tokens.

Sources: the Transformers implementation (huggingface/transformers#52355) and the vLLM notes of
2026-12-23 on GLM-5.4.
"""

import math

SCHEMA = "coreglass/model-stats/v1"
LOOPED = "glm_loop"
SUPPORTED = (LOOPED, "glm_moe_dsa")
KV_WIDTH = 2  # bytes of one cached number
# Layers and loop cycles are walked one by one, and the config can come from the hub: it must not walk for minutes.
LAYERS_MOST, CYCLES_MOST = 4096, 64


def _need(cfg, key, minimum=1, most=None):
    value = cfg.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= (most or value):
        span = f"from {minimum} to {most}" if most else f"of {minimum} or more"
        raise ValueError(f"config.json: {key} must be a whole number {span}, got {value!r}")
    return value


def _packing(quant):
    """bytes(rows, cols) of one quantized matrix, from the config's own quantization block."""
    if not quant:
        return None
    method, block = quant.get("quant_method"), quant.get("weight_block_size")
    # one scale for each block: UE8M0 takes one byte, the FP32 scale of plain FP8 takes four
    width = {"mxfp8": 1, "fp8": 4}.get(method) if isinstance(method, str) else None
    if width is None or not (isinstance(block, list) and len(block) == 2 and all(isinstance(b, int) and b > 0 for b in block)):
        raise ValueError(f"config.json: no weight size known for quant_method {method!r} with blocks {block!r}")
    return lambda rows, cols: rows * cols + width * math.ceil(rows / block[0]) * math.ceil(cols / block[1])


def _regions(cfg, layers, looped):
    if not looped:
        return {"prelude": layers, "layers": 0, "cycles": 1, "coda": 0, "window": None}
    loop = {"prelude": _need(cfg, "loop_prelude_layers", 0), "layers": _need(cfg, "loop_layers"),
            "cycles": _need(cfg, "loop_cycles", most=CYCLES_MOST), "coda": _need(cfg, "loop_coda_layers", 0),
            "window": _need(cfg, "loop_swa_window")}
    if loop["prelude"] + loop["layers"] + loop["coda"] != layers:
        raise ValueError(f"config.json: prelude, loop and coda layers do not add up to num_hidden_layers {layers}")
    return loop


def _vision(cfg):
    """Elements of the GLM-5.4 vision tower and its merger. They are never quantized."""
    h, mlp, out = (_need(cfg, k) for k in ("hidden_size", "intermediate_size", "out_hidden_size"))
    patch = _need(cfg, "temporal_patch_size") * _need(cfg, "patch_size") ** 2 * _need(cfg, "in_channels") * h + h
    attention = 4 * h * h + 4 * h + 2 * (h // _need(cfg, "num_heads"))  # qkv and proj with bias, q_norm, k_norm
    block = attention + 3 * h * mlp + 2 * mlp + h + 2 * h
    merger = out * out + 2 * out + 3 * out * _need(cfg, "projection_intermediate_size")
    downsample = h * out * _need(cfg, "spatial_merge_size") ** 2 + out
    return patch + _need(cfg, "depth") * block + h + downsample + merger


def stats(config, source, name=None):
    """`coreglass/model-stats/v1` of a config.json document. Raises ValueError for anything it cannot size."""
    if not isinstance(config, dict) or config.get("model_type") not in SUPPORTED:
        kind = config.get("model_type") if isinstance(config, dict) else None
        raise ValueError(f"{source}: the tensor shapes of model_type {kind!r} are not known from its config; "
                         "give the weight files")
    looped = config["model_type"] == LOOPED
    cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    layers, h, vocab = _need(cfg, "num_hidden_layers", most=LAYERS_MOST), _need(cfg, "hidden_size"), _need(cfg, "vocab_size")
    heads, q_rank, kv_rank = (_need(cfg, k) for k in ("num_attention_heads", "q_lora_rank", "kv_lora_rank"))
    qk, nope, rope, v = (_need(cfg, k) for k in ("qk_head_dim", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"))
    index_heads, index_dim, topk = (_need(cfg, k) for k in ("index_n_heads", "index_head_dim", "index_topk"))
    experts, used, moe = (_need(cfg, k) for k in ("n_routed_experts", "num_experts_per_tok", "moe_intermediate_size"))
    mlp, shared = _need(cfg, "intermediate_size"), _need(cfg, "n_shared_experts", 0)
    dense = _need(cfg, "first_k_dense_replace", 0)
    mtp = 0 if cfg.get("num_nextn_predict_layers") is None else _need(cfg, "num_nextn_predict_layers", 0, LAYERS_MOST)
    most = None if cfg.get("max_position_embeddings") is None else _need(cfg, "max_position_embeddings")
    if used > experts:
        raise ValueError(f"config.json: num_experts_per_tok {used} is more than the {experts} n_routed_experts")
    loop = _regions(cfg, layers, looped)
    indexers = cfg.get("indexer_types") or ["full"] * layers  # GLM-5 and 5.1: every layer has its own
    if not isinstance(indexers, list) or len(indexers) != layers or any(i not in ("full", "shared") for i in indexers):
        raise ValueError(f"config.json: indexer_types must name full or shared for each of the {layers} layers")
    quant = config.get("quantization_config")
    if quant is not None and not isinstance(quant, dict):
        raise ValueError("config.json: quantization_config must be an object")
    packed = _packing(quant)
    unpacked = (quant or {}).get("modules_to_not_convert") or []
    if not isinstance(unpacked, list) or not all(isinstance(m, str) for m in unpacked):
        raise ValueError("config.json: modules_to_not_convert must be a list of module names")
    # the GLM-5.3 config writes indexers_proj; its checkpoint has the matrix as indexer.weights_proj in BF16
    plain = {m.replace("language_model.", "").removeprefix("model.").replace(".indexers_proj", ".indexer.weights_proj")
             for m in unpacked}

    def matrix(module, rows, cols, count=1):
        """(elements, bytes) of ``count`` equal matrices of one module."""
        size = 2 * rows * cols if packed is None or module in plain else packed(rows, cols)
        return count * rows * cols, count * size

    def total(*parts):
        return sum(p[0] for p in parts), sum(p[1] for p in parts)

    def vector(elements, width=2):
        return elements, elements * width

    def layer(i, full, routed):
        """The parts of decoder layer i: what every pass reads, its indexer and its routed experts."""
        at, ff = f"layers.{i}.self_attn", f"layers.{i}.mlp"
        body = [matrix(f"{at}.q_a_proj", q_rank, h), matrix(f"{at}.q_b_proj", heads * qk, q_rank),
                matrix(f"{at}.kv_a_proj_with_mqa", kv_rank + rope, h), matrix(f"{at}.kv_b_proj", heads * (nope + v), kv_rank),
                matrix(f"{at}.o_proj", h, heads * v), vector(q_rank + kv_rank + 2 * h)]
        if routed:
            body += [matrix(f"{ff}.gate", experts, h), vector(experts, 4),
                     matrix(f"{ff}.shared_experts", moe, h, 3 * shared)]
        else:
            body.append(matrix(ff, mlp, h, 3))
        index = [matrix(f"{at}.indexer.wq_b", index_heads * index_dim, q_rank), matrix(f"{at}.indexer.wk", index_dim, h),
                 matrix(f"{at}.indexer.weights_proj", index_heads, h), vector(2 * index_dim)] if full else []
        return total(*body), total(*index), matrix(f"{ff}.experts", moe, h, 3 * experts) if routed else (0, 0)

    embedding = matrix("embed_tokens", vocab, h)
    tied = cfg.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
    # Tying removes the second copy of the weights, not the vocabulary projection.
    head = embedding if tied else matrix("lm_head", vocab, h)
    gates = vector(loop["cycles"] * (h + 1)) if looped else (0, 0)
    stored, step, routed_step = [embedding, vector(h), gates], [head, vector(h), gates, vector(h)], []
    if not tied:
        stored.append(head)
    for i in range(layers):
        body, index, routed = layer(i, indexers[i] == "full", i >= dense)
        passes = loop["cycles"] if loop["prelude"] <= i < loop["prelude"] + loop["layers"] else 1
        stored += [body, index, routed]
        step += [body] * passes + [index]  # a later cycle takes the first one's picks and runs no indexer
        routed_step += [routed] * passes
    for i in range(layers, layers + mtp):
        stored += [*layer(i, True, True), matrix(f"layers.{i}.eh_proj", h, 2 * h), vector(3 * h)]
    vision = vector(_vision(config["vision_config"])) if isinstance(config.get("vision_config"), dict) else (0, 0)
    stored.append(vision)

    routed_params, routed_bytes = total(*routed_step)
    params, size = total(*step)
    latent = (kv_rank + rope) * KV_WIDTH
    # Dot product and weighted sum on the cached latents, as vLLM does; kv_b_proj then runs once a row and is counted
    # with the parameters. The Transformers code expands every cached position first, which costs some 200 times more.
    latent_flops = 2 * heads * (2 * kv_rank + rope)
    once = layers - loop["layers"]
    full = indexers.count("full")
    banks = [{"bank": "prelude and coda" if looped else "layers", "layers": once, "bytes_per_token": once * latent,
              "flops_per_token": once * latent_flops, "reads": 1, "topk": topk}]
    if looped:
        looping = {"layers": loop["layers"], "bytes_per_token": loop["layers"] * latent,
                   "flops_per_token": loop["layers"] * latent_flops}
        banks.append({"bank": "loop cycle 1", **looping, "reads": loop["cycles"], "topk": topk})
        banks += [{"bank": f"loop cycle {c}", **looping, "reads": 1, "window": loop["window"]}
                  for c in range(2, loop["cycles"] + 1)]
    banks.append({"bank": "index keys", "layers": full, "bytes_per_token": full * index_dim * KV_WIDTH,
                  "flops_per_token": full * 2 * index_heads * index_dim, "reads": 1})
    elements, weight_bytes = total(*stored)
    assumptions = ["sizes follow from config.json; no weight file was read", "the KV cache holds 16-bit latents, and attention runs on them without expanding them",
                   "weights read for a token leave out the vision tower and the MTP layer"]
    if looped:
        assumptions.append(f"loop cycles after the first keep their last {loop['window']} tokens; "
                           "some runtimes keep all of them")
    report = {
        "schema": SCHEMA, "prov": "modeled", "file": source, "format": "config", "model": name or config["model_type"],
        "tensor_count": None, "elements": elements, "weight_bytes": weight_bytes,
        "per_token_bytes": size + round(routed_bytes * used / experts),
        "per_token_params": params + round(routed_params * used / experts),
        "expert_bytes": routed_bytes,  # as read in one pass, so a looped layer counts once for each cycle
        "dims": {"layers": layers, "heads": heads, "hidden": h, "vocab": vocab, "experts": experts, "experts_used": used},
        "kv_bytes_per_token": sum(b["bytes_per_token"] for b in banks if "window" not in b), "kv_banks": banks,
        "max_positions": most, "assumptions": assumptions, "unmodeled": [],
    }
    if looped:
        report["loop"] = {**loop, "stored_layers": layers, "layer_passes": once + loop["cycles"] * loop["layers"]}
    return report
