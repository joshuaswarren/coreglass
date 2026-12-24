"""Zero-GPU weight-file statistics for memory-roofline bounds.

Reads only the headers of a model file — a GGUF blob or the safetensors
shards beside a ``config.json`` — and reports the numbers a roofline needs:
total weight payload, the bytes one decode step touches (weights minus the
embedding table plus the one looked-up row, minus never-active experts when
the checkpoint declares them), and the KV-cache bytes one context position
costs. No GPU, no tensor data pages beyond the header region.

Honesty rules: an unknown GGML type or missing metadata never guesses —
the affected share lands in ``unmodeled`` with a reason, and bound-relevant
shortcuts (e.g. counting every expert because the MoE shape is unknown)
are recorded under ``assumptions``.
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path

from . import config_stats, hf_forensics, weights_audit

SCHEMA = "coreglass/model-stats/v1"


class StatsError(Exception):
    """An honest refusal: the header cannot answer for this input."""


# ggml type id -> (name, elements per block, bytes per block)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    4: ("Q4_2", 32, 20), 5: ("Q4_3", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 40), 10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36),
}

_GGUF_SCALARS = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
                 4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<B", 1),
                 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}

# Metadata keys each architecture prefix uses for the decode-traffic model.
# {arch}.attention.* under GGUF; HF config.json uses the right-hand names.
_CONFIG_KEYS = {
    "layers": ("num_hidden_layers", "n_layers", "n_layer"),
    "heads": ("num_attention_heads", "n_head", "n_heads"),
    "kv_heads": ("num_key_value_heads", "n_head_kv", "n_kv_heads"),
    "head_dim": ("head_dim",),
    "hidden": ("hidden_size", "n_embd", "d_model"),
    "vocab": ("vocab_size",),
    "experts": ("n_routed_experts", "num_local_experts", "n_expert",
                "moe_num_experts", "num_experts"),
    "experts_used": ("num_experts_per_tok", "n_expert_used", "moe_top_k",
                     "num_selected_experts"),
}

# Embedding tables are looked up, not streamed: HF suffixes plus the GGUF
# `token_embd.weight`. The lm_head (`output.weight`) IS streamed per token.
_EMBED_HINTS = weights_audit.EMBED_SUFFIXES + ("token_embd.weight",)
# Routed expert weights only — shared experts fire every token, they count as body.
_EXPERT_HINTS = ("_exps", ".experts.")


def _string(buf, pos):
    (n,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    if n > len(buf) - pos:
        raise struct.error("string runs past the buffer")  # gguf_header reads a larger window, then refuses
    return buf[pos:pos + n].decode("utf-8", "replace"), pos + n


def _gguf_value(buf, pos, kind):
    if kind == 8:
        return _string(buf, pos)
    if kind == 9:
        (elem,) = struct.unpack_from("<I", buf, pos)
        (count,) = struct.unpack_from("<Q", buf, pos + 4)
        pos += 12
        if count > 1 << 20:
            raise StatsError(f"GGUF metadata array over {1 << 20} elements")
        out = []
        for _ in range(count):
            v, pos = _gguf_value(buf, pos, elem)
            out.append(v)
        return out, pos
    spec = _GGUF_SCALARS.get(kind)
    if spec is None:
        raise StatsError(f"unknown GGUF metadata type {kind}")
    (v,) = struct.unpack_from(spec[0], buf, pos)
    return (v == 1 if kind == 7 else v), pos + spec[1]


_GGUF_HEAD = 4 << 20
_GGUF_HEAD_MAX = 64 << 20


def _gguf_parse(buf, path):
    if len(buf) < 24 or buf[:4] != b"GGUF":
        raise StatsError(f"{path.name}: not a GGUF file")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    if version not in (2, 3):
        raise StatsError(f"{path.name}: unsupported GGUF version {version}")
    pos = 24
    metadata = {}
    for _ in range(n_kv):
        key, pos = _string(buf, pos)
        (kind,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        metadata[key], pos = _gguf_value(buf, pos, kind)
    tensors = []
    for _ in range(n_tensors):
        name, pos = _string(buf, pos)
        (n_dims,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        dims = list(struct.unpack_from(f"<{n_dims}Q", buf, pos))
        pos += 8 * n_dims
        (type_id,) = struct.unpack_from("<I", buf, pos)
        (rel_off,) = struct.unpack_from("<Q", buf, pos + 4)
        pos += 12  # 4-byte type + 8-byte offset; payload itself is never read
        tensors.append({"name": name, "dims": dims, "type": type_id,
                        "offset": rel_off})
    alignment = metadata.get("general.alignment")
    if not isinstance(alignment, int) or alignment <= 0:
        alignment = 32
    data_start = pos + (-pos % alignment)
    return {"version": version, "metadata": metadata, "tensors": tensors,
            "data_start": data_start}


def gguf_header(path):
    """GGUF v2/v3 header: {version, metadata, tensors:[{name,dims,type,...}]}.

    Reads at most the header and tensor-info region, growing a 4 MiB window to
    64 MiB when a large metadata section (tokenizer vocab/merges) runs past the
    first read. Tensor payload is never touched — byte counts come from the
    declared shapes and ggml block sizes."""
    path = Path(path)
    with open(path, "rb") as fh:
        size = _GGUF_HEAD
        while True:
            fh.seek(0)
            buf = fh.read(size)
            try:
                return _gguf_parse(buf, path)
            except RecursionError:
                raise StatsError(f"{path.name}: GGUF metadata arrays nested too deep") from None
            except struct.error:
                if len(buf) < size or size >= _GGUF_HEAD_MAX:
                    raise StatsError(
                        f"{path.name}: truncated or oversized GGUF header") from None
                size *= 2


_SPLIT_GGUF = re.compile(r"-\d{5}-of-(\d{5})\.gguf$")


def _gguf_parts(path):
    """The header of a GGUF file, or of all files when gguf-split wrote it in parts. The first part has the metadata.

    One part alone has a share of the weights, and a limit from that share would be too high."""
    path = Path(path)
    header, name = gguf_header(path), _SPLIT_GGUF.search(path.name)
    count = header["metadata"].get("split.count")
    if type(count) is not int:
        count = int(name[1]) if name else 1
    if count < 2:
        return header
    if not name or int(name[1]) != count:
        raise StatsError(f"{path.name} is one of {count} parts. The others are found by name, and this name does not end "
                         f"in -00001-of-{count:05d}.gguf")
    files = [path.with_name(f"{path.name[:name.start()]}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise StatsError(f"{len(missing)} of {count} parts are missing ({missing[0]}); every part is needed to count "
                         "the weights")
    headers = [header if f.name == path.name else gguf_header(f) for f in files]
    return {**headers[0], "tensors": [t for h in headers for t in h["tensors"]]}


def _layer_heads(metadata, prefix, layers):
    """(attention heads of all layers with a KV cache, KV heads of all layers) of a model whose layers differ, or None.

    Such a file has a list in place of one number. A layer with 0 KV heads keeps no KV cache."""
    heads, kv_heads = (metadata.get(f"{prefix}attention.{k}") for k in ("head_count", "head_count_kv"))
    if not layers or not (isinstance(heads, list) or isinstance(kv_heads, list)):
        return None
    heads, kv_heads = (v if isinstance(v, list) else [v] * layers for v in (heads, heads if kv_heads is None else kv_heads))
    if any(len(v) != layers or any(type(n) is not int or n < 0 for n in v) for v in (heads, kv_heads)):
        return None
    return sum(h for h, kv in zip(heads, kv_heads, strict=True) if kv), sum(kv_heads)


def _find(keys, *sources):
    for source in sources:
        for k in keys:
            v = source.get(k)
            if isinstance(v, int) and v > 0:
                return v
    return None


def _hf_config(path):
    path = Path(path)
    cfg = (path if path.is_dir() else path.parent) / "config.json"
    if not cfg.is_file():
        return None
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _gated_delta(cfg, layers, conv_width=2):
    """``{"layers", "state_bytes"}`` of the Gated DeltaNet layers of a hybrid model, or None without any.

    One sequence's state in one layer is a (value heads × key dim × value dim) matrix plus the last
    ``linear_conv_kernel_dim - 1`` inputs of the convolution over query, key and value."""
    kinds, interval = cfg.get("layer_types"), _find(("full_attention_interval",), cfg)
    if isinstance(kinds, list):
        count = kinds.count("linear_attention")
    else:
        count = layers - layers // interval if layers and interval else 0
    if not count:
        return None
    key_heads, heads, key_dim, value_dim, kernel = (_find((f"linear_{k}",), cfg) for k in (
        "num_key_heads", "num_value_heads", "key_head_dim", "value_head_dim", "conv_kernel_dim"))
    if None in (key_heads, heads, key_dim, value_dim, kernel):
        return {"layers": count, "state_bytes": None}
    # mamba_ssm_dtype sets the matrix only. The convolution inputs keep the model's own type (vLLM does the same),
    # so F32 beside 2 bytes is meant. llama.cpp keeps both parts as F32 and passes conv_width=4.
    width = 4 if cfg.get("mamba_ssm_dtype") == "float32" else 2
    conv = (2 * key_heads * key_dim + heads * value_dim) * (kernel - 1)
    return {"layers": count, "state_bytes": count * (heads * key_dim * value_dim * width + conv * conv_width)}


def _tensor_bytes(dtype, elems):
    spec = weights_audit._DTYPES.get(dtype)
    return None if spec is None or spec[0] is None else spec[1] * elems


def _classify(name):
    lname = name.lower()
    if any(h in lname for h in _EXPERT_HINTS):
        return "expert"
    if any(lname.endswith(h) for h in _EMBED_HINTS):
        return "embed"
    return "body"


def kv_bytes(stats, context):
    """Size of the KV cache of one request at ``context`` tokens. A bank with a window stops growing at it."""
    banks = stats.get("kv_banks") or [{"bytes_per_token": stats.get("kv_bytes_per_token") or 0}]
    return sum(b["bytes_per_token"] * min(context, b.get("window", context)) for b in banks)


def kv_read_bytes(stats, context, rows=1):
    """KV cache that one pass over ``rows`` tokens of a request reads. Sparse attention reads only the positions that
    its indexer picked, up to ``topk`` for each row; a loop cycle after the first reads the first one's bank again."""
    if not stats.get("kv_banks"):
        return kv_bytes(stats, context)
    return sum(b["reads"] * b["bytes_per_token"] * min(context, b.get("window", context), rows * b.get("topk", context))
               for b in stats["kv_banks"])


def check_context(stats, context):
    """Refuse more context than the model takes: a floor there would describe a run that cannot happen."""
    most = stats.get("max_positions")
    if most and context > most:
        raise ValueError(f"context {context:,} is more than the {most:,} tokens the model takes")


def attention_flops(stats, context):
    """FLOP of attention over the context for one row, apart from the projections, or 0 without the shape."""
    if stats.get("kv_banks"):
        return sum(b["reads"] * b["flops_per_token"] * min(context, b.get("window", context), b.get("topk", context))
                   for b in stats["kv_banks"])
    dims = stats.get("dims") or {}
    heads, head_dim, layers = (dims.get(k) for k in ("heads", "head_dim", "layers"))
    if head_dim and "heads_all_layers" in dims:
        return 4 * dims["heads_all_layers"] * head_dim * context
    if not (heads and head_dim and layers):
        return 0
    return 4 * heads * head_dim * (layers - (stats.get("recurrent") or {}).get("layers", 0)) * context


def _from_hub(repo):
    """Stats from the config.json of a Hugging Face repo. Fetches that one file and no weights."""
    if not hf_forensics._is_repo_id(repo):
        raise ValueError(f"hf:{repo}: expected hf:OWNER/NAME")
    try:
        config = hf_forensics._get_json(hf_forensics._resolve(repo, "config.json"))
    except hf_forensics.ForensicsError as exc:
        raise ValueError(str(exc)) from exc
    return config_stats.stats(config, f"hf:{repo}", repo)


def model_stats(path):
    """`coreglass/model-stats/v1` for one GGUF file, a model directory/file of safetensors beside a ``config.json``,
    or a config.json alone: a path to it, or ``hf:OWNER/NAME``."""
    if str(path).startswith("hf:"):
        return _from_hub(str(path)[3:])
    path = Path(path)
    if not path.exists() and hf_forensics._is_repo_id(str(path)):
        raise ValueError(f"{path}: no such file; to read the config of that Hugging Face repo, write hf:{path}")
    if path.suffix.lower() == ".json":
        return config_stats.stats(json.loads(path.read_text(encoding="utf-8")), str(path))
    if path.suffix.lower() == ".safetensors" or path.is_dir():
        return _safetensors_stats(path)
    return _gguf_stats(path)


def _gguf_stats(path):
    header = _gguf_parts(path)
    md = header["metadata"]
    arch = md.get("general.architecture")
    prefix = f"{arch}." if arch else ""
    tensors, unmodeled = [], []
    expert_bytes = body_bytes = embed_bytes = 0
    expert_elems = body_elems = embed_elems = 0
    elements = 0
    for t in header["tensors"]:
        elems = math.prod(t["dims"]) if t["dims"] else 1
        spec = GGML_TYPES.get(t["type"])
        if spec is None:
            unmodeled.append("tensor %s: unknown ggml type %s" % (t["name"], t["type"]))
            continue
        tb = math.ceil(elems / spec[1]) * spec[2]
        tensors.append({"name": t["name"], "type": spec[0], "elements": elems, "bytes": tb})
        elements += elems
        kind = _classify(t["name"])
        if kind == "expert":
            expert_bytes += tb
            expert_elems += elems
        elif kind == "embed":
            embed_bytes += tb
            embed_elems += elems
        else:
            body_bytes += tb
            body_elems += elems
    dims = {
        "layers": _find((f"{prefix}block_count",), md),
        "heads": _find((f"{prefix}attention.head_count",), md),
        "kv_heads": _find((f"{prefix}attention.head_count_kv",), md),
        "head_dim": _find((f"{prefix}attention.key_length",), md),
        "hidden": _find((f"{prefix}embedding_length",), md),
        "vocab": None,  # resolved below from the embedding table shape
        "experts": _find((f"{prefix}expert_count",), md),
        "experts_used": _find((f"{prefix}expert_used_count",), md),
    }
    kv_list = md.get(f"{prefix}attention.head_count_kv")
    if isinstance(kv_list, list):
        dims["kv_heads"] = max(kv_list) if kv_list else None
    hidden = dims.get("hidden")
    if dims["head_dim"] is None and hidden and dims["heads"]:
        dims["head_dim"] = hidden // dims["heads"]  # what llama.cpp assumes without key_length
    emb = next((t for t in header["tensors"]
                if t["name"] == "token_embd.weight"), None)
    if emb and len(emb["dims"]) == 2 and hidden and emb["dims"][0] == hidden:
        dims["vocab"] = emb["dims"][1]
    if each := _layer_heads(md, prefix, dims["layers"]):
        dims["heads_all_layers"], dims["kv_heads_all_layers"] = each
    # llama.cpp keeps the Gated DeltaNet shape in its ssm.* keys and holds both parts of the state as F32
    heads, inner = (md.get(f"{prefix}ssm.{k}") for k in ("time_step_rank", "inner_size"))
    hybrid = {"full_attention_interval": md.get(f"{prefix}full_attention_interval"), "mamba_ssm_dtype": "float32",
              "linear_num_key_heads": md.get(f"{prefix}ssm.group_count"), "linear_num_value_heads": heads,
              "linear_key_head_dim": md.get(f"{prefix}ssm.state_size"),
              "linear_value_head_dim": inner // heads if inner and heads else None,
              "linear_conv_kernel_dim": md.get(f"{prefix}ssm.conv_kernel")}
    report = _report(path, "gguf", tensors, elements, (body_bytes, expert_bytes, embed_bytes),
                     (body_elems, expert_elems, embed_elems), dims,
                     md.get("general.name") or arch, unmodeled, _gated_delta(hybrid, dims["layers"], 4))
    report["trained_context"] = _find((f"{prefix}context_length",), md)
    return report


def _safetensors_stats(path):
    root = Path(path) if Path(path).is_dir() else Path(path).parent
    shards, cfg = sorted(root.glob("*.safetensors")), _hf_config(root)
    if cfg and (not shards or cfg.get("model_type") in config_stats.SUPPORTED):
        report = config_stats.stats(cfg, str(path))
        held = sum(s.stat().st_size for s in shards)
        if held and abs(held - report["weight_bytes"]) > 0.02 * report["weight_bytes"]:
            report["unmodeled"].append(f"the .safetensors files hold {held / 1e9:.1f} GB, the config describes "
                                       f"{report['weight_bytes'] / 1e9:.1f} GB")
        return report
    if not shards:
        gguf = min((f.name for f in root.glob("*.gguf")), default=None)
        raise StatsError(f"{root}: no .safetensors shards to read" + (
            f"; for a GGUF model name the file, for example {root / gguf}" if gguf else ""))
    tensors, unmodeled = [], []
    elements = 0
    expert_bytes = body_bytes = embed_bytes = 0
    expert_elems = body_elems = embed_elems = 0
    for shard in shards:
        index, _hlen, _ds = weights_audit.safetensors_index(shard)
        for name, meta in index.items():
            elems = math.prod(meta["shape"]) if meta["shape"] else 1
            tb = _tensor_bytes(meta["dtype"], elems)
            if tb is None:
                unmodeled.append("tensor %s: unmodeled dtype %s" % (name, meta["dtype"]))
                continue
            tensors.append({"name": name, "type": meta["dtype"], "elements": elems, "bytes": tb})
            elements += elems
            kind = _classify(name)
            if kind == "expert":
                expert_bytes += tb
                expert_elems += elems
            elif kind == "embed":
                embed_bytes += tb
                embed_elems += elems
            else:
                body_bytes += tb
                body_elems += elems
    # multimodal checkpoints keep the language model's shape under text_config
    text = cfg.get("text_config") if cfg else None
    text = text if isinstance(text, dict) else cfg or {}
    dims = {k: _find(keys, text) for k, keys in _CONFIG_KEYS.items()}
    if dims["head_dim"] is None and dims["hidden"] and dims["heads"]:
        dims["head_dim"] = dims["hidden"] // dims["heads"]
    label = None
    if cfg:
        label = cfg.get("model_type") or cfg.get("_name_or_path")
    report = _report(path, "safetensors", tensors, elements, (body_bytes, expert_bytes, embed_bytes),
                     (body_elems, expert_elems, embed_elems), dims, label, unmodeled,
                     _gated_delta(text, dims["layers"]))
    report["trained_context"] = _find(("max_position_embeddings",), text)
    return report


def _report(path, fmt, tensors, elements, byt, ele, dims, label, unmodeled, recurrent=None):
    body_bytes, expert_bytes, embed_bytes = byt
    body_elems, expert_elems, embed_elems = ele
    assumptions = []
    total = body_bytes + expert_bytes + embed_bytes
    # Per decode step: every weight once, except the embedding table (only the
    # looked-up row) and the routed experts (only the active share).
    hidden = dims.get("hidden")
    vocab = dims.get("vocab")
    share_b = embed_bytes / vocab if embed_bytes and vocab else 0
    share_e = embed_elems / vocab if embed_elems and vocab else 0
    used, experts = dims.get("experts_used"), dims.get("experts")
    if expert_bytes and used and experts:
        frac = used / experts
    else:
        frac = 1.0
        if expert_bytes:
            assumptions.append("all expert weights counted (expert_used_count unknown): "
                               "decode traffic is an upper bound, tps a lower bound")
    per_token = body_bytes + int(expert_bytes * frac) + int(share_b)
    per_token_params = body_elems + int(expert_elems * frac) + int(share_e)
    report = {
        "schema": SCHEMA, "prov": "measured", "file": str(Path(path)),
        "format": fmt, "model": label, "tensor_count": len(tensors),
        "elements": elements, "weight_bytes": total,
        "per_token_bytes": per_token, "per_token_params": per_token_params,
        "dims": {k: v for k, v in dims.items() if v is not None},
        "assumptions": assumptions, "unmodeled": unmodeled,
    }
    if expert_bytes:
        report["expert_bytes"] = expert_bytes
    kv = None
    layers, kv_heads, head_dim = dims.get("layers"), dims.get("kv_heads"), dims.get("head_dim")
    if recurrent:
        report["recurrent"] = recurrent
        layers = layers - recurrent["layers"] if layers else None  # a recurrent layer keeps a state, not a KV cache
        if recurrent["state_bytes"] is None:
            unmodeled.append("recurrent state size: the config names no linear_* dimensions")
    if layers and head_dim:
        # KV assumes an F16 cache (the common runtime default); 2 bytes per element.
        kv = 2 * dims.get("kv_heads_all_layers", layers * (kv_heads or dims.get("heads") or 0)) * head_dim * 2
        if not kv:
            kv = None
        else:
            assumptions.append("kv_bytes_per_token assumes an F16 KV cache")
    report["kv_bytes_per_token"] = kv
    return report
