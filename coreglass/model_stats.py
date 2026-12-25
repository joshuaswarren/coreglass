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
from collections import defaultdict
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


def gguf_files(path, metadata):
    """The files of a GGUF model: `path` alone, or every part in its order when gguf-split wrote it in parts.
    `metadata` is that of `path`."""
    path = Path(path)
    name, count = _SPLIT_GGUF.search(path.name), metadata.get("split.count")
    if type(count) is not int:
        count = int(name[1]) if name else 1
    if count < 2:
        return [path]
    if not name or int(name[1]) != count:
        raise StatsError(f"{path.name} is one of {count} parts. The others are found by name, and this name does not end "
                         f"in -00001-of-{count:05d}.gguf")
    files = [path.with_name(f"{path.name[:name.start()]}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise StatsError(f"{len(missing)} of {count} parts are missing ({missing[0]}); every part is needed to count "
                         "the weights")
    return files


def gguf_parts(path):
    """The header of a GGUF file, or of all files when gguf-split wrote it in parts. The first part has the metadata.

    One part alone has a share of the weights, and a limit from that share would be too high."""
    path = Path(path)
    header = gguf_header(path)
    headers = [header if f.name == path.name else gguf_header(f) for f in gguf_files(path, header["metadata"])]
    return {**headers[0], "tensors": [t for h in headers for t in h["tensors"]]}


# Layers with a sliding window, for files that do not list them: one layer of N keeps every token, the last one of each
# group or, where True, the first. From load_swa_pattern in llama.cpp's src/models, which has these numbers in its code.
_FULL_EVERY = {"gemma2": (2, False), "gemma3": (6, False), "gemma3n": (5, False), "gpt-oss": (2, False), "llama4": (4, False),
               "cohere2": (4, False), "exaone4": (4, False), "exaone-moe": (4, False), "olmo2": (4, False),
               "smallthinker": (4, True)}
_BLOCK = re.compile(r"blk\.(\d+)\.(\w+)")
_RECURRENT = ("ssm_", "shortconv", "time_mix")


def _trunk(metadata, prefix):
    """(layers that a decode step runs, MTP layers after them). A step without drafts does not run the MTP layers."""
    layers, mtp = (_find((f"{prefix}{key}",), metadata) for key in ("block_count", "nextn_predict_layers"))
    return (layers - mtp, mtp) if layers and mtp and mtp < layers else (layers, 0)


def _per_layer(value, layers):
    """A list with one number for each layer, from an entry that is one number or a list. None for anything else."""
    if type(value) is int and value >= 0:
        return [value] * layers
    if isinstance(value, list) and len(value) >= layers and all(isinstance(n, int) and n >= 0 for n in value):
        return [int(n) for n in value[:layers]]
    return None


def _no_window(window):
    return (f"the sliding window of {window:,} tokens is not modeled: the KV cache counts every token of every layer, so the "
            "decode ceiling is low")


def _windows(arch, get, layers, attention):
    """(window in tokens, whether each layer has it, a sentence on what is not modeled) of sliding-window attention."""
    window, listed = get("attention.sliding_window"), get("attention.sliding_window_pattern")
    if arch == "llama4" and window != 0:
        window = 8192  # chunks of this size; it is in llama.cpp's code and not in the file
    if type(window) is not int or window < 1 or arch == "phi3":  # llama.cpp turns the window of Phi off
        return None, [False] * layers, None
    if arch == "smallthinker":
        window = 4096
    each = _per_layer(listed, layers) if isinstance(listed, list) else None
    if each is None and arch in _FULL_EVERY:
        every, first = _FULL_EVERY[arch]
        every = listed if type(listed) is int and listed > 0 else every
        each = [i % every != (0 if first else every - 1) for i in range(layers)]
    if each is None:
        return None, [False] * layers, _no_window(window)
    if not any(each[i] for i in attention):
        return None, [False] * layers, None
    return window, [bool(w) for w in each], None


def _gguf_memory(header, arch, hidden):
    """What the layers of a GGUF model keep between tokens, by the rules of llama.cpp:
    ``{"cache": KV cache or None, "recurrent": states or None, "assumptions": [...]}``.

    Each layer has a KV cache, a recurrent state, or (Falcon-H1) both. The file lists the recurrent layers, gives them 0 KV
    heads, or shows them by the names of their tensors."""
    md = header["metadata"]

    def get(key):
        return md.get(f"{arch}.{key}")

    found = {"cache": None, "recurrent": None, "assumptions": []}
    layers, _ = _trunk(md, f"{arch}.")
    if not layers:
        return found
    parts = defaultdict(set)
    for t in header["tensors"]:
        if m := _BLOCK.match(t["name"]):
            parts[int(m[1])].add(m[2])
    listed = get("attention.recurrent_layers")
    each = _per_layer(listed, layers) if isinstance(listed, list) else None
    by_name = {i for i in range(layers) if any(name.startswith(_RECURRENT) for name in parts[i])}
    every = _find((f"{arch}.full_attention_interval",), md) or (4 if arch == "qwen3next" else None)
    recurrent = ({i for i, r in enumerate(each) if r} if each else by_name if by_name else
                 {i for i in range(layers) if (i + 1) % every} if every else set())
    if recurrent:
        found["recurrent"] = {"layers": len(recurrent), "state_bytes": _state_bytes(get, hidden, len(recurrent))}

    heads = _per_layer(get("attention.head_count"), layers)
    kv_heads = get("attention.head_count_kv")
    kv_heads = heads if kv_heads is None else _per_layer(kv_heads, layers) or (
        [max(kv_heads)] * layers if isinstance(kv_heads, list) and kv_heads else None)
    most = max(heads or [0])
    size = hidden // most if hidden and most else None  # what llama.cpp assumes for a missing length
    key, value = (get(f"attention.{k}_length") or size for k in ("key", "value"))
    key, value = key or value, value or key
    if not (heads and kv_heads and key and value):
        return found
    attention = [i for i in range(layers) if kv_heads[i] and (i not in recurrent or "attn_k" in parts[i])]
    window, windowed, note = _windows(arch, get, layers, attention)
    if note:
        found["assumptions"].append(note)
    swa = [get(f"attention.{k}_length_swa") or full for k, full in (("key", key), ("value", value))]
    # the last layers of some models read the KV cache of an earlier one and have none
    shared = get("attention.shared_kv_layers")
    owners = 20 if arch == "gemma3n" else layers - shared if type(shared) is int and 0 < shared < layers else layers
    banks = []
    for name, chosen in (("full attention", False), ("sliding window", True)):
        users = [i for i in attention if windowed[i] is chosen]
        stored = [i for i in users if i < owners]
        if not stored:
            continue
        width = sum(swa) if chosen else key + value
        reads = len(users) / len(stored)
        banks.append({"bank": name, "layers": len(stored), "bytes_per_token": 2 * width * sum(kv_heads[i] for i in stored),
                      "flops_per_token": round(2 * width * sum(heads[i] for i in users) / reads),
                      "reads": int(reads) if reads.is_integer() else reads, **({"window": window} if chosen else {})})
    if banks:
        found["cache"] = banks
        found["assumptions"].append("kv_bytes_per_token assumes an F16 KV cache")
        if window:
            found["assumptions"].append(f"{sum(windowed[i] for i in attention)} of {len(attention)} attention layers keep their last {window:,} tokens only, as llama.cpp "
                                        "does without --swa-full; it allocates one batch more")
    if get("attention.indexer.top_k"):
        found["assumptions"].append("sparse attention is not modeled: a token reads every position of the KV cache, so the decode "
                                    "ceiling is low")
    return found


def _state_bytes(get, hidden, layers):
    """Bytes of the recurrent states of one sequence, as F32: n_embd_r and n_embd_s of llama.cpp's hparams, or None."""
    inner, state, kernel, short = (get(k) for k in ("ssm.inner_size", "ssm.state_size", "ssm.conv_kernel", "shortconv.l_cache"))
    if short and hidden:
        return 4 * layers * hidden * (short - 1)
    if not (inner and state):
        return None
    return 4 * layers * (max(0, (kernel or 0) - 1) * (inner + 2 * (get("ssm.group_count") or 0) * state) + state * inner)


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


def attention_flops(stats, context, *, prefill=False):
    """Attention FLOP apart from projections, or 0 without the shape. Decode counts one row;
    causal prefill counts the growing prefixes of all prompt rows."""
    def positions(cap):
        if not prefill:
            return cap
        # Prefixes 1..cap grow; the remaining rows attend to cap positions each.
        return cap * (cap + 1) // 2 + (context - cap) * cap

    if stats.get("kv_banks"):
        return sum(b["reads"] * b["flops_per_token"] * positions(min(context, b.get("window", context),
                                                                    b.get("topk", context)))
                   for b in stats["kv_banks"])
    if stats.get("attention_flops_per_token") is not None:
        return stats["attention_flops_per_token"] * positions(context)
    dims = stats.get("dims") or {}
    heads, head_dim, layers = (dims.get(k) for k in ("heads", "head_dim", "layers"))
    if not (heads and head_dim and layers):
        return 0
    return 4 * heads * head_dim * (layers - (stats.get("recurrent") or {}).get("layers", 0)) * positions(context)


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
    header = gguf_parts(path)
    md = header["metadata"]
    arch = md.get("general.architecture")
    prefix = f"{arch}." if arch else ""
    tensors, unmodeled = [], []
    expert_bytes = body_bytes = embed_bytes = 0
    expert_elems = body_elems = embed_elems = 0
    elements = 0
    idle_bytes, tied = 0, None
    trunk, mtp = _trunk(md, prefix)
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
        block = _BLOCK.match(t["name"])
        if t["name"] == "token_embd.weight":
            tied = (tb, elems)
        if mtp and block and int(block[1]) >= trunk:
            idle_bytes += tb
        elif kind == "expert":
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
    memory = _gguf_memory(header, arch, hidden)
    if any(t["name"] == "output.weight" for t in header["tensors"]):
        tied = None
    report = _report(path, "gguf", tensors, elements, (body_bytes, expert_bytes, embed_bytes),
                     (body_elems, expert_elems, embed_elems), dims,
                     md.get("general.name") or arch, unmodeled, memory["recurrent"], tied, idle_bytes, memory)
    if mtp:
        report["assumptions"].append(f"weights read for a token leave out {mtp} MTP layer{'' if mtp == 1 else 's'}")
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
    tied, output = None, False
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
            output = output or bool(_OUTPUT.search(name))
            if kind == "embed" and (tied is None or tb > tied[0]):
                tied = (tb, elems)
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
    # Transformers ties the two unless the config says no, and then the file has no output matrix
    if output or not cfg or False in (text.get("tie_word_embeddings"), cfg.get("tie_word_embeddings")):
        tied = None
    report = _report(path, "safetensors", tensors, elements, (body_bytes, expert_bytes, embed_bytes),
                     (body_elems, expert_elems, embed_elems), dims, label, unmodeled,
                     _gated_delta(text, dims["layers"]), tied, 0, _config_memory(text, dims))
    report["trained_context"] = _find(("max_position_embeddings",), text)
    return report


_OUTPUT = re.compile(r"^(?!.*layers\.).*\b(lm_head|embed_out|unembedding|output_layer|output)\b")


def _config_memory(cfg, dims):
    """The KV cache of a config.json with sliding-window layers, in the form of ``_gguf_memory``. None without such layers."""
    window, kinds, layers = cfg.get("sliding_window"), cfg.get("layer_types"), dims["layers"]
    if type(window) is not int or window < 1 or cfg.get("use_sliding_window") is False or not layers:
        return None
    every = cfg.get("sliding_window_pattern")
    if isinstance(kinds, list):
        if len(kinds) != layers or any(k not in ("sliding_attention", "full_attention") for k in kinds):
            return {"cache": None, "assumptions": [_no_window(window)]}
        windowed = kinds.count("sliding_attention")
    elif type(every) is int and every > 0:
        windowed = layers - layers // every
    else:
        return {"cache": None, "assumptions": [_no_window(window)]}
    heads, kv_heads, size = dims["heads"], dims["kv_heads"] or dims["heads"], dims["head_dim"]
    if not (heads and size and windowed):
        return None
    return {"cache": [{"bank": name, "layers": count, "bytes_per_token": 4 * size * kv_heads * count,
                       "flops_per_token": 4 * size * heads * count, "reads": 1, **more}
                      for name, count, more in (("full attention", layers - windowed, {}),
                                                ("sliding window", windowed, {"window": window})) if count],
            "assumptions": ["kv_bytes_per_token assumes an F16 KV cache",
                            f"{windowed} of {layers} layers keep their last {window:,} tokens only"]}


def _report(path, fmt, tensors, elements, byt, ele, dims, label, unmodeled, recurrent=None, tied=None, idle_bytes=0,
            memory=None):
    """``tied``: (bytes, elements) of a token embedding that is the output matrix too. ``idle_bytes``: stored, and read by no
    decode step. ``memory``: what ``_gguf_memory`` or ``_config_memory`` found."""
    body_bytes, expert_bytes, embed_bytes = byt
    body_elems, expert_elems, embed_elems = ele
    assumptions = []
    total = body_bytes + expert_bytes + embed_bytes + idle_bytes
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
    if tied:
        per_token, per_token_params = per_token + tied[0], per_token_params + tied[1]
        assumptions.append("the file has no output matrix, so a token reads the whole token embedding as one")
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
            unmodeled.append("recurrent state size: the config names no linear_* dimensions" if fmt != "gguf" else
                             "recurrent state size: the header does not name its dimensions")
    if memory:
        assumptions += memory["assumptions"]
    if memory and memory["cache"]:
        banks = memory["cache"]
        kv = sum(b["bytes_per_token"] for b in banks if "window" not in b)
        if len(banks) > 1 or banks[0]["reads"] != 1 or "window" in banks[0]:
            report["kv_banks"] = banks
        else:
            report["attention_flops_per_token"] = banks[0]["flops_per_token"]
    elif fmt != "gguf" and layers and head_dim:
        # KV assumes an F16 cache (the common runtime default); 2 bytes per element.
        kv = 2 * layers * (kv_heads or dims.get("heads") or 0) * head_dim * 2
        if not kv:
            kv = None
        else:
            assumptions.append("kv_bytes_per_token assumes an F16 KV cache")
    report["kv_bytes_per_token"] = kv
    return report
