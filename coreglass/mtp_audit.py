"""mtp-audit: did an export drop the multi-token-prediction (MTP) head? (Workbook #333)

Pruning, merging and fine-tuning tools often load a model with a class that ignores its MTP tensors and save it without
them. The output still answers correctly, so nothing fails: speculative decoding is just gone, or the loader stops on a
config that promises a head. Exports that also set the MTP layer count to 0 leave no trace in the file itself, so
``--parent`` compares with the original. It also gives the size without MTP on both sides, because a dropped head makes
the export look like a better compression than it is.

Reads headers and ``config.json`` only, never tensor data. Heads are found by name (``mtp``, ``nextn``) or, as in
DeepSeek-V3 and GLM checkpoints, as decoder layers numbered after ``num_hidden_layers``. That a head is present does not
mean it works.
"""

import json
import re
from pathlib import Path

from . import float_audit, model_stats
from .weight_axes import _TOKEN_SPLIT, _gguf_tensors

SCHEMA = "coreglass/mtp-audit/v1"
INDEX = "model.safetensors.index.json"
COUNT_KEYS = ("num_nextn_predict_layers", "num_mtp_layers", "mtp_num_hidden_layers", "n_mtp_layers", "nextn_predict_layers")
_HEAD = {"mtp", "nextn"}
# Anchored, so that a vision tower with more layers than the text model is not taken for a head.
_LAYER = re.compile(r"(?:model\.)?(?:language_model\.)?(?:model\.)?layers\.(\d+)\.")
_BLOCK = re.compile(r"mtp(?:_\w+)?\.(?:\w+\.)??(\d+)\.")
_SPLIT_GGUF = re.compile(r"-\d{5}-of-(\d{5})\.gguf$")


def _is_head(text):
    return bool(_HEAD & set(_TOKEN_SPLIT.split(text.lower())))


def _config(config, where):
    """(declared MTP layers or None, every field about MTP, decoder layers) of a config.json, also one level down."""
    declared, fields = None, {}
    parts = {"": config, **{f"{key}.": value for key, value in config.items() if isinstance(value, dict)}}
    for prefix, part in parts.items():
        for key, value in part.items():
            if key in COUNT_KEYS and value is not None:
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"{where}: {prefix}{key} must be a whole number, got {value!r}")
                declared = max(declared or 0, value)
            if _is_head(key) and value is not None:
                fields[prefix + key] = value
    counts = [parts.get(prefix, {}).get("num_hidden_layers") for prefix in ("", "text_config.", "language_config.")]
    return declared, fields, next((count for count in counts if isinstance(count, int)), None)


def _measure(tensors):
    """Totals of (is_head, block or None, bytes or None) rows."""
    head = [(block, size) for is_head, block, size in tensors if is_head]
    return {"tensors": len(tensors), "bytes": sum(size or 0 for _, _, size in tensors),
            "unpriced": sum(size is None for _, _, size in tensors),
            "mtp_tensors": len(head), "mtp_bytes": sum(size or 0 for _, size in head),
            "mtp_layers": len({block for block, _ in head if block is not None})}


def _gguf(path):
    split = _SPLIT_GGUF.search(path.name)
    files = [path]
    if split:
        stem, count = path.name[:split.start()], int(split.group(1))
        files = [path.with_name(f"{stem}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]
        missing = [f.name for f in files if not f.is_file()]
        if missing:
            raise ValueError(f"{missing[0]} is missing, so a missing head would prove nothing")
    metadata = model_stats.gguf_header(files[0])["metadata"]
    fields = {key: value for key, value in metadata.items() if _is_head(key)}
    declared = max((value for key, value in fields.items() if key.endswith(".nextn_predict_layers")), default=None)
    rows = [(name, size) for f in files for name, _, size in _gguf_tensors(f)]
    # A head is a whole block here: its nextn tensors, and the attention and MLP that share the block number.
    blocks = {name.split(".")[1] for name, _ in rows if name.startswith("blk.") and _is_head(name)}
    tensors = [(_is_head(name) or name.startswith("blk.") and name.split(".")[1] in blocks,
                name.split(".")[1] if name.startswith("blk.") else None, size) for name, size in rows]
    return {"declared": declared, "fields": fields, "listed": 0, **_measure(tensors)}


def _safetensors(path):
    folder = path if path.is_dir() else path.parent
    config_path = folder / "config.json"
    if not config_path.is_file():
        raise ValueError(f"{folder}: no config.json, which says whether the model has an MTP head")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{config_path}: expected a JSON object")
    declared, fields, layers = _config(config, config_path)
    index = {}
    if (folder / INDEX).is_file():
        document = json.loads((folder / INDEX).read_text(encoding="utf-8"))
        index = document.get("weight_map") if isinstance(document, dict) else None
        if not isinstance(index, dict):
            raise ValueError(f"{folder / INDEX}: no \"weight_map\"")
        missing = sorted(shard for shard in set(index.values()) if not (folder / shard).is_file())
        if missing:
            raise ValueError(f"{folder}: {len(missing)} files of the index are missing ({missing[0]}), so a missing head "
                             "would prove nothing")
    shards = sorted({*folder.glob("*.safetensors"), *(folder / shard for shard in index.values())})
    if not shards:
        raise ValueError(f"{folder}: no .safetensors file")

    def head(name):
        layer = _LAYER.match(name)
        after = layers is not None and layer is not None and int(layer.group(1)) >= layers
        block = _BLOCK.search(name) or (layer if after else None)
        return after or _is_head(name), block.group(1) if block else None

    tensors = []
    for shard in shards:
        for name, t in float_audit.safetensors_header(shard)[1].items():
            is_head, block = head(name)
            tensors.append((is_head or _is_head(shard.stem), block, t["data_offsets"][1] - t["data_offsets"][0]))
    return {"declared": declared, "fields": fields, "listed": sum(head(name)[0] for name in index), **_measure(tensors)}


def _load(path):
    path = Path(path)
    if not path.exists():
        raise ValueError(f"{path}: no such file or directory")
    try:
        found = _gguf(path) if path.suffix.lower() == ".gguf" else _safetensors(path)
    except (float_audit.AuditError, model_stats.StatsError) as exc:
        raise ValueError(str(exc)) from exc
    return {"path": str(path), **found}


def inspect(path, parent=None):
    """`coreglass/mtp-audit/v1`: what a checkpoint declares, what it holds, and what its parent held."""
    model, original = _load(path), _load(parent) if parent else None
    declared, present = model["declared"], model["mtp_tensors"]
    fields = ", ".join(f"{key}={value}" for key, value in model["fields"].items() if key.split(".")[-1] in COUNT_KEYS)
    findings, notes = [], []

    def finding(kind, detail):
        findings.append({"kind": kind, "detail": detail})

    if declared and not present:
        listed = f"; the index still lists {model['listed']} of its tensors" if model["listed"] else ""
        finding("dropped", f"the config declares an MTP head ({fields}) but the file has none of its tensors{listed}")
    elif declared and 0 < model["mtp_layers"] < declared:
        finding("partial", f"the config declares {declared} MTP layers ({fields}) but the file has {model['mtp_layers']}")
    elif present and declared == 0:
        finding("undeclared", f"the file has {present} MTP tensors but the config says there is no head ({fields}), so a "
                              "loader may ignore them")
    elif present and not model["fields"]:  # Qwen3-Next was published like this, so it is no sign of a bad export
        notes.append(f"the config does not mention the {present} MTP tensors; a tool that drops them leaves no trace")
    if not present and not declared and not original:
        notes.append("an export can lose the head and its config entry together; --parent ORIGINAL would show that")
    size = None
    if original:
        if original["mtp_tensors"] and not present and not declared:
            finding("dropped-from-parent", f"the parent has {original['mtp_tensors']} MTP tensors and this file has none; its "
                    "config declares no head either, so the file alone does not show the loss")
        elif present and model["mtp_layers"] < original["mtp_layers"] and not any(f["kind"] == "partial" for f in findings):
            finding("partial", f"the parent has {original['mtp_layers']} MTP layers and this file has {model['mtp_layers']}")
        if not model["unpriced"] and not original["unpriced"]:
            trunk, whole = (m["bytes"] - m["mtp_bytes"] for m in (model, original))
            size = {"ratio": model["bytes"] / original["bytes"] if original["bytes"] else None,
                    "ratio_without_mtp": trunk / whole if whole else None}
    return {"schema": SCHEMA, "prov": "measured", "model": model, "parent": original, "size": size,
            "findings": findings, "notes": notes, "ok": not findings}


def _line(label, m):
    declared = "no head declared" if not m["declared"] else f"{m['declared']} MTP layer{'s' * (m['declared'] > 1)} declared"
    unpriced = f", {m['unpriced']} tensors of unknown size" if m["unpriced"] else ""
    return (f"{label}: {declared}, {m['mtp_tensors']} MTP tensors ({m['mtp_bytes'] / 2**30:.3f} of "
            f"{m['bytes'] / 2**30:.3f} GiB{unpriced})  {m['path']}")


def describe(report):
    lines = [_line("model", report["model"])]
    if report["parent"]:
        lines.append(_line("parent", report["parent"]))
    if report["size"] and None not in report["size"].values():
        lines.append(f"size against the parent: {100 * report['size']['ratio']:.1f}%, and "
                     f"{100 * report['size']['ratio_without_mtp']:.1f}% with MTP left out on both sides")
    lines += [f"{f['kind']}: {f['detail']}" for f in report["findings"]]
    lines += [f"note: {note}" for note in report["notes"]]
    return "\n".join(lines)
