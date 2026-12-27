"""Header-only LiteRT-LM inspection. No runtime, model payloads or network access.

Wire layout: google-ai-edge/LiteRT-LM, schema/core/litertlm_header{.h,_schema.fbs}.
Offsets in the prefix and SectionObject are absolute; FlatBuffer offsets are not.
"""

import math
import os
import re
import struct

SCHEMA = "coreglass/litertlm/v1"
_MAGIC = b"LITERTLM"
_PREFIX = struct.Struct("<8sIII4xQ")
_BLOCK = 16 * 1024
_TYPES = (
    "NONE", "GenericBinaryData", "Deprecated", "TFLiteModel", "SP_Tokenizer",
    "LlmMetadataProto", "HF_Tokenizer_Zlib", "TFLiteWeights", "EmbeddingMetadataProto",
    "ExecutorMetadataProto", "Text2SpeechMetadataProto", "Speech2TextMetadataProto",
    "Text2ImageMetadataProto", "Any2AnyMetadataProto",
)
# VData union tags, in schema order. Each value lives in a one-field table.
_SCALARS = (None, "B", "b", "H", "h", "I", "i", "f", "?", "string", "Q", "q", "d")


def is_bundle(path):
    # Never fall through to text parsing for a damaged multi-GB model.
    if path.suffix.lower() == ".litertlm":
        return True
    with path.open("rb") as stream:
        return stream.read(8) == _MAGIC


class _Header:
    """Read only the tables, strings and vectors used in LiteRTLMMetaData."""

    def __init__(self, data):
        self.data = data
        # Bound work even if many offsets alias the same vector or long string.
        self.remaining = 4 * _BLOCK

    def read(self, pos, fmt="I"):
        if pos < 0 or pos + struct.calcsize("<" + fmt) > len(self.data):
            raise ValueError("LiteRT-LM offset outside header")
        return struct.unpack_from("<" + fmt, self.data, pos)[0]

    def ref(self, pos):
        offset = self.read(pos)
        if not offset or pos + offset >= len(self.data):
            raise ValueError("invalid LiteRT-LM reference")
        return pos + offset

    def field(self, table, slot, fmt=None, *, required=False):
        vtable = table - self.read(table, "i")  # shared vtables can follow a table
        length = self.read(vtable, "H")
        entry = 4 + 2 * slot
        if length < 4 or length % 2 or vtable + length > len(self.data):
            raise ValueError("invalid LiteRT-LM vtable")
        offset = self.read(vtable + entry, "H") if entry < length else 0
        if not offset:
            if required:
                raise ValueError("missing LiteRT-LM header field")
            return 0 if fmt else None
        if offset < 4 or offset + struct.calcsize("<" + (fmt or "I")) > self.read(vtable + 2, "H"):
            raise ValueError("invalid LiteRT-LM field offset")
        return self.read(table + offset, fmt) if fmt else self.ref(table + offset)

    def vector(self, pos):
        if pos is None:
            return
        count = self.read(pos)
        self.remaining -= count * 4
        if self.remaining < 0 or pos + 4 + 4 * count > len(self.data):
            raise ValueError("invalid LiteRT-LM vector size")
        for i in range(count):
            yield self.ref(pos + 4 + 4 * i)

    def string(self, pos):
        size = self.read(pos)
        self.remaining -= size
        end = pos + 4 + size
        if self.remaining < 0 or self.read(end, "B") != 0:
            raise ValueError("invalid LiteRT-LM string")
        return self.data[pos + 4:end].decode("utf-8")

    def metadata(self, pos):
        result = {}
        for pair in self.vector(pos):
            key = self.string(self.field(pair, 0, required=True))
            tag = self.field(pair, 1, "B")
            value = self.field(pair, 2, required=True)
            if not 0 < tag < len(_SCALARS):
                raise ValueError(f"unsupported LiteRT-LM metadata tag {tag}")
            fmt = _SCALARS[tag]
            if fmt == "string":
                item = self.string(self.field(value, 0, required=True))
            else:
                item = self.field(value, 0, fmt)
                if fmt == "?":
                    item = bool(item)
            result[key] = item
        return result

    def unpack(self):
        root = self.ref(0)
        system = self.field(root, 0)
        metadata = self.metadata(self.field(system, 0, required=True)) if system else {}
        directory = self.field(root, 1, required=True)
        sections = []
        for table in self.vector(self.field(directory, 0, required=True)):
            tag = self.field(table, 3, "B")
            sections.append({
                "data_type": _TYPES[tag] if tag < len(_TYPES) else f"unknown:{tag}",
                "begin_offset": self.field(table, 1, "Q"), "end_offset": self.field(table, 2, "Q"),
                "items": self.metadata(self.field(table, 0)),
            })
        return metadata, sections


def read_header(path):
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        prefix = stream.read(_PREFIX.size)
        if len(prefix) != _PREFIX.size:
            raise ValueError("truncated LiteRT-LM prefix")
        magic, major, minor, patch, end = _PREFIX.unpack(prefix)
        if magic != _MAGIC or major != 1:
            raise ValueError("expected LITERTLM magic and major version 1")
        if not _PREFIX.size < end <= min(size, _BLOCK):
            raise ValueError("invalid LiteRT-LM header length")
        data = stream.read(end - _PREFIX.size)
        if len(data) != end - _PREFIX.size:
            raise ValueError("truncated LiteRT-LM header")
        metadata, sections = _Header(data).unpack()
    return {"schema": SCHEMA, "version": f"{major}.{minor}.{patch}", "file_bytes": size,
            "header_bytes": end, "system_metadata": metadata, "sections": sections}


# KamilPyc/gemma-4-E4B-it-coreai recipe/{compile2,add_vision}.py: only the
# decoder and MTP drafter are compiled for Core AI. Word tables live on host.
_PARTITIONS = {
    "prefill_decode": "text_decoder", "embedder": "text_support",
    "per_layer_embedder": "text_support", "aux": "text_support",
    "mtp_drafter": "drafter", "mtp_aux": "drafter",
    "vision_encoder": "vision", "vision_adapter": "vision", "end_of_vision": "vision",
}


def _metadata(items):
    if not isinstance(items, dict) or any(
        not isinstance(v, (str, int, float)) or isinstance(v, float) and not math.isfinite(v)
        for v in items.values()
    ):
        raise ValueError("expected scalar LiteRT-LM metadata")
    return items


def _integer(value):
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError("expected an unsigned LiteRT-LM byte count")
    return value


def inspect(header):
    """Validate a decoded header or portable receipt and recompute all budgets."""
    if not re.fullmatch(r"1\.\d+\.\d+", str(header.get("version"))):
        raise ValueError("expected a LiteRT-LM v1 header")
    size = _integer(header.get("file_bytes"))
    end = _integer(header.get("header_bytes"))
    if not _PREFIX.size < end <= min(_BLOCK, size):
        raise ValueError("invalid LiteRT-LM header length")
    sections = header.get("sections")
    if not isinstance(sections, list) or not sections:
        raise ValueError("missing LiteRT-LM sections")
    budgets = dict.fromkeys(("text_decoder", "drafter", "vision", "text_support", "other"), 0)
    ane = 0
    rows = []
    for section in sections:
        if not isinstance(section, dict) or not isinstance(section.get("data_type"), str) or not section["data_type"]:
            raise ValueError("invalid LiteRT-LM section")
        begin = _integer(section.get("begin_offset"))
        previous, end = end, _integer(section.get("end_offset"))
        if not previous <= begin <= end <= size:
            raise ValueError("overlapping or out-of-bounds LiteRT-LM section")
        if begin % _BLOCK:
            raise ValueError("unaligned LiteRT-LM section")
        items = _metadata(section.get("items", {}))
        model = str(items.get("model_type", "")).lower().removeprefix("tf_lite_")
        if section["data_type"] not in ("TFLiteModel", "TFLiteWeights"):
            model = ""
        partition = _PARTITIONS.get(model, "other")
        length = end - begin
        budgets[partition] += length
        backend = str(items.get("backend_constraint", "")).lower()
        if model in ("prefill_decode", "mtp_drafter") and backend in ("", "npu", "ane", "coreai"):
            ane += length
        rows.append({"data_type": section["data_type"], "items": items, "begin_offset": begin,
                     "end_offset": end, "bytes": length, "partition": partition})

    resident = header.get("ane_resident_bytes")
    if resident is not None:
        _integer(resident)
    rates = header.get("drafter_tok_s")
    speedup = None
    if rates is not None:
        if not isinstance(rates, list) or len(rates) != 2 or not all(
            type(v) in (int, float) and math.isfinite(v) and v > 0 for v in rates
        ):
            raise ValueError("drafter tok/s requires two finite positive rates (off, on)")
        speedup = rates[1] / rates[0]
        if not math.isfinite(speedup) or not speedup:
            raise ValueError("drafter speedup out of range")

    return {
        "schema": SCHEMA, "version": header.get("version"), "file_bytes": size,
        "header_bytes": header["header_bytes"], "system_metadata": _metadata(header.get("system_metadata", {})),
        "sections": rows, "partition_bytes": budgets,
        "padding_bytes": size - header["header_bytes"] - sum(budgets.values()),
        "ane_payload_bytes": ane or None, "ane_payload_fraction": ane / size if ane else None,
        "ane_resident_bytes": resident, "ane_resident_to_file": resident / size if resident is not None else None,
        "drafter_tok_s": rates, "drafter_speedup": speedup,
    }
