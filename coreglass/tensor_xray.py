"""Inspect HF weight headers and compare small decoded tensor prefixes.

Adapts tensor-xray (jacksonjp0311-gif/tensor-xray, d564988): Safetensors
header/offset reads and NumPy BF16, Q4_0, Q4_K and Q8_0 decoding. The HTTP reader
requires exact partial responses, and GGUF indexing does not prefetch payloads.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import struct
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from posixpath import dirname, join
from urllib.parse import quote

from . import airgap, model_stats

SCHEMA = "coreglass/tensor-xray/v1"
DEFAULT_SAMPLE = 4096
MAX_SAMPLE = 65536
_HEADER_LIMIT = 64 << 20
_INDEX_LIMIT = 8 << 20
_INDEX_SUFFIX = ".safetensors.index.json"
_SPAN = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
_REPO_SEGMENT = re.compile(r"[\w.-]+", re.ASCII)
_SAFE_DTYPES = {
    "F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": "<u2", "BOOL": "?",
    "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1",
    "U64": "<u8", "U32": "<u4", "U16": "<u2", "U8": "u1",
}
_GGML_SAMPLE_BYTES = {"Q4_0": 18, "Q8_0": 34, "Q4_K": 144}
_GGUF_SAMPLES = {"F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64"} | _GGML_SAMPLE_BYTES.keys()


def _hf_url(repo, revision, file):
    parts = repo.split("/")
    if len(parts) != 2 or any(part in (".", "..") or not _REPO_SEGMENT.fullmatch(part) for part in parts):
        raise ValueError("expected a Hugging Face repo as OWNER/REPO")
    if not revision or revision in (".", "..") or any(part in ("", ".", "..") for part in file.split("/")):
        raise ValueError("expected a revision and a repo-relative weight filename")
    return f"https://huggingface.co/{repo}/resolve/{quote(revision, safe='')}/{quote(file)}"


def _request(url, **headers):
    airgap.guard(url)
    request = urllib.request.Request(url, headers={
        "Accept-Encoding": "identity", "User-Agent": "coreglass tensor-xray", **headers,
    })
    if token := os.environ.get("HF_TOKEN"):
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return request


class _RangeFile:
    def __init__(self, url, name):
        self.url, self.name = url, name
        self.size = self.etag = None
        self.requests = self.bytes = 0

    def read(self, start, end):
        """Read [start, end), never consume a non-range response body."""
        if self.size is not None and end > self.size:
            raise ValueError(f"{self.name}: range is past end of file")
        request = _request(self.url, Range=f"bytes={start}-{end - 1}")
        try:
            with airgap.open(request, timeout=30) as response:
                span = _SPAN.fullmatch(response.headers.get("Content-Range", ""))
                if response.status != 206 or span is None:
                    raise ValueError(f"{self.name}: expected HTTP 206 with Content-Range, got {response.status}")
                first, last, size = map(int, span.groups())
                if (first, last) != (start, end - 1) or end > size or (start == 0 and end == size):
                    raise ValueError(f"{self.name}: unexpected Content-Range {span[0]}")
                etag = response.headers.get("ETag")
                if (self.size is not None and size != self.size) or (self.etag and etag and etag != self.etag):
                    raise ValueError(f"{self.name}: file changed between ranges; use a commit revision")
                data = response.read(end - start)
        except urllib.error.HTTPError as exc:
            exc.close()
            raise ValueError(f"{self.name}: HTTP {exc.code} serving range {start}-{end - 1}") from None
        except http.client.HTTPException as exc:
            raise ValueError(f"{self.name}: could not read range {start}-{end - 1}: {exc}") from None
        if len(data) != end - start:
            raise ValueError(f"{self.name}: short range response")
        self.size, self.etag = size, etag or self.etag
        self.requests += 1
        self.bytes += len(data)
        return data


class _Header:
    """GGUF cursor with read-ahead only where the format guarantees header bytes."""

    def __init__(self, source):
        self.source, self.pos = source, 0
        self.data = bytearray()

    def ensure(self, end):
        if end > _HEADER_LIMIT:
            raise ValueError(f"{self.source.name}: header exceeds {_HEADER_LIMIT} bytes")
        if end > len(self.data):
            self.data.extend(self.source.read(len(self.data), end))

    def hint(self, minimum):
        if len(self.data) - self.pos < min(4096, minimum // 2):
            self.ensure(self.pos + min(minimum, 256 << 10))

    def take(self, count):
        start = self.pos
        self.ensure(start + count)
        self.pos += count
        return self.data[start:self.pos]

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))

    def string(self):
        (length,) = self.unpack("<Q")
        return self.take(length).decode("utf-8")

    def value(self, kind):
        if kind == 8:
            return self.string()
        if kind == 9:
            item, count = self.unpack("<IQ")
            if item == 8:
                values = []
                for left in range(count, 0, -1):
                    self.hint(8 * left)  # remaining strings contain at least their length prefixes
                    values.append(self.string())
                return values
            if item in model_stats._GGUF_SCALARS:
                fmt, size = model_stats._GGUF_SCALARS[item]
                return [bool(v) if item == 7 else v for (v,) in struct.iter_unpack(fmt, self.take(size * count))]
            raise ValueError(f"{self.source.name}: unsupported GGUF metadata array type {item}")
        if kind not in model_stats._GGUF_SCALARS:
            raise ValueError(f"{self.source.name}: unsupported GGUF metadata type {kind}")
        (value,) = self.unpack(model_stats._GGUF_SCALARS[kind][0])
        return bool(value) if kind == 7 else value


@dataclass(frozen=True)
class _Tensor:
    shape: tuple[int, ...]
    dtype: str
    offset: int
    size: int | None
    block: int = 1

    @property
    def elements(self):
        return math.prod(self.shape)

    def layout(self):
        return {"shape": list(self.shape), "dtype": self.dtype}


def _safetensors(source):
    (length,) = struct.unpack("<Q", source.read(0, 8))
    if not 0 < length <= _HEADER_LIMIT:
        raise ValueError(f"{source.name}: invalid Safetensors header length {length}")
    start = 8 + length
    try:
        metadata = json.loads(source.read(8, start))
        sidecar = metadata.pop("__metadata__", {})
        if not isinstance(sidecar, dict):
            raise TypeError("expected a Safetensors metadata object")
        tensors = {}
        for name, entry in metadata.items():
            lo, hi = entry["data_offsets"]
            shape, dtype = tuple(entry["shape"]), entry["dtype"]
            if not 0 <= lo <= hi <= source.size - start or any(n < 0 for n in shape):
                raise ValueError(f"{source.name}: invalid tensor offset or shape for {name}")
            tensors[name] = _Tensor(shape, dtype, start + lo, hi - lo)
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"{source.name}: malformed Safetensors header: {exc}") from exc
    return sidecar, tensors


def _gguf(source):
    header = _Header(source)
    magic, version, tensor_count, kv_count = header.unpack("<4sIQQ")
    if magic != b"GGUF" or version not in (2, 3):
        raise ValueError(f"{source.name}: expected little-endian GGUF v2/v3")
    metadata = {}
    for left in range(kv_count, 0, -1):
        header.hint(left * 13 + tensor_count * 24)
        key = header.string()
        (kind,) = header.unpack("<I")
        metadata[key] = header.value(kind)
    rows = []
    for left in range(tensor_count, 0, -1):
        header.hint(left * 24)
        name = header.string()
        (ndims,) = header.unpack("<I")
        if not 1 <= ndims <= 4:
            raise ValueError(f"{source.name}: invalid GGUF dimension count for {name}")
        dims = header.unpack(f"<{ndims}Q")
        type_id, offset = header.unpack("<IQ")
        rows.append((name, dims, type_id, offset))
    alignment = metadata.get("general.alignment", 32)
    if not isinstance(alignment, int) or alignment <= 0:
        raise ValueError(f"{source.name}: invalid GGUF alignment")
    start = header.pos + (-header.pos % alignment)
    tensors = {}
    for name, dims, type_id, offset in rows:
        # The current Q8_1 block stores two fp16 scalars, not two fp32 scalars.
        dtype, block, block_bytes = (("Q8_1", 32, 36) if type_id == 9 else
                                     model_stats.GGML_TYPES.get(type_id, (f"UNKNOWN_{type_id}", 1, 0)))
        if dims[0] % block:
            raise ValueError(f"{source.name}: {name} does not contain whole {dtype} blocks per row")
        size = math.prod(dims) // block * block_bytes if block_bytes else None
        if start + offset + (size or 0) > source.size:
            raise ValueError(f"{source.name}: {name} runs past end of file")
        tensors[name] = _Tensor(dims[::-1], dtype, start + offset, size, block)
    return metadata, tensors


def _index(repo, revision, file):
    request = _request(_hf_url(repo, revision, file))
    try:
        with airgap.open(request, timeout=30) as response:
            data = response.read(_INDEX_LIMIT + 1)
        if len(data) > _INDEX_LIMIT:
            raise ValueError(f"index exceeds {_INDEX_LIMIT} bytes")
        index = json.loads(data)
        weight_map = index["weight_map"]
        metadata = index.get("metadata", {})
        if not isinstance(weight_map, dict) or not weight_map or not isinstance(metadata, dict):
            raise ValueError("expected a nonempty weight_map and optional metadata object")
    except urllib.error.HTTPError as exc:
        exc.close()
        raise ValueError(f"{file}: HTTP {exc.code} serving index") from None
    except (http.client.HTTPException, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{file}: invalid Safetensors index: {exc}") from exc

    names_by_file = defaultdict(list)
    for name, shard in weight_map.items():
        if (not isinstance(shard, str) or not shard.lower().endswith(".safetensors")
                or any(part in ("", ".", "..") for part in shard.split("/"))):
            raise ValueError(f"{file}: invalid Safetensors shard path for {name!r}")
        names_by_file[join(dirname(file), shard)].append(name)
    return metadata, names_by_file, len(data)


@dataclass
class _Artifact:
    sources: list[_RangeFile]
    tensors: dict[str, tuple[_RangeFile, _Tensor]]
    metadata: dict
    summary: dict

    def count_bytes(self):
        self.summary.update(
            range_requests=sum(source.requests for source in self.sources),
            bytes_fetched=sum(source.bytes for source in self.sources) + self.summary.get("index_bytes", 0),
        )


def _artifact(repo, revision, file):
    indexed = file.lower().endswith(_INDEX_SUFFIX)
    kind = "safetensors" if indexed else file.rsplit(".", 1)[-1].lower()
    if kind not in {"safetensors", "gguf"}:
        raise ValueError("expected a .safetensors file, .safetensors.index.json index or .gguf file")
    metadata, names_by_file, index_bytes = _index(repo, revision, file) if indexed else ({}, {file: None}, 0)
    sources, tensors = [], {}
    for path, names in names_by_file.items():
        source = _RangeFile(_hf_url(repo, revision, path), path)
        sources.append(source)
        file_metadata, entries = (_gguf if kind == "gguf" else _safetensors)(source)
        if names is None:
            metadata = file_metadata
            names = entries.keys()
        elif missing := [name for name in names if name not in entries]:
            raise ValueError(f"{file}: missing tensors in {path}: {', '.join(missing)}")
        tensors.update((name, (source, entries[name])) for name in names)

    summary = {"repo": repo, "revision": revision, "file": file, "format": kind,
               "file_bytes": sum(source.size for source in sources), "header_bytes": sum(source.bytes for source in sources),
               "metadata_keys": sorted(metadata), "tensors": {name: t.layout() for name, (_, t) in tensors.items()}}
    if indexed:
        summary.update(index_bytes=index_bytes, shards=list(names_by_file))
    return _Artifact(sources, tensors, metadata, summary)


def _sample(source, tensor, kind, count, np):
    dtype, elements = tensor.dtype, tensor.elements
    if dtype not in (_GGUF_SAMPLES if kind == "gguf" else _SAFE_DTYPES):
        raise ValueError(f"{source.name}: header is readable, but {dtype} sampling is not supported")
    width = _GGML_SAMPLE_BYTES[dtype] if tensor.block > 1 else np.dtype(_SAFE_DTYPES[dtype]).itemsize
    if tensor.size != elements // tensor.block * width:
        raise ValueError(f"{source.name}: tensor byte count does not match shape and dtype")
    raw = source.read(tensor.offset, tensor.offset + count // tensor.block * width)
    if tensor.block != 1:
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, width)
        if dtype == "Q4_K":
            d, dmin = blocks[:, :4].copy().view("<f2").astype(np.float64).T
            packed = blocks[:, 4:16]
            scales = np.concatenate((packed[:, :4] & 63, (packed[:, 8:12] & 15) | (packed[:, :4] >> 6) << 4), axis=1)
            mins = np.concatenate((packed[:, 4:8] & 63, (packed[:, 8:12] >> 4) | (packed[:, 4:8] >> 6) << 4), axis=1)
            packed_codes = blocks[:, 16:].reshape(-1, 4, 32)
            codes = np.stack((packed_codes & 15, packed_codes >> 4), axis=2).reshape(-1, 8, 32)
            return ((d[:, None] * scales)[:, :, None] * codes - (dmin[:, None] * mins)[:, :, None]).ravel(), len(raw)
        scale = blocks[:, :2].copy().view("<f2").astype(np.float64)
        codes = blocks[:, 2:]
        if dtype == "Q4_0":
            codes = np.concatenate((codes & 15, codes >> 4), axis=1).astype(np.int16) - 8
        else:
            codes = codes.view(np.int8)
        return (codes * scale).ravel(), len(raw)
    values = np.frombuffer(raw, dtype=_SAFE_DTYPES[dtype])
    if dtype == "BF16":
        values = (values.astype(np.uint32) << 16).view(np.float32)
    return values.astype(np.float64), len(raw)


def _stats(values, np):
    finite = values[np.isfinite(values)]
    stats = {"values": int(values.size), "finite": int(finite.size), "min": None, "max": None,
             "mean": None, "rms": None}
    if finite.size:
        minimum, maximum = float(finite.min()), float(finite.max())
        scale = max(abs(minimum), abs(maximum)) or 1.0
        norm = finite / scale
        stats.update(min=minimum, max=maximum, mean=float(norm.mean()) * scale,
                     rms=float(np.sqrt(np.mean(norm * norm))) * scale)
    return stats


def inspect(repo, file, *, revision="main", against=None, against_repo=None, against_file=None,
            tensor=None, against_tensor=None, sample_values=DEFAULT_SAMPLE):
    """Produce header inventory/diff and optional same-shape prefix statistics."""
    if not 1 <= sample_values <= MAX_SAMPLE:
        raise ValueError(f"sample_values must be between 1 and {MAX_SAMPLE}")
    if against is None and any(option is not None for option in (against_repo, against_file, against_tensor)):
        raise ValueError("alternate repo, file or tensor requires --against")
    if against_tensor is not None and tensor is None:
        raise ValueError("--against-tensor requires --tensor")
    left = _artifact(repo, revision, file)
    right = None if against is None else _artifact(against_repo or repo, against, against_file or file)
    report = {"schema": SCHEMA, "ok": True, "prov": "measured", "source": left.summary}
    if right:
        report["against"] = right.summary
        a, b = left.summary["tensors"], right.summary["tensors"]
        m, n = left.metadata, right.metadata
        report["header_diff"] = {
            "tensors_added": sorted(b.keys() - a.keys()), "tensors_removed": sorted(a.keys() - b.keys()),
            "tensors_changed": sorted(k for k in a.keys() & b.keys() if a[k] != b[k]),
            "metadata_added": sorted(n.keys() - m.keys()), "metadata_removed": sorted(m.keys() - n.keys()),
            "metadata_changed": sorted(k for k in m.keys() & n.keys() if m[k] != n[k]),
        }
    if tensor is not None:
        try:
            import numpy as np
        except ImportError:
            raise ValueError("tensor sampling needs NumPy: install 'coreglass[tensor-xray]' or use header-only mode") from None
        sides = [(left, tensor)] + ([(right, against_tensor or tensor)] if right else [])
        picked = []
        for artifact, name in sides:
            if name not in artifact.tensors:
                raise ValueError(f"{artifact.summary['file']}: tensor {name!r} not found")
            source, chosen = artifact.tensors[name]
            other_data = any(k != name and s is source and t.elements for k, (s, t) in artifact.tensors.items())
            limit = chosen.elements if other_data else chosen.elements - 1
            picked.append((source, chosen, artifact.summary, name, limit))
        if right and picked[0][1].shape != picked[1][1].shape:
            raise ValueError("sampled tensors must have the same shape")
        step = math.lcm(*(t.block for _, t, _, _, _ in picked))
        count = min(sample_values, *(limit for _, _, _, _, limit in picked)) // step * step
        if count <= 0:
            raise ValueError(f"no partial sample fits: the prefix must contain a whole block of {step} values")
        samples = []
        for source, info, summary, name, _ in picked:
            values, size = _sample(source, info, summary["format"], count, np)
            summary["sample"] = {"tensor": name, "offset": info.offset, "bytes": size, **_stats(values, np)}
            if "shards" in summary:
                summary["sample"]["file"] = source.name
            samples.append(values)
        if right:
            a, b = samples
            valid = np.isfinite(a) & np.isfinite(b)
            report["sample_diff"] = _stats(b[valid] - a[valid], np) | {"compared_prefix_values": count}
    left.count_bytes()
    if right:
        right.count_bytes()
    return report


def describe(report):
    lines = []
    for key in ("source", "against"):
        if key not in report:
            continue
        item = report[key]
        index = f" and a {item['index_bytes']:,}-byte index" if "index_bytes" in item else ""
        lines.append(f"{item['repo']}@{item['revision']}/{item['file']}: {len(item['tensors'])} tensors, "
                     f"{len(item['metadata_keys'])} metadata keys; {item['bytes_fetched']:,} bytes from "
                     f"{item['range_requests']} range requests{index}")
        if sample := item.get("sample"):
            where = f" in {sample['file']}" if "file" in sample else ""
            lines.append(f"  {sample['tensor']}{where}: first {sample['values']} values ({sample['finite']} finite), "
                         f"min {sample['min']}, max {sample['max']}, mean {sample['mean']}, RMS {sample['rms']}")
    if diff := report.get("header_diff"):
        lines.append("Header diff: " + ", ".join(f"{len(names)} {key.replace('_', ' ')}" for key, names in diff.items()))
    if delta := report.get("sample_diff"):
        lines.append(f"Sample diff (against − source): {delta['finite']}/{delta['compared_prefix_values']} finite "
                     f"pairs, RMS {delta['rms']}; not a full-weight comparison")
    return "\n".join(lines)
