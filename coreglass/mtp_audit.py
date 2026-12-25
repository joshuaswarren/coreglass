"""mtp-audit: is the multi-token-prediction (MTP) head there, is it the published one, and will the server draft with it?
(Workbooks #333 and #338)

Pruning, merging and fine-tuning tools often load a model with a class that ignores its MTP tensors and save it without
them. The output still answers correctly, so nothing fails: speculative decoding is just gone, or the loader stops on a
config that promises a head. Exports that also set the MTP layer count to 0 leave no trace in the file itself, so
``--parent`` compares with the original. It also gives the size without MTP on both sides, because a dropped head makes
the export look like a better compression than it is.

That part reads headers and ``config.json`` only, never tensor data. Heads are found by name (``mtp``, ``nextn``) or, as
in DeepSeek-V3 and GLM checkpoints, as decoder layers numbered after ``num_hidden_layers``. That a head is present does
not mean it works.

``--url`` reads a GGUF file where it was published, with HTTP Range requests: the header, and the first bytes of some
tensors of the head block (``blk.40.*`` in Qwen4-35B-A3B). From those comes a fingerprint of the head. With a local file
too, the two fingerprints say whether the local head is the published one, without a download and without hashing the
file. All requests together get ``--budget-s`` seconds, 1 by default. A fingerprint covers the names, types and shapes of
all head tensors and the bytes that were sampled. Bytes outside the samples are not read, so equal fingerprints do not
prove equal files.

``--server-cmd`` checks a llama-server command line against the head. It is modeled from the command, nothing runs:

- without ``--spec-type draft-mtp`` the server does not draft with the head that the file carries;
- ``--cpu-moe`` and ``--n-cpu-moe N`` keep expert weights on the CPU by a pattern that names no block, or the first N
  blocks. The head is the last block and has experts too, so its drafts then run from system memory. An ``-ot`` override
  for the head helps only when it comes first: the first override that matches a tensor wins. The server reads its
  environment before its options, so ``LLAMA_ARG_CPU_MOE=1`` comes ahead of every ``-ot``.
"""

import hashlib
import http.client
import json
import re
import shlex
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from . import airgap, float_audit, model_stats
from .weight_axes import _TOKEN_SPLIT, _header_tensors

SCHEMA = "coreglass/mtp-audit/v1"
INDEX = "model.safetensors.index.json"
COUNT_KEYS = ("num_nextn_predict_layers", "num_mtp_layers", "mtp_num_hidden_layers", "n_mtp_layers", "nextn_predict_layers")
_HEAD = {"mtp", "nextn"}
# Anchored, so that a vision tower with more layers than the text model is not taken for a head.
_LAYER = re.compile(r"(?:model\.)?(?:language_model\.)?(?:model\.)?layers\.(\d+)\.")
_BLOCK = re.compile(r"mtp(?:_\w+)?\.(?:\w+\.)??(\d+)\.")
_SPLIT_GGUF = re.compile(r"-\d{5}-of-(\d{5})\.gguf$")

BUDGET_S = 1.0  # seconds that all requests to --url get together
_HUB = ("huggingface.co", "www.huggingface.co", "hf.co")
SAMPLES = 8  # head tensors of which bytes are read
SAMPLE_BYTES = 64 << 10  # bytes read at the start of each
SHARDS_MAX = 64  # parts of a split file that are read from a server
_FETCHERS = 8  # requests at a time
_CHUNK = 1 << 16

# What llama-server does with these options, from common/arg.cpp, common/speculative.cpp and docs/speculative.md of
# ggml-org/llama.cpp and from discussion #33910 there (build b13024). A build that differs needs other constants here.
MTP_TYPE = "draft-mtp"  # --spec-type draft-mtp: "Use Multi Token Prediction (MTP) heads from the main model"
EXPERTS = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps"  # what --cpu-moe sends to the CPU; --n-cpu-moe N adds blk\.I in front
DENSE = r"\.ffn_(up|down|gate)\."  # what --n-cpu-ffn N sends there, with the same in front
_VALUE_OPTIONS = {
    "spec": ("--spec-type",),
    "model": ("-m", "--model"),
    "repo": ("-hf", "-hfr", "--hf-repo"),
    "draft": ("-md", "--model-draft", "--spec-draft-model", "-hfd", "-hfrd", "--hf-repo-draft", "--spec-draft-hf"),
    "override": ("-ot", "--override-tensor"),
    "n-cpu-moe": ("-ncmoe", "--n-cpu-moe"),
    "n-cpu-ffn": ("-ncffn", "--n-cpu-ffn"),
    "n-cpu-moe-draft": ("-ncmoed", "--n-cpu-moe-draft", "--spec-draft-n-cpu-moe", "--spec-draft-ncmoe"),
    "gpu-layers": ("-ngl", "--gpu-layers", "--n-gpu-layers"),
    "device": ("-dev", "--device"),
}
_FLAG_OPTIONS = {
    "cpu-moe": ("-cmoe", "--cpu-moe"),
    "cpu-moe-draft": ("-cmoed", "--cpu-moe-draft", "--spec-draft-cpu-moe"),
    "spec-default": ("--spec-default",),
}
_KIND = {name: (kind, takes) for table, takes in ((_VALUE_OPTIONS, True), (_FLAG_OPTIONS, False))
         for kind, names in table.items() for name in names}
# In the order in which llama-server reads them, which is before all options of the command.
_ENV = {"LLAMA_ARG_OVERRIDE_TENSOR": "override", "LLAMA_ARG_CPU_MOE": "cpu-moe", "LLAMA_ARG_N_CPU_MOE": "n-cpu-moe",
        "LLAMA_ARG_N_CPU_FFN": "n-cpu-ffn", "LLAMA_ARG_N_GPU_LAYERS": "gpu-layers", "LLAMA_ARG_DEVICE": "device",
        "LLAMA_ARG_MODEL": "model",
        "LLAMA_ARG_HF_REPO": "repo", "LLAMA_ARG_SPEC_DRAFT_HF_REPO": "draft",
        "LLAMA_ARG_SPEC_DRAFT_CPU_MOE": "cpu-moe-draft", "LLAMA_ARG_SPEC_DRAFT_N_CPU_MOE": "n-cpu-moe-draft",
        "LLAMA_ARG_SPEC_DRAFT_MODEL": "draft", "LLAMA_ARG_SPEC_TYPE": "spec"}
_TRUE = {"on", "enabled", "true", "1"}  # what sets a variable of an option that takes no value
SPEC_DEFAULT = "ngram-mod"  # the type that --spec-default adds
_ASSIGNMENT = re.compile(r"(?:-e|--env=)?([A-Za-z_]\w*)=(.*)", re.DOTALL)  # the two prefixes are those of docker run
_OPERATOR = re.compile(r"""'[^']*'|"(?:\\.|[^"\\])*"|\\.|([<>&|;()]+)""", re.DOTALL)  # of a shell, outside quotes
_SERVER = re.compile(r"(?:llama-server(?:\.exe)?|llama\.cpp:server[\w.-]*)$", re.IGNORECASE)  # the program, or its image
_NAMES = (["--name"], ["--hostname"], ["-h"])  # options of docker run whose value is often "llama-server"
_HEX = re.compile(r"[0-9a-fA-F]{8,64}")

_now = time.monotonic


def _is_head(text):
    return bool(_HEAD & set(_TOKEN_SPLIT.split(text.lower())))


def _layers(key, value, where):
    """How many MTP layers the field `key` declares."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{where}: {key} must be a whole number, got {value!r}")
    return value


def _config(config, where):
    """(declared MTP layers or None, every field about MTP, decoder layers) of a config.json, also one level down."""
    declared, fields = None, {}
    parts = {"": config, **{f"{key}.": value for key, value in config.items() if isinstance(value, dict)}}
    for prefix, part in parts.items():
        for key, value in part.items():
            if key in COUNT_KEYS and value is not None:
                declared = max(declared or 0, _layers(prefix + key, value, where))
            if _is_head(key) and value is not None:
                fields[prefix + key] = value
    counts = [parts.get(prefix, {}).get("num_hidden_layers") for prefix in ("", "text_config.", "language_config.")]
    return declared, fields, next((count for count in counts if isinstance(count, int)), None)


def _measure(tensors):
    """Totals of (is_head, block or None, bytes or None) rows."""
    head = [(block, size) for is_head, block, size in tensors if is_head]
    blocks = {block for block, _ in head if block is not None}
    return {"tensors": len(tensors), "bytes": sum(size or 0 for _, _, size in tensors),
            "unpriced": sum(size is None for _, _, size in tensors),
            "mtp_tensors": len(head), "mtp_bytes": sum(size or 0 for _, size in head),
            "mtp_layers": len(blocks), "mtp_blocks": sorted(blocks, key=lambda block: (len(block), block))}


def _gguf_found(headers, where, block=None):
    """(what the parsed headers of a GGUF file and its parts declare and hold, the tensors of the head)."""
    metadata = headers[0]["metadata"]
    fields = {key: value for key, value in metadata.items() if _is_head(key)}
    declared = max((_layers(key, value, where) for key, value in fields.items() if key.endswith(".nextn_predict_layers")),
                   default=None)
    rows = [(part, t, label, size) for part, header in enumerate(headers)
            for t, (_, label, size) in zip(header["tensors"], _header_tensors(header))]
    # A head is a whole block here: its nextn tensors, and the attention and MLP that share the block number.
    blocks = {t["name"].split(".")[1] for _, t, _, _ in rows if t["name"].startswith("blk.") and _is_head(t["name"])}
    if block is not None:
        blocks.add(str(block))
    tensors, head = [], []
    for part, t, label, size in rows:
        name = t["name"]
        number = name.split(".")[1] if name.startswith("blk.") else None
        is_head = _is_head(name) or number in blocks
        tensors.append((is_head, number, size))
        if is_head:
            head.append({"name": name, "type": label, "dims": t["dims"], "bytes": size, "part": part,
                         "offset": headers[part]["data_start"] + t["offset"]})
    return {"declared": declared, "fields": fields, "listed": 0, **_measure(tensors)}, head


def _gguf_files(path):
    split = _SPLIT_GGUF.search(path.name)
    if not split or not int(split.group(1)):
        return [path]
    stem, count = path.name[:split.start()], int(split.group(1))
    files = [path.with_name(f"{stem}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise ValueError(f"{missing[0]} is missing, so a missing head would prove nothing")
    return files


def _read_files(files):
    def read(windows):
        blobs = []
        for part, offset, length in windows:
            with files[part].open("rb") as f:
                f.seek(offset)
                blobs.append(f.read(length))
        return blobs
    return read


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
        if not isinstance(index, dict) or not all(isinstance(shard, str) for shard in index.values()):
            raise ValueError(f"{folder / INDEX}: no \"weight_map\" that names the file of each tensor")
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


def _load(path, block=None, must_have_block=False):
    """(what a local model declares and holds, its head as {"tensors", "read"} or None when it is no GGUF file)."""
    path = Path(path)
    if not path.exists():
        raise ValueError(f"{path}: no such file or directory")
    try:
        if path.suffix.lower() != ".gguf":
            if block is not None:
                raise ValueError(f"{path}: --block is the number of a GGUF block, and this is no .gguf file")
            return {"path": str(path), **_safetensors(path), "head": None}, None
        files = _gguf_files(path)
        found, head = _gguf_found([model_stats.gguf_header(f) for f in files], path, block)
    except (float_audit.AuditError, model_stats.StatsError) as exc:
        raise ValueError(str(exc)) from exc
    _block_is_there(path, found, block, must_have_block)
    return {"path": str(path), **found, "head": None}, {"tensors": head, "read": _read_files(files)}


def _block_is_there(where, found, block, must):
    if must and block is not None and str(block) not in found["mtp_blocks"]:
        raise ValueError(f"{where}: no tensor of block {block} (blk.{block}.*), so there is nothing to audit as its head")


# -- a file on a server -------------------------------------------------------------------------------------------------

class _Remote:
    """Byte ranges of files on a web server. All requests together get `budget` seconds."""

    def __init__(self, budget):
        self.budget, self.begun = budget, _now()
        self.requests = self.bytes = 0
        self.files, self.lock = {}, threading.Lock()

    def _left(self):
        left = self.budget - (_now() - self.begun)
        if left <= 0:
            raise ValueError(f"the reads from the server took more than {self.budget:g} s ({self.requests} requests and "
                             f"{self.bytes} bytes so far); --budget-s allows more")
        return left

    def get(self, url, start, end):
        """Bytes start to end of the file, both included, or fewer when the file ends before. A read that brings fewer
        than the bytes that its range advertises, or that says the file changed between reads, is refused."""
        file = self.files.get(url, {})
        served_from = file.get("served_from", url)
        airgap.guard(served_from)
        request = urllib.request.Request(served_from,
                                         headers={"Range": f"bytes={start}-{end}", "User-Agent": "coreglass mtp-audit"})
        name, left = _name(url), self._left()
        with self.lock:
            self.requests += 1
        try:
            with urllib.request.urlopen(request, timeout=left) as response:
                if response.status != 206:  # a 200 would be the whole file
                    raise ValueError(f"{name}: the server answered {response.status} to a Range request, not 206, so the "
                                     "file cannot be read in parts")
                span = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", (response.headers.get("Content-Range") or "").strip())
                if not span or int(span[1]) != start or not start <= int(span[2]) <= end:
                    raise ValueError(f"{name}: the server answered with the range {response.headers.get('Content-Range')!r}, "
                                     f"not with bytes {start}-{end}")
                last, size = int(span[2]), None if span[3] == "*" else int(span[3])
                if size is not None and last >= size:
                    raise ValueError(f"{name}: the range ends at byte {last}, past the end of a {size}-byte file")
                want, chunks, got = last - start + 1, [], 0
                while got < want:
                    self._left()
                    chunk = response.read(min(want - got, _CHUNK))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    got += len(chunk)
                    with self.lock:
                        self.bytes += len(chunk)
                if got < want:
                    raise ValueError(f"{name}: the server sent {got} of the {want} bytes of the range bytes {start}-{last}")
                fresh = {"served_from": getattr(response, "url", None) or url, "size": size,
                         "etag": response.headers.get("ETag"), "last_modified": response.headers.get("Last-Modified")}
                with self.lock:
                    previous = self.files.get(url, {})
                    for key in ("size", "etag", "last_modified"):
                        known = previous.get(key)
                        if fresh[key] is None:
                            fresh[key] = known  # a reply without a validator cannot erase an earlier one
                        elif known is not None and known != fresh[key]:
                            raise ValueError(f"{name}: the file changed while it was read ({key} was {known!r}, "
                                             f"then {fresh[key]!r})")
                    if size is None and fresh["size"] is not None and last >= fresh["size"]:
                        raise ValueError(f"{name}: the range ends at byte {last}, past the end of a {fresh['size']}-byte file")
                    # A redirect to a storage server is followed once: later ranges go straight there.
                    self.files[url] = fresh
                return b"".join(chunks)
        except urllib.error.HTTPError as exc:
            raise ValueError(f"{name}: the server answered {exc.code} {exc.reason}") from None
        except TimeoutError:
            self._left()
            raise ValueError(f"{name}: the server did not answer in time") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                self._left()
            raise ValueError(f"{name}: {exc.reason}") from None
        except http.client.HTTPException as exc:  # an address that is none, or an answer that is not HTTP
            raise ValueError(f"{name}: {exc!r}") from None

    def read(self, urls):
        def one(window):
            part, offset, length = window
            return self.get(urls[part], offset, offset + length - 1)
        return lambda windows: _each(one, windows)

    def summary(self, urls):
        seconds = _now() - self.begun
        if seconds > self.budget:
            self._left()
        files = [self.files.get(url, {}) for url in urls]
        sizes = [f.get("size") for f in files]
        return {"url": urls[0], "files": len(urls), "bytes": None if None in sizes else sum(sizes),
                "etag": [f.get("etag") for f in files], "last_modified": [f.get("last_modified") for f in files],
                "requests": self.requests, "bytes_fetched": self.bytes, "seconds": round(seconds, 3), "budget_s": self.budget}


def _each(function, items):
    """function(item) for each item, some at a time. Raises the first error in the order of the items."""
    if len(items) < 2:
        return [function(item) for item in items]
    with ThreadPoolExecutor(min(_FETCHERS, len(items))) as pool:
        return list(pool.map(function, items))


def _name(url):
    return PurePosixPath(urllib.parse.unquote(urllib.parse.urlsplit(url).path)).name or url


def _remote_urls(url):
    """The address of each part of the file."""
    parts = urllib.parse.urlsplit(url)
    if parts.hostname in _HUB:  # /blob/ is the page about a file. A browser shows that address, and people copy it
        parts = parts._replace(path=re.sub(r"^(/[^/]+/[^/]+)/blob/", r"\1/resolve/", parts.path))
        url = urllib.parse.urlunsplit(parts)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"--url {url}: expected an http or https address")
    if not parts.path.lower().endswith(".gguf"):
        raise ValueError(f"--url {url}: expected the address of a .gguf file")
    split = _SPLIT_GGUF.search(parts.path)
    if not split:
        return [url]
    count = int(split.group(1))
    if not 1 <= count <= SHARDS_MAX:
        raise ValueError(f"--url {url}: a file in {count} parts; at most {SHARDS_MAX} are read from a server")
    return [urllib.parse.urlunsplit(parts._replace(path=f"{parts.path[:split.start()]}-{i:05d}-of-{count:05d}.gguf"))
            for i in range(1, count + 1)]


def _remote_header(net, url):
    """The parsed GGUF header behind `url`. Only the bytes that an earlier request did not bring are asked for."""
    name, data, size = PurePosixPath(_name(url)), b"", model_stats._GGUF_HEAD
    while True:
        data += net.get(url, len(data), size - 1)
        try:
            return model_stats._gguf_parse(data, name)
        except RecursionError:
            raise ValueError(f"{name}: GGUF metadata arrays nested too deep") from None
        except struct.error:
            if len(data) < size or size >= model_stats._GGUF_HEAD_MAX:
                raise ValueError(f"{name}: truncated or oversized GGUF header") from None
            size *= 2


def _load_remote(net, url, block, must_have_block):
    urls = _remote_urls(url)
    try:
        found, head = _gguf_found(_each(lambda u: _remote_header(net, u), urls), _name(url), block)
    except model_stats.StatsError as exc:
        raise ValueError(str(exc)) from exc
    _block_is_there(_name(url), found, block, must_have_block)
    return {"path": url, **found, "head": None}, {"tensors": head, "read": net.read(urls)}, urls


# -- the fingerprint of a head ------------------------------------------------------------------------------------------

def _digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def _pick(rows, samples):
    """`samples` of the tensors with a known size, spread evenly over their names."""
    priced = [t for t in rows if t["bytes"]]
    if len(priced) <= samples:
        return priced
    return [priced[round(i * (len(priced) - 1) / (samples - 1))] for i in range(samples)] if samples > 1 else priced[:samples]


def _fingerprint(head, where, samples, window):
    """Names, types and shapes of all tensors of a head, and the first `window` bytes of `samples` of them."""
    rows = sorted(head["tensors"], key=lambda t: t["name"])
    picked = _pick(rows, samples)
    lengths = {t["name"]: min(window, t["bytes"]) for t in picked}
    blobs = head["read"]([(t["part"], t["offset"], lengths[t["name"]]) for t in picked])
    digests = {}
    for t, blob in zip(picked, blobs):
        if len(blob) != lengths[t["name"]]:
            raise ValueError(f"{where}: the file ends inside {t['name']}, so it is not whole")
        digests[t["name"]] = hashlib.sha256(blob).hexdigest()
    layout = [[t["name"], t["type"], t["dims"], t["bytes"]] for t in rows]
    data = [[name, lengths[name], digest] for name, digest in digests.items()]
    return {"tensors": [{"name": t["name"], "type": t["type"], "dims": t["dims"], "bytes": t["bytes"],
                         "sample_bytes": lengths.get(t["name"]), "sample_sha256": digests.get(t["name"])} for t in rows],
            "sampled": len(picked), "sampled_bytes": sum(lengths.values()), "window_bytes": window,
            "layout_sha256": _digest(layout), "data_sha256": _digest(data), "fingerprint": _digest([layout, data])}


def _freshness(mine, theirs):
    """The head of the local file against the head of the published one."""
    here, there = ({t["name"]: t for t in head["tensors"]} for head in (mine, theirs))
    both = sorted(here.keys() & there.keys())
    compared = [name for name in both if here[name]["sample_sha256"] and there[name]["sample_bytes"] == here[name]["sample_bytes"]]
    return {"same": mine["fingerprint"] == theirs["fingerprint"], "compared": len(compared),
            "differ": [name for name in compared if here[name]["sample_sha256"] != there[name]["sample_sha256"]],
            "missing": sorted(there.keys() - here.keys()), "extra": sorted(here.keys() - there.keys()),
            "changed": [name for name in both
                        if any(here[name][key] != there[name][key] for key in ("type", "dims", "bytes"))]}


def _first(names):
    return f"{names[0]}" + (f" and {len(names) - 1} more" if len(names) > 1 else "")


def _stale(fresh, mine, theirs):
    """Why the local head is not the published one, in words."""
    if not mine["tensors"]:
        return f"the published file has an MTP head of {len(theirs['tensors'])} tensors and this file has none"
    parts = [f"{len(names)} {what} ({_first(names)})" for names, what in (
        (fresh["missing"], "of its tensors are not in this file"), (fresh["extra"], "tensors are only in this file"),
        (fresh["changed"], "have another type or shape"),
        (fresh["differ"], f"of the {fresh['compared']} tensors sampled hold other bytes")) if names]
    return "the MTP head of this file is not the published one: " + "; ".join(parts)


# -- a llama-server command line ----------------------------------------------------------------------------------------

_PIECE = re.compile(r"""'[^']*'|"(?:\\.|[^"\\])*"|\\\r?\n|.""", re.DOTALL)
_CONTINUED = re.compile(r"\\(?:(\r?\n)|.)", re.DOTALL)


def _one_line(command):
    """(the command without what a shell takes out before it makes words, how many more commands its lines are).

    A shell takes out a backslash with the line break after it, but not in single quotes, and a comment, which starts
    with a # at the start of a word. shlex keeps the first and cannot tell the second from the # in `a#b`."""
    out, at, between, ended, more = [], 0, True, False, 0
    while at < len(command):
        if command[at] == "#" and between:
            at = (command.find("\n", at) + 1 or len(command) + 1) - 1
            continue
        piece = _PIECE.match(command, at)[0]
        if piece == "\\":  # it takes the next character with it
            piece = command[at:at + 2]
        at += len(piece)
        if piece[0] == "\\" and piece.endswith("\n"):
            continue
        between = piece.isspace()
        if not between:
            more += ended
            ended = False
        elif piece == "\n" and "".join(out).strip():
            ended = True
        out.append(_CONTINUED.sub(lambda m: "" if m[1] else m[0], piece) if piece[0] == '"' else piece)
    return "".join(out), more


def _options(command):
    """(program, [(kind, option or variable as written, value or None)] in the order in which llama-server reads them)."""
    words, env, escapes = _server_words(command)
    seen, i = [("escapes", "", escapes)] if escapes else [], 1
    for name, kind in _ENV.items():
        if name in env and (kind not in _FLAG_OPTIONS or env[name] in _TRUE):
            seen.append((kind, name, env[name]))
    while i < len(words):
        word = words[i]
        i += 1
        option = word.replace("_", "-") if word.startswith("--") else word
        name = option.partition("=")[0]
        if name != option and name.startswith("--") and name in _KIND:
            raise ValueError(f"--server-cmd: llama-server does not start with {word}: an option and its value are two "
                             "words, without =")
        if option in _KIND:
            kind, takes = _KIND[option]
            if takes and i >= len(words):
                raise ValueError(f"--server-cmd: {word} has no value")
            seen.append((kind, word, words[i] if takes else None))
            i += takes
    return PurePosixPath(words[0].replace("\\", "/")).name, seen


def _server_words(command):
    """(the words from llama-server on, the variables that it gets, the backslashes that a shell takes out) of a command
    that may start it through another one: env, sudo, numactl, docker run, or `cd DIR &&`."""
    try:
        words = shlex.split(_OPERATOR.sub(lambda m: f" \0{m[1]} " if m[1] else m[0], command))
    except ValueError as exc:
        raise ValueError(f"--server-cmd: {exc}") from None
    if all(map(_ASSIGNMENT.fullmatch, words)):
        raise ValueError("--server-cmd: no command in it")
    escapes = command.count("\\") - sum(word.count("\\") for word in words)
    parts, skip = [[]], False
    for word in words:
        if skip:  # the file of a redirection
            skip = False
        elif not word.startswith("\0"):
            parts[-1].append(word)
        elif "<" in word or ">" in word:
            skip = True
        else:
            parts.append([])
    starts = [(part, i) for part in parts for i, word in enumerate(part)
              if _SERVER.search(word) and not word.startswith("-") and part[i - 1:i] not in _NAMES]
    if not starts:
        raise ValueError("--server-cmd: no llama-server in it. The options are read as llama-server reads them, so a "
                         "script or another program cannot be checked")
    # `pkill llama-server; llama-server -m FILE`: the one that gets options is the one that serves
    part, i = next((s for s in starts if any(word.startswith("-") for word in s[0][s[1]:])), starts[0])
    before = [word for other in parts[:parts.index(part)] if other[:1] == ["export"] for word in other] + part[:i]
    env = dict(found.groups() for word in before if (found := _ASSIGNMENT.fullmatch(word)))
    return part[i:], env, escapes


def _spec_types(seen):
    """The types of speculative decoding that the command turns on. Each option adds its types to those before it, and
    "none" empties only the list that it stands in."""
    types = []
    for kind, _, value in seen:
        if kind == "spec-default":
            types.append(SPEC_DEFAULT)
        elif kind == "spec":
            named = [t for t in value.split(",") if t]
            types += [] if "none" in named else named
    return list(dict.fromkeys(types))


def _whole(option, text):
    if not (text.isascii() and text.strip().isdigit()):  # "²" is a digit to Python and no number to int() or llama-server
        raise ValueError(f"--server-cmd: {option} {text} is not a whole number")
    return int(text)


def _overrides(seen):
    """What the command says about where tensors go, in its order. llama-server uses the first that matches a tensor."""
    rows = []
    for kind, option, value in seen:
        if kind == "override":
            for pair in value.split(","):
                pattern, equals, device = pair.partition("=")
                if not equals or not pattern or not device:
                    raise ValueError(f"--server-cmd: {option} {pair!r} is not PATTERN=DEVICE")
                rows.append({"from": option, "pattern": pattern, "device": device, "blocks": None})
        elif kind == "cpu-moe":
            rows.append({"from": option, "pattern": EXPERTS, "device": "CPU", "blocks": None})
        elif kind in ("n-cpu-moe", "n-cpu-ffn") and _whole(option, value):
            rows.append({"from": f"{option} {int(value)}", "pattern": r"blk\.I" + (EXPERTS if kind == "n-cpu-moe" else DENSE),
                         "device": "CPU", "blocks": int(value)})
    return rows


def _matcher(row, unread):
    """A test of a tensor name against one override, as std::regex_search does it in llama.cpp."""
    if row["blocks"] is not None:
        numbered = re.compile(row["pattern"].replace(r"blk\.I", r"blk\.(\d+)", 1))
        return lambda name: any(int(m[1]) < row["blocks"] for m in numbered.finditer(name))
    try:
        pattern = re.compile(row["pattern"])
    except re.error:
        unread.append(row["pattern"])
        return lambda name: False
    return lambda name: bool(pattern.search(name))


def _whole_file(text):
    """The name of a file without its folder, its address and the number of its part."""
    name = PurePosixPath(urllib.parse.unquote(urllib.parse.urlsplit(text).path if "://" in text else text).replace("\\", "/")).name
    return _SPLIT_GGUF.sub(".gguf", name)


def _gib(size):
    return f"{size / 2**30:.3f} GiB"


def _lint(command, model, head):
    """(coreglass's reading of the command, findings, notes). Modeled from the command: nothing ran."""
    program, seen = _options(command)
    last = {kind: (option, value) for kind, option, value in seen}
    types = _spec_types(seen)
    draft = last["draft"][1] if "draft" in last else None
    rows, unread = _overrides(seen), []
    tests = [_matcher(row, unread) for row in rows]
    placed = []
    for t in sorted(head, key=lambda t: t["name"]):
        hits = [row for row, test in zip(rows, tests) if test(t["name"])]
        placed.append({"name": t["name"], "bytes": t["bytes"], "device": hits[0]["device"] if hits else None,
                       "from": hits[0]["from"] if hits else None,
                       "later": next((f"{row['from']} {row['pattern']}={row['device']}" for row in hits[1:]
                                      if row["device"].upper() != "CPU"), None)})
    on_cpu = [row for row in placed if (row["device"] or "").upper() == "CPU"]
    asks, has_head = MTP_TYPE in types, bool(head)
    # Without any type, llama-server looks in the draft file for one.
    by_file = bool(draft) and not {"spec", "spec-default"} & last.keys()
    drafts_with = "unknown" if by_file else "draft-file" if asks and draft else "head" if asks and has_head else "none"
    blocks = ", ".join(model["mtp_blocks"]) or "none"
    size = sum(t["bytes"] or 0 for t in head)
    findings, notes = [], []

    if by_file:
        notes.append(f"the command names the draft file {draft} and no --spec-type, so llama-server takes the type from that "
                     "file. It was not read here, so whether it drafts, and how, is not known")
    elif has_head and not asks:
        instead = f"it drafts with {', '.join(types)}" if types else "it does not draft at all"
        findings.append({"kind": "mtp-skipped", "detail":
                         f"the file has an MTP head ({len(head)} tensors in block {blocks}, {_gib(size)}) and the command "
                         f"does not ask for it: without --spec-type {MTP_TYPE} llama-server does not draft with the "
                         f"head, and {instead}"})
    if asks and not draft and "repo" in last:
        notes.append(f"with {last['repo'][0]} and {MTP_TYPE}, llama-server also looks in {last['repo'][1]} for a head in a "
                     "file of its own. If there is one, it drafts with that and not with this file. The repository was not "
                     "read here")
    elif asks and not draft and not has_head:
        findings.append({"kind": "mtp-missing", "detail": f"the command asks for --spec-type {MTP_TYPE}, but the file has no "
                         "MTP head and the command names no draft file (-md)"})
    no_gpu = next((f"{last[kind][0]} {none}" for kind, none in (("gpu-layers", "0"), ("device", "none"))
                   if kind in last and last[kind][1].strip() == none), None)
    if drafts_with == "head" and no_gpu:
        notes.append(f"{no_gpu} keeps every tensor on the CPU{', so the overrides move nothing' if on_cpu else ''}: "
                     "the head drafts from system memory like the rest")
    elif drafts_with == "head" and on_cpu:
        by = list(dict.fromkeys(row["from"] for row in on_cpu))
        moe = [option for option in by if "moe" in option.lower()]
        beside = f", beside the trunk's experts that {moe[0]} keeps there" if moe else ""
        later = next((row["later"] for row in on_cpu if row["later"]), None)
        pairs = [rf"'blk\.{block}\.ffn_\w+=DEVICE'" for block in model["mtp_blocks"]]
        variable = next((option.split()[0] for option in by if option.split()[0] in _ENV), None)
        if variable:
            fix = (f"llama-server reads {variable} before every option, so no -ot comes ahead of it: unset it, or put "
                   f"{' or '.join(pairs) or 'an override for them'} first in LLAMA_ARG_OVERRIDE_TENSOR")
        else:
            fix = f"put {' or '.join(f'-ot {pair}' for pair in pairs) or 'an -ot override for them'} before {by[0].split()[0]}"
        findings.append({"kind": "cpu-mtp", "detail":
                         f"{' and '.join(by)} keeps {len(on_cpu)} of the head's {len(head)} tensors on the CPU "
                         f"({_gib(sum(row['bytes'] or 0 for row in on_cpu))}: {_first([row['name'] for row in on_cpu])}), so "
                         f"each draft reads them from system memory{beside}. The first override that matches a tensor "
                         f"wins: {fix}, with DEVICE as --list-devices names the GPU"
                         + (f". The later {later} changes nothing for them" if later else "")})
    if drafts_with in ("draft-file", "unknown"):
        if "cpu-moe-draft" in last:
            findings.append({"kind": "cpu-mtp", "detail": f"{last['cpu-moe-draft'][0]} keeps all expert weights of the draft "
                             f"file {draft} on the CPU, so each draft reads them from system memory"})
        if "n-cpu-moe-draft" in last and _whole(*last["n-cpu-moe-draft"]):
            option, count = last["n-cpu-moe-draft"]
            notes.append(f"{option} {count} keeps the experts of the first {count} blocks of the draft file on the CPU. The "
                         "draft file was not read, so whether its MTP block is among them is not known")
        if has_head and not by_file:
            notes.append(f"the command drafts with the file {draft}, so the head in the model file ({_gib(size)}) is not "
                         "what drafts")
    if "escapes" in last:
        notes.append(f"{last['escapes'][1]} backslashes of the command stand outside single quotes. They were read as a "
                     "POSIX shell reads them, so they are not part of a pattern or a path. If llama-server gets them, as "
                     "from cmd.exe, put those values in single quotes here")
    notes += [f"the pattern {pattern!r} of an override could not be read, and is taken to match nothing" for pattern in unread]
    loads = last["model"][1] if "model" in last else None
    if loads and _whole_file(loads) != _whole_file(model["path"]):
        notes.append(f"the command loads {loads}, and the audit read {model['path']}")
    server = {"prov": "modeled", "program": program, "command": command, "model": loads, "spec_types": types,
              "spec_default": "spec-default" in last, "draft_model": draft, "drafts_with": drafts_with,
              "overrides": [{key: row[key] for key in ("from", "pattern", "device")} for row in rows],
              "head": placed, "head_on_cpu": {"tensors": len(on_cpu), "bytes": sum(row["bytes"] or 0 for row in on_cpu)}}
    return server, findings, notes


# -- the report ---------------------------------------------------------------------------------------------------------

def inspect(path=None, parent=None, *, url=None, block=None, fingerprint=False, expect=None, samples=SAMPLES,
            sample_bytes=SAMPLE_BYTES, budget_s=BUDGET_S, server_cmd=None):
    """`coreglass/mtp-audit/v1`: what a checkpoint declares and holds, what its parent held, whether its head is the
    published one, and what a llama-server command does with it."""
    if path is None and url is None:
        raise ValueError("give a model, --url, or both")
    if expect is not None and not _HEX.fullmatch(expect):
        raise ValueError(f"--expect {expect}: expected 8 to 64 hex digits of a fingerprint")
    if url is None and expect is None and not fingerprint and (samples, sample_bytes) != (SAMPLES, SAMPLE_BYTES):
        raise ValueError("--samples and --sample-kib go with --url, --fingerprint or --expect")
    model = head = published = remote = None
    if path is not None:
        model, head = _load(path, block, must_have_block=True)
        if head is None and (fingerprint or expect is not None or url is not None or server_cmd is not None):
            raise ValueError(f"{path}: a fingerprint, --url and --server-cmd need a .gguf file")
    # --block is a number in the GGUF file. The model that it was made from is often a safetensors one.
    original = _load(parent, block if Path(parent).suffix.lower() == ".gguf" else None)[0] if parent else None
    if url is not None:
        net = _Remote(budget_s)
        there, their_head, urls = _load_remote(net, url, block, must_have_block=path is None)
        there["head"] = _fingerprint(their_head, _name(url), samples, sample_bytes)
        remote = net.summary(urls)
        if model is None:
            model, head = there, their_head
        else:
            published = there
    if model["head"] is None and (fingerprint or expect is not None or published):
        model["head"] = _fingerprint(head, model["path"], samples, sample_bytes)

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

    freshness = None
    if published:
        freshness = _freshness(model["head"], published["head"])
        if not freshness["same"]:
            finding("stale", _stale(freshness, model["head"], published["head"]))
        elif not model["head"]["tensors"]:
            notes.append("neither file has an MTP head, so there is nothing to compare; --block N names the block when "
                         "its tensors are not called nextn or mtp")
        else:
            sampled = (f"and in the first bytes of {freshness['compared']} of them" if freshness["compared"]
                       else "and no bytes were compared")
            notes.append(f"the head matches the published file in the names, types and shapes of its "
                         f"{len(model['head']['tensors'])} tensors, {sampled}. Bytes outside the samples were not read")
    expected = None
    if expect is not None:
        got = model["head"]["fingerprint"]
        expected = {"want": expect.lower(), "got": got, "same": got.startswith(expect.lower())}
        if not expected["same"]:
            finding("fingerprint", f"the head has the fingerprint {got}, not {expect.lower()}")
    server = None
    if server_cmd is not None:
        command, more = _one_line(server_cmd)
        server, found, said = _lint(command, model, head["tensors"])
        findings += found
        notes += said
        if more:
            notes.append(f"a shell ends the command where a line has no backslash at its very end, and would run {more} more "
                         f"line{'s' if more > 1 else ''} as commands of their own. Here all lines were read as one command")
    return {"schema": SCHEMA, "prov": "measured", "model": model, "parent": original, "published": published,
            "remote": remote, "freshness": freshness, "expect": expected, "server": server, "size": size,
            "findings": findings, "notes": notes, "ok": not findings}


def _line(label, m):
    declared = "no head declared" if not m["declared"] else f"{m['declared']} MTP layer{'s' * (m['declared'] > 1)} declared"
    unpriced = f", {m['unpriced']} tensors of unknown size" if m["unpriced"] else ""
    return (f"{label}: {declared}, {m['mtp_tensors']} MTP tensors ({m['mtp_bytes'] / 2**30:.3f} of "
            f"{m['bytes'] / 2**30:.3f} GiB{unpriced})  {m['path']}")


def _head_line(label, m):
    head = m["head"]
    blocks = f"block {', '.join(m['mtp_blocks'])}" if m["mtp_blocks"] else "no block"
    return (f"{label}: {blocks}, fingerprint {head['fingerprint']} ({head['sampled']} of {len(head['tensors'])} tensors "
            f"sampled, {head['sampled_bytes']} bytes)")


def describe(report):
    model, published, remote, server = (report[key] for key in ("model", "published", "remote", "server"))
    lines = [_line("model", model)]
    if model["head"]:
        lines.append(_head_line("head", model))
    if report["parent"]:
        lines.append(_line("parent", report["parent"]))
    if published:
        lines += [_line("published", published), _head_line("published head", published)]
    if remote:
        marks = [f"{name} {value}" for name, values in (("ETag", remote["etag"]), ("last modified", remote["last_modified"]))
                 for value in dict.fromkeys(values) if value]
        size = "of a file of unknown size" if remote["bytes"] is None else f"of {remote['bytes']} bytes in {remote['files']} file" \
            + "s" * (remote["files"] > 1)
        lines.append(f"server: {remote['requests']} requests and {remote['bytes_fetched']} bytes {size}, in "
                     f"{remote['seconds']:g} s of {remote['budget_s']:g} s" + "".join(f"; {mark}" for mark in marks))
    if report["size"]:
        # per-value, like the page: a parent of unknown bytes gives one None
        # ratio while the other is measurable, and the old all-or-nothing guard
        # dropped the measurable half along with the missing one
        ratio, without = report["size"]["ratio"], report["size"]["ratio_without_mtp"]
        lines.append(f"size against the parent: "
                     f"{'no size' if ratio is None else format(100 * ratio, '.1f') + '%'}, and "
                     f"{'no size' if without is None else format(100 * without, '.1f') + '%'} "
                     f"with MTP left out on both sides")
    if server:
        drafts = {"head": "the head in the model file", "draft-file": f"the draft file {server['draft_model']}",
                  "unknown": f"what the draft file {server['draft_model']} asks for, which was not read",
                  "none": "no MTP head"}[server["drafts_with"]]
        cpu = server["head_on_cpu"]
        lines.append(f"{server['program']} (modeled from the command): drafts with {drafts}; types "
                     f"{','.join(server['spec_types']) or 'none'}; {cpu['tensors']} of {len(server['head'])} head tensors on "
                     f"the CPU ({_gib(cpu['bytes'])})")
        lines += [f"  override {i}: {row['from']}  {row['pattern']} -> {row['device']}"
                  for i, row in enumerate(server["overrides"], 1)]
    lines += [f"{f['kind']}: {f['detail']}" for f in report["findings"]]
    lines += [f"note: {note}" for note in report["notes"]]
    return "\n".join(lines)
