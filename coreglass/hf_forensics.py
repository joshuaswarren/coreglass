"""Zero-download HuggingFace API forensics (`coreglass xray --audit-hf`).

Clean-room implementation: standard library only, no third-party code, and
no weight bytes ever move — every check runs on the Hub's JSON API
(``/api/models/{repo}``, ``/api/models/{repo}/tree/main`` and raw
``resolve/main/config.json`` documents) with an injectable client so the
suite exercises it offline.

Three static checks over a model repo (Workbook #199):

1. Silent shard overwrite. Every weight artifact (``*.safetensors``,
   ``*.bin`` / ``*.ckpt`` / ``*.pt`` / ``*.pth`` / ``*.gguf`` and the
   safetensors index) carries a ``lastCommit`` in the tree listing. When the
   newest shard commit post-dates the README.md commit, the weights were
   re-uploaded after the documentation — the signature of a silent swap the
   card never mentions.

2. config.json nested base-diff. The repo's ``config.json`` is leaf-diffed
   against the base model's (``cardData.base_model`` in the model API doc,
   or a repo-shaped ``_name_or_path`` inside the config itself). Top-level
   churn (``_name_or_path``, dtype, license) is normal repackaging; a leaf
   changed *inside* a nested block — e.g.
   ``vision_config.rope_parameters.rope_type`` drifting ``default`` ->
   ``axial`` — is a surgical behavioral edit and gets flagged by path.

3. Speculative drafter-tap layer collision. Surgical edits keep a
   declaration footprint: LoRA/adapter configs carry ``layers_to_transform``
   and abliteration recipes leave ``*_layers`` integer lists in the config
   or card metadata. A companion drafter (``drafter`` / ``draft_model`` /
   ``speculative`` in card or config) taps hidden states at fixed layers —
   DFlash-2 taps [1, 13, 25, 37, 49] by convention. When the edited-layer
   set overlaps the drafter's taps, the drafter was trained on activations
   the surgery rewrote — flag the colliding layers.

The HTTP surface is one function, ``client(url) -> parsed JSON``; the
default implementation is a urllib GET with a bounded body that consults
``coreglass.airgap`` first, so ``COREGLASS_AIR_GAPPED=1`` refuses the audit
before any bytes move. Tests pass a fixture-map client, so no unit test
performs network I/O.

Report schema: ``coreglass/hf-forensics/v1``.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from . import airgap

AUDIT_SCHEMA = "coreglass/hf-forensics/v1"
HF_API = "https://huggingface.co"
MAX_BODY = 8 << 20  # refuse a document past 8 MiB — metadata, never weights

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".ckpt", ".pt", ".pth", ".gguf")
INDEX_NAME = "model.safetensors.index.json"

# DFlash-2's published hidden-state tap set (1-indexed layer ids).
DFLASH2_TAPS = (1, 13, 25, 37, 49)

# config keys that never carry forensic meaning at top level (normal
# repackaging noise); nested paths are compared on their own merits.
TOPLEVEL_NOISE = {
    "_name_or_path", "transformers_version", "torch_dtype", "dtype",
    "architectures", "auto_map", "model_type",
}
# Nested blocks where a leaf edit changes runtime behavior — the signal is
# strongest here, but any nested diff is still reported (as "context").
SURGICAL_ROOTS = (
    "rope_parameters", "rope_scaling", "vision_config", "text_config",
    "audio_config", "quantization_config", "thinking_config", "moe_config",
)
# Keys that declare an edited-layer set (adapter configs, abliteration and
# surgery recipes leave these behind in config.json or cardData).
EDITED_LAYER_KEYS = re.compile(
    r"layers_to_transform|"
    r"((edit|abla|surg|adapt|lora|dla|modif|merge|poison)[a-z_]*_?layers)|"
    r"(layers[._-]?(edited|abliterated|adapted|targeted|surgery))",
    re.I)
# Card/config fields naming a companion drafter repo.
DRAFTER_KEYS = re.compile(
    r"^(drafter|draft_model|draft|speculative|speculative_drafter|"
    r"companion_drafter|mtp_model)$", re.I)
# Keys declaring a drafter's hidden-state taps.
TAP_KEYS = re.compile(
    r"(tap|probe|readout|attach|hook)[a-z_]*layers|layer[._-]?taps", re.I)


class ForensicsError(Exception):
    """An honest refusal: the API did not give the audit what it needs."""


def _get_json(url, timeout=20):
    """Default client: one bounded urllib GET -> parsed JSON; refused up front in air-gapped mode."""
    airgap.guard(url)
    req = urllib.request.Request(url, headers={"User-Agent": "coreglass-hf-forensics"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(MAX_BODY + 1)
    except urllib.error.HTTPError as exc:
        raise ForensicsError(f"{url}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise ForensicsError(f"{url}: {exc.reason}") from exc
    if len(body) > MAX_BODY:
        raise ForensicsError(f"{url}: document exceeds {MAX_BODY} bytes")
    try:
        return json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ForensicsError(f"{url}: unparseable JSON: {exc}") from exc


def _model_api(repo):
    return f"{HF_API}/api/models/{repo}"


def _tree_api(repo):
    return f"{HF_API}/api/models/{repo}/tree/main?recursive=true"


def _resolve(repo, path):
    return f"{HF_API}/{repo}/resolve/main/{path}"


def _is_repo_id(value):
    return isinstance(value, str) and re.fullmatch(r"[\w.-]+/[\w.-]+", value) is not None


def _base_model_of(model_doc, config):
    """The base repo id, from cardData.base_model or a repo-shaped _name_or_path."""
    card = model_doc.get("cardData") if isinstance(model_doc, dict) else None
    if isinstance(card, dict):
        base = card.get("base_model")
        if _is_repo_id(base):
            return base
        if isinstance(base, list):
            for entry in base:
                if _is_repo_id(entry):
                    return entry
    name = config.get("_name_or_path") if isinstance(config, dict) else None
    return name if _is_repo_id(name) else None


def _iso(commit):
    """A tree entry's lastCommit date string, or None."""
    if isinstance(commit, dict):
        date = commit.get("date")
        if isinstance(date, str):
            return date
    return None


def shard_overwrite_check(tree):
    """Check 1: newest weight-shard commit post-dating the README commit."""
    shard_rows, readme_commit = [], None
    for entry in tree:
        if not isinstance(entry, dict) or entry.get("type") != "file":
            continue
        path = entry.get("path") or ""
        when = _iso(entry.get("lastCommit"))
        low = path.lower()
        if low.endswith(WEIGHT_SUFFIXES) or path == INDEX_NAME:
            shard_rows.append({"path": path, "commit": when})
        elif low in ("readme.md", "readme"):
            readme_commit = when
    newest = max((r for r in shard_rows if r["commit"]),
                 key=lambda r: r["commit"], default=None)
    finding = None
    if newest and (readme_commit is None or newest["commit"] > readme_commit):
        finding = {"kind": "shard-postdates-readme",
                   "shard": newest["path"],
                   "shard_commit": newest["commit"],
                   "readme_commit": readme_commit}
    return {"shards": shard_rows, "readme_commit": readme_commit,
            "newest_shard": newest, "finding": finding}


def _leaf_diffs(base, cur, prefix=()):
    """Dotted leaf paths where base and cur differ: [{path, base, cur}]."""
    diffs = []
    if isinstance(base, dict) and isinstance(cur, dict):
        for key in sorted(set(base) | set(cur)):
            if key not in base:
                diffs.append({"path": ".".join(prefix + (key,)),
                              "base": None, "cur": cur[key]})
            elif key not in cur:
                diffs.append({"path": ".".join(prefix + (key,)),
                              "base": base[key], "cur": None})
            else:
                diffs.extend(_leaf_diffs(base[key], cur[key], prefix + (key,)))
    elif isinstance(base, list) and isinstance(cur, list) and \
            all(not isinstance(v, (dict, list)) for v in base + cur):
        if base != cur:
            diffs.append({"path": ".".join(prefix), "base": base, "cur": cur})
    elif base != cur:
        diffs.append({"path": ".".join(prefix), "base": base, "cur": cur})
    return diffs


def config_diff_check(config, base_config):
    """Check 2: leaf diffs vs the base config; nested paths are the signal."""
    diffs = _leaf_diffs(base_config, config)
    findings, context = [], []
    for d in diffs:
        parts = d["path"].split(".")
        if len(parts) == 1 and parts[0] in TOPLEVEL_NOISE:
            continue  # expected repackaging churn
        if len(parts) >= 2:
            row = dict(d)
            row["kind"] = "config-nested-diff"
            if parts[0] in SURGICAL_ROOTS:
                row["surgical_root"] = parts[0]
            findings.append(row)
        else:
            context.append(d)
    return {"diffs": diffs, "findings": findings, "context": context}


def _layer_lists(doc):
    """{dotted_key: [ints]} — integer lists under edit/tap-suspicious keys."""
    found = {}

    def walk(node, prefix):
        if isinstance(node, dict):
            for key, val in node.items():
                dotted = ".".join(prefix + (key,))
                if isinstance(val, list) and val and \
                        all(isinstance(v, int) and not isinstance(v, bool) for v in val):
                    if EDITED_LAYER_KEYS.search(key):
                        found.setdefault(dotted, []).append(val)
                    elif TAP_KEYS.search(key):
                        found.setdefault(dotted, []).append(val)
                elif isinstance(val, (dict, list)):
                    walk(val, prefix + (key,))
        elif isinstance(node, list):
            for i, val in enumerate(node):
                walk(val, prefix + (str(i),))

    walk(doc, ())
    return found


def _edited_layers(config, model_doc, adapter_config=None):
    """The edited/abliterated layer set declared in config, cardData, or an
    adapter_config.json (``layers_to_transform`` and friends)."""
    layers, sources = set(), []
    for doc, label in ((config, "config.json"),
                       ((model_doc or {}).get("cardData"), "cardData"),
                       (adapter_config, "adapter_config.json")):
        if not isinstance(doc, dict):
            continue
        for key, lists in _layer_lists(doc).items():
            leaf = key.rsplit(".", 1)[-1]
            if not EDITED_LAYER_KEYS.search(leaf):
                continue
            for vals in lists:
                layers.update(vals)
                sources.append(f"{label}:{key}")
    return sorted(layers), sources


def _drafter_of(config, model_doc):
    """The companion drafter repo id declared in config or cardData."""
    for doc in (config, (model_doc or {}).get("cardData") or {}):
        if not isinstance(doc, dict):
            continue
        for key, val in doc.items():
            if DRAFTER_KEYS.match(key) and _is_repo_id(val):
                return val
    return None


def _drafter_taps(drafter_config, drafter_model):
    """The drafter's tap set: declared layer lists, else DFlash-2 default."""
    for doc in (drafter_config, (drafter_model or {}).get("cardData") or {}):
        if not isinstance(doc, dict):
            continue
        for key, lists in _layer_lists(doc).items():
            leaf = key.rsplit(".", 1)[-1]
            if TAP_KEYS.search(leaf):
                return sorted({v for vals in lists for v in vals}), key
    blob = json.dumps(drafter_config, default=str).lower() + \
        json.dumps(drafter_model.get("tags", []), default=str).lower()
    if "dflash" in blob:
        return sorted(DFLASH2_TAPS), "dflash-2 default"
    return None, None


def drafter_collision_check(config, model_doc, fetch, adapter_config=None):
    """Check 3: edited layers overlapping the companion drafter's taps."""
    edited, sources = _edited_layers(config, model_doc, adapter_config)
    drafter = _drafter_of(config, model_doc)
    out = {"edited_layers": edited, "edited_sources": sources,
           "drafter": drafter, "taps": None, "taps_source": None,
           "finding": None, "skipped": None}
    if not edited or not drafter:
        return out
    try:
        drafter_cfg = fetch(_resolve(drafter, "config.json"))
        if not isinstance(drafter_cfg, dict):
            drafter_cfg = {}
        drafter_doc = fetch(_model_api(drafter))
        if not isinstance(drafter_doc, dict):
            drafter_doc = {}
    except ForensicsError as exc:
        out["skipped"] = f"drafter repo unreadable: {exc}"
        return out
    taps, taps_src = _drafter_taps(drafter_cfg, drafter_doc)
    out["taps"], out["taps_source"] = taps, taps_src
    if taps:
        overlap = sorted(set(edited) & set(taps))
        if overlap:
            out["finding"] = {"kind": "drafter-tap-collision",
                              "drafter": drafter, "overlap": overlap,
                              "taps": taps, "taps_source": taps_src,
                              "edited": edited}
    return out


def audit(repo, client=None, rev="main"):
    """Full `coreglass/hf-forensics/v1` report for a Hub model repo id."""
    if not _is_repo_id(repo):
        raise ForensicsError(f"not an HF repo id: {repo!r}")
    fetch = client or _get_json
    findings = []
    model_doc = fetch(_model_api(repo))
    if not isinstance(model_doc, dict):
        raise ForensicsError(f"model API returned no document for {repo}")
    tree = fetch(_tree_api(repo))
    if not isinstance(tree, list):
        raise ForensicsError(f"tree listing returned no array for {repo}")
    raw_cfg = fetch(_resolve(repo, "config.json"))
    config = raw_cfg if isinstance(raw_cfg, dict) else {}
    try:
        raw_adp = fetch(_resolve(repo, "adapter_config.json"))
        adapter_config = raw_adp if isinstance(raw_adp, dict) else None
    except ForensicsError:
        adapter_config = None

    shards = shard_overwrite_check(tree)
    if shards["finding"]:
        findings.append(shards["finding"])

    base_repo = _base_model_of(model_doc, config)
    nested = {"base": base_repo, "diffs": [], "findings": [], "context": [],
              "skipped": None}
    if base_repo:
        if base_repo == repo:
            nested["skipped"] = "repo names itself as base"
        else:
            try:
                base_cfg = fetch(_resolve(base_repo, "config.json"))
            except ForensicsError as exc:
                base_cfg = None
                nested["skipped"] = f"base repo unreadable: {exc}"
            if isinstance(base_cfg, dict):
                nested = config_diff_check(config, base_cfg)
                nested["base"] = base_repo
                findings.extend(nested["findings"])
            elif nested["skipped"] is None:
                nested["skipped"] = "base config.json is not a JSON object"
    else:
        nested["skipped"] = "no base_model in cardData or _name_or_path"

    collision = drafter_collision_check(config, model_doc, fetch, adapter_config)
    if collision["finding"]:
        findings.append(collision["finding"])

    return {"schema": AUDIT_SCHEMA, "repo": repo, "rev": rev, "ok": not findings,
            "shard_overwrite": shards, "config_diff": nested,
            "drafter_collision": collision, "findings": findings}


def audit_text(report):
    """Concise text summary of an hf-forensics report."""
    lines = [f"hf forensics: {report['repo']}@{report['rev']}"]
    s = report["shard_overwrite"]
    lines.append(f"  shards: {len(s['shards'])} weight artifact(s), "
                 f"newest commit {s['newest_shard']['commit'] if s['newest_shard'] else 'n/a'}, "
                 f"README commit {s['readme_commit'] or 'n/a'}")
    d = report["config_diff"]
    if d.get("skipped"):
        lines.append(f"  config diff: skipped — {d['skipped']}")
    else:
        lines.append(f"  config diff vs {d['base']}: "
                     f"{len(d['findings'])} nested diff(s), "
                     f"{len(d['context'])} top-level change(s)")
    c = report["drafter_collision"]
    lines.append(f"  drafter: {c['drafter'] or 'none declared'}, "
                 f"edited layers {c['edited_layers'] or 'none declared'}")
    if report["findings"]:
        lines.append(f"  FINDINGS: {len(report['findings'])}")
        for f in report["findings"]:
            if f["kind"] == "shard-postdates-readme":
                lines.append(f"    shard {f['shard']} committed {f['shard_commit']} "
                             f"AFTER README {f['readme_commit']}")
            elif f["kind"] == "config-nested-diff":
                lines.append(f"    {f['path']}: {f['base']!r} -> {f['cur']!r}")
            elif f["kind"] == "drafter-tap-collision":
                lines.append(f"    drafter {f['drafter']} taps {f['overlap']} "
                             f"inside edited layers {f['edited']}")
    else:
        lines.append("  no findings")
    return "\n".join(lines)
