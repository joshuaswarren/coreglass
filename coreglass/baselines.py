"""No-model baselines and cross-ID contamination audit for eval/benchmark receipts.

This module is a clean-room integrity gate: it needs no model, no GPU, and no
network, so a receipt that cannot beat these floors is not evidence of a model
win, and a receipt whose records are near-duplicates of each other across IDs is
not a fair benchmark.

Baselines (all computed from the eval rows themselves, never from a model):

- Heuristic floor: majority-class accuracy, always-``yes`` accuracy, and the
  per-item score mean/std. A model score at or below the majority floor carries
  no signal beyond picking the most common label.
- kNN floor: a 1-nearest-neighbour classifier over the receipt's own
  (features, label) rows, scored with leave-one-out. Outcome fields (``label``,
  ``answer``, ``score``) are never features: ``score`` can be the label itself. It is an upper bound on
  what a no-model, pure-retrieval baseline can do with the same rows.
- Word-gram baseline: most-common label per word n-gram (n=1 and n=2) with
  backoff to the training fold's majority label, scored leave-one-out. A model that cannot beat
  the word-gram floor has not learned anything the surface forms do not already
  give away.

Contamination audit: records are hashed by SHA-256 and near-duplicate
detection runs on word 8-gram shingles via MinHash-style banding (128 64-bit
hashes, 32 bands of 4 rows). Every candidate pair is verified on its full
shingle sets. Records that share an ID, or that are near
duplicates (Jaccard >= 0.8) across *different* IDs, are flagged. The audit
fails closed when two different IDs share identical text, or when a single
record appears under more than one ID.

Memory bound: the module holds at most ``MAX_RECORDS`` records, signs each
record from at most ``MAX_SHINGLES_PER_RECORD`` shingles (a longer record's full
set is rebuilt from its text only to verify a candidate pair), and keeps at most
``MAX_CANDIDATE_PAIRS`` candidate pairs. More records than ``MAX_RECORDS`` is a
``ValueError``: an audit of the first ones says nothing about the rest. An audit
that could not check every pair says so (``complete`` false, ``ok`` false) rather
than passing or reporting contamination it did not verify.

Schema: ``coreglass/baseline-audit/v1``. All reported numbers are computed from
the supplied rows; nothing here is measured on hardware.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter

BASELINE_SCHEMA = "coreglass/baseline-audit/v1"

# RAM budget knobs: 16 GiB cap from the Tier-1 brief. These constants keep the
# audit's working set bounded regardless of receipt size.
MAX_RECORDS = 100_000
MAX_SHINGLES_PER_RECORD = 512
MAX_CANDIDATE_PAIRS = 2_000_000  # ~0.3 GiB of pair tuples in the candidate set
_NUM_HASHES = 128
_BANDS = 32
_ROWS_PER_BAND = _NUM_HASHES // _BANDS  # 4
NEAR_DUP_JACCARD = 0.8


def _finite(value):
    """A finite non-bool number, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _label(row):
    """The row's label: ``label`` wins, then ``answer``, then ``score`` bucket."""
    for key in ("label", "answer"):
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(int(value)) if float(value).is_integer() else str(value)
    score = _finite(row.get("score"))
    if score is not None:
        return "positive" if score >= 0.5 else "negative"
    return None


def _features(row):
    """Numeric feature vector: every non-label numeric field, in sorted key order."""
    vector = []
    for key in sorted(row):
        if key in ("label", "answer", "score", "id", "record_id", "text", "prompt", "output"):
            continue
        value = _finite(row.get(key))
        if value is not None:
            vector.append(value)
    return vector


def _words(text):
    """Lowercase word tokens of a text string."""
    out, current = [], []
    for char in str(text or "").lower():
        if char.isalnum():
            current.append(char)
        elif current:
            out.append("".join(current))
            current = []
    if current:
        out.append("".join(current))
    return out


def _ngrams(words, n):
    return [" ".join(words[i : i + n]) for i in range(max(0, len(words) - n + 1))]


def _id_of(row, index):
    for key in ("id", "record_id"):
        value = row.get(key)
        if isinstance(value, (str, int)) and str(value):
            return str(value)
    return f"row-{index}"


def majority_baseline(rows):
    """Majority-class (and always-``yes``) accuracy floors over the rows."""
    labels = [label for row in rows if (label := _label(row)) is not None]
    if not labels:
        return {"n": 0, "accuracy": None, "majority_label": None, "always_yes": None}
    counts = Counter(labels)
    majority_label, majority_count = counts.most_common(1)[0]
    return {
        "n": len(labels),
        "accuracy": round(majority_count / len(labels), 4),
        "majority_label": majority_label,
        "always_yes": round(counts.get("yes", 0) / len(labels), 4) if "yes" in counts else 0.0,
    }


def knn_baseline(rows, k=1):
    """Leave-one-out kNN floor over numeric features. Rows without features or
    labels are dropped from scoring and reported in ``skipped``."""
    usable = []
    for index, row in enumerate(rows):
        label = _label(row)
        features = _features(row)
        if label is not None and features:
            usable.append((index, features, label))
    if len(usable) < 2:
        return {"k": k, "n": len(usable), "accuracy": None, "skipped": len(rows) - len(usable)}
    dims = max(len(features) for _, features, _ in usable)
    padded = [(index, features + [0.0] * (dims - len(features)), label)
              for index, features, label in usable]
    correct = 0
    for i, (_, features, label) in enumerate(padded):
        distances = sorted(
            ((sum((a - b) ** 2 for a, b in zip(features, other)), j)
             for j, (_, other, _) in enumerate(padded) if j != i)
        )
        neighbours = distances[: max(1, min(k, len(distances)))]
        votes = Counter(padded[j][2] for _, j in neighbours)
        if votes.most_common(1)[0][0] == label:
            correct += 1
    return {"k": k, "n": len(usable), "accuracy": round(correct / len(usable), 4),
            "skipped": len(rows) - len(usable)}


def wordgram_baseline(rows, n=2):
    """Leave-one-out word n-gram floor: most common label per n-gram, backoff to
    the majority label. ``n`` is 1 (unigram) or 2 (bigram); other values raise."""
    if n not in (1, 2):
        raise ValueError("wordgram_baseline expects n=1 or n=2")
    labelled = []
    for row in rows:
        label = _label(row)
        text = row.get("text") or row.get("prompt") or row.get("output") or ""
        if label is not None and _words(text):
            labelled.append((label, _ngrams(_words(text), n)))
    if len(labelled) < 2:
        return {"n": n, "n_rows": len(labelled), "accuracy": None}
    counts = Counter(label for label, _ in labelled)
    correct = 0
    for i, (label, grams) in enumerate(labelled):
        # The backoff is the training fold's majority: the held-out row's own label must not count.
        fold = counts - Counter([label])
        majority = fold.most_common(1)[0][0]
        votes = Counter()
        for gram in grams:
            for j, (other_label, other_grams) in enumerate(labelled):
                if j != i and gram in other_grams:
                    votes[other_label] += 1
        predicted = votes.most_common(1)[0][0] if votes else majority
        if predicted == label:
            correct += 1
    return {"n": n, "n_rows": len(labelled), "accuracy": round(correct / len(labelled), 4)}


def _shingles(text, n=8, cap=None):
    """Word n-gram shingles of a text, from at most ``cap`` positions (all when None)."""
    words = _words(text)
    if len(words) < n:
        return set()
    count = len(words) - n + 1
    return {" ".join(words[i : i + n]) for i in range(count if cap is None else min(cap, count))}


def _capped(text, n=8):
    """Whether the signature of ``text`` was built from fewer positions than it has."""
    return len(_words(text)) - n + 1 > MAX_SHINGLES_PER_RECORD


def _mix64(value):
    """splitmix64 finalizer: one deterministic bijection on 64-bit ints."""
    value = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (value ^ (value >> 31)) & 0xFFFFFFFFFFFFFFFF


def _minhash(shingle_set):
    """128 64-bit hashes of the shingle set (deterministic, no RNG).

    Each shingle hashes to one 64-bit seed; the 128 signature values are the
    minima over the set of the seed mixed with the hash index, so two sets with
    identical shingles always produce identical signatures.
    """
    if not shingle_set:
        return None
    seeds = [int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big")
             for s in sorted(shingle_set)]
    return tuple(min(_mix64(seed ^ (i * 0x9E3779B97F4A7C15)) for seed in seeds)
                 for i in range(_NUM_HASHES))


def _jaccard(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def contamination_audit(records, *, near_dup_jaccard=NEAR_DUP_JACCARD):
    """Cross-ID near-duplicate audit over receipt records.

    Each record needs a ``text`` (or ``prompt``/``output``) and an ``id`` (or
    ``record_id``); records without text are skipped and counted. Returns the
    schema dict with ``ok`` False when: two different IDs share identical text,
    a single record (same text) appears under more than one ID, or two records
    with different IDs are near-duplicates at the Jaccard threshold.
    """
    if len(records) > MAX_RECORDS:
        raise ValueError(f"{len(records):,} records, more than the limit of {MAX_RECORDS:,}; "
                         "an audit of the first ones would say nothing about the rest")
    indexed = []
    skipped = 0
    for index, record in enumerate(records):
        text = record.get("text") or record.get("prompt") or record.get("output") or ""
        if not text:
            skipped += 1
            continue
        indexed.append((_id_of(record, index), str(text)))
    if not indexed:
        return {"schema": BASELINE_SCHEMA, "ok": False, "n_records": 0,
                "skipped": skipped, "complete": False,
                "exact_duplicates": [], "near_duplicates": [],
                "findings": ["no record with text to audit"]}
    findings = []
    exact = []
    by_text = {}
    for record_id, text in indexed:
        by_text.setdefault(hashlib.sha256(text.encode("utf-8")).hexdigest(), []).append(record_id)
    for digest, ids in sorted(by_text.items()):
        if len(set(ids)) > 1:
            exact.append({"text_sha256": digest, "ids": sorted(set(ids))})
            findings.append(
                f"exact duplicate across ids: {sorted(set(ids))} share text {digest[:12]}")
    shingle_sets = [(record_id, _shingles(text, cap=MAX_SHINGLES_PER_RECORD)) for record_id, text in indexed]
    capped = [_capped(text) for _, text in indexed]
    signatures = [_minhash(shingles) for _, shingles in shingle_sets]
    bands = {}
    for position, signature in enumerate(signatures):
        if signature is None:
            continue
        for band in range(_BANDS):
            key = (band, signature[band * _ROWS_PER_BAND : (band + 1) * _ROWS_PER_BAND])
            bands.setdefault(key, []).append(position)
    candidates = set()
    complete = True
    for positions in bands.values():
        # A bucket's pairs are counted before they are made: one shared band over many records must not
        # grow the set past its budget (100,000 records in one bucket would be ~5e9 pairs).
        if len(candidates) + len(positions) * (len(positions) - 1) // 2 > MAX_CANDIDATE_PAIRS:
            complete = False
            continue
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                candidates.add((positions[i], positions[j]))
    if not complete:
        findings.append(
            f"audit incomplete: candidate pairs exceed {MAX_CANDIDATE_PAIRS}; "
            "near-duplicates were not checked for every pair")
    near = []
    for i, j in sorted(candidates):
        if indexed[i][0] == indexed[j][0]:
            continue
        # A capped signature only nominates the pair; the verdict is the full shingle sets' Jaccard.
        a = _shingles(indexed[i][1]) if capped[i] else shingle_sets[i][1]
        b = _shingles(indexed[j][1]) if capped[j] else shingle_sets[j][1]
        score = _jaccard(a, b)
        if score >= near_dup_jaccard:
            near.append({"ids": [indexed[i][0], indexed[j][0]],
                         "jaccard": round(score, 4)})
            findings.append(
                f"near-duplicate across ids: {indexed[i][0]} vs {indexed[j][0]} "
                f"jaccard {score:.3f}")
    return {"schema": BASELINE_SCHEMA, "ok": not findings, "n_records": len(indexed),
            "skipped": skipped, "complete": complete,
            "exact_duplicates": exact, "near_duplicates": near, "findings": findings}


def baseline_audit(rows, records=None, *, knn_k=1, wordgram_n=2,
                   near_dup_jaccard=NEAR_DUP_JACCARD):
    """Full baseline + contamination audit over eval rows.

    ``rows`` are the scored eval rows (label + numeric features + optional text).
    ``records`` is the receipt text records for the contamination audit; when
    omitted, the rows themselves are audited as records. ``ok`` is False when
    the contamination audit fails, or when no row is label-bearing.
    """
    majority = majority_baseline(rows)
    knn = knn_baseline(rows, k=knn_k)
    wordgram = wordgram_baseline(rows, n=wordgram_n)
    contamination = contamination_audit(
        records if records is not None else rows, near_dup_jaccard=near_dup_jaccard)
    findings = list(contamination.get("findings") or [])
    if majority.get("n", 0) == 0:
        findings.append("no label-bearing rows: baseline floors are undefined")
    return {"schema": BASELINE_SCHEMA, "ok": contamination["ok"] and not findings,
            "majority": majority, "knn": knn, "wordgram": wordgram,
            "contamination": contamination, "findings": findings}
