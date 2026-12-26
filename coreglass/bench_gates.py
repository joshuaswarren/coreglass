"""Benchmark integrity gates for tok/s receipts (#14065 degeneration, #14070 Dally
tax, Workbook #359 SLC hot-cache rotation)."""

from __future__ import annotations

import math
import re
from collections import Counter


def dally_tax_bytes_per_layer(
    *,
    hidden_size: int,
    batch: int = 1,
    seq_len: int = 1,
    bytes_per_activation: int = 2,
) -> int:
    """Bill Dally intermediate-activation DRAM round-trip per layer (write + read)."""
    if hidden_size <= 0 or batch <= 0 or seq_len <= 0 or bytes_per_activation <= 0:
        raise ValueError("dally tax expects positive hidden_size, batch, seq_len, and bytes")
    return 2 * batch * seq_len * hidden_size * bytes_per_activation


def dally_tax_total_bytes(*, n_layers: int, hidden_size: int, **kw) -> int:
    if n_layers <= 0:
        raise ValueError("n_layers must be positive")
    return n_layers * dally_tax_bytes_per_layer(hidden_size=hidden_size, **kw)


def degeneration_metrics(text: str) -> dict[str, float]:
    """Whitespace and repetition signals for a single completion."""
    if not text:
        return {"whitespace_ratio": 1.0, "max_run_repeat": 0.0, "unique_token_ratio": 0.0}
    ws = sum(1 for c in text if c.isspace())
    whitespace_ratio = ws / len(text)
    tokens = text.split()
    uniq = len(set(tokens)) / len(tokens) if tokens else 0.0
    max_run = 1
    if tokens:
        run, last = 1, tokens[0]
        for tok in tokens[1:]:
            if tok == last:
                run += 1
                max_run = max(max_run, run)
            else:
                run, last = 1, tok
    max_run_repeat = max_run / len(tokens) if tokens else 0.0
    grams = Counter(text[i : i + 4] for i in range(max(0, len(text) - 3)))
    top_gram_share = (max(grams.values()) / sum(grams.values())) if grams else 0.0
    return {
        "whitespace_ratio": whitespace_ratio,
        "max_run_repeat": max_run_repeat,
        "unique_token_ratio": uniq,
        "top_quadgram_share": top_gram_share,
    }


def degeneration_gate(
    texts: list[str],
    *,
    max_whitespace_ratio: float = 0.55,
    min_unique_token_ratio: float = 0.25,
    max_token_run_share: float = 0.45,
    max_quadgram_share: float = 0.65,
    min_chars: int = 32,
) -> tuple[bool, list[str]]:
    """Return (ok, reasons). Fails closed when outputs look like whitespace/repetition
    spam, and when no output is long enough to check."""
    reasons: list[str] = []
    checked = [(i, t) for i, t in enumerate(texts) if t and len(t) >= min_chars]
    if not checked:
        return False, [
            f"no output long enough to check (0 of {len(texts)} sample(s) >= {min_chars} chars)"
        ]
    for i, text in checked:
        m = degeneration_metrics(text)
        if m["whitespace_ratio"] > max_whitespace_ratio:
            reasons.append(
                f"sample {i}: whitespace ratio {m['whitespace_ratio']:.2f} > {max_whitespace_ratio}"
            )
        if m["unique_token_ratio"] < min_unique_token_ratio:
            reasons.append(
                f"sample {i}: unique token ratio {m['unique_token_ratio']:.2f} < {min_unique_token_ratio}"
            )
        if m["max_run_repeat"] > max_token_run_share:
            reasons.append(
                f"sample {i}: repeated-token run share {m['max_run_repeat']:.2f} > {max_token_run_share}"
            )
        if m["top_quadgram_share"] > max_quadgram_share:
            reasons.append(
                f"sample {i}: top quadgram share {m['top_quadgram_share']:.2f} > {max_quadgram_share}"
            )
    return not reasons, reasons


# --- Workbook #359 (DeeStiz/quench): the hot-cache microbenchmark illusion ---
# A decode microbenchmark that re-reads the same weight buffer every pass runs
# out of Apple Silicon's SLC (system level cache), not DRAM: the passes after
# the first measure cache bandwidth and report a tok/s the cold path never
# delivers (quench rotates 8 distinct weight buffers in `src/tuning.c` for
# exactly this reason). The helpers below plan and gate that rotation.

SLC_ROTATION_BUFFERS = 8


def _finite(value) -> bool:
    # a JSON integer too large for a float raises OverflowError from
    # math.isfinite, not False: json.loads admits arbitrary-precision
    # literals, and a 10**400 weight_bytes must refuse by name, not crash
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def slc_rotation_plan(weight_bytes, *, buffers=SLC_ROTATION_BUFFERS, slc_bytes=None):
    """The weight-buffer rotation plan for a weight-reading microbenchmark:
    `buffers` distinct equal-size weight buffers, pass `i` reading buffer
    `i % buffers`, so no buffer's pages stay SLC-resident between passes and
    the run measures cold-DRAM bandwidth.

    `exceeds_slc` is None while the SLC size is unknown — "unknown" is honest,
    never a fabricated comparison. `defeats_slc` is True only when the
    rotation is deep enough (>= 8 buffers) AND, when the SLC size is known,
    the rotated footprint is larger than the SLC."""
    if isinstance(weight_bytes, bool) or not isinstance(weight_bytes, (int, float)) \
            or not _finite(weight_bytes) or weight_bytes <= 0:
        raise ValueError("slc_rotation_plan expects a positive finite weight_bytes")
    if isinstance(buffers, bool) or not isinstance(buffers, int) or buffers < 2 \
            or not _finite(buffers):
        raise ValueError("the rotation needs a finite integer of at least 2 weight buffers")
    if slc_bytes is not None and (isinstance(slc_bytes, bool)
                                  or not isinstance(slc_bytes, (int, float))
                                  or not _finite(slc_bytes) or slc_bytes <= 0):
        raise ValueError("slc_bytes must be a positive finite number or None")
    total = weight_bytes * buffers
    exceeds = None if slc_bytes is None else total > slc_bytes
    return {"buffers": buffers, "weight_bytes": weight_bytes, "total_bytes": total,
            "slc_bytes": slc_bytes, "exceeds_slc": exceeds,
            "defeats_slc": buffers >= SLC_ROTATION_BUFFERS and exceeds is not False,
            "prov": "modeled",
            "note": "pass i reads weight buffer i % buffers, so no buffer's "
                    "pages stay SLC-resident between passes and the run "
                    "measures cold-DRAM bandwidth, not SLC bandwidth"}


def rotation_index(pass_index, buffers=SLC_ROTATION_BUFFERS):
    """Which weight buffer pass `pass_index` reads. Negative passes are a
    harness bug, not a wrap-around."""
    if isinstance(buffers, bool) or not isinstance(buffers, int) or buffers < 2:
        raise ValueError("the rotation needs at least 2 weight buffers")
    if isinstance(pass_index, bool) or not isinstance(pass_index, int) or pass_index < 0:
        raise ValueError("pass_index must be a non-negative integer")
    return pass_index % buffers


def _one_rotation_block(block, where) -> list[str]:
    reasons = []
    if not isinstance(block, dict):
        return [f"{where}: weight_buffer_rotation must be an object, got {type(block).__name__}"]
    buffers = block.get("buffers")
    if isinstance(buffers, bool) or not isinstance(buffers, int):
        reasons.append(f"{where}: weight_buffer_rotation.buffers must be an integer")
    elif not _finite(buffers):
        # 10**400 fits isinstance(int) but overflows at `buffers * weight`
        reasons.append(f"{where}: weight_buffer_rotation.buffers must be a finite integer")
    elif buffers < SLC_ROTATION_BUFFERS:
        reasons.append(f"{where}: rotation of {buffers} weight buffer(s) is too shallow "
                       f"to defeat the SLC — use >= {SLC_ROTATION_BUFFERS}")
    weight = block.get("weight_bytes")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) \
            or not _finite(weight) or weight <= 0:
        reasons.append(f"{where}: weight_buffer_rotation.weight_bytes must be a positive finite number")
    slc = block.get("slc_bytes")
    if slc is None:
        # Fail closed: without the SLC size nothing shows the rotated
        # footprint actually leaves the cache (post-#257 w71: 8 x 1 KiB
        # buffers passed with the SLC size missing).
        reasons.append(f"{where}: weight_buffer_rotation.slc_bytes is required — "
                       "an unknown SLC size can never be shown defeated")
    elif isinstance(slc, bool) or not isinstance(slc, (int, float)) \
            or not _finite(slc) or slc <= 0:
        reasons.append(f"{where}: weight_buffer_rotation.slc_bytes must be a positive finite number")
    elif (isinstance(buffers, int) and not isinstance(buffers, bool)
          and _finite(buffers)
          and isinstance(weight, (int, float)) and not isinstance(weight, bool)
          and _finite(weight) and weight > 0 and buffers * weight <= slc):
        reasons.append(f"{where}: rotated footprint {buffers} x {weight:g} B = {buffers * weight:g} B "
                       f"still fits the declared SLC ({slc:g} B) — the passes after the first "
                       "measure SLC bandwidth, not DRAM")
    return reasons


def slc_rotation_gate(doc) -> tuple[bool, list[str]]:
    """(ok, reasons) for a tok/s receipt that ranks repeated passes over the
    same weights. Fails closed: a receipt with no `weight_buffer_rotation`
    declaration is a hot-cache illusion risk, never a clean pass. The
    declaration is one object or a non-empty list of them (one per swept
    kernel, quench `tuning.c` style). Give one receipt, an array of
    receipts, or exactly one of `runs` and `benchmarks` containing an
    array of receipts. Every receipt in an array needs its own declaration.
    `slc_bytes` is required in each block: the gate cannot prove a rotation
    defeats an SLC whose size was never declared."""
    reasons: list[str] = []
    if isinstance(doc, list):
        docs = doc
    elif isinstance(doc, dict) and ("runs" in doc or "benchmarks" in doc):
        if "runs" in doc and "benchmarks" in doc:
            return False, ["receipt: use either runs or benchmarks, not both"]
        key = "runs" if "runs" in doc else "benchmarks"
        docs = doc[key]
        if not isinstance(docs, list):
            return False, [f"receipt.{key} must be an array of receipts"]
    else:
        docs = [doc]
    if not docs:
        return False, ["no receipt to check — an empty document is not a clean pass"]
    for i, d in enumerate(docs):
        where = f"receipts[{i}]" if len(docs) > 1 else "receipt"
        block = d.get("weight_buffer_rotation") if isinstance(d, dict) else None
        if block is None:
            reasons.append(
                f"{where}: no weight_buffer_rotation declaration — a repeated-pass "
                "weight benchmark can run SLC-resident and report cache "
                "bandwidth as tok/s (declare {buffers, weight_bytes, slc_bytes})")
        elif isinstance(block, list):
            if not block:
                reasons.append(f"{where}: weight_buffer_rotation is an empty list")
            for j, b in enumerate(block):
                reasons += _one_rotation_block(b, f"{where}.weight_buffer_rotation[{j}]")
        else:
            reasons += _one_rotation_block(block, f"{where}.weight_buffer_rotation")
    return not reasons, reasons


_CU_RESOURCE_ROW = re.compile(
    r"^\s*(?:REG|STACK|SHARED|LOCAL|CONSTANT\[[0-9]+\]|TEXTURE|SURFACE|SAMPLER)\s*:", re.I)
_CU_RESOURCE_FUNCTION = re.compile(r"^\s*Function\s+(\S+)\s*:\s*$", re.I)
_CU_SECTION = re.compile(r"^\s*(?:Fatbin\b|arch\s*=|Function\s*:|ptxas\b|Resource usage:)", re.I)
_CU_LOCAL = re.compile(r"(?<!\S)LOCAL[ \t]*:[ \t]*([^ \t]*)", re.I)
# Substring covering sets for the resource-line regexes: every line that can
# match the pattern carries one of these (case-folded) tokens, so a failing
# `in` probe skips the match call. Order of checks below mirrors the old
# elif chain: function header > section reset > resource row.
_CU_FUNCTION_GATE = "function"
_CU_SECTION_GATE = ("fatbin", "arch", "function", "ptxas", "resource")
_CU_ROW_GATE = ("reg", "stack", "shared", "local", "constant",
                "texture", "surface", "sampler")


def cuobjdump_resource_lines(text: str):
    """Yield (line number, function scope, row text); row text is None at a header."""
    scope = None
    for line_no, line in enumerate(text.splitlines(), 1):
        ll = line.lower()
        if _CU_FUNCTION_GATE in ll and (match := _CU_RESOURCE_FUNCTION.match(line)):
            scope = (line_no, match[1])
            yield line_no, scope, None
        elif any(g in ll for g in _CU_SECTION_GATE) and _CU_SECTION.match(line):
            scope = None
        elif ":" in ll and any(g in ll for g in _CU_ROW_GATE) \
                and _CU_RESOURCE_ROW.match(line):
            yield line_no, scope, line


def cuobjdump_local_zero_gate(text: str) -> tuple[bool | None, list[str]]:
    """Check LOCAL in packed or wrapped cuobjdump resource rows.

    True requires zero in every observed resource block; False means a
    nonzero, malformed, or omitted value in a named block. None means this
    input carries no applicable local-memory evidence (e.g. SASS only).
    """
    reasons = []
    named_blocks = {}
    nonzero = set()
    bad_blocks = set()
    observed = False
    for line_no, scope, line in cuobjdump_resource_lines(text):
        if line is None:
            # A capture cut immediately after the header still names a kernel
            # whose LOCAL count must be checked, not silently forgotten.
            named_blocks[scope] = False
            continue
        for match in _CU_LOCAL.finditer(line):
            observed = True
            if scope is not None:
                named_blocks[scope] = True
            token = match[1]
            digits = token.lstrip("0") or "0"
            if not token.isascii() or not token.isdecimal() or len(digits) > 20 or int(digits) >= 2**64:
                reasons.append(f"cuobjdump line {line_no}: invalid LOCAL count {token[:40]!r}")
                continue
            if value := int(digits):
                nonzero.add(value)
                bad_blocks.add(scope if scope is not None else (line_no, None))
    for (_, name), has_local in named_blocks.items():
        if not has_local:
            reasons.append(f"cuobjdump {name}: missing LOCAL count")
    if nonzero:
        reasons.append(f"cuobjdump LOCAL != 0 on {len(bad_blocks)} function(s) "
                       f"(values include {sorted(nonzero)[:5]})")
    return (False if reasons else True if observed else None), reasons


# Workbook #248 clean-room transfer — Author-Model: Devin (SWE-2 High).
# Static compile-artifact checks on CUDA kernels: the `local_spill_bytes == 0`
# footprint gate, the 128 KiB L1 instruction-cache bound, and SM100-only
# opcodes (`tcgen05`) compiled for SM120-class parts (GB10, RTX 5060 Ti).

SASS_INSTR_BYTES = 16          # fixed-width SASS encoding since Volta
L1_ICACHE_BYTES = 128 * 1024   # L1 instruction cache on recent SMs
_SM_MAJOR = re.compile(r"^sm_(\d+)", re.IGNORECASE)


def local_spill_bytes(kernel: dict) -> int:
    """A kernel's local-memory spill footprint: ptxas spill stores+loads bytes
    plus the per-thread local allocation. Either arm can be the only measured
    one (a dump-sass section carries lmem without a ptxas spill count)."""
    return ((kernel.get("spill_stores") or 0) + (kernel.get("spill_loads") or 0)
            + (kernel.get("local_mem_bytes") or kernel.get("lmem") or 0))


def icache_over_bytes(instr_count) -> int:
    """Bytes a kernel's SASS body sits past the 128 KiB L1 I-cache; 0 when it
    fits or the count is unmeasured (an unknown count is unknown, never zero)."""
    if not isinstance(instr_count, int) or isinstance(instr_count, bool) or instr_count <= 0:
        return 0
    return max(0, instr_count * SASS_INSTR_BYTES - L1_ICACHE_BYTES)


def tcgen05_arch_ok(arch) -> bool | None:
    """Whether `arch` executes tcgen05 ops (the SM100 family: B200 and B300).
    None when the arch is unrecorded or unparseable — unknown, never a clean pass."""
    if not isinstance(arch, str):
        return None
    m = _SM_MAJOR.match(arch)
    if not m:
        return None
    return int(m.group(1)) in (100, 101, 103)


# Workbook #271/#274 transfer — ddalcu/mlx-serve#1987 + Anthropic System Card §8.10.1.
# Context accounting fields a tok/s receipt must declare so a consumer can tell a
# clean measurement from one that measured compaction, injected headroom text or
# out-of-context failures instead of the model.

_CONTEXT_FIELDS = ("context_limit", "compaction_enabled", "remaining_tokens_injected",
                   "ooc_before_submit_rate")


def context_integrity_gate(fields: dict) -> tuple[bool, list[str], dict]:
    """(ok, reasons, normalized) over a receipt's context fields. Unknown stays
    unknown: an absent field normalizes to None and never flags by itself."""
    limit = fields.get("context_limit")
    compaction = fields.get("compaction_enabled")
    injected = fields.get("remaining_tokens_injected")
    rate = fields.get("ooc_before_submit_rate")
    reasons: list[str] = []
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            reasons.append(f"context_limit {limit!r} is not a positive token count")
    else:
        limit = None
    if compaction is not None and not isinstance(compaction, bool):
        reasons.append(f"compaction_enabled {compaction!r} is not a boolean")
    elif compaction is True:
        reasons.append("compaction_enabled — the run measured compaction, not the model "
                       "(tokens summarized away are invisible to this score)")
    if injected is not None:
        if isinstance(injected, bool) or not isinstance(injected, int) or injected < 0:
            reasons.append(f"remaining_tokens_injected {injected!r} is not a non-negative count")
        elif injected > 0:
            reasons.append(f"remaining_tokens_injected={injected} — injected headroom text "
                           "changes the prompt distribution")
    if rate is not None:
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0.0 <= rate <= 1.0:
            reasons.append(f"ooc_before_submit_rate {rate!r} is not a rate in [0, 1]")
        elif rate > 0.0:
            reasons.append(f"ooc_before_submit_rate={rate:g} — out-of-context failures "
                           "before submit poison the sample")
    normalized = dict(zip(_CONTEXT_FIELDS, (limit, compaction, injected, rate)))
    return not reasons, reasons, normalized


def cuda_static_checks(label: str, kernel: dict, *, arch=None, instr_count=None,
                       tcgen05_ops=0) -> list[str]:
    """The Workbook #248 static checks over one kernel's facts; violation strings
    (empty when clean or when every input is unmeasured)."""
    flags = []
    spills = local_spill_bytes(kernel)
    if spills:
        flags.append(f"{label}: local_spill_bytes={spills} B != 0 — "
                     "register spill / local-memory traffic")
    over = icache_over_bytes(instr_count if instr_count is not None
                             else kernel.get("sass_instrs"))
    if over:
        instrs = instr_count if instr_count is not None else kernel.get("sass_instrs")
        flags.append(f"{label}: {instrs} SASS instrs ≈ "
                     f"{instrs * SASS_INSTR_BYTES // 1024} KiB code — "
                     f"{over} B past the 128 KiB L1 I-cache")
    ok = tcgen05_arch_ok(arch)
    if ok is False and tcgen05_ops:
        flags.append(f"{label}: {tcgen05_ops} tcgen05 ops compiled for {arch} — "
                     "tcgen05 needs SM100 (B200); SM120-class parts cannot run it")
    return flags
