"""Benchmark integrity gates for tok/s receipts (#14065 degeneration, #14070 Dally tax)."""

from __future__ import annotations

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
    checked = [t for t in texts if t and len(t) >= min_chars]
    if not checked:
        return False, [
            f"no output long enough to check (0 of {len(texts)} sample(s) >= {min_chars} chars)"
        ]
    for i, text in enumerate(checked):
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


_CU_LOCAL = re.compile(r"^\s*LOCAL\s*:\s*(\d+)\s*$", re.IGNORECASE | re.MULTILINE)


def cuobjdump_local_zero_gate(text: str) -> tuple[bool, list[str]]:
    """cuobjdump --dump-resource-usage: every LOCAL slot must be 0 (no local-memory spill)."""
    locals_ = [int(m.group(1)) for m in _CU_LOCAL.finditer(text)]
    if not locals_:
        return True, []
    bad = [n for n in locals_ if n != 0]
    if not bad:
        return True, []
    return False, [f"cuobjdump LOCAL != 0 on {len(bad)} function(s) (values include {sorted(set(bad))[:5]})"]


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
