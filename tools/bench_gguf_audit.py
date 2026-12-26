#!/usr/bin/env python3
"""Matched ABBA benchmark for coreglass.gguf_audit buffered header parsing vs baseline."""

from __future__ import annotations

import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coreglass import gguf_audit as fast_mod


def _load_baseline():
    src = subprocess.check_output(
        ["git", "show", "origin/main:coreglass/gguf_audit.py"],
        cwd=ROOT, text=True,
    )
    ns = {"__name__": "coreglass.gguf_audit_base", "__package__": "coreglass"}
    exec(compile(src, "origin/main:coreglass/gguf_audit.py", "exec"), ns)
    return ns


def _write_llm_gguf(path: Path, vocab=152_000, merges=50_000, n_tensors=800):
    buf = bytearray()
    buf += struct.pack("<IIQQ", fast_mod.GGUF_MAGIC, 3, n_tensors, 6)

    def add_str(s: str):
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    add_str("general.architecture")
    buf += struct.pack("<I", 8)
    add_str("qwen2")
    add_str("general.alignment")
    buf += struct.pack("<II", 4, 32)
    add_str("tokenizer.ggml.tokens")
    buf += struct.pack("<IIQ", 9, 8, vocab)
    for i in range(vocab):
        b = f"tok_{i}".encode("ascii")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)
    add_str("tokenizer.ggml.scores")
    buf += struct.pack("<IIQ", 9, 6, vocab)
    buf.extend(struct.pack(f"<{vocab}f", *([0.0] * vocab)))
    add_str("tokenizer.ggml.token_type")
    buf += struct.pack("<IIQ", 9, 5, vocab)
    buf.extend(struct.pack(f"<{vocab}i", *([1] * vocab)))
    add_str("tokenizer.ggml.merges")
    buf += struct.pack("<IIQ", 9, 8, merges)
    for i in range(merges):
        b = f"a{i} b{i}".encode("ascii")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)
    for i in range(n_tensors):
        add_str(f"blk.{i // 10}.attn_q.weight")
        buf += struct.pack("<IQQIQ", 2, 4096, 4096, 12, i * 4096)
    path.write_bytes(bytes(buf))
    return len(buf)


def _abba(fn_a, fn_b, blocks=11):
    # Warmup + parity check
    assert fn_a() == fn_b(), "baseline and candidate outputs differ!"
    a_times, b_times = [], []
    for _ in range(blocks):
        for tag, fn, dst in (("A", fn_a, a_times), ("B", fn_b, b_times),
                             ("B", fn_b, b_times), ("A", fn_a, a_times)):
            t0 = time.perf_counter()
            fn()
            dst.append((time.perf_counter() - t0) * 1e3)
    med_a = statistics.median(a_times)
    med_b = statistics.median(b_times)
    return med_a, med_b, med_a / med_b


def main():
    base = _load_baseline()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "llm.gguf"
        sz = _write_llm_gguf(p)
        print(f"Synthetic LLM GGUF header: {sz / 1e6:.2f} MB (152k vocab, 50k merges, 800 tensors)")
        a1, b1, x1 = _abba(lambda: base["read_gguf_header"](p), lambda: fast_mod.read_gguf_header(p))
        print(f"read_gguf_header (full kv): baseline={a1:.2f} ms  fast={b1:.2f} ms  speedup={x1:.2f}x")
        a2, b2, x2 = _abba(lambda: base["audit"]([p]), lambda: fast_mod.audit([p]))
        print(f"audit([p]) (skip unused kv): baseline={a2:.2f} ms  fast={b2:.2f} ms  speedup={x2:.2f}x")


if __name__ == "__main__":
    main()
