#!/usr/bin/env python3
"""ABBA benchmark: streamed weights-audit row scan vs the retired per-row loops.

A = `_ref_stats` / `_ref_cosines` — the pre-change `_row_stats` /
`_row_cosines`, kept verbatim below: one ``fh.seek`` + ``fh.read`` +
``struct.unpack`` per row, then a Python ``sum`` generator over every
element. B = the shipped versions, which read the tensor in multi-MiB
blocks, hand F32/F64 rows out as zero-copy memoryview slices, compute
norms with ``math.dist`` in C, and compute the dot with ``sum(map(mul,
...))`` — the same products in the same order as the retired generator.

The workload is a realistic W_E/W_U audit: two safetensors files
(vocab x hidden F32), scored exactly the way ``boundary_audit`` does —
per-row L2 norms on each matrix plus per-row sibling cosines. Rounds run
A B B A so cache warmth and clock drift land on both sides evenly. Every
round asserts parity within 1e-12 relative (``math.dist`` accumulates in
C with compensation, so norms can differ from the retired naive sum only
in the last ulp; the dot products are bit-identical).

Usage: tools/bench_weights_audit_rows.py [vocab = 8192] [hidden = 768] [rounds = 4]
"""
import json
import math
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import weights_audit as wa


def _write_safetensors(path, name, dtype, shape, values):
    code = wa._DTYPES[dtype][0]
    n = 1
    for d in shape:
        n *= d
    assert n == len(values)
    raw = struct.pack(f"<{n}{code}", *values)
    header = {name: {"dtype": dtype, "shape": shape,
                     "data_offsets": [0, len(raw)]}}
    head = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(head)) + head + raw)


# --- the retired _row_stats / _row_cosines, verbatim ---
def _ref_stats(path, name, meta, data_start):
    spec = wa._DTYPES[meta["dtype"]]
    if spec is None:
        raise wa.AuditError(f"{name}: unsupported dtype {meta['dtype']}")
    vocab = meta["shape"][0]
    norms = []
    with open(path, "rb") as fh:
        for i in range(vocab):
            row = wa._row_values(fh, data_start, meta, i)
            norms.append(math.sqrt(sum(v * v for v in row)))
    return norms


def _ref_cosines(a, b):
    (pa, na, ma, sa), (pb, nb, mb, sb) = a, b
    vocab, hidden = ma["shape"]
    out = []
    with open(pa, "rb") as fa, open(pb, "rb") as fb:
        for i in range(vocab):
            ra = wa._row_values(fa, sa, ma, i)
            rb = wa._row_values(fb, sb, mb, i)
            dot = sum(x * y for x, y in zip(ra, rb))
            na_ = math.sqrt(sum(x * x for x in ra))
            nb_ = math.sqrt(sum(y * y for y in rb))
            out.append(dot / (na_ * nb_) if na_ > 0 and nb_ > 0 else None)
    return out
# --- end retired code ---


def _audit_ref(embed, unembed):
    (pa, ma, sa), (pb, mb, sb) = embed, unembed
    norms_a = _ref_stats(pa, "e", ma, sa)
    norms_b = _ref_stats(pb, "u", mb, sb)
    cosines = _ref_cosines((pa, "e", ma, sa), (pb, "u", mb, sb))
    return norms_a, norms_b, cosines


def _audit_new(embed, unembed):
    (pa, ma, sa), (pb, mb, sb) = embed, unembed
    norms_a = wa._row_stats(pa, "e", ma, sa)
    norms_b = wa._row_stats(pb, "u", mb, sb)
    cosines = wa._row_cosines((pa, "e", ma, sa), (pb, "u", mb, sb),
                            norms_a, norms_b)
    return norms_a, norms_b, cosines


def _check_parity(ref, new):
    for r, n, label in zip(ref, new, ("norms_a", "norms_b", "cosines")):
        assert len(r) == len(n), label
        for i, (rv, nv) in enumerate(zip(r, n)):
            if rv is None or nv is None:
                assert rv is nv, (label, i)
            else:
                assert math.isclose(rv, nv, rel_tol=1e-12, abs_tol=1e-12), \
                    (label, i, rv, nv)


def main():
    vocab = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    hidden = int(sys.argv[2]) if len(sys.argv) > 2 else 768
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 4

    with tempfile.TemporaryDirectory() as tmp:
        pa = Path(tmp) / "model-00001.safetensors"
        pb = Path(tmp) / "model-00002.safetensors"
        # a cheap deterministic spread of row magnitudes/directions
        flat = []
        for i in range(vocab * hidden):
            flat.append(math.sin(i * 0.61803398875) * (1 + (i % 97) / 97))
        _write_safetensors(pa, "model.embed_tokens.weight",
                           "F32", [vocab, hidden], flat)
        _write_safetensors(pb, "lm_head.weight",
                           "F32", [vocab, hidden], flat[::-1])
        ia, _, sa = wa.safetensors_index(pa)
        ib, _, sb = wa.safetensors_index(pb)
        embed = (pa, ia["model.embed_tokens.weight"], sa)
        unembed = (pb, ib["lm_head.weight"], sb)

        want = _audit_ref(embed, unembed)
        wall = {"ref": [], "new": []}
        cpu = {"ref": [], "new": []}
        for r in range(rounds):
            for arm in (("ref", "new") if r % 2 == 0 else ("new", "ref")):
                fn = _audit_ref if arm == "ref" else _audit_new
                w, c = time.perf_counter(), time.process_time()
                out = fn(embed, unembed)
                cpu[arm].append(time.process_time() - c)
                wall[arm].append(time.perf_counter() - w)
                _check_parity(want, out)

    med_ref = statistics.median(cpu["ref"])
    med_new = statistics.median(cpu["new"])
    wall_ref = statistics.median(wall["ref"])
    wall_new = statistics.median(wall["new"])
    print(f"vocab={vocab} hidden={hidden} rounds={rounds} (F32 x2 tensors)")
    print("process cpu seconds/round (contention-immune metric):")
    print(f"  ref (per-row seek/read/unpack + Python sums): "
          f"{med_ref:8.3f}  {cpu['ref']}")
    print(f"  new (block stream + views + math.dist/map): "
          f"{med_new:8.3f}  {cpu['new']}")
    print(f"  cpu speedup: {med_ref / med_new:.2f}x")
    print(f"wall median/round: ref {wall_ref:.3f}s, new {wall_new:.3f}s "
          f"({wall_ref / wall_new:.2f}x)")


if __name__ == "__main__":
    main()
