"""Matched ABBA benchmark: verbatim retired superblock_lint vs strided byte-table scan."""

import math
import statistics
import struct
import tempfile
import time
from pathlib import Path

from coreglass import model_stats
from coreglass import weight_axes as wa

IQ3_XXS, IQ4_XS = 18, 23


def _write_gguf(path, tensors):
    infos, parts, off = [], [], 0
    for name, dims, tid, data in tensors:
        pad = (-len(data)) % 32
        infos.append((name, dims, tid, off))
        parts.append(data + b"\x00" * pad)
        off += len(parts[-1])
    out = bytearray()
    out += struct.pack("<II", 0x46554747, 3)
    out += struct.pack("<QQ", len(infos), 0)
    for name, dims, tid, o in infos:
        nb = name.encode()
        out += struct.pack("<Q", len(nb)) + nb
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", tid, o)
    out += b"\x00" * ((-len(out)) % 32)
    out += b"".join(parts)
    path.write_bytes(bytes(out))
    return path


def ref_superblock_lint(path):
    """Verbatim pre-change superblock_lint for matched ABBA comparison."""
    p = Path(path)
    if not p.is_file() or p.suffix.lower() != ".gguf":
        raise ValueError(f"--superblock-lint needs a GGUF file: {p}")
    parts = [(file, model_stats.gguf_header(file))
             for file in model_stats.gguf_files(p, model_stats.gguf_header(p)["metadata"])]
    findings, tensors = [], []
    for file, data_start, t in [(file, header["data_start"], t) for file, header in parts for t in header["tensors"]]:
        with file.open("rb") as fh:
            blk = wa._LINT_TYPES.get(t["type"])
            if blk is None:
                continue
            spec = model_stats.GGML_TYPES[t["type"]]
            elems = math.prod(t["dims"]) if t["dims"] else 1
            nblocks = elems // spec[1]
            nbytes = nblocks * spec[2]
            fh.seek(data_start + t["offset"])
            buf = fh.read(nbytes)
            if len(buf) != nbytes:
                raise ValueError(f"{t['name']}: short read ({len(buf)} of {nbytes} B)")
            bad = {"zero_d": [], "negative_d": [], "nonfinite_d": [], "zero_sub_scales": []}
            for i in range(nblocks):
                base = i * spec[2]
                d = struct.unpack_from("<e", buf, base)[0]
                if not math.isfinite(d):
                    bad["nonfinite_d"].append(i)
                elif d == 0:
                    bad["zero_d"].append(i)
                elif d < 0:
                    bad["negative_d"].append(i)
                if t["type"] == IQ4_XS and d != 0:
                    (scales_h,) = struct.unpack_from("<H", buf, base + 2)
                    scales_l = buf[base + 4:base + 8]
                    ls = [((scales_l[j >> 1] >> (4 * (j & 1))) & 0xF)
                          | (((scales_h >> (2 * j)) & 3) << 4)
                          for j in range(8)]
                    if all(v == 32 for v in ls):
                        bad["zero_sub_scales"].append(i)
            entry = {"name": t["name"], "type": blk, "blocks": nblocks}
            listed = {k: v[:wa._MAX_LISTED] for k, v in bad.items() if v}
            entry["counts"] = {k: len(v) for k, v in bad.items() if v}
            entry["listed_blocks"] = listed
            tensors.append(entry)
            for kind, blocks in bad.items():
                if not blocks:
                    continue
                findings.append({"kind": f"superblock-{kind.replace('_', '-')}",
                                 "tensor": t["name"], "type": blk,
                                 "blocks": len(blocks),
                                 "block_indices": blocks[:wa._MAX_LISTED],
                                 "detail": wa._LINT_DETAILS[kind]})
    return {"schema": wa.LINT_SCHEMA, "file": str(path),
            "linted_tensors": len(tensors), "tensors": tensors,
            "ok": not findings, "findings": findings}


def main():
    import random
    rng = random.Random(42)
    nblocks = 16384
    # Realistic mixed scales (including uniform random scales_h so 0xAA bytes occur at natural 1/256 rate).
    palette_iq4 = [
        struct.pack("<eH", 0.25 + (k % 16) * 0.125, rng.randrange(0x10000)) + rng.randbytes(4) + rng.randbytes(128)
        for k in range(256)
    ]
    bad_iq4 = struct.pack("<eH", 1.25, 0xAAAA) + b"\x00\x00\x00\x00" + bytes(128)
    palette_iq3 = [struct.pack("<e", 0.25 + (k % 16) * 0.125) + rng.randbytes(96) for k in range(256)]
    neg_iq3 = struct.pack("<e", -0.5) + bytes(96)

    iq4_realistic = b"".join(palette_iq4) * (nblocks // 256)
    iq4_sparse = bytearray(iq4_realistic)
    iq4_sparse[136 * 100:136 * 101] = bad_iq4
    iq4_sparse[136 * 9000:136 * 9001] = struct.pack("<eH", 0.0, 0) + bytes(132)
    iq3_realistic = b"".join(palette_iq3) * (nblocks // 256)
    iq3_sparse = bytearray(iq3_realistic)
    iq3_sparse[98 * 42:98 * 43] = neg_iq3

    tensors = [
        *((f"blk.{i}.attn_q.weight", [nblocks * 256, 1], IQ4_XS, iq4_realistic) for i in range(6)),
        ("blk.6.ffn_gate.weight", [nblocks * 256, 1], IQ4_XS, bytes(iq4_sparse)),
        *((f"blk.{i}.ffn_down.weight", [nblocks * 256, 1], IQ3_XXS, iq3_realistic) for i in range(4)),
        ("blk.4.ffn_up.weight", [nblocks * 256, 1], IQ3_XXS, bytes(iq3_sparse)),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_gguf(Path(tmp) / "bench.gguf", tensors)
        ref_cpu, new_cpu, ref_wall, new_wall = [], [], [], []
        for _ in range(4):
            for arm in ("A", "B", "B", "A"):
                t0_c, t0_w = time.process_time(), time.perf_counter()
                res = ref_superblock_lint(path) if arm == "A" else wa.superblock_lint(path)
                dc, dw = time.process_time() - t0_c, time.perf_counter() - t0_w
                if arm == "A":
                    ref_cpu.append(dc)
                    ref_wall.append(dw)
                    ref_res = res
                else:
                    new_cpu.append(dc)
                    new_wall.append(dw)
                    new_res = res
            assert ref_res == new_res, "parity mismatch!"

        rc, nc = statistics.median(ref_cpu), statistics.median(new_cpu)
        rw, nw = statistics.median(ref_wall), statistics.median(new_wall)
        print(f"blocks={nblocks * len(tensors):,} ({len(tensors)} tensors, {path.stat().st_size / 2**20:.1f} MiB)")
        print(f"CPU  median: ref={rc * 1e3:.2f} ms  new={nc * 1e3:.2f} ms  speedup={rc / nc:.2f}x")
        print(f"Wall median: ref={rw * 1e3:.2f} ms  new={nw * 1e3:.2f} ms  speedup={rw / nw:.2f}x")


if __name__ == "__main__":
    main()
