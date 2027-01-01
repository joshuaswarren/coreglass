#!/usr/bin/env python3
"""G26: how the pinned vision program of `ane_vision_host.py` was built. Not run in CI.

1. `mil`: translate the fixed-shape ONNX recogniser to one fp16 MIL function and a weight blob.
   Needs numpy, onnx and onnxruntime.
2. On a Mac, compile `model.mil` for `h13` with `ane-compile-hwx` from ane-linux-experiments.
3. `anec`: convert the HWX for libane. Standard library only.

    python3 -m tools.ci.ane_vision_build mil inference.onnx DIR
    ane-compile-hwx DIR DIR/hwx h13
    python3 -m tools.ci.ane_vision_build anec DIR/hwx/model.hwx DIR/weights.bin ocr.anec \\
        --converter ane-linux-experiments/tools/hwxv2-to-anec.py

Step 3 exists because the converter's own command line does not stamp the queue id 0x40 into the
tasks. The ANE never finishes such a program, and a second submit then wedges the engine until a
reboot. `anec` stamps the id and refuses a program whose tasks do not form one complete chain or
do not use the surfaces that the header describes.

`anec` also sets the header's td_size to the first task's length (word 1 bits 16:24 of task 0,
one more word). The firmware dispatches the bootstrap task from the header's td_size, so the
converter's clamp to 0x1f8 truncated this model's 0x274-byte bootstrap and the engine never
finished it: `tm completion failed: -110, finish lines=0`. The clamp is kept as the default;
the true bootstrap length is passed with `td_size_override`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import struct
import sys
from pathlib import Path

from tools.ci.ane_vision_host import INPUT_BYTES, OUTPUT_BYTES, PROGRAM_SHA256

INPUT_SHAPE, OUTPUT_SHAPE = (1, 3, 48, 320), (1, 40, 1, 438)
HEADER_BYTES, TILE_BYTES, QUEUE_ID = 4096, 512, 0x40
INPUT_CHANNEL, OUTPUT_CHANNEL = 5, 4


def check_anec(data):
    """Raise ValueError unless every task is queued, chained and bound to the header's surfaces."""
    if len(data) < HEADER_BYTES + 8:
        raise ValueError("truncated program header")
    size, task_bytes, count, _, _, sources, targets = struct.unpack_from("<QIIQQII", data, 0)
    tiles = struct.unpack_from("<32I", data, 40)
    if len(data) != HEADER_BYTES + size or (sources, targets) != (1, 1):
        raise ValueError("unexpected program header")
    # The firmware dispatches the bootstrap task as exactly td_size bytes from the stream, and
    # task 0 declares its own length in word 1 bits 16:24 (words less one). A clamp here that is
    # shorter than the declared task 0 truncates its register records and hangs the engine.
    first, = struct.unpack_from("<I", data, HEADER_BYTES + 4)
    declared = (((first >> 16) & 0x1FF) + 1) * 4
    if task_bytes != declared:
        raise ValueError(f"the header's td_size is {task_bytes:#x}, the first task declares {declared:#x}")
    if (tiles[INPUT_CHANNEL] * TILE_BYTES, tiles[OUTPUT_CHANNEL] * TILE_BYTES) != (INPUT_BYTES, OUTPUT_BYTES):
        raise ValueError("the header's surface sizes are not the model's")
    at, reads, writes = HEADER_BYTES, set(), set()
    for index in range(count):
        word, = struct.unpack_from("<I", data, at)
        surfaces, = struct.unpack_from("<I", data, at + 0x20)
        following, = struct.unpack_from("<I", data, at + 0x1C)
        if word & 0xFFFF != index or word >> 16 & 0xFF != QUEUE_ID:
            raise ValueError(f"task {index}: id {word & 0xFFFF}, queue {word >> 16 & 0xFF:#x}")
        if (following == 0) != (index == count - 1):
            raise ValueError(f"task {index}: the chain does not end at the last task")
        reads |= {surfaces >> shift & 0x1F for shift in (0, 6) if surfaces >> shift & 0x20}
        writes |= {surfaces >> 12 & 0x1F}
        at = HEADER_BYTES + following
    if {c for c in reads if c > 3} != {INPUT_CHANNEL} or {c for c in writes if c > 3} != {OUTPUT_CHANNEL}:
        raise ValueError(f"the tasks read channels {sorted(reads)} and write {sorted(writes)}")


def anec(hwx, weights, out, converter):
    spec = importlib.util.spec_from_file_location("hwxv2_to_anec", converter)
    tool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tool
    spec.loader.exec_module(tool)
    source = Path(hwx).read_bytes()
    offset = tool.parse_hwx(source).content_offset
    if len(source) < offset + 8:
        raise ValueError(f"{hwx}: too short for a first task at the stream offset")
    first, = struct.unpack_from("<I", source, offset + 4)
    image = tool.convert_hwx_file(str(hwx), str(out), INPUT_SHAPE[1], OUTPUT_SHAPE[1], in_shape=INPUT_SHAPE,
                                  out_shape=OUTPUT_SHAPE, blob_path=str(weights),
                                  td_size_override=(((first >> 16) & 0x1FF) + 1) * 4)
    data = bytearray(out.read_bytes())
    tasks = data[HEADER_BYTES:]
    tool.patch_task_nid(tasks, image.task_stream_size, QUEUE_ID)
    data[HEADER_BYTES:] = tasks
    check_anec(data)
    out.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    print(f"{digest}  {out}" + ("" if digest == PROGRAM_SHA256 else "  (NOT the pinned program)"))


def mil(source, out):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import helper, numpy_helper

    quiet = ort.SessionOptions()
    quiet.log_severity_level, quiet.intra_op_num_threads = 3, 2
    out.mkdir(parents=True, exist_ok=True)

    # Fix the input shape, then let ONNX Runtime fold the shape arithmetic away.
    model = onnx.load(source)
    name = model.graph.input[0].name
    for dim, value in zip(model.graph.input[0].type.tensor_type.shape.dim, INPUT_SHAPE):
        dim.ClearField("dim_param")
        dim.dim_value = value
    model.graph.output[0].type.tensor_type.ClearField("shape")
    quiet.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    quiet.optimized_model_filepath = str(out / "folded.onnx")
    ort.InferenceSession(model.SerializeToString(), quiet, providers=["CPUExecutionProvider"])
    model = onnx.load(out / "folded.onnx")
    graph = model.graph
    inputs = [i for i in graph.input if i.name == name]
    graph.ClearField("input")
    graph.input.extend(inputs)
    model.ir_version = max(model.ir_version, 8)

    # Read every intermediate shape from a real run instead of inferring it.
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    probe.graph.ClearField("output")
    results = [o for node in graph.node for o in node.output if o]
    probe.graph.output.extend(helper.make_empty_tensor_value_info(r) for r in results)
    plain = ort.SessionOptions()
    plain.log_severity_level, plain.intra_op_num_threads = 3, 2
    plain.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(probe.SerializeToString(), plain, providers=["CPUExecutionProvider"])
    values = session.run(results, {name: np.zeros(INPUT_SHAPE, np.float32)})
    shape = {r: list(v.shape) for r, v in zip(results, values)} | {name: list(INPUT_SHAPE)}
    const = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    const |= {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in graph.node if n.op_type == "Constant"}

    blob, lines, refs, counts = bytearray(64), [], {name: "x"}, {"name": 0, "weight": 0}

    def fresh():
        counts["name"] += 1
        return f"v{counts['name']}"

    def kind(dims, dtype="fp16"):
        return f"tensor<{dtype}, [{', '.join(map(str, dims))}]>"

    def constant(dtype, literal):
        v = fresh()
        lines.append(f'{dtype} {v} = const()[name = string("{v}"), val = {literal}];')
        return v

    def ints(numbers):
        dtype = kind([len(numbers)], "int32")
        return constant(dtype, f"{dtype}([{', '.join(map(str, numbers))}])")

    def half(value):
        return constant("fp16", f"fp16({float(np.float16(value)).hex()})")

    def flag(value):
        return constant("bool", f"bool({'true' if value else 'false'})")

    def word(value):
        return constant("string", f'string("{value}")')

    def number(value):
        return constant("int32", f"int32({value})")

    def tensor(array):
        data = np.ascontiguousarray(array, dtype=np.float16)
        if not np.isfinite(data).all():
            raise ValueError("a weight does not fit fp16")
        v = fresh()
        blob.extend(bytes(-len(blob) % 64))
        record = len(blob)
        blob.extend(struct.pack("<IIQQ", 0xDEADBEEF, 1, data.nbytes, record + 64).ljust(64, b"\0") + data.tobytes())
        counts["weight"] += 1
        lines.append(f'{kind(data.shape)} {v} = const()[name = string("{v}"), val = {kind(data.shape)}(BLOBFILE('
                     f'path = string("@model_path/weights.bin"), offset = uint64({record})))];')
        return v

    def ref(key):
        if key not in refs:
            array = const[key].astype(np.float32)
            refs[key] = half(array.reshape(-1)[0]) if array.size == 1 else tensor(array)
        return refs[key]

    def emit(op, dims, **arguments):
        v = fresh()
        listed = ", ".join(f"{key} = {value}" for key, value in arguments.items())
        lines.append(f'{kind(dims)} {v} = {op}({listed})[name = string("{v}")];')
        return v

    same = {"Add": "add", "Sub": "sub", "Mul": "mul", "Div": "real_div"}
    for node in graph.node:
        a = {x.name: helper.get_attribute_value(x) for x in node.attribute}
        op, arg = node.op_type, node.input
        if op == "Constant":
            continue
        dims = shape[node.output[0]]

        def listed(position, attribute):
            return [int(v) for v in (const[arg[position]] if len(arg) > position else attribute)]

        if op in same:
            made = emit(same[op], dims, x=ref(arg[0]), y=ref(arg[1]))
        elif op == "Conv":
            top, left, bottom, right = a["pads"]
            call = {"dilations": ints(a.get("dilations", [1, 1])), "groups": number(a.get("group", 1)),
                    "pad": ints([top, bottom, left, right]), "pad_type": word("custom"),
                    "strides": ints(a.get("strides", [1, 1])), "weight": tensor(const[arg[1]]), "x": ref(arg[0])}
            if len(arg) > 2:
                call["bias"] = tensor(const[arg[2]])
            made = emit("conv", dims, **dict(sorted(call.items())))
        elif op == "HardSigmoid":
            made = emit("sigmoid_hard", dims, alpha=half(a["alpha"]), beta=half(a["beta"]), x=ref(arg[0]))
        elif op in ("Sigmoid", "Relu", "Sqrt"):
            made = emit(op.lower(), dims, x=ref(arg[0]))
        elif op == "Pow" and float(const[arg[1]].reshape(-1)[0]) == 2:
            made = emit("mul", dims, x=ref(arg[0]), y=ref(arg[0]))
        elif op in ("GlobalAveragePool", "ReduceMean"):
            axes = [2, 3] if op == "GlobalAveragePool" else listed(1, a.get("axes"))
            made = emit("reduce_mean", dims, axes=ints(axes), keep_dims=flag(a.get("keepdims", 1)), x=ref(arg[0]))
        elif op == "AveragePool" and not any(a["pads"]):
            made = emit("avg_pool", dims, exclude_padding_from_average=flag(True), kernel_sizes=ints(a["kernel_shape"]),
                        pad=ints([0, 0, 0, 0]), pad_type=word("valid"), strides=ints(a["strides"]),
                        ceil_mode=flag(False), x=ref(arg[0]))
        elif op in ("Reshape", "Squeeze", "Unsqueeze"):
            made = emit("reshape", dims, shape=ints(dims), x=ref(arg[0]))
        elif op == "Transpose":
            made = emit("transpose", dims, perm=ints(a["perm"]), x=ref(arg[0]))
        elif op == "Gemm" and not a.get("transA") and a.get("alpha", 1) == a.get("beta", 1) == 1:
            matrix = const[arg[1]] if a.get("transB") else const[arg[1]].T
            made = emit("linear", dims, bias=tensor(const[arg[2]].reshape(-1)), weight=tensor(matrix), x=ref(arg[0]))
        elif op == "MatMul":
            made = emit("matmul", dims, transpose_x=flag(False), transpose_y=flag(False), x=ref(arg[0]), y=ref(arg[1]))
        elif op == "Softmax":
            made = emit("softmax", dims, axis=number(a.get("axis", -1)), x=ref(arg[0]))
        elif op == "Slice" and (len(arg) < 5 or set(const[arg[4]].tolist()) == {1}):
            full = shape[arg[0]]
            begin, end = [0] * len(full), list(full)
            starts, ends = listed(1, a.get("starts")), listed(2, a.get("ends"))
            for axis, low, high in zip(listed(3, a.get("axes", range(len(starts)))), starts, ends):
                begin[axis] = low % full[axis] if low < 0 else low
                end[axis] = min(high % full[axis] if high < 0 else high, full[axis])
            made = emit("slice_by_index", dims, begin=ints(begin), end=ints(end), x=ref(arg[0]))
        elif op == "Concat":
            joined = ", ".join(ref(i) for i in arg)
            made = emit("concat", dims, axis=number(a["axis"]), interleave=flag(False), values=f"({joined})")
        else:
            raise ValueError(f"no translation for {op} {a}")
        refs[node.output[0]] = made

    struct.pack_into("<II", blob, 0, counts["weight"], 2)
    body = "\n".join("    " + line for line in lines)
    (out / "model.mil").write_text(
        'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
        f'  func main<ios18>({kind(INPUT_SHAPE)} x) {{\n{body}\n  }} -> ({refs[graph.output[0].name]});\n}}\n',
        encoding="utf-8")
    (out / "weights.bin").write_bytes(blob)
    print(f"{len(graph.node)} nodes, {counts['weight']} weights, output {shape[graph.output[0].name]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="step", required=True)
    first = sub.add_parser("mil", help="ONNX to MIL and a weight blob")
    first.add_argument("onnx", type=Path)
    first.add_argument("out", type=Path, help="directory for model.mil and weights.bin")
    last = sub.add_parser("anec", help="HWX to a checked ANEC program")
    last.add_argument("hwx", type=Path)
    last.add_argument("weights", type=Path)
    last.add_argument("out", type=Path)
    last.add_argument("--converter", type=Path, required=True, help="hwxv2-to-anec.py from ane-linux-experiments")
    args = parser.parse_args(argv)
    if args.step == "mil":
        mil(args.onnx, args.out)
    else:
        anec(args.hwx, args.weights, args.out, args.converter)


if __name__ == "__main__":
    main()
