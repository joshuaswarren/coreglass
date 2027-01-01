"""The Tools view of the app: a form for every CLI command, and the runner behind it.

`catalog` reads the argparse parser, so each option of a command has a control. GROUPS puts each command in the menu, and
RECEIPTS names each receipt type that `xray` reads. tests/test_gui_parity.py fails when a command, an option or a receipt
type is missing here.
"""

import argparse
import json
import os
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import roofline

GROUPS = {
    "Capture and share": ("app", "install", "hosts", "doctor", "probe", "run", "live", "phases", "build", "compare", "export",
                          "ingest-lab", "action-loop"),
    "Receipts and counters": ("xray", "roofline", "split-crossover", "physical-bounds", "vk-bottleneck", "mem-cliff", "rank-timeline",
                              "agx-stats", "ane-energy", "gpu-rpc", "bench-receipt", "forge-profile",
                              "hawkeye list", "hawkeye show", "hawkeye validate", "hawkeye check"),
    "Cost and evaluation": ("tco", "tco-diff", "eval", "hard-strata", "moe-prune-audit", "memory-pareto", "mas-fault", "looped-moe"),
    "Models and quantization": ("inspect-gguf", "inspect-quant", "quant-pareto", "requant-audit", "train-health", "sharpness", "attn-grad",
                                "mtp-audit", "tensor-xray"),
    "KV cache and decode": ("attunekv", "kv-cert-probe", "kvqsa-probe", "prefix-cache-probe", "batch-parity", "budget-cdf",
                            "parity logprob", "fused-pass report", "fused-pass run", "fused-pass model", "spec-tau",
                            "vk-decode-xray"),
    "Kernels": ("verify-ptx", "locate-error", "gate", "kernel-roofline", "dead-scan", "metal-nax", "ane-binary-point", "msl-lint",
                "race-diverge", "stage-repeat", "cache-place", "jitter-race", "b-sweep", "reg-pressure",
                "optimizer-facts", "shader-profile"),
    "Repeat runs and statistics": ("abab", "abab-stop", "race-audit", "spc", "abba-stats"),
    "Ledger": ("ledger run", "ledger mark", "ledger add", "ledger render"),
    "System": ("cgroup", "comm-trace", "check-specs", "causal-verify"),
    "Guards": tuple(f"guard {name}" for name in (
        "recompiles", "iso", "quant-manifest", "ptx", "spec-cliff", "ne00", "dflash-copy", "vulkan-ts", "gdn-split", "spark-sync",
        "fp16-promote", "vision-enc", "kv-bf16", "moe-war", "affine-scale", "dequant-roofline", "lora-fusion-break", "spde",
        "bench-card", "license-lint", "sycl-prof", "cuda-barrier", "nan", "weight-residency", "spec-ctx", "staging-reset",
        "anec-quant", "macos-thermal", "slc-rotation")),
}
READS_STDIN = {"gpu-rpc"}
# The form ticks --json. X-Ray --diff prints JSON by itself and refuses --json, so the default box does not count there.
# Unlike --diff, --term can be used with --json: the CLI gives explicit JSON priority.
OWN_OUTPUT = {"xray": ("--diff",)}

# Receipt type -> (name, what makes it). The keys are the `kind` of a record of xray.parse. An entry that starts with
# "coreglass" is a command line: tests/test_app_every_run.py runs it and gives the file to xray. A guard prints its
# verdict with --json, and xray reads no verdict: it reads the receipt of --emit, or the file that the guard checks.
RECEIPTS = {
    "agx-counters": ("Apple GPU driver counters", "statistics file of the AGX driver"),
    "agx/xe-stats": ("Mesa shader statistics", "AGX_MESA_DEBUG=shaderdb, INTEL_DEBUG=cs or RADV_DEBUG=shaderstats"),
    "air-census": ("Metal AIR module counts", "coreglass metal-nax --emit"),
    "air-mix": ("Metal AIR instruction mix", "xcrun metal -std=metal4.0 -S -emit-llvm shader.metal -o shader.ll"),
    "apple-layers": ("Metal, Vulkan and ANE dispatches by layer",
                     "one coreglass/apple-layers/v1 capture per device and workload"),
    "analyze": ("Kernel analysis", "cuda-xray analyze or metal-xray analyze"),
    "ane-counters": ("ANE driver counters", "statistics file of the Neural Engine driver"),
    "anec-package": ("ANE package", "mil-hwxc package manifest"),
    "anep-package": ("ANE package for H18G", "mil-hwxc h18g-anep-package manifest"),
    "litertlm-bundle": ("LiteRT-LM / Core AI", ".litertlm header or coreglass/litertlm/v1 JSON"),
    "app-wall-receipt": ("CUDA app wall time", "cuda-xray app wall receipt"),
    "attune-handoff": ("AttuneKV handoff events", "neuralsplice KV handoff records"),
    "attunekv": ("AttuneKV report", "coreglass attunekv --emit"),
    "benchmark": ("Kernel benchmark", "metal-xray benchmark JSON"),
    "bw": ("DMA and GEMV bandwidth", "coreglass/bw/1 probe"),
    "call-timeline": ("Call timeline", "records with a lane and an event for each call"),
    "check": ("Kernel check", "the coreglass/hawkeye-check/v1 receipt that coreglass hawkeye check scores"),
    "coda-dma": ("CODA DMA", "coreglass/coda-dma receipt"),
    "coda-smcopy": ("CODA SM copy", "coreglass/coda-smcopy receipt"),
    "compile": ("ANE compile log", "mil-hwxc compile lines"),
    "compile-stats": ("Compile statistics", "Vulkan pipeline compiles (vulkan-compile-stats/1)"),
    "cp-kv": ("KV checkpoints", "coreglass/cp-kv receipt"),
    "cuobjdump-resource": ("CUDA resource usage", "cuobjdump -res-usage"),
    "cuverflo-scan": ("CUDA overflow scan", "coreglass/cuverflo-scan receipt"),
    "dally-tax": ("Placement tax", "coreglass/dally-tax receipt"),
    "decode-ab": ("Decode A/B log", "omarchy-mlx decode_steady.py"),
    "dev-check": ("CUDA device check", "cuda-xray dev-check --out"),
    "diff-receipt": ("CUDA differential test", "cuda-xray diff-test"),
    "dispatch-profile": ("Metal dispatch profile", "metal-xray dispatch profile"),
    "dossier": ("CUDA kernel dossier", "cuda-xray dossier --out"),
    "encoder-islands": ("ANE encoder islands", "ANE encoder run records"),
    "engine-counters": ("Driver counters", "statistics file of a GPU or ANE driver"),
    "eval-receipt": ("Kernel evaluation", "optbench evaluation rows"),
    "exec-time": ("ANE exec time", "ane-run --time"),
    "exec-time-raw": ("ANE exec times, raw", "a list of ANE times"),
    "exl3-kslab-bench": ("EXL3 K-slab A/B", "omarchy-mlx scripts/exl3_kslab_ab_bench.py --out"),
    "frame-anatomy": ("Honeykrisp frame anatomy", "HK_FRAME_ANATOMY log"),
    "gate-report": ("Gate report", "coreglass gate --json"),
    "gpu-counters": ("Metal GPU counters", "xctrace, Xcode or gpudebug export"),
    "gpu-profile": ("omarchy-mlx GPU profile", "MLX_OMARCHY_GPU_PROFILE stream"),
    "iso-claim": ("Same-work claim", "the claim that coreglass guard iso checks, with \"schema\": \"coreglass/iso-claim/v1\""),
    "kernel-roofline": ("Kernel roofline and occupancy", "coreglass kernel-roofline --emit"),
    "live-receipt": ("CPU live receipt", "cpu-xray live receipt"),
    "llmprobe": ("LLM probe", "cuda-xray llmprobe --out"),
    "locate-error": ("Error location", "coreglass locate-error --json"),
    "looped-moe": ("Looped MoE routing", "looped MoE routing records"),
    "mem-cliff": ("Memory saturation and cache cliff", "coreglass mem-cliff --emit"),
    "model-roofline": ("Model roofline", "coreglass roofline --model --json"),
    "ncu-counters": ("Nsight Compute launch counters", "ncu --csv --page details --metrics METRICS"),
    "ncu-source-counters": ("Nsight Compute warp, bank and L2 sector hotspots", "ncu --csv --page source --print-source sass"),
    "odr-elfmap": ("Duplicate symbols", "coreglass/odr-elfmap receipt"),
    "onedisp-trace": ("Single-dispatch trace", "one-dispatch trace text"),
    "op-census": ("Op census", "omarchy-mlx analysis-*.json"),
    "optimizer-facts": ("Optimizer refusals", "coreglass optimizer-facts --emit"),
    "physical-bounds": ("Trace vs physical bounds", "coreglass physical-bounds --emit"),
    "rank-timeline": ("Rank timeline", "coreglass rank-timeline --emit"),
    "pick": ("Kernel pick", "cuda-xray pick --out"),
    "pick-cache": ("Kernel pick cache", "cuda-xray pick cache"),
    "pipeline-stats": ("Vulkan pipeline statistics", "GGML_VK_PIPELINE_STATS or fossilize-replay"),
    "plan": ("ANE dispatch plan", "mil-hwxc plan"),
    "pprof-text": ("CPU profile", "cpu-xray pprof report"),
    "profile": ("CUDA kernel profile", "cuda-xray profile"),
    "ptx-gate-report": ("PTX gate", "coreglass guard ptx --emit"),
    "ptxas-sass": ("PTX assembler and SASS", "ptxas -v or cuobjdump -sass"),
    "quant-manifest": ("Quantization manifest",
                       "the manifest that coreglass guard quant-manifest checks, with \"schema\": \"coreglass/quant-manifest/v1\""),
    "ring-timeline": ("ANE ring timeline", "omarchy-ane ane_timeline"),
    "roofline": ("Roofline", "coreglass roofline --json"),
    "split-crossover": ("Split crossover", "coreglass split-crossover --json"),
    "safe-kernel": ("Safe kernel receipt", "cuda-xray safe-kernel"),
    "sandwich-norm-bench": ("Sandwich RMSNorm A/B", "omarchy-mlx scripts/rms_norm_sandwich_ab_bench.py --out"),
    "serving-waves": ("omarchy-mlx serving waves", "omarchy-mlx stock-timing.jsonl"),
    "shader-profile": ("Metal shader profile", "metal-xray shader"),
    "shader-profile-ab": ("Shader profile A/B", "coreglass shader-profile --emit"),
    "sme2-latency": ("ARM64 SME2 load latency", "Arm C1 membench CSV with CME counters"),
    "spill-cliff": ("Spill cliff", "coreglass/spill-cliff receipt"),
    "spirv": ("Vulkan compute shader", "SPIR-V assembly or .spv with spirv-dis on PATH"),
    "spirv-coopmat": ("Vulkan cooperative matrices", "SPIR-V .spv or spirv-dis text with VK_KHR_cooperative_matrix"),
    "splitk-trace": ("Split-K trace", "split-K dispatch records"),
    "stat": ("perf counters", "perf stat"),
    "stream-xray": ("Metal stream report", "metal-xray stream-xray"),
    "tile-ir": ("CUDA tile IR", "cuda-xray tile-ir --out"),
    "timeline": ("GPU timeline", "Vulkan timestamps or a metal-xray capture"),
    "torch-compile-report": ("torch.compile report", "coreglass guard recompiles --emit"),
    "trace-analysis": ("CUDA trace analysis", "cuda-xray analyze-trace"),
    "trace-events": ("Chrome trace", "Chrome, Perfetto or Kineto trace JSON"),
    "twincore-parity": ("Two-core parity", "coreglass/twincore-parity receipt"),
    "verify-sync": ("CUDA sync check", "cuda-xray verify-sync"),
    "vk-decode-xray": ("Vulkan decode X-Ray", "coreglass vk-decode-xray --emit"),
    "vulkan-decode-compare": ("Vulkan decode comparison", "paired decode rates or decode-window Vulkan traces"),
    "vk-bottleneck": ("Honeykrisp / Vulkan bottleneck report", "coreglass vk-bottleneck --emit"),
    "vulkan-timings": ("llama.cpp Vulkan op timings", "GGML_VK_PERF_LOGGER=1"),
    "world-model": ("CUDA world model", "cuda-xray world"),
}
# Entries of open pull requests. They show up in the app when the pull request is merged.
COMING = set()

MAX_OUTPUT = 4_000_000  # bytes of one output stream that the page gets
_FILE_WORDS = ("file", "path", "receipt", "json", "gguf", "capture", "dir", "before", "after", "log", "series", "model",
               "record", "replay", "generator", "trainer", "candidate")


# Options that take one target: a name of hosts.toml, an ssh alias or `local`. In a shell, `coreglass hosts` lists the names.
# The app has that list on the page, so the control of such an option offers the names of it. Any other name can be typed.
TARGETS = ("host", "target")  # the `dest` of those options

# Options that hold one command line. People keep those on several lines, with a backslash at the end of each. A field of one
# line has no line breaks, so the backslash comes before a space, and the command gets " " or " --fast" as an argument.
COMMAND_LINES = ("CMD", "COMMAND")


def leaves(parser, path=()):
    """(command, its parser) for each command that runs something."""
    groups = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not groups:
        yield " ".join(path), parser
    for group in groups:
        for name, sub in group.choices.items():
            yield from leaves(sub, (*path, name))


def name_of(action):
    """The name of the control: the first long option, or the name of a positional."""
    return next((s for s in action.option_strings if s.startswith("--")), (action.option_strings or [action.dest])[0])


def options(parser):
    """{field name: argparse action} of all that a command takes."""
    return {name_of(a): a for a in parser._actions if not isinstance(a, argparse._HelpAction)}


def needed(action):
    """False for a list that may be empty. Python 3.11 has `required` on such a positional, but its help shows [NAME ...]."""
    return bool(action.required) and action.nargs != "*"


def field(name, action, others=()):
    """The control of one option. An option that no control can fill in is an error, not a row that is left out.
    `others` are the options of which one is needed when this one is empty."""
    flag = isinstance(action, argparse._StoreTrueAction)
    if not flag and type(action) not in (argparse._StoreAction, argparse._AppendAction):
        raise ValueError(f"{name}: the Tools form has no control for {type(action).__name__}")
    if action.nargs not in (None, "+", "*", "?") and not isinstance(action.nargs, int):
        raise ValueError(f"{name}: the Tools form has no control for nargs={action.nargs!r}")
    metavar = " ".join(action.metavar) if isinstance(action.metavar, tuple) else action.metavar or action.dest
    typed = getattr(action.type, "__name__", "")
    if flag:
        kind = "flag"
    elif action.choices:
        kind = "choice"
    elif typed in ("int", "float") or typed.endswith(("_int", "_float")):
        kind = "number"
    else:
        kind = "file" if action.type is Path or any(w in metavar.lower() for w in _FILE_WORDS) else "text"
    default = None if flag or callable(action.default) or action.default in (None, []) else str(action.default)
    return {"name": name, "aliases": [opt for opt in action.option_strings if opt != name],
            "kind": kind, "metavar": metavar, "default": default,
            "target": kind == "text" and action.dest in TARGETS and action.nargs in (None, "?"),
            "help": action.help % {**vars(action), "prog": "coreglass"} if action.help else "",
            "lines": metavar in COMMAND_LINES,
            "many": not flag and (isinstance(action, argparse._AppendAction) or action.nargs not in (None, "?")),
            "count": action.nargs if isinstance(action.nargs, int) and not flag else None,
            "required": needed(action), "or": list(others), "choices": [str(c) for c in action.choices] if action.choices else None}


def catalog(parser):
    """The menu: [{group, commands: [{command, help, stdin, fields}]}] of the commands that `parser` has."""
    have, about = dict(leaves(parser)), _help_texts(parser)
    grouped = {name for names in GROUPS.values() for name in names}
    menu = [(group, [n for n in names if n in have]) for group, names in GROUPS.items()]
    menu.append(("Other", [n for n in have if n not in grouped]))
    return [{"group": group, "commands": [{"command": n, "help": about.get(n, ""), "stdin": n in READS_STDIN,
                                           "fields": list(_fields(n, have[n]))} for n in names]}
            for group, names in menu if names]


def _fields(command, parser):
    for name, action in options(parser).items():
        spec = field(name, action, _others(parser, action))
        if command in ("roofline", "vk-bottleneck") and name == "--gpu":
            spec["suggestions"] = roofline.profiles()  # a calibration file is also a valid value
        yield spec


def _others(parser, action):
    return [name_of(a) for g in parser._mutually_exclusive_groups if g.required and action in g._group_actions
            for a in g._group_actions if a is not action]


def _help_texts(parser, path=()):
    texts = {}
    for group in (a for a in parser._actions if isinstance(a, argparse._SubParsersAction)):
        about = {row.dest: row.help or "" for row in group._choices_actions}
        for name, sub in group.choices.items():  # a second name of a command has no line of its own in argparse
            first = next(n for n, s in group.choices.items() if s is sub)
            texts[" ".join((*path, name))] = about.get(name) or (f"another name of {first}: {about.get(first, '')}" if first != name else "")
        for name, sub in group.choices.items():
            texts.update(_help_texts(sub, (*path, name)))
    return texts


def home(text):
    """`text` with the home folder in the place of a `~/` at its start, as a shell gives it to a command."""
    return os.path.expanduser(text) if text == "~" or text.startswith("~/") else text


def argv(parser, command, values):
    """The argument vector for the values of a form. argparse checks their types when the command runs. Two options of one
    mutually exclusive group are refused here, so the form hears the reason instead of a job that dies on it."""
    sub = dict(leaves(parser)).get(command)
    if sub is None:
        raise ValueError(f"no such command: {command}")
    fields = options(sub)
    if unknown := set(values) - set(fields):
        raise ValueError(f"{command} has no option {', '.join(sorted(unknown))}")
    if any(values.get(name) for name in OWN_OUTPUT.get(command, ())):
        values = {**values, "--json": False}
    filled = {name for name, value in values.items() if value is not None and value is not False and value not in ("", [])}
    for group in sub._mutually_exclusive_groups:
        together = [name_of(a) for a in group._group_actions if name_of(a) in filled]
        if len(together) > 1:
            raise ValueError(f"{command}: cannot combine {' and '.join(together)}")
    given, positional = [], []
    for name, action in fields.items():
        value = values.get(name)
        if value is None or value is False or value in ("", []):
            continue
        if isinstance(action, argparse._StoreTrueAction):
            given.append(name)
            continue
        items = [str(v) for v in value] if isinstance(value, list) else [str(value)]
        if action.metavar not in COMMAND_LINES:  # a command goes to a shell, on another machine perhaps, and that one knows its home
            items = [home(v) for v in items]
        if not action.option_strings:
            positional += items
        elif isinstance(action, argparse._AppendAction) or action.nargs in (None, "?"):
            given += [f"{name}={v}" if name.startswith("--") else f"{name}{v}" for v in items]
        else:
            if bad := [v for v in items if v.startswith("-")]:
                raise ValueError(f"{name}: a value cannot start with '-': {bad[0]}")
            given += [name, *items]
    return [*command.split(), *given, *(["--", *positional] if positional else [])]


def in_app(command, values, port):
    """The values of a form, with the addresses that are other ones in the app than in a shell. `port` is that of the app.
    The dashboard of `live` and `run` has the default port of the app, and `export --view live` asks the app at that port.
    An address that the user typed stays. The command line on the page shows what was filled in."""
    if command in ("live", "run") and not values.get("--port") and not values.get("--headless"):
        return {**values, "--port": str(_free_port(8777))}
    if command == "export" and values.get("--view") == "live" and not values.get("--app"):
        return {**values, "--app": f"http://127.0.0.1:{port}"}
    return values


def _free_port(wanted):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", wanted))
        except OSError:
            s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def receipts(source):
    """The receipt types to show: those of open pull requests only when `source`, the text of xray_parse.py, has them."""
    return [{"kind": kind, "name": name, "made_by": made_by} for kind, (name, made_by) in RECEIPTS.items()
            if kind not in COMING or f'"{kind}"' in source]


def app_key(path):
    """The key of the app, from a file that only this user can read. Without a key, any user of the machine could run
    commands as this user through the local port."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return Path(path).read_text().strip()
    key = secrets.token_urlsafe(24)
    with os.fdopen(fd, "w") as f:
        f.write(key)
    return key


class Tools:
    """Runs commands as `python -m coreglass ...` in `folder` and keeps the last results."""
    KEEP, RUNNING = 20, 4
    GRACE = 150  # seconds that a command has to finish after Stop. `ledger run` takes up to 120 s to free its machine

    def __init__(self, folder, parser):
        self.folder, self.parser = Path(folder), parser
        self.jobs, self.lock, self.count = {}, threading.Lock(), 0

    def start(self, command, values, stdin=""):
        args = argv(self.parser, command, values)
        logs = self.folder / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with self.lock:
            if sum(j["proc"].poll() is None for j in self.jobs.values()) >= self.RUNNING:
                raise ValueError(f"{self.RUNNING} commands are running. Stop one first")
            self.count += 1
            job = str(self.count)
            out, err = logs / f"{job}.out", logs / f"{job}.err"
            path = [str(Path(__file__).resolve().parent.parent), *filter(None, [os.environ.get("PYTHONPATH")])]
            # The form submits a finite input, not an interactive stream.
            # A pipe write here can hold the request before it returns a job
            # id, while the command opens its capture or otherwise is not reading.
            with tempfile.TemporaryFile() as source, out.open("wb") as o, err.open("wb") as e:
                source.write(stdin.encode())
                source.seek(0)
                proc = subprocess.Popen([sys.executable, "-m", "coreglass", *args], stdin=source, stdout=o, stderr=e,
                                        cwd=self.folder, start_new_session=True,
                                        env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": os.pathsep.join(path)})
            self.jobs[job] = {"proc": proc, "command": command, "line": shlex.join(["coreglass", *args]), "out": out, "err": err,
                              "begun": time.monotonic(), "seconds": None, "values": values, "stdin": stdin}
            for old in list(self.jobs)[:-self.KEEP]:
                if self.jobs[old]["proc"].poll() is not None:
                    gone = self.jobs.pop(old)
                    gone["out"].unlink(missing_ok=True)
                    gone["err"].unlink(missing_ok=True)
        return self.status(job)

    def runs(self):
        """The commands that are kept, the newest first. `code` is None while one runs. What a command printed is not
        here: that needs the key of the app, and this is part of the open state."""
        with self.lock:
            jobs = list(self.jobs.items())[::-1]
        rows = [{"id": job, "command": j["command"], "code": j["proc"].poll()} for job, j in jobs]
        for (_, j), row in zip(jobs, rows):
            if row["code"] is not None and j["seconds"] is None:  # nobody watched it end: its time stops here
                j["seconds"] = time.monotonic() - j["begun"]
        return rows

    def _job(self, job):
        if job not in self.jobs:
            raise ValueError(f"no such job: {job}")
        return self.jobs[job]

    def save(self, job, name="", stream="out"):
        """Write all that a command printed to a file, as `coreglass ... > FILE` does in a shell (`2> FILE` for the
        errors). Many commands print their receipt and have no option that writes it, and other commands read those
        receipts: `tco-diff` the JSON of `tco`, of `eval --device` and of `xray --device`. A relative name is in the
        folder of the commands. With an empty name the file is named after the command and is a new one. Spaces
        in a supplied name are kept. The exact name is replaced if it exists."""
        if stream not in ("out", "err"):
            raise ValueError(f"no such output: {stream}")
        j = self._job(job)
        log = j[stream]
        if not log.is_file():
            raise ValueError(f"the output of this command is gone: {log}")
        if not log.stat().st_size:
            raise ValueError("the command printed nothing" if stream == "out" else "the command printed no errors")
        if name:
            dest = self.folder / Path(name).expanduser()
            if dest.is_dir():
                raise ValueError(f"{dest} is a folder. Give the name of a file")
            if dest.resolve().parent == log.resolve().parent:
                raise ValueError(f"{dest.parent} holds the outputs of the commands of the app. Give another folder")
            replaced = dest.exists()
        else:
            stem, kind, n = j["command"].replace(" ", "-"), "log" if stream == "err" else _kind(log), 1
            dest, replaced = self.folder / f"{stem}-{job}.{kind}", False
            while dest.exists():  # the numbers of the commands start again with the app
                n += 1
                dest = self.folder / f"{stem}-{job}-{n}.{kind}"
        running = j["proc"].poll() is None  # asked before the copy: a command that ends during it left a part all the same
        try:
            shutil.copyfile(log, dest)
        except OSError as e:
            if not log.is_file():  # a new command took the place of this one among the kept ones
                raise ValueError(f"the output of this command is gone: {log}") from e
            raise ValueError(f"cannot write {dest}: {e.strerror or e}") from e
        return {"id": job, "file": str(dest), "bytes": dest.stat().st_size, "replaced": replaced, "running": running}

    def status(self, job):
        """The state and output of a job, and what was typed into its form. Output that is one JSON value comes as `json`,
        any other as `text`."""
        j = self._job(job)
        code = j["proc"].poll()
        spent = time.monotonic() - j["begun"] if j["seconds"] is None else j["seconds"]
        if code is not None:
            j["seconds"] = spent
        text = _tail(j["out"])
        found = {"id": job, "command": j["command"], "line": j["line"], "running": code is None, "code": 0 if code == 2 else code,
                 "stopping": code is None and bool(j.get("stopping")), "seconds": round(spent, 1), "errors": _tail(j["err"]),
                 "folder": str(self.folder), "values": j["values"], "stdin": j["stdin"]}
        if code is not None and text.lstrip()[:1] in ("{", "["):
            try:
                return {**found, "json": json.loads(text)}
            except ValueError:
                pass
        return {**found, "text": text}

    def stop(self, job, grace=None):
        """End a command as Ctrl-C in a terminal does. The commands are written for that: `live` prints what it recorded,
        `ledger run` frees the machine that it reserved, and `abab` ends its benchmark. A command that does not end in
        `grace` seconds is killed, and so is one that gets a second Stop. All that it started ends with it."""
        j = self._job(job)
        proc = j["proc"]
        if proc.poll() is None:
            with self.lock:
                first, j["stopping"] = not j.get("stopping"), True
            family = _family(proc.pid)
            if first and _hears_interrupt():
                try:
                    os.killpg(proc.pid, signal.SIGINT)  # the command leads its own group, as it does in a terminal
                except ProcessLookupError:  # it ended just now
                    pass
                end = time.monotonic() + (self.GRACE if grace is None else grace)
                while proc.poll() is None and time.monotonic() < end:
                    try:
                        proc.wait(min(1, max(0, end - time.monotonic())))
                    except subprocess.TimeoutExpired:
                        now = _family(proc.pid)  # what it started while it finished
                        if proc.poll() is None:
                            family = now
            if proc.poll() is None:
                family = _family(proc.pid)
                proc.terminate()
                try:
                    proc.wait(3)
                except subprocess.TimeoutExpired:
                    pass
            for pid in family:
                try:
                    if pid != proc.pid:  # the number of a command that has ended can be another process by now
                        os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    continue
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        return self.status(job)

    def stop_all(self, grace=10):
        """End every command when the app closes. All get the interrupt at once, and `grace` seconds to finish."""
        ends = [threading.Thread(target=self.stop, args=(job, grace)) for job in list(self.jobs)]
        for end in ends:
            end.start()
        for end in ends:
            end.join()


def _hears_interrupt():
    """False when the app ignores SIGINT, as one that a script started with `&` does. Its commands then ignore it too, so
    Stop does not wait for them."""
    return signal.getsignal(signal.SIGINT) != signal.SIG_IGN


def _family(pid):
    """`pid` and every process below it. Commands such as abab start a benchmark in a session of its own, so a signal to
    their process group misses it, and a benchmark that keeps running spoils the next measurement."""
    rows = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True, check=False).stdout.split()
    below = {}
    for child, parent in zip(map(int, rows[::2]), map(int, rows[1::2])):
        below.setdefault(parent, []).append(child)
    found = [pid]
    for parent in found:  # it grows while it is read
        found += below.get(parent, [])
    return found


def _kind(log):
    """The ending for the name of a saved output: json for one JSON value, md for Markdown, else txt."""
    with log.open("rb") as f:
        start = f.read(64).lstrip()[:1]
    if start in (b"{", b"[") and log.stat().st_size <= 16 * MAX_OUTPUT:
        try:
            json.loads(log.read_bytes())
            return "json"
        except ValueError:
            return "txt"
    return "md" if start in (b"#", b"|") else "txt"


def _tail(path):
    """The text of a log, or its last MAX_OUTPUT bytes with a note about the rest. A log that was removed while the app
    ran is a note too: without one the page gets no answer, and the app cannot stop its other commands when it closes."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return f"[the output of this command is gone: {path}]\n"
    with path.open("rb") as f:
        f.seek(max(0, size - MAX_OUTPUT))
        text = f.read().decode(errors="replace")
    return text if size <= MAX_OUTPUT else f"[the first {size - MAX_OUTPUT} bytes are left out]\n{text}"
