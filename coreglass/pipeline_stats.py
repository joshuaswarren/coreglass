"""Vulkan pipeline statistics for `coreglass xray`: what the driver's compiler reports about each pipeline.

``VK_KHR_pipeline_executable_properties`` is the one interface to compiler counters that every Vulkan driver
shares. Two common tools print it:

* llama.cpp: ``GGML_VK_PIPELINE_STATS=<part of a pipeline name>`` writes one block per pipeline to stderr.
* Fossilize: ``fossilize-replay --enable-pipeline-stats stats.csv`` writes one row per executable.

The statistic names are the driver's own. ``KEYS`` maps them to the fields that `xray` already uses for Mesa
shader stats, so spills, occupancy, ``--diff`` and ``--counter-gate`` work the same for both. A driver whose
names are not in the table is refused: its register and size units would be guesses.

A block from llama.cpp names its pipeline only in the first line. When two threads compile at once, their lines
mix, and nothing in the log says which line belongs to which pipeline. Such blocks are left out and named.

Standard library only; no Mesa, llama.cpp or Fossilize code.
"""

import math
import re
from collections import Counter

# driver -> statistic name -> shader-stats field. The Mesa names are in src/util/shader_stats.xml and
# src/nouveau/vulkan/nvk_shader.c. RADV prints the same names in its RADV_DEBUG=shaderstats blocks.
KEYS = {
    "amd": {"SGPRs": "sgprs", "VGPRs": "vgprs", "Spilled SGPRs": "spilled_sgprs",
            "Spilled VGPRs": "spilled_vgprs", "Code size": "code_size",
            "LDS size": "lds", "Scratch size": "scratch",
            "Subgroups per SIMD": "max_waves", "Instructions": "instrs", "Copies": "copies",
            "Branches": "branches", "Latency": "latency", "Inverse Throughput": "inv_throughput",
            "VMEM Clause": "vmem_clauses", "SMEM Clause": "smem_clauses", "Pre-Sched SGPRs": "presched_sgprs",
            "Pre-Sched VGPRs": "presched_vgprs", "VALU": "valu", "SALU": "salu", "VMEM": "vmem",
            "SMEM": "smem", "VOPD": "vopd",
            "Combined inputs": "inputs", "Combined outputs": "outputs"},
    "intel": {"Instructions": "instrs", "Code size": "code_size", "SENDs": "sends", "Loops": "loops",
              "Cycles": "cycles", "Spills": "spills", "Fills": "fills", "Scratch Memory Size": "scratch",
              "GRF registers": "grf", "VRT size": "vrt_size", "VRT threads": "vrt_threads",
              "Push constant ranges": "push_constant_ranges", "Push constant registers": "push_constant_registers",
              "Dispatch width": "dispatch_width", "Max dispatch width": "max_dispatch_width",
              "Max live registers": "max_live_registers", "Workgroup Memory Size": "workgroup_memory_size"},
    "agx": {"Instructions": "instrs", "ALU": "alu", "FSCIB": "fscib", "IC": "ic", "Code size": "code_size",
            "GPRs": "gprs", "Uniforms": "uniforms", "Scratch": "scratch", "Threads": "threads", "Loops": "loops",
            "Spills": "spills", "Fills": "fills", "Preamble instructions": "preamble_inst",
            "Native instructions": "native", "Native immediate loads": "native_ldimm",
            "Wait carriers": "carriers", "Control-flow drains": "cf_drains",
            "Loop control-flow drains": "loop_cf_drains", "Staging copies": "staging_copies",
            "Loop immediates": "loop_immediates", "Loop uniform copies": "loop_uniform_copies",
            "Texture operations": "texture_operations"},
    # NVK, and "Register Count" from NVIDIA's own driver. NVK also counts moves between register files
    # ("Spills to reg"); those do not reach memory and are kept apart from spills.
    "nvidia": {"Instruction count": "instrs", "Static cycle count": "cycles", "Max warps/SM": "max_warps",
               "Spills to memory": "spills", "Fills from memory": "fills", "Spills to reg": "reg_spills",
               "Fills from reg": "reg_fills", "Code size": "code_size", "Number of GPRs": "gprs",
               "SLM size": "scratch", "Shared size": "workgroup_memory_size", "Register Count": "gprs"},
}
# Optional extra compiler statistics; "Uniforms" counts allocations, not uniform loads.
SHADER_STATS = {"Subgroup broadcasts": "subgroup_broadcasts", "Uniform loads": "uniform_loads",
                "Workgroup stride bytes": "workgroup_stride_bytes"}
for driver_keys in KEYS.values():
    driver_keys.update(SHADER_STATS)
# A driver is recognized by one group of names that no other driver in shader_stats.xml uses.
_SIGNS = (("amd", {"VGPRs", "SGPRs"}), ("intel", {"SENDs"}), ("agx", {"GPRs", "Uniforms"}),
          ("nvidia", {"Number of GPRs"}), ("nvidia", {"Register Count"}))
_NOT_COUNTERS = {"Driver pipeline hash", "Hash", "Source hash", "Max polygons"}
_UNSIGNED_COUNTS = {*SHADER_STATS.values(), "vgprs", "sgprs", "gprs", "grf", "spilled_vgprs", "spilled_sgprs",
                    "spills", "fills", "scratch", "lds", "workgroup_memory_size", "threads", "max_waves", "dispatch_width",
                    "preamble_inst", "native", "native_ldimm", "texture_operations"}

_GGML_HEAD_PREFIX = "ggml_vulkan: pipeline stats for "
_GGML_STAT_PREFIX = "ggml_vulkan:   "
_GGML_HEAD = re.compile(r"(.+):$")
_GGML_STAT = re.compile(r"(\S.*?): (\S+)$")
_CSV_HEAD = ["Database", "Pipeline type", "Pipeline hash", "PSO wall duration (ns)", "PSO duration (ns)",
             "Stage duration (ns)", "Executable name", "Subgroup size"]


def _value(text):
    """A counter as a number, or None: hashes are hexadecimal, and booleans print as true or false."""
    for kind in (int, float):
        try:
            number = kind(text)
        except ValueError:
            continue
        return number if kind is int or math.isfinite(number) else None
    return None


def _ggml(text):
    """llama.cpp blocks as ([(pipeline, stats, None)], names of the pipelines whose lines were mixed)."""
    blocks = []
    for line in text.splitlines():
        if (blocks and line.startswith(_GGML_STAT_PREFIX)
                and (stat := _GGML_STAT.match(line.rstrip(), len(_GGML_STAT_PREFIX)))):
            blocks[-1][1].append((stat[1], stat[2]))
        elif (line.startswith(_GGML_HEAD_PREFIX)
              and (head := _GGML_HEAD.match(line.rstrip(), len(_GGML_HEAD_PREFIX)))):
            blocks.append((head[1], []))
    # Every pipeline of one driver prints the same statistics once. A group of blocks is complete when each
    # statistic was printed as often as the group has pipelines; only a group of one says whose lines they are.
    profiles, name_sets, whole = {}, [], set()
    for _, stats in blocks:
        names = frozenset(n for n, _ in stats)
        names = profiles.setdefault(names, names)
        name_sets.append(names)
        if len(names) == len(stats):
            whole.add(names)
    expected = {}
    clean, mixed, group, seen, want = [], [], [], Counter(), set()
    for (name, stats), names in zip(blocks, name_sets):
        if (best := expected.get(names)) is None:
            best = expected[names] = max((w for w in whole if names <= w), key=len, default=names)
        if not group and best and len(stats) == len(names) == len(best):
            clean.append((name, dict(stats), None))
            continue
        group.append(name)
        seen.update(n for n, _ in stats)
        want.update(best)
        if want and all(seen[n] == len(group) for n in want):
            mixed.extend(group)
            group, seen, want = [], Counter(), set()
    return clean, mixed + group


def _fossilize(text):
    """Fossilize CSV rows as ([(pipeline, stats, subgroup size)], number of rows that do not fit the header)."""
    lines = text.splitlines()
    header, fixed = lines[0].split(","), len(_CSV_HEAD)
    clean, bad = [], 0
    for line in filter(None, lines[1:]):
        cells = line.split(",")  # Fossilize quotes nothing: a comma in a path shifts every later column
        if len(cells) != len(header):
            bad += 1
            continue
        executable = re.sub(r"\s*shader$", "", cells[6], flags=re.IGNORECASE)
        stats = {name: value for name, value in zip(header[fixed:], cells[fixed:]) if value}
        clean.append((f"{executable} {cells[2]}".strip(), stats, _value(cells[7])))
    return clean, bad


def parse(text):
    """The shader rows of a pipeline statistics capture, or None when `text` is not one.

    Returns {"source", "rows", "flags", "unmapped"}; each row has the shape of `xray.parse_shaderdb_text`."""
    flags = []
    if text.startswith(",".join(_CSV_HEAD)):
        source = "fossilize"
        found, bad = _fossilize(text)
        if bad:
            flags.append(f"{bad} CSV row{'s' * (bad != 1)} left out: the cells do not match the header "
                         "(a comma in the database path?)")
    elif text.startswith(_GGML_HEAD_PREFIX) or "\n" + _GGML_HEAD_PREFIX in text:
        source = "llama.cpp"
        found, mixed = _ggml(text)
        if mixed:
            some = ", ".join(mixed[:4]) + (f" and {len(mixed) - 4} more" if len(mixed) > 4 else "")
            flags.append(f"{len(mixed)} pipeline{'s' * (len(mixed) != 1)} left out ({some}): the statistics are cut "
                         "short, or mixed with those of another thread; capture again with one context, or a longer "
                         "pipeline name in GGML_VK_PIPELINE_STATS")
    else:
        return None
    rows, unmapped, unknown = [], set(), {}
    for name, stats, subgroup in found:
        names = stats.keys()
        isa = next((isa for isa, sign in _SIGNS if sign <= names), None)
        if isa is None:
            unknown.setdefault(", ".join(sorted(stats)[:6]) or "none", []).append(name)
            continue
        keys = KEYS[isa]
        fields = {}
        for n, v in stats.items():
            if (field := keys.get(n)) is None:
                if n not in _NOT_COUNTERS:
                    unmapped.add(n)
            elif (number := _value(v)) is not None:
                if field in _UNSIGNED_COUNTS:
                    if not 0 <= number < 2**64 or int(number) != number:
                        continue
                    number = int(number)
                fields[field] = number
        if isa == "amd" and subgroup in (32, 64):
            fields["wave"] = subgroup
        rows.append({"stage": name, "isa": isa, "fields": fields, "raw": name})
    for names, pipelines in unknown.items():
        flags.append(f"{len(pipelines)} pipeline{'s' * (len(pipelines) != 1)} left out: coreglass does not know this "
                     f"driver's statistics ({names})")
    return {"source": source, "rows": rows, "flags": flags, "unmapped": sorted(unmapped)}
