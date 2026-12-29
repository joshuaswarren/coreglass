"""Native Nsight Compute Source CSV: warp, bank and L2 sector hotspots by SASS PC.

Addresses belong to the exported launch/module. PTX/source lines are not
machine PCs, and warp samples at a PC do not prove that instruction caused
its wait. Keep all-cycle samples, not-issued samples and memory events apart.
"""

import csv
import heapq
import io
import re
from dataclasses import dataclass, field

_PC = re.compile(r"0x[0-9a-f]+", re.IGNORECASE)
_SASS = re.compile(r"(?:@!?U?P\d+\s+)?[A-Z][A-Z0-9.]*\b")
_ARCH = re.compile(r"(?:sm_([0-9]+[a-z]?)|([0-9]+)\.([0-9]+))", re.IGNORECASE)
_COUNT = re.compile(r"[0-9]{1,20}|[0-9]{1,3}(?:,[0-9]{3}){1,6}")
_RAW_STALL = "smsp__pcsamp_warps_issue_stalled_"
_STALL_ALIASES = {"long_sb": "long_scoreboard", "short_sb": "short_scoreboard"}
_TOP = 5
_EXCESS = "L2 Theoretical Sectors Global Excessive"
_SECTORS = {
    "L2 Theoretical Sectors Global": "memory_l2_theoretical_sectors_global",
    "L2 Theoretical Sectors Global Ideal": "memory_l2_theoretical_sectors_global_ideal",
    _EXCESS: "derived__memory_l2_theoretical_sectors_global_excessive",
    "L2 Theoretical Sectors Local": "memory_l2_theoretical_sectors_local",
}

# These exact labels refer to different hardware domains/units. In particular,
# a shared-memory wavefront count is not a register-file conflict count.
_BANKS = {
    "l1 wavefronts shared excessive": ("Shared-memory excessive wavefronts", "wavefronts"),
    "register file bank conflicts": ("Register-file bank conflicts", "conflicts"),
    "register_file_bank_conflicts": ("Register-file bank conflicts", "conflicts"),
    **{f"smsp__sass_l1tex_data_bank_conflicts_pipe_lsu_mem_shared_op_{op}":
       (f"Shared-memory bank conflicts ({op.upper()})", "conflicts") for op in ("ldsm", "stsm", "ldgsts")},
}


def _metric(name):
    key = name.casefold()
    if key in _BANKS:
        return _BANKS[key]
    for label, raw in _SECTORS.items():
        if key in (label.casefold(), raw):
            return label, "sectors"
    for population, labels in (("all cycles", ("all cycles", "all samples")),
                               ("not issued", ("not-issued cycles", "not issued cycles", "not issued"))):
        if key in {f"warp stall sampling ({label})" for label in labels}:
            return f"Warp samples ({population})", "samples"
    if key.startswith(_RAW_STALL):
        reason = key.removeprefix(_RAW_STALL)
        not_issued = reason.endswith("_not_issued")
        reason = reason.removesuffix("_not_issued")
    elif key.startswith("stall_"):
        reason = key.removeprefix("stall_")
        not_issued = reason.endswith(" (not issued)")
        reason = reason.removesuffix(" (not issued)")
    else:
        return None
    population = "not issued" if not_issued else "all cycles"
    return f"Warp samples ({population}): {_STALL_ALIASES.get(reason, reason)}", "samples"


def _sample(value):
    if not _COUNT.fullmatch(value.strip()):
        return None
    count = int(value.replace(",", ""))
    return count if count < (1 << 64) else None


@dataclass
class Scope:
    name: str
    arch: str | None
    columns: list
    totals: dict = field(default_factory=dict)
    hotspots: dict = field(default_factory=dict)
    pcs: set = field(default_factory=set)
    duplicate_pcs: int = 0

    def label(self, index):
        target = f" {self.arch}" if self.arch else ""
        return f"{self.name}{target} [source {index}]"

    def read_pc(self, row):
        if not self.columns or not _PC.fullmatch(row[0].strip()) or not _SASS.match(asm := row[1].strip()):
            return
        observed = {}
        for i, metric in self.columns:
            if i < len(row) and (count := _sample(row[i])) is not None:
                observed.setdefault(metric, count)  # raw and display aliases are the same observation
        if observed:
            self.add(int(row[0], 16), asm, observed)

    def add(self, pc, asm, observations):
        if pc in self.pcs:
            self.duplicate_pcs += 1
            return
        self.pcs.add(pc)
        for metric, count in observations.items():
            self.totals[metric] = self.totals.get(metric, 0) + count
            if count > 0:
                heap = self.hotspots.setdefault(metric, [])
                point = (count, -pc, asm)
                if len(heap) < _TOP:
                    heapq.heappush(heap, point)
                else:
                    heapq.heappushpop(heap, point)


def _table(name, arch, row):
    columns = [(i, metric) for i, col in enumerate(row[2:], 2) if (metric := _metric(col.strip())) is not None]
    return Scope(name or "unnamed kernel", arch, columns)


def _architecture(value, current):
    if match := _ARCH.fullmatch(value.strip()):
        return "sm_" + (match[1].lower() if match[1] else match[2] + match[3])
    return current


def parse(text):
    """Read one scope per source table, without joining repeated kernel names or addresses."""
    scopes = []
    name, arch, scope = "", None, None
    for row in csv.reader(io.StringIO(text.lstrip("\ufeff"))):
        if len(row) < 2:
            continue
        first = row[0].strip().casefold()
        if first == "kernel name":
            name, arch, scope = row[1].strip(), None, None
        elif first == "address" and row[1].strip().casefold() == "source":
            scope = _table(name, arch, row)
            scopes.append(scope)
        elif scope is not None:
            scope.read_pc(row)
        elif first in ("cc", "compute capability", "architecture"):
            arch = _architecture(row[1], arch)
    return [scope for scope in scopes if scope.totals]


def flags(scopes):
    for i, scope in enumerate(scopes, 1):
        if scope.duplicate_pcs:
            yield f"{scope.name} [source {i}]: repeated PCs in {scope.duplicate_pcs} row(s); counted the first observation"
        if points := scope.hotspots.get((_EXCESS, "sectors")):
            count, neg_pc, _ = max(points)
            yield (f"{scope.label(i)}: {-neg_pc:#x} has {count} excessive theoretical L2 sectors; "
                   "check global memory coalescing and alignment")


def rows(scopes):
    for i, scope in enumerate(scopes, 1):
        prefix = scope.label(i)
        for (label, unit), total in scope.totals.items():
            counter = _SECTORS.get(label)
            note = ("Sum over exported SASS PCs (not DRAM traffic)" if counter else
                    "Sum over exported SASS PCs (not a device-wide total)")
            yield f"{prefix} · {label}", total, unit, note, counter
            for value, neg_pc, asm in sorted(scope.hotspots.get((label, unit), ()), reverse=True):
                yield f"{prefix} · {label} @ {-neg_pc:#x}", value, unit, asm, counter
