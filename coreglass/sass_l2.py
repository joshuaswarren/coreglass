"""Work and L2 traffic of one CUDA launch, from the SASS Source page of Nsight Compute (`--page source --csv`).

``launch_work`` sums FLOPs and theoretical L2 sectors over every SASS PC. The FLOPs are executed work: the predicated-on
thread count of each FADD/FMUL/FFMA and DADD/DMUL/DFMA, an FMA as two, which is how Nsight Compute counts them. Compares,
conversions, atomics and MUFU (reciprocal, square root, ...) are left out here. The sectors are the tool's model of the
traffic below L1, and not a count of L2 lookups.

``kernel_roofline`` joins this to the launch time of the details page. A row, a column or an operation that this module
cannot count is an error: a sum without it would be a wrong intensity that looks right.
"""

import csv
import io
import re

from .ncu_source import _PC, _sample
from .xray_cuda_l2 import _sector_metric

SECTOR_BYTES = 32
_THREADS = "predicated-on thread instructions executed"
_GLOBAL, _LOCAL = "L2 Theoretical Sectors Global", "L2 Theoretical Sectors Local"
_SASS = re.compile(r"(?:@!?U?P(?:\d+|T)\s+)?([A-Z][A-Z0-9_]*)(?=[\s.;]|$)")
_FLOPS = {f"{kind}{op}{form}": count for kind in "FD" for op, count in (("ADD", 1), ("MUL", 1), ("FMA", 2))
          for form in ("", "32I")}
# Arithmetic on packed lanes, on tiles of a tensor core or in the uniform datapath: threads do not give its FLOPs. By family,
# so that one of a newer GPU is refused and not counted as 0. IMMA is on integers and BMMA on bits.
_UNCOUNTED = re.compile(r"(?:U?(?:F|D|H|FH)(?:ADD|MUL|FMA)2?|(?![IB]MMA)\w*MMA|FSWZADD)(?:_?32I)?")


def same_kernel(a, b):
    """Nsight Compute may space a signature in another way on another page."""
    return "".join(a.split()) == "".join(b.split())


def _columns(header):
    names = [cell.strip() for cell in header]
    if len(names) < 2 or names[1].casefold() != "source":
        raise ValueError("Nsight Compute Source page has no 'Source' column")
    found = {_THREADS: [i for i, name in enumerate(names) if name.casefold() == _THREADS]}
    for label in (_GLOBAL, _LOCAL):
        found[label] = [i for i, name in enumerate(names) if (_sector_metric(name) or ("",))[0] == label]
    for label, at in found.items():
        if not at and label != _LOCAL:  # some exports have no local column, and the result says so
            raise ValueError(f"Nsight Compute Source page has no {label!r} column")
    return {label: at[0] for label, at in found.items() if at}


def launch_work(text, *, count_flops=True):
    """{"kernel", "work_flops", "l2_theoretical_sectors", "l2_scope"} of the one SASS table in a Source page CSV.

    Without `count_flops`, for a caller that knows the work, `work_flops` is left out."""
    if "\0" in text:
        raise ValueError("the Nsight Compute Source page has a NUL byte")
    # a banner of the profiler, such as ==PROF==, is no CSV: a quote in it must not take the next row along
    cleaned = "".join("\n" if line.startswith("==") else line for line in io.StringIO(text.lstrip("\ufeff")))
    kernel, columns, width, pcs, flops, sectors = None, None, 0, set(), 0, 0
    try:
        for line, row in enumerate(csv.reader(io.StringIO(cleaned)), 1):
            if not any(cell.strip() for cell in row):
                continue
            first = row[0].strip()
            if first.casefold() == "kernel name":
                if kernel is not None:
                    raise ValueError("expected one kernel in the Nsight Compute Source page")
                kernel = row[1].strip() if len(row) > 1 else ""
            elif first.casefold() == "address":
                if columns is not None:
                    raise ValueError("expected one SASS table in the Nsight Compute Source page")
                columns = _columns(row)
                width = len(row)
            elif columns is not None:
                sass = _SASS.match(row[1].strip()) if len(row) > 1 else None
                if not _PC.fullmatch(first) or not sass:
                    raise ValueError(f"Source page line {line}: expected a SASS address and instruction")
                counts = {label: _sample(row[at]) if at < len(row) else None for label, at in columns.items()}
                for label, count in counts.items():
                    if count is None:
                        raise ValueError(f"Source page line {line}: {label!r} is not a count")
                if len(row) != width:
                    raise ValueError(f"Source page line {line}: expected {width} fields in SASS row, got {len(row)}")
                if (pc := int(first, 16)) in pcs:
                    raise ValueError(f"Source page line {line}: {first} is repeated")
                pcs.add(pc)
                opcode = sass[1]
                if count_flops and counts[_THREADS] and opcode not in _FLOPS and _UNCOUNTED.fullmatch(opcode):
                    raise ValueError(f"Source page line {line}: the FLOPs of {opcode} are not known; give work_flops")
                flops += _FLOPS.get(opcode, 0) * counts[_THREADS]
                sectors += counts[_GLOBAL] + counts.get(_LOCAL, 0)
        for _ in csv.reader(io.StringIO(cleaned), strict=True):
            pass
    except csv.Error as exc:
        raise ValueError(f"not a Nsight Compute CSV: {exc}") from exc
    if not kernel or not pcs:
        raise ValueError("expected a named kernel with SASS rows in the Nsight Compute Source page")
    return {"kernel": kernel, **({"work_flops": flops} if count_flops else {}), "l2_theoretical_sectors": sectors,
            "l2_scope": "global and local" if _LOCAL in columns else "global only, local not captured"}
