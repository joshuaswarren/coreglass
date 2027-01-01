"""Work and L2 traffic of one CUDA launch, from the SASS Source page of Nsight Compute (`--page source --csv`).

``launch_work`` sums FLOPs and theoretical L2 sectors over every SASS PC. The FLOPs are executed work: the predicated-on
thread count of each FADD/FMUL/FFMA and DADD/DMUL/DFMA, an FMA as two, which is how Nsight Compute counts them. The
sectors are the tool's model of the traffic below L1, and not a count of L2 lookups.

``kernel_roofline`` joins this to the launch time of the details page. A row, a column or an operation that this module
cannot count is an error: a sum without it would be a wrong intensity that looks right.
"""

import csv
import io
import re

from .ncu_source import _PC, _SASS, _sample
from .xray_cuda_l2 import _sector_metric

SECTOR_BYTES = 32
_THREADS = "predicated-on thread instructions executed"
_TRAFFIC = ("L2 Theoretical Sectors Global", "L2 Theoretical Sectors Local")
_PREDICATE = re.compile(r"^@!?U?P\w+\s+")
_FLOPS = {f"{kind}{op}{form}": count for kind in "FD" for op, count in (("ADD", 1), ("MUL", 1), ("FMA", 2))
          for form in ("", "32I")}
# packed lanes and conversions share these names, so a count per instruction is not known
_UNCOUNTED = re.compile(r"H(?:ADD|MUL|FMA)2(?:_32I)?")


def same_kernel(a, b):
    """Nsight Compute may space a signature in another way on another page."""
    return "".join(a.split()) == "".join(b.split())


def _columns(header):
    names = [cell.strip() for cell in header]
    found = {_THREADS: [i for i, name in enumerate(names) if name.casefold() == _THREADS]}
    for label in _TRAFFIC:
        found[label] = [i for i, name in enumerate(names) if (_sector_metric(name) or ("",))[0] == label]
    for label, at in found.items():
        if not at:
            raise ValueError(f"Nsight Compute Source page has no {label!r} column")
    return {label: at[0] for label, at in found.items()}


def _opcode(sass):
    return _PREDICATE.sub("", sass).split()[0].rstrip(";").split(".")[0]


def launch_work(text, *, count_flops=True):
    """{"kernel", "work_flops", "l2_theoretical_sectors"} of the one SASS table in a Source page CSV.

    Without `count_flops`, for a caller that knows the work, `work_flops` is left out."""
    kernel, columns, pcs, flops, sectors = None, None, set(), 0, 0
    for line, row in enumerate(csv.reader(io.StringIO(text.lstrip("\ufeff"))), 1):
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
        elif columns is not None:
            sass = row[1].strip() if len(row) > 1 else ""
            if not _PC.fullmatch(first) or not _SASS.match(sass):
                raise ValueError(f"Source page line {line}: expected a SASS address and instruction")
            counts = {label: _sample(row[at]) if at < len(row) else None for label, at in columns.items()}
            for label, count in counts.items():
                if count is None:
                    raise ValueError(f"Source page line {line}: {label!r} is not a count")
            if (pc := int(first, 16)) in pcs:
                raise ValueError(f"Source page line {line}: {first} is repeated")
            pcs.add(pc)
            opcode = _opcode(sass)
            if count_flops and _UNCOUNTED.fullmatch(opcode) and counts[_THREADS]:
                raise ValueError(f"Source page line {line}: the FLOPs of {opcode} are not known; give work_flops")
            flops += _FLOPS.get(opcode, 0) * counts[_THREADS]
            sectors += sum(counts[label] for label in _TRAFFIC)
    if not kernel or not pcs:
        raise ValueError("expected a named kernel with SASS rows in the Nsight Compute Source page")
    return {"kernel": kernel, **({"work_flops": flops} if count_flops else {}), "l2_theoretical_sectors": sectors}
