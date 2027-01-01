"""CUDA SASS L2 sector analyzer for `coreglass xray`: the theoretical L2 sectors of each SASS PC on the Source page of
Nsight Compute, and the PC that reads the most sectors above the ideal.

``coreglass.ncu_source`` reads the table and keeps the counts per PC; this module knows the sector columns, and makes
their rows and their flag. Nsight Compute models the sectors, so each row is `modeled` and none is DRAM traffic.
``coreglass.xray`` re-exports the entry points."""

from coreglass.xray_common import _counter

_UNIT = "sectors"
_EXCESS = "L2 Theoretical Sectors Global Excessive"
# column label -> raw name of the counter
_SECTORS = {
    "L2 Theoretical Sectors Global": "memory_l2_theoretical_sectors_global",
    "L2 Theoretical Sectors Global Ideal": "memory_l2_theoretical_sectors_global_ideal",
    _EXCESS: "derived__memory_l2_theoretical_sectors_global_excessive",
    "L2 Theoretical Sectors Local": "memory_l2_theoretical_sectors_local",
}
_COLUMNS = {name.casefold(): (label, _UNIT) for label, raw in _SECTORS.items() for name in (label, raw)}
SECTOR_TOTAL_NOTE = "Sum over exported SASS PCs (not DRAM traffic)"


def _sector_metric(column):
    """(label, unit) of a sector column, by its label or its raw name in any case; None for another column."""
    return _COLUMNS.get(column.casefold())


def _sector_counter(label):
    """Raw counter name of a sector label; None for the label of another metric."""
    return _SECTORS.get(label)


def _sector_flag(prefix, hotspots):
    """The PC with the most excessive sectors, or None when no PC has any. `hotspots` holds (count, -PC, SASS)."""
    points = hotspots.get((_EXCESS, _UNIT))
    if not points:
        return None
    count, neg_pc, _ = max(points)
    return (f"{prefix}: {-neg_pc:#x} has {count} excessive theoretical L2 sectors; "
            "check global memory coalescing and alignment")


def _sector_row(counter, label, value, unit, src, note):
    return _counter("gpu", counter, label, value, unit, src, prov="modeled", note=note)
