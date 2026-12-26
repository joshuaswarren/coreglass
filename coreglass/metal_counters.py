"""Apple GPU hardware counters for `coreglass xray`: Metal 4 Neural Accelerator
(NAX) throughput, register pressure and occupancy.

Three Apple tools export the same counters (Instruments' "Performance Limiters"
set) in three shapes, and each decodes here to the same scopes:

  xctrace   `xcrun xctrace export` XML of the `metal-gpu-counter-intervals`
            table: samples of the whole GPU over time. When the file also holds
            `metal-gpu-intervals`, only samples during compute work count (all GPU work when
            no interval is labeled compute), so window drawing does not dilute a kernel.
  xcode     the Metal debugger's counter table exported as CSV: one row per
            encoder, so each encoder is a scope of its own.
  gpudebug  JSON of `{"counters": {...}}` with the statistics `gpudebug` prints
            per counter (`average`, `min`, `max`, `unit`), keyed
            `group--counter` or nested by group; optional `shader` and `frame`.

How the counters read (Apple's definitions): a *Utilization* is the share of a
unit's peak work that was done; a *Limiter* also counts the time the unit had
work but stalled. So `limiter - utilization` is the unit's stall. An *Influence*
is how strongly one cause (register pressure, L1 pressure, memory stalls) lowers
the occupancy the GPU's occupancy manager aims for. None of them is a share of
run time, and they do not add up to 100.

A counter the export does not carry stays absent. It is never read as zero.
"""

import array
import bisect
import csv
import io
import math
import re
from xml.etree import ElementTree

KIND = "gpu-counters"
COUNTER_TABLE = "metal-gpu-counter-intervals"
WINDOW_TABLE = "metal-gpu-intervals"
RAW_TABLE = "gpu-counter-value"

NAX_UTIL = "neural_accelerator_utilization"
NAX_LIMITER = "neural_accelerator_limiter"
OCCUPANCY = "kernel_occupancy"
OCCUPANCY_TARGET = "occupancy_manager_target"
SPILLED = "spilled_bytes"

# Hardware units with a Limiter/Utilization pair.
_UNITS = {
    "f16": "F16", "f32": "F32", "integer_and_conditional": "Integer and Conditional",
    "integer_and_complex": "Integer and Complex", "control_flow": "Control Flow",
    "l1_cache": "L1 Cache", "last_level_cache": "Last Level Cache", "mmu": "MMU",
    "address_generation": "Address Generation", "texture_read": "Texture Read",
    "texture_write": "Texture Write", "neural_accelerator": "Neural Accelerator",
}
# Totals over several units, or back-pressure from them: reported, never named as the limit.
_AGGREGATES = {"instruction_throughput": "Instruction Throughput",
               "compute_shader_launch": "Compute Shader Launch"}
INFLUENCES = {
    "register_pressure_influence": "Register Pressure Influence",
    "l1_cache_pressure_influence": "L1 Cache Pressure Influence",
    "memory_request_stalls_influence": "Memory Request Stalls Influence",
    "texture_decompression_stalls_influence": "Texture Decompression Stalls Influence",
}
# counter -> (label, unit), in report order. Labels and units are Apple's.
COUNTERS = {
    NAX_UTIL: ("Neural Accelerator Utilization", "%"),
    NAX_LIMITER: ("Neural Accelerator Limiter", "%"),
    OCCUPANCY: ("Kernel Occupancy", "%"),
    "total_occupancy": ("Total Occupancy", "%"),
    OCCUPANCY_TARGET: ("Occupancy Manager Target", "%"),
    "compute_simd_groups_inflight": ("Compute SIMD Groups Inflight", "SIMD groups"),
    **{key: (label, "%") for key, label in INFLUENCES.items()},
    "l1_register_residency": ("L1 Register Residency", "%"),
    "register_l1_read_bandwidth": ("Register L1 Read Bandwidth", "GiB/s"),
    "register_l1_write_bandwidth": ("Register L1 Write Bandwidth", "GiB/s"),
    **{f"{unit}_{suffix}": (f"{label} {suffix.capitalize()}", "%")
       for unit, label in {**_AGGREGATES, **_UNITS}.items() if unit != "neural_accelerator"
       for suffix in ("limiter", "utilization")},
}
# gpudebug's per-shader compiler statistics: name -> (counter, label, unit)
_SHADER = {"Temp registers": ("temp_registers", "Temp Registers", "registers"),
           "Uniform registers": ("uniform_registers", "Uniform Registers", "registers"),
           "Spilled bytes": (SPILLED, "Spilled Bytes", "B")}
# Accept explicit count-valued events from producer exports, not a percentage
# influence or a threadgroup/register-file inference from an ISA listing.
BANK_COUNTS = {
    "register_file_bank_conflicts": ("Register-file bank conflicts", "conflicts"),
    "threadgroup_memory_bank_conflicts": ("Threadgroup-memory bank conflicts", "conflicts"),
}
_COUNT_UNITS = {"conflict", "conflicts", "count", "counts", "events"}
LABELS = {**COUNTERS, **BANK_COUNTS, **{key: (label, unit) for key, label, unit in _SHADER.values()}}

# Heuristic cut-offs, in counter points. Published M5 profiles put background influence at
# 0-2 points and a tile that thrashes L1 at 50, so 5 separates them.
INFLUENCE_FLOOR = 5.0
LIMITER_FLOOR = 10.0
STALL_FLOOR = 10.0
NAX_IDLE = 0.5
UNDERFILLED = 0.75
FLAT = 1.0


_KEY_PREFIX_RE = re.compile(r"^\s*\d+\.")
_KEY_SEP_RE = re.compile(r"[^a-z0-9]+")


def counter_key(name):
    """`Kernel Occupancy`, `3.Kernel Occupancy` and `occupancy--kernel_occupancy` -> `kernel_occupancy`."""
    name = _KEY_PREFIX_RE.sub("", str(name)).split("--")[-1]
    return _KEY_SEP_RE.sub("_", name.lower()).strip("_")


def _number(value):
    """A finite float, or None: an empty or non-numeric cell is not captured, never zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


# ---------------------------------------------------------------------------
# xctrace XML
# ---------------------------------------------------------------------------

def is_xctrace_export(path):
    """Whether a file opens as an xctrace table export; reads its first 4 KB only."""
    with open(path, errors="replace") as f:
        return "<trace-query-result" in f.read(4096)


# Cell types no used column has. Labels are unique per sample, so keeping theirs costs the most memory.
_UNUSED = {"formatted-label", "percent", "uint32", "boolean"}


def _rows(path, tables):
    """(table, {column: (text, fmt)}) per row, streamed: an export can be gigabytes.

    Every table's name is added to `tables`, also when it has no rows. xctrace writes a value
    once with id="N" and points back to it with ref="N"; both the cells and the elements
    nested in them define ids. An empty cell is a <sentinel/>."""
    seen, table, columns, node = {}, None, [], None
    for event, el in ElementTree.iterparse(path, events=("start", "end")):
        tag = el.tag
        if event == "start":
            if tag == "node":
                node = el
        elif tag == "row":
            cells = {}
            for column, cell in zip(columns, el):
                if "ref" in cell.attrib:
                    cells[column] = seen.get(cell.attrib["ref"])
                elif cell.tag != "sentinel":
                    cells[column] = ((cell.text or "").strip(), cell.get("fmt", ""))
            yield table, cells
            if node is not None:
                node.clear()  # drop the finished rows, or the tree keeps every one of them
        elif tag == "schema":
            table = el.get("name")
            tables.add(table)
            columns = [col.findtext("mnemonic", "") for col in el.findall("col")]
        elif "id" in el.attrib and tag not in _UNUSED:
            seen[el.attrib["id"]] = ((el.text or "").strip(), el.get("fmt", ""))


def _span(cells):
    """A row's (start, end) in ns, or None."""
    start, dur = (_number((cells.get(column) or ("",))[0]) for column in ("start", "duration"))
    return (start, start + dur) if start is not None and dur and dur > 0 else None


def _merge(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _covered(windows, start, end):
    """ns of [start, end) inside the merged windows."""
    total = 0.0
    for i in range(max(0, bisect.bisect_right(windows, [start, math.inf]) - 1), len(windows)):
        if windows[i][0] >= end:
            break
        total += max(0.0, min(end, windows[i][1]) - max(start, windows[i][0]))
    return total


_COUNTER_KEYS = tuple(COUNTERS)
_COUNTER_INDEX = {key: idx for idx, key in enumerate(_COUNTER_KEYS)}
# Cap in-memory sample buffering when metal-gpu-counter-intervals appears before
# metal-gpu-intervals: 500k samples * 25 B (1 uint8 + 3 float64) = 12.5 MiB.
# Standard xctrace exports put metal-gpu-intervals first and buffer 0 samples.
_XCTRACE_SAMPLE_BUFFER_LIMIT = 500_000

# Strict XML 1.0 subset for canonical single-line xctrace <row> lines:
# tag names exclude ':', attributes never repeat (ref alone, or optional id then fmt),
# and values exclude illegal XML 1.0 control chars, '<', '&', ']' (so ']]>' is impossible),
# and U+FFFE/U+FFFF. Any line outside this subset falls back to ElementTree.
_XML_NAME = r"[A-Za-z_][A-Za-z0-9_.-]*"
_SAFE_ATTR = r'[^\x00-\x08\x0b-\x1f<&"\ufffe\uffff]*'
_SAFE_TEXT = r"[^\x00-\x08\x0b-\x1f<&\]\ufffe\uffff]*"
_XML_DECL_RE = re.compile(r'^<\?xml\s+version="1\.0"(?:\s+encoding="[Uu][Tt][Ff]-8")?\s*\?>$')
_SKIP_UNUSED_ROW_RE = re.compile(
    rf'^<row>(?:<sentinel/>|<(?:{_XML_NAME})\s+ref="{_SAFE_ATTR}"\s*/>'
    rf'|<uint32(?:\s+id="{_SAFE_ATTR}")?(?:\s+fmt="{_SAFE_ATTR}")?\s*(?:/>|>{_SAFE_TEXT}</uint32>)'
    rf'|<percent(?:\s+id="{_SAFE_ATTR}")?(?:\s+fmt="{_SAFE_ATTR}")?\s*(?:/>|>{_SAFE_TEXT}</percent>)'
    rf'|<boolean(?:\s+id="{_SAFE_ATTR}")?(?:\s+fmt="{_SAFE_ATTR}")?\s*(?:/>|>{_SAFE_TEXT}</boolean>)'
    rf'|<formatted-label(?:\s+id="{_SAFE_ATTR}")?(?:\s+fmt="{_SAFE_ATTR}")?\s*(?:/>|>{_SAFE_TEXT}</formatted-label>))*</row>$'
)


def _parse_finite(text):
    """Parse a finite float from XML cell text, or None."""
    if not text:
        return None
    try:
        value = float(text)
    except (ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _record_descendant_ids(root, record_seen):
    """Record element ids inside `root` (excluding `root` itself) in ElementTree post-order."""
    unused = _UNUSED
    stack = [(root, False)]
    while stack:
        el, visited = stack.pop()
        if visited:
            if el is not root and el.tag not in unused and "id" in el.attrib:
                record_seen(el.attrib["id"], (el.text or "").strip(), el.get("fmt", ""))
        else:
            stack.append((el, True))
            for child in reversed(el):
                stack.append((child, False))


def _compile_row_matcher(columns, eng_types, role_map):
    """Compile a schema-specialized regex for canonical flat `<row>...</row>` lines.

    Uses zero-backreference patterns keyed to `<engineering-type>` when all columns declare valid
    types, else falls back to generic tag-matched groups. Returns `(regex, slots)` where `slots`
    maps each present role to `(tag_or_group_idx, g_ref, g_id, g_fmt, g_text)`.
    """
    if len(columns) > 18 or len(set(columns)) != len(columns):
        return None, {}
    use_typed = bool(eng_types) and len(eng_types) == len(columns) and all(
        et and re.fullmatch(_XML_NAME, et) and et != "sentinel" for et in eng_types
    )
    parts = ["<row>"]
    slots = {}
    grp = 0
    for idx, col in enumerate(columns):
        role = role_map.get(col, 0)
        if use_typed:
            et = eng_types[idx]
            tname = re.escape(et)
            if role:
                slots[role] = (et, grp, grp + 1, grp + 2, grp + 3)
                grp += 4
                parts.append(
                    rf'(?:<{tname}(?:\s+ref="({_SAFE_ATTR})"\s*/>'
                    rf'|(?:\s+id="({_SAFE_ATTR})")?(?:\s+fmt="({_SAFE_ATTR})")?\s*(?:/>|>({_SAFE_TEXT})</{tname}>))'
                    rf'|<sentinel/>)'
                )
            elif et in _UNUSED:
                parts.append(
                    rf'(?:<{tname}(?:\s+ref="{_SAFE_ATTR}"\s*/>'
                    rf'|(?:\s+id="{_SAFE_ATTR}")?(?:\s+fmt="{_SAFE_ATTR}")?\s*(?:/>|>{_SAFE_TEXT}</{tname}>))'
                    rf'|<sentinel/>)'
                )
            else:
                parts.append(rf'(?:<{tname}\s+ref="{_SAFE_ATTR}"\s*/>|<sentinel/>)')
        else:
            if role:
                slots[role] = (grp, grp + 1, grp + 2, grp + 3, grp + 4)
                grp += 5
                parts.append(
                    rf'<(?P<t{idx}>{_XML_NAME})'
                    rf'(?:\s+ref="({_SAFE_ATTR})"\s*/>'
                    rf'|(?:\s+id="({_SAFE_ATTR})")?(?:\s+fmt="({_SAFE_ATTR})")?\s*(?:/>|>({_SAFE_TEXT})</(?P=t{idx})>))'
                )
            else:
                parts.append(
                    rf'(?:<(?:{_XML_NAME})\s+ref="{_SAFE_ATTR}"\s*/>|<sentinel/>'
                    rf'|<uint32(?:\s+id="{_SAFE_ATTR}")?(?:\s+fmt="{_SAFE_ATTR}")?\s*(?:/>|>{_SAFE_TEXT}</uint32>)'
                    rf'|<percent(?:\s+id="{_SAFE_ATTR}")?(?:\s+fmt="{_SAFE_ATTR}")?\s*(?:/>|>{_SAFE_TEXT}</percent>)'
                    rf'|<boolean(?:\s+id="{_SAFE_ATTR}")?(?:\s+fmt="{_SAFE_ATTR}")?\s*(?:/>|>{_SAFE_TEXT}</boolean>)'
                    rf'|<formatted-label(?:\s+id="{_SAFE_ATTR}")?(?:\s+fmt="{_SAFE_ATTR}")?\s*(?:/>|>{_SAFE_TEXT}</formatted-label>))'
                )
    parts.append(r"</row>\r?\n?$")
    return re.compile("".join(parts)), slots


def _compile_ref_counter_matcher(columns, eng_types):
    """Compile a 5-group zero-id fast matcher for repeated counter rows once `device` is known.

    Matches rows where start/duration/name are pure `ref` cells, value is a `ref`, inline non-`id`
    cell, or `<sentinel/>`, and all unused columns are `ref`, `<sentinel/>`, or `_UNUSED` cells.
    """
    if len(columns) > 18 or len(set(columns)) != len(columns):
        return None, None
    if not (eng_types and len(eng_types) == len(columns) and all(
        et and re.fullmatch(_XML_NAME, et) and et != "sentinel" for et in eng_types
    )):
        return None, None
    role_map = {"start": 1, "duration": 2, "name": 5, "value": 6}
    parts = ["<row>"]
    idx_map = {}
    grp = 0
    for idx, col in enumerate(columns):
        et = eng_types[idx]
        tname = re.escape(et)
        role = role_map.get(col, 0)
        if role in (1, 2, 5):
            idx_map[role] = grp
            grp += 1
            parts.append(rf'<{tname}\s+ref="({_SAFE_ATTR})"\s*/>')
        elif role == 6:
            idx_map[6] = (grp, grp + 1)
            grp += 2
            parts.append(
                rf'(?:<{tname}(?:\s+ref="({_SAFE_ATTR})"\s*/>'
                rf'|(?:\s+fmt="{_SAFE_ATTR}")?\s*(?:/>|>({_SAFE_TEXT})</{tname}>))'
                rf'|<sentinel/>)'
            )
        elif et in _UNUSED:
            parts.append(
                rf'(?:<{tname}(?:\s+ref="{_SAFE_ATTR}"\s*/>'
                rf'|(?:\s+id="{_SAFE_ATTR}")?(?:\s+fmt="{_SAFE_ATTR}")?\s*(?:/>|>{_SAFE_TEXT}</{tname}>))'
                rf'|<sentinel/>)'
            )
        else:
            parts.append(rf'(?:<{tname}\s+ref="{_SAFE_ATTR}"\s*/>|<sentinel/>)')
    parts.append(r"</row>\r?\n?$")
    if len(idx_map) != 4:
        return None, None
    return re.compile("".join(parts)), (idx_map[1], idx_map[2], idx_map[5], idx_map[6][0], idx_map[6][1])


class _XctraceState:
    """Accumulation, id/ref memoization, window sweep, and bounded buffering for one xctrace scan."""

    __slots__ = (
        "windows", "sample_buffer_limit", "tables", "compute", "work",
        "seen", "seen_num", "seen_key", "key_cache", "sums", "rows", "device",
        "active_starts", "active_ends", "active_len", "win_cursor", "last_start",
        "saw_counter_table", "used_online_windows", "windows_dirty",
        "buffering", "buf_overflow", "buf_k", "buf_s", "buf_e", "buf_v",
    )

    def __init__(self, windows=None, sample_buffer_limit=_XCTRACE_SAMPLE_BUFFER_LIMIT):
        self.windows = windows
        self.sample_buffer_limit = sample_buffer_limit
        self.tables = set()
        self.compute = []
        self.work = []
        self.seen = {}
        self.seen_num = {}     # ref -> finite float or False (cached invalid)
        self.seen_key = {}     # ref -> canonical key str or False (cached non-tracked)
        self.key_cache = {}    # raw counter name -> canonical key str or False
        self.sums = {}
        self.rows = 0
        self.device = None
        if windows:
            self.active_starts = [w[0] for w in windows]
            self.active_ends = [w[1] for w in windows]
            self.active_len = len(windows)
        else:
            self.active_starts = None
            self.active_ends = None
            self.active_len = 0
        self.win_cursor = 0
        self.last_start = -math.inf
        self.saw_counter_table = False
        self.used_online_windows = False
        self.windows_dirty = False
        self.buffering = False
        self.buf_overflow = False
        self.buf_k = self.buf_s = self.buf_e = self.buf_v = None

    def resolve_key(self, raw):
        key = self.key_cache.get(raw)
        if key is None:
            cand = counter_key(raw)
            key = cand if cand in COUNTERS else False
            self.key_cache[raw] = key
        return key

    def record_seen(self, eid, text, fmt):
        if eid in self.seen:
            self.seen_num.pop(eid, None)
            self.seen_key.pop(eid, None)
        self.seen[eid] = (text, fmt)

    def resolve_ref_num(self, ref):
        val = self.seen_num.get(ref)
        if val is not None:
            return val
        pair = self.seen.get(ref)
        if pair is None:
            return False
        parsed = _parse_finite(pair[0])
        val = False if parsed is None else parsed
        self.seen_num[ref] = val
        return val

    def resolve_ref_key(self, ref):
        key = self.seen_key.get(ref)
        if key is not None:
            return key
        pair = self.seen.get(ref)
        if pair is None:
            return False
        raw = pair[1] or pair[0]
        key = self.resolve_key(raw) if raw else False
        self.seen_key[ref] = key
        return key

    def on_counter_schema(self):
        if self.windows is None and not self.windows_dirty:
            if not self.saw_counter_table:
                if self.compute or self.work:
                    merged = _merge(self.compute or self.work)
                    self.active_starts = [w[0] for w in merged]
                    self.active_ends = [w[1] for w in merged]
                    self.active_len = len(merged)
                    self.win_cursor = 0
                    self.last_start = -math.inf
                    self.used_online_windows = True
                elif not self.buf_overflow and self.buf_k is None:
                    self.buffering = True
                    self.buf_k = array.array("B")
                    self.buf_s = array.array("d")
                    self.buf_e = array.array("d")
                    self.buf_v = array.array("d")
            elif not self.used_online_windows and (self.compute or self.work):
                # Interleaved COUNTER -> WINDOW -> COUNTER: fall back to a second pass.
                self.windows_dirty = True
                self.buffering = False
                self.buf_k = self.buf_s = self.buf_e = self.buf_v = None
        self.saw_counter_table = True

    def add_window(self, s0, dur, channel):
        if self.windows is None and s0 is not None and dur is not None and dur > 0.0:
            span = (s0, s0 + dur)
            if channel and "compute" in channel.lower():
                self.compute.append(span)
            else:
                self.work.append(span)
            if self.used_online_windows:
                self.windows_dirty = True

    def covered(self, s0, e0):
        starts = self.active_starts
        ends = self.active_ends
        n = self.active_len
        if s0 >= self.last_start:
            self.last_start = s0
            i = self.win_cursor
            while i < n and ends[i] <= s0:
                i += 1
            self.win_cursor = i
        else:
            self.last_start = s0
            i = bisect.bisect_right(starts, s0) - 1
            if i < 0:
                i = 0
            elif ends[i] <= s0:
                i += 1
            self.win_cursor = i
        if i >= n:
            return 0.0
        ws = starts[i]
        if ws >= e0:
            return 0.0
        we = ends[i]
        if ws <= s0 and e0 <= we:
            return e0 - s0
        total = max(0.0, (e0 if e0 < we else we) - (s0 if s0 > ws else ws))
        i += 1
        while i < n:
            ws = starts[i]
            if ws >= e0:
                break
            we = ends[i]
            ov = (e0 if e0 < we else we) - (s0 if s0 > ws else ws)
            if ov > 0.0:
                total += ov
            i += 1
        return total

    def add_sample(self, key, s0, e0, val):
        if self.active_starts is not None:
            weight = self.covered(s0, e0)
            if weight <= 0.0:
                return
        else:
            weight = e0 - s0
            if weight <= 0.0:
                return
            if self.buffering:
                if len(self.buf_k) < self.sample_buffer_limit:
                    self.buf_k.append(_COUNTER_INDEX[key])
                    self.buf_s.append(s0)
                    self.buf_e.append(e0)
                    self.buf_v.append(val)
                else:
                    self.buffering = False
                    self.buf_overflow = True
                    self.buf_k = self.buf_s = self.buf_e = self.buf_v = None
        tot = self.sums.get(key)
        if tot is None:
            self.sums[key] = [val * weight, weight, val, val, 1]
        else:
            tot[0] += val * weight
            tot[1] += weight
            if val < tot[2]:
                tot[2] = val
            if val > tot[3]:
                tot[3] = val
            tot[4] += 1

    def to_result(self):
        return {
            "tables": self.tables, "compute": self.compute, "work": self.work,
            "sums": self.sums, "rows": self.rows, "device": self.device,
            "used_online_windows": self.used_online_windows, "windows_dirty": self.windows_dirty,
            "buf_overflow": self.buf_overflow, "buf": (self.buf_k, self.buf_s, self.buf_e, self.buf_v),
        }


def _fold_buffered_samples(buf_k, buf_s, buf_e, buf_v, windows):
    """Apply merged GPU work windows to compact buffered counter samples."""
    state = _XctraceState(windows=windows)
    covered = state.covered
    sums = state.sums
    sums_get = sums.get
    counter_keys = _COUNTER_KEYS
    for idx in range(len(buf_k)):
        weight = covered(buf_s[idx], buf_e[idx])
        if weight <= 0.0:
            continue
        key = counter_keys[buf_k[idx]]
        val = buf_v[idx]
        tot = sums_get(key)
        if tot is None:
            sums[key] = [val * weight, weight, val, val, 1]
        else:
            tot[0] += val * weight
            tot[1] += weight
            if val < tot[2]:
                tot[2] = val
            if val > tot[3]:
                tot[3] = val
            tot[4] += 1
    return sums


def _scan_xctrace_lines(path, windows=None, *, sample_buffer_limit=_XCTRACE_SAMPLE_BUFFER_LIMIT):
    """Single-pass streamer for canonical `xcrun xctrace export` XML.

    Returns None on any non-canonical document structure, encoding, or malformed syntax so the
    caller falls back to `_scan_xctrace_et` for full XML 1.0 handling and error reporting.
    """
    state = _XctraceState(windows=windows, sample_buffer_limit=sample_buffer_limit)
    isfinite = math.isfinite
    unused = _UNUSED
    fromstring = ElementTree.fromstring
    seen_get = state.seen.get
    seen_num_get = state.seen_num.get
    seen_key_get = state.seen_key.get
    resolve_ref_num = state.resolve_ref_num
    resolve_ref_key = state.resolve_ref_key
    resolve_key = state.resolve_key
    record_seen = state.record_seen
    add_sample = state.add_sample

    table_mode = 0  # 0=other, 1=WINDOW_TABLE, 2=COUNTER_TABLE
    columns = ()
    row_re = None
    row_re_no_gpu = None
    ref_match = None
    ref_idx = None
    c_slots = None
    c_slots_ng = None
    w_slots = None
    covered_fn = state.covered
    sums = state.sums
    sums_get = sums.get
    counter_index = _COUNTER_INDEX

    def apply_schema(schema_el):
        nonlocal table_mode, columns, row_re, row_re_no_gpu, ref_match, ref_idx
        nonlocal c_slots, c_slots_ng, w_slots

        _record_descendant_ids(schema_el, record_seen)
        tname = schema_el.get("name")
        state.tables.add(tname)
        cols_el = schema_el.findall("col")
        columns = tuple(col.findtext("mnemonic", "") for col in cols_el)
        eng_types = tuple(col.findtext("engineering-type", "") for col in cols_el)
        if tname == COUNTER_TABLE:
            table_mode = 2
            row_re, s1 = _compile_row_matcher(
                columns, eng_types, {"start": 1, "duration": 2, "gpu": 4, "name": 5, "value": 6})
            row_re_no_gpu, s2 = _compile_row_matcher(
                columns, eng_types, {"start": 1, "duration": 2, "name": 5, "value": 6})
            ref_re, ref_idx = _compile_ref_counter_matcher(columns, eng_types)
            ref_match = ref_re.match if ref_re is not None else None
            c_slots = (s1[1], s1[2], s1[5], s1[6], s1.get(4)) if (
                row_re is not None and {1, 2, 5, 6} <= s1.keys()) else None
            if c_slots is None:
                row_re = None
            c_slots_ng = (s2[1], s2[2], s2[5], s2[6], None) if (
                row_re_no_gpu is not None and {1, 2, 5, 6} <= s2.keys()) else None
            if c_slots_ng is None:
                row_re_no_gpu = None
            state.on_counter_schema()
        elif tname == WINDOW_TABLE:
            table_mode = 1
            row_re, sw = _compile_row_matcher(columns, eng_types, {"start": 1, "duration": 2, "channel-name": 3})
            w_slots = (sw.get(1), sw.get(2), sw.get(3)) if row_re is not None else None
            row_re_no_gpu = ref_match = None
            ref_idx = c_slots = c_slots_ng = None
        else:
            table_mode = 0
            row_re = row_re_no_gpu = ref_match = None
            ref_idx = c_slots = c_slots_ng = w_slots = None

    def read_slot_num(g, sl):
        ref = g[sl[1]]
        if ref is not None:
            val = resolve_ref_num(ref)
            return None if val is False else val
        tg = sl[0] if type(sl[0]) is str else g[sl[0]]
        return None if tg == "sentinel" else _parse_finite(g[sl[4]])

    def read_slot_text(g, sl):
        ref = g[sl[1]]
        if ref is not None:
            pair = seen_get(ref)
            return (pair[1] or pair[0]) if pair else ""
        tg = sl[0] if type(sl[0]) is str else g[sl[0]]
        if tg == "sentinel":
            return ""
        return g[sl[3]] or (g[sl[4]] or "").strip()

    def handle_row_et(line):
        try:
            row_el = fromstring(line)
        except ElementTree.ParseError:
            return False
        if row_el.tag != "row":
            return False
        _record_descendant_ids(row_el, record_seen)
        if table_mode == 0:
            return True
        cells = {}
        for col, cell in zip(columns, row_el):
            if "ref" in cell.attrib:
                cells[col] = seen_get(cell.attrib["ref"])
            elif cell.tag != "sentinel":
                cells[col] = ((cell.text or "").strip(), cell.get("fmt", ""))
        if table_mode == 2:
            state.rows += 1
            gpu = cells.get("gpu")
            if state.device is None and gpu:
                state.device = (gpu[1] or gpu[0]) or None
            name = cells.get("name")
            key = resolve_key(name[1] or name[0]) if name and (name[1] or name[0]) else False
            if not key:
                return True
            s0 = _parse_finite((cells.get("start") or ("",))[0])
            dur = _parse_finite((cells.get("duration") or ("",))[0])
            val = _parse_finite((cells.get("value") or ("",))[0])
            if s0 is not None and dur is not None and dur > 0.0 and val is not None:
                add_sample(key, s0, s0 + dur, val)
        elif table_mode == 1:
            s0 = _parse_finite((cells.get("start") or ("",))[0])
            dur = _parse_finite((cells.get("duration") or ("",))[0])
            ch = cells.get("channel-name") or ("", "")
            state.add_window(s0, dur, ch[1] or ch[0])
        return True

    def try_fast_row(row_text):
        if table_mode == 2:
            rx = row_re_no_gpu if state.device is not None else row_re
            if rx is not None:
                m = rx.match(row_text)
                if m is not None:
                    g = m.groups()
                    state.rows += 1
                    s_sl, d_sl, n_sl, v_sl, g_sl = c_slots_ng if state.device is not None else c_slots
                    for sl in (s_sl, d_sl, n_sl, v_sl, g_sl):
                        if sl is not None:
                            eid = g[sl[2]]
                            if eid is not None:
                                tg = sl[0] if type(sl[0]) is str else g[sl[0]]
                                if tg not in unused:
                                    record_seen(eid, (g[sl[4]] or "").strip(), g[sl[3]] or "")
                    if g_sl is not None:
                        state.device = read_slot_text(g, g_sl) or None
                    nm_ref = g[n_sl[1]]
                    if nm_ref is not None:
                        key = seen_key_get(nm_ref)
                        if key is None:
                            key = resolve_ref_key(nm_ref)
                    else:
                        raw = read_slot_text(g, n_sl)
                        key = resolve_key(raw) if raw else False
                    if not key:
                        return True
                    val = read_slot_num(g, v_sl)
                    if val is None:
                        return True
                    s0 = read_slot_num(g, s_sl)
                    if s0 is None:
                        return True
                    dur = read_slot_num(g, d_sl)
                    if dur is None or dur <= 0.0:
                        return True
                    add_sample(key, s0, s0 + dur, val)
                    return True
        elif table_mode == 1 and row_re is not None:
            m = row_re.match(row_text)
            if m is not None:
                g = m.groups()
                s_sl, d_sl, c_sl = w_slots
                for sl in (s_sl, d_sl, c_sl):
                    if sl is not None:
                        eid = g[sl[2]]
                        if eid is not None:
                            tg = sl[0] if type(sl[0]) is str else g[sl[0]]
                            if tg not in unused:
                                record_seen(eid, (g[sl[4]] or "").strip(), g[sl[3]] or "")
                if state.windows is None and s_sl is not None and d_sl is not None:
                    s0 = read_slot_num(g, s_sl)
                    dur = read_slot_num(g, d_sl)
                    if s0 is not None and dur is not None and dur > 0.0:
                        ch = read_slot_text(g, c_sl) if c_sl is not None else ""
                        state.add_window(s0, dur, ch)
                return True
        return False

    # Document state: 0=before root, 1=in root, 2=in node, 3=after root
    doc_state = 0
    seen_any_line = False
    try:
        with open(path, "r", encoding="utf-8", errors="strict") as fh:
            for raw_line in fh:
                if doc_state == 2 and raw_line.startswith("<row>"):
                    # Hot path (~95% of real xctrace counter rows): 5-group zero-id ref match.
                    if table_mode == 2 and state.device is not None and ref_match is not None:
                        m = ref_match(raw_line)
                        if m is not None:
                            g = m.groups()
                            state.rows += 1
                            i_s, i_d, i_n, i_vr, i_vt = ref_idx
                            nm_ref = g[i_n]
                            key = seen_key_get(nm_ref)
                            if key is None:
                                key = resolve_ref_key(nm_ref)
                            if not key:
                                continue
                            vl_ref = g[i_vr]
                            if vl_ref is not None:
                                val = seen_num_get(vl_ref)
                                if val is None:
                                    val = resolve_ref_num(vl_ref)
                                if val is False:
                                    continue
                            else:
                                txt = g[i_vt]
                                if not txt:
                                    continue
                                try:
                                    val = float(txt)
                                except (ValueError, OverflowError):
                                    continue
                                if not isfinite(val):
                                    continue
                            st_ref = g[i_s]
                            s0 = seen_num_get(st_ref)
                            if s0 is None:
                                s0 = resolve_ref_num(st_ref)
                            if s0 is False:
                                continue
                            du_ref = g[i_d]
                            dur = seen_num_get(du_ref)
                            if dur is None:
                                dur = resolve_ref_num(du_ref)
                            if dur is False or dur <= 0.0:
                                continue
                            e0 = s0 + dur
                            starts = state.active_starts
                            if starts is not None:
                                i = state.win_cursor
                                if s0 >= state.last_start and i < state.active_len and starts[i] <= s0 and e0 <= state.active_ends[i]:
                                    state.last_start = s0
                                    weight = e0 - s0
                                else:
                                    weight = covered_fn(s0, e0)
                                if weight <= 0.0:
                                    continue
                            else:
                                weight = e0 - s0
                                if weight <= 0.0:
                                    continue
                                if state.buffering:
                                    if len(state.buf_k) < sample_buffer_limit:
                                        state.buf_k.append(counter_index[key])
                                        state.buf_s.append(s0)
                                        state.buf_e.append(e0)
                                        state.buf_v.append(val)
                                    else:
                                        state.buffering = False
                                        state.buf_overflow = True
                                        state.buf_k = state.buf_s = state.buf_e = state.buf_v = None
                            tot = sums_get(key)
                            if tot is None:
                                sums[key] = [val * weight, weight, val, val, 1]
                            else:
                                tot[0] += val * weight
                                tot[1] += weight
                                if val < tot[2]:
                                    tot[2] = val
                                if val > tot[3]:
                                    tot[3] = val
                                tot[4] += 1
                            continue
                    if try_fast_row(raw_line):
                        continue
                if not seen_any_line:
                    seen_any_line = True
                    if _XML_DECL_RE.match(raw_line.rstrip("\r\n")):
                        continue
                line = raw_line.strip()
                if not line:
                    continue
                if doc_state == 2:
                    if line.startswith("<row") and line.endswith("</row>"):
                        if line.startswith("<row>") and try_fast_row(line):
                            continue
                        if table_mode == 0 and _SKIP_UNUSED_ROW_RE.match(line) is not None:
                            continue
                        if not handle_row_et(line):
                            return None
                        continue
                    if line == "</node>":
                        doc_state = 1
                        continue
                    if line.startswith("<schema") and (line.endswith("</schema>") or line.endswith("/>")):
                        try:
                            el = fromstring(line)
                        except ElementTree.ParseError:
                            return None
                        if el.tag != "schema":
                            return None
                        apply_schema(el)
                        continue
                    return None
                if doc_state == 1:
                    if line == "</trace-query-result>":
                        doc_state = 3
                        continue
                    if line.startswith("<node"):
                        if line.endswith("</node>") or line.endswith("/>"):
                            try:
                                node_el = fromstring(line)
                            except ElementTree.ParseError:
                                return None
                            if node_el.tag != "node" or "id" in node_el.attrib:
                                return None
                            for child in node_el:
                                if child.tag == "schema":
                                    apply_schema(child)
                                else:
                                    return None
                            continue
                        if line.endswith(">"):
                            try:
                                node_el = fromstring(line + "</node>")
                            except ElementTree.ParseError:
                                return None
                            if node_el.tag != "node" or "id" in node_el.attrib:
                                return None
                            if len(node_el) == 0:
                                doc_state = 2
                                continue
                            if len(node_el) == 1 and node_el[0].tag == "schema":
                                apply_schema(node_el[0])
                                doc_state = 2
                                continue
                    return None
                if doc_state == 0:
                    if line == "<trace-query-result>":
                        doc_state = 1
                        continue
                    return None
                return None
    except UnicodeDecodeError:
        return None

    return state.to_result() if doc_state == 3 else None


def _scan_xctrace_et(path, windows=None, *, sample_buffer_limit=_XCTRACE_SAMPLE_BUFFER_LIMIT):
    """Single-pass ElementTree fallback for non-canonical, multi-line, or malformed XML."""
    state = _XctraceState(windows=windows, sample_buffer_limit=sample_buffer_limit)
    resolve_key = state.resolve_key
    add_sample = state.add_sample
    in_counter = False
    for table, cells in _rows(path, state.tables):
        if table == COUNTER_TABLE:
            if not in_counter:
                state.on_counter_schema()
                in_counter = True
            state.rows += 1
            gpu, name = cells.get("gpu"), cells.get("name")
            if state.device is None and gpu:
                state.device = (gpu[1] or gpu[0]) or None
            key = resolve_key(name[1] or name[0]) if name and (name[1] or name[0]) else False
            if not key:
                continue
            s0 = _parse_finite((cells.get("start") or ("",))[0])
            dur = _parse_finite((cells.get("duration") or ("",))[0])
            val = _parse_finite((cells.get("value") or ("",))[0])
            if s0 is not None and dur is not None and dur > 0.0 and val is not None:
                add_sample(key, s0, s0 + dur, val)
        else:
            in_counter = False
            if table == WINDOW_TABLE and windows is None:
                s0 = _parse_finite((cells.get("start") or ("",))[0])
                dur = _parse_finite((cells.get("duration") or ("",))[0])
                ch = cells.get("channel-name") or ("", "")
                state.add_window(s0, dur, ch[1] or ch[0])
    return state.to_result()


def _scan(path, windows=None):
    """One pass: time-weighted counter sums (inside `windows` when given) and the GPU work spans."""
    found = _scan_xctrace_lines(path, windows)
    return found if found is not None else _scan_xctrace_et(path, windows)


def parse_xctrace(path):
    """Time-weighted counter means of an xctrace export, or None when it holds no counter table."""
    used_lines = True
    found = _scan_xctrace_lines(path)
    if found is None:
        used_lines = False
        found = _scan_xctrace_et(path)
    if COUNTER_TABLE not in found["tables"]:
        if RAW_TABLE not in found["tables"]:
            return None
        return {"tool": "xctrace", "scopes": [], "meta": {}, "flags": [
            f"{RAW_TABLE} rows carry counter ids without names: export the {COUNTER_TABLE} table instead"]}
    # Compute work alone when any is labeled so: these counters describe kernels, and samples taken
    # while only the window server draws would pull every mean toward zero.
    windows = _merge(found["compute"] or found["work"])
    if windows:
        if found["used_online_windows"] and not found["windows_dirty"]:
            sums = found["sums"]
        elif not found["buf_overflow"] and found["buf"][0] is not None and not found["windows_dirty"]:
            sums = _fold_buffered_samples(*found["buf"], windows)
        else:
            rescan = _scan_xctrace_lines(path, windows) if used_lines else None
            sums = (rescan if rescan is not None else _scan_xctrace_et(path, windows))["sums"]
    else:
        sums = found["sums"]
    counters = {key: {"value": weighted / weight, "min": low, "max": high, "samples": count}
                for key, (weighted, weight, low, high, count) in sums.items()}
    flags = []
    if not found["rows"]:
        flags.append("the export has a counter table but no rows: record with a GPU counter set "
                     "(Instruments > Recording Options > Performance Limiters)")
    elif not counters:
        flags.append("no occupancy, register-pressure or Neural Accelerator samples during GPU work: "
                     "record with the Performance Limiters counter set")
    elif not windows:
        flags.append("counters are averaged over the whole recording, idle GPU time included: put the "
                     f"{WINDOW_TABLE} table in the same file to count compute work only")
    return {"tool": "xctrace", "scopes": [{"name": None, "counters": counters}] if counters else [],
            "meta": {"device": found["device"],
                     "gpu_work_ms": round(sum(e - b for b, e in windows) / 1e6, 3) if windows else None},
            "flags": flags}

# ---------------------------------------------------------------------------
# Xcode counter CSV
# ---------------------------------------------------------------------------

MAX_ENCODERS = 12  # how many get their readings spelled out; every encoder is filed, because --diff judges the rows


def is_xcode_csv(text):
    line = text[:4096].lstrip("\ufeff \t\r\n").split("\n", 1)[0]
    return "Encoder FunctionIndex" in line and "Encoder Label" in line


def parse_xcode_csv(text):
    """One scope per compute encoder of the Metal debugger's counter table."""
    table = csv.reader(io.StringIO(text.lstrip("\ufeff \t\r\n")))
    header = [h.strip() for h in next(table)]
    columns = {}
    for i, name in enumerate(header):  # Xcode repeats some names; the first column wins
        columns.setdefault(counter_key(name), i)
    # Resolve the projection once in report order. A debugger export often contains
    # unrelated columns and only a subset of the counters this parser knows about.
    projection = [(key, columns[key]) for key in COUNTERS if key in columns]
    labels = tuple(columns.get(key) for key in ("commandbuffer_label", "encoder_label", "index"))
    scopes, other, seen = [], 0, {}
    for cells in table:
        width = len(cells)
        counters = {key: {"value": value} for key, i in projection
                    if i < width and (value := _number(cells[i].strip())) is not None}
        if not counters:
            continue
        # Xcode writes 0.00, not a blank, in the compute columns of a render encoder
        if not any(counters.get(key, {}).get("value") for key in (OCCUPANCY, NAX_UTIL, NAX_LIMITER)):
            other += 1
            continue
        command, encoder, index = (cells[i].strip() if i is not None and i < width else "" for i in labels)
        name = " / ".join(filter(None, (command, encoder))) or f"encoder {index or len(scopes) + 1}"
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:  # equal labels must not fold into one row
            name += f" #{seen[name]}"
        scopes.append({"name": name, "counters": counters})
    flags = []
    if other:
        flags.append(f"{other} encoder(s) without kernel occupancy left out")
    if len(scopes) > MAX_ENCODERS:
        flags.append(f"readings cover the first {MAX_ENCODERS} of {len(scopes)} compute encoders; "
                     "the rows and --diff cover them all")
    if not scopes:
        flags.append("no compute encoder with counters in the export")
    return {"tool": "xcode", "scopes": scopes,
            "meta": {"compute_encoders": len(scopes)}, "flags": flags}


# ---------------------------------------------------------------------------
# gpudebug JSON
# ---------------------------------------------------------------------------

def _gpudebug_stats(doc):
    counters = doc.get("counters")
    if not isinstance(counters, dict):
        return {}
    flat = {}
    for name, stat in counters.items():
        if not isinstance(stat, dict):
            continue
        for key, entry in [(name, stat)] if "average" in stat else stat.items():
            if isinstance(entry, dict) and "average" in entry:
                flat.setdefault(counter_key(key), entry)
    return {key: stat for key, stat in flat.items()
            if key in COUNTERS or (key in BANK_COUNTS and str(stat.get("unit", "")).strip().casefold() in _COUNT_UNITS)}


def is_gpudebug(doc):
    return bool(_gpudebug_stats(doc))


def parse_gpudebug(doc):
    counters, flags, unread = {}, [], []
    for key, stat in _gpudebug_stats(doc).items():
        value = _number(stat.get("average"))
        if value is None:
            unread.append(LABELS[key][0])
            continue
        counters[key] = {"value": value, "min": _number(stat.get("min")), "max": _number(stat.get("max"))}
    shader = doc.get("shader") if isinstance(doc.get("shader"), dict) else {}
    for name, (key, _label, _unit) in _SHADER.items():
        if (value := _number(shader.get(name))) is not None:
            counters[key] = {"value": int(value)}
    frame = doc.get("frame") if isinstance(doc.get("frame"), dict) else {}
    if str(frame.get("Consistent state", "")).lower() == "no":
        flags.append("the GPU did not hold its performance state: do not compare this profile's time")
    if unread:
        flags.append("counters without a numeric average left out: " + ", ".join(unread))
    gpu_ms = re.fullmatch(r"([\d.]+) ms", str(frame.get("GPU time", "")))
    return {"tool": "gpudebug", "scopes": [{"name": None, "counters": counters}] if counters else [],
            "meta": {"device": doc.get("device"), "cores": frame.get("Cores"),
                     "gpu_ms": _number(gpu_ms[1]) if gpu_ms else None}, "flags": flags}


# ---------------------------------------------------------------------------
# Reading the counters
# ---------------------------------------------------------------------------

def unit_stall_points(values):
    """Limiter minus utilization for hardware units with both counters, not aggregate back-pressure."""
    return {unit: limit - util for unit in _UNITS
            if (limit := values.get(f"{unit}_limiter")) is not None
            and (util := values.get(f"{unit}_utilization")) is not None and limit >= util}


def verdict(values):
    """What limits one scope, from {counter: value}. Every field is None when its counters are absent.

    limit     the unit with the highest limiter, when that reaches LIMITER_FLOOR
    stall     that unit's limiter - utilization
    pressure  the strongest occupancy influence, when it reaches INFLUENCE_FLOOR
    """
    out = {"limit": None, "limiter": None, "stall": None, "pressure": None, "influence": None}
    limiters = [(values[f"{unit}_limiter"], unit) for unit in _UNITS if f"{unit}_limiter" in values]
    if limiters:
        value, unit = max(limiters)
        if value >= LIMITER_FLOOR:
            out["limit"], out["limiter"] = _UNITS[unit], value
            if (util := values.get(f"{unit}_utilization")) is not None:
                out["stall"] = max(0.0, value - util)
    influences = [(values[key], key) for key in INFLUENCES if key in values]
    if influences:
        value, key = max(influences)
        if value >= INFLUENCE_FLOOR:
            out["pressure"], out["influence"] = INFLUENCES[key].removesuffix(" Influence"), value
    return out


def summary(v):
    """A verdict in a few words, for a before -> after line."""
    parts = [f"{v['pressure']} on occupancy"] if v["pressure"] else []
    if v["limit"]:
        parts.append(f"{v['limit']} limiter {v['limiter']:.1f}%")
    return ", ".join(parts) or "no dominant limit"


def reading(values):
    """The sentences a lane should read first for one scope."""
    v, lines = verdict(values), []
    if v["pressure"]:
        lines.append(f"occupancy is held down by {v['pressure']} (influence {v['influence']:.1f}%)")
    if v["limit"]:
        line = f"top limiter: {v['limit']} {v['limiter']:.1f}%"
        if v["stall"] is not None:
            line += f", stalled {v['stall']:.1f} points"
            if v["stall"] >= STALL_FLOOR:
                line += " (the unit has work but waits)"
            elif v["limit"] == _UNITS["neural_accelerator"]:
                line += " (the matrix units are fed: less or cheaper matrix work is the way forward)"
        lines.append(line)
    elif any(f"{unit}_limiter" in values for unit in _UNITS):
        lines.append(f"no unit's limiter reaches {LIMITER_FLOOR:.0f}%")
    nax, spilled = values.get(NAX_UTIL), values.get(SPILLED)
    if nax is not None and max(nax, values.get(NAX_LIMITER, 0.0)) < NAX_IDLE:
        lines.append("the Neural Accelerators did no work")
    occupancy, target = values.get(OCCUPANCY), values.get(OCCUPANCY_TARGET)
    if occupancy is not None and target and not v["pressure"] and occupancy < UNDERFILLED * target:
        lines.append(f"kernel occupancy {occupancy:.1f}% is well under the {target:.1f}% target with no pressure "
                     "counter active: check grid size, barriers and gaps between dispatches")
    register = values.get("register_pressure_influence")
    if spilled and register is not None:
        lines.append(f"{spilled} B spilled, register pressure influence {register:.1f}%: "
                     + ("the spills cost occupancy" if register >= INFLUENCE_FLOOR
                        else "the spills are not what limits occupancy"))
    return lines


# ---------------------------------------------------------------------------
# Diff
# ---------------------------------------------------------------------------

_HIGHER_IS_WORSE = {*INFLUENCES, SPILLED}


def _scopes_of(report):
    """{(tool_kind, scope): {counter: value}} from a report's rows, so a saved report diffs like a receipt.

    A counter two receipts both report has no single value and is dropped."""
    scopes, repeated = {}, set()
    for row in report.get("attribution", []):
        key, value = row.get("counter"), row.get("value")
        if key not in LABELS or isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        where = (str(row.get("tool_kind")), row.get("scope"))
        if key in scopes.setdefault(where, {}):
            repeated.add((where, key))
        scopes[where][key] = value
    for where, key in repeated:
        scopes[where].pop(key, None)
    return scopes


def _change(key, delta):
    if abs(delta) < FLAT:
        return "flat"
    if key in _HIGHER_IS_WORSE:
        return "worse" if delta > 0 else "better"
    if key == NAX_UTIL:
        return "better" if delta > 0 else "worse"
    return "changed"  # occupancy or a limiter going up is neither good nor bad on its own


def compare(before, after):
    """Per-scope counter changes between two reports, or [] when either has none.

    Only NAX utilization, the pressure influences and spills get better/worse: the fastest
    published M5 kernels run at low occupancy, and a limiter also rises when its unit does more."""
    b_scopes, a_scopes = _scopes_of(before), _scopes_of(after)
    out = []
    for where, b in b_scopes.items():
        a = a_scopes.get(where)
        shared = [key for key in b if a and key in a]
        if not shared:
            continue
        rows = [{"counter": key, "label": LABELS[key][0], "unit": LABELS[key][1],
                 "before": b[key], "after": a[key], "delta": round(a[key] - b[key], 3),
                 "change": _change(key, a[key] - b[key])} for key in shared]
        rows.sort(key=lambda r: ({"worse": 0, "better": 1, "changed": 2, "flat": 3}[r["change"]], -abs(r["delta"])))
        out.append({"tool_kind": where[0], "scope": where[1],
                    "before": verdict(b), "after": verdict(a),
                    "shift": f"{summary(verdict(b))} -> {summary(verdict(a))}", "rows": rows})
    return out


def compare_markdown(scopes):
    lines, more = [], len(scopes) - MAX_ENCODERS
    if more > 0:  # the largest regressions first; `rows` opens with the worst counter of its scope
        scopes = sorted(scopes, key=lambda s: (s["rows"][0]["change"] != "worse", -abs(s["rows"][0]["delta"])))
    for s in scopes[:MAX_ENCODERS]:
        title = "Metal counters" + (f": {s['scope']}" if s["scope"] else "")
        lines += ["", f"## {title.replace('|', '/')}", "", f"limit: {s['shift']}", "",
                  "| counter | before | after | delta | change |", "|---|---|---|---|---|"]
        moved = [r for r in s["rows"] if r["change"] != "flat"]
        for r in moved:
            unit = "%" if r["unit"] == "%" else f" {r['unit']}"
            points = " points" if r["unit"] == "%" else unit
            lines.append(f"| {r['label']} | {r['before']:g}{unit} | {r['after']:g}{unit} | "
                         f"{r['delta']:+g}{points} | {r['change']} |")
        flat = len(s["rows"]) - len(moved)
        if flat:
            lines.append(f"| {flat} counter(s) moved less than {FLAT:g} | | | | flat |")
    if more > 0:
        lines += ["", f"{more} more scope(s) compared: leave out --compare to list them all"]
    return lines
