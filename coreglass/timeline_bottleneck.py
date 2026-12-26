"""Streaming single-pass dispatch-timeline bottleneck finder.

`xray._spans_record` turns a dispatch timeline (Metal `sushi.timeline.v1`,
Vulkan `vulkan-trace/1` spans, honeykrisp stream ranges) into the shared
report: per-track busy/wall rows, per-name attribution, headroom rows. It
does that in three passes over the span list before report assembly —
collect non-pass coverage and merge it, re-emit with `gpu.pass` records
split around their dispatches, accumulate per-track state — while
`_finite` re-runs three isinstance checks per field per pass and every
interval list is sorted and re-merged at finish even though a capture is
already time-ordered.

`StreamingBottleneck` produces the identical bottleneck report in one feed
pass:

- every span updates all per-track accumulators — duration sum, busy-time
  union, name totals — on the same visit;
- `gpu.pass` records defer to finish(), then split once against their
  track's already-merged coverage (the accumulators are order-independent:
  sums, counts, min/max, and interval unions);
- field checks collapse to a `type()` fast path — one branch for ints,
  three comparisons for floats — instead of three `isinstance` calls;
- wait classification is memoized per name — a capture repeats a few
  hundred kernel names tens of thousands of times, so each distinct name
  classifies once (the "compiled pattern cache": name -> verdict);
- interval unions grow incrementally: a span appended in nondecreasing
  start order merges in O(1) (extend the open interval or start a new
  one), so ordered captures never sort and never re-merge. A producer
  that writes out of order marks the list dirty and falls back to the
  sorted merge at finish — same result, same worst case.

`waterfall()` is the optional when-did-each-top-kernel-run surface: both
engines merge per-name coverage on demand — the baseline walks the spans
one more time to gather the intervals; the streaming engine collected them
during its single pass, so it pays only the merge and the binning.

`NaiveBottleneck` ships the multi-pass shape as the honest baseline; the
two emit identical reports, which the tests pin across pass nests, wait
spans, clock-free records, out-of-order spans, and interleaved tracks.
"""
import bisect
import math

WATERFALL_BINS = 40
_TOP = 12
_INF = float("inf")

# device-track classification keys, in priority order (first substring wins)
_DEVICE = (("gpu", "gpu"), ("ane", "ane"), ("neural", "ane"), ("ssd", "ssd"), ("nvme", "ssd"), ("mem", "mem"),
           ("cpu", "cpu"))


def _finite(v):
    """Baseline field check — the shape xray._finite runs today."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v \
        and v not in (_INF, -_INF)


def _finite_fast(v):
    """The streaming field check: type() resolves int/float in one branch
    (bool is a subclass, not a type match) instead of two isinstance calls;
    floats then need only the nan self-compare and the two inf compares.
    Accepts exactly the set _finite accepts for int/float inputs."""
    t = type(v)
    return t is int or (t is float and v == v and v != _INF and v != -_INF)


def _component(track):
    low = track.lower()
    return next((comp for key, comp in _DEVICE if key in low), "host")


def _gpu_waits(name):
    return name == "gpu.idle" or name.startswith("gpu.wait")


def _merged(intervals):
    """Sorted, disjoint [start, end] pairs covering the same time."""
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _outside(start, end, covered):
    """The parts of [start, end) in ns that sorted, disjoint `covered` leaves free."""
    out = []
    for i in range(max(bisect.bisect_left(covered, [start]) - 1, 0), len(covered)):
        a, b = covered[i]
        if a >= end:
            break
        if a - start >= 1:
            out.append((start, a))
        start = max(start, b)
    if end - start >= 1:
        out.append((start, end))
    return out


def _quantile(ordered, q):
    return ordered[min(len(ordered) - 1, int(len(ordered) * q))]


def _new_track(start, dur):
    """Per-track accumulator. `busy`/`total` are running sums; `ivm` is the
    incrementally-merged busy union (dirty -> remerge `iv` at finish);
    `names` maps name -> [ns, count, covered-or-None, raw intervals];
    `di`/`npos` hold each row's and name's first-emission index so pass
    pieces absorbed at settle can be put back in the baseline's order."""
    return {"durs": [], "di": [], "total": 0, "iv": [], "ivm": [],
            "iv_dirty": False, "busy": 0, "names": {}, "npos": {},
            "late": False, "lo": start, "hi": start + dur}


def _report(tool, kind, src, tracks, top, finite):
    """The bottleneck report: one timeline row per track, the track's top
    names as attribution, busy share as headroom on device tracks — the
    identical rows `xray._spans_record` assembles (`label` keys, factor
    and headroom_pct on headroom, `waterfall` alongside `timeline`)."""
    out = {"tool": tool, "kind": kind, "attribution": [], "headroom": [],
           "flags": [], "meta": {}, "timeline": []}
    if not tracks:
        out["flags"].append("the trace holds no timed spans")
        return out
    if rows := _waterfall_rows(src, tracks, top, finite):
        out["waterfall"] = rows
    for track, t in tracks.items():
        durs = sorted(t["durs"])
        busy, wall, total = t["busy"], t["hi"] - t["lo"], t["total"]
        pct = 100.0 * busy / wall if wall and finite(busy) and finite(wall) else None
        med = _quantile(durs, 0.5) if durs else None
        p99 = _quantile(durs, 0.99) if durs else None
        out["timeline"].append({
            "track": track, "label": None, "spans": len(durs),
            "busy_ms": round(busy / 1e6, 6) if finite(busy) else None,
            "wall_ms": round(wall / 1e6, 6) if wall and finite(wall) else None,
            "busy_pct": round(pct, 1) if finite(pct) else None,
            "median_us": round(med / 1e3, 2) if finite(med) else None,
            "p99_us": round(p99 / 1e3, 2) if finite(p99) else None,
            "prov": "measured", "src": src})
        comp = _component(track)
        for name, e in sorted(
                t["names"].items(), key=lambda kv: -kv[1][0])[:top]:
            ns, count = e[0], e[1]
            if ns and finite(ns):
                row = {"component": comp, "label": name,
                       "value": round(ns / 1e6, 6), "unit": "ms",
                       "prov": "measured", "src": src}
                share = round(ns / total, 4) if finite(total) else None
                if share is not None:
                    row["share"] = share
                row["note"] = f"{count} spans, avg {ns / count / 1e3:.1f} us"
                out["attribution"].append(row)
        if comp in ("gpu", "ane") and wall and busy and finite(wall) and finite(busy):
            value = round(100.0 * busy / wall, 1)
            out["headroom"].append({
                "label": f"{track} busy in the trace window",
                "value": value, "ceiling": 100.0,
                "headroom_pct": round(100.0 * (100.0 - value) / 100.0, 1),
                "factor": round(100.0 / value, 3) if value else None,
                "unit": "%", "prov": "modeled", "src": src,
                "note": "time covered by spans / first start to last end"})
    return out


def _waterfall_rows(src, tracks, top, finite):
    """When each track's top names ran: the covered fraction of every bin of
    the receipt's one shared window. `covered` comes from each name's merged
    list (or a sorted re-merge when the list went dirty)."""
    if not tracks:
        return []
    lo, hi = min(t["lo"] for t in tracks.values()), max(t["hi"] for t in tracks.values())
    step, rows = (hi - lo) / WATERFALL_BINS if finite(hi - lo) else 0, []
    for track, t in tracks.items():
        kernels = []
        for name, e in sorted(
                t["names"].items(), key=lambda kv: -kv[1][0])[:top]:
            ns, count = e[0], e[1]
            if ns <= 0:
                continue
            covered = e[2]
            if covered is None:
                covered = e[2] = _merged(e[3])
            if not covered:
                continue
            bins = [0.0] * WATERFALL_BINS
            busy_c = 0
            for start, end in covered:
                busy_c += end - start
                a = (start - lo) / step if step and finite(start - lo) else 0
                b = (end - lo) / step if step and finite(end - lo) else 0
                for i in range(int(a), min(WATERFALL_BINS, math.ceil(b))):
                    bins[i] += min(b, i + 1) - max(a, i)
            kernels.append({
                "track": track, "name": name,
                "start_ms": round((covered[0][0] - lo) / 1e6, 6)
                if finite(covered[0][0] - lo) else None,
                "window_ms": round((hi - lo) / 1e6, 6) if finite(hi - lo) else None,
                "busy_ms": round(busy_c / 1e6, 6) if finite(busy_c) else None,
                "spans": count,
                "bins": [round(min(1.0, b), 3) for b in bins],
                "prov": "measured", "src": src})
        rows += sorted(kernels, key=lambda r: r["start_ms"])
    return rows


class NaiveBottleneck:
    """The multi-pass shape `xray._spans_record` runs today: collect coverage,
    split passes, accumulate tracks — every field re-checked by the
    isinstance-heavy _finite, every interval list re-sorted at finish."""

    def __init__(self, tool="metal-xray", kind="timeline", src="bench", top=_TOP):
        self.tool, self.kind, self.src, self.top = tool, kind, src, top
        self._spans = []
        self._tracks = None

    def feed(self, track, name, start, dur):
        self._spans.append((track, name, start, dur))

    def feed_many(self, spans):
        self._spans.extend(spans)

    def _split_passes(self):
        ran = {}
        for track, name, start, dur in self._spans:
            if name != "gpu.pass" and _finite(dur) and dur > 0 and not _gpu_waits(name):
                ran.setdefault(track, []).append((start, start + dur))
        ran = {t: _merged(iv) for t, iv in ran.items()}
        out = []
        for track, name, start, dur in self._spans:
            free = _outside(start, start + dur, ran.get(track, [])) \
                if name == "gpu.pass" and _finite(start) and _finite(dur) and dur > 0 else None
            if free is None or free == [(start, start + dur)]:
                out.append((track, name, start, dur))
            else:
                out.extend((track, "gpu.pass outside dispatches", a, b - a) for a, b in free)
        return out

    def finish(self):
        spans = self._split_passes()
        self._spans = spans  # kept for the on-demand waterfall pass
        tracks = {}
        for track, name, start, dur in spans:
            if not _finite(start):
                continue
            dur = max(dur, 0) if _finite(dur) else 0
            t = tracks.setdefault(track, _new_track(start, dur))
            t["durs"].append(dur)
            if dur > 0 and not _gpu_waits(name):
                t["iv"].append((start, start + dur))
            e = t["names"].setdefault(name, [0, 0, None, []])
            e[0] += dur
            e[1] += 1
            if dur > 0:
                e[3].append((start, start + dur))
            t["lo"], t["hi"] = min(t["lo"], start), max(t["hi"], start + dur)
        for t in tracks.values():
            # the baseline re-sorts and re-merges every interval list
            t["ivm"] = _merged(t["iv"])
            t["busy"] = sum(b - a for a, b in t["ivm"])
            t["total"] = sum(t["durs"])
        self._tracks = tracks
        return _report(self.tool, self.kind, self.src, tracks, self.top, _finite)

    def waterfall(self):
        """On demand: the intervals were gathered during the finish pass —
        only the merge and the 40-bin coverage fraction run here."""
        if self._tracks is None:
            self.finish()
        return _waterfall_rows(self.src, self._tracks, self.top, _finite)


class StreamingBottleneck:
    """Single pass: every span feeds all accumulators on one visit; pass
    records defer to finish; name checks are memoized; interval unions grow
    online and skip the sort+merge while arrivals stay nondecreasing."""

    def __init__(self, tool="metal-xray", kind="timeline", src="bench", top=_TOP):
        self.tool, self.kind, self.src, self.top = tool, kind, src, top
        self._tracks = {}
        self._passes = []     # (track, start, dur) deferred gpu.pass records
        self._covx = {}       # track -> non-finite-start coverage spans (rare)
        self._waits = {}      # name -> bool memoized wait classification
        self._tpos = {}       # track -> index of its first emitted row
        self._pos = 0         # input-span counter = emission index source
        self._skipped = 0
        self._finished = False

    def feed(self, track, name, start, dur):
        self.feed_many(((track, name, start, dur),))

    def feed_many(self, spans):
        """The hot path: the whole accumulate loop inlined once so the stream
        pays zero method calls and zero attribute lookups per span."""
        tracks = self._tracks
        covx = self._covx
        passes = self._passes
        waits = self._waits
        tpos = self._tpos
        gpu_waits = _gpu_waits
        skipped = 0
        pos = self._pos
        for track, name, start, dur in spans:
            i = pos
            pos += 1
            dt = type(dur)
            dur_ok = dt is int or (dt is float and dur == dur
                                   and dur != _INF and dur != -_INF)
            st = type(start)
            start_ok = st is int or (st is float and start == start
                                     and start != _INF and start != -_INF)
            # pass-split coverage for finite-start spans is the busy union
            # itself (already merged online); only a non-finite start needs a
            # side record — the baseline folds it into coverage too
            if not start_ok:
                if name != "gpu.pass" and dur_ok and dur > 0:
                    w = waits.get(name)
                    if w is None:
                        w = waits[name] = gpu_waits(name)
                    if not w:
                        covx.setdefault(track, []).append((start, start + dur))
                skipped += 1
                continue
            if name == "gpu.pass" and dur_ok and dur > 0:
                # A pass emits only if _outside() leaves free time; the
                # track's first-emission index is recorded at settle.
                passes.append((track, start, dur, i))
                continue
            t = tracks.get(track)
            if t is None:
                t = tracks[track] = _new_track(start, 0)
            if track not in tpos:
                tpos[track] = i
            if not dur_ok:
                dur = 0
            elif dur < 0:
                dur = 0
            end = start + dur
            t["durs"].append(dur)
            t["di"].append(i)
            t["total"] += dur
            e = t["names"].get(name)
            if e is None:
                e = t["names"][name] = [0, 0, None, []]
                t["npos"][name] = i
            e[0] += dur
            e[1] += 1
            if dur > 0:
                w = waits.get(name)
                if w is None:
                    w = waits[name] = gpu_waits(name)
                if not w:
                    # online union: ordered arrivals merge in O(1)
                    ivm = t["ivm"]
                    if t["iv_dirty"]:
                        t["iv"].append((start, end))
                    elif not ivm:
                        ivm.append([start, end])
                        t["busy"] += dur
                    elif start < ivm[-1][0]:
                        t["iv_dirty"] = True
                        t["iv"] = [tuple(x) for x in ivm] + t["iv"]
                        t["iv"].append((start, end))
                    elif start <= ivm[-1][1]:
                        if end > ivm[-1][1]:
                            t["busy"] += end - ivm[-1][1]
                            ivm[-1][1] = end
                    else:
                        ivm.append([start, end])
                        t["busy"] += dur
                e[3].append((start, end))  # raw coverage for the lazy waterfall
            if start < t["lo"]:
                t["lo"] = start
            if end > t["hi"]:
                t["hi"] = end
        self._skipped += skipped
        self._pos = pos

    def _absorb(self, track, name, start, dur, pos):
        """Settle-time absorb of a deferred pass record: `pos` is the pass's
        input index, the position its rows held in the baseline's split list."""
        t = self._tracks.get(track)
        if t is None:
            t = self._tracks[track] = _new_track(start, 0)
        t["late"] = True
        prev = self._tpos.get(track)
        if prev is None or pos < prev:
            self._tpos[track] = pos
        dt = type(dur)
        if dt is not int and (dt is not float or dur != dur
                              or dur == _INF or dur == -_INF):
            dur = 0
        elif dur < 0:
            dur = 0
        end = start + dur
        t["durs"].append(dur)
        t["di"].append(pos)
        t["total"] += dur
        if dur > 0:
            waits = self._waits.get(name)
            if waits is None:
                waits = self._waits[name] = _gpu_waits(name)
            if not waits:
                # online union: ordered arrivals merge in O(1)
                ivm = t["ivm"]
                if t["iv_dirty"]:
                    t["iv"].append((start, end))
                elif not ivm:
                    ivm.append([start, end])
                    t["busy"] += dur
                elif start < ivm[-1][0]:
                    t["iv_dirty"] = True
                    t["iv"] = [tuple(x) for x in ivm] + t["iv"]
                    t["iv"].append((start, end))
                elif start <= ivm[-1][1]:
                    if end > ivm[-1][1]:
                        t["busy"] += end - ivm[-1][1]
                        ivm[-1][1] = end
                else:
                    ivm.append([start, end])
                    t["busy"] += dur
            e = t["names"].get(name)
            if e is None:
                e = t["names"][name] = [0, 0, None, []]
            prev = t["npos"].get(name)
            if prev is None or pos < prev:
                t["npos"][name] = pos
            e[0] += dur
            e[1] += 1
            e[3].append((start, end))  # raw coverage for the lazy waterfall
        else:
            e = t["names"].get(name)
            if e is None:
                e = t["names"][name] = [0, 0, None, []]
            prev = t["npos"].get(name)
            if prev is None or pos < prev:
                t["npos"][name] = pos
            e[0] += dur
            e[1] += 1
        if start < t["lo"]:
            t["lo"] = start
        if end > t["hi"]:
            t["hi"] = end

    def _settle(self):
        tracks = self._tracks
        for t in tracks.values():
            if t["iv_dirty"]:
                t["ivm"] = _merged(t["iv"])
                t["busy"] = sum(b - a for a, b in t["ivm"])
                t["iv"] = []
                t["iv_dirty"] = False
        if self._passes:
            covered = {}
            for track, start, dur, pos in self._passes:
                iv = covered.get(track)
                if iv is None:
                    # dirty unions were already merged in the loop above —
                    # coverage is the online union, plus rare non-finite
                    # starts the baseline folds in too
                    t = tracks.get(track)
                    base = t["ivm"] if t is not None else []
                    extras = self._covx.get(track)
                    # Settling passes extends the live union, including its
                    # inner endpoints. Split every pass against dispatches only.
                    iv = (_merged([tuple(x) for x in base] + list(extras))
                          if extras else [pair.copy() for pair in base])
                    covered[track] = iv
                free = _outside(start, start + dur, iv)
                pieces = free if free != [(start, start + dur)] else None
                if pieces is None:
                    # fully uncovered pass: absorbed whole under its own name
                    self._absorb(track, "gpu.pass", start, dur, pos)
                    continue
                tp = self._tpos
                prev = tp.get(track)
                if prev is None or pos < prev:
                    tp[track] = pos
                for a, b in pieces:
                    # known-finite, positive, in-order: absorb inline
                    t = tracks.get(track)
                    if t is None:
                        t = tracks[track] = _new_track(a, 0)
                    t["late"] = True
                    d = b - a
                    t["durs"].append(d)
                    t["di"].append(pos)
                    t["total"] += d
                    e = t["names"].get("gpu.pass outside dispatches")
                    if e is None:
                        e = t["names"]["gpu.pass outside dispatches"] = \
                            [0, 0, None, []]
                    prev = t["npos"].get("gpu.pass outside dispatches")
                    if prev is None or pos < prev:
                        t["npos"]["gpu.pass outside dispatches"] = pos
                    e[0] += d
                    e[1] += 1
                    e[3].append((a, b))
                    ivm = t["ivm"]
                    if t["iv_dirty"]:
                        t["iv"].append((a, b))
                    elif not ivm:
                        ivm.append([a, b])
                        t["busy"] += d
                    elif a < ivm[-1][0]:
                        t["iv_dirty"] = True
                        t["iv"] = [tuple(x) for x in ivm] + t["iv"]
                        t["iv"].append((a, b))
                    elif a <= ivm[-1][1]:
                        if b > ivm[-1][1]:
                            t["busy"] += b - ivm[-1][1]
                            ivm[-1][1] = b
                    else:
                        ivm.append([a, b])
                        t["busy"] += d
                    if a < t["lo"]:
                        t["lo"] = a
                    if b > t["hi"]:
                        t["hi"] = b
            self._passes = []
            self._covx = {}
            # pass pieces absorbed out of order may have dirtied a union
            for t in tracks.values():
                if t["iv_dirty"]:
                    t["ivm"] = _merged(t["iv"])
                    t["busy"] = sum(b - a for a, b in t["ivm"])
                    t["iv"] = []
                    t["iv_dirty"] = False
            # settle absorbs appended rows after the feed order; put each
            # late track's durs and name dict back in emission order — the
            # baseline's names insertion order is first-appearance, and
            # total is sum(durs) in that order
            for t in tracks.values():
                if not t["late"]:
                    continue
                order = sorted(range(len(t["durs"])), key=t["di"].__getitem__)
                t["durs"] = [t["durs"][k] for k in order]
                t["di"] = []
                t["total"] = sum(t["durs"])
                t["names"] = {n: t["names"][n] for n in sorted(
                    t["names"], key=t["npos"].__getitem__)}
        # rebuild the dict in the baseline's first-emission order —
        # deferred passes and settle-time absorbs leave it in absorb order
        self._tracks = {tr: self._tracks[tr] for tr, _i in sorted(
            self._tpos.items(), key=lambda kv: kv[1]) if tr in self._tracks}
        self._finished = True

    def finish(self):
        if not self._finished:
            self._settle()
        return _report(self.tool, self.kind, self.src, self._tracks,
                       self.top, _finite_fast)

    def waterfall(self):
        """On demand: the intervals were collected during the single pass —
        only the merge and the 40-bin coverage fraction run here."""
        if not self._finished:
            self._settle()
        return _waterfall_rows(self.src, self._tracks, self.top, _finite_fast)
