"""Workbook #343: the zero-GPU pre-train dataset QC gate.

Before a pre-train/admission decision is priced from a rollout dataset,
four static checks run over its rows (no GPU, no model calls — the gate
reads the dataset the way bench_gates reads a receipt):

1. advertised failures — a row with passed=False and adv>0 reports a
   failure while carrying a positive advertisement count. A dataset that
   advertises on failures is not evidence, it is a leak; the default
   budget is zero such rows.
2. missing dependencies — a row that declares deps must have every one
   resolve to a task_id in the same dataset. The fraction of
   dependency-carrying rows with at least one dangling dep is capped.
   Rows without a deps field are optional and never flag by themselves.
3. unexecuted disclaimers — rows that declare they were not executed
   (executed false, or a non-empty disclaimer) count toward a capped
   rate: a pre-train set that is mostly disclaimed rollouts is not a
   measurement.
4. thinking accounting — visible vs billed thinking tokens. Billed must
   cover visible, so the per-row ratio must lie in [0, 1]: above 1 is
   accounting drift, 0 billed with visible thinking is unmeasured spend,
   and a 0 ratio (visible 0, billed positive) records billed thinking
   without visible output rather than drift.
   Rows missing either field stay unknown (the context_integrity_gate
   rule) and never flag by themselves.

The gate fails closed on an empty dataset: no rows is no QC, the same
rule degeneration_gate applies to a receipt with no long-enough output.

Numbers follow the house pattern: bools are not numbers, non-finite
values are unknowns, and a field that is present but nonsense flags as
malformed rather than passing silently.
"""

import math


def _finite(v):
    """The #418 _measurement shape: numbers only, bools excluded, NaN/inf out."""
    try:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    except OverflowError:
        # a JSON integer too large for a float is nonsense, not a crash
        return False


def _row_id(row, i):
    rid = row.get("task_id")
    return rid if isinstance(rid, str) and rid else f"row {i}"


def gate(rows, *, max_advertised_failures=0, max_missing_dep_frac=0.02,
         max_unexecuted_rate=0.05, max_thinking_ratio=1.0):
    """(ok, reasons, stats) over a pre-train dataset's rows.

    rows is any iterable of dicts (a JSONL dataset parsed per line). The
    thresholds are keyword-only so a caller cannot pass them positionally
    past each other; every stats value is a plain number so the report is
    JSON-serializable, like the gate report schema.
    """
    rows = list(rows)
    reasons: list[str] = []
    n = len(rows)
    if not rows:
        return False, ["the dataset holds no rows — no QC ran, so no pass"], {
            "rows": 0, "advertised_failures": 0, "dep_rows": 0,
            "dangling_dep_rows": 0, "missing_dep_frac": None,
            "unexecuted_rows": 0, "unexecuted_rate": None,
            "thinking_rows": 0, "max_thinking_ratio": None,
            "zero_billed_rows": 0, "malformed_rows": 0}

    ids = {r["task_id"] for r in rows if isinstance(r, dict) and isinstance(r.get("task_id"), str)}
    adv_fail, dep_rows, dangling, unexec, think_rows, zero_billed, malformed = [], 0, 0, 0, 0, 0, 0.0
    max_ratio_seen = None
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            malformed += 1
            reasons.append(f"row {i}: not an object")
            continue
        rid = _row_id(row, i)
        tid = row.get("task_id")
        if tid is not None and not isinstance(tid, str):
            malformed += 1
            reasons.append(f"row {i}: task_id must be a string when present, got {tid!r}")
        # 1. advertised failures
        passed = row.get("passed")
        if passed is not None and not isinstance(passed, bool):
            malformed += 1
            reasons.append(f"{rid}: passed must be true or false when present, got {passed!r}")
        elif passed is False:
            adv = row.get("adv")
            if adv is not None and not _finite(adv):
                malformed += 1
                reasons.append(f"{rid}: adv must be a finite number when present, got {adv!r}")
            elif _finite(adv) and adv > 0:
                adv_fail.append(rid)
        # 2. dangling dependencies (only rows that declare deps are judged)
        deps = row.get("deps")
        if deps is not None:
            if not isinstance(deps, list) or any(not isinstance(d, str) for d in deps):
                malformed += 1
                reasons.append(f"{rid}: deps must be a list of task_id strings")
            else:
                dep_rows += 1
                if any(d not in ids for d in deps):
                    dangling += 1
        # 3. unexecuted disclaimers
        executed = row.get("executed")
        if executed is not None and not isinstance(executed, bool):
            malformed += 1
            reasons.append(f"{rid}: executed must be true or false when present, got {executed!r}")
        disclaimer = row.get("disclaimer")
        if disclaimer is not None and not isinstance(disclaimer, str):
            malformed += 1
            reasons.append(f"{rid}: disclaimer must be text when present, got {type(disclaimer).__name__}")
        if executed is False or (isinstance(disclaimer, str) and disclaimer.strip()):
            unexec += 1
        # 4. thinking accounting. Present beats unknown: a field that is
        # present but nonsense is malformed (never a silent skip); a pair
        # with one side absent stays unknown, like every optional field.
        vis, billed = row.get("thinking_visible"), row.get("thinking_billed")
        if vis is None and billed is None:
            pass
        elif (vis is not None and not _finite(vis)) or (billed is not None and not _finite(billed)):
            malformed += 1
            reasons.append(f"{rid}: thinking counts must be finite numbers when present")
        elif (vis is not None and vis < 0) or (billed is not None and billed < 0):
            malformed += 1
            reasons.append(f"{rid}: thinking counts must be >= 0")
        elif vis is None or billed is None:
            pass
        else:
            think_rows += 1
            if billed == 0:
                if vis > 0:
                    zero_billed += 1
                    reasons.append(f"{rid}: {vis:g} visible thinking tokens on 0 billed — unmeasured spend")
            else:
                ratio = vis / billed
                if ratio > max_thinking_ratio:
                    reasons.append(f"{rid}: visible/billed thinking ratio {ratio:.3g} > {max_thinking_ratio:g}")
                if max_ratio_seen is None or ratio > max_ratio_seen:
                    max_ratio_seen = ratio

    missing_dep_frac = (dangling / dep_rows) if dep_rows else None
    unexec_rate = (unexec / n) if n else None
    if len(adv_fail) > max_advertised_failures:
        shown = ", ".join(adv_fail[:5]) + ("…" if len(adv_fail) > 5 else "")
        reasons.append(f"{len(adv_fail)} advertised failures (budget {max_advertised_failures}): {shown}")
    if missing_dep_frac is not None and missing_dep_frac > max_missing_dep_frac:
        reasons.append(f"missing-dep fraction {missing_dep_frac:.3g} > {max_missing_dep_frac:g} "
                       f"({dangling} of {dep_rows} dependency-carrying rows)")
    if unexec_rate is not None and unexec_rate > max_unexecuted_rate:
        reasons.append(f"unexecuted-disclaimer rate {unexec_rate:.3g} > {max_unexecuted_rate:g} "
                       f"({unexec} of {n} rows)")
    stats = {"rows": n, "advertised_failures": len(adv_fail), "dep_rows": dep_rows,
             "dangling_dep_rows": dangling, "missing_dep_frac": missing_dep_frac,
             "unexecuted_rows": unexec, "unexecuted_rate": unexec_rate,
             "thinking_rows": think_rows, "max_thinking_ratio": max_ratio_seen,
             "zero_billed_rows": zero_billed, "malformed_rows": int(malformed)}
    ok = (len(adv_fail) <= max_advertised_failures
          and (missing_dep_frac is None or missing_dep_frac <= max_missing_dep_frac)
          and (unexec_rate is None or unexec_rate <= max_unexecuted_rate)
          and malformed == 0
          and not any("thinking tokens on 0 billed" in r or "ratio" in r for r in reasons))
    return ok, reasons, stats
