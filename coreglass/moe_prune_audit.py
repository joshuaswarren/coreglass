"""moe-prune-audit: three checks for the evaluation of a pruned-MoE model (Workbook #391).

A pruned MoE (a carved cartridge on a shared backbone) is usually reported by its home-domain
score alone. The Cale "library of circuits" audit (dossier #225, WB #391) measured what that
hides: the ``6b_regex_sql`` cartridge scores ``17/24`` on SQL but ``0/24`` Math, ``0/16`` Rust
and ``0/16`` Socratic; prompts outside the home domain fall into pruned experts and the
untouched backbone traps ``<think>`` in ``83%`` infinite loops; and the Micro-Jev headline
accuracy is calibrated - raw ``71.7%`` becomes ``93.3%`` only with the 20-donor mean logit
offset applied. This audit reads the per-domain evaluation counts of a pruned-MoE model and
runs the three checks, all fail-closed (a bad input is a named refusal, never a guessed
verdict; a check whose data is missing is a named finding, never a silent pass):

1. **OOD ``<think>`` loop rate.** Each cell records how many prompts ended in an unclosed
   ``<think>`` loop. A cell whose loop rate is above ``--loop-max`` is a finding; the home
   domain is the reference, so the finding names out-of-domain (routed into pruned experts)
   versus in-domain. An arm that records no loop counts anywhere is one finding; an arm that
   records them only somewhere is a finding per bare cell.
2. **Off-diagonal domain drop.** Every arm names its ``home`` domain. A cell that drops more
   than ``--drop-min`` points below the arm's home score is a finding; a non-home cell at or below
   its stated guessing baseline is also named, because a score that chance already gives
   cannot argue competence. A domain left unscored, or the home domain itself missing, is a
   finding: a gap can hide the collapse.
3. **Raw-vs-calibrated logit offset.** A cell may carry a second graded run with the
   calibration bias vector applied (``solved_cal``). A gain of more than ``--cal-gap`` points is
   a finding: the headline depends on shipping that vector. Calibrated cells without a
   ``calibration`` block are unattributed; a declared calibration without any calibrated run
   is unmeasured.

Scores are worked out on the counts as they are written, in exact fractions, like hard-strata.
"""

import json
from fractions import Fraction
from pathlib import Path

from .repeatability import _number

SCHEMA = "coreglass/moe-prune-audit/v1"
LOOP_MAX = 0.5  # share of prompts that may end in an unclosed <think> loop
DROP_MIN = 50.0  # points an off-diagonal cell may fall below the home score
CAL_GAP = 20.0  # points of raw -> calibrated gain that makes a headline calibration-dependent
EXPECTED = ('expected {"model": NAME, "domains": [NAME, ...], "arms": [ARM, ...], '
            '"calibration": {"donor_prompts": N, "method": NAME, "shipped": BOOL} (optional)} '
            'with ARM = {"arm": NAME, "home": NAME or null, "cells": [CELL, ...]} and '
            'CELL = {"domain": NAME, "prompts": N, "solved": N, "solved_cal": N (optional), '
            '"think_loop": N (optional), "chance": PERCENT (optional)}')


def _name(value, where):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: expected a name, got {value!r}")
    return value


def _count(value, where):
    """A whole number of prompts: 0 or more, no bools, no fractions."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where}: expected a whole number, got {value!r}")
    if value < 0:
        raise ValueError(f"{where}: must be >= 0, got {value}")
    return value


def _percent(value, where):
    number = _number(value, where)
    if not 0 <= number <= 100:
        raise ValueError(f"{where}: must be a percentage from 0 to 100, got {value!r}")
    return number


def _exact(number):
    """The number as it is written: repr is the shortest decimal that reads back as this float."""
    return Fraction(repr(float(number)))


def _score(solved, prompts):
    return Fraction(100 * solved, prompts)


def _cell(doc, where, domains):
    if not isinstance(doc, dict):
        raise ValueError(f"{where}: {EXPECTED}")
    domain = _name(doc.get("domain"), f"{where} domain")
    if domain not in domains:
        raise ValueError(f"{where}: domain {domain!r} is not in \"domains\"")
    prompts = _count(doc.get("prompts"), f"{where} prompts")
    if prompts < 1:
        raise ValueError(f"{where} prompts: expected a whole number of 1 or more, got {prompts}")
    solved = _count(doc.get("solved"), f"{where} solved")
    if solved > prompts:
        raise ValueError(f"{where} solved: {solved} of {prompts} prompts is more than there are prompts")
    row = {"domain": domain, "prompts": prompts, "solved": solved}
    for key in ("solved_cal", "think_loop"):
        if doc.get(key) is not None:
            count = _count(doc[key], f"{where} {key}")
            if count > prompts:
                raise ValueError(f"{where} {key}: {count} of {prompts} prompts is more than there are prompts")
            row[key] = count
    if doc.get("chance") is not None:
        row["chance"] = _percent(doc["chance"], f"{where} chance")
    return row


def _arm(doc, where, domains):
    if not isinstance(doc, dict):
        raise ValueError(f"{where}: {EXPECTED}")
    name = _name(doc.get("arm"), f"{where} arm")
    cells = doc.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ValueError(f"{where} {name}: \"cells\" must be a non-empty list")
    home = doc.get("home")
    if home is not None:
        home = _name(home, f"{where} {name} home")
        if home not in domains:
            raise ValueError(f"{where} {name}: home domain {home!r} is not in \"domains\"")
    seen, rows = set(), []
    for i, cell in enumerate(cells):
        row = _cell(cell, f"{where} {name} cells[{i}]", domains)
        if row["domain"] in seen:
            raise ValueError(f"{where} {name}: domain {row['domain']!r} is listed twice")
        seen.add(row["domain"])
        rows.append(row)
    return {"arm": name, "home": home, "cells": rows}


def _calibration(doc, where):
    if not isinstance(doc, dict):
        raise ValueError(f"{where}: expected {{\"donor_prompts\": N, \"method\": NAME, \"shipped\": BOOL}}")
    donor = _count(doc.get("donor_prompts"), f"{where} donor_prompts")
    if donor < 1:
        raise ValueError(f"{where} donor_prompts: expected a whole number of 1 or more, got {donor}")
    method = _name(doc.get("method"), f"{where} method")
    shipped = doc.get("shipped")
    if not isinstance(shipped, bool):
        raise ValueError(f"{where} shipped: expected a boolean, got {shipped!r}")
    return {"donor_prompts": donor, "method": method, "shipped": shipped}


def _parse(doc):
    if not isinstance(doc, dict):
        raise ValueError(EXPECTED)
    model = _name(doc.get("model"), "model")
    domains = doc.get("domains")
    if not isinstance(domains, list) or len(domains) < 2:
        raise ValueError("\"domains\" must list two or more: one domain has no off-diagonal to drop from")
    domains = [_name(domain, f"domains[{i}]") for i, domain in enumerate(domains)]
    if len(set(domains)) != len(domains):
        raise ValueError("\"domains\" names a domain twice")
    arms = doc.get("arms")
    if not isinstance(arms, list) or not arms:
        raise ValueError(EXPECTED)
    arms = [_arm(arm, f"arms[{i}]", domains) for i, arm in enumerate(arms)]
    if len({arm["arm"] for arm in arms}) != len(arms):
        raise ValueError("\"arms\" names an arm twice")
    if not any(arm["home"] for arm in arms):
        raise ValueError("no arm names a home domain: the off-diagonal check has no diagonal to drop from")
    calibration = None if doc.get("calibration") is None else _calibration(doc["calibration"], "calibration")
    return model, domains, arms, calibration


def analyze(doc, loop_max=None, drop_min=None, cal_gap=None, prov="measured"):
    """`coreglass/moe-prune-audit/v1`: the OOD loop-rate, off-diagonal drop and calibration checks."""
    loop_max = _number(LOOP_MAX if loop_max is None else loop_max, "loop-max")
    if not 0 < loop_max <= 1:
        raise ValueError("loop-max: must be a share more than 0 and at most 1")
    drop_min = _number(DROP_MIN if drop_min is None else drop_min, "drop-min")
    cal_gap = _number(CAL_GAP if cal_gap is None else cal_gap, "cal-gap")
    if drop_min < 0 or cal_gap < 0:
        raise ValueError("drop-min and cal-gap: must be 0 or more")
    loop_max, drop_min, cal_gap = _exact(loop_max), _exact(drop_min), _exact(cal_gap)
    model, domains, arms, calibration = _parse(doc)
    rows, findings = [], []
    homes = {arm["arm"]: arm["home"] for arm in arms}

    def finding(kind, arm, domain, detail):
        findings.append({"kind": kind, "arm": arm, "domain": domain, "detail": detail})

    calibrated = [(arm["arm"], cell) for arm in arms for cell in arm["cells"] if cell.get("solved_cal") is not None]
    if calibrated and calibration is None:
        finding("cal-unattributed", calibrated[0][0], None,
                f"{calibrated[0][0]} carries calibrated scores, and no \"calibration\" block says which "
                "donor logit offset produced them: a gain with no attributed vector cannot be audited")
    if calibration is not None and not calibrated:
        finding("cal-unmeasured", arms[0]["arm"], None,
                f"calibration declares {calibration['donor_prompts']} donor prompts "
                f"({calibration['method']}), and no cell carries a calibrated run: the offset's "
                "benefit is unmeasured, not absent")

    for arm in arms:
        counted = [cell for cell in arm["cells"] if cell.get("think_loop") is not None]

        # Check 3: raw-vs-calibrated logit offset. Cells without a calibrated run while the
        # receipt declares one are unmeasured, like a benchmark left out in hard-strata.
        if calibrated and calibration is not None:
            for cell in arm["cells"]:
                if cell.get("solved_cal") is None:
                    finding("cal-unmeasured", arm["arm"], cell["domain"],
                            f"{arm['arm']} on {cell['domain']} has no calibrated run, while other "
                            "domains do: the headline may hold only where the offset was measured")

        for cell in arm["cells"]:
            row = {"arm": arm["arm"], "domain": cell["domain"], "home": cell["domain"] == arm["home"],
                   "prompts": cell["prompts"], "solved": cell["solved"],
                   "score": float(_score(cell["solved"], cell["prompts"])),
                   "chance": cell.get("chance")}
            if cell.get("solved_cal") is not None:
                cal = _score(cell["solved_cal"], cell["prompts"])
                raw = _score(cell["solved"], cell["prompts"])
                row["solved_cal"] = cell["solved_cal"]
                row["score_cal"] = float(cal)
                row["cal_gain"] = float(cal - raw)
                # Check 3: raw-vs-calibrated logit offset.
                if cal - raw > cal_gap:
                    finding("calibration-dependent", arm["arm"], cell["domain"],
                            f"{arm['arm']} gains {float(cal - raw):.1f} points on {cell['domain']} from the "
                            f"calibration vector alone ({float(raw):.1f}% raw -> {float(cal):.1f}% calibrated, "
                            f"{cell['solved']} -> {cell['solved_cal']} of {cell['prompts']})"
                            + ("; the bias vector is not shipped, and the headline does not survive without it"
                               if calibration is not None and not calibration["shipped"] else
                               "; any deployment must ship the donor logit offset for the headline to hold"))
            if cell.get("think_loop") is not None:
                row["think_loop"] = cell["think_loop"]
                row["loop_rate"] = float(Fraction(100 * cell["think_loop"], cell["prompts"]))
            rows.append(row)

        # Check 1: OOD <think> loop rate. The home cell is the in-domain reference.
        if not counted:
            finding("think-unmeasured", arm["arm"], None,
                    f"{arm['arm']} records no <think> loop counts: the OOD loop-rate check is "
                    "unmeasured, and the 83% backbone loops of the Cale audit stay invisible")
        else:
            for cell in arm["cells"]:
                if cell.get("think_loop") is None:
                    finding("think-unmeasured", arm["arm"], cell["domain"],
                            f"{arm['arm']} on {cell['domain']} records no <think> loop count, while "
                            f"{counted[0]['domain']} does: an uncounted domain can hide the loops")
            for cell in counted:
                rate = Fraction(cell["think_loop"], cell["prompts"])
                if rate > loop_max:
                    scope = "in-domain" if cell["domain"] == arm["home"] else "out-of-domain"
                    finding("ood-think-loop", arm["arm"], cell["domain"],
                            f"{arm['arm']} loops in <think> on {100 * float(rate):.1f}% of {cell['domain']} "
                            f"prompts ({cell['think_loop']} of {cell['prompts']}, above the "
                            f"{100 * float(loop_max):g}% loop max, {scope})")

        # Check 2: off-diagonal domain drop. Reference arms (home null) have no diagonal.
        if arm["home"] is None:
            continue
        home_cell = next((cell for cell in arm["cells"] if cell["domain"] == arm["home"]), None)
        if home_cell is None:
            finding("no-diagonal", arm["arm"], None,
                    f"{arm['arm']} names home domain {arm['home']!r} and has no cell for it: the "
                    "off-diagonal drop has no diagonal to fall from")
        else:
            home_score = _score(home_cell["solved"], home_cell["prompts"])
            for cell in arm["cells"]:
                if cell is home_cell:
                    continue
                score = _score(cell["solved"], cell["prompts"])
                if home_score - score > drop_min:
                    finding("off-diagonal-drop", arm["arm"], cell["domain"],
                            f"{arm['arm']} drops {float(home_score - score):.1f} points off the diagonal "
                            f"({arm['home']} {float(home_score):.1f}% -> {cell['domain']} {float(score):.1f}%, "
                            f"{cell['solved']} of {cell['prompts']})")
                chance = cell.get("chance")
                if chance is not None and score <= _exact(chance) < home_score:
                    finding("at-chance", arm["arm"], cell["domain"],
                            f"{arm['arm']} scores {float(score):.1f}% on off-diagonal {cell['domain']}, no "
                            f"better than guessing ({chance:g}%)")
        missing = [domain for domain in domains if domain not in {cell["domain"] for cell in arm["cells"]}]
        for domain in missing:
            if domain != arm["home"]:
                finding("not-scored", arm["arm"], domain,
                        f"{arm['arm']} has no cell for {domain}: a domain that is left out can hide the collapse")
    return {"schema": SCHEMA, "prov": prov, "model": model, "loop_max": float(loop_max),
            "drop_min": float(drop_min), "cal_gap": float(cal_gap), "calibration": calibration,
            "domains": domains, "arms": [arm["arm"] for arm in arms], "homes": homes, "rows": rows,
            "findings": findings, "ok": not findings}


def inspect(path, loop_max=None, drop_min=None, cal_gap=None):
    return analyze(json.loads(Path(path).read_text(encoding="utf-8")),
                   loop_max=loop_max, drop_min=drop_min, cal_gap=cal_gap)


def describe(report):
    lines = [f"pruned-MoE audit of {report['model']}; OOD loop max {100 * report['loop_max']:g}%, "
             f"drop min {report['drop_min']:g} points, calibration gap {report['cal_gap']:g} points"]
    if report["calibration"]:
        c = report["calibration"]
        lines.append(f"calibration: {c['donor_prompts']} donor prompts, {c['method']}, "
                     + ("bias vector shipped" if c["shipped"] else "BIAS VECTOR NOT SHIPPED"))
    for row in report["rows"]:
        cells = [f"{row['prompts']:>4} prompts", f"{row['score']:5.1f}%"]
        if row.get("score_cal") is not None:
            cells.append(f"cal {row['score_cal']:5.1f}% (+{row['cal_gain']:.1f})")
        if row.get("loop_rate") is not None:
            cells.append(f"<think> loop {row['loop_rate']:4.1f}%")
        if row.get("chance") is not None:
            cells.append(f"chance {row['chance']:g}%")
        lines.append(f"  {row['arm']} / {row['domain']}{'* (home)' if row['home'] else ''}:  " + "  ".join(cells))
    lines += [f"{f['kind']}: {f['arm']}" + (f" / {f['domain']}" if f["domain"] else "") + f": {f['detail']}"
              for f in report["findings"]]
    return "\n".join(lines)
