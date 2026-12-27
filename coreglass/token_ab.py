"""A/B logs of omarchy-mlx's `decode_steady.py`: ms per decoded token of each arm, and the runs that other work slowed.

Two kinds of log hold its table:

* the log of one process, with the arms A, B, ... taking turns and a JSON line for each round;
* the log of a script that starts one process per arm, with a `== decode 3 arm f load ...` line before each. Every table
  in it calls its arm A, so the arm has its name from that line.

Other work on the host or a hot chip can slow a run and cannot speed it up. So the fastest run of an arm is the reference
for its other runs, and an arm that wins by its median but loses by its fastest run has not won.

Clean-room implementation: standard library only.
"""

import json
import math
import re
import statistics
from dataclasses import dataclass, field

# A run this far over the fastest run of its arm was slowed. In 264 runs of 20 omarchy-mlx logs, 9 in 10 were within 1.2%.
SLOWED = 1.02

_NUM = r"(\d+(?:\.\d+)?)"
_ROW = re.compile(rf"(\S+) \| (\w+) \| {_NUM} \| {_NUM} \| (True|False)")
_TABLE = "prompt | arm | median ms/token |"
_HEAD = re.compile(rf"== (.+?) load {_NUM}\b(.*)")
_DIE = re.compile(rf"\bsoc_die {_NUM} C")
_TRACE = re.compile(rf"trace arm (\w+): {_NUM} dispatches(?:, {_NUM} submissions)? per decode token")
_EXIT = re.compile(r"decode exit (\d+)")


@dataclass
class Run:
    """One process. `ms`, `rounds` and `trace` are by the arm letter of the process itself."""
    group: str = "decode"
    arm: str | None = None
    number: str | None = None
    load: float | None = None
    die: float | None = None
    ms: dict = field(default_factory=dict)          # {(letter, prompt): median ms per token}
    rounds: dict = field(default_factory=dict)      # {(letter, prompt): [ms per token of each round]}
    trace: dict = field(default_factory=dict)       # {letter: (dispatches, submissions or None) per token}
    other_tokens: list = field(default_factory=list)  # [(letter, prompt)] whose tokens are not those of arm A
    exit: int = 0


def _finite(text):
    """The float of a printed number, or None when it is not a number or it spills past the float range."""
    if isinstance(text, bool):
        return None
    try:
        value = float(text)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _named(label):
    """(group, arm, number) of the words before `load`: `decode 3 arm f`, `decode MODEL 1 venv-x`, `decode icd PATH`."""
    words = label.split()
    at = next((i for i, w in enumerate(words) if w == "arm" and i + 1 < len(words) or w.startswith("venv-")), None)
    if at is None:
        return " ".join(words), None, None
    arm, rest = words[at + (words[at] == "arm")], words[:at]
    number = rest.pop() if rest and rest[-1].isdigit() else None
    return " ".join(rest) or "decode", arm, number


def parse(text):
    """The runs of a log, or None when it holds no table row and no trace of decode_steady.py."""
    if " | " not in text and "trace arm " not in text:
        return None
    runs, run = [], Run()
    runs.append(run)
    for line in map(str.strip, text.splitlines()):
        if line.startswith("== "):
            head = _HEAD.fullmatch(line)
            run = Run()
            if head:
                die = _DIE.search(head[3])
                run = Run(*_named(head[1]), load=_finite(head[2]), die=_finite(die[1]) if die else None)
            runs.append(run)
        elif line.startswith(_TABLE) and run.ms:
            run = Run(run.group, run.arm, run.number, run.load, run.die)
            runs.append(run)
        elif " | " in line and (row := _ROW.fullmatch(line)):
            ms = _finite(row[3])
            if ms is not None:
                run.ms[row[2], row[1]] = ms
            if row[5] == "False":
                run.other_tokens.append((row[2], row[1]))
        elif line.startswith("trace arm ") and (trace := _TRACE.fullmatch(line)):
            dispatches = _finite(trace[2])
            if dispatches is not None:
                run.trace[trace[1]] = (dispatches, _finite(trace[3]) if trace[3] else None)
        elif line.startswith("decode exit ") and (done := _EXIT.fullmatch(line)):
            run.exit = int(done[1])
        elif line.startswith('{"round"'):
            try:
                r = json.loads(line)
                ms = _finite(r["ms_per_token"])
                if ms is not None:
                    run.rounds.setdefault((r["arm"], r["prompt"]), []).append(ms)
            except (ValueError, KeyError, TypeError):
                continue
    runs = [r for r in runs if r.ms or r.trace]
    return runs or None


def arms(runs):
    """{group: {arm: [(run, letter)]}} in the order of the log."""
    found = {}
    for run in runs:
        letters = list(dict.fromkeys([*(letter for letter, _ in run.ms), *run.trace]))
        for letter in letters:
            name = run.arm if run.arm and len(letters) == 1 else letter
            found.setdefault(run.group, {}).setdefault(name, []).append((run, letter))
    return found


def prompts(members):
    """The prompts that an arm ran, in the order of the log."""
    return list(dict.fromkeys(p for run, letter in members for at, p in run.ms if at == letter))


def title(group, run):
    """The name of one process: its group and its number in the script."""
    return f"{group} {run.number}" if run.number else group


def times(members, prompt):
    """[(ms per token, run)] of an arm: one for each process, or for each round when there is one process."""
    if len(members) == 1:
        (run, letter), = members
        rounds = run.rounds.get((letter, prompt), [])
        if len(rounds) > 1:
            return [(ms, run) for ms in rounds]
    return [(run.ms[letter, prompt], run) for run, letter in members if (letter, prompt) in run.ms]


def slowed(members, prompt):
    """[(ms, run, how far over the fastest run)] of the runs that took more than SLOWED times the fastest one."""
    found = times(members, prompt)
    best = min((ms for ms, _ in found), default=0)
    return [(ms, run, ms / best - 1) for ms, run in found if best and ms > SLOWED * best]


@dataclass
class Gap:
    """Arm `b` against arm `a` on one prompt: b's time over a's, by the median and by the fastest run."""
    prompt: str
    median: float
    fastest: float
    pairs: int          # pairs of one run of each arm
    faster: int         # those in which b was faster
    unsettled: bool     # a run was slowed, and the fastest runs, the medians and the means do not name one winner


def gaps(a, b):
    """The Gap of each prompt that both arms ran."""
    found = []
    for prompt in prompts(a):
        x, y = ([ms for ms, _ in times(m, prompt)] for m in (a, b))
        if not x or not y or min(*x, *y) <= 0:
            continue
        by = [f(y) / f(x) for f in (min, statistics.median, statistics.fmean)]
        settled = all(r > 1 for r in by) or all(r < 1 for r in by)
        found.append(Gap(prompt, by[1], by[0], len(x) * len(y), sum(q < p for p in x for q in y),
                         not settled and bool(slowed(a, prompt) or slowed(b, prompt))))
    return found
