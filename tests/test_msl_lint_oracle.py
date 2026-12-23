"""msl-lint against a simulator that runs random kernels thread by thread.

The simulator shares no code with the linter. It executes a small program for each of 64 threads,
counts the barriers each thread has passed, and calls it a race when two threads touch one element
after the same number of barriers and one of them writes. The linter only sees the Metal source.
"""

import random
import unittest
from itertools import product

from coreglass import msl_lint

THREADS, SIZE = 64, 64
BARRIER = "threadgroup_barrier(mem_flags::mem_threadgroup);"


class Program:
    """One random kernel: a list of statements that can be printed as Metal and executed."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.body = self.block(0, ())

    def index(self, loops):
        a = self.rng.choice(["tid", "lane", "sg", "0", *loops, *loops])
        b = self.rng.choice(["0", "tid", "sg", str(self.rng.randrange(SIZE)), *loops])
        return f"({a} * {self.rng.choice([1, 1, 2, 32])} {self.rng.choice('+^|')} {b}) & {SIZE - 1}"

    def test(self, loops, uniform):
        names = list(loops) if uniform else ["tid", "lane", "sg", *loops]
        name = self.rng.choice(names)
        value = self.rng.randrange({"tid": THREADS, "lane": 32, "sg": 2}.get(name, 4))
        test = f"{name} {self.rng.choice(['==', '<', '>=', '!='])} {value}"
        if not uniform and self.rng.random() < 0.3:
            test += f" {self.rng.choice(['&&', '||'])} {self.test(loops, False)}"
        return test

    def block(self, depth, loops):
        return [self.statement(depth, loops) for _ in range(self.rng.randint(1, 4 if depth else 6))]

    def statement(self, depth, loops):
        roll = self.rng.random()
        if depth < 3 and roll < 0.18:
            name = "ijk"[len(loops)]
            return "for", name, self.rng.randint(1, 4), self.block(depth + 1, (*loops, name))
        if depth < 3 and roll < 0.38:
            uniform = bool(loops) and self.rng.random() < 0.5
            test = self.test(loops, uniform)
            sides = self.block(depth + 1, loops), self.block(depth + 1, loops) if self.rng.random() < 0.4 else []
            return ("if", test, *(sides if uniform else map(self.without_barriers, sides)))
        if roll < 0.55:
            return ("barrier",)
        if loops and roll < 0.60:
            return "leave", self.test(loops, True), self.rng.choice(["break", "continue", "return"])
        return self.rng.choice(["read", "write", "write", "update"]), self.index(loops)

    def without_barriers(self, stmts, in_loop=False):
        """The statements for a branch that only some threads take. Metal requires every thread to reach a
        barrier, so the branch may hold none, and may only leave a loop that is inside the branch."""
        out = []
        for s in stmts:
            if s[0] == "for":
                out.append(("for", s[1], s[2], self.without_barriers(s[3], True)))
            elif s[0] == "if":
                out.append(("if", s[1], self.without_barriers(s[2], in_loop), self.without_barriers(s[3], in_loop)))
            elif s[0] == "leave":
                if in_loop and s[2] != "return":
                    out.append(("leave", self.test((), False), s[2]))
            elif s[0] != "barrier":
                out.append(s)
        return out

    # -- as Metal, one statement per line

    def source(self):
        self.lines = ["kernel void k(device float *x [[buffer(0)]], uint tid [[thread_index_in_threadgroup]],",
                      "uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {",
                      f"threadgroup float s[{SIZE}];"]
        self.numbered = self.emit(self.body)
        self.lines.append("}")
        return "\n".join(self.lines)

    def emit(self, stmts):
        """The same statements with their line numbers in front."""
        out = []
        for s in stmts:
            line = len(self.lines) + 1
            if s[0] == "for":
                self.lines.append(f"for (uint {s[1]} = 0; {s[1]} < {s[2]}; ++{s[1]}) {{")
                out.append((line, *s[:3], self.emit(s[3])))
                self.lines.append("}")
            elif s[0] == "if":
                self.lines.append(f"if ({s[1]}) {{")
                then = self.emit(s[2])
                if s[3]:
                    self.lines.append("} else {")
                out.append((line, "if", s[1], then, self.emit(s[3])))
                self.lines.append("}")
            else:
                text = {"barrier": BARRIER, "leave": "if ({0}) {1};", "read": "x[tid] = s[{0}];",
                        "write": "s[{0}] = x[tid];", "update": "s[{0}] += x[tid];"}[s[0]]
                self.lines.append(text.format(*s[1:]))
                out.append((line, *s))
        return out

    # -- executed

    def races(self):
        """``{pair of lines: a conflict between two SIMD-groups exists}``"""
        touched = {}  # (barriers passed, element) -> [(thread, line, write)]
        for thread in range(THREADS):
            self.passed = 0
            env = {"tid": thread, "lane": thread % 32, "sg": thread // 32}
            self.execute(self.numbered, env, lambda line, element, write, t=thread:
                         touched.setdefault((self.passed, element), set()).add((t, line, write)))
        found = {}
        for users in touched.values():
            for (t, line, write), (u, other, also) in product(users, repeat=2):
                if t < u and (write or also):
                    key = tuple(sorted((line, other)))
                    found[key] = found.get(key, False) or t // 32 != u // 32
        return found

    def execute(self, stmts, env, touch):
        for line, kind, *rest in stmts:
            if kind == "barrier":
                self.passed += 1
            elif kind == "for":
                name, count, body = rest
                for value in range(count):
                    out = self.execute(body, {**env, name: value}, touch)
                    if out == "return":
                        return out
                    if out == "break":
                        break
            elif kind == "if":
                out = self.execute(rest[1] if self.value(rest[0], env) else rest[2], env, touch)
                if out:
                    return out
            elif kind == "leave":
                if self.value(rest[0], env):
                    return rest[1]
            else:
                element = self.value(rest[0], env)
                if kind != "write":
                    touch(line, element, False)
                if kind != "read":
                    touch(line, element, True)
        return None

    @staticmethod
    def value(text, env):
        return eval(text.replace("&&", " and ").replace("||", " or "), {}, env)


def compare(seed):
    """``(source, races by simulation, races by the linter, undecided)`` of one random kernel."""
    program = Program(seed)
    source = program.source()
    report = msl_lint.lint_source(source, threads=THREADS)["kernels"][0]
    linted = {}
    for race in report["races"]:
        key = tuple(sorted(race["lines"]))
        linted[key] = linted.get(key, False) or race["certain"]
    return source, program.races(), linted, report["undecided"]


class OracleTest(unittest.TestCase):
    def test_the_linter_finds_exactly_the_simulated_races(self):
        racy = clean = 0
        for seed in range(300):
            source, simulated, linted, undecided = compare(seed)
            self.assertEqual(undecided, [], f"seed {seed}\n{source}")
            self.assertEqual(linted, simulated, f"seed {seed}\n{source}")
            racy += bool(simulated)
            clean += not simulated
        self.assertGreater(min(racy, clean), 20)  # both answers are exercised


if __name__ == "__main__":
    unittest.main()
