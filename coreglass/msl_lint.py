"""msl-lint: static checks of threadgroup memory in Metal Shading Language source.

Two checks per kernel, without a GPU or a compiler:

* **Threadgroup races** (Workbook #300). Between two ``threadgroup_barrier`` calls no thread
  may touch an element that another thread writes. The usual miss is reuse: threads read an
  array, then write it again for the next step without a barrier (write after read, "WAR").
  ANEMLL Forge v0.2.4 fixed two of these in shipping kernels.
* **Threadgroup memory** (Workbook #298). A kernel over 16 KiB is flagged as an occupancy
  risk, and one over the 32 KiB device limit as an error.

The race check does not match patterns. It evaluates the index expressions and the conditions
around them for every thread of a threadgroup and looks for two threads on one element. So
``if (tid < s) sh[tid] = max(sh[tid], sh[tid + s]);`` passes, and a constant index that every
thread reads before one of them writes it does not.

A loop that holds a barrier runs in step on all threads, so its iterations are walked one by
one. In any other loop each thread may be at another iteration. A condition on a value from a
buffer is tried with the values around its constants, one walk of the kernel for each, so a race
is reported only when both sides run for the same value. A loop bound from a buffer is taken to
be 1 or more.

What it cannot evaluate, it reports as undecided. A clean result covers the decided accesses
only: pointers into an array, calls that take one, and indices read from buffers are not followed.
"""

import re
from bisect import bisect_left
from functools import lru_cache
from itertools import combinations, product
from math import fmod, prod
from pathlib import Path

SCHEMA = "coreglass/msl-lint/v1"
SIMD_WIDTH = 32
MAX_THREADS = 1024
DEFAULT_THREADS = 256
# The real thread count is in the host code. When it is inferred, only a conflict that two
# SIMD-groups already show is certain: the kernel may never run with more.
SURE_THREADS = 2 * SIMD_WIDTH
# Workbook #298 rule. No public measurement of this step was found, so it is a warning.
OCCUPANCY_BYTES = 16 * 1024
# maxThreadgroupMemoryLength of an M5 Max (probe p1_limits, github.com/jiazhihao/mpk-apple).
DEVICE_LIMIT_BYTES = 32 * 1024
_MAX_LOOP = 1024      # values of one loop variable
_MAX_EVALS = 400_000  # evaluations of one access; above it the access is undecided
_TRIED = (0, 1, 2, 3)  # values tried for a buffer value that is only used in an index
_MAX_VALUES = 12      # values tried for one buffer value that a condition uses
_MAX_WALKS = 32       # walks of one kernel, each with other buffer values
_MAX_PASSES = (64, 16, 4)  # iterations walked of a loop with a barrier, by nesting depth
_MAX_OPEN = 256       # accesses kept since the last barrier


class LintError(ValueError):
    """The source cannot be read."""


class _Unresolved(Exception):
    """An expression needs a value that is not in the source."""


# --- lexer ------------------------------------------------------------------

_TOKEN = re.compile(r"""
    (?P<num>0[xX][0-9a-fA-F]+[uUlL]*|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFhHuUlL]*)
  | (?P<id>[A-Za-z_]\w*)
  | (?P<op><<=|>>=|\[\[|\]\]|::|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^]=|[-+*/%&|^~!<>=?:;,.(){}\[\]#])
""", re.VERBOSE)
_ASSIGN = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}
_OPEN, _CLOSE = {"(": ")", "[": "]", "{": "}", "[[": "]]"}, {")", "]", "}", "]]"}


def _blank(match):
    return re.sub(r"[^\n]", " ", match.group(0))


def _tokens(text, line=1):
    """``(text, line)`` tokens. ``]]`` is split unless it closes an attribute."""
    out, depth, pos = [], [], 0
    for m in _TOKEN.finditer(text):
        line += text.count("\n", pos, m.start())
        pos = m.start()
        tok = m.group(0)
        if tok == "[[" and out and re.match(r"[\w\])]", out[-1][0][-1]) and _is_index(out, text, m.end()):
            parts = ["[", "["]
        elif tok == "]]" and not (depth and depth[-1] == "[["):
            parts = ["]", "]"]
        else:
            parts = [tok]
        for part in parts:
            if part in ("[", "[["):
                depth.append(part)
            elif part in ("]", "]]") and depth:
                depth.pop()
            out.append((part, line))
    return out


def _is_index(out, text, end):
    """True when ``a[[`` starts a nested index, not an attribute such as ``a [[buffer(0)]]``."""
    return not re.match(r"\s*[a-z_]+\s*(\(|\]\]|,)", text[end:end + 60]) and out[-1][0] not in ("&", "*")


def _match(toks, i):
    """Index of the token that closes the bracket at ``i``."""
    depth = 0
    for j in range(i, len(toks)):
        if toks[j][0] in _OPEN:
            depth += 1
        elif toks[j][0] in _CLOSE:
            depth -= 1
            if not depth:
                return j
    raise LintError(f"line {toks[i][1]}: no match for {toks[i][0]!r}")


def _split(toks, sep=","):
    """Split at ``sep`` outside of brackets."""
    parts, depth = [[]], 0
    for t in toks:
        depth += (t[0] in _OPEN) - (t[0] in _CLOSE)
        if t[0] == sep and not depth:
            parts.append([])
        else:
            parts[-1].append(t)
    return parts


def _preprocess(text, defines):
    """``(text, macros, function macros, skipped blocks)`` with comments and directives blanked.

    An undefined name in ``#if`` is false, as in the compiler. Names that start with two
    underscores are the compiler's own, which are not known here; they count as true.
    """
    text = re.sub(r"/\*.*?\*/", _blank, text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", _blank, text)
    text = re.sub(r'"(?:[^"\\\n]|\\.)*"', _blank, text)
    text = text.replace("\\\n", " \x00")  # a continued line; \x00 keeps the line count
    given = {k: str(v) for k, v in defines.items()}
    macros, functions, out, skipped = dict(given), {}, [], []
    branches = []  # [some branch was taken, this one is active]
    line = 1
    for raw in text.split("\n"):
        pad = "\n" * raw.count("\x00")
        body = raw.replace("\x00", " ")
        live = all(active for _, active in branches)
        word = re.match(r"\s*#\s*(\w+)\s*(.*)", body)
        if not word:
            out.append((body if live else "") + pad)
            line += 1 + len(pad)
            continue
        kind, rest = word.group(1), word.group(2).strip()
        if kind in ("if", "ifdef", "ifndef"):
            test = {"if": rest, "ifdef": f"defined({rest})", "ifndef": f"!defined({rest})"}[kind]
            value = _condition(test, macros)
            branches.append([value, value])
            if live and not value and rest != "0":
                skipped.append({"line": line, "condition": f"#{kind} {rest}"})
        elif kind in ("elif", "else") and branches:
            taken = branches[-1][0]
            outer = all(active for _, active in branches[:-1])
            value = not taken and (kind == "else" or _condition(rest, macros))
            branches[-1] = [taken or value, value]
            if outer and not value and kind == "elif":
                skipped.append({"line": line, "condition": f"#elif {rest}"})
        elif kind == "endif" and branches:
            branches.pop()
        elif kind == "define" and live:
            macro = re.match(r"(\w+)(\(([^)]*)\))?\s*(.*)", rest)
            if macro and macro.group(2):
                names = [n.strip() for n in macro.group(3).split(",") if n.strip()]
                functions[macro.group(1)] = names, [t for t, _ in _tokens(macro.group(4))]
            elif macro and macro.group(1) not in given:
                macros[macro.group(1)] = macro.group(4)
        elif kind == "undef" and live:
            macros.pop(rest, None)
            functions.pop(rest, None)
        out.append(pad)
        line += 1 + len(pad)
    return "\n".join(out), {k: [t for t, _ in _tokens(v)] for k, v in macros.items()}, functions, skipped


def _condition(text, macros):
    def defined(match):
        name = match.group(1) or match.group(2)
        return "1" if name in macros or name.startswith("__") else "0"

    text = re.sub(r"\bdefined\s*(?:\(\s*(\w+)\s*\)|(\w+))", defined, text)
    for _ in range(8):
        text = re.sub(r"\b[A-Za-z_]\w*\b", lambda m: f"({macros[m.group(0)] or 0})" if m.group(0) in macros else m.group(0), text)
    if re.search(r"\b__\w+", text):
        return True
    try:
        source = _Expr(_tokens(re.sub(r"\b[A-Za-z_]\w*\b", "0", text)), {}).source()
        return bool(eval(source, {"_div": _div, "_sub": _minus}))
    except (_Unresolved, ArithmeticError, SyntaxError):
        return True


def _expand(toks, macros, functions, depth=0):
    """Replace macros. A call that cannot be expanded keeps its name, and the walker reports it."""
    if depth > 8:
        return toks
    out, hit, i = [], False, 0
    while i < len(toks):
        tok, line = toks[i]
        if tok in functions and i + 1 < len(toks) and toks[i + 1][0] == "(" and "#" not in functions[tok][1]:
            names, body = functions[tok]
            close = _match(toks, i + 1)
            args = _split(toks[i + 2:close])
            if len(args) == len(names) or (not names and args == [[]]):
                given = dict(zip(names, args))
                for t in body:
                    out.extend([(a, line) for a, _ in given[t]] if t in given else [(t, line)])
                hit, i = True, close + 1
                continue
        if tok in macros and macros[tok] != [tok]:
            out.extend((t, line) for t in macros[tok])
            hit = True
        else:
            out.append((tok, line))
        i += 1
    return _expand(out, macros, functions, depth + 1) if hit else out


# --- statements -------------------------------------------------------------


def _parse_block(toks, i, end):
    out = []
    while i < end:
        node, i = _parse_statement(toks, i, end)
        if node:
            out.append(node)
    return out


def _parse_statement(toks, i, end):
    tok, line = toks[i]
    if tok == ";":
        return None, i + 1
    if tok == "[[":  # a statement attribute
        return None, _match(toks, i) + 1
    if tok == "{":
        j = _match(toks, i)
        return ("block", _parse_block(toks, i + 1, j), line), j + 1
    if tok in ("if", "while", "switch", "for"):
        i += 1
        if toks[i][0] == "constexpr":
            i += 1
        j = _match(toks, i)
        head = toks[i + 1:j]
        body, k = _parse_statement(toks, j + 1, end)
        if tok == "for":
            return ("for", _split(head, ";"), body, line), k
        if tok == "while":
            return ("for", [[], head, []], body, line), k
        if tok == "switch":
            return ("switch", head, body, line), k
        other = None
        if k < end and toks[k][0] == "else":
            other, k = _parse_statement(toks, k + 1, end)
        return ("if", head, body, other, line), k
    if tok == "do":
        body, k = _parse_statement(toks, i + 1, end)
        if k + 1 >= end or toks[k][0] != "while":
            raise LintError(f"line {line}: do without while")
        j = _match(toks, k + 1)
        return ("for", [[], toks[k + 2:j], [], []], body, line), j + 2  # the fourth part marks "do"
    j = i
    while j < end:
        t = toks[j][0]
        if t in _OPEN:
            j = _match(toks, j)
        elif t == ";" or (t == ":" and toks[i][0] in ("case", "default")):
            break
        j += 1
    return ("simple", toks[i:j], line), j + 1


# --- expressions ------------------------------------------------------------

_CASTS = {"uint", "int", "ushort", "short", "ulong", "long", "size_t", "uchar", "char", "bool", "uint32_t",
          "int32_t", "uint16_t", "int16_t", "uint64_t", "int64_t", "uint8_t", "int8_t", "unsigned", "signed",
          "float", "half", "bfloat"}
_BINARY = {"||": 1, "&&": 2, "|": 3, "^": 4, "&": 5, "==": 6, "!=": 6, "<": 7, ">": 7, "<=": 7, ">=": 7,
           "<<": 8, ">>": 8, "+": 9, "-": 9, "*": 10, "/": 10, "%": 10}
_PY = {"||": "or", "&&": "and"}


class _Expr:
    """Translates C tokens to a Python expression over the thread and loop symbols."""

    def __init__(self, toks, env):
        self.toks, self.env, self.i = [t for t, _ in toks], env, 0
        self.names = {}  # symbol of a buffer value -> its name in the source

    def source(self):
        out = self._ternary()
        if self.i != len(self.toks):
            raise _Unresolved(" ".join(self.toks))
        return out

    def _peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def _next(self):
        if self.i >= len(self.toks):
            raise _Unresolved("end of expression")
        self.i += 1
        return self.toks[self.i - 1]

    def _want(self, tok):
        if self._next() != tok:
            raise _Unresolved(f"expected {tok}")

    def _ternary(self):
        cond = self._binary(1)
        if self._peek() != "?":
            return cond
        self._next()
        a = self._ternary()
        self._want(":")
        return f"({a} if {cond} else {self._ternary()})"

    def _binary(self, level):
        left = self._unary()
        while (op := self._peek()) in _BINARY and _BINARY[op] >= level:
            self._next()
            right = self._binary(_BINARY[op] + 1)
            if op in ("/", "-", "%"):
                left = f"{'_div' if op == '/' else '_mod' if op == '%' else '_sub'}({left}, {right})"
            else:
                left = f"({left} {_PY.get(op, op)} {right})"
        return left

    def _unary(self):
        tok = self._next()
        if tok in ("+", "-", "~"):
            return f"({tok}{self._unary()})"
        if tok == "!":
            return f"(not {self._unary()})"
        if tok == "(":
            if self._peek() in _CASTS:
                j = self.i
                while self._peek() in _CASTS:
                    self._next()
                if self._peek() == ")":
                    self._next()
                    return self._unary()
                self.i = j
            inner = self._ternary()
            self._want(")")
            return inner
        if re.match(r"[\d.]", tok):
            return _number(tok)
        if tok in ("true", "false"):
            return tok.capitalize()
        return self._name(tok)

    def _name(self, tok):
        if self._peek() == "::":
            raise _Unresolved(tok)
        if self._peek() == "(":
            self._next()
            args = [self._ternary()]
            while self._peek() == ",":
                self._next()
                args.append(self._ternary())
            self._want(")")
            if tok in _CASTS and len(args) == 1:
                return args[0]
            if tok in ("min", "max") and len(args) == 2:
                return f"{tok}({args[0]}, {args[1]})"
            raise _Unresolved(f"{tok}()")
        while self._peek() == ".":
            self._next()
            tok += "." + self._next()
        if self._peek() == "[":
            raise _Unresolved(f"{tok}[]")
        value = self.env.get(tok)
        if value is None and "." in tok:  # a field of a uniform struct is uniform
            base = self.env.get(tok.split(".")[0])
            if base == _UNIFORM:
                value = _UNIFORM
        if value is None:
            raise _Unresolved(tok)
        if value == _UNIFORM:
            symbol = "u_" + tok.replace(".", "__")
            self.names[symbol] = tok
            return symbol
        return value


_UNIFORM = "<uniform>"  # one value per threadgroup, not in the source


def _number(tok):
    if tok[:2] in ("0x", "0X"):
        return str(int(tok.rstrip("uUlL"), 16))
    body = tok.rstrip("fFhHuUlL")
    return repr(float(body)) if re.search(r"[.eE]", body) or tok[-1] in "fFhH" else str(int(body))


def _div(a, b):
    """C division truncates toward zero; Python's // floors, and they differ on negative operands."""
    if isinstance(a, float) or isinstance(b, float):
        return a / b
    q = a // b
    return q + 1 if a % b and (a < 0) != (b < 0) else q


def _mod(a, b):
    """C remainder takes the sign of the dividend; Python's % takes the sign of the divisor."""
    if isinstance(a, float) or isinstance(b, float):
        return fmod(a, b)
    return a - _div(a, b) * b


def _minus(a, b):
    return a - b


def _sub(a, b):
    """Thread positions are unsigned, so a negative result wraps in the kernel and is not evaluated."""
    if a < b and not isinstance(a, float) and not isinstance(b, float):
        raise ArithmeticError("a subtraction below zero")
    return a - b


_SYMBOL_RE = re.compile(r"\b(?:T|[uv]_\w+)\b")
_PRIVATE_RE = re.compile(r"\bv_\d")
_EMPTY_FROZENSET = frozenset()
_EXEC_GLOBALS = {"_div": _div, "_mod": _mod, "_sub": _sub, "min": min, "max": max,
                 "range": range, "frozenset": frozenset, "product": product}


@lru_cache(maxsize=1 << 16)
def _symbols(src):
    return frozenset(_SYMBOL_RE.findall(src))


@lru_cache(maxsize=64)
def _all_threads(count):
    return frozenset(range(count))


def _compile(src, names, minus=_sub):
    return _compiled(src, tuple(names), minus)


@lru_cache(maxsize=1 << 16)
def _compiled(src, names, minus):
    return eval(f"lambda {', '.join(names)}: {src}",
                {"_div": _div, "_mod": _mod, "_sub": minus, "min": min, "max": max})


@lru_cache(maxsize=1 << 14)
def _compile_who_runner(source, fixed_names):
    params = ", ".join(("n_threads", *fixed_names))
    ns = {}
    exec(f"def _run({params}):\n    return frozenset(T for T in range(n_threads) if ({source}))\n",
         _EXEC_GLOBALS, ns)
    return ns["_run"]


@lru_cache(maxsize=1 << 14)
def _body_thread_mode(index_src, v_guard_src):
    """How the inner loop body depends on ``T``: 'none', 'lane' (T % 32), 'sg' (T // 32), or 'full'."""
    body = f"{index_src} {v_guard_src}" if v_guard_src else index_src
    if "T" not in _symbols(body):
        return "none"
    if "T" not in _symbols(body.replace(f"(T % {SIMD_WIDTH})", "")):
        return "lane"
    if "T" not in _symbols(body.replace(f"(T // {SIMD_WIDTH})", "")):
        return "sg"
    return "full"


@lru_cache(maxsize=1 << 14)
def _compile_owners_runner(index_src, t_guard_src, v_guard_src, private, fixed_names):
    """Compile a tight per-thread/private-loop owner collector with zero per-iteration call overhead."""
    ns = {}
    if not private:
        params = ", ".join(("n_threads", *fixed_names))
        lines = [f"def _run({params}):", "    out = {}", "    get = out.get",
                 "    for T in range(n_threads):"]
        if t_guard_src:
            lines.append(f"        if {t_guard_src}:")
            lines.append(f"            elem = {index_src}")
            lines.append("            owners = get(elem)")
            lines.append("            if owners is None:")
            lines.append("                out[elem] = [T]")
            lines.append("            else:")
            lines.append("                owners.append(T)")
        else:
            lines.append(f"        elem = {index_src}")
            lines.append("        owners = get(elem)")
            lines.append("        if owners is None:")
            lines.append("            out[elem] = [T]")
            lines.append("        else:")
            lines.append("            owners.append(T)")
        lines.append("    return out")
        exec("\n".join(lines) + "\n", _EXEC_GLOBALS, ns)
        return ns["_run"]

    params = ", ".join(("n_threads", "ranges", *fixed_names))
    n_priv = len(private)
    mode = _body_thread_mode(index_src, v_guard_src)
    lines = [f"def _run({params}):", "    out = {}", "    get = out.get"]
    if n_priv <= 2:
        for idx in range(n_priv):
            lines.append(f"    r{idx} = ranges[{idx}]")
    else:
        lines.append("    combos = list(product(*ranges))")

    def emit_private_loop(indent, body_lines):
        if n_priv == 1:
            lines.append(f"{indent}for {private[0]} in r0:")
            inner = indent + "    "
        elif n_priv == 2:
            lines.append(f"{indent}for {private[0]} in r0:")
            lines.append(f"{indent}    for {private[1]} in r1:")
            inner = indent + "        "
        else:
            vars_csv = ", ".join(private)
            lines.append(f"{indent}for {vars_csv} in combos:")
            inner = indent + "    "
        if v_guard_src:
            lines.append(f"{inner}if {v_guard_src}:")
            inner += "    "
        for bl in body_lines:
            lines.append(f"{inner}{bl}")

    if mode == "full":
        lines.append("    for T in range(n_threads):")
        indent = "        "
        if t_guard_src:
            lines.append(f"{indent}if not ({t_guard_src}):")
            lines.append(f"{indent}    continue")
        emit_private_loop(indent, [
            f"elem = {index_src}",
            "owners = get(elem)",
            "if owners is None:",
            "    out[elem] = [T]",
            "elif owners[-1] != T:",
            "    owners.append(T)",
        ])
        lines.append("    return out")
    elif mode == "none":
        if t_guard_src:
            lines.append(f"    active = [T for T in range(n_threads) if ({t_guard_src})]")
        else:
            lines.append("    active = list(range(n_threads))")
        lines.append("    if not active:")
        lines.append("        return out")
        lines.append("    T = active[0]")
        emit_private_loop("    ", [
            f"elem = {index_src}",
            "if elem not in out:",
            "    out[elem] = list(active)",
        ])
        lines.append("    return out")
    else:
        # 'lane' (T % 32) or 'sg' (T // 32): partition active threads into equivalence classes,
        # visiting classes in ascending order of their earliest thread T to preserve exact key order.
        if mode == "lane":
            lines.append(f"    buckets = [[] for _ in range({SIMD_WIDTH})]")
            if t_guard_src:
                lines.append("    for T in range(n_threads):")
                lines.append(f"        if {t_guard_src}:")
                lines.append(f"            buckets[T % {SIMD_WIDTH}].append(T)")
            else:
                lines.append("    for T in range(n_threads):")
                lines.append(f"        buckets[T % {SIMD_WIDTH}].append(T)")
            lines.append("    groups = [b for b in buckets if b]")
            lines.append("    groups.sort(key=lambda b: b[0])")
        else:
            lines.append(f"    n_sg = (n_threads + {SIMD_WIDTH} - 1) // {SIMD_WIDTH}")
            lines.append("    buckets = [[] for _ in range(n_sg)]")
            if t_guard_src:
                lines.append("    for T in range(n_threads):")
                lines.append(f"        if {t_guard_src}:")
                lines.append(f"            buckets[T // {SIMD_WIDTH}].append(T)")
            else:
                lines.append("    for T in range(n_threads):")
                lines.append(f"        buckets[T // {SIMD_WIDTH}].append(T)")
            lines.append("    groups = [b for b in buckets if b]")
        lines.append("    for bucket in groups:")
        lines.append("        T = bucket[0]")
        lines.append("        seen = set()")
        lines.append("        seen_add = seen.add")
        emit_private_loop("        ", [
            f"elem = {index_src}",
            "if elem not in seen:",
            "    seen_add(elem)",
            "    owners = get(elem)",
            "    if owners is None:",
            "        out[elem] = list(bucket)",
            "    else:",
            "        owners.extend(bucket)",
        ])
        if mode == "lane":
            lines.append("    for owners in out.values():")
            lines.append("        if len(owners) > 1:")
            lines.append("            owners.sort()")
        lines.append("    return out")
    exec("\n".join(lines) + "\n", _EXEC_GLOBALS, ns)
    return ns["_run"]


def _first_other_simd(threads):
    """First thread in ascending ``threads`` outside ``threads[0]``'s SIMD-group, or None."""
    next_simd = (threads[0] // SIMD_WIDTH + 1) * SIMD_WIDTH
    idx = bisect_left(threads, next_simd)
    return threads[idx] if idx < len(threads) else None


def _constant(src):
    """Value of a source without symbols."""
    return _compile(src, [], _minus)()


# --- kernel model -----------------------------------------------------------

_SIZES = {"float": 4, "half": 2, "bfloat": 2, "int": 4, "uint": 4, "short": 2, "ushort": 2, "char": 1, "uchar": 1,
          "bool": 1, "long": 8, "ulong": 8, "int8_t": 1, "uint8_t": 1, "int16_t": 2, "uint16_t": 2, "int32_t": 4,
          "uint32_t": 4, "int64_t": 8, "uint64_t": 8, "size_t": 8, "atomic_int": 4, "atomic_uint": 4,
          "atomic_float": 4, "atomic_bool": 4}


def _type_size(name):
    if name in _SIZES:
        return _SIZES[name]
    vec = re.fullmatch(r"(?:packed_)?([a-z]+?)([234])", name)
    if vec and vec.group(1) in _SIZES:
        n = int(vec.group(2))
        return _SIZES[vec.group(1)] * (4 if n == 3 and not name.startswith("packed_") else n)
    mat = re.fullmatch(r"(?:simdgroup_)?(float|half|bfloat)([2348])x([2348])", name)
    if mat:
        rows = int(mat.group(3))
        return _SIZES[mat.group(1)] * int(mat.group(2)) * (4 if rows == 3 else rows)
    return None


_ATTR_IDS = {
    "thread_index_in_threadgroup": "T",
    "thread_index_in_simdgroup": f"(T % {SIMD_WIDTH})",
    "simdgroup_index_in_threadgroup": f"(T // {SIMD_WIDTH})",
    "threads_per_simdgroup": str(SIMD_WIDTH),
    "thread_execution_width": str(SIMD_WIDTH),
}
_VARYING_ATTRS = {"thread_position_in_grid", "thread_index_in_quadgroup", "quadgroup_index_in_threadgroup",
                  "quadgroup_index_in_simdgroup"}


class _Access:
    __slots__ = ("array", "write", "index", "field", "guards", "tags", "line", "weak", "uniform_rhs",
                 "simd_synced", "device_barrier")

    def __init__(self, **kw):
        for key in self.__slots__:
            setattr(self, key, kw.get(key))

    def key(self):
        return (self.array, self.write, self.index, self.field, self.guards, self.tags, self.line,
                self.simd_synced, self.device_barrier)


class _Walker:
    """Walks one kernel body for one thread count and one setting of the buffer values it tests.

    A condition is handled by what it depends on. If every thread that gets there decides it alike, only
    that branch is walked. If it depends on the thread, both branches are walked one after the other and
    their accesses carry it as a guard. If it cannot be evaluated, they are marked weak, or, when a
    barrier shows that all threads must agree, tagged so that the two sides are never compared.
    """

    def __init__(self, kernel, threads, constants, barrier_fns, *, setting=(), given=False, cache=None, quiet=False):
        self.kernel, self.threads, self.barrier_fns = kernel, threads, barrier_fns
        self.sure = threads if given else SURE_THREADS
        self.quiet = quiet     # collect the accesses only
        self.env = dict(constants)
        self.arrays = {}       # name -> {"dims": [int|None], "line": n, "bytes": n|None}
        self.loops = {}        # symbol -> values, of the loops that threads run at their own pace
        self.setting = dict(setting)  # symbol of a buffer value -> the value of this walk
        self.wanted = {}       # symbol -> values worth a walk
        self.names = {}        # symbol -> its name in the source
        self.invalid = False   # with this setting some threads would never reach a barrier
        self.path = ()         # iteration of every enclosing loop that is walked pass by pass
        self.flow = None       # how all threads left the block: "break", "continue", "return" or "mixed"
        self.gone = ()         # (exit, conditions, tags, weak, scope): threads that left on the way here
        self.held = []         # (exit, open accesses) of threads that skip a barrier together
        self.rest = []         # per enclosing block or loop: can a barrier still follow?
        self.seen, self.races, self.undecided, self.accesses = set(), {}, {}, {}
        self.barriers = {}     # line -> the guards it was reached under
        self.mutated = kernel["mutated"]
        self.cache = {} if cache is None else cache
        self._params()

    # -- setup

    def _params(self):
        two_d = {name for name in re.findall(r"\b(\w+) \. y\b", self.kernel["text"])}
        for part in _split(self.kernel["params"]):
            toks = [t for t, _ in part]
            if not toks:
                continue
            attr = toks[toks.index("[[") + 1] if "[[" in toks else None
            decl = toks[:toks.index("[[")] if "[[" in toks else toks
            if not decl:
                continue
            name = decl[-1]
            if "threadgroup" in decl and ("*" in decl or "&" in decl):
                at = max(i for i, t in enumerate(decl) if t in ("*", "&"))
                names = [t for t in decl[at:] if re.match(r"[A-Za-z_]", t)]
                if names:  # "threadgroup float (&a)[4]" names the array in the middle
                    dims = [int(n) if n.isdigit() else None for n in re.findall(r"\[ (\w*) \]", " ".join(decl[at:]))]
                    self.arrays[names[0]] = {"dims": dims or [None] * (decl[at] == "*"), "line": part[0][1],
                                             "bytes": None, "atomic": any(t.startswith("atomic") for t in decl),
                                             "scalar": not dims and decl[at] == "&", "host": True}
            elif attr == "thread_position_in_threadgroup":
                if name in two_d:
                    self.env.update({f"{name}.x": f"(T % {SIMD_WIDTH})", f"{name}.y": f"(T // {SIMD_WIDTH})",
                                     f"{name}.z": "0"})
                else:
                    self.env.update({name: "T", f"{name}.x": "T"})
            elif attr in _ATTR_IDS:
                self.env[name] = _ATTR_IDS[attr]
            elif attr == "simdgroups_per_threadgroup":
                self.env[name] = str(self.threads // SIMD_WIDTH)
            elif attr == "threads_per_threadgroup":
                self.env.update({name: str(self.threads), f"{name}.x": str(self.threads)})
            elif attr not in _VARYING_ATTRS and "*" not in decl:
                self.env[name] = _UNIFORM

    def _source(self, toks):
        expr = _Expr(toks, self.env)
        source = expr.source()
        self.names.update(expr.names)
        return source

    # -- declarations

    def _declare(self, toks, line):
        """Bind a declaration; True when ``toks`` was one."""
        names = [t for t, _ in toks]
        if _declares_array(names):
            return self._declare_threadgroup(toks[1:], line)
        i = 0
        while i < len(names) and names[i] in ("const", "constexpr", "static", "thread"):
            i += 1
        if i + 1 >= len(names) or not re.match(r"[A-Za-z_]", names[i]) or names[i] == "return":
            return False
        if names[i] == "unsigned" and names[i + 1] == "int":
            i += 1
        if not re.match(r"[A-Za-z_]", names[i + 1]):
            return False
        for part in _split(toks[i + 1:]):
            words = [t for t, _ in part]
            if not words:
                continue
            name = words[0]
            for old in [k for k in self.env if k.startswith(name + ".")]:
                del self.env[old]
            self.env.pop(name, None)
            if len(words) > 2 and words[1] == "=" and name not in self.mutated:
                try:
                    self.env[name] = self._source(part[2:])
                except _Unresolved:
                    pass
        return True

    def _declare_threadgroup(self, toks, line):
        base = toks[0][0]
        atomic = base.startswith("atomic")
        i = 1
        if len(toks) > 1 and toks[1][0] == "<":  # a template type; its size stays unknown
            depth = 0
            for i, (t, _) in enumerate(toks):
                depth += (t == "<") - (t == ">") - 2 * (t == ">>")
                if i and depth <= 0:
                    break
            i, base = i + 1, None
        for part in _split(toks[i:]):
            if not part:
                continue
            dims, j = [], 1
            while j < len(part) and part[j][0] == "[":
                k = _match(part, j)
                try:
                    value = self._source(part[j + 1:k])
                    dims.append(int(_constant(value)) if not _symbols(value) else None)
                except (_Unresolved, ArithmeticError):
                    dims.append(None)
                j = k + 1
            size = _type_size(base) if base else None
            for d in dims:
                size = size * d if size is not None and d is not None else None
            self.arrays[part[0][0]] = {"dims": dims, "line": line, "bytes": size, "atomic": atomic,
                                       "scalar": not dims, "host": False}
        return True

    # -- conditions

    def _settle(self, source, loop=False):
        """Give every buffer value in a condition a value, and note which other values are worth a walk."""
        names = _uniform_symbols(source)
        if not names:
            return
        text = re.sub(rf"\(T (?:%|//) {SIMD_WIDTH}\)", "T", source)
        numbers = {int(n) for n in re.findall(r"(?<![\w.])\d+(?![\w.])", text)}
        values = sorted({m for n in numbers for m in (n - 1, n, n + 1) if m >= loop}) or [0, 1] * (not loop)
        values += [1, 2, 3] * loop + [self.threads] * ("T" in _symbols(text))
        for name in names:
            wanted = self.wanted.setdefault(name, [1])
            wanted.extend(v for v in dict.fromkeys(values) if v not in wanted and len(wanted) < _MAX_VALUES)
            self.setting.setdefault(name, 1)

    def _who(self, guards):
        """The threads that meet ``guards``. Conditions on a thread's own loop are left out, so it may be too many."""
        guards = tuple(g for g in guards if "v_" not in g or not _PRIVATE_RE.search(g))
        if not guards:
            return _all_threads(self.threads)
        source = " and ".join(guards)
        syms = _symbols(source)
        fixed = tuple(sorted((k, v) for k, v in self.setting.items() if k in syms))
        key = ("who", source, self.threads, fixed)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        fixed_names = tuple(k for k, _ in fixed)
        fixed_vals = tuple(v for _, v in fixed)
        if "T" not in syms:
            res = _all_threads(self.threads) if _compile(source, fixed_names)(*fixed_vals) else _EMPTY_FROZENSET
        else:
            res = _compile_who_runner(source, fixed_names)(self.threads, *fixed_vals)
        self.cache[key] = res
        return res

    def _decide(self, cond, guards, tags, weak):
        """``(source, outcome)`` of a condition. The outcome is None unless all threads that get here agree."""
        try:
            source = self._source(cond)
        except _Unresolved:
            return None, None
        self._settle(source)
        if re.search(r"\bv_\d", source):
            return source, None
        left = self._after_exits(guards, tags, weak)
        try:
            here = self._who(left[0] if left else ("False",))
            yes = self._who(((*left[0], source) if left else ("False",)))
        except (ArithmeticError, TypeError):
            return source, None
        return source, True if here and yes == here else None if yes else False

    def _guard(self, cond, source, polarity, together):
        """``(guards, tags, weak)`` that hold when an undecided ``cond`` has this value."""
        if source is not None:
            return (source if polarity else f"(not {source})",), (), False
        if together:
            return (), ((" ".join(t for t, _ in cond) + f" @{together}#{self.path}", polarity),), False
        parts = _split(_strip_parens(cond), "&&")
        if not polarity or len(parts) == 1 or any(t == "||" for part in parts for t in _top_level(part)):
            return (), (), True
        exprs = []
        for part in parts:
            try:
                exprs.append(self._source(part))
                self._settle(exprs[-1])
            except _Unresolved:
                pass
        return tuple(exprs), (), True

    def _fact(self, node, name, find):
        """A fact about a node that is the same in every walk."""
        facts = self.kernel["facts"]
        key = id(node), name
        if key not in facts:
            facts[key] = find(node)
        return facts[key]

    def _barrier_in(self, node):
        return node is not None and self._fact(node, "barrier", lambda n: _has_barrier(n, self.barrier_fns))

    def _idle(self, node):
        """True for a branch or a loop that touches no threadgroup memory, holds no barrier and is not an exit."""
        return self._fact(node, "idle", lambda n: not _has_exit(n) and self.kernel["matters"].isdisjoint(_words(n)))

    def _reaches_barrier(self, node):
        """True when ``node`` holds a barrier, not counting branches that are known not to run."""
        if not self._barrier_in(node):
            return False
        if node[0] == "block":
            return any(map(self._reaches_barrier, node[1]))
        if node[0] == "if":
            fixed = self._decide(node[1], (), (), False)[1]
            return any(self._reaches_barrier(b) for b, runs in ((node[2], fixed is not False), (node[3], not fixed)) if runs)
        return True

    # -- walk: ``state`` is the list of accesses since the last barrier

    def run(self):
        self._block(self.kernel["ast"], [], (), (), False)
        return self

    def _block(self, stmts, state, guards, tags, weak):
        saved = dict(self.env)
        for i, node in enumerate(stmts):
            if node[0] in ("if", "for", "switch") and self._idle(node):
                continue
            self.rest.append(("block", any(map(self._barrier_in, stmts[i + 1:]))))
            state = self._node(node, state, guards, tags, weak)
            self.rest.pop()
            if self.flow:
                break
        self.env = saved
        return state

    def _exits_together(self, branch):
        """Every thread must reach a barrier, so an exit before one is taken by all of them or by none."""
        kind = next((w for w in ("return", "break", "continue") if _leaves(branch, (w,))), None)
        if kind is None:
            return False
        for frame, barrier in reversed(self.rest):
            if frame == "loop" and kind == "continue" or frame == "switch" and kind == "break":
                return False
            if barrier:
                return True
            if frame == "loop" and kind == "break":
                return False
        return False

    def _scope(self, kind):
        """A number for the statement that an exit leaves. The smaller it is, the longer the thread stays away."""
        if kind == "return":
            return 0
        frames = ("loop",) if kind == "continue" else ("loop", "switch")
        at = max((i for i, (frame, _) in enumerate(self.rest) if frame in frames), default=0)
        return 2 * at + (kind == "continue")

    def _leave(self, kind, tags):
        """All threads that are still here take an exit. Some may have left before by one with a smaller scope,
        such as a continue before this return, and those come back when that scope ends."""
        scope = self._scope(kind)
        shorter = [g for g in self.gone if g[4] > scope]
        self.flow = "mixed" if shorter else kind
        stayed = self._after_exits((), tags, False, shorter) if shorter else None
        if stayed:
            exprs, all_tags, weak = stayed
            self.gone += ((kind, exprs, tuple(t for t in all_tags if t not in tags), weak, scope),)

    def _branch(self, body, state, guards, tags, weak, more, more_tags, more_weak):
        """Walk one side of a condition; ``(state, exit)``. Exits inside it happened under that condition."""
        gone, held = len(self.gone), len(self.held)
        state = self._node(body, state, guards + more, tags + more_tags, weak or more_weak) if body else state
        flow, self.flow = self.flow, None
        inside = [*self.gone[gone:], *([(flow, (), (), False, self._scope(flow))] if flow and flow != "mixed" else [])]
        self.gone = self.gone[:gone] + tuple((k, more + e, more_tags + t, more_weak or w, n) for k, e, t, w, n in inside)
        self.held[held:] = [(k, _tagged(s, more_tags)) for k, s in self.held[held:]]
        return state, flow

    def _release(self, exits, state, start):
        """Join the threads that skipped a barrier by one of ``exits`` with the ones that did not."""
        for kind, held in self.held[start:]:
            if kind in exits:
                state = _union(state, held)
        self.held[start:] = [h for h in self.held[start:] if h[0] not in exits]
        return state

    def _together(self, sides, state, guards, tags, weak):
        """Walk branches of which all threads take the same one, though which one is not known."""
        out = []
        for body, side_tags in sides:
            after, flow = self._branch(body, list(state), guards, tags, weak, (), side_tags, False)
            if flow in ("break", "continue", "mixed"):
                self.held += [(k, _tagged(after, side_tags)) for k in ("break", "continue") if flow in (k, "mixed")]
            elif not flow:  # nothing follows a return
                out.append((after, side_tags))
        if not out:
            self.flow = "mixed"
        keys = [{a.key() for a in after} for after, _ in out]
        merged = []
        for i, (after, side_tags) in enumerate(out):
            for access in after:  # what a barrier closed on the other side is open on this one only
                here_only = not all(access.key() in k for j, k in enumerate(keys) if j != i) or len(out) < len(sides)
                merged = _union(merged, _tagged([access], side_tags) if here_only else [access])
        return merged

    def _node(self, node, state, guards, tags, weak):
        kind = node[0]
        if kind == "block":
            return self._block(node[1], state, guards, tags, weak)
        if kind == "simple":
            return self._simple(node[1], node[2], state, guards, tags, weak)
        if kind == "switch":
            return self._switch(node, state, guards, tags, weak)
        if kind == "for":
            return self._loop(node, state, guards, tags, weak)
        _, cond, then, other, line = node
        state = self._reads(cond, state, guards, tags, weak)
        source, outcome = self._decide(cond, guards, tags, weak)
        if outcome is not None:
            branch = then if outcome else other
            return self._node(branch, state, guards, tags, weak) if branch else state
        if source is None and any(self._reaches_barrier(b) or self._exits_together(b) for b in (then, other)):
            sides = [(b, self._guard(cond, None, p, line)[1]) for b, p in ((then, True), (other, False))]
            return self._together(sides, state, guards, tags, weak)
        exits = []
        for branch, polarity in ((then, True), (other, False)):  # threads can be on both sides at once
            state, flow = self._branch(branch, state, guards, tags, weak, *self._guard(cond, source, polarity, None))
            exits.append(flow)
        if all(exits):
            self.flow = "mixed"  # each side has recorded its own exits
        return state

    def _switch(self, node, state, guards, tags, weak):
        _, head, body, line = node
        state = self._reads(head, state, guards, tags, weak)
        stmts = body[1] if body and body[0] == "block" else []
        arms = []  # [label tokens or None, statements]
        for child in stmts:
            word = child[1][0][0] if child[0] == "simple" and child[1] else ""
            if word in ("case", "default"):
                arms.append([child[1][1:] if word == "case" else None, []])
            elif arms:
                arms[-1][1].append(child)
        try:
            source = self._source(head)
            tests = [None if label is None else f"({source} == {self._source(label)})" for label, _ in arms]
            other = f"(not ({' or '.join(t for t in tests if t) or 'False'}))"
            tests = [t or other for t in tests]
        except _Unresolved:
            tests = None
        gone, held = len(self.gone), len(self.held)
        self.rest.append(("switch", False))
        if tests is not None:
            for i, (_, part) in enumerate(arms):  # threads that entered above and did not leave fall into this arm
                self._settle(tests[i])
                entered = f"({' or '.join(tests[:i + 1])})"
                outcome = self._decide_source(entered, guards, tags, weak)
                if outcome:
                    state = self._block(part, state, guards, tags, weak)
                    if self.flow:
                        break
                elif outcome is None:
                    state, _ = self._branch(("block", part, line), state, guards, tags, weak, (entered,), (), False)
        elif any(map(self._barrier_in, stmts)):
            name = " ".join(t for t, _ in head)
            sides = [(run, tuple((f"{name} is arm {j + 1} @{line}#{self.path}", j == i) for j in range(len(arms))))
                     for i, run in enumerate(_fall_through(arms, line))]
            if all(label is not None for label, _ in arms):
                sides.append((None, tuple((f"{name} is arm {j + 1} @{line}#{self.path}", False) for j in range(len(arms)))))
            state = self._together(sides, state, guards, tags, weak)
        else:
            for run in _fall_through(arms, line):
                state, _ = self._branch(run, state, guards, tags, weak, (), (), True)
        self.rest.pop()
        if self.flow in ("break", "mixed"):
            self.flow = None
        self.gone = self.gone[:gone] + tuple(e for e in self.gone[gone:] if e[0] != "break")
        return self._release(("break",), state, held)

    def _decide_source(self, source, guards, tags, weak):
        """The outcome of an already translated condition, as in ``_decide``."""
        left = self._after_exits(guards, tags, weak)
        if left is None or re.search(r"\bv_\d", source):
            return False if left is None else None
        try:
            here, yes = self._who(left[0]), self._who((*left[0], source))
        except (ArithmeticError, TypeError):
            return None
        return True if here and yes == here else None if yes else False

    def _loop(self, node, state, guards, tags, weak):
        _, head, body, line = node
        init, cond, step = (head + [[], [], []])[:3]
        runs_once = len(head) > 3  # do ... while
        saved, path, before = dict(self.env), self.path, state
        name, values, known = self._loop_values(init, cond, step)
        if init and name is None:
            state = self._simple(init, line, state, guards, tags, weak)
        if body and values != []:
            lockstep = self._barrier_in(body)
            limit = _MAX_PASSES[min(len(path), len(_MAX_PASSES) - 1)]
            exits = self._fact(body, "exit", _has_exit)
            by_pass = lockstep or exits or self._fact(body, "simd", lambda n: _has_barrier(n, {"simdgroup_barrier"}))
            if values is None:
                passes = [(None, not lockstep and exits, False)] * (2 if lockstep else 1)
            elif by_pass and (lockstep or len(values) <= limit):
                passes = self._passes(values, line, limit)
            else:  # each thread runs this at its own pace; the values are tried per thread
                symbol = f"v_{len(self.loops)}"
                self.loops[symbol] = values
                passes = [(symbol, by_pass, False)]  # with exits this is only an approximation
            gone, held, skipped = len(self.gone), len(self.held), [] if runs_once else before
            self.rest.append(("loop", lockstep))
            for number, (value, unsure, gap) in enumerate(passes):
                if name is not None:
                    self.env.pop(name, None)
                    if value is not None:
                        self.env[name] = str(value)
                if len(passes) > 1:
                    self.path = (*path, number)
                unsure = weak or unsure or not known and value is not None
                state = self._reads(cond, [] if gap else state, guards, tags, unsure)
                state = self._node(body, state, guards, tags, unsure)
                flow, self.flow = self.flow, None
                self.gone = self.gone[:gone] + tuple(e for e in self.gone[gone:] if e[0] != "continue")
                state = self._release(("continue",), state, held)
                if flow in ("break", "return"):
                    self.flow = "return" if flow == "return" else None
                    break
                if values is None and lockstep:  # the loop may end here, or may not have run at all
                    skipped = _union(skipped, state)
            if values is None and lockstep and not self.flow:
                state = _union(state, [_changed(a, weak=True) for a in skipped])
            self.rest.pop()
            returned = [e for e in self.gone[gone:] if e[0] == "return"]
            if any(re.search(r"\bv_\d", x) for e in returned for x in e[1]):  # it depends on the thread's iteration
                returned = [("return", (), e[2], True, 0) for e in returned]
            self.gone = self.gone[:gone] + tuple(returned)
            state = self._release(("break",), state, held)
        self.env, self.path = saved, path
        return state

    def _passes(self, values, line, limit):
        """``(value, not certain, after a gap)`` of the iterations to walk one by one."""
        if len(values) <= limit:
            return [(v, False, False) for v in values]
        self._undecided("(loop)", line, f"{limit} of {len(values)} iterations checked")
        half = limit // 2
        return [(v, False, False) for v in values[:half]] + [(v, False, i == 0) for i, v in enumerate(values[-half:])]

    def _loop_values(self, init, cond, step):
        """``(variable, values, they are in the source)`` of a counted loop; values is None when unknown."""
        words = [t for t, _ in init]
        if "=" not in words or words.index("=") < 1:
            return None, None, True
        at = words.index("=")
        name = words[at - 1]
        # A signed counter may go below zero and the test decides the last iteration; an unsigned one wraps,
        # which the model does not follow, so the walk stops there.
        unsigned = any(w in ("uchar", "ushort", "uint", "ulong", "size_t", "unsigned",
                             "uint8_t", "uint16_t", "uint32_t", "uint64_t") for w in words[:at - 1])
        try:
            start = self._source(_split(init[at + 1:])[0])
            if name not in [t for t, _ in cond]:
                return name, None, True
            env, self.env = self.env, {**self.env, name: "v_i"}
            try:
                test = self._source(cond)
                nxt = self._source(_step_expression(step, name))
            finally:
                self.env = env
        except _Unresolved:
            return name, None, True
        if (_symbols(start) | _symbols(test) | _symbols(nxt)) - {"v_i"} - _uniform_symbols(f"{start} {test} {nxt}"):
            return name, None, True
        self._settle(test, loop=True)
        self._settle(f"{start} {nxt}")
        fixed = dict(self.setting)
        check, advance = (_compile(s, ["v_i", *fixed], _minus) for s in (test, nxt))
        values = []
        try:
            value = _compile(start, list(fixed), _minus)(*fixed.values())
            while check(value, *fixed.values()):
                values.append(value)
                if len(values) > _MAX_LOOP:
                    return name, None, True
                value = advance(value, *fixed.values())
                if unsigned and value < 0:
                    break
        except ArithmeticError:
            return name, None, True
        return name, values, not _uniform_symbols(f"{start} {nxt}")

    # -- simple statements

    def _simple(self, toks, line, state, guards, tags, weak):
        if not toks:
            return state
        words = [t for t, _ in toks]
        if words[0] in ("break", "continue"):
            self._leave(words[0], tags)
            return state
        if words[0] in ("case", "default", "using", "typedef"):
            return state
        for i, word in enumerate(words):
            if i + 1 < len(words) and words[i + 1] == "(":
                if word in self.kernel["macros"]:
                    self._undecided("(macro)", toks[i][1], f"{word} is not expanded")
                if word in ("threadgroup_barrier", "simdgroup_barrier") or word in self.barrier_fns:
                    return self._barrier(word, words[i + 2:_match(toks, i + 1)], toks[i][1], state, guards, tags, weak)
        state = self._reads(toks, state, guards, tags, weak)
        if words[0] == "return":
            self._leave("return", tags)
        else:
            self._declare(toks, line)
        return state

    def _barrier(self, word, flags, line, state, guards, tags, weak):
        left = self._after_exits(guards, tags, weak)
        if left is None:
            return state
        guards, tags, weak = left
        try:
            here = self._who(guards)
        except (ArithmeticError, TypeError):
            here = range(self.threads)
        if not here:
            return state
        orders = "mem_threadgroup" in flags
        if word == "simdgroup_barrier":  # it orders the SIMD-groups whose threads run it
            return [_changed(a, simd_synced=(*(a.simd_synced or ()), (guards, tags))) for a in state] if orders and not weak else state
        self.barriers.setdefault(line, set()).add(guards)
        if len(here) < self.threads:
            if _uniform_symbols(" ".join(guards)):
                self.invalid = True
            else:
                self._undecided("(barrier)", line, f"only {len(here)} of {self.threads} threads reach it")
        if orders or word in self.barrier_fns:
            return []
        return [_changed(a, device_barrier=True) for a in state]

    def _reads(self, toks, state, guards, tags, weak):
        """Add the accesses of one statement or condition: its reads, then its writes."""
        words = [t for t, _ in toks]
        if words and _declares_array(words):
            return state
        left = self._after_exits(guards, tags, weak)
        if left is None:
            return state
        guards, tags, weak = left
        found, late = [], len(words)
        for stop in ("?", "&&", "||"):
            if stop in words:
                late = min(late, words.index(stop))
        for i, word in enumerate(words):
            info = self.arrays.get(word)
            if info is None or (i and words[i - 1] in (".", "->", "::")):
                continue
            line = toks[i][1]
            if info["atomic"]:
                continue
            j, index = i + 1, []
            while j < len(words) and words[j] == "[":
                k = _match(toks, j)
                index.append(toks[j + 1:k])
                j = k + 1
            if (i and words[i - 1] == "&" and (i < 2 or words[i - 2] in ("(", ",", "=", "return"))) \
                    or len(index) != len(info["dims"]) * (not info["scalar"]):
                self._undecided(word, line, "used as a pointer")
                continue
            field = ""
            while j + 1 < len(words) and words[j] == ".":
                field, j = field + "." + words[j + 1], j + 2
            after = words[j] if j < len(words) else None
            before = words[i - 1] if i else None
            write = after in _ASSIGN or after in ("++", "--") or before in ("++", "--")
            try:
                source = tuple(self._source(part) for part in index)
            except _Unresolved as exc:
                self._undecided(word, line, f"index needs {exc}")
                continue
            base = {"array": word, "index": source, "field": field, "guards": guards, "tags": tags,
                    "line": line, "weak": weak or i > late}
            if not write or after != "=":
                found.append(_Access(write=False, **base))
            if write:
                uniform = False
                if after == "=":
                    try:
                        value = self._source(toks[j + 1:])
                        uniform = _symbols(value) == _uniform_symbols(value)
                    except _Unresolved:
                        pass
                found.append(_Access(write=True, uniform_rhs=uniform, **base))
        for access in sorted(found, key=lambda a: a.write):
            self.accesses.setdefault(access.key(), access)
            for old in [] if self.quiet else [*state, access]:
                if old.array == access.array and (old.write or access.write):
                    self._pair(old, access)
            state = _union(state, [access])
        if len(state) > _MAX_OPEN:
            self._undecided("(kernel)", state[0].line, f"over {_MAX_OPEN} accesses without a barrier; the oldest are dropped")
            state = state[-_MAX_OPEN:]
        return state

    def _after_exits(self, guards, tags, weak, gone=None):
        """The conditions of code that some threads no longer reach; None when all have left."""
        for _, exprs, exit_tags, unsure, _ in self.gone if gone is None else gone:
            if any((src, not value) in tags for src, value in exit_tags):
                continue  # the other side of the condition
            open_tags = [t for t in exit_tags if t not in tags]
            if unsure or len(open_tags) + bool(exprs) > 1:
                weak = True
            elif open_tags:
                tags += ((open_tags[0][0], not open_tags[0][1]),)
            elif exprs:
                guards += (f"(not ({' and '.join(exprs)}))",)
            else:
                return None
        return guards, tags, weak

    def _undecided(self, array, line, why):
        self.undecided.setdefault((array, line), why)

    # -- conflicts

    def _pair(self, old, new):
        key = (old.array, old.line, new.line, old.write, new.write)
        if self.races.get(key, {}).get("certain") or (old.key(), new.key()) in self.seen:
            return
        self.seen.add((old.key(), new.key()))
        if old.field and new.field and old.field != new.field:
            return
        if any((src, not value) in new.tags for src, value in old.tags):
            return  # the two sides of one condition
        try:
            hit = self._conflict(old, new)
        except (_Unresolved, ArithmeticError, TypeError) as exc:
            self._undecided(new.array, new.line, f"cannot evaluate: {exc}")
            return
        if hit is None:
            values = _uniform_symbols(" ".join(old.index + new.index))
            if values and old.index != new.index:  # another value could still bring the two together
                names = ", ".join(sorted(self.names.get(v, v) for v in values))
                self._undecided(new.array, new.line, f"index uses {names}, and only a few values were tried")
            return
        element, first, second = hit
        lanes = first // SIMD_WIDTH == second // SIMD_WIDTH
        wide = max(first, second) >= self.sure
        kind = "WAW" if old.write and new.write else "RAW" if old.write else "WAR"
        unknown = bool(_uniform_symbols(" ".join(old.index + new.index + old.guards + new.guards)))
        weak = old.weak or new.weak or unknown or bool(old.device_barrier)
        same_value = kind == "WAW" and old.uniform_rhs and new.uniform_rhs
        certain = not (weak or same_value or lanes or wide)
        if key in self.races and not certain:
            return
        self.races[key] = {
            "kind": kind, "array": old.array, "lines": [old.line, new.line], "element": list(element),
            "threads": [first, second], "certain": certain,
            "when": [("" if v else "not ") + _pretty(s) for s, v in dict.fromkeys(old.tags + new.tags)],
            "note": ("both write one uniform value" if same_value else
                     "the barrier between them does not name mem_threadgroup" if old.device_barrier else
                     "a condition or value here is not in the source" if weak else
                     "both threads are in one SIMD-group, whose lanes run in step on Apple GPUs, but MSL does not "
                     "promise that" if lanes else
                     f"this needs more than {self.sure} threads per threadgroup; give the real count with --threads"
                     if wide else None)}

    def _conflict(self, old, new):
        used = _symbols(" ".join(old.index + new.index + old.guards + new.guards))
        free = sorted(s for s in used if s.startswith("u_") and s not in self.setting)
        if len(free) > 3:
            raise _Unresolved("more than three values that are not in the source")
        other = None  # a conflict inside one SIMD-group, or one that needs many threads
        synced = [self._who(guards) for guards, tags in old.simd_synced or () if all(t in new.tags for t in tags)]
        sure = self.sure
        for values in product(_TRIED, repeat=len(free)):
            setting = {**self.setting, **dict(zip(free, values))} if free else self.setting
            one, two = self._owners(old, setting), self._owners(new, setting)
            small, large = (one, two) if len(one) <= len(two) else (two, one)
            for element in small:
                if element not in large:
                    continue
                la = one[element]
                lb = two[element]
                a0, b0 = la[0], lb[0]
                ga, gb = a0 // SIMD_WIDTH, b0 // SIMD_WIDTH
                # Certain cross-SIMD conflict (lexicographically first (a, b) with
                # a // SIMD_WIDTH != b // SIMD_WIDTH and max(a, b) < sure) in O(log T).
                if a0 < sure and b0 < sure:
                    if ga != gb:
                        return element, a0, b0
                    b1 = _first_other_simd(lb)
                    if b1 is not None and b1 < sure:
                        return element, a0, b1
                    a1 = _first_other_simd(la)
                    if a1 is not None and a1 < sure:
                        return element, a1, b0
                if other is None:
                    if ga != gb:
                        other = (element, a0, b0)
                    elif not synced:
                        if b0 != a0:
                            other = (element, a0, b0)
                        elif len(lb) > 1:
                            other = (element, a0, lb[1])
                        elif len(la) > 1:
                            other = (element, la[1], b0)
                    else:
                        for a in la:
                            ga_i = a // SIMD_WIDTH
                            for b in lb:
                                if ga_i != b // SIMD_WIDTH or (a != b and not any(a in s and b in s for s in synced)):
                                    other = (element, a, b)
                                    break
                            if other is not None:
                                break
        return other

    def _owners(self, access, setting):
        """``{element: threads that touch it}`` for one setting of the values that are not in the source."""
        source = " ".join(access.index + access.guards)
        syms = _symbols(source)
        fixed = tuple(sorted((k, v) for k, v in setting.items() if k in syms))
        private = tuple(sorted(s for s in syms if s.startswith("v_")))
        ranges = tuple(tuple(self.loops[s]) for s in private)
        key = (access.index, access.guards, self.threads, fixed, ranges)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        size = self.threads
        for r in ranges:
            size *= len(r)
        if size > _MAX_EVALS:
            raise _Unresolved("too many loop values")
        index_src = f"({' '.join(s + ',' for s in access.index)})"
        fixed_names = tuple(k for k, _ in fixed)
        fixed_vals = tuple(v for _, v in fixed)
        if not private and "T" not in syms:
            if self.threads <= 0:
                out = {}
            else:
                guard_src = " and ".join(access.guards)
                if not guard_src or _compile(guard_src, fixed_names)(*fixed_vals):
                    elem = _compile(index_src, fixed_names)(*fixed_vals)
                    out = {elem: list(range(self.threads))}
                else:
                    out = {}
            self.cache[key] = out
            return out
        # Hoist the leading prefix of guards that do not depend on private loop vars;
        # preserving left-to-right short-circuit and exception semantics.
        t_guards, v_guards = [], []
        seen_private = False
        for g in access.guards:
            if not seen_private and ("v_" in g and _PRIVATE_RE.search(g)):
                seen_private = True
            (v_guards if seen_private else t_guards).append(g)
        t_guard_src = " and ".join(t_guards)
        v_guard_src = " and ".join(v_guards)
        runner = _compile_owners_runner(index_src, t_guard_src, v_guard_src, private, fixed_names)
        if private:
            out = runner(self.threads, ranges, *fixed_vals)
        else:
            out = runner(self.threads, *fixed_vals)
        self.cache[key] = out
        return out

    def fits(self, count):
        """``(every decided index is in bounds and every barrier is reached, some index depends on the thread)``."""
        threads, self.threads = self.threads, count
        try:
            varies = False
            for access in self.accesses.values():
                dims = self.arrays[access.array]["dims"]
                if access.weak or not any(dims) or _uniform_symbols(" ".join(access.index + access.guards)):
                    continue
                varies = varies or "T" in _symbols(" ".join(access.index))
                try:
                    owners = self._owners(access, {})
                except (_Unresolved, ArithmeticError, TypeError):
                    continue
                if len(dims) == 1:
                    d0 = dims[0]
                    if d0 is not None:
                        for element in owners:
                            if not 0 <= element[0] < d0:
                                return False, varies
                elif len(dims) == 2:
                    d0, d1 = dims
                    for element in owners:
                        if (d0 is not None and not 0 <= element[0] < d0) or (
                            d1 is not None and not 0 <= element[1] < d1
                        ):
                            return False, varies
                elif any(d is not None and not 0 <= i < d for element in owners for i, d in zip(element, dims)):
                    return False, varies
            for reached in self.barriers.values():
                for guards in reached:
                    if not _uniform_symbols(" ".join(guards)) and len(self._who(guards)) < count:
                        return False, varies
            return True, varies
        except (ArithmeticError, TypeError):
            return True, varies
        finally:
            self.threads = threads


def _fall_through(arms, line):
    """What a thread that enters at each arm of a switch runs: that arm and the next ones up to an exit."""
    for i in range(len(arms)):
        run = []
        for _, part in arms[i:]:
            run += part
            if part and _leaves(part[-1]):
                break
        yield "block", run, line


def _changed(access, **fields):
    """A copy of ``access`` with other field values."""
    return _Access(**{**{k: getattr(access, k) for k in _Access.__slots__}, **fields})


def _tagged(state, tags):
    return [_changed(a, tags=tuple(dict.fromkeys(a.tags + tags))) for a in state] if tags else state


def _union(state, more):
    known = {a.key() for a in state}
    return state + [a for a in more if a.key() not in known]


def _declares_array(words):
    """True for ``threadgroup float a[N * 4]``, False for a pointer or a reference."""
    if words[0] != "threadgroup":
        return False
    head = words[:next((i for i, w in enumerate(words) if w in ("[", "=", ",")), len(words))]
    return "*" not in head and "&" not in head


@lru_cache(maxsize=1 << 16)
def _uniform_symbols(src):
    return frozenset(s for s in _symbols(src) if s.startswith("u_"))


def _pretty(src):
    return "(" + re.sub(r"\bu_(\w+)", r"\1", src.split(" @")[0]) + ")"


def _strip_parens(toks):
    while toks and toks[0][0] == "(" and _match(toks, 0) == len(toks) - 1:
        toks = toks[1:-1]
    return toks


def _top_level(toks):
    depth, out = 0, []
    for t, _ in toks:
        depth += (t in _OPEN) - (t in _CLOSE)
        if not depth:
            out.append(t)
    return out


def _step_expression(step, name):
    words = [t for t, _ in step]
    line = step[0][1] if step else 0
    if name in words and ("++" in words or "--" in words) and len(words) == 2:
        return [(name, line), ("+" if "++" in words else "-", line), ("1", line)]
    if len(words) > 2 and words[0] == name and words[1] in _ASSIGN:
        rest = [("(", line), *step[2:], (")", line)]
        return rest if words[1] == "=" else [(name, line), (words[1][:-1], line), *rest]
    raise _Unresolved(f"loop step of {name}")


def _mutated(toks):
    """Names that are assigned again after their declaration."""
    out, words = set(), [t for t, _ in toks]
    for i, word in enumerate(words):
        if not re.match(r"[A-Za-z_]", word):
            continue
        after = words[i + 1] if i + 1 < len(words) else ""
        before = words[i - 1] if i else ""
        if after in ("++", "--") or before in ("++", "--") or (after in _ASSIGN and after != "="):
            out.add(word)
        elif after == "=" and not re.match(r"[A-Za-z_>&*,]", before):
            out.add(word)
        elif after == "=" and before == ",":  # a second declarator or a comma expression
            j = i
            while j and words[j] not in (";", "{", "}"):
                j -= 1
            if words[j + 2:j + 3] in (["="], ["+="]):
                out.add(word)
    return out


def _leaves(node, words=("return", "continue", "break")):
    """True when a branch always ends in one of ``words``."""
    if node is None:
        return False
    if node[0] == "block":
        return bool(node[1]) and _leaves(node[1][-1], words)
    return node[0] == "simple" and bool(node[1]) and node[1][0][0] in words


def _words(node):
    """Every token of a node, its conditions included."""
    if node is None:
        return
    if node[0] == "simple":
        yield from (t for t, _ in node[1])
    elif node[0] == "block":
        for child in node[1]:
            yield from _words(child)
    else:
        heads = node[1] if node[0] == "for" else [node[1]]
        yield from (t for head in heads for t, _ in head)
        for child in node[2:4] if node[0] == "if" else node[2:3]:
            yield from _words(child)


def _arrays_named(params, body):
    """Names of the threadgroup variables of a kernel."""
    out = set()
    for toks in (params, body):
        words = [t for t, _ in toks]
        for i, word in enumerate(words):
            if word == "threadgroup":
                end = next((j for j in range(i, len(words)) if words[j] in (";", "=", "[[")), len(words))
                out.update(w for w in words[i + 1:end] if re.match(r"[A-Za-z_]", w))
    return out


def _has_exit(node, words=("return", "break", "continue")):
    """True when ``node`` holds an exit from the loop around it."""
    if node is None:
        return False
    if node[0] == "simple":
        return bool(node[1]) and node[1][0][0] in words
    if node[0] == "for":
        return _has_exit(node[2], ("return",))
    if node[0] == "switch":
        return _has_exit(node[2], tuple(w for w in words if w != "break"))
    return any(_has_exit(child, words) for child in (node[1] if node[0] == "block" else node[2:4]))


def _has_barrier(node, barrier_fns):
    if node is None:
        return False
    if node[0] == "simple":
        return any(t == "threadgroup_barrier" or t in barrier_fns for t, _ in node[1])
    children = {"block": lambda: node[1], "if": lambda: node[2:4], "for": lambda: node[2:3],
                "switch": lambda: node[2:3]}[node[0]]()
    return any(_has_barrier(child, barrier_fns) for child in children)


# --- file level -------------------------------------------------------------


def _constants(toks):
    """File-scope ``constant int NAME = 4;`` values."""
    env, depth, start = {}, 0, 0
    for i, (tok, _) in enumerate(toks):
        depth += (tok in _OPEN) - (tok in _CLOSE)
        if depth or tok not in (";", "}"):
            continue
        words = [t for t, _ in toks[start:i]]
        if tok == ";" and "=" in words and ("constant" in words or "constexpr" in words or "const" in words) \
                and "[[" not in words and "[" not in words:
            at = words.index("=")
            try:
                value = _Expr(toks[start + at + 1:i], env).source()
                if not _symbols(value):
                    env[words[at - 1]] = value
            except _Unresolved:
                pass
        start = i + 1
    return env


def _functions(toks):
    """``(name, params, body, line, is_kernel)`` of every function with a body."""
    i = 0
    while i < len(toks):
        if toks[i][0] == "(" and i and re.match(r"[A-Za-z_]", toks[i - 1][0]):
            close = _match(toks, i)
            j = close + 1
            while j < len(toks) and (toks[j][0] in ("const", "thread", "device", "constant") or toks[j][0] == "[["):
                j = _match(toks, j) + 1 if toks[j][0] == "[[" else j + 1
            if j < len(toks) and toks[j][0] == "{":
                end = _match(toks, j)
                k = i - 1
                while k and toks[k - 1][0] not in (";", "}", "{"):
                    k -= 1
                head = [t for t, _ in toks[k:i - 1]]
                yield toks[i - 1][0], toks[i + 1:close], toks[j + 1:end], toks[i - 1][1], "kernel" in head, toks[k:i - 1]
                i = end
            else:
                i = close
        i += 1


def lint_source(text, *, threads=None, defines=None, name="<source>"):
    """Lint every kernel of one MSL source."""
    text, macros, function_macros, skipped = _preprocess(text, defines or {})
    try:
        toks = _expand(_tokens(text), macros, function_macros)
        constants = _constants(toks)
        functions = list(_functions(toks))
        barrier_fns = {f[0] for f in functions if not f[4] and any(t == "threadgroup_barrier" for t, _ in f[2])}
        kernels = [_lint_kernel(f, threads, constants, barrier_fns, set(function_macros)) for f in functions if f[4]]
    except (RecursionError, SyntaxError, MemoryError) as exc:  # raised by Python on absurdly deep source
        raise LintError(f"{name}: nested too deeply to read ({type(exc).__name__})") from None
    except IndexError:
        raise LintError(f"{name}: the source ends inside a statement") from None
    findings = [dict(f, kernel=k["kernel"]) for k in kernels for f in k["findings"]]
    return {"schema": SCHEMA, "file": name, "kernels": kernels, "findings": findings, "skipped": skipped,
            "prov": {"races": "modeled", "threadgroup_bytes": "modeled",
                     "note": "read from source; the compiler may drop or merge arrays"},
            "ok": not any(f["severity"] == "error" for f in findings)}


def _lint_kernel(function, threads, constants, barrier_fns, macros):
    name, params, body, line, _, head = function
    words = [t for t, _ in head]
    cap = MAX_THREADS
    if "max_total_threads_per_threadgroup" in words:
        at = words.index("max_total_threads_per_threadgroup") + 2
        if words[at].rstrip("uU").isdigit():
            cap = int(words[at].rstrip("uU"))
    kernel = {"params": params, "body": body, "ast": _parse_block(body, 0, len(body)),
              "text": " ".join(t for t, _ in body), "macros": macros, "mutated": _mutated(body),
              "matters": _arrays_named(params, body) | barrier_fns | macros | {"threadgroup_barrier", "simdgroup_barrier"},
              "facts": {}}
    cache, basis = {}, "given"
    if not threads:
        threads, basis = _infer(kernel, cap, constants, barrier_fns, cache)
    walks, combinations_left = _walks(kernel, threads, constants, barrier_fns, given=basis == "given", cache=cache)
    undecided = {}
    if combinations_left:
        undecided["(values)", line] = f"{len(walks)} combinations of buffer values checked, {combinations_left} not"
    if all(w.invalid for w in walks):
        undecided["(barrier)", line] = "some threads never reach a barrier with any of the buffer values tried"
    walks = [w for w in walks if not w.invalid] or walks[:1]
    arrays, barriers, decided = {}, set(), set()
    for walk in walks:
        arrays.update(walk.arrays)
        barriers.update(walk.barriers)
        decided.update((a.array, a.line, a.write, a.field) for a in walk.accesses.values())
        for key, why in walk.undecided.items():
            undecided.setdefault(key, why)
    races = _join(walks)
    findings = []
    for race in races:
        first, second = race["lines"]
        a, b = race["threads"]
        where = race["array"] + "".join(f"[{i}]" for i in race["element"])
        verbs = {"WAR": ("reads", "writes"), "RAW": ("writes", "reads"), "WAW": ("writes", "also writes")}[race["kind"]]
        detail = (f"{race['kind']} race on {where}: thread {a} {verbs[0]} it at line {first}, thread {b} {verbs[1]} it at "
                  f"line {second}, with no threadgroup barrier between them")
        if race["when"]:
            detail += f" (when {' and '.join(race['when'])})"
        if race["note"]:
            detail += f"; {race['note']}"
        findings.append({"kind": "threadgroup-race", "severity": "error" if race["certain"] else "warning",
                         "line": second, "detail": detail})
    sizes = {k: v["bytes"] for k, v in arrays.items() if not v["host"]}
    known = sum(v for v in sizes.values() if v is not None)
    unknown = sorted(k for k, v in arrays.items() if v["bytes"] is None)
    prefix = "at least " if unknown else ""
    if known > DEVICE_LIMIT_BYTES:
        findings.append({"kind": "threadgroup-limit", "severity": "error", "line": line,
                         "detail": f"{prefix}{known:,} B of threadgroup memory; an M5 Max allows {DEVICE_LIMIT_BYTES:,} B"})
    elif known > OCCUPANCY_BYTES:
        findings.append({"kind": "threadgroup-occupancy", "severity": "warning", "line": line,
                         "detail": f"{prefix}{known:,} B of threadgroup memory is over {OCCUPANCY_BYTES:,} B: fewer "
                                   "threadgroups may fit on a GPU core at once; compare a smaller tile in a whole decode"})
    return {"kernel": name, "line": line,
            "threads": {"count": threads, "basis": basis},
            "threadgroup_memory": {"bytes": known, "arrays": sizes, "unknown": unknown},
            "barriers": len(barriers), "accesses_decided": len(decided),
            "undecided": [{"array": a, "line": n, "why": why} for (a, n), why in sorted(undecided.items(),
                                                                                       key=lambda kv: kv[0][1])],
            "races": races, "findings": findings}


def _settings(wanted):
    """Settings of the buffer values, the ones that change the fewest values from 1 first."""
    for count in range(len(wanted) + 1):
        for names in combinations(sorted(wanted), count):
            for values in product(*(wanted[n][1:] for n in names)):
                yield tuple(sorted({**dict.fromkeys(wanted, 1), **dict(zip(names, values))}.items()))


def _walks(kernel, threads, constants, barrier_fns, limit=_MAX_WALKS, **options):
    """``(walks, settings left out)``: one walk for each setting of the buffer values that conditions use.

    A walk finds out which values matter as it goes, so the list grows until no setting is new.
    """
    wanted, tried, walks = {}, set(), []
    while len(walks) < limit:
        setting = next((s for s in _settings(wanted) if s not in tried), None)
        if setting is None:
            return walks, 0
        walk = _Walker(kernel, threads, constants, barrier_fns, setting=setting, **options).run()
        full = tuple(sorted(walk.setting.items()))
        if full == setting or full not in tried:
            walks.append(walk)
        tried |= {setting, full}
        for name, values in walk.wanted.items():
            known = wanted.setdefault(name, [])
            known.extend(v for v in values if v not in known)
    return walks, max(0, prod(map(len, wanted.values())) - len(walks))


def _join(walks):
    """The races of all walks. One that needs certain buffer values names them."""
    joined, names = {}, {}
    for walk in walks:
        names.update(walk.names)
        for key, race in walk.races.items():
            best, found = joined.get(key, (None, []))
            if best is None or race["certain"] > best["certain"]:
                best, found = race, []
            if race["certain"] == best["certain"]:
                found.append(walk.setting)
            joined[key] = best, found
    out = []
    for race, found in joined.values():
        when = list(race["when"])
        for symbol in sorted({s for walk in walks for s in walk.setting}):
            tried = {walk.setting[symbol] for walk in walks if symbol in walk.setting}
            seen = {setting[symbol] for setting in found if symbol in setting}
            if seen and seen != tried:
                few = [*map(str, sorted(seen)[:3]), *(["another tried value"] if len(seen) > 3 else [])]
                when.append(f"{names.get(symbol, symbol)} is {' or '.join(few)}")
        out.append({**race, "when": when})
    return out


def _infer(kernel, cap, constants, barrier_fns, cache):
    """``(threads, basis)``: the largest threadgroup whose indices all stay inside their arrays."""
    fallback = None
    counts = [c for c in (1024, 512, 256, 128, 64, 32) if c <= cap or c == 32]
    walks, _ = _walks(kernel, counts[0], constants, barrier_fns, limit=4, cache=cache, quiet=True)
    for count in counts:
        results = [walk.fits(count) for walk in walks]
        fits, varies = all(f for f, _ in results), any(v for _, v in results)
        if fits and varies:
            return count, "largest that keeps every index in bounds"
        if fits and count <= DEFAULT_THREADS and fallback is None:
            fallback = count
    return fallback or min(cap, DEFAULT_THREADS), "default"


def lint_profile(doc, name="<profile>"):
    """Threadgroup memory of a metal-xray ``dispatch-profile`` receipt, with each kernel's GPU share."""
    rows = doc.get("kernels") if isinstance(doc, dict) else None
    if not isinstance(rows, list):
        raise LintError(f"{name}: no kernels list; expected a metal-xray dispatch-profile receipt")
    findings, kernels = [], []
    for row in rows:
        size = row.get("static_tg_bytes") if isinstance(row, dict) else None
        if isinstance(size, bool) or not isinstance(size, (int, float)):
            continue
        share = row.get("share_pct")
        kernels.append({"kernel": str(row.get("name")), "threadgroup_memory": {"bytes": size}, "gpu_share_pct": share})
        if size > OCCUPANCY_BYTES:
            over = size > DEVICE_LIMIT_BYTES
            limit = DEVICE_LIMIT_BYTES if over else OCCUPANCY_BYTES
            findings.append({"kind": "threadgroup-limit" if over else "threadgroup-occupancy",
                             "severity": "error" if over else "warning", "kernel": str(row.get("name")), "line": None,
                             "detail": f"{size:,} B of threadgroup memory is over {limit:,} B"
                                       + (f"; the kernel is {share:g}% of GPU time" if isinstance(share, (int, float)) else "")})
    if not kernels:
        raise LintError(f"{name}: nothing to check. No kernel has static_tg_bytes, its threadgroup memory")
    return {"schema": SCHEMA, "file": name, "kernels": kernels, "findings": findings,
            "prov": {"threadgroup_bytes": "measured"}, "ok": not any(f["severity"] == "error" for f in findings)}


def inspect(path, *, threads=None, defines=None):
    """Lint a Metal source file, or a metal-xray dispatch-profile receipt (``.json``)."""
    import json

    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".json":
        try:
            return lint_profile(json.loads(text), str(path))
        except json.JSONDecodeError as exc:
            raise LintError(f"{path}: {exc}") from None
    if threads is not None and (threads < 1 or threads > MAX_THREADS):
        raise LintError(f"--threads must be 1 to {MAX_THREADS}")
    report = lint_source(text, threads=threads, defines=defines, name=str(path))
    if not report["kernels"]:
        raise LintError(f"{path}: no kernel functions found")
    return report


def describe(report):
    kernels = report["kernels"]
    undecided = sum(len(k.get("undecided", ())) for k in kernels)
    errors = sum(f["severity"] == "error" for f in report["findings"])
    warnings = len(report["findings"]) - errors
    lines = [f"{report['file']}: {len(kernels)} kernels, {errors} errors, {warnings} warnings"
             + (f", {undecided} accesses not decided" if undecided else "")]
    for f in report["findings"]:
        at = f":{f['line']}" if f["line"] else ""
        lines.append(f"  {f['severity']} {f['kernel']}{at}: {f['detail']}")
    if undecided:
        lines.append("  Accesses that were not decided can still race. --json lists each one and why.")
    if report.get("skipped"):
        names = ", ".join(dict.fromkeys(b["condition"] for b in report["skipped"]))
        lines.append(f"  Not read, because the name is not defined (set it with -D): {names}")
    return "\n".join(lines)
