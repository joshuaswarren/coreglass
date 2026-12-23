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
one. In any other loop each thread may be at another iteration.

What it cannot evaluate, it reports as undecided. A clean result covers the decided accesses
only: pointers into an array, calls that take one, and indices read from buffers are not followed.
"""

import re
from itertools import product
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
_UNKNOWN_TRIPS = 4    # iterations tried for a loop whose bound comes from a buffer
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
        return ("for", [[], toks[k + 2:j], []], body, line), j + 2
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
            if op in ("/", "-"):
                left = f"{'_div' if op == '/' else '_sub'}({left}, {right})"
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
            return "u_" + re.sub(r"\W", "_", tok)
        return value


_UNIFORM = "<uniform>"  # one value per threadgroup, not in the source


def _number(tok):
    if tok[:2] in ("0x", "0X"):
        return str(int(tok.rstrip("uUlL"), 16))
    body = tok.rstrip("fFhHuUlL")
    return repr(float(body)) if re.search(r"[.eE]", body) or tok[-1] in "fFhH" else str(int(body))


def _div(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a / b
    return a // b


def _minus(a, b):
    return a - b


def _sub(a, b):
    """Thread positions are unsigned, so a negative result wraps in the kernel and is not evaluated."""
    if a < b and not isinstance(a, float) and not isinstance(b, float):
        raise ArithmeticError("a subtraction below zero")
    return a - b


def _symbols(src):
    return set(re.findall(r"\b(?:T|[uv]_\w+)\b", src))


def _compile(src, names, minus=_sub):
    return eval(f"lambda {', '.join(names)}: {src}", {"_div": _div, "_sub": minus, "min": min, "max": max})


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
    """Walks one kernel body with a fixed thread count and collects races between barriers."""

    def __init__(self, kernel, threads, constants, barrier_fns, given=False):
        self.kernel, self.threads, self.barrier_fns = kernel, threads, barrier_fns
        self.sure = threads if given else SURE_THREADS
        self.env = dict(constants)
        self.arrays = {}       # name -> {"dims": [int|None], "line": n, "bytes": n|None}
        self.loops = {}        # symbol -> values, of the loops that threads run at their own pace
        self.path = ()         # iteration of every enclosing loop that is walked pass by pass
        self.flow = None       # "break", "continue" or "return" once the walked path left the block
        self.gone = ()         # (exit, conditions, uniform tags, weak): threads that left on the way here
        self.rest = []         # per enclosing block or loop: can a barrier still follow?
        self.seen, self.races, self.undecided, self.accesses = set(), {}, {}, {}
        self.barrier_lines = set()
        self.mutated = _mutated(kernel["body"])
        self._maps = {}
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
        return _Expr(toks, self.env).source()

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

    # -- walk: ``state`` is the list of accesses since the last barrier

    def run(self):
        self._block(self.kernel["ast"], [], (), (), False)
        return self

    def _block(self, stmts, state, guards, tags, weak):
        saved = dict(self.env)
        for i, node in enumerate(stmts):
            self.rest.append(("block", any(_has_barrier(n, self.barrier_fns) for n in stmts[i + 1:])))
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

    def _under(self, count, exprs, tags, weak):
        """The exits recorded after the first ``count`` happened under these conditions. ``self.flow`` is one more."""
        inside = list(self.gone[count:])
        if self.flow:
            inside.append((self.flow, (), (), False))
        self.gone = self.gone[:count] + tuple((kind, exprs + e, tags + t, weak or w) for kind, e, t, w in inside)

    def _fixed(self, cond):
        """True or False for a condition that is the same for every thread and known here, else None."""
        try:
            source = self._source(cond)
            return None if _symbols(source) else bool(_constant(source))
        except (_Unresolved, ArithmeticError):
            return None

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
        fixed = self._fixed(cond)
        if fixed is not None:
            branch = then if fixed else other
            return self._node(branch, state, guards, tags, weak) if branch else state
        together = any(_has_barrier(b, self.barrier_fns) or self._exits_together(b) for b in (then, other))
        together = line if together else None
        sides, exits = [], []
        for branch, polarity in ((then, True), (other, False)):
            more, more_tags, more_weak = self._guard(cond, polarity, together)
            # without a barrier some threads can be on one side while others are on the other,
            # so the second side starts from what the first one left open
            before = list(state if together or not sides else sides[-1][0])
            count = len(self.gone)
            after = (self._node(branch, before, guards + more, tags + more_tags, weak or more_weak)
                     if branch else before)
            self._under(count, more, more_tags, more_weak)
            exits.append(self.flow)
            self.flow = None
            if not (together and exits[-1] == "return"):  # nothing follows a return
                sides.append((after, more_tags if together else ()))
        if all(exits):
            self.flow = exits[0] if exits[0] == exits[1] else "mixed"
        return self._merge(sides)

    @staticmethod
    def _merge(sides):
        """Accesses that are still open after either side. One that a barrier closed on the other side is
        open only under the condition of its own."""
        keys = [{a.key() for a in state} for state, _ in sides]
        merged = {}
        for i, (state, tags) in enumerate(sides):
            for access in state:
                if tags and not all(access.key() in k for j, k in enumerate(keys) if j != i):
                    access = _changed(access, tags=tuple(dict.fromkeys(access.tags + tags)))
                merged.setdefault(access.key(), access)
        return list(merged.values())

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
            labels = [None if label is None else self._source(label) for label, _ in arms]
        except _Unresolved:
            source, labels = None, []
        together = any(_has_barrier(s, self.barrier_fns) for s in stmts)
        per_thread = source is not None and bool(_symbols(source) - _uniform_symbols(source))
        sides = [] if any(label is None for label, _ in arms) else [(list(state), ())]
        start = len(self.gone)
        self.rest.append(("switch", False))
        for i in range(len(arms)):
            run = []
            for _, part in arms[i:]:  # an arm without an exit falls through to the next one
                run += part
                if part and _leaves(part[-1]):
                    break
            more, more_tags, more_weak = (), (), False
            if per_thread and not together:
                tests = [f"({source} == {label})" for label in labels if label is not None]
                more = (f"({source} == {labels[i]})",) if labels[i] is not None else (f"(not ({' or '.join(tests) or '0'}))",)
            elif source is not None or together:
                name = " ".join(t for t, _ in head)
                more_tags = tuple((f"{name} is arm {j + 1} @{line}#{self.path}", j == i) for j in range(len(arms)))
            else:
                more_weak = True
            before = list(state if together or not sides else sides[-1][0])  # as for "if" above
            count = len(self.gone)
            after = self._block(run, before, guards + more, tags + more_tags, weak or more_weak)
            self._under(count, more, more_tags, more_weak)
            flow, self.flow = self.flow, None
            if not (together and flow == "return"):
                sides.append((after, more_tags if together else ()))
        self.rest.pop()
        self.gone = self.gone[:start] + tuple(e for e in self.gone[start:] if e[0] != "break")
        return self._merge(sides) if sides else []

    def _guard(self, cond, polarity, together=None):
        """``(expressions, uniform tags, weak)`` that hold when ``cond`` has this value.

        ``together`` is the line of a condition that all threads must decide alike,
        because a barrier depends on it. It is None for every other condition.
        """
        try:
            whole = self._source(cond)
            if _symbols(whole) and _symbols(whole) == _uniform_symbols(whole):
                return (), ((whole, polarity),), False
        except _Unresolved:
            pass
        parts = _split(_strip_parens(cond), "&&")
        if any(t == "||" for part in parts for t in _top_level(part)):
            parts = [cond]
        exprs, tags, weak, sources = [], [], False, []
        for part in parts:
            try:
                sources.append(self._source(part))
            except _Unresolved:
                sources.append(None)
        if together is not None and any(s is None or _uniform_symbols(s) for s in sources):
            return (), ((" ".join(t for t, _ in cond) + f" @{together}#{self.path}", polarity),), False
        if not polarity and len(parts) > 1:
            known = all(s is not None and not _uniform_symbols(s) for s in sources)
            return ((f"(not ({' and '.join(sources)}))",), (), False) if known else ((), (), True)
        for src in sources:
            if src is None:
                weak = True
            elif _uniform_symbols(src):
                if _symbols(src) - _uniform_symbols(src):
                    weak = True  # mixes a buffer value with the thread
                else:
                    tags.append((src, polarity))
            else:
                exprs.append(src if polarity else f"(not {src})")
        return tuple(exprs), tuple(tags), weak

    def _loop(self, node, state, guards, tags, weak):
        _, head, body, line = node
        init, cond, step = (head + [[], [], []])[:3]
        saved, path = dict(self.env), self.path
        name, values, known = self._loop_values(init, cond, step)
        if init and name is None:
            state = self._simple(init, line, state, guards, tags, weak)
        if body and values != []:
            lockstep = _has_barrier(body, self.barrier_fns)
            limit = _MAX_PASSES[min(len(path), len(_MAX_PASSES) - 1)]
            if lockstep:
                passes = self._passes(values, known, line, limit)
            elif values is None:
                passes = [(None, _has_exit(body), False)]
            elif not known or (_has_exit(body) and len(values) <= limit):
                passes = self._passes(values, known, line, limit)
            else:  # each thread runs this at its own pace; the values are tried per thread
                symbol = f"v_{len(self.loops)}"
                self.loops[symbol] = values
                passes = [(symbol, _has_exit(body), False)]
            start = len(self.gone)
            self.rest.append(("loop", lockstep))
            for number, (value, unsure, gap) in enumerate(passes):
                if name is not None:
                    self.env.pop(name, None)
                    if value is not None:
                        self.env[name] = str(value)
                if len(passes) > 1:
                    self.path = (*path, number)
                state = self._reads(cond, [] if gap else state, guards, tags, weak or unsure)
                state = self._node(body, state, guards, tags, weak or unsure)
                flow, self.flow = self.flow, None
                self.gone = self.gone[:start] + tuple(e for e in self.gone[start:] if e[0] != "continue")
                if flow in ("break", "return"):
                    self.flow = "return" if flow == "return" else None
                    break
            self.rest.pop()
            self.gone = self.gone[:start] + tuple(e for e in self.gone[start:] if e[0] == "return")
        self.env, self.path = saved, path
        return state

    def _passes(self, values, known, line, limit):
        """``(value, not certain, after a gap)`` of the iterations to walk one by one."""
        if values is None:
            return [(None, False, False)] * 2
        if not known:  # two iterations are a fair guess for a bound from a buffer
            return [(v, i > 1, False) for i, v in enumerate(values)]
        if len(values) <= limit:
            return [(v, False, False) for v in values]
        self._undecided("(loop)", line, f"{limit} of {len(values)} iterations checked")
        half = limit // 2
        return [(v, False, False) for v in values[:half]] + [(v, False, i == 0) for i, v in enumerate(values[-half:])]

    def _loop_values(self, init, cond, step):
        """``(variable, values, bounds are known)`` of a counted loop; values is None when unknown."""
        words = [t for t, _ in init]
        if "=" not in words or words.index("=") < 1:
            return None, None, False
        at = words.index("=")
        name = words[at - 1]
        bounds = [t for t, _ in cond]
        try:
            start = self._source(_split(init[at + 1:])[0])
            if _symbols(start) or name not in bounds:
                return name, None, False
            env, self.env = self.env, {**self.env, name: "v_i"}
            try:
                test = self._source(cond)
                nxt = self._source(_step_expression(step, name))
            finally:
                self.env = env
        except _Unresolved:
            return name, None, False
        known = not _uniform_symbols(test + nxt)
        if _symbols(test + nxt) - {"v_i"} - _uniform_symbols(test + nxt):
            return name, None, False
        if not known:
            if _uniform_symbols(nxt):
                return name, None, False
            advance, value, values = _compile(nxt, ["v_i"], _minus), int(_constant(start)), []
            for _ in range(_UNKNOWN_TRIPS):
                values.append(value)
                value = advance(value)
            return name, values, False
        check, advance = _compile(test, ["v_i"], _minus), _compile(nxt, ["v_i"], _minus)
        value, values = _constant(start), []
        try:
            while check(value):
                values.append(value)
                if len(values) > _MAX_LOOP:
                    return name, None, False
                value = advance(value)
                if value < 0:
                    break
        except ArithmeticError:
            return name, None, False
        return name, values, True

    # -- simple statements

    def _simple(self, toks, line, state, guards, tags, weak):
        if not toks:
            return state
        words = [t for t, _ in toks]
        if words[0] in ("break", "continue"):
            self.flow = words[0]
            return state
        if words[0] in ("case", "default", "using", "typedef"):
            return state
        for i, word in enumerate(words):
            if i + 1 < len(words) and words[i + 1] == "(":
                if word in self.kernel["macros"]:
                    self._undecided("(macro)", toks[i][1], f"{word} is not expanded")
                if word == "threadgroup_barrier" or word in self.barrier_fns:
                    self.barrier_lines.add(toks[i][1])
                    flags = words[i + 2:_match(toks, i + 1)]
                    if word in self.barrier_fns or "mem_threadgroup" in flags:
                        return []
                    return [_changed(a, device_barrier=True) for a in state]
                if word == "simdgroup_barrier" and "mem_threadgroup" in words[i + 2:_match(toks, i + 1)]:
                    return [_changed(a, simd_synced=True) for a in state]
        state = self._reads(toks, state, guards, tags, weak)
        if words[0] == "return":
            self.flow = "return"
        else:
            self._declare(toks, line)
        return state

    def _reads(self, toks, state, guards, tags, weak):
        """Add the accesses of one statement or condition: its reads, then its writes."""
        words = [t for t, _ in toks]
        if words and _declares_array(words):
            return state
        if self.gone:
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
                        uniform = not _symbols(self._source(toks[j + 1:])) - _uniform_symbols(self._source(toks[j + 1:]))
                    except _Unresolved:
                        pass
                found.append(_Access(write=True, uniform_rhs=uniform, **base))
        for access in sorted(found, key=lambda a: a.write):
            self.accesses.setdefault(access.key(), access)
            for old in [*state, access]:
                if old.array == access.array and (old.write or access.write):
                    self._pair(old, access)
            if access.key() not in {a.key() for a in state}:
                state = [*state, access]
        if len(state) > _MAX_OPEN:
            self._undecided("(kernel)", state[0].line, f"over {_MAX_OPEN} accesses without a barrier; the oldest are dropped")
            state = state[-_MAX_OPEN:]
        return state

    def _after_exits(self, guards, tags, weak):
        """The conditions of code that some threads no longer reach; None when all have left."""
        for _, exprs, exit_tags, unsure in self.gone:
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
            return  # the two sides of one uniform condition
        try:
            hit = self._conflict(old, new)
        except (_Unresolved, ArithmeticError, TypeError) as exc:
            self._undecided(new.array, new.line, f"cannot evaluate: {exc}")
            return
        if hit is None:
            return
        element, first, second, unknown = hit
        lanes = first // SIMD_WIDTH == second // SIMD_WIDTH
        wide = max(first, second) >= self.sure
        kind = "WAW" if old.write and new.write else "RAW" if old.write else "WAR"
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
        uniforms = sorted(_uniform_symbols(" ".join(used)))
        if len(uniforms) > 3:
            raise _Unresolved("more than three values that are not in the source")
        unknown = bool(uniforms)
        other = None  # a conflict inside one SIMD-group, or one that needs many threads
        for values in product(range(3), repeat=len(uniforms)):
            setting = dict(zip(uniforms, values))
            one, two = self._owners(old, setting), self._owners(new, setting)
            small, large = (one, two) if len(one) <= len(two) else (two, one)
            for element in small:
                if element not in large:
                    continue
                for a in one[element]:
                    for b in two[element]:
                        apart = a // SIMD_WIDTH != b // SIMD_WIDTH
                        if apart and max(a, b) < self.sure:
                            return element, a, b, unknown
                        if other is None and (apart or (a != b and not old.simd_synced)):
                            other = element, a, b, unknown
        return other

    def _owners(self, access, setting):
        """``{element: threads that touch it}`` for one setting of the values that are not in the source."""
        source = " ".join(access.index + access.guards)
        fixed = {k: v for k, v in setting.items() if k in _symbols(source)}
        key = (access.index, access.guards, tuple(sorted(fixed.items())))
        if key in self._maps:
            return self._maps[key]
        private = sorted(s for s in _symbols(source) if s.startswith("v_"))
        ranges = [self.loops[s] for s in private]
        size = self.threads
        for r in ranges:
            size *= len(r)
        if size > _MAX_EVALS:
            raise _Unresolved("too many loop values")
        names = ["T", *private, *fixed]
        index = _compile(f"({' '.join(s + ',' for s in access.index)})", names)
        guard = _compile(" and ".join(access.guards) or "True", names)
        out, tail = {}, list(fixed.values())
        for thread in range(self.threads):
            for values in product(*ranges):
                if guard(thread, *values, *tail):
                    owners = out.setdefault(index(thread, *values, *tail), [])
                    # two threads of two SIMD groups are enough to find a conflict
                    if thread not in owners and len(owners) < SIMD_WIDTH + 2:
                        owners.append(thread)
        self._maps[key] = out
        return out

    def in_bounds(self):
        """``(all decided indices fit their arrays, some index depends on the thread)``."""
        varies = False
        for access in self.accesses.values():
            dims = self.arrays[access.array]["dims"]
            if access.weak or not any(dims):
                continue
            used = _symbols(" ".join(access.index + access.guards))
            if _uniform_symbols(" ".join(used)):
                continue
            varies = varies or "T" in _symbols(" ".join(access.index))
            try:
                owners = self._owners(access, {})
            except (_Unresolved, ArithmeticError, TypeError):
                continue
            if any(d is not None and not 0 <= i < d for element in owners for i, d in zip(element, dims)):
                return False, varies
        return True, varies


def _declares_array(words):
    """True for ``threadgroup float a[N * 4]``, False for a pointer or a reference."""
    if words[0] != "threadgroup":
        return False
    head = words[:next((i for i, w in enumerate(words) if w in ("[", "=", ",")), len(words))]
    return "*" not in head and "&" not in head


def _changed(access, **fields):
    """A copy of ``access`` with other field values."""
    return _Access(**{**{k: getattr(access, k) for k in _Access.__slots__}, **fields})


def _uniform_symbols(src):
    return {s for s in _symbols(src) if s.startswith("u_")}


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
              "text": " ".join(t for t, _ in body), "macros": macros}
    if threads:
        walker, basis = _Walker(kernel, threads, constants, barrier_fns, given=True).run(), "given"
    else:
        walker, basis = _infer(kernel, cap, constants, barrier_fns)
    findings = []
    for race in walker.races.values():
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
    sizes = {k: v["bytes"] for k, v in walker.arrays.items() if not v["host"]}
    known = sum(v for v in sizes.values() if v is not None)
    unknown = sorted(k for k, v in walker.arrays.items() if v["bytes"] is None)
    prefix = "at least " if unknown else ""
    if known > DEVICE_LIMIT_BYTES:
        findings.append({"kind": "threadgroup-limit", "severity": "error", "line": line,
                         "detail": f"{prefix}{known:,} B of threadgroup memory; an M5 Max allows {DEVICE_LIMIT_BYTES:,} B"})
    elif known > OCCUPANCY_BYTES:
        findings.append({"kind": "threadgroup-occupancy", "severity": "warning", "line": line,
                         "detail": f"{prefix}{known:,} B of threadgroup memory is over {OCCUPANCY_BYTES:,} B: fewer "
                                   "threadgroups may fit on a GPU core at once; compare a smaller tile in a whole decode"})
    return {"kernel": name, "line": line,
            "threads": {"count": walker.threads, "basis": basis},
            "threadgroup_memory": {"bytes": known, "arrays": sizes, "unknown": unknown},
            "barriers": len(walker.barrier_lines),
            "accesses_decided": len({(a.array, a.line, a.write, a.field) for a in walker.accesses.values()}),
            "undecided": [{"array": a, "line": n, "why": why} for (a, n), why in sorted(walker.undecided.items(),
                                                                                       key=lambda kv: kv[0][1])],
            "races": list(walker.races.values()), "findings": findings}


def _infer(kernel, cap, constants, barrier_fns):
    """The largest threadgroup whose indices all stay inside their arrays."""
    fallback = None
    for count in (1024, 512, 256, 128, 64, 32):
        if count > cap and count != 32:
            continue
        walker = _Walker(kernel, count, constants, barrier_fns).run()
        fits, varies = walker.in_bounds()
        if fits and varies:
            return walker, "largest that keeps every index in bounds"
        if fits and count <= DEFAULT_THREADS and fallback is None:
            fallback = walker
    if fallback is None:
        fallback = _Walker(kernel, min(cap, DEFAULT_THREADS), constants, barrier_fns).run()
    return fallback, "default"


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
