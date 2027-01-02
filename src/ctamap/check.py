"""``ctamap check-kernel``: validate an instrumented kernel source against the instrumentation spec
(docs/instrumenting-kernels.md).

Static checks (no compiler needed), CUDA C++ (``.cu`` / ``.cuh``):

  E001  an instrumented kernel's parameter list does not end with CTAMAP_PARAM
  E002  the first statement is not CTAMAP_START()
  E003  a path leaves the kernel without CTAMAP_END() (the last statement, and the statement right before every
        ``return``, must be CTAMAP_END(); ``asm("exit;")`` is reported too)
  E004  CTAMAP_WAITED() before the dependency wait (griddepcontrol.wait, cudaGridDependencySynchronize or a device
        function that wraps it)
  E005  a phase / role name not declared in CTAMAP_PHASES / CTAMAP_ROLES
  E006  plain CTAMAP_PHASE inside a loop: state the loop mode (CTAMAP_PHASE_LAST / _FIRST / CTAMAP_ACC_*)
  E007  CTAMAP_ACC_BEGIN / CTAMAP_ACC_END unbalanced for a name
  E008  CTAMAP_END() under a lane-divergent condition (it is warp-collective)
  E009  a device function uses marks without CTAMAP_FWD_PARAM
  E010  more than 24 named phases
  E011  a mark inside a spin / poll loop (a loop that polls memory: ld.volatile / ld.acquire / ld.relaxed.sys /
        volatile reads / atomics read in its condition, directly or through a device function): the mark slows the
        polling it measures; mark CTAMAP_RECEIVED() after the loop exits (docs "Communication kernels")
  E012  CTAMAP_PHASE_ISSUE / CTAMAP_ITER_ISSUE after a barrier, a fence or a wait (or a device function that ends with
        one) with no ordered mark in between: its timer does not wait for them, so the stamp can precede the release
  W101  a dependency wait without CTAMAP_WAITED() (Level 1 incomplete: the map cannot split wait from work)
  W102  CTAMAP_WAITED() without a recognised dependency wait
  W103  a mark under a lane-divergent condition (marks are warp-collective; it records only if lane L takes it)
  W104  more than 6 named phases used by one kernel (keep 3-5 coarse phases)
  W105  CTAMAP_WAITED() is not the statement right after the wait
  W107  a loop that polls memory whose end no wait mark follows: the map counts the poll as the kernel's work. End it with
        CTAMAP_WAITED, CTAMAP_RECEIVED, or a phase whose name begins with wait_ (docs "Waits inside a kernel")
  W108  CTAMAP_ACC_END(wait_*) behind a barrier or another wait that is no poll: these marks read the plain timer, which can run before
        the barrier is done. Use CTAMAP_ACC_BEGIN_ORDERED / CTAMAP_ACC_END_ORDERED
  W106  E012 on some paths only (the barrier or the ordered mark is in a branch, a loop that may not run, or an _IF
        mark), or with a cp.async submission between the barrier and the mark (not measured yet)

CuTe DSL (``.py``): the same rules on ``@cute.kernel`` functions that call a ``ctamap.cute.Stamp``.

Limits (a text-level checker, not a compiler): a ``return`` inside a lambda, a label or a ``case`` right before
``CTAMAP_END()`` can be reported as E003; divergence through an alias (``tid = threadIdx.x``) or a ``switch`` on a lane
expression is not seen. E012 / W106: a ``return`` ends only its lambda for plain lambdas; a capture that holds an
index (``[v = a[0]]``), a template lambda, ``noexcept(...)``, a macro and a local struct are not recognised, so a
``return`` there still ends the check. A ``goto`` is not followed.

``--build --sass`` on a real compiler is the backstop for the off-build guarantee.

With ``--sass`` (needs NVRTC from cuda-python; no GPU): the normal build of the source must compile to the same
machine code as the source with every mark stripped (``codegen.off_identity``). With ``--build`` (NVRTC; a GPU gives
exact occupancy, else it is computed from the ptxas report): registers, spills, shared memory and occupancy of the
stamped vs the normal build; a changed occupancy or shared-memory size is an error.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Optional

POLL_PATTERNS = (r"ld\.volatile", r"ld\.acquire", r"ld\.relaxed", r"\(\s*(?:const\s+)?volatile\s+[\w ]+\*", r"atomic(?:Add|Or|CAS|Max|Min)\w*\s*\(",
                 r"ld_acquire\w*\s*\(", r"\bcuda::atomic", r"mbarrier\.try_wait", r"__nanosleep")
WAIT_PATTERNS = (r"griddepcontrol\.wait", r"cudaGridDependencySynchronize\s*\(", r"cuda::.*grid_dependency_sync")
# operations whose completion only an ordered mark sees
# barriers that a later timer does not wait for by itself: no value to branch on
BARRIER_PATTERNS = (*WAIT_PATTERNS, r"\bpdl_wait\s*\(", r"__syncthreads\w*\s*\(", r"\bbar(?:rier)?\.(?:cta\.)?(?:sync|red|arrive\.wait)",
                    r"\b(?:cp\.async|wgmma)\.wait_group", r"\bbar_sync\w*\s*\(", r"\bwarpgroup_wait\w*\s*(?:<[^<>]*>)?\s*\(")
SYNC_PATTERNS = (*WAIT_PATTERNS, r"\bpdl_wait\s*\(", r"__syncthreads\w*\s*\(", r"__threadfence\w*\s*\(", r"\bbar(?:rier)?\.(?:cta\.)?(?:sync|red|arrive\.wait)",
                 r"\bmembar\.", r"\bfence\.(?:acq_rel|sc|proxy)", r"\b(?:cp\.async|wgmma)\.wait_group", r"mbarrier\.try_wait",
                 r"\bcuda::(?:std::)?atomic_thread_fence")
# asynchronous copies handed to the hardware (not their commit or wait)
SUBMIT_ASM = re.compile(r"\bcp\.async\.(?:bulk\.(?:cluster\.)?(?:tensor|shared|global)|c[ag])\b")  # inside asm only
SUBMIT_CALL = re.compile(r"\b(cp_async\d*|cp_async_bulk)\s*(?:<[^<>;]*>)?\s*\(")  # exact names: a header's wrapper
ISSUE_MARKS = ("CTAMAP_PHASE_ISSUE", "CTAMAP_ITER_ISSUE")
DIVERGENT = re.compile(r"\blane\w*\b|\blaneid\b|\belect\w*|threadIdx\.x\s*==|%\s*32\b|&\s*31\b|"
                       r"\bthread_rank\(\)\s*==")  # threadIdx.x < N is the usual (warp-uniform) warpgroup split


@dataclass
class Finding:
    code: str
    line: int
    msg: str
    kernel: str = ""

    @property
    def error(self) -> bool:
        return self.code.startswith("E")

    def __str__(self) -> str:
        return f"{'ERROR' if self.error else 'WARN '} {self.code} line {self.line}{' ' + self.kernel if self.kernel else ''}: {self.msg}"


@dataclass
class Report:
    path: str
    findings: list = field(default_factory=list)
    kernels: list = field(default_factory=list)  # instrumented kernels found
    levels: dict = field(default_factory=dict)  # kernel -> 0..3
    build: Optional[dict] = None

    @property
    def ok(self) -> bool:
        return not any(f.error for f in self.findings) and (self.build is None or self.build.get("ok", True))

    def to_json(self) -> dict:
        return {"schema": "ctamap.check/1", "path": self.path, "ok": self.ok, "kernels": self.kernels,
                "levels": self.levels, "findings": [{"code": f.code, "line": f.line, "kernel": f.kernel,
                                                     "message": f.msg} for f in self.findings],
                "build": self.build}


# ------------------------------------------------------------------------------------------------ CUDA C++


def _blank(src: str, strings: bool = True) -> str:
    """Comments (and, with ``strings``, string / char literals) replaced by spaces (newlines kept), so positions and
    lines stay valid."""
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = " "
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            if strings:
                for k in range(i + 1, min(j, n)):
                    if out[k] != "\n":
                        out[k] = " "
            i = j + 1
        else:
            i += 1
    return "".join(out)


def _match(s: str, i: int, o: str, c: str) -> int:
    d = 0
    for j in range(i, len(s)):
        if s[j] == o:
            d += 1
        elif s[j] == c:
            d -= 1
            if d == 0:
                return j
    return -1


def _line(s: str, i: int) -> int:
    return s.count("\n", 0, i) + 1


def _functions(s: str):
    """(kind 'kernel'|'device', name, params text, params start, body start, body end) of every function definition
    marked __global__ or __device__."""
    out = []
    for m in re.finditer(r"\b(__global__|__device__)\b", s):
        i = m.end()
        brace = s.find("{", i)
        semi = s.find(";", i)
        if brace < 0 or (0 <= semi < brace):
            continue  # a declaration or a __device__ variable
        head = s[i:brace]
        # the parameter list: the last balanced (...) in the head
        close = head.rfind(")")
        if close < 0:
            continue
        depth, k = 0, close
        while k >= 0:
            if head[k] == ")":
                depth += 1
            elif head[k] == "(":
                depth -= 1
                if depth == 0:
                    break
            k -= 1
        nm = re.search(r"(\w+)\s*$", head[:k])
        if not nm or nm.group(1) in ("__launch_bounds__", "__forceinline__"):
            continue
        end = _match(s, brace, "{", "}")
        if end < 0:
            continue
        out.append(("kernel" if m.group(1) == "__global__" else "device", nm.group(1), head[k + 1:close],
                    i + k + 1, brace, end))
    return out


def _statements(s: str, a: int, b: int):
    """Top-level statements of the block s[a:b] (a after '{', b at '}') as (start, end, text)."""
    out, i, start, depth = [], a, a, 0
    while i < b:
        c = s[i]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif c == "{" and depth == 0:
            j = _match(s, i, "{", "}")
            nxt = j + 1
            while nxt < b and s[nxt] in " \t\r\n":
                nxt += 1
            if s.startswith("while", nxt) and re.match(r"\s*\(", s[nxt + 5:]):  # do { } while (...);
                semi = s.find(";", nxt)
                out.append((start, semi + 1, s[start:semi + 1].strip()))
                i, start = semi + 1, semi + 1
                continue
            if s.startswith("else", nxt):
                i = nxt
                continue
            out.append((start, j + 1, s[start:j + 1].strip()))
            i, start = j + 1, j + 1
            continue
        elif c == ";" and depth == 0:
            out.append((start, i + 1, s[start:i + 1].strip()))
            start = i + 1
        i += 1
    return [x for x in out if x[2]]


def _loop_spans(s: str, a: int, b: int):
    spans = []
    for m in re.finditer(r"\b(for|while)\s*\(", s[a:b]):
        p = a + m.end() - 1
        q = _match(s, p, "(", ")")
        k = q + 1
        while k < b and s[k] in " \t\r\n":
            k += 1
        if k < b and s[k] == "{":
            spans.append((k, _match(s, k, "{", "}")))
        elif k < b and s[k] != ";":
            spans.append((k, s.find(";", k)))
    for m in re.finditer(r"\bdo\s*\{", s[a:b]):
        k = a + m.end() - 1
        spans.append((k, _match(s, k, "{", "}")))
    return spans


def _loop_full_spans(s: str, a: int, b: int):
    """(start, end) of every loop including its header / trailing condition: for / while from the keyword to the
    body's end, do from ``do`` to the ``;`` after its ``while (...)``."""
    spans = []
    for m in re.finditer(r"\b(for|while)\s*\(", s[a:b]):
        st = a + m.start()
        if m.group(1) == "while":  # the tail of a do-while belongs to its do
            j = st - 1
            while j > a and s[j] in " \t\r\n":
                j -= 1
            if s[j] == "}":
                continue
        p = a + m.end() - 1
        q = _match(s, p, "(", ")")
        k = q + 1
        while k < b and s[k] in " \t\r\n":
            k += 1
        e = _match(s, k, "{", "}") if k < b and s[k] == "{" else s.find(";", k)
        spans.append((st, e))
    for m in re.finditer(r"\bdo\s*\{", s[a:b]):
        k = a + m.end() - 1
        e = _match(s, k, "{", "}")
        spans.append((a + m.start(), s.find(";", e)))
    return spans


def _in_poll_loop(s: str, src: str, a: int, b: int, pos: int, poll_re) -> bool:
    """The innermost loop around ``pos`` polls in its own text (header, condition and body; nested loops
    excluded)."""
    loops = _loop_full_spans(s, a, b)
    inner = [(x, y) for x, y in loops if x <= pos <= y]
    if not inner:
        return False
    x, y = min(inner, key=lambda t: t[1] - t[0])
    own, k = [], x
    for nx, ny in sorted(t for t in loops if x < t[0] and t[1] <= y):
        if nx >= k:
            own.append(src[k:nx])
            k = ny + 1
    own.append(src[k:y + 1])
    return bool(poll_re.search("".join(own)))


def _cond_spans(s: str, a: int, b: int):
    """(condition text, body start, body end) of every if / else-branch."""
    out = []
    for m in re.finditer(r"\bif\s*\(", s[a:b]):
        p = a + m.end() - 1
        q = _match(s, p, "(", ")")
        cond = s[p + 1:q]
        k = q + 1
        while k < b and s[k] in " \t\r\n":
            k += 1
        e = _match(s, k, "{", "}") if s[k] == "{" else s.find(";", k)
        out.append((cond, k, e))
        n = e + 1
        while n < b and s[n] in " \t\r\n":
            n += 1
        while s.startswith("else", n):  # every else / else-if branch shares the condition's divergence
            k2 = n + 4
            while k2 < b and s[k2] in " \t\r\n":
                k2 += 1
            if s.startswith("if", k2):
                p2 = s.find("(", k2)
                q2 = _match(s, p2, "(", ")")
                k2 = q2 + 1
                while k2 < b and s[k2] in " \t\r\n":
                    k2 += 1
            e2 = _match(s, k2, "{", "}") if s[k2] == "{" else s.find(";", k2)
            out.append((cond, k2, e2))
            n = e2 + 1
            while n < b and s[n] in " \t\r\n":
                n += 1
    return out


_MARK = re.compile(r"\b(CTAMAP_[A-Z_]+)\s*\(")


class _Mark:
    """A mark ``CTAMAP_X(args)`` found with balanced parentheses (args may contain parentheses)."""

    def __init__(self, name: str, args: str, pos: int):
        self._g = (None, name, args)
        self._pos = pos

    def group(self, i: int) -> str:
        return self._g[i]

    def start(self) -> int:
        return self._pos


def _marks(s: str, a: int, b: int) -> list:
    out = []
    for m in _MARK.finditer(s, a, b):
        q = _match(s, m.end() - 1, "(", ")")
        if q < 0 or q > b:
            continue
        out.append(_Mark(m.group(1), s[m.end():q], m.start()))
    return out


_FLOW = re.compile(r"\b(if|for|while|do|switch|return|break|continue|case|default)\b")
_CAPTURE = re.compile(r"(?<![\w\])])\[[^\[\]]*\]\s*(?:__(?:device|host|forceinline)__\s*)*")  # not an index
_SPECIFIERS = re.compile(r"\s*(?:(?:mutable|constexpr|noexcept|__(?:device|host|forceinline)__)\s*)*"
                         r"(?:->[\w:<>,*&\s]+)?\{")
_NO_READ = ("CTAMAP_ROLE", "CTAMAP_LOOP_BEGIN", "CTAMAP_LOOP_END", "CTAMAP_ITERATION")  # LOOP_END reads only on overflow
_CALLER = "\0"  # state at a helper's entry: whatever its caller had
_SUBMIT = "\1"  # ends a state: asynchronous copies were submitted after that operation


class _SyncFlow:
    """Which barrier / fence / wait can still be without an ordered mark when an ISSUE mark runs. A state is the set of
    possible last events: "" (an ordered mark, or nothing yet) or the name of an operation, with _SUBMIT at the end when
    a copy was submitted after it; an empty set is unreachable.
    Branches join, a loop body runs twice (first pass, later pass), a helper contributes what it leaves behind."""

    def __init__(self, s: str, text: str, funcs: list):
        # text keeps string literals: a wait can be inline asm. Preprocessor lines are not control flow (#if), and
        # both sides of an #else are read in turn.
        source = s
        for m in re.finditer(r"(?m)^[ \t]*#(?:[^\n\\]|\\.|\\\n)*", s):
            gap = re.sub(r"[^\n]", " ", m.group())
            s, text = (x[:m.start()] + gap + x[m.end():] for x in (s, text))
        self.s, self.text = s, text
        self.helpers: dict = {}
        for kind, name, _, _, a, b in funcs:
            if kind == "device":
                self.helpers.setdefault(name, []).append((a + 1, b))
        self.sync = re.compile("|".join(SYNC_PATTERNS))
        self.call = re.compile(r"\b(" + "|".join(map(re.escape, self.helpers)) + r")\s*\(") if self.helpers else None
        self.left: dict = {}
        self.found: dict = {}  # mark position -> [operation, certain]
        asm = [(m.end(), _match(s, m.end() - 1, "(", ")"))
               for m in re.finditer(r"\b(?:__)?asm(?:__)?(?:\s+(?:__)?volatile(?:__)?)?\s*\(", s)]
        self.submits = [m.start() for m in SUBMIT_ASM.finditer(text) if any(a <= m.start() < b for a, b in asm)]
        self.submits += [m.start() for m in SUBMIT_CALL.finditer(s) if m.group(1) not in self.helpers]
        self.constants: dict = {}  # fixed trip counts: name -> (value, from, to), where the name is visible
        for m in re.finditer(r"\bconstexpr\b[\w\s]*?\b(\w+)\s*=\s*(\d+)[uUlL]*\s*;", s):
            if not self.declared_again(m.group(1), m.start(1), source):
                self.constants[m.group(1)] = (int(m.group(2)), m.end(), self.scope_end(m.start()))

    def declared_again(self, name: str, pos: int, source: str) -> bool:
        """The name may also be a parameter, a variable, a template argument or a macro: a use cannot be told apart
        without scopes, so it is not taken as a constant. Errs towards True."""
        s, n = self.s, re.escape(name)
        if re.search(rf"(?m)^[ \t]*#[ \t]*define[^\n]*\b{n}\b", source):
            return True
        for m in re.finditer(rf"\b{n}\b", s):
            if m.start() == pos:
                continue
            before, after = s[max(0, m.start() - 200):m.start()], s[m.end():m.end() + 80]
            if re.match(r"\s*=(?!=)", after):  # a constexpr is never assigned: another variable or an init capture
                return True
            word = re.search(r"(\w+|[>\]])\s*(?:&{1,2}\s*|\s)$", before)
            if word and word.group(1) not in ("return", "case", "else", "throw", "co_return", "do", "and", "or", "not"):
                return True  # "int m", "T& m", "template <int m"
            if re.search(r",\s*&?\s*$", before) and re.match(r"\s*[;,\[{\]]", after):
                return True  # "int a, m;" and "auto [a, m]"; also a call's middle argument
            if re.search(r"\bauto\b[\s&]*\[\s*$", before):
                return True
        return False

    def scope_end(self, pos: int) -> int:
        """Where the block around pos ends; the file's end at file and namespace scope."""
        depth, k = 0, pos
        while (k := k - 1) >= 0:
            if self.s[k] == "}":
                depth += 1
            elif self.s[k] == "{":
                depth -= 1
                if depth < 0:
                    if not re.search(r"\b(?:namespace\b[\w\s:]*|extern\s*\"[^\"]*\"\s*)$", self.s[max(0, k - 200):k]):
                        e = _match(self.s, k, "{", "}")
                        return len(self.s) if e < 0 else e
                    depth = 0
        return len(self.s)

    def function(self, a: int, b: int, entry=frozenset({""})) -> frozenset:
        """The state after s[a:b], over the end and every return."""
        outer = getattr(self, "exits", None), getattr(self, "jumps", None)
        self.exits, self.jumps = set(), []
        out = self.block(a, b, entry) | self.exits
        self.exits, self.jumps = outer
        return frozenset(out)

    def helper(self, name: str) -> frozenset:
        if name not in self.left:
            self.left[name] = frozenset({_CALLER})  # recursion: no effect
            out = frozenset().union(*(self.function(a, b, frozenset({_CALLER})) for a, b in self.helpers[name]))
            self.left[name] = frozenset(
                x if x.rstrip(_SUBMIT) in ("", _CALLER) else name + _SUBMIT * x.endswith(_SUBMIT) for x in out)
        return self.left[name]

    @staticmethod
    def submitted(st: frozenset) -> frozenset:
        return frozenset(x and x.rstrip(_SUBMIT) + _SUBMIT for x in st)

    def events(self, a: int, b: int, st: frozenset) -> frozenset:
        """Straight-line code."""
        ev = [(m.start(), "mark", m) for m in _marks(self.s, a, b)]
        ev += [(m.start(), "sync", " ".join(m.group().split()).rstrip("( ")) for m in self.sync.finditer(self.text, a, b)]
        ev += [(p, "submit", None) for p in self.submits if a <= p < b]
        ev += [(m.start(), "call", m.group(1)) for m in self.call.finditer(self.s, a, b)] if self.call else []
        for pos, kind, x in sorted(ev, key=lambda e: e[0]):
            if not st:
                break
            if kind == "sync":
                st = frozenset({x})
            elif kind == "submit":
                st = self.submitted(st)
            elif kind == "call":
                left = self.helper(x)
                st = (left - {_CALLER, _CALLER + _SUBMIT}) | (st if _CALLER in left else frozenset()) \
                    | (self.submitted(st) if _CALLER + _SUBMIT in left else frozenset())
            elif x.group(1) in ISSUE_MARKS:
                ops = sorted(y for y in st if y.rstrip(_SUBMIT) not in ("", _CALLER))
                if ops:
                    f = self.found.setdefault(pos, [ops[0].rstrip(_SUBMIT), False])
                    # on every path of this visit, and the mark does not follow a submission of its own
                    f[1] |= len(ops) == len(st) and not any(y.endswith(_SUBMIT) for y in ops)
            elif x.group(1).endswith("_IF") or x.group(1) == "CTAMAP_PHASE_FIRST":  # may not read the timer
                st |= {""}
            elif x.group(1) not in _NO_READ:
                st = frozenset({""})
        return st

    def skip(self, k: int, b: int) -> int:
        while k < b and self.s[k] in " \t\r\n":
            k += 1
        return k

    def end(self, k: int, b: int) -> int:
        """End of the statement at k."""
        s, k = self.s, self.skip(k, b)
        if k >= b:
            return b
        if s[k] == "{":
            e = _match(s, k, "{", "}")
            return b if e < 0 else e + 1
        m = _FLOW.match(s, k)
        if m and m.group(1) in ("if", "for", "while", "switch"):
            e = self.end(self.paren(m.end(), b)[1] + 1, b)
            n = self.skip(e, b)
            return self.end(n + 4, b) if m.group(1) == "if" and re.match(r"else\b", s[n:n + 5]) else e
        e = self.end(m.end(), b) if m and m.group(1) == "do" else k
        while e < b and s[e] != ";":  # not the ";" of a lambda's body
            close = _match(s, e, s[e], ")" if s[e] == "(" else "}") if s[e] in "({" else e
            e = b if close < 0 else close + 1
        return min(e + 1, b)

    def runs(self, p: int, q: int, end: int) -> bool:
        """The loop with this header runs at least once: its first test is on numbers known here, or there is none. Not
        with a goto in its body, which can leave before the mark: where it goes is not followed."""
        head = self.s[p + 1:q]
        if re.search(r"\bgoto\b", self.s[q:end]):
            return False
        if head.strip() in ("true", "1") or re.fullmatch(r"[^;]*;\s*;[^;]*", head):
            return True
        m = re.match(r"[^;=,]*?(\w+)\s*=\s*(\w+)\s*;\s*(\w+)\s*(<=|>=|<|>|!=)\s*(\w+)\s*;", head)
        if not m or m.group(1) != m.group(3):
            return False

        def value(v):
            if re.fullmatch(r"\d+[uUlL]*", v):
                return int(v.rstrip("uUlL"))
            number, lo, hi = self.constants.get(v, (None, 0, 0))
            return number if lo <= p < hi else None

        x, y = map(value, m.group(2, 5))
        if x is None or y is None:
            return False
        return {"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y, "!=": x != y}[m.group(4)]

    def lambda_body(self, k: int, b: int) -> tuple:
        """(start, end) between the braces of the next lambda in s[k:b], or (b, b)."""
        for m in _CAPTURE.finditer(self.s, k, b):
            close = _match(self.s, m.end(), "(", ")") if self.s[m.end():m.end() + 1] == "(" else m.end() - 1
            body = _SPECIFIERS.match(self.s, close + 1, b) if close >= 0 else None
            end = _match(self.s, body.end() - 1, "{", "}") if body else -1
            if 0 <= end < b:
                return body.end(), end
        return b, b

    def paren(self, k: int, b: int) -> tuple:
        p = self.s.find("(", k)
        q = _match(self.s, p, "(", ")") if 0 <= p < b else -1
        return (p, q) if 0 <= q < b else (b, b)

    def loop(self, st: frozenset, header: tuple, body: tuple, at_least_once: bool) -> frozenset:
        out = frozenset() if at_least_once else self.events(*header, st)
        for _ in range(2):  # first pass, then a pass that follows another
            self.jumps.append({"break": set(), "continue": set()})
            if not at_least_once:
                st = self.events(*header, st)
            st = self.block(*body, st) | self.jumps[-1]["continue"]
            if at_least_once:
                st = self.events(*header, st)
            out |= st | self.jumps.pop()["break"]
        return out

    def block(self, a: int, b: int, st: frozenset) -> frozenset:
        s, k = self.s, a
        while k < b:
            m = _FLOW.search(s, k, b)
            p, q = self.lambda_body(k, b)
            if p < (m.start() if m else b):  # read where it is written; its return ends the lambda only
                st, k = self.function(p, q, self.events(k, p, st)), q + 1
                continue
            if not m:
                return self.events(k, b, st)
            st, word = self.events(k, m.start(), st), m.group(1)
            if word == "if":
                p, q = self.paren(m.end(), b)
                st = self.events(p, q, st)
                e = self.end(q + 1, b)
                n = self.skip(e, b)
                then = self.block(min(q + 1, b), e, st)
                if re.match(r"else\b", s[n:n + 5]):
                    e = self.end(n + 4, b)
                    st = self.block(n + 4, e, st)
                st, k = st | then, e
            elif word in ("for", "while"):
                p, q = self.paren(m.end(), b)
                k = self.end(q + 1, b)
                st = self.loop(st, (p, q), (min(q + 1, b), k), self.runs(p, q, k))
            elif word == "do":
                e = self.end(m.end(), b)
                p, q = self.paren(e, b)
                st = self.loop(st, (p, q), (m.end(), e), not re.search(r"\bgoto\b", s[m.end():e]))
                k = q + 1
            elif word == "switch":
                p, q = self.paren(m.end(), b)
                st, k = self.events(p, q, st), self.end(q + 1, b)
                self.jumps.append({"break": set(), "continue": set(), "case": st})
                st = st | self.block(min(q + 1, b), k, frozenset())
                top = self.jumps.pop()
                st |= top["break"]
                if self.jumps:
                    self.jumps[-1]["continue"] |= top["continue"]
            elif word in ("case", "default"):
                st, k = st | (self.jumps[-1].get("case", frozenset()) if self.jumps else frozenset()), m.end()
            else:
                k = self.end(m.start(), b)
                st = self.events(m.end(), k, st)
                if word == "return":
                    self.exits |= st
                elif self.jumps:
                    self.jumps[-1][word] |= st
                st = frozenset()
        return st


def check_cuda(src: str, path: str = "<source>") -> Report:
    rep = Report(path)
    s = _blank(src)
    nocomment = _blank(src, strings=False)
    phases, roles = [], []
    for m in re.finditer(r"\bCTAMAP_PHASES\s*\(", s):
        q = _match(s, m.end() - 1, "(", ")")
        phases += [x.strip() for x in s[m.end():q].split(",") if x.strip()]
    for m in re.finditer(r"\bCTAMAP_ROLES\s*\(", s):
        q = _match(s, m.end() - 1, "(", ")")
        roles += [x.strip() for x in s[m.end():q].split(",") if x.strip()]
    limit = 48 if re.search(r"(?m)^\s*#\s*define\s+CTAMAP_PACKED\s+1\b", s) else 24
    if "/*CTAMAP_LOOP" in src:
        from .loop import Loop
        try:
            loop = Loop(src)
            phases, roles, limit = loop.phases, list(loop.jobs), 46
            marked = set(re.findall(r"\bCTAMAP_ITER(?:_ISSUE)?\s*\(\s*(\w+)\s*\)", s))
            if marked != set(loop.flow["series"]):
                raise ValueError("iteration marks disagree with loop declaration")
            for mark in ("LOOP_BEGIN", "ITERATION", "LOOP_END"):
                if not re.search(r"\bCTAMAP_" + mark + r"\s*\(", s):
                    raise ValueError(f"missing CTAMAP_{mark}")
        except (TypeError, KeyError, ValueError) as exc:
            rep.findings.append(Finding("E005", 1, str(exc), path))
    if len(phases) > limit:
        rep.findings.append(Finding("E010", 1, f"{len(phases)} named phases declared, at most {limit}"))
    funcs = _functions(s)
    waiters = {name for kind, name, _, _, a, b in funcs if kind == "device"
               and any(re.search(p, src[a:b]) for p in WAIT_PATTERNS)}
    if not re.search(r"\bpdl_wait\s*\([^)]*\)\s*\{|#\s*define\s+pdl_wait\b", nocomment):
        # a helper of an included file, known by its name only
        waiters.add("pdl_wait")
    wait_re = re.compile("|".join(list(WAIT_PATTERNS) + [rf"\b{re.escape(w)}\s*\(" for w in sorted(waiters)]))
    flow = _SyncFlow(s, nocomment, funcs)
    # poll primitives: the patterns, and loop-free device functions that use them (a load wrapper); a device function
    # that loops itself (a whole wait, e.g. gather_sum) is not one: a mark around its call is outside the spin
    pollers = {name for kind, name, _, _, a, b in funcs if kind == "device"
               and any(re.search(p, src[a:b]) for p in POLL_PATTERNS) and not _loop_full_spans(s, a + 1, b)}
    poll_re = re.compile("|".join(list(POLL_PATTERNS) + [rf"\b{re.escape(w)}\s*\(" for w in sorted(pollers)]))
    # Loops that wait: what they read from memory decides whether they go on. Counted loops of reads and loops that take
    # work from a shared counter (atomicAdd) do not wait.
    wait_pats = [p for p in POLL_PATTERNS if not p.startswith("atomic")] + [
        r"atomic(?:CAS|Or|Max|Min)\w*\s*\(", r"atomicAdd\w*\s*\([^,;]*,\s*0[uUlL]*\s*\)", r"__atomic_load_n\s*\("]
    seers = {name for kind, name, _, _, a, b in funcs if kind == "device" and not _loop_full_spans(s, a + 1, b)
             and any(re.search(p, src[a:b]) for p in wait_pats)}
    while True:  # a load wrapper in a load wrapper
        more = {name for kind, name, _, _, a, b in funcs if kind == "device" and name not in seers
                and not _loop_full_spans(s, a + 1, b) and seers
                and re.search(r"\b(?:" + "|".join(map(re.escape, seers)) + r")\s*\(", s[a:b])}
        if not more:
            break
        seers |= more
    vol = set(re.findall(r"\bvolatile\s+[\w ]+\*\s*(?:const\s+|__restrict__\s+)*(\w+)", s))
    see_re = re.compile("|".join(wait_pats + [rf"\b{re.escape(w)}\s*\(" for w in sorted(seers)]
                                 + [rf"\*\s*{w}\b|\b{w}\s*\[" for w in sorted(vol)]))

    def all_spins(a, b):
        """Loops that go on or end by what they read from memory."""
        out = []
        for x, y in _loop_full_spans(s, a, b):
            text = src[x:y + 1]
            if not see_re.search(text):
                continue
            head = re.match(r"(for|while)\s*\(", s[x:y])
            conds = []
            if head:
                p = x + head.end() - 1
                q = _match(s, p, "(", ")")
                conds.append(src[p + 1:q] if head.group(1) == "while" else ";".join(src[p + 1:q].split(";")[1:2]))
            else:  # do { } while (...)
                p = s.rfind("while", x, y + 1)
                conds.append(src[p:y + 1])
            for m in re.finditer(r"\bif\s*\(", s[x:y]):
                p = x + m.end() - 1
                q = _match(s, p, "(", ")")
                if re.match(r"\s*\{?[^;{}]*\bbreak\b", s[q + 1:y + 1]) or re.match(r"\s*\{[^{}]*\bbreak\b", s[q + 1:y + 1]):
                    conds.append(src[p:q + 1])
            read: set = set()  # variables that hold what was read
            while True:
                known = "|".join([see_re.pattern] + [rf"\b{v}\b" for v in sorted(read)])
                more = {m.group(1) for m in re.finditer(r"\b(\w+)\s*(?:\[[^\]]*\]\s*)?[-+|&^]?=(?!=)([^;]*);", text)
                        if re.search(known, m.group(2))} - read
                if not more:
                    break
                read |= more
            if any(re.search(known, c) for c in conds):
                out.append((x, y))
        return out

    def spins(a, b):
        return [y for _, y in all_spins(a, b)]

    # device functions that poll until done: the wait ends where the call ends
    whole = {name for kind, name, _, _, a, b in funcs if kind == "device" and all_spins(a + 1, b)}
    while whole:
        more = {name for kind, name, _, _, a, b in funcs if kind == "device" and name not in whole
                and re.search(r"\b(?:" + "|".join(map(re.escape, whole)) + r")\s*\(", s[a:b])}
        if not more:
            break
        whole |= more
    poll_call = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(whole))) + r")\s*\([^;]*;") if whole else None
    # device functions that hold a barrier, directly or through another one
    barrier = "|".join(BARRIER_PATTERNS)
    held = {name for kind, name, _, _, a, b in funcs if kind == "device" and re.search(barrier, nocomment[a:b])}
    while more := {name for kind, name, _, _, a, b in funcs if kind == "device" and held and name not in held
                   and re.search(r"\b(?:" + "|".join(map(re.escape, held)) + r")\s*(?:<[^<>;]*>)?\s*\(", s[a:b])}:
        held |= more
    if held:
        barrier += r"|\b(?:" + "|".join(map(re.escape, sorted(held))) + r")\s*(?:<[^<>;]*>)?\s*\("
    for kind, name, params, ps, a, b in funcs:
        body = s[a + 1:b]
        marks = _marks(s, a, b)
        uses = bool(marks) or "CTAMAP_PARAM" in params
        if any(m.group(1) in ISSUE_MARKS for m in marks):
            flow.found = {}
            flow.function(a + 1, b)
            for m in marks:
                if m.start() in flow.found:
                    op, sure = flow.found[m.start()]
                    rep.findings.append(Finding(
                        "E012" if sure else "W106", _line(s, m.start()),
                        f"{m.group(1)}({m.group(2).strip()}) {'runs' if sure else 'can run'} after '{op}' with no ordered "
                        "mark in between: it does not wait for it and can record a time before the release; use the "
                        "ordered mark", name))
        if kind == "device":
            if marks and "CTAMAP_FWD_PARAM" not in params:
                rep.findings.append(Finding("E009", _line(s, a), "uses ctamap marks without CTAMAP_FWD_PARAM", name))
            continue
        if not uses:
            rep.levels[name] = 0
            continue
        rep.kernels.append(name)
        names_used = {m.group(1) for m in marks}
        F = lambda code, pos, msg: rep.findings.append(Finding(code, _line(s, pos), msg, name))  # noqa: E731
        if not params.strip().endswith("CTAMAP_PARAM"):
            F("E001", ps, "the parameter list must end with CTAMAP_PARAM")
        stm = _statements(s, a + 1, b)
        if not stm or not re.fullmatch(r"CTAMAP_START\s*\(\s*\)\s*;", stm[0][2]):
            F("E002", stm[0][0] if stm else a, "the first statement must be CTAMAP_START();")
        if not stm or not re.fullmatch(r"CTAMAP_END\s*\(\s*\)\s*;", stm[-1][2]):
            last = " ".join(stm[-1][2].split()) if stm else ""
            hint = ("; a '...' placeholder is not code (it joins the statements around it): replace it before checking"
                    if "..." in last else "")
            F("E003", stm[-1][0] if stm else b, "the last statement must be CTAMAP_END(); found "
              f"'{last if len(last) <= 60 else last[:28] + ' ... ' + last[-28:]}'{hint}")
        for m in re.finditer(r"\breturn\b", body):
            pos = a + 1 + m.start()
            k = pos - 1
            while k > a and s[k] in " \t\r\n":
                k -= 1
            prev_end = k
            if s[k] != ";":
                F("E003", pos, "a return not preceded by CTAMAP_END(); (wrap it: { CTAMAP_END(); return; })")
                continue
            j = k - 1
            while j > a and s[j] not in ";{}":
                j -= 1
            if not re.fullmatch(r"\s*CTAMAP_END\s*\(\s*\)\s*;", s[j + 1:prev_end + 1]):
                F("E003", pos, "a return not preceded by CTAMAP_END();")
        for m in re.finditer(r"\bexit\s*;", nocomment[a:b]):
            F("E003", a + m.start(), "PTX exit: the warp leaves without CTAMAP_END()")
        # the dependency wait
        waits = [m.start() + a + 1 for m in wait_re.finditer(src[a + 1:b])]  # raw: asm strings are blanked in s
        wmarks = [m for m in marks if m.group(1) == "CTAMAP_WAITED"]
        if waits and not wmarks:
            F("W101", waits[0], "a dependency wait without CTAMAP_WAITED() after it (Level 1 incomplete)")
        for wm in wmarks:
            if not waits:
                F("W102", wm.start(), "CTAMAP_WAITED() without a recognised dependency wait in this kernel")
            elif wm.start() < waits[0]:
                F("E004", wm.start(), "CTAMAP_WAITED() before the dependency wait")
            else:
                prev = [st for st in stm if st[1] <= wm.start()]
                if prev and not wait_re.search(src[prev[-1][0]:prev[-1][1]]):  # raw text: the wait is in an asm string
                    F("W105", wm.start(), "CTAMAP_WAITED() is not right after the wait (it marks when the wait "
                                          "returned)")
        # names
        nph = set()
        for m in marks:
            mk, arg = m.group(1), m.group(2).split(",")[0].strip()
            if mk in ("CTAMAP_ACC_BEGIN_FIRST", "CTAMAP_ACC_END_FIRST"):
                first = m.group(2).partition(",")[2].strip()
                if first not in phases or first == arg:
                    F("E005", m.start(), f"{mk} needs a distinct declared first phase, got {first!r}")
                nph.add(first)
            if mk == "CTAMAP_PHASE_AT":
                nph.add(arg)
                if arg not in phases:
                    F("E005", m.start(), f"phase {arg!r} (the first of a CTAMAP_PHASE_AT run) is not declared")
            elif mk.startswith(("CTAMAP_PHASE", "CTAMAP_ACC_")):
                nph.add(arg)
                if arg not in phases:
                    F("E005", m.start(), f"phase {arg!r} is not declared in CTAMAP_PHASES")
            elif mk in ("CTAMAP_SENT", "CTAMAP_WAIT", "CTAMAP_RECEIVED", "CTAMAP_SENT_IF", "CTAMAP_WAIT_IF",
                        "CTAMAP_RECEIVED_IF"):
                ph = mk[len("CTAMAP_"):].replace("_IF", "").lower()
                nph.add(ph)
                if ph not in phases:
                    F("E005", m.start(), f"{mk} needs the phase {ph!r} declared in CTAMAP_PHASES")
            elif mk == "CTAMAP_ROLE" and arg not in roles:
                F("E005", m.start(), f"role {arg!r} is not declared in CTAMAP_ROLES")
        if len(nph) > 6:
            F("W104", a, f"{len(nph)} named phases in one kernel; keep 3-5 coarse phases (overhead and readability)")
        # loops
        loops = _loop_spans(s, a + 1, b)
        for m in marks:
            if m.group(1) in ("CTAMAP_PHASE", "CTAMAP_PHASE_AFTER", "CTAMAP_PHASE_ISSUE") and any(x <= m.start() <= y for x, y in loops):
                F("E006", m.start(), f"{m.group(1)}({m.group(2)}) inside a loop: use CTAMAP_PHASE_LAST, "
                                     "CTAMAP_PHASE_FIRST or CTAMAP_ACC_BEGIN/END")
            if m.group(1) in ("CTAMAP_START", "CTAMAP_END") and any(x <= m.start() <= y for x, y in loops):
                F("E003" if m.group(1) == "CTAMAP_END" else "E002", m.start(), f"{m.group(1)} inside a loop")
            if m.group(1) not in ("CTAMAP_START", "CTAMAP_END") and _in_poll_loop(s, src, a + 1, b, m.start(), poll_re):
                F("E011", m.start(), f"{m.group(1)} inside a spin / poll loop: it slows the polling it measures; "
                                     "mark CTAMAP_RECEIVED() after the loop")
        # waits that would be read as work
        for y in sorted(spins(a + 1, b) + ([m.end() for m in poll_call.finditer(s, a + 1, b)] if poll_call else [])) \
                if "CTAMAP_START" in names_used else ():
            after = next((m for m in marks if m.start() >= y and m.group(1) != "CTAMAP_ROLE"), None)
            what = after.group(2).split(",")[0].strip() if after else ""
            kind_ = after.group(1).removesuffix("_IF") if after else ""
            ends = kind_ in ("CTAMAP_WAITED", "CTAMAP_RECEIVED") or (re.match(r"wait_|arrive\d", what)
                                                                     and kind_ != "CTAMAP_ACC_BEGIN")
            if not ends:
                F("W107", y, "no wait mark after this poll: its time is counted as work. End it with a phase named "
                             "wait_<what> (or CTAMAP_WAITED / CTAMAP_RECEIVED)")
            elif any(y < x and e <= after.start() for x, e in _loop_full_spans(s, y, after.start())
                     if (x, e) not in [(x2, e2) for x2, e2 in all_spins(a + 1, b)]):
                F("W107", y, f"a loop lies between this poll and {after.group(1)}({what}): its work is counted as waiting. Put "
                             "the mark right after the poll")
        acc: dict = {}
        for m in marks:
            ev_ = m.group(1).removesuffix("_IF").removesuffix("_FIRST").removesuffix("_ORDERED")
            if ev_ in ("CTAMAP_ACC_BEGIN", "CTAMAP_ACC_END"):
                acc.setdefault(m.group(2).split(",")[0].strip(), []).append((ev_, m.start()))
        plain = [m for m in marks if re.fullmatch(r"CTAMAP_ACC_(BEGIN|END)(_IF)?", m.group(1)) and m.group(2).startswith("wait_")]
        for m, after in zip(plain, plain[1:]):
            if "BEGIN" in m.group(1) and "END" in after.group(1):
                if sync := re.search(barrier, nocomment[m.start():after.start()]):
                    F("W108", after.start(), f"{sync.group(0).strip(' (')} is no poll: {after.group(1)}({after.group(2)}) reads the plain timer, "
                                             "which can run before it is done. Use CTAMAP_ACC_BEGIN_ORDERED / CTAMAP_ACC_END_ORDERED")
        for nm, ev in acc.items():
            b_ = sum(1 for e, _ in ev if e == "CTAMAP_ACC_BEGIN")
            e_ = len(ev) - b_
            if b_ != e_ or ev[0][0] != "CTAMAP_ACC_BEGIN":
                F("E007", ev[0][1], f"CTAMAP_ACC_BEGIN/END({nm}) unbalanced ({b_} begin, {e_} end)")
        # divergence
        for cond, x, y in _cond_spans(s, a + 1, b):
            if not DIVERGENT.search(cond):
                continue
            for m in marks:
                if x <= m.start() <= y:
                    if m.group(1) == "CTAMAP_END":
                        F("E008", m.start(), f"CTAMAP_END() under a lane-divergent condition ({cond.strip()})")
                    elif m.group(1) not in ("CTAMAP_START",):
                        F("W103", m.start(), f"{m.group(1)} under a lane-divergent condition ({cond.strip()}): "
                                             "marks are warp-collective")
        lvl = 1 if names_used & {"CTAMAP_START", "CTAMAP_END"} else 0  # comm marks (CTAMAP_SENT ...) are Level 1
        if "CTAMAP_ROLE" in names_used:
            lvl = 2
        if any(x.startswith(("CTAMAP_PHASE", "CTAMAP_ACC")) for x in names_used):
            lvl = 3
        rep.levels[name] = lvl
    return rep


# ------------------------------------------------------------------------------------------------ CuTe DSL


def check_cute(src: str, path: str = "<source>") -> Report:
    rep = Report(path)
    tree = ast.parse(src)
    declared = set()
    for node in ast.walk(tree):  # literal configs: {"warps": .., "phases": [...], "roles": [...]}
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value in ("phases", "roles") and isinstance(v, (ast.List,
                                                                                                   ast.Tuple)):
                    declared |= {e.value for e in v.elts if isinstance(e, ast.Constant)}
    base = {"start", "waited", "main", "end"}

    def is_kernel(fn) -> bool:
        return any("kernel" in ast.unparse(d) for d in fn.decorator_list)

    def mark(n):
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute):
            return n.value.func.attr
        return None

    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or not is_kernel(fn):
            continue
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr in ("start", "waited", "main", "phase", "phase_if", "role", "end", "sent", "wait",
                                     "received")]
        if not calls:
            rep.levels[fn.name] = 0
            continue
        rep.kernels.append(fn.name)
        F = lambda code, ln, msg: rep.findings.append(Finding(code, ln, msg, fn.name))  # noqa: E731
        body = [b for b in fn.body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))]
        if not body or mark(body[0]) != "start":
            F("E002", fn.lineno, "the first statement must be st.start(gS)")
        if not body or mark(body[-1]) != "end":
            F("E003", fn.lineno, "the last statement must be st.end(gS)")
        for parent in ast.walk(fn):
            for fld in ("body", "orelse"):
                seq = getattr(parent, fld, None)
                if not isinstance(seq, list):
                    continue
                for i, st in enumerate(seq):
                    if isinstance(st, ast.Return) and (i == 0 or mark(seq[i - 1]) != "end"):
                        F("E003", st.lineno, "a return not preceded by st.end(gS)")
        for loop in [n for n in ast.walk(fn) if isinstance(n, (ast.For, ast.While))]:
            for n in ast.walk(loop):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "phase":
                    F("E006", n.lineno, "st.phase inside a loop stores every iteration: use st.phase_if(gS, name, "
                                        "pred) with a predicate true once (first / last / every Nth)")
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("sent", "wait",
                                                                                                     "received") \
                        and isinstance(loop, ast.While):
                    F("E011", n.lineno, f"st.{n.func.attr} inside a while loop (a poll loop?): mark after the loop")
        for c in calls:
            if c.func.attr in ("phase", "phase_if", "role") and len(c.args) >= 2 and isinstance(c.args[1],
                                                                                              ast.Constant):
                nm = c.args[1].value
                if declared and nm not in declared and nm not in base:
                    F("E005", c.lineno, f"{nm!r} is not in any literal phases/roles list")
        used = {c.func.attr for c in calls}
        for c in calls:
            if c.func.attr in ("sent", "wait", "received") and declared and c.func.attr not in declared:
                F("E005", c.lineno, f"st.{c.func.attr} needs the phase {c.func.attr!r} in the phases list")
        rep.levels[fn.name] = 3 if used & {"phase", "phase_if"} else 2 if "role" in used else 1
    return rep


# ------------------------------------------------------------------------------------------------ builds


def occupancy_sm90(regs: int, smem: int, threads: int) -> int:
    """CTAs per SM on H100 (sm_90) from the per-thread registers, per-CTA shared memory and block size."""
    warps = -(-threads // 32)
    per_warp = -(-max(regs, 1) * 32 // 256) * 256
    # warps the register file holds, rounded down to the warp allocation granularity (4 on sm_90; the CUDA occupancy
    # calculator's rule): 80 registers x 5 warps gives 24 warps = 4 CTAs, as the driver reports, not 25 // 5 = 5
    by_regs = ((65536 // per_warp) // 4 * 4) // warps if per_warp else 32
    by_warps = 64 // warps
    by_smem = (233472 // (smem + 1024)) if smem else 32
    return max(0, min(32, by_regs, by_warps, by_smem))


def build_check(src: str, kernels, warps: Optional[int] = None, block: Optional[int] = None, arch: Optional[str] = None,
                sass: bool = True) -> dict:
    """Compile normal and stamped builds of each kernel (NVRTC) and compare registers / spills / shared memory /
    occupancy; with ``sass`` also the off-build identity. Works without a GPU (occupancy from the ptxas report)."""
    from . import codegen
    from .nvrtc import compile_cubin, target_arch

    arch = target_arch(arch)

    s = _blank(src)
    res = {"kernels": {}, "ok": True, "arch": arch}
    a, la = compile_cubin(src, [], arch)
    b, lb = compile_cubin(src, ["CTAMAP=1", *([f"CTAMAP_WARPS={int(warps)}"] if warps else [])], arch)
    for k in kernels:
        bt = block
        m = re.search(r"__launch_bounds__\s*\(\s*(\d+)[^)]*\)\s*\w*\s*" + re.escape(k) + r"\s*\(", s)
        if bt is None:
            bt = int(m.group(1)) if m else 128
        n, st = codegen.ptxas_info(la, k), codegen.ptxas_info(lb, k)
        for d in (n, st) if arch in ("sm_90", "sm_90a") else ():
            if "regs" in d:
                d["occupancy"] = occupancy_sm90(d["regs"], d["static_smem"], bt)
        c = codegen.compare(n, st)
        c["block"] = bt
        res["kernels"][k] = c
        res["ok"] = res["ok"] and c["ok"]
    if sass:
        idt = codegen.off_identity(src, kernels, arch)
        res["off_identity"] = idt
        res["ok"] = res["ok"] and idt["identical"]
    return res


def check_file(path: str, build: bool = False, sass: bool = False, warps: Optional[int] = None, block: Optional[int] = None,
               arch: Optional[str] = None) -> Report:
    src = open(path).read()
    rep = check_cute(src, path) if path.endswith(".py") else check_cuda(src, path)
    if (build or sass) and not path.endswith(".py") and rep.kernels:
        try:
            if build:
                rep.build = build_check(src, rep.kernels, warps, block, arch, sass=sass)
            else:
                from . import codegen

                idt = codegen.off_identity(src, rep.kernels, arch)
                rep.build = {"off_identity": idt, "ok": idt["identical"]}
        except ImportError as ex:
            msg = str(ex).split(": ctamap ")[0]
            rep.build = {"ok": False, "error": f"--build / --sass need NVRTC from cuda-python on Linux (no GPU needed): "
                                              f"pip install -e '.[gpu-cu12]' (CUDA 12) or '.[gpu-cu13]' (CUDA 13); "
                                              f"if it is installed, see README 'On a GPU machine' (an older "
                                              f"cuda-python can break cuda-bindings); the static rules above ran "
                                              f"without it ({type(ex).__name__}: {msg})"}
        except Exception as ex:  # noqa: BLE001
            rep.build = {"ok": False, "error": f"{type(ex).__name__}: {ex}"}
    return rep


def render(rep: Report) -> str:
    L = [f"{rep.path}: {'OK' if rep.ok else 'FAILED'}; instrumented kernels: "
         + (", ".join(f"{k} (Level {rep.levels.get(k)})" for k in rep.kernels) or "none")]
    L += [f"  {f}" for f in rep.findings]
    if rep.build:
        if rep.build.get("error"):
            L.append(f"  build: {rep.build['error']}")
        for k, c in (rep.build.get("kernels") or {}).items():
            from .codegen import resource_line
            L.append(f"  build {k} (block {c['block']}): {resource_line(c)}"
                     + ("  OCCUPANCY CHANGED" if c["occupancy_changed"] else "")
                     + ("  SMEM CHANGED" if c["smem_changed"] else ""))
        idt = rep.build.get("off_identity")
        if idt:
            L.append("  off build == stripped source: " + ("yes" if idt["identical"] else "NO ") + " ("
                     + ", ".join(f"{k}: {'same' if v['identical'] else 'DIFFERENT'}" for k, v in idt["kernels"].items())
                     + ")")
    return "\n".join(L)
