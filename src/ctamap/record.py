"""Stamp records: the buffer layout the kernel-side macros write, and the parser that turns raw int64 words into
per-CTA / per-warp times.

Formats (``Slot.fmt``):

- ``ctamap1`` (``include/ctamap/ctamap.cuh``, ``ctamap.cute``): per CTA a 16-word header slot and ``warps`` warp
  records of 32 words each. Warp record word 0 = role + 1 in bits 0..7, the writing warp + 1 in 8..15 (older
  writers: role + 1 in bits 0..15; current ones also put %smid in bits 16..31, the CTA id mod 2^16 in 32..47 and ``WARP_MAGIC`` in 48..63), words 1 + k = ``%clock64`` for k=0/1/3 (start/waited/end),
  ``%globaltimer`` for k=2 (main) and k>=4 (named), words 29/30/31 = ``%globaltimer`` at the warp's start / waited / end. A word
  with bit 63 set is an accumulated phase: bits 0..46 summed ns, bit 47 the plain timer, bits 48..62 the count (mod 2^15). Older writers also
  filled the 16-word CTA header (header warp's timers and clocks, %smid, CTA id, warps, ``MAGIC``); current ones leave
  it empty and the CTA's start / waited / main / end / SM come from its warps. Both are read.
- ``cta1`` (``ctamap.triton`` and the CTA-only legacy layout): the 16-word header only; slots 0..3 ``%globaltimer`` at
  start / waited / main / end, 4..7 ``%clock64`` at the same points, 8 ``%smid``, 9 cta id.
- ``stamp2`` (legacy per-warp layout of the engine this tool came from): the ``cta1`` header with slots 10..12 =
  warps, words per warp (1 + 4 + named), magic; warp words are clocks of the last pass, no globaltimer lanes.

Current magic 0xC7A4 stores ordered globaltimer phases and ns accumulations. Legacy 0xC7A3
used direct globaltimer reads which can run ahead of deferred barriers;
start/waited/end clock anchors remain for frequency diagnostics. Legacy magic 0xC7A2 stores phase cycles.

``CTAMAP_*_ISSUE`` stamps are read without the ordering load: the time of submission, not of completion. Builds that allow
them (``CTAMAP_ISSUE=1``) write the magics 0xC7A7 / A8 / A9 for 0xC7A4 / A5 / A6, and each such stamp is marked in its own
word (``ISSUE_TAG`` in the high half; in a packed half, bit 31 clear), so ``StampSet.issue_phases`` names exactly them.

Times. Legacy ``%clock64`` phase conversion assumes a constant SM frequency; DVFS can invalidate it; across SMs only ``%globaltimer`` is comparable. A phase clock is
placed at ``gt_anchor + (clock - clock_anchor) / clock_ghz`` with the warp's own (or the CTA header's) start as
anchor; ``clock_ghz`` is fitted from CTAs that ran >= 2 us. %globaltimer values are ~1.7e18 ns, where a float64 has a
256 ns step, so integer differences are taken first.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import median
from typing import Mapping, Optional, Sequence

MAGIC = 0x43544D4150310000  # ctamap.cuh CTAMAP_MAGIC ("CTMAP1"): the CTA header of older writers
LEGACY_WARP_MAGIC = 0xC7A2
DIRECT_GLOBALTIMER_MAGIC = 0xC7A3
WARP_MAGIC = 0xC7A4  # ctamap.cuh CTAMAP_WARP_MAGIC: bits 48..63 of warp word 0 (header-less records)
STAMP2_MAGIC = 0x5354414D5032  # legacy per-warp layout
# legacy-engine header kinds in word 13 (comm kernels' lean records): P1 from %clock64 only; or every point from
# %clock64 around one %globaltimer anchor (word 0) taken at the %clock64 in word 14
G1_FROM_CLOCK, CLK_ANCHORED, ANCHOR_CLK_SLOT = 0x4731434C4B, 0x434C4B414E43, 14
HDR_WORDS = 16
WARP_WORDS = 32
MAX_NAMED = 24
LANE_GT_START, LANE_GT_WAITED, LANE_GT_END = 29, 30, 31
G0, G1, G2, G3, C0, C1, C2, C3, SM, CTA_ID, WARPS_SLOT, WW_SLOT, MAGIC_SLOT = range(13)
BASE_PHASES = ("start", "waited", "main", "end")
ACC_BIT = 1 << 63
ACC_PLAIN_BIT = 1 << 47  # taken with the plain timer (waits that poll, CTAMAP_LOOPS=2)
DEFAULT_CLOCK_GHZ = 1.98  # H100 SXM boost; only used when no CTA is long enough to fit the clock
NODE_ALIGN_WORDS = 16
STALE_NS = 100_000  # a warp record whose start is this far outside its CTA header's window is an older replay's  # each node's slice starts at a 128-byte boundary
PACKED_MAGIC = 0xC7A5
LOOP_MAGIC = 0xC7A6
ISSUE_MAGIC_STEP = 3  # ctamap.cuh: the three magics above + 3 = the same layout, ISSUE stamps allowed
ISSUE_MAGICS = {m + ISSUE_MAGIC_STEP: m for m in (WARP_MAGIC, PACKED_MAGIC, LOOP_MAGIC)}  # -> layout magic
ISSUE_TAG = 0x40000000  # ctamap.cuh CTAMAP_ISSUE_TAG: high half of an ISSUE stamp in an unpacked named-phase word
WARP_FORMATS = ("ctamap1", "ctamap1-packed")
FORMATS = (*WARP_FORMATS, "cta1", "stamp2")


@dataclass(frozen=True)
class Slot:
    """One launch (node) of the step in the stamp buffer. ``stamped=False``: the kernel runs its normal build and has
    no records (its interval may come from CUPTI)."""

    name: str
    kind: str = ""
    grid: tuple = (1, 1, 1)
    warps: int = 1  # records per CTA: one writer by default (CTAMAP_WRITERS), or warps 0..n-1 (CTAMAP_WARPS=n)
    phases: tuple = ()  # named phases, CTAMAP_PHASES order
    roles: tuple = ()  # CTAMAP_ROLES order
    stamped: bool = True
    fmt: str = "ctamap1"
    cta_jobs: tuple = ()  # optional job name per linear CTA, independent of warp roles
    worker: str = ""  # optional launch label supplied by the engine
    flow: Optional[dict] = field(default=None, hash=False)
    # wait phase -> what it waits for: a launch's name, "@self:<role>", "@peers", or {"on", "until", "match"}
    # (docs/instrumenting-kernels.md "Waits inside a kernel")
    waits: Optional[dict] = field(default=None, hash=False)
    needs: Optional[dict] = field(default=None, hash=False)  # {"bytes", "flops"} the launch cannot avoid (its floor)
    writers: tuple = ()  # the warps that record, as CTAMAP_WRITERS gives them; (): warps 0..warps-1

    def __post_init__(self):
        if self.needs and (set(self.needs) - {"bytes", "flops"} or any(not v > 0 for v in self.needs.values())):
            raise ValueError(f"{self.name}: needs takes bytes and flops, got {self.needs}")
        if self.writers:
            w = tuple(int(x) for x in self.writers)
            if len(set(w)) != len(w) or min(w) < 0 or max(w) > 31:
                raise ValueError(f"{self.name}: writers are distinct warps of a CTA (0..31), got {w}")
            object.__setattr__(self, "writers", w)
            object.__setattr__(self, "warps", len(w))

    @property
    def ctas(self) -> int:
        if not self.stamped:
            return 0
        n = 1
        for g in self.grid:
            n *= int(g)
        return n

    @property
    def rec_words(self) -> int:
        if self.fmt in WARP_FORMATS:
            return HDR_WORDS + self.warps * WARP_WORDS
        if self.fmt == "stamp2":
            return HDR_WORDS + self.warps * (1 + len(BASE_PHASES) + len(self.phases))
        return HDR_WORDS

    @property
    def all_phases(self) -> tuple:
        return BASE_PHASES + tuple(self.phases)

    def to_json(self) -> dict:
        return {"name": self.name, "kind": self.kind, "grid": list(self.grid), "warps": self.warps,
                "phases": list(self.phases), "roles": list(self.roles), "stamped": self.stamped, "fmt": self.fmt,
                **({"flow": self.flow} if self.flow else {}),
                **({"waits": self.waits} if self.waits else {}),
                **({"writers": list(self.writers)} if self.writers else {}),
                **({"needs": self.needs} if self.needs else {}),
                **({"worker": self.worker} if self.worker else {}),
                **({"cta_jobs": list(self.cta_jobs)} if self.cta_jobs else {})}

    @classmethod
    def from_json(cls, d: Mapping) -> "Slot":
        return cls(d["name"], d.get("kind", ""), tuple(d.get("grid", (1, 1, 1))), int(d.get("warps", 4)),
                   tuple(d.get("phases", ())), tuple(d.get("roles", ())), bool(d.get("stamped", True)),
                   d.get("fmt", "ctamap1"), tuple(d.get("cta_jobs", ())), d.get("worker", ""), d.get("flow"), d.get("waits"),
                   d.get("needs"), tuple(d.get("writers", ())))


def check_waits(s: Slot, slots: Mapping) -> None:
    """A wrong name here would turn a charged wait into an unknown one without a word."""
    for phase, d in s.waits.items():
        d = {"on": d} if isinstance(d, str) or d is None else d
        if phase not in s.phases:
            raise ValueError(f"{s.name}: waits names {phase!r}, which is not one of its phases")
        if not isinstance(d, Mapping) or set(d) - {"on", "until", "match"}:
            raise ValueError(f"{s.name}: waits[{phase!r}] takes on, until and match")
        on, until = d.get("on"), d.get("until")
        if on is None or on == "@peers":
            known = ()
        elif on.startswith("@self:"):
            known = ()
            if on[6:] not in s.roles:
                raise ValueError(f"{s.name}: waits[{phase!r}] names the role {on[6:]!r}, which it does not have")
        elif on in slots and on != s.name:
            known = slots[on].all_phases
        else:
            raise ValueError(f"{s.name}: waits[{phase!r}] names {on!r}, which is not another launch of the step")
        if until is not None and until not in known:
            raise ValueError(f"{s.name}: waits[{phase!r}]: {on} has no phase {until!r}")
        if d.get("match") not in (None, "same", "latest"):
            raise ValueError(f"{s.name}: waits[{phase!r}]: match is 'same' (CTA i waits for CTA i) or 'latest'")


@dataclass(frozen=True)
class Layout:
    """The launches of one step in issue order and where each one's records live in the stamp buffer."""

    slots: tuple
    align_words: int = NODE_ALIGN_WORDS
    fixed_offsets: tuple = ()  # explicit word offset per slot (a runtime with its own buffer layout); () = computed

    def __post_init__(self):
        for s in self.slots:
            if s.flow is not None:
                from .flow import validate
                validate(s.flow, s.all_phases, s.roles)
            if not isinstance(s.worker, str) or (s.worker and not s.worker.strip()):
                raise ValueError(f"{s.name}: invalid worker label")
            if s.cta_jobs and (len(s.cta_jobs) != s.ctas or
                               any(not isinstance(j, str) or not j.strip() for j in s.cta_jobs)):
                raise ValueError(f"{s.name}: cta_jobs needs one nonempty label per CTA")
            if s.fmt not in FORMATS:
                raise ValueError(f"{s.name}: unknown record format {s.fmt!r}")
            limit = MAX_NAMED * (2 if s.fmt == "ctamap1-packed" else 1)
            if s.fmt in WARP_FORMATS and len(s.phases) > limit:
                raise ValueError(f"{s.name}: {len(s.phases)} named phases, at most {limit}")
            if s.warps < 0 or (s.fmt in WARP_FORMATS and s.stamped and s.warps < 1):
                raise ValueError(f"{s.name}: ctamap1 records need warps >= 1")
        names = [s.name for s in self.slots]
        if len(set(names)) != len(names):
            raise ValueError("node names must be unique")
        for s in self.slots:
            if s.waits:
                check_waits(s, {x.name: x for x in self.slots})

    @property
    def names(self) -> list:
        return [s.name for s in self.slots]

    def node_words(self, j: int) -> int:
        a = max(1, self.align_words)
        s = self.slots[j]
        return -(-s.ctas * s.rec_words // a) * a

    @property
    def offsets(self) -> list:
        if self.fixed_offsets:
            return list(self.fixed_offsets)
        out, off = [], 0
        for j in range(len(self.slots)):
            out.append(off)
            off += self.node_words(j)
        return out

    @property
    def words(self) -> int:
        if self.fixed_offsets:
            return max((o + s.ctas * s.rec_words for o, s in zip(self.fixed_offsets, self.slots)), default=0)
        return sum(self.node_words(j) for j in range(len(self.slots)))

    def index(self, name: str) -> int:
        return self.names.index(name)

    def to_json(self) -> dict:
        d = {"slots": [s.to_json() for s in self.slots], "align_words": self.align_words}
        if self.fixed_offsets:
            d["offsets"] = list(self.fixed_offsets)
        return d

    def save_raw(self, path: str, raw: Sequence[int], extra: Optional[Mapping] = None) -> None:
        """Save existing host words without allocating a second CUDA stamp buffer."""
        import json

        doc = {"schema": "ctamap.raw/1", "layout": self.to_json(), "words": raw, **dict(extra or {})}
        with open(path, "w") as f:
            # Use the C encoder for focused captures; stream large graphs to bound temporary memory.
            if len(raw) <= 1 << 20:
                f.write(json.dumps(doc, separators=(",", ":")))
            else:
                json.dump(doc, f, separators=(",", ":"))

    @classmethod
    def from_json(cls, d: Mapping) -> "Layout":
        return cls(tuple(Slot.from_json(x) for x in d["slots"]), int(d.get("align_words", NODE_ALIGN_WORDS)),
                   tuple(d.get("offsets", ())))


# ----------------------------------------------------------------------------------------- parsed records


@dataclass(frozen=True)
class WarpStamp:
    warp: int
    role: int  # index into the node's roles, -1: not set
    t: tuple  # ns from the step origin per phase (BASE_PHASES + named); None: not passed
    acc: tuple = ()  # (phase index, ns, count) of accumulated phases
    iterations: Optional[int] = None
    issue: tuple = ()  # indexes into t stamped at submission (CTAMAP_*_ISSUE), not ordered


@dataclass(frozen=True)
class CtaStamp:
    node: int
    cta: int
    sm: int
    s: float  # start, ns from the step origin
    w: float  # dependency wait returned (= s if not stamped)
    m: Optional[float]  # main loads consumed (None: not taken)
    e: float  # end
    warps: tuple = ()


@dataclass
class StampSet:
    layout: Layout
    ctas: list  # per node: list[CtaStamp]
    origin_ns: int  # raw %globaltimer of the earliest start (the step origin)
    missing: list  # (node name, cta) records not written
    resolution_ns: int  # smallest positive step between distinct raw timer values (0: unknown)
    clock_ghz: float = 0.0
    sources: list = field(default_factory=list)  # per node "stamp" | "cupti" | "none"
    phase_clocks: list = field(default_factory=list)  # per node warp phase clock provenance
    # per node {phase: "all" | "some"} of its stamps taken by CTAMAP_*_ISSUE; a loop's repeats count as one phase
    issue_phases: list = field(default_factory=list)
    plain_acc: list = field(default_factory=list)  # per node the accumulated phases that were taken with the plain timer


def fit_clock_ghz(anchors: Sequence[tuple], min_ns: int = 2000) -> float:
    """SM clock in cycles per ns from (g0, g1, c0, c1) pairs: median of (c1 - c0) / (g1 - g0) over intervals of at least
    ``min_ns`` (the %globaltimer step makes short ones noisy); pooled over all otherwise."""
    r = [(c1 - c0) / (g1 - g0) for g0, g1, c0, c1 in anchors if g1 - g0 >= min_ns and c1 > c0]
    if r:
        return float(median(r))
    dg = sum(g1 - g0 for g0, g1, c0, c1 in anchors if g1 > g0 and c1 > c0)
    dc = sum(c1 - c0 for g0, g1, c0, c1 in anchors if g1 > g0 and c1 > c0)
    return dc / dg if dg > 0 and dc > 0 else DEFAULT_CLOCK_GHZ


def _i(x) -> int:
    x = int(x)
    return x - (1 << 64) if x >= (1 << 63) else x  # accept uint64 views


def _u(x) -> int:
    return int(x) & ((1 << 64) - 1)


def parse(raw: Sequence[int], layout: Layout, offset_ns: float = 0.0,
          node_offsets_ns: Optional[Sequence[float]] = None, clock_ghz: Optional[float] = None) -> StampSet:
    """Raw int64 words (``layout.words`` of them, e.g. ``buf.cpu().tolist()``) -> per node, per CTA stamps.

    ``offset_ns`` (or per node ``node_offsets_ns``) is added to every raw timer value: the clock offset of this GPU to
    the reference GPU (``clocks.fit_*``); 0 on one GPU."""
    if len(raw) < layout.words:
        raise ValueError(f"{len(raw)} words, the layout needs {layout.words}")
    offs = [int(round(x)) for x in (node_offsets_ns if node_offsets_ns is not None
                                    else [offset_ns] * len(layout.slots))]  # whole ns: keep integer arithmetic
    rows_by_node: list = []
    missing: list = []
    anchors: list = []
    sm_pts: dict = {}
    vals: set = set()
    plain_acc: list = [set() for _ in layout.slots]
    for j, (sl, o) in enumerate(zip(layout.slots, layout.offsets)):
        rows = []
        R = sl.rec_words
        for c in range(sl.ctas):
            b = o + c * R
            r = [_i(x) for x in raw[b:b + R]]
            hdr_ok = r[CTA_ID] == c
            if sl.fmt in WARP_FORMATS:
                hdr_ok = hdr_ok and _u(r[MAGIC_SLOT]) == MAGIC and r[WARPS_SLOT] == sl.warps
                warps = []
                sm = r[SM] if hdr_ok else -1
                for w in range(sl.warps):
                    q = r[HDR_WORDS + w * WARP_WORDS:HDR_WORDS + (w + 1) * WARP_WORDS]
                    u0 = _u(q[0])
                    if not hdr_ok:  # header-less record: the warp's word 0 identifies it
                        if u0 >> 48 not in (LEGACY_WARP_MAGIC, DIRECT_GLOBALTIMER_MAGIC, WARP_MAGIC, PACKED_MAGIC, LOOP_MAGIC,
                                            *ISSUE_MAGICS) or (u0 >> 32) & 0xFFFF != c & 0xFFFF:
                            continue
                        sm = (u0 >> 16) & 0xFFFF
                    q = [u0] + q[1:]  # keep format magic as well as role + 1
                    if not (q[1] and q[LANE_GT_START] and q[4]):
                        continue  # warp did not record (exited without CTAMAP_END, or beyond the block)
                    warps.append((w, q))
                    if q[LANE_GT_END]:
                        anchors.append((q[LANE_GT_START], q[LANE_GT_END], q[1], q[4]))
                    else:  # CTAMAP_TIMER=1: %globaltimer at start only; the clock rate comes from the SM's starts
                        sm_pts.setdefault(r[SM], []).append((q[LANE_GT_START], q[1]))
                if hdr_ok and r[G0] and r[G3]:  # a warp whose start is far outside this CTA's header window kept an
                    # older replay's record (it did not reach CTAMAP_END this time): drop it
                    warps = [(w, q) for w, q in warps if r[G0] - STALE_NS <= q[LANE_GT_START] <= r[G3] + STALE_NS]
                elif not hdr_ok and warps:  # header-less: the CTA's warps start together; a much earlier start is a
                    # warp that kept an older replay's record
                    last = max(q[LANE_GT_START] for _, q in warps)
                    warps = [(w, q) for w, q in warps if q[LANE_GT_START] >= last - STALE_NS]
                    r = [0] * HDR_WORDS  # no header: CTA id, SM and main come from the warps
                    r[CTA_ID], r[SM] = c, sm
                if not warps:
                    missing.append((sl.name, c))
                    continue
                rows.append(("w", c, r, warps))
                for _, q in warps:
                    vals.update(x for x in (q[LANE_GT_START], q[LANE_GT_WAITED], q[LANE_GT_END]) if x)
            else:
                if not hdr_ok or not (r[G0] and r[G1] and r[G3]):
                    missing.append((sl.name, c))
                    continue
                if len(r) > ANCHOR_CLK_SLOT and r[13] in (G1_FROM_CLOCK, CLK_ANCHORED):
                    r = list(r)
                    r.append(r[13])  # placed from the clock below, once it is fitted
                else:
                    anchors.append((r[G0], r[G3], r[C0], r[C3]))
                    vals.update(x for x in (r[G0], r[G1], r[G2], r[G3]) if x)
                warps = []
                nph = len(sl.all_phases)
                if sl.fmt == "stamp2" and _u(r[MAGIC_SLOT]) == STAMP2_MAGIC and r[WARPS_SLOT] == sl.warps \
                        and r[WW_SLOT] == 1 + nph:
                    for w in range(sl.warps):
                        q = r[HDR_WORDS + w * (1 + nph):HDR_WORDS + (w + 1) * (1 + nph)]
                        warps.append((w, q))
                rows.append(("h", c, r, warps))
        rows_by_node.append(rows)
    for pts in sm_pts.values():  # %clock64 is one counter per SM: its first and last warp start give the rate
        if len(pts) > 1:
            pts.sort()
            (g0, c0), (g1, c1) = pts[0], pts[-1]
            anchors.append((g0, g1, c0, c1))
    ghz = clock_ghz or fit_clock_ghz(anchors)
    for rows in rows_by_node:  # legacy lean headers: P0 / P1 / P3 from %clock64 (see G1_FROM_CLOCK / CLK_ANCHORED)
        for i, (kind, c, r, warps) in enumerate(rows):
            if kind != "h" or len(r) <= ANCHOR_CLK_SLOT + 1 or r[-1] not in (G1_FROM_CLOCK, CLK_ANCHORED):
                continue
            r = list(r)
            if r[-1] == CLK_ANCHORED:
                ga, ca = r[G0], r[ANCHOR_CLK_SLOT]
                r[G0], r[G1], r[G3] = (ga + int(round((r[k] - ca) / ghz)) for k in (C0, C1, C3))
                r[G2] = 0
            else:
                r[G1] = r[G0] + int(round((r[C1] - r[C0]) / ghz))
            vals.update(x for x in (r[G0], r[G1], r[G3]) if x)
            rows[i] = (kind, c, r[:-1], warps)
    origin_raw = None
    for j, rows in enumerate(rows_by_node):
        for kind, c, r, warps in rows:
            s0 = min(q[LANE_GT_START] for _, q in warps) if kind == "w" else r[G0]
            s0 = s0 + offs[j]
            origin_raw = s0 if origin_raw is None else min(origin_raw, s0)
    origin = int(origin_raw) if origin_raw is not None else 0
    sv = sorted(vals)
    diffs = [b - a for a, b in zip(sv, sv[1:]) if b > a]

    def rel(g, j) -> float:  # raw %globaltimer -> ns from the origin (integer difference first)
        return float(g - origin + offs[j])

    out = []
    sources = []
    for j, (sl, rows) in enumerate(zip(layout.slots, rows_by_node)):
        nph = len(sl.all_phases)
        cs = []
        checked_shapes = set()
        packed_fields = [(5 + i % MAX_NAMED, 32 * (i // MAX_NAMED)) for i in range(len(sl.phases))] \
            if sl.fmt == "ctamap1-packed" else ()
        for kind, c, r, warps in rows:
            if kind == "w":
                ws = []
                for w, q in warps:
                    gs, cs0 = q[LANE_GT_START], q[1]
                    magic = ISSUE_MAGICS.get(q[0] >> 48, q[0] >> 48)
                    may_issue = q[0] >> 48 in ISSUE_MAGICS
                    global_phases = magic in (DIRECT_GLOBALTIMER_MAGIC, WARP_MAGIC, PACKED_MAGIC, LOOP_MAGIC)
                    count = None
                    loop = (sl.flow or {}).get("loop")
                    if (magic == LOOP_MAGIC) != bool(loop):
                        raise ValueError(f"{sl.name}: loop layout mismatch")
                    if loop:
                        if _u(q[27]) >> 32 != loop["tag"]:
                            raise ValueError(f"{sl.name}: stale loop declaration")
                        count = _u(q[28]) >> 32
                        if count == 0xffffffff:
                            raise ValueError(f"{sl.name}: loop counter saturated")
                    packed = magic in (PACKED_MAGIC, LOOP_MAGIC)
                    if packed != (sl.fmt == "ctamap1-packed"):
                        raise ValueError(f"{sl.name}: packed stamp layout mismatch")
                    if packed and not 0 <= q[LANE_GT_END] - gs < (1 << 31):
                        raise ValueError(f"{sl.name}: ambiguous packed timer range")
                    hi = (rel(q[LANE_GT_END], j) if q[LANE_GT_END] else rel(gs, j) + (q[4] - cs0) / ghz) + 1000.0
                    lo = rel(gs, j) - 1000.0
                    ts, acc, issue = [], [], []
                    for k in range(len(BASE_PHASES) if packed else nph):
                        x = q[1 + k] if 1 + k < LANE_GT_START else 0
                        gt_lane = {0: LANE_GT_START, 1: LANE_GT_WAITED, 3: LANE_GT_END}.get(k)
                        if (global_phases and gt_lane is not None and q[gt_lane]) or (k == 1 and q[LANE_GT_WAITED]):
                            t = rel(q[gt_lane], j)
                            ts.append(t if lo <= t <= hi else None)
                            continue
                        if x and _u(x) & ACC_BIT:
                            u = _u(x)
                            if magic in (WARP_MAGIC, *ISSUE_MAGICS) and u & ACC_PLAIN_BIT:
                                plain_acc[j].add(sl.all_phases[k])
                                u ^= ACC_PLAIN_BIT
                            acc.append((k, (u & ((1 << 48) - 1)) / (1.0 if global_phases else ghz), (u >> 48) & 0x7FFF))
                            ts.append(None)
                            continue
                        if not x:
                            ts.append(None)
                            continue
                        if magic == WARP_MAGIC and k >= len(BASE_PHASES) and _u(x) >> 32 == ISSUE_TAG:
                            if not may_issue:  # a device function built with another CTAMAP_ISSUE than its kernel
                                raise ValueError(f"{sl.name}: ISSUE stamp in a record of a build without CTAMAP_ISSUE")
                            if q[LANE_GT_END] - gs >= 1 << 32:
                                raise ValueError(f"{sl.name}: ambiguous ISSUE timer range")
                            x = gs + ((x - gs) & 0xffffffff)  # the low half; recover the epoch across rollover
                            issue.append(k)
                        t = rel(x, j) if global_phases and (k == 2 or k >= 4) else rel(gs, j) + (x - cs0) / ghz
                        ts.append(t if lo <= t <= hi else None)  # outside: a stale value from an earlier replay
                    for lane, shift in packed_fields:
                        # Recover the epoch even across low-bit rollover.
                        v = (q[lane] >> shift) & 0xffffffff
                        if not v:
                            ts.append(None)
                            continue
                        x = gs + ((v - gs) & 0x7fffffff)
                        if (v < 1 << 31 and not may_issue) or x > q[LANE_GT_END]:
                            raise ValueError(f"{sl.name}: invalid packed phase {len(ts)}")
                        if v < 1 << 31:
                            issue.append(len(ts))
                        ts.append(rel(x, j))
                    role1 = q[0] & (0xFFFF if q[0] >> 48 in (0, LEGACY_WARP_MAGIC) else 0xFF)
                    wrote = ((q[0] >> 8) & 0xFF) - 1 if q[0] >> 48 not in (0, LEGACY_WARP_MAGIC) else -1
                    told = sl.writers[w] if sl.writers else w
                    if wrote >= 0 and wrote != told:
                        raise ValueError(f"{sl.name}: record {w} was written by warp {wrote}, the slot says warp {told}: "
                                         "its writers must be those of CTAMAP_WRITERS")
                    role = role1 - 1 if 0 < role1 <= len(sl.roles) else -1
                    if loop:
                        from .flow import check_loop
                        check_loop(sl, ts, count, checked_shapes)
                    ws.append(WarpStamp(told, role, tuple(ts), tuple(acc), count, tuple(issue)))
                if lost := set(sl.writers) - {x.warp for x in ws}:
                    raise ValueError(f"{sl.name}: CTA {c} has no record of warp {min(lost)}, which the slot names as a "
                                     "writer: build with the same CTAMAP_WRITERS, and name only warps that the CTA has")
                s = min(x.t[0] for x in ws if x.t[0] is not None) if any(x.t[0] is not None for x in ws) else \
                    min(rel(q[LANE_GT_START], j) for _, q in warps)
                e = max(rel(q[LANE_GT_END], j) if q[LANE_GT_END] else rel(q[LANE_GT_START], j) + (q[4] - q[1]) / ghz
                        for _, q in warps)
                waited = [x.t[1] for x in ws if x.t[1] is not None]
                wt = min(waited) if waited else s
                m = None
                if r[C2] and r[C0] and r[G0]:
                    m = rel(r[G0], j) + (r[C2] - r[C0]) / ghz
                elif not r[G0]:  # header-less: the lowest recorded warp that passed main
                    m = next((x.t[2] for x in ws if x.t[2] is not None), None)
                if m is not None and not (s - 1000.0 <= m <= e + 1000.0):
                    m = None
                cs.append(CtaStamp(j, c, int(r[SM]), s, max(wt, s), m, max(e, s), tuple(ws)))
            else:
                g0 = rel(r[G0], j)
                ws = []
                for w, q in warps:
                    ts = []
                    for x in q[1:]:
                        if not x:
                            ts.append(None)
                            continue
                        t = g0 + (x - r[C0]) / ghz
                        ts.append(t if g0 - 1000.0 <= t <= rel(r[G3], j) + 1000.0 else None)
                    role = (q[0] - 1) if 0 < q[0] <= len(sl.roles) else -1
                    ws.append(WarpStamp(w, role, tuple(ts)))
                cs.append(CtaStamp(j, c, int(r[SM]), g0, rel(r[G1], j), rel(r[G2], j) if r[G2] else None,
                                   rel(r[G3], j), tuple(ws)))
        out.append(cs)
        sources.append("stamp" if cs else "none")
    phase_clocks = []
    for rows in rows_by_node:
        ordered = (WARP_MAGIC, PACKED_MAGIC, LOOP_MAGIC, *ISSUE_MAGICS)
        clocks = {("globaltimer_ordered" if q[0] >> 48 in ordered else "globaltimer")
                  if kind == "w" and q[0] >> 48 in (DIRECT_GLOBALTIMER_MAGIC, *ordered)
                  else "clock64_average_frequency"
                  for kind, _, _, warps in rows for _, q in warps}
        phase_clocks.append(next(iter(clocks)) if len(clocks) == 1 else "mixed" if clocks else "none")
    issue_phases = [_issue_phases(sl, cs) for sl, cs in zip(layout.slots, out)]
    phase_clocks = ["globaltimer_issue" if i and c == "globaltimer_ordered" else c
                    for i, c in zip(issue_phases, phase_clocks)]
    return StampSet(layout, out, origin, missing, min(diffs) if diffs else 0, ghz, sources, phase_clocks, issue_phases,
                    [sorted(x) for x in plain_acc])


def _issue_phases(sl: Slot, cs: Sequence[CtaStamp]) -> dict:
    """{phase: "all" | "some"}: which phases hold ISSUE stamps, and whether every stamp of the phase is one."""
    if not any(w.issue for x in cs for w in x.warps):
        return {}
    base = {m: name for name, marks in (sl.flow or {}).get("series", {}).items() for m in marks} \
        if "loop" in (sl.flow or {}) else {}
    kinds: dict = {}
    for x in cs:
        for w in x.warps:
            for k in range(len(BASE_PHASES), len(w.t)):
                if w.t[k] is not None:
                    name = sl.all_phases[k]
                    kinds.setdefault(base.get(name, name), set()).add(k in w.issue)
    return {name: "some" if False in v else "all" for name, v in kinds.items() if True in v}


def cupti_offset(st: StampSet, node_times: Mapping[int, tuple]) -> tuple:
    """Offset (ns) from CUPTI kernel timestamps to this set's raw %globaltimer: per stamped node, (first CTA start) -
    CUPTI start; returns (median, median absolute deviation, nodes used). ``node_times``: node index -> (start, end) ns
    of the same launch as the stamps."""
    d = []
    for j, (a, _) in node_times.items():
        cs = st.ctas[j] if 0 <= j < len(st.ctas) else []
        if cs:  # integers: both clocks are ~1e18 ns, where a float64 has a 256 ns step
            d.append((st.origin_ns - int(a)) + int(round(min(x.s for x in cs))))
    if not d:
        raise ValueError("no stamped node with a CUPTI record")
    m = int(round(median(d)))
    return m, float(median(abs(x - m) for x in d)), len(d)


def rebase(st: StampSet) -> float:
    """Shift every time so the earliest CTA start is 0 again (after ``fill_unstamped`` placed a kernel before the first
    stamped CTA); ``origin_ns`` moves with it. Returns the shift (ns, >= 0)."""
    from dataclasses import replace

    starts = [x.s for cs in st.ctas for x in cs]
    if not starts or min(starts) >= 0:
        return 0.0
    d = float(-math.floor(min(starts)))  # whole ns, so origin_ns stays an integer
    sh = lambda t: None if t is None else t + d  # noqa: E731
    st.ctas = [[replace(x, s=x.s + d, w=x.w + d, m=sh(x.m), e=x.e + d,
                        warps=tuple(replace(w, t=tuple(sh(t) for t in w.t)) for w in x.warps)) for x in cs]
               for cs in st.ctas]
    st.origin_ns -= int(d)
    return d


def fill_unstamped(st: StampSet, node_times: Mapping[int, tuple], offset_ns: float) -> list:
    """Every node without records gets one synthetic CTA (cta -1, sm -1) spanning its CUPTI interval (+ ``offset_ns``,
    onto %globaltimer): start = waited = CUPTI start, end = CUPTI end. Level 0 of the instrumentation spec: the walk
    crosses such kernels at kernel resolution. Returns the filled node indices."""
    filled = []
    off = int(round(offset_ns))
    for j, (a, b) in node_times.items():
        if 0 <= j < len(st.ctas) and not st.ctas[j]:
            s0 = float(int(a) - st.origin_ns + off)
            e0 = float(int(b) - st.origin_ns + off)
            st.ctas[j] = [CtaStamp(j, -1, -1, s0, s0, None, e0)]
            if j < len(st.sources):
                st.sources[j] = "cupti"
            filled.append(j)
    return filled
