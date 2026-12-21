"""Adapter for the graph-IR engine this tool was extracted from (a research serving engine with its own program /
derived-graph IR). It needs that engine's Python objects only for ``edges_from_graph`` / ``layout_from_stamp_layout``
(duck-typed: no import here).

- ``from_legacy_map(m, edges)``: a map the engine stored before ctamap (same CTA columns, no schema field) as a
  ``ctamap.map/1`` document, with the producer -> consumer edges attached so ``ctamap build --rewalk`` and the viewer's
  dependency highlighting work.
- ``edges_from_graph(dg)``: the engine's derived graph (``.n``, ``.name(i)``, ``.edges`` with ``src``, ``dst``,
  ``type``) as ctamap edges.
- ``layout_from_stamp_layout(sl)``: the engine's stamp layout (``nodes``, ``ctas``, ``grids``, ``rec_words``,
  ``phases``, ``roles``, ``warps``, ``word_offsets``) as a ``record.Layout`` reading its raw buffers (record formats
  ``cta1`` / ``stamp2``).
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

from ..mapjson import upgrade
from ..record import BASE_PHASES, HDR_WORDS, Layout, Slot


def edges_from_graph(dg) -> list:
    return [[dg.name(e.src), dg.name(e.dst), str(getattr(e, "type", "completion"))] for e in
            (dg.edges.values() if isinstance(dg.edges, Mapping) else dg.edges)]


def from_legacy_map(m: Mapping, edges: Optional[Sequence] = None) -> dict:
    out = upgrade(dict(m))
    if edges is not None:
        names = {n["name"] for n in out["nodes"]}
        bad = [e for e in edges if e[0] not in names or e[1] not in names]
        if bad:
            raise ValueError(f"{len(bad)} edges name unknown nodes, e.g. {bad[0]}")
        out["edges"] = [list(e[:3]) if len(e) > 2 else [e[0], e[1], "completion"] for e in edges]
    out.setdefault("meta", {})["adapter"] = "legacy"
    return out


def layout_from_stamp_layout(sl) -> Layout:
    slots = []
    for j, name in enumerate(sl.nodes):
        rec = sl.rec_words[j] if getattr(sl, "rec_words", ()) else HDR_WORDS
        warps = sl.warps[j] if getattr(sl, "warps", ()) else 0
        phases = tuple(sl.phases[j]) if getattr(sl, "phases", ()) else ()
        if phases[:4] == BASE_PHASES:  # the engine lists the four base phases first; ctamap Slots name only the rest
            phases = phases[4:]
        roles = tuple(sl.roles[j]) if getattr(sl, "roles", ()) else ()
        fmt = "stamp2" if rec > HDR_WORDS and warps else "cta1"
        s = Slot(name, name, tuple(sl.grids[j]), warps if fmt == "stamp2" else 0, phases, roles,
                 stamped=sl.ctas[j] > 0, fmt=fmt)
        if s.stamped and s.rec_words != rec:
            raise ValueError(f"{name}: record of {rec} words, the stamp2 layout gives {s.rec_words}")
        slots.append(s)
    return Layout(tuple(slots), 1, tuple(sl.word_offsets))


# ------------------------------------------------------------------------------------- the engine's stamp dumps


class EngineLayout:
    """The engine's stamp layout as it dumps it (``<tag>_rank<r>_<key>.layout.json``: nodes, offsets, ctas, grids,
    rec_words, phases, roles, warps, align_words), with the word offsets it computes."""

    def __init__(self, d: Mapping):
        self.nodes = tuple(d["nodes"])
        self.ctas = tuple(int(x) for x in d["ctas"])
        self.grids = tuple(tuple(g) for g in d["grids"])
        self.rec_words = tuple(int(x) for x in d.get("rec_words", ()))
        self.phases = tuple(tuple(p) for p in d.get("phases", ()))
        self.roles = tuple(tuple(r) for r in d.get("roles", ()))
        self.warps = tuple(int(x) for x in d.get("warps", ()))
        a = max(1, int(d.get("align_words", 1)))
        offs, off = [], 0
        for j, k in enumerate(self.ctas):
            offs.append(off)
            rec = self.rec_words[j] if self.rec_words else HDR_WORDS
            off += -(-k * rec // a) * a
        self.word_offsets = tuple(offs)


def load_engine_dump(directory: str, key: str, tag: str = "s", kinds: Optional[Mapping[str, str]] = None) -> dict:
    """rank -> (Layout, raw words) of one key from an engine's stamp dump directory: ``<tag>_rank<r>_<key>.layout.json``
    with ``.npy`` (or ``.npz``, array ``words``) beside it. ``kinds``: node -> kernel kind for the slots."""
    import glob
    import json
    import os
    import re

    import numpy as np

    out = {}
    for p in sorted(glob.glob(os.path.join(directory, f"{tag}_rank*_{key}.layout.json"))):
        m = re.search(rf"{re.escape(tag)}_rank(\d+)_{re.escape(key)}\.layout\.json$", os.path.basename(p))
        if not m:
            continue
        with open(p) as f:
            lay = layout_from_stamp_layout(EngineLayout(json.load(f)))
        if kinds:
            lay = Layout(tuple(Slot(s.name, kinds.get(s.name, s.kind), s.grid, s.warps, s.phases, s.roles, s.stamped,
                                    s.fmt) for s in lay.slots), lay.align_words, lay.fixed_offsets)
        base = p[: -len(".layout.json")]
        words = np.load(base + ".npy") if os.path.exists(base + ".npy") else np.load(base + ".npz")["words"]
        out[int(m.group(1))] = (lay, words)
    return out
