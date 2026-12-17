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
