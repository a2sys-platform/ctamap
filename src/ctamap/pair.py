"""`ctamap pair [options] -- <command>`: kernel times from a light capture, phase shares from an ordered one.

Ordered phase marks slow short kernels down (docs/overhead.md), so one capture cannot give both. This runs the command
once per capture (``passes``), each under ``ctamap profile``, and joins the captures per kernel launch:

- times: the light capture (Level 1, one warp per CTA), next to the normal build;
- phase shares: the ordered capture, in percent of the recorded warps' time. Its times appear only as overhead;
- overhead of both: CUPTI kernel times against the normal build, over ``--rounds`` runs of every capture.

The captures must be of the same step. Launch count, kernel names, grids, blocks, CUDA graph edges and the record
layouts are compared; a difference stops the join and is named. CUPTI does not see kernel arguments: a program whose
input can change puts it into the raw file's ``meta`` (``key``, ``inputs``), which is compared too.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import redirect_stdout
import json
from pathlib import Path
import re
from statistics import median
import sys
from typing import Mapping, Optional, Sequence

from .passes import ENV, PASSES
from .perturb import DEFAULT_THRESHOLD_PCT

OTHER_KERNEL_PCT = 50  # ordered marks that add more than this: the shares are those of another, slower kernel
MIN_STEPS = 10  # fewer steps per capture: the medians are not worth a percentage
COMM = ("sent", "wait", "received")  # named marks that stay at Level 1


class Mismatch(ValueError):
    """The captures do not show the same step."""


# ------------------------------------------------------------------------------------------------ one capture


class Capture:
    """One run directory: the steps of every GPU, its graph edges and its stamp records."""

    def __init__(self, folder: Path, gap_us: float = 20.0):
        from .profile_build import graph_edges, records, steps_of

        self.folder = folder
        self.round, self.which = folder.name.split("-", 1)
        graphs = graph_edges(folder)
        self.steps: dict = {}  # device -> {(signature, process, graph nodes): [step, ...]}
        self.graphs: dict = {}
        for device, rows in records(folder).items():
            rows = [r for r in rows if not re.fullmatch(r"ctamap_clock_probe(?:_w[0-9]+)?", r["name"])]
            how, steps = steps_of(rows, gap_us * 1000)
            by: dict = defaultdict(list)
            for step in steps:
                # issue order: start order can differ between replays of parallel branches
                step = sorted(step, key=lambda r: (r["graph_node"] or 0, r["correlation"], r["start"]))
                # equal launches of two CUDA graphs are two steps: their nodes have other ids
                by[signature(step), step[0]["pid"], tuple(r["graph_node"] for r in step)].append(step)
            if by:
                self.steps[device] = dict(by)
            self.graphs[device] = graphs
        self.raws = {p.name: raw_file(p) for p in sorted(folder.glob("*.raw.json"))}

    def __str__(self):
        return f"{self.which} capture, round {self.round}"


def raw_file(path: Path) -> dict:
    raw = json.loads(path.read_text())
    layout = raw.get("layout") if isinstance(raw, dict) else None
    slots = layout.get("slots") if isinstance(layout, dict) else None
    if not isinstance(slots, list) or not all(isinstance(s, dict) for s in slots):
        raise Mismatch(f"{path.parent.name}/{path.name} is not a ctamap.raw/1 file: no layout with slots")
    if not isinstance(raw.get("meta") or {}, dict):
        raise Mismatch(f"{path.parent.name}/{path.name}: meta is not an object")
    return raw


def signature(step: Sequence[Mapping]) -> tuple:
    return tuple((r["name"], tuple(r["grid"]), tuple(r["block"]), bool(r["graph_node"])) for r in step)


def same_symbol(a: str, b: str) -> bool:
    """Equal, or the same C++ function with and without the stamp pointer that ends the stamped parameter list."""
    if a == b:
        return True
    a, b = sorted((a, b), key=len)
    if not a.startswith("_Z"):
        return False
    return b in (a + "Px", re.sub("v$", "", a) + "Px") or re.fullmatch(re.escape(a) + r"S[0-9A-Z]*_", b) is not None


def difference(a: Sequence, b: Sequence) -> Optional[str]:
    """What is different between two signatures, or None."""
    if len(a) != len(b):
        return f"{len(a)} launches against {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        if not same_symbol(x[0], y[0]):
            return f"launch {i} is {x[0]} against {y[0]}"
        for what, k in (("grid", 1), ("block", 2)):
            if x[k] != y[k]:
                return f"launch {i} ({x[0]}) has {what} {list(x[k])} against {list(y[k])}"
        if x[3] != y[3]:
            return f"launch {i} ({x[0]}) is in a CUDA graph in one of them only"
    return None


def common_step(captures: Sequence[Capture], device: int) -> list:
    """Per capture, the steps of the one launch sequence that all captures have (the most frequent such one)."""
    ref = next(c for c in captures if c.which == "ordered")
    best, most = None, 0
    unclear, seen = "", 0
    for sig in {key[0]: None for key in ref.steps[device]}:
        fits = [[key for key in c.steps[device] if difference(sig, key[0]) is None] for c in captures]
        if not all(fits):
            continue
        n = min(sum(len(c.steps[device][key]) for key in keys) for c, keys in zip(captures, fits))
        several = next(((c, keys) for c, keys in zip(captures, fits) if len(keys) > 1), None)
        if several is None:
            if n > most:
                best, most = [c.steps[device][keys[0]] for c, keys in zip(captures, fits)], n
        elif n > seen:
            c, keys = several
            what = (
                "processes"
                if len({key[1] for key in keys}) > 1
                else "builds of one step"
                if len({key[0] for key in keys}) > 1
                else "CUDA graphs"
            )
            seen = n
            unclear = (
                f"{c} has {len(keys)} {what} with the same kernels, grids and blocks "
                f"({', '.join(str(len(c.steps[device][key])) for key in keys)} steps). Their times and records cannot "
                "be told apart: run only one of them in the window"
            )
    if seen >= most and unclear:
        raise Mismatch(f"GPU {device}: {unclear}")
    if best is None:
        usual = {c: max(c.steps[device], key=lambda s: len(c.steps[device][s]))[0] for c in captures}
        for c in captures:
            why = difference(usual[ref], usual[c])
            if why:
                raise Mismatch(f"GPU {device}: the captures have no step in common. {ref} against {c}: {why}")
        raise Mismatch(f"GPU {device}: the captures have no step in common")
    return best


def edges_of(capture: Capture, step: Sequence[Mapping]) -> Optional[list]:
    """[[from, to, kind]] by launch number: the CUDA graph's, None when they are not known."""
    from .graph import from_cuda_graphs

    device = step[0]["device"]
    if not step[0]["graph_node"]:
        return None
    g = from_cuda_graphs(
        [str(i) for i in range(len(step))],
        [r["graph_node"] for r in step],
        capture.graphs[device].get(step[0]["pid"], []),
    )
    return None if g is None else sorted([e.src, e.dst, e.kind] for e in g.edges)


def own_times(step: Sequence[Mapping], edges: Optional[list]) -> list:
    """ns of each launch after its producers ended. A launch that starts early (PDL) waits inside its own interval."""
    before = defaultdict(list)
    if edges is not None:
        for a, b, _ in edges:
            before[b].append(step[a]["end"])
    elif not step[0]["graph_node"] and len({r["stream"] for r in step}) == 1:
        for i in range(1, len(step)):
            before[i].append(step[i - 1]["end"])
    return [max(0, r["end"] - max([r["start"], *before[i]])) for i, r in enumerate(step)]


# ------------------------------------------------------------------------------------------------ records


def _three(grid) -> list:
    return [*map(int, grid), 1, 1, 1][:3]


def called(slot, row: Mapping) -> bool:
    from .cupti import _is

    return any(x and _is(row["name"], x) for x in (slot.kind, slot.name))


def place(layout, step: Sequence[Mapping]) -> dict:
    """Stamped slot number -> launch number of the step."""
    slots = list(enumerate(layout.slots))
    if len(slots) == len(step):
        at = {j: j for j, s in slots if s.stamped}
        for j in at:
            s = layout.slots[j]
            if not called(s, step[j]) and any(called(s, r) for r in step):
                raise Mismatch(f"slot {s.name} is launch {j} of the layout, but that launch is {step[j]['name']}")
    else:
        at = {}
        for j, s in slots:
            if not s.stamped:
                continue
            rows = [i for i, r in enumerate(step) if called(s, r)]
            if not rows:
                raise Mismatch(
                    f"slot {s.name}: no launch of the step has this kernel name. Set Slot.kind to the kernel's "
                    "symbol, or give the layout every launch of the step (stamped=False for the others)"
                )
            mine = [k for k, x in slots if x.stamped and called(x, step[rows[0]])]
            if len(mine) != len(rows):
                raise Mismatch(
                    f"slot {s.name}: the step launches {step[rows[0]]['name']} {len(rows)} times, the layout has "
                    f"{len(mine)}. Give the layout every launch of the step (stamped=False for the others)"
                )
            at[j] = rows[mine.index(j)]
    for j, i in at.items():
        s = layout.slots[j]
        if _three(s.grid) != _three(step[i]["grid"]):
            raise Mismatch(
                f"slot {s.name} has grid {_three(s.grid)}, its launch {step[i]['name']} {_three(step[i]['grid'])}"
            )
    return at


def stamps(capture: Capture, device: int, devices: int, step) -> list:
    """[(file name, raw document, parsed records, slot -> launch)] of this step on this GPU, and why others are not."""
    from .record import Layout, parse

    out, why = [], []
    for name, raw in capture.raws.items():
        on = (raw.get("meta") or {}).get("device")
        if on is None and devices > 1:
            raise Mismatch(f"{capture}: {name} does not say its GPU (meta.device), and the step runs on {devices}")
        if on is not None and int(on) != device:
            continue
        try:
            layout = Layout.from_json(raw["layout"])
            out.append((name, raw, parse(raw["words"], layout), place(layout, step)))
        except (ValueError, KeyError) as exc:
            why.append(f"{name}: {exc}")
    if not out:
        raise Mismatch(
            f"{capture}, GPU {device}: "
            + (
                "; ".join(why)
                or "no *.raw.json. The program saves its records into "
                "CTAMAP_RUN_DIR with Session.save_raw (or Layout.save_raw)"
            )
        )
    return out, why


def check_light(capture: Capture, found: list) -> None:
    for name, _, st, at in found:
        for j in at:
            slot = st.layout.slots[j]
            warps = [w for c in st.ctas[j] for w in c.warps]
            if not st.ctas[j]:
                raise Mismatch(f"{capture}: {slot.name} ({name}) recorded nothing")
            if slot.fmt == "cta1":  # Triton: Level 1 of the whole CTA in every build
                continue
            marked = {slot.all_phases[k] for w in warps for k in range(4, len(w.t)) if w.t[k] is not None} - set(COMM)
            marked |= {slot.all_phases[k] for w in warps for k, *_ in w.acc}
            if (slot.warps != 1 and not slot.writers) or marked:
                raise Mismatch(
                    f"{capture}: {slot.name} ({name}) records "
                    + (f"the phases {', '.join(sorted(marked))}" if marked else f"{slot.warps} warps per CTA")
                    + f". The program has to build its kernels for {ENV} (ctamap.passes)"
                )


def same_input(name: str, one: Capture, a: Mapping, other: Capture, b: Mapping) -> None:
    for key in ("key", "inputs"):
        x, y = ((raw.get("meta") or {}).get(key) for raw in (a, b))
        if x != y:
            raise Mismatch(f"{name}: meta.{key} is {x!r} in the {one} and {y!r} in the {other}")


def same_records(one: Capture, first: list, other: Capture, second: list) -> None:
    """Two captures, of any pass and round, describe the same launches and the same input."""
    a, b = ({name: (raw, st.layout, at) for name, raw, st, at in found} for found in (first, second))
    if a.keys() != b.keys():
        raise Mismatch(
            f"raw files of this step: {', '.join(sorted(a))} in the {one}, {', '.join(sorted(b))} in the {other}"
        )
    for name in a:
        (ra, la, ia), (rb, lb, ib) = a[name], b[name]
        if la.names != lb.names or ia != ib:
            raise Mismatch(f"{name}: the {one} and the {other} stamp different launches")
        same_input(name, one, ra, other, rb)


def check_normal(capture: Capture, step: Sequence[Mapping], light: Capture, light_step, found: list) -> list:
    """Refuses a normal capture that has marks or another input; returns what could not be checked."""
    out = []
    saved = True
    for name, raw, _, at in found:
        mine = capture.raws.get(name)
        if mine is None:
            saved = False
        else:
            same_input(name, light, raw, capture, mine)
        for i in at.values():
            a, b = step[i]["name"], light_step[i]["name"]
            if a == b and a.startswith("_Z") and a.endswith("Px"):
                raise Mismatch(
                    f"{capture}: launch {i} is {a}, with the stamp pointer of the light capture, so this is not the "
                    f"normal build. The program has to build its kernels for {ENV} (ctamap.passes)"
                )
            if a == b and mine is None:
                out.append(
                    f"{capture}: launch {i} has the same kernel name as in the light capture ({a}), so nothing shows "
                    "that it was built without marks. If it was not, the normal times and both overheads are wrong"
                )
    if not saved:
        out.append(
            f"{capture}: it does not name its input, so another input than in the marked captures would go unnoticed "
            "(save the meta in the normal pass too; Session.save_raw does)"
        )
    return out


def phase_times(st, j: int) -> dict:
    """{role: {"warps", "ns", "phases": {phase: ns}, "acc": {phase: ns}}} over every recorded warp of a launch. A phase
    runs from the mark before it to its own mark; repeats of a counted loop are one phase."""
    slot = st.layout.slots[j]
    base = (
        {m: name for name, marks in (slot.flow or {}).get("series", {}).items() for m in marks}
        if "loop" in (slot.flow or {})
        else {}
    )
    out: dict = {}
    for c in st.ctas[j]:
        for w in c.warps:
            if w.t[0] is None or w.t[3] is None:
                continue
            role = slot.roles[w.role] if w.role >= 0 else "-"
            d = out.setdefault(role, {"warps": 0, "ns": 0.0, "phases": defaultdict(float), "acc": defaultdict(float)})
            d["warps"] += 1
            d["ns"] += w.t[3] - w.t[0]
            # start and end bound the warp; marks at the same time keep the order of their names
            marks = sorted(
                (min(max(t, w.t[0]), w.t[3]), k) for k, t in enumerate(w.t) if t is not None and k not in (0, 3)
            )
            last = w.t[0]
            for t, k in [*marks, (w.t[3], 3)]:
                name = slot.all_phases[k]
                d["phases"][base.get(name, name)] += t - last
                last = t
            for k, ns, _ in w.acc:
                d["acc"][slot.all_phases[k]] += ns
    return out


# ------------------------------------------------------------------------------------------------ the join


def _pct(a: float, b: float) -> Optional[float]:
    return round(100 * (b / a - 1), 2) if a else None


def _row(launches: Sequence[int], times: Mapping, shares: Mapping) -> dict:
    """Times, overheads and shares of one launch or of several launches of one kernel. times: [pass][round][launch] ->
    (ns, own ns); shares: [round][launch] -> phase_times()."""

    def total(which, kind, rounds):
        return sum(median(times[which][r][i][kind] for r in rounds) for i in launches) / 1000

    out = {"launches": len(launches)}
    rounds = sorted(times["light"])
    reference = "normal" if "normal" in times else "light"
    for which in ("normal", "light"):
        if which in times:
            out[f"{which}_us"] = round(total(which, 0, rounds), 3)
            out[f"{which}_own_us"] = round(total(which, 1, rounds), 3)
    out["time_us"] = out["light_us"]
    out["overhead_basis"] = f"own time against the {reference} capture"
    for which in ("light", "ordered"):
        if which == reference:
            continue
        each = [_pct(total(reference, 1, [r]), total(which, 1, [r])) for r in rounds]
        out[f"{which}_overhead_pct"] = _pct(total(reference, 1, rounds), total(which, 1, rounds))
        out[f"{which}_overhead_pct_rounds"] = each
    roles: dict = {}
    for r, per in shares.items():
        for i in launches:
            for role, d in per.get(i, {}).items():
                x = roles.setdefault(
                    role,
                    {
                        "warps": 0,
                        "ns": 0.0,
                        "phases": defaultdict(float),
                        "acc": defaultdict(float),
                        "rounds": defaultdict(lambda: [0.0, defaultdict(float)]),
                    },
                )
                x["warps"] += d["warps"]
                x["ns"] += d["ns"]
                x["rounds"][r][0] += d["ns"]
                for kind in ("phases", "acc"):
                    for p, ns in d[kind].items():
                        x[kind][p] += ns
                        if kind == "phases":
                            x["rounds"][r][1][p] += ns
    out["phases"] = [
        {
            "role": role,
            "phase": p,
            "accumulated": kind == "acc",
            "share_pct": round(100 * ns / x["ns"], 2),
            "warps": x["warps"],
            **(
                {"share_pct_rounds": [round(100 * v[p] / n, 2) for _, (n, v) in sorted(x["rounds"].items()) if n]}
                if kind == "phases"
                else {}
            ),
        }
        for role, x in roles.items()
        if x["ns"]
        for kind in ("phases", "acc")
        for p, ns in x[kind].items()
    ]
    return out


def join_device(captures: Sequence[Capture], device: int, devices: int, threshold_pct: float) -> dict:
    from .profile_build import short

    warnings = []
    steps = dict(zip(captures, common_step(captures, device)))
    ref = next(c for c in captures if c.which == "ordered")
    first = steps[ref][0]
    edges = {c: edges_of(c, steps[c][0]) for c in captures}
    if first[0]["graph_node"]:
        if any(e is None for e in edges.values()):
            warnings.append("the edges of the CUDA graph are not known in every capture, so they were not compared")
            edges = dict.fromkeys(edges)
        for c in captures:
            if edges[c] != edges[ref]:
                a, b = ({(x, y): k for x, y, k in edges[z]} for z in (ref, c))
                x, y = min(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
                raise Mismatch(
                    f"GPU {device}: the graph edge from launch {x} to {y} is {a.get((x, y), 'absent')} in the {ref} "
                    f"and {b.get((x, y), 'absent')} in the {c}. Marks must not change the edges"
                )
    times: dict = defaultdict(dict)
    spans: dict = defaultdict(dict)
    for c in captures:
        rows = [list(zip((r["end"] - r["start"] for r in s), own_times(s, edges[c]))) for s in steps[c]]
        times[c.which][c.round] = [
            (median(s[i][0] for s in rows), median(s[i][1] for s in rows)) for i in range(len(first))
        ]
        spans[c.which][c.round] = [
            (median(max(r["end"] for r in s) - min(r["start"] for r in s) for s in steps[c]),) * 2
        ]
        have = sum(map(len, c.steps[device].values()))
        if len(steps[c]) < MIN_STEPS:
            warnings.append(f"{c}: only {len(steps[c])} steps; use a longer window")
        if 2 * len(steps[c]) < have:
            warnings.append(f"{c}: {len(steps[c])} of {have} steps are this one; the others have other launches")
    shares: dict = {}
    issue: dict = defaultdict(set)
    warps: dict = {}
    names: dict = {}
    light = {}
    marked = []  # every light and ordered capture with its records
    for c in captures:
        if c.which != "normal":
            found, others = stamps(c, device, devices, steps[c][0])
            warnings += [f"{c}: not used, {why}" for why in others]
            marked.append((c, found))
            if c.which == "light":
                light[c.round] = found
    for c, found in marked[1:]:
        same_records(*marked[0], c, found)
    for name, _, st, at in marked[0][1]:
        for j, i in at.items():
            if not called(st.layout.slots[j], first[i]):
                warnings.append(
                    f"{name}: no kernel name fits slot {st.layout.slots[j].name}. It was placed by its position, on "
                    f"{first[i]['name']}; set Slot.kind to the kernel's symbol to have this checked"
                )
    for c, found in marked:
        for _, _, st, at in found:
            for j in at:
                slot = st.layout.slots[j]
                lost = slot.ctas - len(st.ctas[j])
                if lost and st.ctas[j]:
                    warnings.append(f"{c}: {slot.name}: {lost} of {slot.ctas} CTAs wrote no record")
    ordered = {c.round: found for c, found in marked if c.which == "ordered"}
    for c in captures:
        if c.which == "normal" and any(
            s.get("stamped", True) for raw in c.raws.values() for s in raw["layout"]["slots"]
        ):
            raise Mismatch(
                f"{c}: the program saved stamp records, so this is not the normal build. It has to build its "
                f"kernels for {ENV} (ctamap.passes)"
            )
        if c.which == "normal":
            other = next(x for x in captures if x.which == "light" and x.round == c.round)
            warnings += check_normal(c, steps[c][0], other, steps[other][0], light[c.round])
        if c.which == "light":
            check_light(c, light[c.round])
        if c.which != "ordered":
            continue
        found = ordered[c.round]
        per = shares[c.round] = {}
        for name, _, st, at in found:
            for j, i in at.items():
                slot = st.layout.slots[j]
                if not st.ctas[j]:
                    raise Mismatch(f"{c}: {slot.name} ({name}) recorded nothing")
                if i in per:
                    raise Mismatch(f"{c}: launch {i} ({slot.name}) has records in two raw files")
                if slot.fmt != "cta1" and not st.phase_clocks[j].startswith("globaltimer_"):
                    warnings.append(f"{c}: {slot.name}: its marks are not ordered ({st.phase_clocks[j]})")
                issue[i] |= set(st.issue_phases[j])
                warps[i] = slot.warps
                names[i] = slot.name
                per[i] = phase_times(st, j)
    if not any(
        p not in (*COMM, "waited", "main", "end")
        for per in shares.values()
        for roles in per.values()
        for d in roles.values()
        for p in (*d["phases"], *d["acc"])
    ):
        raise Mismatch(
            f"GPU {device}: the ordered capture has no named phase: the kernels have no CTAMAP_PHASE marks, or the "
            f"program does not build them for {ENV}"
        )

    def describe(launches):
        row = first[launches[0]]
        i = launches[0]
        block = max(1, -(-int(row["block"][0]) * int(row["block"][1]) * int(row["block"][2]) // 32))
        out = {
            "kernel": short(row["name"]),
            "symbol": row["name"],
            "grid": list(row["grid"]),
            "block": list(row["block"]),
            "stamped": i in names,
            **_row(launches, times, shares),
        }
        if i in names:
            out.update(
                recorded_warps=min(warps[i], block),
                warps_per_cta=block,
                issue_phases=sorted(set().union(*(issue[k] for k in launches))),
            )
        return out

    each = [{"launch": i, "name": names.get(i), **describe([i])} for i in range(len(first))]
    groups: dict = defaultdict(list)
    for i, r in enumerate(first):
        groups[(r["name"], tuple(r["grid"]), tuple(r["block"]), i in names, warps.get(i))].append(i)
    kernels = [describe(launches) for launches in groups.values()]
    for k, launches in zip(kernels, groups.values()):  # a name that tells two rows of one kernel apart
        k["names"] = list(dict.fromkeys(names[i] for i in launches if i in names))
        twins = [x for x in kernels if x["kernel"] == k["kernel"]]
        which = k["names"][0] if len(k["names"]) == 1 else "x".join(map(str, k["grid"]))
        k["label"] = k["kernel"] if len(twins) == 1 else f"{k['kernel']} [{which}]"
    step = _row([0], spans, {})
    for key in ("phases", "launches", "normal_own_us", "light_own_us"):
        step.pop(key, None)
    step["overhead_basis"] = step["overhead_basis"].replace("own time", "first start to last end")
    step["launches"] = len(first)
    still = [
        abs(k[f"{w}_overhead_pct"])
        for k in each
        if not k["stamped"]
        for w in ("light", "ordered")
        if k.get(f"{w}_overhead_pct") is not None
    ]
    noise = round(median(still), 2) if still else None
    for k in kernels:
        if k["stamped"] and abs(k.get("light_overhead_pct") or 0) > threshold_pct:
            warnings.append(
                f"{k['label']}: the light marks alone move it by {k['light_overhead_pct']:+.1f} %; "
                "take its time from the normal build"
            )
        if k["stamped"] and (k.get("ordered_overhead_pct") or 0) > OTHER_KERNEL_PCT:
            warnings.append(
                f"{k['label']}: the ordered marks add {k['ordered_overhead_pct']:.0f} %, so its phase shares are those "
                "of a much slower kernel. Use fewer marks: none in every pass of a short loop"
            )
        moved = [k.get(f"{w}_overhead_pct") or 0 for w in ("light", "ordered")]
        if not k["stamped"] and max(map(abs, moved)) > threshold_pct:
            warnings.append(
                f"{k['label']}: no marks, and its own time still moved by {moved[0]:+.1f} % (light) "
                f"and {moved[1]:+.1f} % (ordered): the marked launches around it change it. "
                "Take its time from the normal build"
            )
        if k.get("issue_phases"):
            warnings.append(
                f"{k['label']}: {', '.join(k['issue_phases'])} ends at submission (ISSUE marks), not at completion"
            )
    if noise is not None and noise > threshold_pct:
        warnings.append(
            f"launches without marks moved by {noise:.1f} % between the captures: the runs did not do the same "
            "work, or the GPU was not quiet"
        )
    return {
        "device": device,
        "steps": {f"{c.round}-{c.which}": len(steps[c]) for c in captures},
        "step": step,
        "kernels": kernels,
        "launches": each,
        "unstamped_change_pct": noise,
        "warnings": warnings,
    }


def join(run, gap_us: float = 20.0, threshold_pct: float = DEFAULT_THRESHOLD_PCT) -> dict:
    """The joined document of a `ctamap pair` directory (``<round>-<pass>`` folders)."""
    run = Path(run)
    folders = sorted(
        (p for p in run.iterdir() if re.fullmatch(r"\d+-(" + "|".join(PASSES) + ")", p.name)),
        key=lambda p: (int(p.name.split("-")[0]), PASSES.index(p.name.split("-")[1])),
    )
    rounds: dict = defaultdict(set)
    for p in folders:
        number, which = p.name.split("-")
        rounds[number].add(which)
    if (
        not rounds
        or any(not {"light", "ordered"} <= x for x in rounds.values())
        or len({frozenset(x) for x in rounds.values()}) > 1
    ):
        raise Mismatch(
            f"{run}: every round needs the folders <round>-light and <round>-ordered, and -normal in all or none"
        )
    for p in folders:
        try:
            report = json.loads((p / "profile.json").read_text())
        except (OSError, ValueError) as exc:
            raise Mismatch(f"{p.name} is not a complete capture: no readable profile.json ({exc})") from None
        report = report if isinstance(report, dict) else {}
        bad = [*([report["error"]] if report.get("error") else []), *(report.get("collection_errors") or [])]
        if bad or report.get("status") != "complete":
            raise Mismatch(
                f"{p.name} is not a complete capture: "
                + ("; ".join(map(str, bad)) or f"its status is {report.get('status')!r}")
            )
    captures = [Capture(p, gap_us) for p in folders]
    have = {c: sorted(c.steps) for c in captures}
    for c in captures:
        if not have[c]:
            raise Mismatch(f"{c}: no kernel launches in the window")
        if have[c] != have[captures[0]]:
            raise Mismatch(f"GPUs {have[captures[0]]} in the {captures[0]}, {have[c]} in the {c}")
    devices = have[captures[0]]
    warnings = []
    if "normal" not in rounds[folders[0].name.split("-")[0]]:
        warnings.append(
            "no normal capture: the overhead of the light capture is unknown, and that of the ordered one is "
            "only against the light one"
        )
    if len(rounds) == 1:
        warnings.append("one round: nothing shows how much an overhead moves from run to run")
    metas = [raw.get("meta") or {} for c in captures if c.which == "ordered" for raw in c.raws.values()]
    if not all("key" in m or "inputs" in m for m in metas):
        warnings.append(
            "the raw files do not name their input (meta.key or meta.inputs): a different input with the same "
            "grids would go unnoticed"
        )
    return {
        "schema": "ctamap.pair/1",
        "units": "us",
        "rounds": len(rounds),
        "threshold_pct": threshold_pct,
        "captures": [p.name for p in folders],
        "note": "times are the light capture's; phase shares are the ordered capture's, whose times are not shown",
        "devices": [join_device(captures, d, len(devices), threshold_pct) for d in devices],
        "warnings": warnings,
    }


def render(doc: Mapping, top: int = 30) -> str:
    def over(row, which):
        v = row.get(f"{which}_overhead_pct")
        if v is None:
            return "unknown"
        each = [x for x in row[f"{which}_overhead_pct_rounds"] if x is not None]
        return f"{v:+.1f} %" + (f" ({min(each):+.1f}..{max(each):+.1f})" if len(each) > 1 else "")

    def us(x):
        return "-" if x is None else f"{x:.2f}"

    L = [f"schema: {doc['schema']}", f"note: {doc['note']}"]
    for d in doc["devices"]:
        s = d["step"]
        base = "normal build" if "normal_us" in s else "light capture"
        L += [
            "",
            f"GPU {d['device']}: one step of {s['launches']} launches, medians over "
            f"{min(d['steps'].values())} or more steps in each of {len(d['steps'])} runs",
            f"  step: {us(s['light_us'])} µs in the light capture"
            + (f", {us(s['normal_us'])} µs in the normal build" if "normal_us" in s else ""),
            f"  added time against the {base}: light {over(s, 'light')}, ordered {over(s, 'ordered')}"
            + (
                f"; launches without marks moved by {d['unstamped_change_pct']:.1f} % (noise)"
                if d["unstamped_change_pct"] is not None
                else ""
            ),
        ]
        kernels = sorted(d["kernels"], key=lambda k: -k["light_own_us"])
        early = any(abs(k["light_us"] - k["light_own_us"]) > 0.02 * k["light_us"] for k in kernels)
        W = max([6, *(len(k["label"]) for k in kernels[:top])])
        L += [
            "",
            "  µs of all launches of a kernel in one step"
            + ("; own = after the launches it waits for ended" if early else ""),
            f"  {'kernel':<{W}} {'n':>4} {'time':>9}"
            + (f" {'own':>9}" if early else "")
            + (f" {'normal':>9}" if "normal_us" in s else "")
            + f"  {'light marks add':<22} {'ordered marks add':<22}",
        ]
        for k in kernels[:top]:
            normal = k.get("normal_own_us" if early else "normal_us")
            L.append(
                f"  {k['label']:<{W}} {k['launches']:>4} {us(k['light_us']):>9}"
                + (f" {us(k['light_own_us']):>9}" if early else "")
                + (f" {us(normal):>9}" if "normal_us" in s else "")
                + f"  {over(k, 'light'):<22} {over(k, 'ordered'):<22}{'' if k['stamped'] else ' no marks'}"
            )
        if len(kernels) > top:
            L.append(f"  {len(kernels) - top} more in the JSON")
        for k in kernels[:top]:
            if not k["phases"]:
                continue
            L += [
                "",
                f"  {k['label']}: share of its recorded warps' time "
                f"({k['recorded_warps']} of {k['warps_per_cta']} per CTA), "
                "from the ordered capture",
            ]
            o = k.get("ordered_overhead_pct")
            if o is not None and o > doc["threshold_pct"]:
                L.append(
                    f"    its marks added {o:.1f} %, not evenly: a share can be off by up to about "
                    f"{100 * o / (100 + o):.0f} points"  # all of the added time in one phase
                )
            for role in dict.fromkeys(p["role"] for p in k["phases"]):
                cells = []
                for p in (p for p in k["phases"] if p["role"] == role):
                    each = p.get("share_pct_rounds") or []
                    spread = (
                        f" ({min(each):.1f}..{max(each):.1f})" if len(each) > 1 and max(each) - min(each) >= 1 else ""
                    )
                    cells.append(
                        f"{p['phase']}{' (acc)' if p['accumulated'] else ''}"
                        f"{'*' if p['phase'] in k['issue_phases'] else ''} "
                        f"{p['share_pct']:.1f} %{spread}"
                    )
                L.append(f"    {role}: " + ", ".join(cells))
    warnings = [*doc["warnings"], *(f"GPU {d['device']}: {w}" for d in doc["devices"] for w in d["warnings"])]
    if warnings:
        L += ["", *(f"WARNING: {w}" for w in warnings)]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ the command


def finish(run: Path, gap_us: float, as_json: bool, top: int) -> int:
    for stale in ("pair.json", "pair.txt"):  # first: no failure may leave an earlier result
        (run / stale).unlink(missing_ok=True)
    try:
        doc = join(run, gap_us)
    except (Mismatch, OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        print(f"ctamap pair: not joined: {exc}", file=sys.stderr)
        return 1
    text = render(doc, top)
    (run / "pair.json").write_text(json.dumps(doc, indent=1) + "\n")
    (run / "pair.txt").write_text(text + "\n")
    print(json.dumps(doc, indent=1) if as_json else text)
    print(f"ctamap pair: {run / 'pair.json'}", file=sys.stderr)
    return 0


def run_pair(
    cmd: Sequence[str],
    out: str,
    rounds: int = 2,
    normal: bool = True,
    gap_us: float = 20.0,
    as_json: bool = False,
    top: int = 30,
    **profile,
) -> int:
    """Run the captures (order reversed in every second round, so that slow drift does not favour one) and join them."""
    from .profile import run_profile

    run = Path(out).absolute()
    if not cmd or rounds < 1:
        print("ctamap pair: give the command after --, and at least one round", file=sys.stderr)
        return 2
    if run.exists() and any(run.iterdir()):
        print(f"ctamap pair: output directory is not empty: {run}", file=sys.stderr)
        return 2
    run.mkdir(parents=True, exist_ok=True)
    passes = PASSES if normal else PASSES[1:]
    for r in range(rounds):
        for which in passes if r % 2 == 0 else passes[::-1]:
            folder = run / f"{r + 1}-{which}"
            with redirect_stdout(sys.stderr):  # stdout is for the joined result
                code = run_profile(cmd, str(folder), build=False, env={ENV: which}, stdout=sys.stderr, **profile)
            if code:
                print(f"ctamap pair: the {which} capture of round {r + 1} failed, see {folder}", file=sys.stderr)
                return code
    return finish(run, gap_us, as_json, top)
