"""Random small steps with a known schedule: flags, grid waits, early starts, SM slots, waits nobody explains. The walk has
to find the path that the schedule was built with."""
import random
from collections import Counter

import synth

from ctamap.build import build_map
from ctamap.graph import Graph
from ctamap.record import Layout, Slot


def step(seed):
    """2 to 4 launches of 1 or 2 blocks. Every block knows what released it (``cause``) and what ended each of its waits."""
    rng = random.Random(seed)

    def ns(lo, hi):
        return rng.randrange(lo, hi, 10)

    n = rng.randint(2, 4)
    names, slots, edges, blocks = "abcd"[:n], [], [], {}
    for j in range(n):
        grid = rng.randint(1, 2)
        preds = [p for p in range(j) if rng.random() < .7]
        full = [p for p in preds if rng.random() < .5]  # waited for at the start; of the others one by a flag
        flag = [p for p in preds if p not in full][:1]
        edges += [(p, j) for p in full + flag]
        unknown, waves = rng.random() < .4, grid == 2 and rng.random() < .4
        phases = ["setup", *(["wait_f"] if flag else []), "mid", *(["wait_u"] if unknown else []), "store", "tail"]
        same = bool(flag) and slots[flag[0]].grid[0] == grid and rng.random() < .5
        waits = {"wait_f": {"on": names[flag[0]], "until": "store", **({"match": "same"} if same else {})}} if flag else None
        slots.append(Slot(names[j], grid=(grid,), phases=tuple(phases), waits=waits))
        held = max(((blocks[p, c]["e"], p, c) for p in full for c in range(slots[p].grid[0])), default=None)
        if held is None:
            first = ns(0, 3000)
        elif rng.random() < .5 and held[0] > 1300:
            first = ns(0, held[0] - 1200)
        else:
            first = held[0] + ns(100, 2500)
        for c in range(grid):
            x = blocks[j, c] = {"ops": [], "st": {}}
            if waves and c == 1:  # the second block starts when the first has left the SM
                x["s"] = blocks[j, 0]["e"] + ns(50, 900)
                x["w"], x["cause"], x["sm"] = x["s"] + ns(50, 200), ("slot", (j, 0)), blocks[j, 0]["sm"]
            else:
                x["s"] = first + 10 * c
                x["w"] = max(x["s"] + ns(50, 200), held[0] + ns(50, 1500) if held and first <= held[0] else 0)
                x["cause"], x["sm"] = ("grid", held[1:]) if held else ("free", None), 10 * j + c
            t = x["w"]
            for p in phases:
                a = t
                if p == "wait_f":
                    done = [(blocks[flag[0], k]["st"]["store"], k) for k in range(slots[flag[0]].grid[0]) if not same or k == c]
                    at, k = max(done, key=lambda d: (d[0], -d[1]))
                    t = max(a + ns(50, 200), at + ns(50, 900))
                    x["ops"].append(("flag", a, t, (flag[0], k), at))
                else:
                    t += ns(500, 6000) if p == "wait_u" else ns(300, 7000)
                    x["ops"].append(("wait" if p == "wait_u" else "work", a, t, None, None))
                x["st"][p] = t
            x["e"] = t
    return names, slots, edges, blocks


def truth(names, blocks):
    """(ns per label back from the last block, where the schedule no longer says why a block started)."""
    k = max(blocks, key=lambda b: (blocks[b]["e"], b))
    t, out = blocks[k]["e"], []
    while True:
        x, name, jumped = blocks[k], names[k[0]], False
        for kind, a, b, p, at in reversed(x["ops"]):
            if b > t:
                continue
            if kind != "flag":
                out.append((f"{kind} {name}", a, b))
            elif at > a:
                out.append((f"handoff {names[p[0]]} {name}", at, b))
                k, t, jumped = p, at, True
                break
            else:
                out.append((f"handoff {names[p[0]]} {name}", a, b))
            t = a
        if jumped:
            continue
        cause, p = x["cause"]
        if cause == "free":
            return out, x["w"]
        out.append((f"slot {name}" if cause == "slot" else f"handoff {names[p[0]]} {name}", blocks[p]["e"], x["w"]))
        k, t = p, blocks[p]["e"]


def total(parts):
    out = Counter()
    for label, a, b in parts:
        out[label] += b - a
    return out


def test_the_walk_finds_the_path_of_random_steps():
    wrong, steps = [], 3000
    for seed in range(steps):
        names, slots, edges, blocks = step(seed)
        graph = Graph(list(names))
        for a, b in edges:
            graph.edge(names[a], names[b], "programmatic")
        layout = Layout(tuple(slots))
        rows = {(j, c): {"sm": x["sm"], "warps": {0: {"start": x["s"], "waited": x["w"], "end": x["e"], "phases": {
            slots[j].all_phases.index(p): t for p, t in x["st"].items()}}}} for (j, c), x in blocks.items()}
        m = build_map(layout, synth.ctamap1(layout, rows), graph)
        assert abs(sum(s["end"] - s["start"] for s in m["path"]) - m["span_us"]) < .05, seed
        assert all(s["end"] >= s["start"] for s in m["path"]), seed
        want, cut = truth(names, blocks)
        origin = min(x["s"] for x in blocks.values())
        got = total((f"handoff {s['producer'][0]} {s['node']}" if s["kind"] == "handoff" else f"{s['kind']} {s['node']}",
                     max(1000 * s["start"], cut - origin), 1000 * s["end"]) for s in m["path"] if 1000 * s["end"] > cut - origin)
        want = total(want)
        if any(abs(want[k] - got[k]) > 20 for k in {*want, *got}):
            wrong.append(seed)
    # Left: blocks whose flag producer ended before or near their release. What released them was another producer's end or
    # a free SM slot; the stamps do not say so, and the walk takes the end of the flag producer.
    assert len(wrong) <= .015 * steps, wrong[:10]
