"""The marks themselves, on a GPU.   python marks.py OUT

1. Truth: a known delay goes into the producer, one named phase or the other GPU, in all blocks or in one. ``reader`` gets the
   map alone and names the place that grew most against maps without a delay.
2. Cost: the kernels of ``step.cu`` in four builds, one after the other in an order that is new in every round."""

import json
import random
import sys
from pathlib import Path
from statistics import median

import cases
import device
import torch

from ctamap import Graph, Session, Slot
from ctamap.build import build_map, strip_private
from ctamap.nvrtc import Kernel, _ck, _cu, i32, ptr

LATE, REPEATS, ROUNDS, ONE = 20000, 12, 24, 57  # ns; the block that is late when only one is
NAMED = ("load", "compute", "sent", "received", "store")
PLACE = {
    "make": "producer",
    "load": "phase load",
    "compute": "phase compute",
    "sent": "phase sent",
    "received": "peer",
    "store": "phase store",
    "end": "phase end",
}


def lengths(m):
    """Map -> {place: us}: the producer, and the phases of the block that ended last."""
    node = {n["name"]: n for n in m["nodes"]}
    work = node["work"]
    row = work["warps"][str(max(work["ctas"], key=lambda r: r[5])[0])][0]
    at = dict(zip(work["phases"], row[2:]))
    found, before = (
        {"make": max(r[5] for r in node["make"]["ctas"]) - min(r[2] for r in node["make"]["ctas"])},
        at["waited"],
    )
    for name in (*NAMED, "end"):
        found[name], before = at[name] - before, at[name]
    return found


def reader(m, clean):
    now = lengths(m)
    more = {k: now[k] - median(c[k] for c in clean) for k in now}
    where = max(more, key=more.get)
    return PLACE[where], round(more[where], 2)


def truth(g):
    src = (Path(__file__).parent / "delays.cu").read_text()
    K = {"make": Kernel.build(src, "make"), "peer": Kernel.build(src, "peer"), "work": Kernel.build(src, "work", True)}
    s = Session(
        [Slot("make", grid=(cases.SM,), stamped=False), Slot("work", grid=(cases.SM,), phases=NAMED)], device=g.dev
    )
    flags = torch.zeros(256, dtype=torch.int32, device=g.dev)
    x, y, n, number = g.x, g.y, device.N, 0
    cu, go = _cu(), flags.data_ptr() + 512

    def run(kind=None, only=-1):
        nonlocal number
        number += 1
        torch.cuda.synchronize()
        g.tracer.collect()
        s.zero()
        late = lambda k: LATE if kind == k else 0  # noqa: E731
        where = {"phase load": 0, "phase compute": 1, "phase store": 2}.get(kind, -1)
        one, two = g.streams[1].cuda_stream, g.streams[2].cuda_stream
        for st in (one, two):
            _ck(cu.cuStreamWaitValue32(cu.CUstream(st), cu.CUdeviceptr(go), number, 0), "wait for the start")
        K["peer"].launch((1,), (32,), [ptr(flags), ptr(flags.data_ptr() + 256), i32(number), i32(late("peer"))], two)
        K["make"].launch((cases.SM,), (256,), [ptr(x), i32(n), i32(late("producer"))], one)
        K["work"].launch(
            (cases.SM,),
            (256,),
            [
                ptr(x),
                ptr(y),
                i32(n),
                i32(1500),
                ptr(flags),
                ptr(flags.data_ptr() + 256),
                i32(number),
                i32(where),
                i32(LATE if where >= 0 else 0),
                i32(only),
                ptr(s.ptr("work")),
            ],
            one,
            pdl=True,
        )
        _ck(
            cu.cuStreamWriteValue32(
                cu.CUstream(torch.cuda.current_stream().cuda_stream), cu.CUdeviceptr(go), number, 0
            ),
            "start",
        )
        torch.cuda.synchronize()
        got = {r.name.split("(")[0]: (r.start, r.end) for r in g.tracer.collect()}
        return strip_private(
            build_map(
                s.layout,
                s.raw(),
                Graph.chain(s.layout.names, programmatic=["work"]),
                cupti={k: got[k] for k in ("make", "work")},
            )
        )

    for _ in range(10):
        run()
    clean = [lengths(run()) for _ in range(REPEATS)]
    control = [reader(run(), clean) for _ in range(REPEATS)]
    kinds = ("producer", "phase load", "phase compute", "phase store", "peer")
    todo = [(k, o) for k in kinds for o in ((-1,) if k in ("producer", "peer") else (-1, ONE)) for _ in range(REPEATS)]
    random.Random(1).shuffle(todo)
    rows = []
    for kind, only in todo:
        said, grew = reader(run(kind, only), clean)
        rows.append(
            {
                "delayed": kind,
                "blocks": "one" if only >= 0 else "all",
                "said": said,
                "grew_us": grew,
                "right": said == kind and 0.75 * LATE <= grew * 1000 <= 1.25 * LATE,
            }
        )
    table = {}
    for r in rows:
        t = table.setdefault(f"{r['delayed']}, {r['blocks']}", {"n": 0, "right": 0, "grew_us": []})
        t["n"], t["right"] = t["n"] + 1, t["right"] + r["right"]
        t["grew_us"].append(r["grew_us"])
    return {
        "right": sum(r["right"] for r in rows),
        "of": len(rows),
        "largest growth without a delay, us": max(g for _, g in control),
        "table": {
            k: {**t, "grew_us": [min(t["grew_us"]), median(t["grew_us"]), max(t["grew_us"])]}
            for k, t in sorted(table.items())
        },
        "wrong": [r for r in rows if not r["right"]],
    }


def cost(g):
    """Kernel times and the step's time in each build, as change against the normal build of the same round."""
    q = {**cases.NORMAL, "embed": 15.0, "mix": 12.0, "work": 8.0, "update": 20.0, "project": 15.0}
    count, got, pick = g.count(q), {f: [] for f in device.FORMS}, random.Random(2)
    s = Session(cases.slots(q, count["update"]), device=g.dev)
    for r in range(ROUNDS + 3):
        for form in pick.sample(list(device.FORMS), len(device.FORMS)):
            t = g.step(q, count, form, s)
            if r >= 3:
                row = {k: (b - a) / 1000 for k, (a, b) in t.items() if k != "vendor"}
                got[form].append(
                    {**row, "step": (max(b for _, b in t.values()) - min(a for a, _ in t.values())) / 1000}
                )
    out = {}
    for name in got["normal"][0]:
        out[name] = {"normal_us": round(median(x[name] for x in got["normal"]), 2)}
        for form in device.FORMS:
            each = sorted(100 * (x[name] / b[name] - 1) for x, b in zip(got[form], got["normal"]))
            if form != "normal":
                out[name][form] = {
                    "pct": round(median(each), 2),
                    "middle_half": [round(each[len(each) // 4], 2), round(each[-len(each) // 4 - 1], 2)],
                }
    return {"rounds": ROUNDS, "kernels": out}


if __name__ == "__main__":
    g = device.Gpu()
    g.calibrate()
    done = {}
    for part in (truth, cost):
        done[part.__name__] = part(g)
        print(json.dumps({part.__name__: done[part.__name__]}, indent=1), flush=True)
        Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
        (Path(sys.argv[1]) / "marks.json").write_text(json.dumps(done, indent=1))
