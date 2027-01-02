"""The marks themselves, on a GPU.   python marks.py OUT [BUILD.py ...]

1. Truth: a known delay goes into the producer, one named phase or the other GPU, in all blocks or in one. ``reader`` gets the
   map alone and names the place that grew most against maps without a delay.
2. Cost: the kernels of ``step.cu`` in four builds, one after the other in an order that is new in every round."""

import importlib.util
import json
import random
import sys
import traceback
from pathlib import Path
from statistics import median

import cases
import device
import torch

from ctamap import Graph, Session, Slot
from ctamap.build import build_map, strip_private
from ctamap.nvrtc import Kernel, _ck, _cu, i32, ptr

LATE, REPEATS, ROUNDS, ONE = 20000, 12, 24, 57  # ns; the block that is late when only one is
PHASES = ("load", "compute", "wait_turn", "turns", "sent", "received", "store")
NAMED = tuple(p for p in PHASES if p != "wait_turn")  # that one is summed over a loop in turns
PLACE = {
    "make": "producer",
    "load": "phase load",
    "compute": "phase compute",
    "wait_turn": "a wait in a loop",
    "turns": "phase turns",
    "sent": "phase sent",
    "received": "peer",
    "store": "phase store",
    "end": "phase end",
}


def lengths(m):
    """Map -> {place: us}: the producer, and the phases of the block that ended last."""
    node = {n["name"]: n for n in m["nodes"]}
    work = node["work"]
    last = str(max((r for r in work["ctas"] if str(r[0]) in work["warps"]), key=lambda r: r[5])[0])
    row = work["warps"][last][0]
    at = dict(zip(work["phases"], row[2:]))
    found, before = (
        {"make": max(r[5] for r in node["make"]["ctas"]) - min(r[2] for r in node["make"]["ctas"])},
        at["waited"],
    )
    for name in (*NAMED, "end"):
        found[name], before = at[name] - before, at[name]
    found["wait_turn"] = sum(us for _, phase, us, _ in work["acc"][last] if phase == "wait_turn")
    found["turns"] -= found["wait_turn"]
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
        [Slot("make", grid=(cases.SM,), stamped=False), Slot("work", grid=(cases.SM,), phases=PHASES)], device=g.dev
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
        where = {"phase load": 0, "phase compute": 1, "phase store": 2, "a wait in a loop": 3}.get(kind, -1)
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
            cu.cuStreamWriteValue32(cu.CUstream(g.starter.cuda_stream), cu.CUdeviceptr(go), number, 0),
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
    kinds = ("producer", "phase load", "phase compute", "phase store", "a wait in a loop", "peer")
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


def changes(got):
    """{form: [{name: us} per round]} -> per name the change against the first form in the same round, in percent."""
    out, (base, *forms) = {}, list(got)
    for name in got[base][0]:
        out[name] = {f"{base}_us": round(median(x[name] for x in got[base]), 2)}
        for form in forms:
            each = sorted(100 * (x[name] / b[name] - 1) for x, b in zip(got[form], got[base]))
            n = len(each)
            out[name][form] = {
                "pct": round(median(each), 2),
                "middle_half": [round(each[n // 4], 2), round(each[n - 1 - n // 4], 2)],
            }
    return out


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
    return {"rounds": ROUNDS, "kernels": changes(got)}


def cost_of(path):
    """The same for kernels of an engine. ``path``: a Python file with forms() (the first one without marks), cases(), run(case, form) ->
    {"kernel_us": {name: us}, "step_us"?, "out": a number over the result} and, if it likes, code(case)."""
    sys.path.insert(0, str(Path(path).resolve().parent))
    spec = importlib.util.spec_from_file_location("given", path)
    given = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(given)
    forms, pick, out = given.forms(), random.Random(3), {}
    for case in given.cases():
        got, prints = {f: [] for f in forms}, set()
        for r in range(ROUNDS + 3):
            for form in pick.sample(forms, len(forms)):
                one = given.run(case, form)
                prints.add(one["out"])
                if r >= 3:
                    got[form].append({**one["kernel_us"], **({"step": one["step_us"]} if one.get("step_us") else {})})
        out[case] = {
            "same results": len(prints) == 1,
            "times": changes(got),
            "code": given.code(case) if hasattr(given, "code") else None,
        }
    return out


if __name__ == "__main__":
    out, built = Path(sys.argv[1]), sys.argv[2:]
    out.mkdir(parents=True, exist_ok=True)
    done, g = {}, None
    for name, part in (
        ("truth", lambda: truth(g)),
        ("cost", lambda: cost(g)),
        *((p, lambda p=p: cost_of(p)) for p in built),
    ):
        try:
            if g is None:
                g = device.Gpu()
                g.calibrate()
            done[name] = part()
        except Exception:  # the other parts still run
            done[name] = {"broken": traceback.format_exc()[-3000:]}
        print(json.dumps({name: done[name]}, indent=1), flush=True)
        (out / "marks.json").write_text(json.dumps(done, indent=1))
    sys.exit(any("broken" in v for v in done.values()))
