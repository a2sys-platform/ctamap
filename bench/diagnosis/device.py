"""The step of ``step.cu`` on a GPU: builds, loop counts for the wanted times, launches that all start together."""

from __future__ import annotations

from pathlib import Path
from statistics import median

import cases
import torch

from ctamap import Session, cupti
from ctamap.build import build_map, strip_private
from ctamap.codegen import compare, ptxas_info
from ctamap.nvrtc import Kernel, _ck, _cu, i32, ptr, u64

HERE = Path(__file__).resolve().parent
N, ITEMS = 1 << 20, 16 << 20  # values of x, y, z; elements that ``update`` can move
FORMS = {"normal": None, "level 1": ["CTAMAP_LEVEL=1"], "default": [], "phase ends only": ["CTAMAP_ENDS_ONLY=1"]}


class Gpu:
    def __init__(self):
        torch.cuda.init()
        self.dev = torch.device("cuda:0")
        f = lambda n: torch.ones(n, device=self.dev)  # noqa: E731
        self.x, self.y, self.z, self.w = f(2 * N), f(N), f(N), f(N)
        self.a, self.b, self.c = (f(4 * ITEMS) for _ in range(3))
        self.tiles, self.out = torch.zeros(N, dtype=torch.int32, device=self.dev), f(cases.SM * 128)
        self.flags = torch.zeros(
            256, dtype=torch.int32, device=self.dev
        )  # ready, sent, reply, go: a cache line or more apart
        self.streams = {1: torch.cuda.Stream(), 2: torch.cuda.Stream(), 3: torch.cuda.Stream()}
        self.starter = torch.cuda.Stream()  # not the default stream: that one waits for all others
        self.src, self.closed = (HERE / "step.cu").read_text(), (HERE / "closed.cu").read_text()
        self.made, self.tracer, self.ran, self.number, self.embeds = {}, cupti.KernelTracer(), 0, 0, 0
        self.rate, self.peak = {}, None

    def kernel(self, name, form="normal", q=cases.NORMAL):
        d = [f"LIVE={q['live']}"] if name == "blend" else [f"PLAIN={q['plain']}"] if name == "project" else []
        marks = FORMS[form]
        key = (name, form, *d)
        if key not in self.made:
            src = self.closed if name in ("vendor", "other_gpu", "copy") else self.src
            self.made[key] = Kernel.build(
                src, name, marks is not None, defines=d + (marks or []), arch="sm_90a"
            )  # wgmma
        return self.made[key]

    def flag(self, i):
        return ptr(self.flags.data_ptr() + 256 * i)

    def args(self, name, v):
        p = {"x": ptr(self.x), "y": ptr(self.y), "z": ptr(self.z), "w": ptr(self.w), "n": i32(N)}
        return {
            "stats": lambda: [p["w"], p["n"], i32(v["rounds"])],
            "embed": lambda: [p["x"], p["n"], i32(v["rounds"]), i32(v["after"]), self.flag(0)],
            "blend": lambda: [
                p["x"],
                p["y"],
                p["n"],
                i32(v["entries"]),
                i32(v["rounds"]),
                i32(v["slope"]),
                self.flag(0),
                i32(self.embeds * cases.SM),
                i32(v["nap"]),
                self.flag(1),
                self.flag(2),
                i32(self.number),
            ],
            "embed_blend": lambda: [p["x"], p["y"], p["n"], i32(v["rounds"])],
            "scale": lambda: [p["y"], p["z"], p["n"], i32(v["entries"]), i32(v["rounds"])],
            "update": lambda: [ptr(self.a), ptr(self.b), ptr(self.c), u64(v["n"])],
            "copy": lambda: [ptr(self.a), ptr(self.c), u64(v["n"])],
            "vendor": lambda: [p["z"], p["n"], i32(self.vendor_rounds)],
            "project": lambda: [ptr(self.tiles), ptr(self.out), i32(v["steps"])],
        }[name]()

    def step(self, q, count, form="default", session=None):
        """One step; -> {launch: (start, end) ns} of CUPTI. Every stream waits for one flag that the host sets last."""
        cu, marked = _cu(), FORMS[form] is not None
        torch.cuda.synchronize()
        self.tracer.collect()
        self.ran += 1
        self.embeds += not q["fused"]
        self.number += 1
        self.vendor_rounds = count["vendor"]
        for name in ["other_gpu", *(r[0] for r in cases.launches(q, count))]:  # loading a module waits for the streams
            self.kernel(name, "normal" if name in ("other_gpu", "vendor") else form, q)
        go = self.flags.data_ptr() + 256 * 3
        for s in self.streams.values():
            _ck(
                cu.cuStreamWaitValue32(cu.CUstream(s.cuda_stream), cu.CUdeviceptr(go), self.ran, 0),
                "wait for the start",
            )
        if not q["fused"]:
            self.kernel("other_gpu").launch(
                (1,),
                (32,),
                [self.flag(1), self.flag(2), i32(self.number), i32(int(q["reply"] * 1000))],
                self.streams[3].cuda_stream,
            )
        for name, grid, block, stream, early, values in cases.launches(q, count):
            stamp = [ptr(session.ptr(name))] if marked and name != "vendor" else []
            self.kernel(name, "normal" if name == "vendor" else form, q).launch(
                (grid,),
                (block,),
                self.args(name, values) + stamp,
                self.streams[stream].cuda_stream,
                smem=cases.ONE_PER_SM if name == "blend" else 0,
                pdl=early,
            )
        _ck(
            cu.cuStreamWriteValue32(cu.CUstream(self.starter.cuda_stream), cu.CUdeviceptr(go), self.ran, 0),
            "start",
        )
        torch.cuda.synchronize()
        want = [r[0] for r in cases.launches(q, count)]
        got = {}
        for r in self.tracer.collect():
            name = next((n for n in sorted(want, key=len, reverse=True) if cupti._is(r.name, n)), None)
            if name:
                got[name] = (r.start, r.end)
        if set(got) != set(want):
            raise RuntimeError(f"kernel records of {sorted(set(want) - set(got))} are missing")
        return got

    def map(self, q, count, form="default"):
        s = Session(cases.slots(q, count["update"]), device=self.dev)
        s.zero()
        times = self.step(q, count, form, s)
        code = {}
        for name in times:
            if name != "vendor":
                code[name] = {
                    "codegen": compare(*(ptxas_info(self.kernel(name, f, q).log, name) for f in ("normal", form)))
                }
        return strip_private(
            build_map(
                s.layout,
                s.raw(),
                cases.graph(q),
                cupti=times,
                perturbation={"kernels": code},
                meta={"peak": {"bytes_per_s": self.peak, "source": "measured (a plain copy)"}},
            )
        )

    def one(self, name, q, values, grid=cases.SM, block=256, repeats=7):
        """Median us of one kernel on an idle GPU."""
        took = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            self.tracer.collect()
            self.kernel(name, "normal", q).launch(
                (grid,), (block,), self.args(name, values), self.streams[1].cuda_stream
            )
            torch.cuda.synchronize()
            took += [(r.end - r.start) / 1000 for r in self.tracer.collect()]
        return median(took)

    def calibrate(self):
        """us per loop pass of every part, and the memory's bandwidth."""

        def slope(name, key, low, high, q=cases.NORMAL, grid=cases.SM, block=256, **rest):
            if name == "blend":  # its flags are set: nothing to wait for
                self.flags[128] = self.number
            a, b = (self.one(name, q, {**rest, key: n}, grid, block) for n in (low, high))
            return (b - a) / (high - low)

        r = self.rate
        r["turn"] = slope("stats", "rounds", 2000, 12000, grid=cases.SM // 2)
        r["chain"] = slope("embed_blend", "rounds", 2000, 12000)
        for live in (48, 320):
            q = {**cases.NORMAL, "live": live}
            r["mix", live] = slope("blend", "rounds", 20, 220, q, block=128, entries=1, slope=0, nap=32)
        r["project"] = slope("project", "steps", 200, 1200, block=128)
        r["project", 0] = slope("project", "steps", 200, 1200, {**cases.NORMAL, "plain": 0}, block=128)
        self.vendor_rounds = 2000
        a = self.one("vendor", cases.NORMAL, {})
        self.vendor_rounds = 12000
        r["vendor"] = (self.one("vendor", cases.NORMAL, {}) - a) / 10000
        r["table"] = slope("blend", "entries", 2000, 12000, block=128, rounds=1, slope=0, nap=32)
        # the bandwidth: not from ``update`` itself, which would then be at the limit however slow it is
        self.peak = max(
            32 * ITEMS / self.one("copy", cases.NORMAL, {"n": ITEMS}, grid) * 1e6 for grid in (132, 264, 528)
        )
        return {**{str(k): v for k, v in r.items()}, "peak_gb_per_s": self.peak / 1e9}

    def count(self, q):
        r = self.rate
        turn = lambda us: max(1, round(us / r["turn"]))  # noqa: E731
        chain = lambda us: max(1, round(us / r["chain"]))  # noqa: E731
        mix = lambda us: round(us / r["mix", q["live"]])  # noqa: E731
        return {
            "embed": chain(q["embed"]),
            "after": chain(q["after"]),
            "table": max(1, round(q["table"] / r["table"])),
            "mix": max(1, mix(q["mix"])),
            "slope": mix(q["slope"]),
            "prep": turn(q["prep"]),
            "work": turn(q["work"]),
            "stats": turn(q["stats"]),
            "vendor": round(q["vendor"] / r["vendor"]),
            "project": max(1, round(q["project"] / (r["project"] if q["plain"] else r["project", 0]))),
            "update": min(ITEMS, int(q["update"] * 1e-6 * self.peak / cases.BYTES)),
        }
