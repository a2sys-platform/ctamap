"""The cases of the diagnosis benchmark: one step of model-free kernels (``step.cu``), one thing changed per case, and what a
right answer is. Nothing here may reach the reader of a map: ``ask.py`` shows only the source, the launches and the output."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # this tree's ctamap, not an installed one
from ctamap import Graph, Slot  # noqa: E402

# what each part of the step takes, in us. ``run.py`` turns them into loop counts on the GPU it runs on.
NORMAL = dict(
    embed=6.0,
    after=0.5,
    table=1.0,
    mix=6.0,
    slope=0.0,
    nap_ns=32,
    reply=1.0,
    prep=1.0,
    work=5.0,
    stats=1.0,
    update=4.0,
    vendor=2.0,
    project=4.0,
    live=48,
    plain=1,
    fused=0,
)

CAUSES = {
    "wgmma_serialized": "the compiler serialized the tensor-core instructions",
    "registers_spilled": "the compiler keeps registers in memory",
    "work_behind_a_wait": "work that does not need the awaited data runs only after the wait",
    "shared_sms": "blocks of another launch take a part of the same SMs",
    "slow_producer": "this launch works for that long, and the one after it has to wait for it",
    "slow_handoff": "the data is ready long before the consumer notices",
    "slow_peer": "another GPU answers late",
    "hardware_limit": "the kernel already runs at the limit of the memory or of the arithmetic units",
    "uneven_blocks": "some blocks have more work than the others",
    "exposed_by_the_last_change": "the last change made another part shorter and brought this work, hidden before, onto the critical path",
    "cannot_tell": "the given material does not show why",
}
DIRECTIONS = {
    "overlap_wgmma": "rewrite so that the tensor-core instructions overlap again",
    "fewer_live_values": "keep fewer values alive per thread",
    "do_it_before_the_wait": "do the independent work earlier, while the kernel before still runs",
    "move_the_other_launch": "start the other launch later or keep it off these SMs",
    "faster_producer": "make the kernel before it faster",
    "faster_signal": "change how the consumer learns that the data is ready",
    "look_at_the_other_gpu": "leave this GPU's kernels alone and look at the other GPU",
    "nothing_to_gain_here": "leave this kernel as it is and look elsewhere",
    "share_work_evenly": "give all blocks the same amount of work",
    "look_inside_first": "mark or profile this kernel before choosing",
    "faster_code_here": "speed up this kernel's own code in general",
}


def _case(change, cause, launch, phases, directions, before=None):
    return dict(
        quantities={**NORMAL, **change},
        before={**NORMAL, **before} if before else None,
        causes=cause if isinstance(cause, tuple) else (cause,),
        launch=launch,
        phases=phases,
        directions=directions,
    )


CASES = {
    "c01": _case(dict(project=30.0, plain=0), "wgmma_serialized", "project", ("products",), ("overlap_wgmma",)),
    "c02": _case(dict(mix=28.0, live=320), "registers_spilled", "blend", ("mix",), ("fewer_live_values",)),
    "c03": _case(dict(embed=18.0, table=26.0), "work_behind_a_wait", "blend", ("table",), ("do_it_before_the_wait",)),
    "c04": _case(dict(embed=12.0, stats=50.0), "shared_sms", "embed", ("out",), ("move_the_other_launch",)),
    "c05": _case(dict(embed=32.0), "slow_producer", "embed", ("out",), ("faster_producer", "faster_code_here")),
    "c06": _case(dict(embed=8.0, nap_ns=30000), "slow_handoff", "blend", ("wait_ready",), ("faster_signal",)),
    "c07": _case(dict(reply=28.0), "slow_peer", "blend", ("received",), ("look_at_the_other_gpu",)),
    "c08": _case(dict(update=40.0), "hardware_limit", "update", ("stream",), ("nothing_to_gain_here",)),
    "c09": _case(dict(slope=26.0), "uneven_blocks", "blend", ("mix",), ("share_work_evenly",)),
    "c10": _case(
        dict(embed=12.0, prep=20.0, fused=1),
        # all are true: what changed, and what is wrong now. ``started_late`` is the tool's word, readers do not have it
        ("exposed_by_the_last_change", "work_behind_a_wait", "started_late"),
        "scale",
        ("prep",),
        ("do_it_before_the_wait",),
        before=dict(embed=16.0, prep=20.0),
    ),
    # a fault that is there but does not matter, beside the one that does
    "c12": _case(
        dict(embed=32.0, plain=0), "slow_producer", "embed", ("out",), ("faster_producer", "faster_code_here")
    ),
    "c13": _case(
        dict(embed=18.0, table=26.0, mix=3.0, live=320),
        "work_behind_a_wait",
        "blend",
        ("table",),
        ("do_it_before_the_wait",),
    ),
    "c11": _case(dict(vendor=30.0), "cannot_tell", "vendor", (None,), ("look_inside_first",)),
}
# What looks like a fault in the source or the launches and costs next to nothing. Without it a reader of the launches alone
# would see which value is odd. Half of these, drawn anew for every repeat, go into every case where they stay harmless.
HARMLESS = {
    "plain": 0,
    "nap_ns": 1500,
    "slope": 2.5,
    "table": 2.5,
    "prep": 3.0,
    "reply": 2.5,
}


def quantities(name, repeat=0):
    """(the step, the step before the last change or None) of a case, with its harmless oddities."""
    c, pick = CASES[name], random.Random(f"{name} {repeat}")
    fault = {k for q in (c["quantities"], c["before"] or NORMAL) for k in q if q[k] != NORMAL[k]}
    big_mix = fault & {"mix", "slope"}  # uneven work would then matter
    free = [k for k in HARMLESS if k not in fault and not (big_mix and k == "slope")]
    odd = {k: HARMLESS[k] for k in pick.sample(free, (len(free) + 1) // 2)}
    return {**c["quantities"], **odd}, {**c["before"], **odd} if c["before"] else None


PLAIN_CASE = _case({}, None, None, (), ())  # nothing wrong: the noise of the tool

SM, BYTES = 132, 48  # blocks of a full wave; bytes that ``update`` moves per element
MOVERS = 4 * SM  # blocks of ``update``: one per SM has too few loads under way to fill the memory's bandwidth


def slots(q, elements=0):
    def s(name, grid, **kw):
        return Slot(name, name, (grid,), phases=PHASES, **kw)

    front = (
        [s("embed_blend", SM)]
        if q["fused"]
        else [s("embed", SM), s("blend", SM, waits={"wait_ready": {"on": "embed", "until": "out"}})]
    )
    return [
        *front,
        s("scale", SM),
        s("update", MOVERS, needs={"bytes": BYTES * elements} if elements else None),
        Slot("vendor", "vendor", (SM,), stamped=False),
        s("project", SM),
        s("stats", SM // 2),
    ]


PHASES = (
    "table",
    "wait_ready",
    "fetch",
    "mix",
    "sent",
    "received",
    "store",
    "out",
    "tail",
    "prep",
    "work",
    "stream",
    "load",
    "products",
)


def graph(q):
    names = [s.name for s in slots(q)]
    chain = names[:-1]  # stats runs beside them, on a stream of its own
    g, early = Graph(names), {"blend"} | (set() if q["fused"] else {"scale"})
    for a, b in zip(chain, chain[1:]):
        g.edge(a, b, "programmatic" if b in early else "completion")
    return g


ONE_PER_SM = (
    120 << 10
)  # bytes of shared memory: two blocks of ``blend`` do not fit on one SM. Without it a few did, and ran slower


def launches(q, count):
    """What the host does: (launch, grid, block, stream, started early, {argument: value}). ``count``: quantity -> loop count."""
    rows = [("stats", SM // 2, 256, 2, False, {"rounds": count["stats"]})]
    if q["fused"]:
        rows += [("embed_blend", SM, 256, 1, False, {"rounds": count["embed"]})]
    else:
        rows += [
            ("embed", SM, 256, 1, False, {"rounds": count["embed"], "after": count["after"]}),
            (
                "blend",
                SM,
                128,  # with all registers in use two such blocks fit on an SM; of 256 threads only one would
                1,
                True,
                {"entries": count["table"], "rounds": count["mix"], "slope": count["slope"], "nap": q["nap_ns"]},
            ),
        ]
    return rows + [
        ("scale", SM, 256, 1, not q["fused"], {"entries": count["prep"], "rounds": count["work"]}),
        ("update", MOVERS, 256, 1, False, {"n": count["update"]}),
        ("vendor", SM, 256, 1, False, {}),
        ("project", SM, 128, 1, False, {"steps": count["project"]}),
    ]


def launch_text(q, count):
    """The launches as the reader sees them."""
    out = []
    for name, grid, block, stream, early, args in launches(q, count):
        out.append(
            f"{name}: grid {grid}, block {block}, stream {stream}"
            + (", programmatic dependent launch" if early else "")
            + (f", {ONE_PER_SM >> 10} KB of shared memory" if name == "blend" else "")
            + "".join(f", {k}={v}" for k, v in args.items())
        )
    return "\n".join(out) + ("\nbuild of blend: -DLIVE=%d; build of project: -DPLAIN=%d" % (q["live"], q["plain"]))
