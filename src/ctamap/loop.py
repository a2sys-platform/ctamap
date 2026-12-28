"""One warp-uniform loop: compile device indices and host metadata from the same CUDA declaration."""
import json
import re
import zlib
from dataclasses import replace

from .record import BASE_PHASES, MAX_NAMED, Layout, Slot, parse


class Loop:
    def __init__(self, source):
        blocks = re.findall(r"/\*CTAMAP_LOOP\b(.*?)\*/", source, re.S)
        if len(blocks) != 1:
            raise ValueError("expected one /*CTAMAP_LOOP ... */ declaration")
        d = json.loads(blocks[0])
        if set(d) != {"before", "each", "after", "jobs", "requires", "windows"}:
            raise ValueError("unexpected loop declaration fields")
        self.jobs = d["jobs"]
        groups = [[x] if isinstance(x, str) else x for x in d["each"]]
        if not groups or not all(isinstance(g, list) and g for g in groups):
            raise ValueError("each needs nonempty phase groups")
        body = [x for g in groups for x in g]
        prefix, suffix = d["before"], d["after"]
        names = prefix + body + suffix + ["loop_tail"]
        if (len(set(names)) != len(names) or set(names).intersection(BASE_PHASES)
                or not all(re.fullmatch(r"[a-zA-Z_]\w*", n, re.ASCII) for n in names + list(self.jobs))
                or not self.jobs or not all(isinstance(x, str) and x.strip() for x in self.jobs.values())):
            raise ValueError("invalid or duplicate phase/role")
        self.width = len(body)
        # Last two high halves store a source fingerprint and a runtime counter.
        self.capacity = (2 * MAX_NAMED - 2 - len(prefix) - len(suffix) - 1) // self.width
        if self.capacity < 1:
            raise ValueError("loop exceeds packed record")
        repeats = range(self.capacity)
        self.phases = prefix + [x + str(i) for i in repeats for x in body] + ["loop_tail"] + suffix
        if len(set(self.phases)) != len(self.phases):
            raise ValueError("ambiguous indexed phase")
        self.tag = zlib.crc32(source.encode())
        series = {x: [x + str(i) for i in repeats] for x in body}
        edges = []
        for a, b in d["requires"]:
            for i in repeats if a in series or b in series else [0]:
                edges.append([x + str(i) if x in series else x for x in (a, b)])
        self.flow = dict(series=series, requires=edges, windows=d["windows"],
                         loop=dict(tag=self.tag, groups=groups, capacity=self.capacity))
        Layout((self.slot("check"),))

    def defines(self):
        return [f"CTAMAP_LOOP_TAG={self.tag}u", f"CTAMAP_LOOP_CAP={self.capacity}",
                f"CTAMAP_LOOP_WIDTH={self.width}", "CTAMAP_PACKED=1",
                "CTAMAP_LOOP_NAMES=" + ",".join(self.phases), "CTAMAP_LOOP_ROLES=" + ",".join(self.jobs)]

    def slot(self, name, **kwargs):
        return Slot(name, phases=tuple(self.phases), roles=tuple(self.jobs), fmt="ctamap1-packed",
                    flow=self.flow, **kwargs)

    def named_slot(self, slot, words):
        """Label jobs only when every warp of the CTA declares the same job."""
        jobs = [None] * slot.ctas
        for cta in parse(words, Layout((slot,))).ctas[0]:
            labels = {self.jobs[slot.roles[w.role]] for w in cta.warps if w.role >= 0}
            if len(cta.warps) != slot.warps or any(w.role < 0 for w in cta.warps) or len(labels) != 1:
                raise ValueError(f"{slot.name} CTA {cta.cta}: incomplete or mixed jobs")
            jobs[cta.cta] = labels.pop()
        if None in jobs:
            raise ValueError(f"{slot.name}: missing CTA")
        return replace(slot, cta_jobs=tuple(jobs))
