"""Maps kept per version and step shape (µSmith App. H: every promoted version is mapped and compared with the
previous map).

Layout under a root directory::

    <root>/index.jsonl                 one JSON line per stored map (append-only, locked)
    <root>/<version>/<key>.json.gz     the map (ctamap.map/1)
    <root>/<version>/<key>.html        its viewer page (ctamap.view)
    <root>/<version>/<key>~2.json.gz   the same version mapped again: what differs between the two is noise
    <root>/proposals.jsonl             one JSON line per proposal: the path segment it cuts and its target length

``key`` names the step shape (``decode_B1``, ``prefill_C1024``, plus ``_rank<r>`` on multi-GPU maps); ``version``
names the kept version (e.g. a commit). ``previous(root, key, version)`` is the map ``ctamap diff --root`` compares
against: the last one stored for the same key before this version.

Proposals (µSmith App. H: "each new proposal then names the segment of the path that it cuts and how short that
segment can get"): ``propose(root, key, segment, target_us, by, base_version)`` records one; ``ctamap diff --root`` shows
every proposal on the key whose base is the compared previous version, with the segment's length before and after
and whether the target was reached. ``segment`` is a ``diff.segments`` name (``work <node>``, ``handoff <producer>
-> <node>``, ...), ``kind <kind> <work|handoff|slot|launch|wait_producer>`` (the path's total of one kernel kind,
``by_kind_us``), ``total <category>`` (``totals_us``) or ``span``.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import time
from typing import Mapping, Optional

INDEX = "index.jsonl"
PROPOSALS = "proposals.jsonl"
_SAFE = re.compile(r"[^A-Za-z0-9._+-]")


def _safe(s: str) -> str:
    """Names are used as file names as they are: letters, digits, '.', '_', '+', '-' only (no silent rewriting, so
    two names can never share a file)."""
    s = str(s)
    if not s or s in (".", "..") or _SAFE.search(s):
        raise ValueError(f"bad name {s!r}: use letters, digits, '.', '_', '+', '-'")
    return s


def summary(m: Mapping) -> dict:
    return {"span_us": m.get("span_us"), "totals_us": m.get("totals_us", {}), "nodes": len(m.get("nodes", [])),
            "path_segments": len(m.get("path", [])), "missing_records": m.get("missing_records"),
            "counters": bool(m.get("counters"))}


def store(root: str, version: str, key: str, m: Mapping, html: Optional[str] = None,
          meta: Optional[Mapping] = None, replace: bool = False) -> dict:
    """Write the map (and its page) under ``root/version/`` and append one index line; returns the entry. The stored
    map keeps its ``meta`` and gets ``meta.key`` / ``meta.version`` (so commands that read it name it); the index line
    carries the map's ``meta`` (plain values) merged with ``meta`` given here."""
    v, k = _safe(version), _safe(key)
    m = dict(m)
    m["meta"] = {**dict(m.get("meta") or {}), "key": key, "version": version}
    d = os.path.join(root, v)
    os.makedirs(d, exist_ok=True)
    n = sum(1 for e in index(root) if e["key"] == key and e["version"] == version)
    k = f"{k}~{n + 1}" if n and not replace else k  # a repeat of the version: both stay, their difference is the noise
    if replace and n:  # the maps of this version and key were wrong: only the new one counts from now on
        entries = [e for e in index(root) if (e["key"], e["version"]) != (key, version)]
        ip = os.path.join(root, INDEX)
        with open(ip + ".tmp", "w") as f:
            f.writelines(json.dumps(e, sort_keys=True) + "\n" for e in entries)
        os.replace(ip + ".tmp", ip)
    path = os.path.join(d, f"{k}.json.gz")
    tmp = f"{path}.tmp{os.getpid()}"
    with gzip.open(tmp, "wt") as f:
        json.dump(m, f)
    os.replace(tmp, path)
    entry = {"version": version, "key": key, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "map": os.path.relpath(path, root), **summary(m),
             "meta": {**{mk: mv for mk, mv in m["meta"].items() if not isinstance(mv, (dict, list))},
                      **dict(meta or {})}}
    if html is not None:
        hp = os.path.join(d, f"{k}.html")
        with open(hp + ".tmp", "w") as f:
            f.write(html)
        os.replace(hp + ".tmp", hp)
        entry["html"] = os.path.relpath(hp, root)
    line = json.dumps(entry, sort_keys=True) + "\n"
    ip = os.path.join(root, INDEX)
    with open(ip, "a") as f:
        try:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX)
        except (ImportError, OSError):
            pass
        f.write(line)
    return entry


def index(root: str) -> list[dict]:
    ip = os.path.join(root, INDEX)
    if not os.path.exists(ip):
        return []
    out = []
    with open(ip) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def load(root: str, entry: Mapping) -> dict:
    from .mapjson import upgrade

    with gzip.open(os.path.join(root, entry["map"]), "rt") as f:
        return upgrade(json.load(f))


def latest(root: str, key: str, version: Optional[str] = None) -> Optional[dict]:
    """The last entry for ``key`` (of ``version`` if given)."""
    es = [e for e in index(root) if e["key"] == key and (version is None or e["version"] == version)]
    return es[-1] if es else None


def repeats(root: str, entry: Mapping) -> list[dict]:
    """The other maps kept for the version and key of ``entry``: the same kernels, measured again."""
    return [e for e in index(root) if (e["key"], e["version"]) == (entry["key"], entry["version"])
            and e["map"] != entry["map"]]


def previous(root: str, key: str, version: str) -> Optional[dict]:
    """The last entry for ``key`` stored before the first entry of ``version`` (another version)."""
    es = index(root)
    first = next((i for i, e in enumerate(es) if e["key"] == key and e["version"] == version), len(es))
    prev = [e for e in es[:first] if e["key"] == key and e["version"] != version]
    return prev[-1] if prev else None


def _append(path: str, line: str) -> None:
    with open(path, "a") as f:
        try:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX)
        except (ImportError, OSError):
            pass
        f.write(line)


def propose(root: str, key: str, segment: str, target_us: float, by: str, base_version: Optional[str] = None,
            note: str = "") -> dict:
    """Record a proposal against the map of ``key`` (``base_version``: the version it starts from; default the latest
    stored for the key). Returns the entry (with the segment's current length when the base map has it)."""
    from . import diff as mapdiff

    base = latest(root, key, base_version)
    if base is None:
        raise ValueError(f"no map for {key} {base_version or ''}")
    cur = mapdiff.segment_value(load(root, base), segment)
    e = {"key": key, "segment": segment, "target_us": float(target_us), "by": by, "base_version": base["version"],
         "base_us": cur, "note": note, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    os.makedirs(root, exist_ok=True)
    _append(os.path.join(root, PROPOSALS), json.dumps(e, sort_keys=True) + "\n")
    return e


def proposals(root: str, key: Optional[str] = None) -> list[dict]:
    p = os.path.join(root, PROPOSALS)
    if not os.path.exists(p):
        return []
    out = []
    with open(p) as f:
        for ln in f:
            try:
                e = json.loads(ln)
            except ValueError:  # a torn or hand-edited line: skip it, keep the others
                continue
            if isinstance(e, dict) and "key" in e and "segment" in e and (key is None or e["key"] == key):
                out.append(e)
    return out
