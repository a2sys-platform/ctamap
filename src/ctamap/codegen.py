"""Code-generation side effects of stamping, checked on a real compiler.

- ``strip_source(src)``: the source with every ctamap mark, the include and the stamp parameter removed - the
  uninstrumented kernel as its author would have written it.
- ``off_identity(src, kernels)``: the normal build (CTAMAP off) of the instrumented source against the build of the
  stripped source; the kernels' machine code (the ``.text.<kernel>`` sections of the two cubins) must be byte-identical.
  That is the "default build is free of instrumentation" guarantee.
- ``compare(normal, stamped)``: registers, local memory, shared memory and occupancy
  of the two builds; ``occupancy_changed`` is a failure (``ctamap check-kernel --build`` exits non-zero), more
  registers within the same occupancy is reported.
"""
from __future__ import annotations

import re
import struct
from typing import Mapping, Optional, Sequence

_MARK = re.compile(r"\bCTAMAP_[A-Z_]+\b")


def _balanced(src: str, i: int) -> int:
    """Index after the parenthesised group starting at src[i] == '('."""
    depth = 0
    for j in range(i, len(src)):
        if src[j] == "(":
            depth += 1
        elif src[j] == ")":
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError("unbalanced parentheses")


def strip_source(src: str) -> str:
    """Remove ``#include <ctamap/ctamap.cuh>``, ``CTAMAP_PARAM`` / ``CTAMAP_FWD_PARAM`` / ``CTAMAP_FWD`` and every
    ``CTAMAP_*(...)`` mark. A mark statement becomes an empty statement ``;`` (so ``if (c) CTAMAP_PHASE(x);`` keeps
    its meaning); marks in comments and preprocessor lines are left alone."""
    from .check import _blank

    src = re.sub(r'^[ \t]*#[ \t]*include[ \t]*[<"]ctamap/ctamap\.cuh[>"][^\n]*\n', "", src, flags=re.M)
    code = _blank(src)
    pp = set()
    pos = 0
    for ln in src.splitlines(keepends=True):
        if ln.lstrip().startswith("#"):
            pp.update(range(pos, pos + len(ln)))
        pos += len(ln)
    out, i = [], 0
    for m in _MARK.finditer(code):
        if m.start() < i or m.start() in pp:
            continue
        out.append(src[i:m.start()])
        j = m.end()
        k = j
        while k < len(src) and src[k] in " \t":
            k += 1
        if k < len(src) and src[k] == "(":
            j = _balanced(src, k)
            k = j
            while k < len(src) and src[k] in " \t":
                k += 1
            if k < len(src) and src[k] == ";":
                j = k + 1
                out.append(";")
        i = j
    out.append(src[i:])
    return "".join(out)


def elf_sections(cubin: bytes) -> dict:
    """{section name: bytes} of an ELF64 cubin."""
    if cubin[:4] != b"\x7fELF" or cubin[4] != 2:
        raise ValueError("not an ELF64 cubin")
    shoff, = struct.unpack_from("<Q", cubin, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", cubin, 0x3A)
    hdrs = []
    for k in range(shnum):
        o = shoff + k * shentsize
        name, typ, flags, addr, off, size = struct.unpack_from("<IIQQQQ", cubin, o)
        hdrs.append((name, typ, off, size))
    _, _, so, ss = hdrs[shstrndx]
    strtab = cubin[so:so + ss]
    out = {}
    for name, typ, off, size in hdrs:
        n = strtab[name:strtab.index(b"\0", name)].decode()
        out[n] = b"" if typ == 8 else cubin[off:off + size]  # SHT_NOBITS
    return out


def text_of(cubin: bytes, kernel: str) -> Optional[bytes]:
    """Machine code of ``kernel``: the ``.text.<kernel>`` section (extern "C"), else the one mangled section
    ``.text._Z<len><kernel>...``; an ambiguous name is an error."""
    secs = {n[6:]: b for n, b in elf_sections(cubin).items() if n.startswith(".text.")}
    return secs.get(kernel_symbol(secs, kernel))


def kernel_symbol(symbols, kernel: str) -> Optional[str]:
    """Resolve the same unambiguous entry in compiler logs and cubin sections."""
    if kernel in symbols:
        return kernel
    mangled = [n for n in symbols if n.startswith(f"_Z{len(kernel)}{kernel}")]
    if len(mangled) > 1:
        raise ValueError(f"{kernel}: several mangled kernels {mangled}; name one")
    return mangled[0] if mangled else None


def off_identity(src: str, kernels: Sequence[str], arch: Optional[str] = None, defines: Sequence[str] = ()) -> dict:
    """Compile the instrumented source with CTAMAP off and the stripped source; compare each kernel's machine code."""
    from .nvrtc import compile_cubin

    a, _ = compile_cubin(src, defines, arch)
    b, _ = compile_cubin(strip_source(src), defines, arch)
    res = {}
    for k in kernels:
        ta, tb = text_of(a, k), text_of(b, k)
        res[k] = {"identical": ta is not None and ta == tb, "bytes": [None if ta is None else len(ta),
                                                                      None if tb is None else len(tb)]}
    return {"identical": all(v["identical"] for v in res.values()), "kernels": res}


PTXAS_FIELDS = ("stack_frame", "spill_stores", "spill_loads")


def ptxas_info(log: str, kernel: str, *, diagnostics=None) -> dict:
    """Static compiler diagnostics for one entry, not dynamic memory traffic."""

    out = {}
    lines = log.splitlines()
    # the compiler names the function at the end of the message, outside the entry's own block
    for ln in lines:
        if m := re.search(r"wgmma\S* instructions are serialized(?: due to)?\s*(.*?)(?:,? in (?:the )?function:? ['\"]?([\w$.]+).*)?$", ln):
            if m.group(2) is None or kernel_symbol([m.group(2)], kernel):
                out["wgmma_serialized"] = m.group(1).strip(" .") or "no reason given"
    entry = re.compile(r"""Compiling entry function\s+['"]?([^'"\s]+)""")
    entries = {m.group(1): i for i, ln in enumerate(lines) if (m := entry.search(ln))}
    symbol = kernel_symbol(entries, kernel)
    if symbol is None:
        return out
    i = entries[symbol]
    if diagnostics is not None:
        diagnostics.append(lines[i].strip())
    for nx in lines[i + 1:]:
        if "Compiling entry function" in nx:
            break
        if "Function properties for" in nx and nx.split("Function properties for")[-1].strip() != symbol:
            break
        if diagnostics is not None and nx.strip():
            diagnostics.append(nx.strip())
        m = re.search(r"Used (\d+) registers", nx)
        if m:
            out["regs"] = int(m.group(1))
            out.setdefault("static_smem", 0)  # ptxas omits zero bytes on the usage line
        m = re.search(r"(\d+) bytes smem", nx)
        if m:
            out["static_smem"] = int(m.group(1))
        for amount, kind in re.findall(r"(\d+) bytes (spill stores|spill loads|stack frame)", nx):
            out[kind.replace(" ", "_")] = int(amount)
    return out


def compare(normal: Mapping, stamped: Mapping, reg_budget: int = 8) -> dict:
    """``normal`` / ``stamped``: ``nvrtc.Kernel.attrs(block_threads)`` of the two builds."""
    out = {k: [normal.get(k), stamped.get(k)] for k in ("regs", "local_bytes", "static_smem", "occupancy")}
    if normal.get("wgmma_serialized") or stamped.get("wgmma_serialized"):
        out["wgmma_serialized"] = [normal.get("wgmma_serialized") or "", stamped.get("wgmma_serialized") or ""]
    for key in ("dynamic_smem", *PTXAS_FIELDS):
        if key in normal or key in stamped:
            out[key] = [normal.get(key), stamped.get(key)]
    missing = [k for k, pair in out.items() if None in pair]
    out["unavailable"] = missing
    out["occupancy_changed"] = None if "occupancy" in missing else normal["occupancy"] != stamped["occupancy"]
    # Local storage includes private arrays and stack frames, not just register spills.
    for field, delta in (("local_bytes", "local_bytes_delta"), ("regs", "regs_added")):
        a, b = out[field]
        out[delta] = None if field in missing else b - a
    shared = [k for k in ("static_smem", "dynamic_smem") if k in out]
    changed = any(out[k][0] != out[k][1] for k in shared if k not in missing)
    out["smem_changed"] = changed if changed or not set(shared).intersection(missing) else None
    out["over_reg_budget"] = None if "regs" in missing else out["regs_added"] > reg_budget
    out["ok"] = "regs" not in missing and not (out["occupancy_changed"] or out["smem_changed"])
    return out


def resource_line(row):
    """Original → instrumented; occupancy is the launch limit, not measured utilization."""
    labels = {"regs": "regs/thread", "local_bytes": "local B/thread", "static_smem": "static shared B/CTA",
              "dynamic_smem": "dynamic shared B/CTA", "occupancy": "max CTAs/SM",
              "stack_frame": "ptxas stack B", "spill_stores": "ptxas spill stores B",
              "spill_loads": "ptxas spill loads B", "wgmma_serialized": "wgmma serialized"}
    parts = []
    for key, label in labels.items():
        values = row.get(key)
        if values:
            pair = " → ".join("—" if v is None else "no" if v == "" else str(v) for v in values)
            parts.append(f"{label} {pair}")
    if any(None in row[k] for k in labels if row.get(k)):
        parts.append("— unavailable")
    return " · ".join(parts)
