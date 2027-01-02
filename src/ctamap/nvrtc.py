"""Compile and launch CUDA C++ kernels in both builds (normal and stamped) with NVRTC and the driver API through
``cuda-python`` (``pip install cuda-python``). Used by the examples and by ``ctamap check-kernel --build``; any other
launcher works as long as it appends the stamp pointer as the last kernel argument of the stamped build.

    src = open("kernels.cu").read()
    k = Kernel.build(src, "my_kernel", stamped=False)                   # normal build: CTAMAP macros are empty
    ks = Kernel.build(src, "my_kernel", stamped=True)                   # -DCTAMAP=1 -DCTAMAP_WRITERS=0
    k.launch(grid, block, [ptr(x), i32(n)], stream=torch.cuda.current_stream().cuda_stream)
    ks.launch(grid, block, [ptr(x), i32(n), ptr(stamp_slice)], ...)
    k.attrs()   # registers, local memory, static shared memory, ptxas log
"""
from __future__ import annotations

import ctypes
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional, Sequence

from . import passes

INCLUDE = os.path.abspath(os.path.join(os.path.dirname(__file__), "include"))  # holds ctamap/ctamap.cuh


INSTALL_HINT = ("needs cuda-python (cuda.bindings) of your CUDA major version, on Linux: pip install -e '.[gpu-cu12]' "
                "(CUDA 12) or '.[gpu-cu13]' (CUDA 13). If it is installed and the import still fails, an older "
                "cuda-python (e.g. the one NGC images ship) deleted files it shares with cuda-bindings during the "
                "upgrade: pip uninstall -y cuda-python cuda-bindings, then install again")


def _cu():
    try:
        from cuda.bindings import driver  # noqa: PLC0415
    except ImportError as ex:
        raise ModuleNotFoundError(f"{ex}: ctamap {INSTALL_HINT}") from ex
    return driver


def _nvrtc():
    try:
        from cuda.bindings import nvrtc  # noqa: PLC0415
    except ImportError as ex:
        raise ModuleNotFoundError(f"{ex}: ctamap {INSTALL_HINT}") from ex
    return nvrtc


def _ck(res, what: str = ""):
    err = res[0] if isinstance(res, tuple) else res
    if int(err) != 0:
        raise RuntimeError(f"{what}: {err}")
    if isinstance(res, tuple):
        return res[1] if len(res) == 2 else res[1:]
    return None


def ptr(x) -> tuple:
    """A device pointer argument (an int, or anything with ``data_ptr()``)."""
    return (int(x.data_ptr()) if hasattr(x, "data_ptr") else int(x), ctypes.c_void_p)


def i32(x) -> tuple:
    return (int(x), ctypes.c_int)


def u64(x) -> tuple:
    return (int(x), ctypes.c_ulonglong)


def f32(x) -> tuple:
    return (float(x), ctypes.c_float)


def target_arch(arch=None):
    if arch or os.getenv("CTAMAP_ARCH"):
        return arch or os.environ["CTAMAP_ARCH"]
    cu = _cu()
    _ck(cu.cuInit(0), "cuInit (set CTAMAP_ARCH for offline compilation)")
    ctx = _ck(cu.cuCtxGetCurrent(), "current context")
    dev = _ck(cu.cuCtxGetDevice() if int(ctx) else cu.cuDeviceGet(0), "CUDA device")
    attr = cu.CUdevice_attribute
    major, minor = (_ck(cu.cuDeviceGetAttribute(a, dev), "compute capability") for a in
                    (attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                     attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR))
    return f"sm_{major}{minor}"


def compile_cubin(src: str, defines: Sequence[str] = (), arch: Optional[str] = None,
                  include_dirs: Sequence[str] = (), name: str = "kernel.cu", extra: Sequence[str] = ()) -> tuple:
    """(cubin bytes, compile log incl. ptxas -v) of ``src``."""
    nv = _nvrtc()
    arch = target_arch(arch)
    if "/*CTAMAP_LOOP" in src and "CTAMAP=1" in defines and not any(d.startswith("CTAMAP_LOOP_TAG=") for d in defines):
        from .loop import Loop
        defines = [*defines, *Loop(src).defines()]
    prog = _ck(nv.nvrtcCreateProgram(src.encode(), name.encode(), 0, [], []), "nvrtcCreateProgram")
    opts = [f"--gpu-architecture={arch}", "-std=c++17", "--ptxas-options=-v", "-lineinfo",
            f"-I{INCLUDE}", *[f"-I{d}" for d in include_dirs], *[f"-D{d}" for d in defines], *extra]
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    for relative in ("include", "include/cccl"):
        directory = os.path.join(cuda_home, relative)
        if os.path.isdir(directory):
            opts.append(f"-I{directory}")
    ob = [o.encode() for o in opts]
    res = nv.nvrtcCompileProgram(prog, len(ob), ob)
    n = _ck(nv.nvrtcGetProgramLogSize(prog), "log size")
    buf = b" " * n
    nv.nvrtcGetProgramLog(prog, buf)
    log = buf.decode(errors="replace").rstrip("\x00 ")
    if int(res[0]) != 0:
        raise RuntimeError(f"NVRTC failed ({' '.join(opts)}):\n{log}")
    n = _ck(nv.nvrtcGetCUBINSize(prog), "cubin size")
    cub = b" " * n
    nv.nvrtcGetCUBIN(prog, cub)
    nv.nvrtcDestroyProgram(prog)
    return cub, log


@dataclass
class Kernel:
    name: str
    stamped: bool
    cubin: bytes
    log: str
    module: object = None
    func: object = None
    defines: list = field(default_factory=list)
    drop_stamp: bool = False  # asked for stamped, built normal (`ctamap pair`): launch without the stamp pointer

    @classmethod
    def build(cls, src: str, name: str, stamped: bool = False, warps: Optional[int] = None, defines: Sequence[str] = (),
              arch: Optional[str] = None, include_dirs: Sequence[str] = (), load: bool = True,
              writers: Sequence[int] = ()) -> "Kernel":
        """``stamped``: one writer per CTA (warp 0), or the warps in ``writers``, or warps 0..``warps``-1."""
        marks = passes.macros(warps, writers) if stamped else {}
        d = list(defines)
        if stamped and passes.current() in ("normal", "light"):  # this pass decides the level and the warps
            d = [x for x in d if x.partition("=")[0] not in ("CTAMAP", "CTAMAP_LEVEL", "CTAMAP_WARPS", "CTAMAP_WRITERS",
                                                          "CTAMAP_GUARD")]
        d += [f"{key}={value}" for key, value in marks.items()]
        cub, log = compile_cubin(src, d, arch, include_dirs)
        k = cls(name, bool(marks), cub, log, defines=d, drop_stamp=stamped and not marks)
        if load:
            k.load()
        return k

    def load(self) -> "Kernel":
        cu = _cu()
        _ck(cu.cuInit(0), "cuInit")
        self.module = _ck(cu.cuModuleLoadData(self.cubin), "cuModuleLoadData")
        self.func = _ck(cu.cuModuleGetFunction(self.module, self.name.encode()), f"cuModuleGetFunction {self.name}")
        return self

    def attrs(self, block_threads: Optional[int] = None, dyn_smem: int = 0) -> dict:
        cu = _cu()
        A = cu.CUfunction_attribute
        g = lambda a: int(_ck(cu.cuFuncGetAttribute(a, self.func), str(a)))  # noqa: E731
        out = {"regs": g(A.CU_FUNC_ATTRIBUTE_NUM_REGS), "local_bytes": g(A.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
               "static_smem": g(A.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
               "max_threads": g(A.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)}
        if block_threads:
            out["occupancy"] = int(_ck(cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(self.func, block_threads,
                                                                                    dyn_smem), "occupancy"))
        from .codegen import PTXAS_FIELDS, ptxas_info
        out["ptxas"] = []
        usage = ptxas_info(self.log, self.name, diagnostics=out["ptxas"])
        out.update({k: usage.get(k) for k in PTXAS_FIELDS})
        out["ptxas_status"] = ("no_log" if not self.log.strip() else
                               "entry_not_found" if not out["ptxas"] else
                               "complete" if all(k in usage for k in PTXAS_FIELDS) else "incomplete")
        return out

    def launch(self, grid, block, args: Sequence[tuple], stream=0, smem: int = 0, pdl: bool = False,
               cooperative: bool = False) -> None:
        """``args``: (value, ctype) pairs (``ptr``, ``i32``...). ``pdl``: programmatic dependent launch (the kernel
        may start before the previous kernel on the stream finished; it must call griddepcontrol.wait)."""
        if cooperative and pdl:
            raise ValueError("cooperative and PDL launches cannot be combined")
        cu = _cu()
        if self.drop_stamp:
            args = args[:-1]
        g = tuple(grid) + (1,) * (3 - len(tuple(grid)))
        b = tuple(block) + (1,) * (3 - len(tuple(block)))
        params = (tuple(a[0] for a in args), tuple(a[1] for a in args)) if args else 0
        st = cu.CUstream(int(stream))
        if smem > 48 << 10:  # the driver refuses more dynamic shared memory unless the function allows it
            most = cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            _ck(cu.cuFuncSetAttribute(self.func, most, smem), f"shared memory of {self.name}")
        if cooperative:
            _ck(cu.cuLaunchCooperativeKernel(self.func, *g, *b, smem, st, params), f"launch(cooperative) {self.name}")
            return
        if not pdl:
            _ck(cu.cuLaunchKernel(self.func, *g, *b, smem, st, params, 0), f"launch {self.name}")
            return
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = g
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = b
        cfg.sharedMemBytes = smem
        cfg.hStream = st
        at = cu.CUlaunchAttribute()
        at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [at]
        cfg.numAttrs = 1
        _ck(cu.cuLaunchKernelEx(cfg, self.func, params, 0), f"launch(pdl) {self.name}")


def kernel_pair(src: str, name: str, warps: Optional[int] = None, **kw) -> tuple:
    """(normal, stamped) builds of one kernel."""
    return Kernel.build(src, name, False, **kw), Kernel.build(src, name, True, warps=warps, **kw)


class ClockProbe:
    """Prepare outside capture; enqueue probes inside capture to bound the stamp-to-CUPTI offset.

    For enqueue(), arm the native collector. For bracket(), use an idle Python tracer. collect() returns the metadata
    accepted by Session.save_raw(extra={'clock_probes': ...}). Probes perturb the workload;
    place them before/after the kernel under study, not inside its measured interval.
    """
    def __init__(self, count=32, device='cuda', *, window=None):
        import torch
        if count <= 0:
            raise ValueError('clock probe count must be positive')
        # CUPTI identifies probes by process, GPU and kernel name. Give independent
        # windows distinct symbols so even a missing record cannot shift later matches.
        if window is not None and (type(window) is not int or window < 0):
            raise ValueError('clock probe window must be a nonnegative integer')
        name = 'ctamap_clock_probe' + ('' if window is None else f'_w{window}')
        self.stamps = torch.zeros(count, dtype=torch.int64, device=device)
        self.kernel = Kernel.build(r'''extern "C" __global__ void ctamap_clock_probe(unsigned long long* out) {
            unsigned long long t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            if (threadIdx.x == 0) *out = t;
        }'''.replace('ctamap_clock_probe', name), name)

    def enqueue(self, stream, start=0, count=None):
        count = self.stamps.numel()-start if count is None else count
        if start < 0 or count < 0 or start+count > self.stamps.numel():
            raise ValueError('clock probe range outside buffer')
        for i in range(start, start+count):
            self.kernel.launch((1,), (32,), [ptr(self.stamps.data_ptr()+8*i)], stream)

    def collect(self):
        return {'pid': os.getpid(), 'device': self.stamps.device.index,
                'kernel': self.kernel.name, 'stamps': self.stamps.cpu().tolist()}

    @contextmanager
    def bracket(self, tracer, stream):
        """Use with KernelTracer(enabled=False), without injection. Synchronize the
        workload before leaving the block. Save the yielded dict after exit as
        clock_probes. Only the two calibration runs enable kernel activity.
        """
        if tracer.enabled or os.environ.get("CUDA_INJECTION64_PATH"):
            raise RuntimeError("clock bracketing requires an idle, exclusive activity tracer")
        count = self.stamps.numel()
        if count < 2:
            raise ValueError("clock bracketing needs probes on both sides")
        intervals = []

        def sample(start, size):
            tracer.start()
            try:
                self.enqueue(stream, start, size)
                cu = _cu()
                _ck(cu.cuStreamSynchronize(cu.CUstream(int(stream))), "clock probe synchronization")
                rows = sorted((r.start, r.end) for r in tracer.collect()
                              if r.name == self.kernel.name and r.device == self.stamps.device.index)
            finally:
                tracer.close()
            if len(rows) != size:
                raise RuntimeError(f"clock probes: {len(rows)} activity records for {size} stamps")
            intervals.extend(rows)

        result = {}
        half = count // 2
        sample(0, half)
        yield result
        sample(half, count - half)
        result.update(self.collect(), intervals=intervals, split=half)
