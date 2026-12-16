"""True per-rank peak HBM for a compiled JAX kernel — FFT workspace included.

``compiled.memory_analysis()`` reports ONLY what XLA's buffer assignment
placed (``temp + argument + output - alias``).  A cuFFT plan's *workspace*
is not in buffer assignment at all: jaxlib's ``FftThunk`` takes it from a
runtime scratch allocator at execution time.  A peak read from
``memory_analysis()`` alone is therefore a systematic UNDER-estimate for any
kernel containing an FFT, growing with the FFT box.  Measured size of that
gap: docs/architecture/memory-model.md §"cuFFT plan scratch".

Three steps close it: ``memory_analysis()`` -> ``compiled_peak``; a regex
over ``compiled.as_text()`` -> one :class:`FftSpec` per fft op;
``<api>MakePlanMany`` (autoAllocation off) on the *exact* FFT library jaxlib
``dlopen``'d, found via ``/proc/self/maps`` -> ``cufft_scratch``.  Using
jaxlib's own library is what makes the plan we size the plan the runtime
will build — no version drift between query and execution.  Which library
answers is the device leg's ``fft_plan_scratch`` (:data:`lxkit.LEGS`):
cuFFT on CUDA, hipFFT on ROCm (XLA's ROCm FFT thunk takes the hipFFT plan
workspace from the arena exactly as the CUDA thunk does: the MI250X BFC
peak rose by exactly ``hipfftMakePlanMany``'s ``workSize`` on seven c128 3D
boxes, 0 to 131.1 MB; a 1D 1009 x 4096 case gave no reading, Runtime-LEGS
lane 2026-10-15).  The ``cufft_*`` field and error
names are historical; they mean the leg's plan library.

ROCm's native k-minor convolution also obtains hidden scratch from the arena:
its split plan with output layout 1 uses one local input-sized buffer. The
compiled HLO supplies the local shape and grid, and the loaded provider's
``lrx_kminor_workspace_bytes_rocm`` evaluates the same ``plan_kminor`` used by
the handler. A missing query or unparseable native call refuses by name and
requires a rebuild/parser update; this exact contract has no guessed fallback.
Only the largest dynamic workspace is added for the serialized executable.

Public API: :func:`aot_kernel_peak_bytes` ``(compiled, platform=None) ->
AotPeakBreakdown``; compare ``.total`` against the per-rank budget.  The
callers are the stage memory planners that compile their own kernel
(``common.wfn_transforms``, ``isdf.core``, ``gw.mpa.sigma``,
``gw.mpa.sector_sigma``).

:func:`check_chunk` is the one compiled check of an analytic chunk: a
planner's closed form chooses the chunk, the chosen executable is compiled
anyway, and its figure corrects the per-unit slope, re-solves the chunk and
recompiles once only when it exceeds the room; :func:`agreed_chunk` makes
the chunk every rank runs the same (the response direct stream, the ζ μ batch; the Σ τ window reads
:func:`compiled_new_bytes`).

Works on CPU and GPU.  On a platform whose leg declares no plan query (cpu)
there are no plan workspaces, so the scratch term is an exact 0 — NOT a demotion.  That has to be decided
from the platform, not the HLO: measured on jax 0.9.1 (job 7882062),
XLA:CPU keeps the ``fft`` op in ``as_text()`` exactly like XLA:GPU, so
"the HLO has an fft op" does not mean "cuFFT is involved".

No silent demotions, and no refusal.  An HLO regex miss
(:class:`HloFftParseError`) or an absent libcufft or refused plan *on a CUDA
backend* (:class:`CufftQueryError`) announces itself from the process it
happened on and prices the scratch at a stated conservative figure instead,
with ``cufft_measured = False``: twice the largest FFT op's data when the
ops parsed (cuFFT's multi-pass workspace for 2,3,5,7-smooth lengths is at
most one copy of the data), else the module's own temporaries and outputs
again.
"""

from __future__ import annotations

from collections import OrderedDict
import ctypes
import logging
import math
import threading
import weakref
import functools
import os
import re
import sys
from dataclasses import dataclass

from runtime import _resolve_proc_id


_announced: set[str] = set()


def announce_once(key: str, message: str) -> None:
    """Print ``message`` once per process, tagged with the process index.

    Standing doctrine: a demotion may happen, but it must announce itself
    from the rank it happens on.  Every path in the memory model that returns
    a weaker number than it advertises comes through here, so the demotion
    lands in that rank's log instead of nowhere.  ``key`` dedupes per process
    so a per-shape loop cannot spam the log.
    """
    if key in _announced:
        return
    _announced.add(key)
    print(f"*** [memory-model][proc {_resolve_proc_id()}] {message} ***",
          file=sys.stderr, flush=True)


def _warn_zero_room_once(key: str, message: str) -> None:
    """Emit a loud rank-0 warning once per ``key`` when ``room <= 0``."""
    if _resolve_proc_id() != 0:
        return
    if key in _announced:
        return
    announce_once(key, message)
    logging.getLogger("lorrax.runtime.aot_memory").warning("%s", message)


class _LazyTracedContextExecutable:
    """Thin proxy ensuring traced distributed contexts open only on actual execution."""

    __slots__ = ("_compiled", "_contexts", "__weakref__")

    def __init__(self, compiled, contexts: tuple):
        self._compiled = compiled
        self._contexts = tuple(contexts)

    def __call__(self, *args, **kwargs):
        if self._contexts:
            import distrib_la
            distrib_la.ensure_traced_contexts(self._contexts)
        return self._compiled(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._compiled, name)

    def __repr__(self) -> str:
        return repr(self._compiled)


@dataclass(frozen=True)
class FftSpec:
    """One cuFFT plan, as jaxlib's FFT thunk would build it: ``rank``
    transform dims of extents ``transform_shape`` (row-major — XLA's
    ``fft_length``, cuFFT's ``n[]``), ``batch`` = product of the leading
    (non-transform) operand dims, ``dtype`` in ``c128/c64/f64/f32``,
    ``fft_type`` in ``FFT/IFFT/RFFT/IRFFT``."""
    rank: int
    transform_shape: tuple[int, ...]
    batch: int
    dtype: str
    fft_type: str


@dataclass(frozen=True)
class AotPeakBreakdown:
    """Per-rank peak prediction, split by source.

    ``compiled_peak``  ``temp + argument + output - alias`` from
                       ``memory_analysis()`` — XLA-visible buffers only.
    ``cufft_scratch``  max plan workspace over the distinct FFT ops (only
                       one plan's scratch is live at a time inside a kernel).
    ``native_scratch`` exact native k-minor provider workspace.
    ``total``          ``compiled_peak + max(cufft_scratch, native_scratch)``.
    ``cufft_measured`` ``False`` means the cuFFT query was unavailable, so
                       ``cufft_scratch = 0`` is a KNOWN-LOW placeholder.
    ``fft_specs``      the plans parsed out of the HLO.
    ``resident_increment`` extra bytes above arguments that a caller has
                       already counted as resident: ``temp + output - alias``
                       plus the largest dynamic FFT workspace.
    """
    compiled_peak: int
    cufft_scratch: int
    total: int
    cufft_measured: bool
    fft_specs: tuple[FftSpec, ...]
    resident_increment: int = 0
    native_scratch: int = 0


class HloFftParseError(RuntimeError):
    """The HLO FFT-op regex failed on a form it should have matched.  Never
    read as "no FFTs, no scratch": :func:`aot_kernel_peak_bytes` announces it
    and prices the scratch conservatively."""


class CufftQueryError(RuntimeError):
    """``cufftCreate``/``cufftMakePlanMany`` failed, or libcufft is absent."""


# ---------------------------------------------------------------------------
# HLO FFT-op parser
# ---------------------------------------------------------------------------

# JAX/XLA prints the lowered fft op in two flavours; both put the *output*
# dtype and shape on the LHS of ``=``, which is all a C2C plan needs:
#
#   (A) typed operands (verbose):
#       %fft.1 = c128[10,75,75,200]{3,2,1,0} fft(c128[10,75,75,200]{3,2,1,0}
#           %arg.0), fft_type=FFT, fft_length={75,75,200}
#   (B) untyped operands (current ``compiled.as_text()``):
#       ROOT %fft.0 = c64[10,60,60,80]{3,2,1,0} fft(%x.1),
#           fft_type=FFT, fft_length={60,60,80}, metadata={...}
#
# R2C/C2R carry a half-spectrum output shape; the cuFFT type code accounts
# for it, so we do not enforce shape equality for those.
_FFT_OP_RE = re.compile(
    r"""
    %\S+ \s*=\s*                            # SSA result name
    (?P<dtype>[a-z]+\d+)                    # 'c128' / 'c64' / 'f64' / 'f32'
    \s* \[ (?P<shape>[\d,\s]+) \]           # output shape
    (?:\{[\d,\s]*\})?                       # optional layout
    \s* fft\s*\( [^)]* \)                   # the 'fft(' call
    \s*,\s* fft_type \s*=\s* (?P<fft_type>FFT|IFFT|RFFT|IRFFT)
    \s*,\s* fft_length \s*=\s* \{ (?P<fft_length>[\d,\s]+) \}
    """,
    re.VERBOSE,
)


def parse_fft_specs_from_hlo(hlo_text: str) -> list[FftSpec]:
    """One :class:`FftSpec` per fft op in ``hlo_text``.

    An empty list is a valid result — the kernel has no FFTs.  But if the
    text contains ``" fft("`` and the regex matches nothing we raise
    :class:`HloFftParseError`: format drift must not read as "no FFTs, no
    scratch".

    MEASURED on jax 0.9.1 (job 7882062): BOTH XLA:GPU and XLA:CPU keep the
    ``fft`` op in ``compiled.as_text()``, so specs parse on either platform.
    A parsed spec therefore does NOT imply cuFFT — see
    :func:`aot_kernel_peak_bytes`, which decides that from the platform.
    """
    if "fft" not in hlo_text:
        return []
    specs: list[FftSpec] = []
    for m in _FFT_OP_RE.finditer(hlo_text):
        op_shape = tuple(int(x) for x in m.group("shape").split(",") if x.strip())
        fft_length = tuple(
            int(x) for x in m.group("fft_length").split(",") if x.strip())
        rank = len(fft_length)
        fft_type = m.group("fft_type")
        if rank not in (1, 2, 3):
            raise HloFftParseError(
                f"fft_length={fft_length} has rank {rank}; cuFFT does 1/2/3.")
        if len(op_shape) < rank:
            raise HloFftParseError(
                f"Output shape {op_shape} has fewer dims than fft rank {rank} "
                f"— HLO format may have shifted.")
        if fft_type in ("FFT", "IFFT") and op_shape[-rank:] != fft_length:
            raise HloFftParseError(
                f"C2C output shape {op_shape} trailing dims != "
                f"fft_length={fft_length}; HLO format may have shifted.")
        batch = 1
        for d in op_shape[:-rank]:
            batch *= d
        specs.append(FftSpec(rank=rank, transform_shape=fft_length,
                             batch=batch, dtype=m.group("dtype"),
                             fft_type=fft_type))

    if " fft(" in hlo_text and not specs:
        raise HloFftParseError(
            "HLO text contains ' fft(' but the FFT-op regex matched zero ops. "
            "XLA may have changed its lowered HLO format.  Update _FFT_OP_RE "
            "in src/runtime/aot_memory.py.")
    return specs


class NativeFftQueryError(RuntimeError):
    """A native FFT call cannot be priced from its exact provider plan."""


_KMINOR_TARGET_RE = re.compile(r'custom_call_target\s*=\s*"lorrax_kdft_kconv_kminor"')
_KMINOR_OUTPUT_RE = re.compile(
    r"=\s*(c64|c128)\[([\d,\s]+)\](?:\{[\d,\s]*\})?\s+custom-call\(")
_KMINOR_ATTR_RE = re.compile(r"\b(nkx|nky|nkz|out_layout)\s*=\s*(-?\d+)\s*:\s*i64")


def native_fft_workspace_bytes(hlo_text: str) -> int:
    """Largest hidden k-minor allocation in this serialized executable.

    Only ROCm's native convolution has an extra arena allocation: its split
    plan with output layout 1. XLA's FFTs are priced separately; CUDA's
    one-pass mathdx k-minor call and native transform-only calls have none.
    Read the *compiled local* shape, then ask the loaded provider's same plan
    used by the handler. A parser miss or stale native library must refuse;
    no guessed zero or duplicated split-policy threshold is admissible.
    """
    if "lorrax_kdft_kconv_kminor" not in hlo_text:
        return 0
    largest = 0
    for line in hlo_text.splitlines():
        if not _KMINOR_TARGET_RE.search(line):
            continue
        output = _KMINOR_OUTPUT_RE.search(line)
        config = line.partition("backend_config=")[2]
        attrs = dict(_KMINOR_ATTR_RE.findall(config))
        if output is None or set(attrs) != {"nkx", "nky", "nkz", "out_layout"}:
            raise NativeFftQueryError("GATE native-fft-workspace: cannot parse native k-minor "
                "output/attributes from compiled HLO; update its parser before admission")
        shape = tuple(int(v) for v in output[2].split(",") if v.strip())
        kg = tuple(int(attrs[k]) for k in ("nkx", "nky", "nkz"))
        layout = int(attrs["out_layout"])
        if len(shape) != 6 or layout not in (0, 1):
            raise NativeFftQueryError("GATE native-fft-workspace: invalid native k-minor "
                                      f"output shape/layout {shape}/{layout}")
        # Layout 1 writes (d0,nk,d3,d1,d4,d2), while the provider plans X.
        local_input = shape if layout == 0 else tuple(shape[i] for i in (0, 3, 5, 2, 4, 1))
        from ffi.fft import kminor_workspace_bytes
        size = kminor_workspace_bytes(kg, local_input,
            "complex64" if output[1] == "c64" else "complex128", out_layout=layout)
        largest = max(largest, size)
    return largest


# ---------------------------------------------------------------------------
# cuFFT plan-workspace query
# ---------------------------------------------------------------------------

# cufftType codes and the success sentinel.  Source: cuda/include/cufft.h.
_CUFFT_R2C, _CUFFT_C2R, _CUFFT_C2C = 0x2A, 0x2C, 0x29   # single precision
_CUFFT_D2Z, _CUFFT_Z2D, _CUFFT_Z2Z = 0x6A, 0x6C, 0x69   # double precision
_CUFFT_SUCCESS = 0

# (operand dtype, XLA op kind) -> cuFFT type code.  FFT and IFFT share a
# plan: direction is a runtime argument, not a plan property.
_CUFFT_TYPE = {
    ("c128", "FFT"): _CUFFT_Z2Z, ("c128", "IFFT"): _CUFFT_Z2Z,
    ("c128", "RFFT"): _CUFFT_D2Z, ("c128", "IRFFT"): _CUFFT_Z2D,
    ("c64", "FFT"): _CUFFT_C2C, ("c64", "IFFT"): _CUFFT_C2C,
    ("c64", "RFFT"): _CUFFT_R2C, ("c64", "IRFFT"): _CUFFT_C2R,
    ("f64", "RFFT"): _CUFFT_D2Z, ("f32", "RFFT"): _CUFFT_R2C,
}


def _cufft_type_for(dtype: str, fft_type: str) -> int:
    try:
        return _CUFFT_TYPE[(dtype, fft_type)]
    except KeyError:
        raise CufftQueryError(
            f"Unsupported (dtype={dtype}, fft_type={fft_type}) combination."
        ) from None


#: ``PlatformLeg.fft_plan_scratch`` -> (library file prefix, symbol prefix,
#: plan-handle ctype).  The leg declares which library answers; this module
#: owns how.  hipFFT mirrors the cuFFT plan API one to one (same type codes,
#: same argument order) except that its handle is a pointer, not an int.
_PLAN_APIS = {
    "cufft": ("libcufft.so", "cufft", ctypes.c_int),
    "hipfft": ("libhipfft.so", "hipfft", ctypes.c_void_p),
}
_PLAN_NAMES = {"cufft": "cuFFT", "hipfft": "hipFFT"}
_PLAN_BACKENDS = {"cufft": "CUDA", "hipfft": "ROCm"}


@functools.lru_cache(maxsize=2)
def _jax_fft_handle(api: str):
    """``ctypes``-load the FFT plan library jaxlib itself already loaded.

    Forces GPU platform init first so the library is actually mapped, then
    reads ``/proc/self/maps`` for it.  Using that exact path (rather than a
    system copy) is what makes the queried workspace equal the workspace
    the runtime FFT thunk will allocate.  Returns ``(lib, prefix, handle)``.

    Raises :class:`CufftQueryError` when there is no GPU backend or the
    library is not in the process map (e.g. a statically linked jaxlib).
    """
    import jax
    file_prefix, sym, handle = _PLAN_APIS[api]
    try:
        jax.devices("gpu")          # forces GPU platform init; no-op if done
    except Exception as e:
        raise CufftQueryError(
            f"no {_PLAN_BACKENDS[api]} backend; cannot query {_PLAN_NAMES[api]} "
            f"scratch: {e}") from e

    # Lines look like:
    #   7f12...-7f12... r-xp 00000000 fd:01 12345  /path/to/libcufft.so.12
    path = None
    try:
        with open("/proc/self/maps", "r") as fh:
            for line in fh:
                parts = line.rstrip().split(None, 5)
                if len(parts) == 6 and parts[5].startswith("/") \
                        and os.path.basename(parts[5]).startswith(file_prefix):
                    path = parts[5]
                    break
    except OSError as e:
        raise CufftQueryError(f"could not read /proc/self/maps: {e}") from e
    if path is None:
        raise CufftQueryError(
            f"{file_prefix} is not in /proc/self/maps after {_PLAN_BACKENDS[api]} "
            "init — a CPU-only or statically linked jaxlib build?")

    try:
        lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    except OSError as e:
        raise CufftQueryError(f"failed to ctypes-load {path}: {e}") from e

    # ABI signatures, cufft.h / hipfft.h.  inembed/onembed are passed NULL
    # (packed contiguous), matching jaxlib's FFT thunk for a batched C2C box.
    f = lambda name: getattr(lib, sym + name)
    f("Create").restype = ctypes.c_int
    f("Create").argtypes = [ctypes.POINTER(handle)]
    f("Destroy").restype = ctypes.c_int
    f("Destroy").argtypes = [handle]
    f("SetAutoAllocation").restype = ctypes.c_int
    f("SetAutoAllocation").argtypes = [handle, ctypes.c_int]
    f("MakePlanMany").restype = ctypes.c_int
    f("MakePlanMany").argtypes = [
        handle, ctypes.c_int, ctypes.POINTER(ctypes.c_int),         # plan/rank/n
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,   # in embed/stride/dist
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,   # out embed/stride/dist
        ctypes.c_int, ctypes.c_int,                                 # type, batch
        ctypes.POINTER(ctypes.c_size_t),                            # workSize
    ]
    return lib, sym, handle


@functools.lru_cache(maxsize=512)
def _query_one_plan_workspace_bytes(spec: FftSpec, api: str = "cufft") -> int:
    """Plan-workspace bytes for ``spec``, via ``<api>MakePlanMany``.

    ``<api>SetAutoAllocation(plan, 0)`` means no device memory beyond the
    plan descriptor is allocated — the query is cheap and side-effect free.
    Queried at the *production* batch: the library picks its algorithm from
    the plan parameters, so extrapolating from a small batch would be a
    different algorithm's workspace.
    """
    lib, sym, handle = _jax_fft_handle(api)
    f = lambda name: getattr(lib, sym + name)
    if spec.batch >= (1 << 31):
        raise CufftQueryError(
            f"batch={spec.batch} exceeds int32; needs {sym}MakePlanMany64.")
    ctype_code = _cufft_type_for(spec.dtype, spec.fft_type)

    # idist/odist are per-batch element counts: product(n) for C2C, with the
    # half-spectrum (n[-1]//2 + 1) substitution on the complex side of
    # R2C/C2R — the convention jaxlib's fft_thunk passes.
    dist = 1
    for ni in spec.transform_shape:
        dist *= int(ni)
    half = (dist // int(spec.transform_shape[-1])) * (
        int(spec.transform_shape[-1]) // 2 + 1)
    in_dist = half if spec.fft_type == "IRFFT" else dist
    out_dist = half if spec.fft_type == "RFFT" else dist

    plan = handle()
    rc = f("Create")(ctypes.byref(plan))
    if rc != _CUFFT_SUCCESS:
        raise CufftQueryError(f"{sym}Create failed: rc={rc}")
    try:
        rc = f("SetAutoAllocation")(plan, 0)
        if rc != _CUFFT_SUCCESS:
            raise CufftQueryError(f"{sym}SetAutoAllocation failed: rc={rc}")
        work_size = ctypes.c_size_t(0)
        rc = f("MakePlanMany")(
            plan, spec.rank, (ctypes.c_int * spec.rank)(*spec.transform_shape),
            None, 1, in_dist, None, 1, out_dist,
            ctype_code, spec.batch, ctypes.byref(work_size))
        if rc != _CUFFT_SUCCESS:
            raise CufftQueryError(
                f"{sym}MakePlanMany failed: rc={rc} for spec={spec} "
                f"(idist={in_dist}, odist={out_dist}, type=0x{ctype_code:x})")
        return int(work_size.value)
    finally:
        f("Destroy")(plan)


def _fft_data_bytes(spec: FftSpec) -> int:
    """Bytes of one FFT op's data, counted complex at its precision (its batch of transforms)."""
    import math
    item = 16 if spec.dtype in ("c128", "f64") else 8
    return int(spec.batch) * math.prod(spec.transform_shape) * item


def query_cufft_workspace_bytes(specs, api: str = "cufft") -> int:
    """**Max** plan workspace over the distinct ``FftSpec``s in ``specs``,
    from the leg's plan library ``api`` (``"cufft"`` | ``"hipfft"``).

    Max, not sum: XLA schedules FFT thunks sequentially, so within one
    kernel only one plan's scratch is live at a time.  "Distinct" is spec
    equality — same transform shape + batch + dtype + op kind is the same
    plan.  Returns 0 for an empty ``specs``.
    """
    distinct = set(specs)
    if not distinct:
        return 0
    return max(_query_one_plan_workspace_bytes(s, api) for s in distinct)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _fft_plan_api(platform: str | None) -> str:
    """The plan library whose workspace this executable's FFTs take, or "".

    ``platform`` is the caller's declaration (``mesh.devices[0].platform``);
    a GPU's library is its device leg's ``fft_plan_scratch``
    (:data:`lxkit.LEGS`, via :func:`lxkit.device_vendor`).  "" (no plan
    scratch, an exact 0) on cpu and on a leg that declares none.
    """
    if platform is not None and platform not in ("gpu", "cuda", "rocm"):
        return ""
    try:
        import jax
        from lxkit import device_vendor, leg_for_vendor
        leg = leg_for_vendor(device_vendor(jax.local_devices()[0]))
        api = getattr(leg, "fft_plan_scratch", "") or ""
        return api if api in _PLAN_APIS else ""
    except Exception:
        return ""


def buffer_peak_bytes(m) -> int:
    """``temp + argument + output - alias`` of one ``CompiledMemoryStats``."""
    return (int(m.temp_size_in_bytes) + int(m.argument_size_in_bytes)
            + int(m.output_size_in_bytes) - int(m.alias_size_in_bytes))


class ModuleDoesNotFit(RuntimeError):
    """GATE xla_rematerialization: a compiled module is larger than the device."""


@functools.lru_cache(maxsize=None)
def _device_total(ordinal: int) -> int | None:
    from runtime.xla_memory import device_total_bytes
    return device_total_bytes(ordinal)


def refuse_over_device(executable, module_name: str, platform: str) -> None:
    """Refuse a compiled module whose buffers exceed the device.

    Called once per compiled module, when jax builds its executor for the
    first execution (``common.jax_compile_cache._install_device_fit_gate``).
    XLA's rematerialization pass is off
    (``runtime.disable_xla_rematerialization``), so nothing at compile time
    shrinks a module that does not fit; it would fail at its first
    allocation.  This refuses it at once instead.  The limit is the card's
    total memory (``runtime.xla_memory.device_total_bytes``), a hard device limit: the buffers
    alone (``temp + arguments + outputs - aliased``, no cuFFT scratch, no
    NCCL or context) cannot fit above it.  It is not the memory budget;
    ``memory_per_device_gb`` still only warns.  Every GPU leg whose
    ``device_memory_api`` answers (:data:`lxkit.LEGS`; CUDA and ROCm).
    """
    if (platform not in ("cuda", "gpu", "rocm")
            or not hasattr(executable, "get_compiled_memory_stats")):
        return
    stats = executable.get_compiled_memory_stats()
    peak = buffer_peak_bytes(stats)
    try:
        ordinal = int(executable.local_devices()[0].local_hardware_id or 0)
    except Exception:                                      # noqa: BLE001
        ordinal = 0
    total = _device_total(ordinal)
    if total is None or peak <= total:
        return
    raise ModuleDoesNotFit(
        f"GATE xla_rematerialization: REFUSED module {module_name!r}: its "
        f"compiled buffers need {peak / 1e9:.2f} GB per device (temp "
        f"{int(stats.temp_size_in_bytes) / 1e9:.2f} + arguments "
        f"{int(stats.argument_size_in_bytes) / 1e9:.2f} + outputs "
        f"{int(stats.output_size_in_bytes) / 1e9:.2f} - aliased "
        f"{int(stats.alias_size_in_bytes) / 1e9:.2f}), and the device has "
        f"{total / 1e9:.2f} GB.  XLA's rematerialization pass is off in "
        f"LORRAX, so this module cannot fit; it was stopped before it ran.  "
        f"Reduce its peak: more ranks (most peaks fall as 1/P), fewer "
        f"centroids or bands, or a smaller memory_per_device_gb where the "
        f"stage's planner sizes from it.  See "
        f"docs/architecture/memory-model.md#module-does-not-fit.")


# One reading per executable (its HLO text, its FFT plans): a dispatch that reruns an executable
# reads none of it again.  Weak keys: the cache never keeps an executable alive.
_PEAKS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def aot_kernel_peak_bytes(compiled, *, platform: str | None = None
                          ) -> AotPeakBreakdown:
    """Per-rank peak HBM for ``compiled`` (a ``jax.stages.Compiled``),
    XLA-visible buffers **plus** the largest dynamic FFT workspace XLA cannot see.

    ``platform`` declares the executable's backend (``"gpu"``/``"cuda"`` vs
    anything else); leave it ``None`` to infer from this process's devices.
    It decides whether a zero scratch term is a *fact* or a *demotion* —
    and that distinction is not derivable from the HLO, because (measured on
    jax 0.9.1, job 7882062) XLA:CPU keeps the ``fft`` op in ``as_text()``
    exactly like XLA:GPU does:

    * a leg with no ``fft_plan_scratch`` (cpu) -> ``cufft_scratch = 0``,
      ``cufft_measured = True``.  There are no plan workspaces, so 0 is exact.  (XLA:CPU's own
      Ducc FFT scratch is a different, much smaller quantity that this
      module does not claim to model.)
    * CUDA or ROCm, query succeeds -> the measured workspace (cuFFT or
      hipFFT), ``measured = True``.
    * CUDA or ROCm, query fails -> a conservative figure with
      ``measured = False``, announced once.
    """
    try:
        return _PEAKS[compiled][platform]
    except (KeyError, TypeError):
        pass
    m = compiled.memory_analysis()
    compiled_peak = buffer_peak_bytes(m)
    # Some planners query an executable whose arguments are already part of
    # their measured resident floor (a shard-local slice is the motivating
    # case).  ``resident_increment`` is the exact extra buffer-assignment
    # footprint above those live arguments; ``total`` remains the standalone
    # kernel peak used by callers whose arguments are not otherwise priced.
    compiled_increment = max(
        0,
        int(m.temp_size_in_bytes)
        + int(m.output_size_in_bytes)
        - int(m.alias_size_in_bytes),
    )

    hlo_text = compiled.as_text()
    native_scratch = native_fft_workspace_bytes(hlo_text)
    cufft_scratch, measured = 0, True
    api = _fft_plan_api(platform)
    try:
        fft_specs = tuple(parse_fft_specs_from_hlo(hlo_text))
    except HloFftParseError as exc:
        fft_specs = ()
        if api:
            measured = False
            cufft_scratch = compiled_increment
            announce_once(
                "hlo-fft-parse",
                f"the HLO FFT-op parser missed ({exc}); {_PLAN_NAMES[api]} scratch is priced "
                f"as the module's temporaries and outputs again, "
                f"{cufft_scratch / 1e9:.2f} GB for this kernel")
    if fft_specs and api:
        try:
            cufft_scratch = query_cufft_workspace_bytes(fft_specs, api)
        except CufftQueryError as exc:
            measured = False
            cufft_scratch = 2 * max(
                _fft_data_bytes(spec) for spec in fft_specs)
            announce_once(
                f"{api}-query-unavailable:{type(exc).__name__}",
                f"{_PLAN_NAMES[api]} plan-workspace query UNAVAILABLE on a "
                f"{_PLAN_BACKENDS[api]} backend ({exc}); the plan workspace is "
                f"priced as twice the largest FFT op's data, "
                f"{cufft_scratch / 1e9:.2f} GB for this kernel")

    # Both plan families allocate only for the duration of their call on the
    # executable stream; price the largest dynamic workspace, not their sum.
    scratch = max(cufft_scratch, native_scratch)
    peak = AotPeakBreakdown(
        compiled_peak=compiled_peak,
        cufft_scratch=cufft_scratch,
        total=compiled_peak + scratch,
        cufft_measured=measured,
        fft_specs=fft_specs,
        resident_increment=compiled_increment + scratch,
        native_scratch=native_scratch,
    )
    try:
        _PEAKS.setdefault(compiled, {})[platform] = peak
    except TypeError:
        pass
    return peak


# ---------------------------------------------------------------------------
# One compiled check of an analytic chunk -- every stage planner calls this
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChunkCheck:
    """What :func:`check_chunk` decided.

    ``chunk``/``compiled`` are what runs.  ``analytic`` is the planner's price
    ``fixed + chunk0·per_unit`` of the chunk it chose, ``compiled_bytes`` the
    executable's figure for that chunk, ``price`` the figure of the chunk that
    runs (compiled when it was higher), ``per_unit`` the slope that chose it,
    ``seconds`` the wall of reading the figures (memory analysis, HLO parse,
    cuFFT plan query), compiles excluded.
    """
    chunk: int
    compiled: object
    analytic: int
    compiled_bytes: int
    price: int
    per_unit: float
    recompiled: bool
    seconds: float = 0.0


def compiled_new_bytes(compiled, *, extra: int = 0, platform: str | None = None) -> int:
    """New bytes per rank of ``compiled`` beside its live arguments:
    ``temp + outputs - alias`` plus cuFFT plan scratch, plus ``extra`` (what the
    stage adds that buffer assignment cannot see: donated carries allocated by
    the caller, a native handler's run-time scratch)."""
    return int(aot_kernel_peak_bytes(compiled, platform=platform).resident_increment) + int(extra)


def compiled_peak_summary(
    compiled,
    *,
    name: str = "",
    extra: int = 0,
    platform: str | None = None,
) -> dict[str, int | str]:
    """Structured per-rank HBM summary for one ``jax.stages.Compiled`` executable.

    Returns ``dict`` with keys ``name``, ``temp_bytes``, ``argument_bytes``,
    ``output_bytes``, ``alias_bytes``, ``new_bytes``, ``total_bytes``,
    ``fft_scratch_bytes``, and ``extra_bytes`` (combining XLA
    ``memory_analysis()``, dynamic FFT/native workspace scratch from
    :func:`aot_kernel_peak_bytes`, and caller-supplied ``extra`` bytes).
    """
    m = compiled.memory_analysis()
    peak = aot_kernel_peak_bytes(compiled, platform=platform)
    temp_b = int(m.temp_size_in_bytes)
    arg_b = int(m.argument_size_in_bytes)
    out_b = int(m.output_size_in_bytes)
    alias_b = int(m.alias_size_in_bytes)
    fft_scratch_b = int(max(peak.cufft_scratch, peak.native_scratch))
    extra_b = int(extra)
    new_b = int(peak.resident_increment) + extra_b
    total_b = int(peak.total) + extra_b
    prog_name = str(name) or str(getattr(compiled, "name", "") or "")
    return {
        "name": prog_name,
        "temp_bytes": temp_b,
        "argument_bytes": arg_b,
        "output_bytes": out_b,
        "alias_bytes": alias_b,
        "new_bytes": new_b,
        "total_bytes": total_b,
        "fft_scratch_bytes": fft_scratch_b,
        "extra_bytes": extra_b,
    }


# Bounded LRU jit-wrapper caches + weak-keyed executable cache for
# :func:`cached_compile` / :func:`cached_jit` / :func:`compile_program` /
# :func:`compiled_price`.
#
# ``jax.jit(fn)`` holds a strong reference back to ``fn`` (and for bound methods
# to ``__self__``, for partials to ``fn.func``), so a ``WeakKeyDictionary``
# mapping ``fn -> jax.jit(fn)`` pins ``fn`` via a rooted strong reference from
# module globals and leaks closures/objects forever.  Bounded LRU caches cap
# retained wrappers and purge evicted targets from ``_COMPILED_CACHE``.
_COMPILED_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_COMPILED_CACHE_LOCK = threading.RLock()
_WRAPPER_CACHE_MAX = 256
_COMPILED_CACHE_PER_FN = 64
_COMPILED_CACHE_STATS = {"hits": 0, "misses": 0}


class _BoundedWrapperCache:
    """Thread-safe bounded LRU wrapper cache that cleans ``_COMPILED_CACHE`` on eviction."""

    def __init__(self, maxsize: int = _WRAPPER_CACHE_MAX):
        self.maxsize = int(maxsize)
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.RLock()

    def get(self, key):
        with self._lock:
            val = self._data.get(key)
            if val is not None:
                self._data.move_to_end(key)
            return val

    def put(self, key, target):
        evicted = []
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key]
            self._data[key] = target
            while len(self._data) > self.maxsize:
                _, old = self._data.popitem(last=False)
                evicted.append(old)
        if evicted:
            with _COMPILED_CACHE_LOCK:
                for old in evicted:
                    try:
                        _COMPILED_CACHE.pop(old, None)
                    except TypeError:
                        pass
        return target

    def clear(self) -> None:
        with self._lock:
            targets = list(self._data.values())
            self._data.clear()
        if targets:
            with _COMPILED_CACHE_LOCK:
                for t in targets:
                    try:
                        _COMPILED_CACHE.pop(t, None)
                    except TypeError:
                        pass

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


_JIT_WRAPPERS = _BoundedWrapperCache(_WRAPPER_CACHE_MAX)
_BOUND_METHOD_WRAPPERS = _BoundedWrapperCache(_WRAPPER_CACHE_MAX)
_PARTIAL_WRAPPERS = _BoundedWrapperCache(_WRAPPER_CACHE_MAX)


def _normalize_jit_kwargs(jit_kwargs: dict | None) -> tuple:
    """Hashable canonical key for ``jax.jit`` configuration options."""
    if not jit_kwargs:
        return ()
    items = []
    for k, v in sorted(jit_kwargs.items()):
        if isinstance(v, list):
            v = tuple(v)
        elif isinstance(v, set):
            v = tuple(sorted(v))
        items.append((k, v))
    return tuple(items)


def _operand_signature(args, kwargs=None):
    """Hashable ``(treedef, leaf_sigs)`` keying shapes, dtypes and shardings."""
    import jax
    payload = args if not kwargs else (args, tuple(sorted(kwargs.items())))
    leaves, treedef = jax.tree_util.tree_flatten(payload)
    sig = []
    for x in leaves:
        if hasattr(x, "shape") and hasattr(x, "dtype"):
            sh = getattr(x, "sharding", None)
            sh = getattr(sh, "sharding", sh)
            sig.append(("arr", tuple(int(d) for d in x.shape), str(x.dtype), sh))
        else:
            sig.append(("val", type(x), x))
    return treedef, tuple(sig)


def _lookup_jit_wrapper(fn, jit_kwargs: dict | None = None):
    """Resolve or create a bounded-LRU ``jax.jit`` wrapper for ``fn``.

    Supports plain functions, bound methods (keyed on ``(__self__, __func__)``
    so ephemeral bound-method objects still hit the cache), and
    ``functools.partial`` (keyed on ``fn.func`` + bound args/kwargs).
    """
    import functools
    import inspect
    import jax

    opts = dict(jit_kwargs) if jit_kwargs else {}
    opt_key = _normalize_jit_kwargs(opts)

    if hasattr(fn, "lower") and not opts:
        return fn

    # Bound method: key on (instance, func, opt_key) so repeated `obj.method` lookups hit.
    if inspect.ismethod(fn):
        owner, func = fn.__self__, fn.__func__
        key = (owner, func, opt_key)
        try:
            hit = _BOUND_METHOD_WRAPPERS.get(key)
            if hit is not None:
                return hit
            target = jax.jit(fn, **opts)
            return _BOUND_METHOD_WRAPPERS.put(key, target)
        except TypeError:
            return jax.jit(fn, **opts)

    # functools.partial: key on (underlying func, bound arguments, opt_key).
    if isinstance(fn, functools.partial):
        base = fn.func
        try:
            p_args = _operand_signature(fn.args, fn.keywords or None)
            key = (base, p_args, opt_key)
            hit = _PARTIAL_WRAPPERS.get(key)
            if hit is not None:
                return hit
            target = jax.jit(fn, **opts)
            return _PARTIAL_WRAPPERS.put(key, target)
        except TypeError:
            return jax.jit(fn, **opts)

    key = (fn, opt_key)
    try:
        hit = _JIT_WRAPPERS.get(key)
        if hit is not None:
            return hit
        target = jax.jit(fn, **opts)
        return _JIT_WRAPPERS.put(key, target)
    except TypeError:
        return jax.jit(fn, **opts)


def cached_jit(fn, **jit_kwargs):
    """Return a bounded-LRU ``jax.jit(fn, **jit_kwargs)`` wrapper.

    Reuses the same jitted wrapper across repeated call sites for functions,
    bound methods, and ``functools.partial`` callables while evicting stale
    wrappers (and their compiled executables) rather than pinning dead closures
    unboundedly.
    """
    return _lookup_jit_wrapper(fn, jit_kwargs or None)


def cached_compile(fn, *args, **kwargs):
    """Lower and compile ``fn`` once per ``(fn, operand signature)``, reusing it.

    If ``fn`` already exposes ``.lower`` (``jax.jit``, ``checked_program``,
    ``local_batch``), it is lowered directly instead of wrapping it in a fresh
    ``jax.jit(fn)``.  Plain functions, bound methods, and ``functools.partial``
    callables are wrapped once via :func:`cached_jit` in bounded LRU caches so
    ephemeral closures and executables cannot leak unboundedly.
    """
    target = _lookup_jit_wrapper(fn, None)
    try:
        sig = _operand_signature(args, kwargs)
        with _COMPILED_CACHE_LOCK:
            bucket = _COMPILED_CACHE.get(target)
            if bucket is not None and sig in bucket:
                _COMPILED_CACHE_STATS["hits"] += 1
                return bucket[sig]
    except TypeError:
        sig = None
    with _COMPILED_CACHE_LOCK:
        _COMPILED_CACHE_STATS["misses"] += 1
    import distrib_la
    with distrib_la.record_traced_contexts() as traced_ctxs:
        low = target.lower(*args, **kwargs)
    ex = low.compile()
    if traced_ctxs and not hasattr(ex, "_contexts"):
        ex = _LazyTracedContextExecutable(ex, tuple(traced_ctxs))
    if sig is not None:
        try:
            with _COMPILED_CACHE_LOCK:
                bucket = _COMPILED_CACHE.setdefault(target, {})
                if len(bucket) >= _COMPILED_CACHE_PER_FN:
                    bucket.pop(next(iter(bucket)))
                bucket[sig] = ex
        except TypeError:
            pass
    return ex


def compile_program(fn, *args, jit_kwargs: dict | None = None, **kwargs):
    """General AOT helper combining :func:`cached_jit` and :func:`cached_compile`.

    Accepts ``jax.jit`` options (``out_shardings``, ``in_shardings``,
    ``donate_argnums``, ``static_argnums``, ``static_argnames``) via
    ``jit_kwargs`` without colliding with ``fn``'s own keyword arguments.
    """
    target = _lookup_jit_wrapper(fn, jit_kwargs)
    return cached_compile(target, *args, **kwargs)


def compiled_cache_stats() -> dict:
    """Return cache hit/miss counts and live entry counts for :func:`cached_compile`."""
    with _COMPILED_CACHE_LOCK:
        hits = int(_COMPILED_CACHE_STATS["hits"])
        misses = int(_COMPILED_CACHE_STATS["misses"])
        executables = sum(len(b) for b in _COMPILED_CACHE.values())
    return {
        "hits": hits,
        "misses": misses,
        "executables": executables,
        "jit_wrappers": (
            len(_JIT_WRAPPERS)
            + len(_BOUND_METHOD_WRAPPERS)
            + len(_PARTIAL_WRAPPERS)
        ),
    }


def clear_compiled_cache() -> None:
    """Clear the executable and jit-wrapper caches and reset counters."""
    _JIT_WRAPPERS.clear()
    _BOUND_METHOD_WRAPPERS.clear()
    _PARTIAL_WRAPPERS.clear()
    with _COMPILED_CACHE_LOCK:
        _COMPILED_CACHE.clear()
        _COMPILED_CACHE_STATS["hits"] = 0
        _COMPILED_CACHE_STATS["misses"] = 0


def compiled_price(fn=None, *abstract, ranks: int, face: bool, source: str,
                   arguments: bool = False, compiled=None, extra: int = 0,
                   contexts: bool = False):
    """A route's ``lxkit.memory.Price`` from its own code ``fn`` compiled (never run) at
    ``abstract`` operands, as :func:`check_chunk` reads a chunk: :func:`compiled_new_bytes`
    (``arguments``: + the operands, which the route creates in its own layout), the largest any
    rank read (INVARIANTS 21); ``face``: divided over the mesh, else whole on every rank.

    ``compiled`` supplies the exact executable instead of lowering ``fn``.
    Otherwise :func:`cached_compile` lowers ``fn`` directly when already
    lowerable and caches the executable weakly on ``fn`` instead of wrapping
    in a throwaway ``jax.jit``. ``extra`` adds queried native workspace;
    ``contexts`` charges shared provider contexts only where the run budget
    did not withhold them. These options query memory only and do not
    initialize a provider.
    """
    from lxkit import memory
    if compiled is not None and (fn is not None or abstract):
        raise ValueError("compiled_price takes either a function/operands or an executable")
    if compiled is None and fn is None:
        raise ValueError("compiled_price needs a function or an executable")
    if compiled is not None:
        ex = compiled
    else:
        import distrib_la
        with distrib_la.pricing_only():
            ex = cached_compile(fn, *abstract)
    got = float(-agreed_chunk(-compiled_new_bytes(
        ex, extra=int(extra) + (int(ex.memory_analysis().argument_size_in_bytes) if arguments else 0))))
    price = memory.Price(xla=memory.Term(0.0 if face else got, got * int(ranks) if face else 0.0,
                                        f"{source} (compiled, never run)"),
                        ranks=int(ranks), label=source)
    return price + memory.Price(outside=memory.contexts()) if contexts else price


def agreed_chunk(chunk: int) -> int:
    """The smallest of every rank's value (one small all-gather).

    A compiled figure is read on each rank and can differ between them (a
    cuFFT scratch query that came back 0 on one), so :func:`check_chunk` and
    :func:`step_up` compare the largest figure (``-agreed_chunk(-figure)``)
    and every rank compiles and runs the same chunk (INVARIANTS 21).
    """
    import jax
    if jax.process_count() <= 1:
        return int(chunk)
    import numpy as np
    from common.collectives import all_gather_processes
    return int(np.min(np.asarray(all_gather_processes(np.asarray(int(chunk), dtype=np.int64)))))


_DEFAULT_AGREED_CHUNK = agreed_chunk


def agreed_chunks(*chunks: int) -> tuple[int, ...]:
    """Elementwise minimum across all processes in ONE collective."""
    if not chunks:
        return ()
    if agreed_chunk is not _DEFAULT_AGREED_CHUNK:
        return tuple(int(agreed_chunk(v)) for v in chunks)
    import jax
    if jax.process_count() <= 1:
        return tuple(int(v) for v in chunks)
    import numpy as np
    from common.collectives import all_gather_processes
    arr = np.asarray([int(v) for v in chunks], dtype=np.int64)
    gathered = np.asarray(all_gather_processes(arr), dtype=np.int64)
    return tuple(int(v) for v in np.min(gathered, axis=0))


def step_up(value: int, top: int, *, build, compiled, figure, room: float, stage: str = "",
            snap=lambda v: v, initial_bytes: int | None = None):
    """Raise ``value`` (to at most ``top``) while the compiled figure is over
    ``room`` and each step lowers it; past that something the value does not
    touch binds.  Each step goes to the value the figure implies, bytes =
    a + b/value (``a`` from the last two figures, 0 at the first; doubling
    when ``a`` is over the room), rounded up by ``snap`` to the caller's next
    distinct value.  ``build(v)`` compiles at ``v``, ``figure(compiled)`` reads
    its bytes.  Every rank decides on the largest figure, so all ranks step in
    lockstep (INVARIANTS 21).  When ``initial_bytes`` supplies the already-agreed
    figure of ``compiled`` (e.g. from :func:`check_chunk`), an immediate fit
    skips the redundant ``agreed_chunk`` collective.  Returns ``(value, compiled)``
    that run."""
    if float(room) <= 0.0:
        from lxkit import memory as _lx_mem
        ctx_open = bool(_lx_mem.run().get("distributed_context_open", False))
        ctx_note = (
            " (distributed_context_open=True consumed device budget)"
            if ctx_open else " (distributed_context_open=False)"
        )
        _warn_zero_room_once(
            f"step-up-zero-room:{stage}:{value}",
            f"WARNING {stage or 'step_up'}: room=0 ({float(room) / 1e9:.2f} GB){ctx_note}; "
            f"keeping bounded proposal value={int(value)} without marching to top={int(top)}",
        )
        return int(value), compiled
    agreed_max = lambda ex: -agreed_chunk(-int(figure(ex)))
    got = agreed_max(compiled) if initial_bytes is None else int(initial_bytes)
    prev = None
    while got > room and value < top:
        a = 0.0 if prev is None else (got * value - prev[1] * prev[0]) / (value - prev[0])
        want = -(-value * (got - a) // (room - a)) if room > a else 2 * int(value)
        # Clamp before snapping: the caller's snap is defined only up to ``top``
        # (route G's divides by zero past it).
        nxt_v = min(snap(min(max(int(want), int(value) + 1), int(top))), int(top))
        nxt_c = build(nxt_v)
        nxt = agreed_max(nxt_c)
        if nxt >= got:
            break
        prev, (value, compiled, got) = (value, got), (nxt_v, nxt_c, nxt)
        announce_once(f"step-up:{stage}:{value}", f"{stage}: compiled {got / 1e9:.2f} GB at {value}")
    return value, compiled


def solve_bounded_chunk(
    room: float,
    fixed: float,
    slope: float,
    current: int,
    minimum: int,
) -> int | None:
    """Solve the largest chunk below ``current`` fitting ``fixed + chunk * slope <= room``.

    Returns ``None`` (keeping the caller's bounded proposal ``current``) when
    ``current <= minimum``, ``room <= 0.0``, ``room <= fixed``, ``slope <= 0.0``,
    or any bound is non-finite so fixed-overhead exceedances and degenerate
    slopes never collapse a proposal to ``minimum`` or divide by zero.
    """
    cur_i, min_i = int(current), int(minimum)
    if cur_i <= min_i:
        return None
    room_f, fixed_f, slope_f = float(room), float(fixed), float(slope)
    if not (
        math.isfinite(room_f)
        and math.isfinite(fixed_f)
        and math.isfinite(slope_f)
        and room_f > 0.0
        and room_f > fixed_f
        and slope_f > 0.0
    ):
        return None
    raw = (room_f - fixed_f) // slope_f
    if not math.isfinite(raw):
        return max(min_i, cur_i - 1)
    return max(min_i, min(cur_i - 1, int(raw)))


def check_chunk(chunk: int, *, build, fixed: float, per_unit: float, room: float,
                extra=lambda c, compiled: 0, minimum: int = 1, compiled=None, stage: str = "",
                platform: str | None = None) -> ChunkCheck:
    """Check the chunk an analytic model chose against its compiled executable.

    The planner prices its stage as ``fixed + chunk·per_unit`` new bytes per
    rank beside what is live and chose ``chunk`` for ``room``.  ``build(c)``
    compiles the executable of chunk ``c`` (``compiled`` passes one already
    built for ``chunk``).  Its figure is :func:`compiled_new_bytes` plus
    ``extra(c, compiled)``: what the stage holds beside it (a donated carry
    the caller allocates, a native handler's run-time scratch, a lookahead
    copy of its output).  Within the room the chunk runs as planned: nothing
    is recompiled and results are unchanged.  The analytic price never admits
    a chunk; only the compiled figure against the room does.  Over the room,
    the slope is corrected from this one point,
    ``per_unit = max(per_unit, (compiled - fixed) / chunk)``, the chunk solved
    directly, ``floor((room - fixed) / per_unit)``, and compiled once more.
    No bisection: a chunk already at ``minimum``, or a second figure still
    over the room, prints one warning line
    (``lxkit.memory.admit``) and the stage runs at that chunk.
    Every figure is the largest any rank read (:func:`agreed_chunk`) before
    it is compared, so every rank recompiles, or not, in lockstep (INVARIANTS 21).
    """
    import time
    chunk = int(chunk)
    if compiled is None:
        compiled = build(chunk)
    analytic = int(fixed + chunk * per_unit)
    local_bytes = compiled_new_bytes(compiled, extra=int(extra(chunk, compiled)),
                                     platform=platform)
    figure = lambda c, ex: -agreed_chunk(-compiled_new_bytes(ex, extra=int(extra(c, ex)),
                                                             platform=platform))
    started = time.perf_counter()
    # When local compiled bytes sit with >10x headroom below the already-agreed
    # room (and minimum headroom is uniform across ranks), still agree in one
    # lightweight scalar collective on P>1; at P==1 agreed_chunk is a zero-cost int cast.
    got = -agreed_chunk(-local_bytes)
    seconds = time.perf_counter() - started
    from lxkit import memory
    if float(room) > 0.0 and (got <= room or chunk <= minimum):
        if got > room:
            memory.admit(f"{stage or 'compiled chunk'} (chunk {chunk}, compiled)",
                         memory.priced(got, "compiled"), room)
        return ChunkCheck(chunk, compiled, analytic, got, max(analytic, got),
                          float(per_unit), False, seconds)
    slope = max(float(per_unit), (got - float(fixed)) / chunk) if chunk > 0 else float(per_unit)
    solved = solve_bounded_chunk(room, fixed, slope, chunk, minimum)
    if solved is None:
        if float(room) <= 0.0:
            ctx_open = bool(memory.run().get("distributed_context_open", False))
            ctx_note = (
                " (distributed_context_open=True consumed device budget)"
                if ctx_open else " (distributed_context_open=False)"
            )
            _warn_zero_room_once(
                f"check-chunk-zero-room:{stage}:{chunk}",
                f"WARNING {stage or 'check_chunk'}: room=0 ({float(room) / 1e9:.2f} GB){ctx_note}; "
                f"keeping bounded proposal chunk={chunk} without shrinking to minimum={int(minimum)}",
            )
            return ChunkCheck(chunk, compiled, analytic, got, max(analytic, got),
                              float(per_unit), False, seconds)
        _warn_zero_room_once(
            f"check-chunk-unbounded:{stage}:{chunk}",
            f"WARNING {stage or 'check_chunk'}: compiled {got / 1e9:.2f} GB exceeds room "
            f"{float(room) / 1e9:.2f} GB with fixed={float(fixed) / 1e9:.2f} GB, "
            f"slope={slope / 1e6:.1f} MB/unit; keeping bounded proposal chunk={chunk} "
            f"without shrinking to minimum={int(minimum)}",
        )
        return ChunkCheck(chunk, compiled, analytic, got, max(analytic, got),
                          float(slope), False, seconds)
    announce_once(f"check-chunk:{stage}:{chunk}:{solved}",
                  f"{stage}: compiled {got / 1e9:.2f} GB (analytic "
                  f"{analytic / 1e9:.2f} GB) over the room {room / 1e9:.2f} GB at chunk "
                  f"{chunk}; slope {per_unit / 1e6:.1f} -> {slope / 1e6:.1f} MB per unit, "
                  f"chunk {chunk} -> {solved}, recompiled once")
    compiled = build(solved)
    started = time.perf_counter()
    again = figure(solved, compiled)
    seconds += time.perf_counter() - started
    if again > room:
        memory.admit(f"{stage or 'compiled chunk'} (chunk {solved}, compiled)",
                     memory.priced(again, "compiled"), room)
    return ChunkCheck(solved, compiled, analytic, got, again, slope, True, seconds)
