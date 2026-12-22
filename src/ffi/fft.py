"""The k-convolution router: one factory per k-axis operation, one backend per platform.

Backend is chosen from the mesh device vendor only (never an env var):
- CUDA: nvidia-mathdx (NVRTC cuFFTDx fused kernels, disk-cached).
- cpu: host FFTW3-ABI plan backend (XLA unfolds/spin sums + ``cpp/fftw/``).
- ROCM: XLA backend except factories with a hipRTC ``cpp/kdft/`` row
  (``_ROCM_{KLEAD,KBOX,OUTER,PAIR}_TARGETS``).
- other / ``xla_reference()``: plain XLA (dense DFT GEMM up to ``XLA_KDFT_MAX_NK``,
  ``jnp.fft`` above), the same-device reference every vendor leg gates against.

Contract: ``docs/architecture/kconv.md``.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import math
import os
import secrets
import shutil
import sys
import threading
from collections import deque
from functools import lru_cache, partial
from pathlib import Path
from typing import Callable, NamedTuple

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P

from ffi.common.families import (
    active_gemm_route_label,
    is_kconv_demotion_key,
    kconv_route_label,
)

# ``common.fft_helpers`` is imported inside the
# function bodies that use them: importing any ``common`` submodule runs
# ``common/__init__.py``, which imports ``common.fft_helpers``, which imports
# this module, so a module-scope import here would close an import cycle.

__all__ = [
    "ffi_fft_scale", "validate_flat_spec", "xla_reference",
    # The k-convolution router: CUDA -> nvidia-mathdx, cpu -> the plan backend, else XLA.
    "KCONV_PAIR_TARGET", "KCONV_PARENT_TARGET", "KCONV_KLEAD_TARGET",
    "KFFT_KLEAD_TARGET", "KCONV_KMINOR_TARGET", "KFFT_KMINOR_TARGET",
    "KCONV_TARGETS", "KCONV_AXIS_MAX",
    "KDFT_KCONV_KLEAD_TARGET", "KDFT_KFFT_KLEAD_TARGET", "kdft_refusal", "rocm_klead_target",
    "KDFT_KCONV_KMINOR_TARGET", "KDFT_KFFT_KMINOR_TARGET", "kdft_kminor_refusal",
    "kminor_workspace_bytes",
    "kconv_backend", "require_kconv", "has_valid_kconv_ready_stamp", "has_valid_kdft_ready_stamp",
    "wait_nvrtc_headers_cufftdx",
    "mathdx_root", "cubin_cache_dir", "RTC_IMAGE_EXTS", "conv_kpair_scale",
    "kconv_plane_supports_in_kernel_qsel", "kconv_plane_supports_equal_windows",
    "kconv_parent_supports_equal_windows",
    "kdft_kbox_m7_scratch_bytes", "kdft_kbox_wparent_scratch_bytes", "has_fused_w_parent",
    "chi_kconv_scratch_bytes", "sigma_kconv_scratch_bytes", "sigma_kconv_stores_rows_in_kernel",
    "kconv_route_label", "active_gemm_route_label", "is_kconv_demotion_key",
    "kconv_demotions", "stage_rtc_headers", "supports_zeta_prewarm", "kconv_outer_dial_key",
    "fourier_plan_supports_fused_pair", "fourier_plan_pre_phase_before_gemm",
    "make_fused_conv_kpair", "make_fused_conv_kparent", "make_fused_conv_kplane",
    "KCONV_PLANE_TARGET",
    "KConvStored", "make_kconv_klead", "make_kconv_klead_unfold", "KCONV_KLEAD_UNFOLD_TARGET",
    "KCONV_KLEAD_UNFOLD_XBLOCK_TARGET", "klead_unfold_kf",
    "klead_unfold_scratch_bytes",
    "make_kconv_lorentz_unfold", "KCONV_KLEAD_LORENTZ_TARGET",
    "make_kfft_klead_unfold", "KFFT_KLEAD_UNFOLD_TARGET", "live_row_mask",
    "make_kconv_chi_unfold", "KCONV_CHI_UNFOLD_TARGET", "KCONV_CHI_UNFOLD_Q_TARGET", "chi_q_store_ok",
    "chi_unfold_scratch_bytes", "make_kconv_chi_vertex", "KCONV_CHI_VERTEX_TARGET",
    "make_kconv_kminor", "kconv_kminor_out_shape",
    "make_kfft_klead", "make_kfft_kminor",
    "make_local_kfft_klead", "make_local_kfft_kminor", "make_local_kconv_kminor",
    "make_local_kconv_klead",
    "KCONV_KLEAD_OUTER_TARGET", "klead_outer_refusal", "make_local_kconv_klead_outer",
    "KCONV_KLEAD_OUTER_DECODE_TARGET", "klead_outer_decode_refusal", "make_local_kconv_klead_outer_decode",
    "PLANE_FFT_GATHER_TARGET", "plane_fft_split", "plane_resident_bytes", "make_plane_fft_gather",
    "prewarm_gw_kgrid", "prewarm_bse_kgrid", "prewarm_plane_fft", "prewarm_fourier_pair",
    "prewarm_active_gemm", "prewarm_lg_project", "prewarm_active_subspace",
]

#: Persistent RTC image file extensions across device legs (CUDA cubin, ROCm HSACO).
RTC_IMAGE_EXTS: tuple[str, ...] = (".cubin", ".hsaco")

#: NVIDIA mathdx targets (CUDA leg, ``cpp/cufft/kconv_{mathdx,outer}_cuda_ffi.cc``).
KCONV_PAIR_TARGET = "lorrax_mathdx_kconv_pair"
KCONV_PARENT_TARGET = "lorrax_mathdx_kconv_parent"
KCONV_PLANE_TARGET = "lorrax_mathdx_kconv_plane"
KCONV_KLEAD_TARGET = "lorrax_mathdx_kconv_klead"
KCONV_KLEAD_OUTER_TARGET = "lorrax_mathdx_kconv_klead_outer"
KCONV_KLEAD_OUTER_DECODE_TARGET = "lorrax_mathdx_kconv_klead_outer_decode"
KCONV_KLEAD_UNFOLD_TARGET = "lorrax_mathdx_kconv_klead_unfold_kf"
KCONV_KLEAD_UNFOLD_XBLOCK_TARGET = "lorrax_mathdx_kconv_klead_unfold_xblock"
KCONV_KLEAD_LORENTZ_TARGET = "lorrax_mathdx_kconv_klead_lorentz_wparent"
KFFT_KLEAD_UNFOLD_TARGET = "lorrax_mathdx_kfft_klead_unfold"
KCONV_CHI_UNFOLD_TARGET = "lorrax_mathdx_kconv_chi_unfold"
KCONV_CHI_UNFOLD_Q_TARGET = "lorrax_mathdx_kconv_chi_unfold_q"
KCONV_CHI_VERTEX_TARGET = "lorrax_mathdx_kconv_chi_vertex"
KFFT_KLEAD_TARGET = "lorrax_mathdx_kfft_klead"
KCONV_KMINOR_TARGET = "lorrax_mathdx_kconv_kminor"
KFFT_KMINOR_TARGET = "lorrax_mathdx_kfft_kminor"
PLANE_FFT_GATHER_TARGET = "lorrax_mathdx_plane_fft_gather"
KCONV_TARGETS = (KCONV_PAIR_TARGET, KCONV_PARENT_TARGET, KCONV_PLANE_TARGET, KCONV_KLEAD_TARGET,
                 KCONV_KLEAD_OUTER_TARGET, KCONV_KLEAD_OUTER_DECODE_TARGET,
                 KCONV_KLEAD_UNFOLD_TARGET, KCONV_KLEAD_UNFOLD_XBLOCK_TARGET, KCONV_KLEAD_LORENTZ_TARGET,
                 KFFT_KLEAD_TARGET, KFFT_KLEAD_UNFOLD_TARGET, KCONV_CHI_UNFOLD_TARGET,
                 KCONV_CHI_UNFOLD_Q_TARGET, KCONV_CHI_VERTEX_TARGET, KCONV_KMINOR_TARGET,
                 KFFT_KMINOR_TARGET, PLANE_FFT_GATHER_TARGET)

#: ROCM kdft targets (hipRTC, ``cpp/kdft/``).
KDFT_KCONV_KLEAD_TARGET = "lorrax_kdft_kconv_klead"
KDFT_KFFT_KLEAD_TARGET = "lorrax_kdft_kfft_klead"
KDFT_KCONV_KMINOR_TARGET = "lorrax_kdft_kconv_kminor"
KDFT_KFFT_KMINOR_TARGET = "lorrax_kdft_kfft_kminor"
_ROCM_KLEAD_TARGETS = {"kconv_klead": KDFT_KCONV_KLEAD_TARGET,
                       "kfft_klead": KDFT_KFFT_KLEAD_TARGET,
                       "kconv_kminor": KDFT_KCONV_KMINOR_TARGET,
                       "kfft_kminor": KDFT_KFFT_KMINOR_TARGET}
KDFT_NK_MAX = 10240
KDFT_AXIS_MAX = 128
KDFT_KMINOR_NK_MAX = 10240
KDFT_KMINOR_AXIS_MAX = 128

KDFT_KCONV_KLEAD_UNFOLD_TARGET = "lorrax_kdft_kconv_klead_unfold"
KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET = "lorrax_kdft_kconv_klead_unfold_wparent"
KDFT_KFFT_KLEAD_UNFOLD_TARGET = "lorrax_kdft_kfft_klead_unfold"
KDFT_KCONV_CHI_UNFOLD_TARGET = "lorrax_kdft_kconv_chi_unfold"
KDFT_KCONV_CHI_UNFOLD_Q_TARGET = "lorrax_kdft_kconv_chi_unfold_q"
KDFT_KCONV_CHI_VERTEX_TARGET = "lorrax_kdft_kconv_chi_vertex"
_ROCM_KBOX_TARGETS = {"kconv_klead_unfold": KDFT_KCONV_KLEAD_UNFOLD_TARGET,
                      "kconv_klead_unfold_wparent": KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET,
                      "kfft_klead_unfold": KDFT_KFFT_KLEAD_UNFOLD_TARGET,
                      "kconv_chi_unfold": KDFT_KCONV_CHI_UNFOLD_TARGET,
                      "kconv_chi_unfold_q": KDFT_KCONV_CHI_UNFOLD_Q_TARGET,
                      "kconv_chi_vertex": KDFT_KCONV_CHI_VERTEX_TARGET}
KDFT_KBOX_LDS = 64 * 1024
KDFT_KBOX_AXIS_MAX = 40
KDFT_KBOX_WEDGE_AXIS_MAX = 40
KDFT_KBOX_CHI_AXIS_MAX = 40
KDFT_KBOX_RSPACE_NK_MAX = 10240
# Measured MI250X k-box arm thresholds (cpp/kdft/kbox_rspace_ffi.cc).
KDFT_KBOX_WEDGE_MIN_COLS = 16
KDFT_KBOX_PLANE_MIN_COLS = 16
KDFT_KBOX_CHI_SINGLE_MIN_LINES = 96
KDFT_KBOX_CHI_2D_AXIS_MAX = 24

KDFT_KCONV_KLEAD_OUTER_TARGET = "lorrax_kdft_kconv_klead_outer"
KDFT_KCONV_KLEAD_OUTER_DECODE_TARGET = "lorrax_kdft_kconv_klead_outer_decode"
_ROCM_OUTER_TARGETS = {"kconv_klead_outer": KDFT_KCONV_KLEAD_OUTER_TARGET,
                       "kconv_klead_outer_decode": KDFT_KCONV_KLEAD_OUTER_DECODE_TARGET}
KDFT_OUTER_AXIS_MAX = 40
KDFT_OUTER_ACC_MAX = 32
KDFT_OUTER_THREADS = 512
KDFT_OUTER_THREADS_1024 = 1024
KDFT_OUTER_MFMA_TILE_MAX = 8
KDFT_OUTER_MFMA_TILE_MAX_1024 = 4
KDFT_OUTER_MAX_CBLOCKS = 8
KDFT_OUTER_BOX_COLS = 64

KDFT_KCONV_PLANE_TARGET = "lorrax_kdft_kconv_plane"
KDFT_KCONV_PLANE_CONJ_TARGET = "lorrax_kdft_kconv_plane_conj"
KDFT_KCONV_PARENT_TARGET = "lorrax_kdft_kconv_parent"
KDFT_KCONV_PARENT_CONJ_TARGET = "lorrax_kdft_kconv_parent_conj"
KDFT_PLANE_FFT_GATHER_TARGET = "lorrax_kdft_plane_fft_gather"
_ROCM_PAIR_TARGETS = {"kconv_plane": KDFT_KCONV_PLANE_TARGET,
                      "kconv_plane_conj": KDFT_KCONV_PLANE_CONJ_TARGET,
                      "kconv_parent": KDFT_KCONV_PARENT_TARGET,
                      "kconv_parent_conj": KDFT_KCONV_PARENT_CONJ_TARGET,
                      "plane_fft_gather": KDFT_PLANE_FFT_GATHER_TARGET}
KDFT_PLANE_AXIS_MAX = 40


def _kdft_outer_enabled() -> bool:
    """``LORRAX_KDFT_OUTER``: unset/``measured``/``all``/``1``/``on``/``true`` enables native
    ROCm ``kconv_outer`` & ``kconv_outer_dec`` for every supported grid/tile; ``0``/``off``/
    ``false``/``disabled``/``none`` acts as an explicit disable kill-switch.  Anything else refuses."""
    import os
    v = os.environ.get("LORRAX_KDFT_OUTER", "").strip().lower()
    if v in ("", "measured", "all", "1", "on", "true"):
        return True
    if v in ("0", "off", "false", "disabled", "none"):
        return False
    raise ValueError(
        f"LORRAX_KDFT_OUTER={v!r}: want unset/'measured'/'all'/'1'/'on' (enabled) "
        "or '0'/'off'/'disabled' (disable kill-switch)")


def _kdft_outer_all() -> bool:
    """Backward-compatible helper: True unless ``LORRAX_KDFT_OUTER`` is explicitly disabled."""
    return _kdft_outer_enabled()


def kconv_outer_dial_key() -> str:
    """Canonical cache-key string for the outer k-convolution runtime dial."""
    return os.environ.get("LORRAX_KDFT_OUTER", "measured").strip().lower() or "measured"

def ffi_fft_scale(kind: str, norm: str | None, nk: int) -> float:
    """Total scale matching jnp.fft's norm conventions exactly:
    ifftn: backward/None -> 1/N, ortho -> 1/sqrt(N), forward -> 1;
    fftn : backward/None -> 1,  ortho -> 1/sqrt(N), forward -> 1/N.

    Computed HERE, in Python, and shipped to the handler as a plain scale —
    the handlers implement no norm convention of their own."""
    if norm == 'ortho':
        return 1.0 / math.sqrt(float(nk))
    if norm in (None, 'backward'):
        return 1.0 / float(nk) if kind == 'ifftn' else 1.0
    if norm == 'forward':
        return 1.0 if kind == 'ifftn' else 1.0 / float(nk)
    raise ValueError(f"Unsupported FFT norm={norm!r}")


def validate_flat_spec(spec: P, what: str) -> P:
    """FFT axes (leading three of the 3-D form) must be replicated; return
    the equivalent flat-form spec (nk axis replicated + original trail)."""
    axes = tuple(spec)
    if len(axes) < 3 or any(ax is not None for ax in axes[:3]):
        raise ValueError(
            f"FFI flat-k backend needs the three k axes of {what} replicated "
            f"(spec {spec}); sharded FFT axes are unsupported (same contract "
            f"as the XLA-path helpers).")
    return P(None, *axes[3:])


# ===========================================================================
# THE k-CONVOLUTION ROUTER — the ISDF pair convolution
# ===========================================================================
# CUDA -> the nvidia-mathdx family; cpu -> the plan backend; every other
# platform -> the XLA backend.  All return the SAME callable contract, so a
# consumer never branches on the backend.

#: cuFFTDx fp64 thread-FFT limit: a k-grid with a longer axis takes the XLA backend.
KCONV_AXIS_MAX = 40


def conv_kpair_scale(norm: str | None, nk: int, mult: float = 1.0) -> float:
    """Fold two inverse norms and one forward norm into one scalar."""
    si = ffi_fft_scale("ifftn", norm, nk)
    return si * si * ffi_fft_scale("fftn", norm, nk) * float(mult)


def _conv_kpair_phase_codes(phase, ns: int, label: str) -> np.ndarray:
    """Encode exact monomial phases as 0:+1, 1:+i, 2:-1, 3:-i."""
    values = np.asarray(phase, dtype=np.complex128).reshape(-1)
    if values.size != ns:
        raise ValueError(f"k-conv {label} phase has {values.size} entries; ns={ns}")
    quadrants = np.asarray([1, 1j, -1, -1j], dtype=np.complex128)
    codes = np.empty(ns, dtype=np.int64)
    for i, value in enumerate(values):
        hits = np.flatnonzero(np.abs(quadrants - value) <= 1e-14)
        if hits.size != 1:
            raise ValueError(
                f"k-conv {label} phase[{i}]={value!r} is not in {{+1,+i,-1,-i}}")
        codes[i] = int(hits[0])
    return codes


def _check_perm(perm, ns: int, label: str) -> np.ndarray:
    p = np.asarray(perm, dtype=np.int64).reshape(-1)
    if p.size != ns or sorted(int(v) for v in p) != list(range(ns)):
        raise ValueError(f"k-conv {label} perm {p.tolist()} is not a permutation of range({ns})")
    return p


def mathdx_root() -> str:
    """The installed nvidia-mathdx wheel's ``nvidia/mathdx`` directory, or a GATE refusal.

    Found from the Python package spec, never from an environment variable;
    NVRTC includes ``include/`` and ``external/cutlass/include`` beneath it.
    Return the physical wheel path so checkout symlinks do not change the
    FFI attribute and its persistent compilation key.
    """
    import importlib.util
    import os
    try:
        spec = importlib.util.find_spec("nvidia.mathdx")
    except ModuleNotFoundError:
        spec = None
    roots = list(spec.submodule_search_locations) if spec is not None else []
    for root in roots:
        if os.path.isfile(os.path.join(root, "include", "cufftdx.hpp")):
            return os.path.realpath(root)
    raise RuntimeError(
        "GATE mathdx-headers: got no importable nvidia.mathdx with "
        "include/cufftdx.hpp; want the nvidia-mathdx wheel, the only supported "
        "k-convolution backend on NVIDIA GPUs (docs/architecture/kconv.md#router); why: "
        "the fused k-convolution kernels are compiled at run time from its "
        "cuFFTDx headers; fix: pip install nvidia-mathdx.")


def _nvrtc_cuda_include() -> str:
    """The CUDA include NVRTC compiles against: beside the libnvrtc this process
    mapped (``lib/../include`` or ``lib/../../include``, as ``rtc::toolkit_include``
    derives it), or "" when no libnvrtc is mapped yet."""
    import os
    try:
        with open("/proc/self/maps") as fh:
            libs = {line.split(None, 5)[-1].strip() for line in fh if "/libnvrtc.so" in line}
    except OSError:
        return ""
    for lib in sorted(libs):
        d = os.path.dirname(lib)
        for rel in ("../include", "../../include"):
            inc = os.path.normpath(os.path.join(d, rel))
            if (os.path.isfile(os.path.join(inc, "cccl/cuda/std/type_traits"))
                    or os.path.isfile(os.path.join(inc, "cuda/std/type_traits"))):
                return inc
    return ""


#: :func:`stage_nvrtc_headers`' node-local directory once named (empty: not yet).
_NVRTC_STAGE: list = []


def _is_node_local_path(p: str) -> bool:
    import os
    rp = os.path.realpath(p)
    if (
        rp == "/tmp" or rp.startswith("/tmp/")
        or rp == "/dev/shm" or rp.startswith("/dev/shm/")
        or rp == "/local/scratch" or rp.startswith("/local/scratch/")
        or rp == "/lscratch" or rp.startswith("/lscratch/")
        or rp == "/mnt/bb" or rp.startswith("/mnt/bb/")
    ):
        return True
    for env_key in ("BBPATH", "SLURM_TMPDIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            er = os.path.realpath(raw).rstrip("/")
            if er and (rp == er or rp.startswith(er + "/")):
                return True
    return False


def stage_nvrtc_headers() -> str:
    """Copy NVRTC's header trees to node-local ``/tmp`` once per node (non-blocking); returns stage path or ""."""
    import fcntl
    import os
    if _NVRTC_STAGE:
        return _NVRTC_STAGE[0]
    try:
        src = mathdx_root()
    except RuntimeError:
        return ""
    cinc = _nvrtc_cuda_include()
    if not cinc:
        return ""                                  # no libnvrtc mapped yet: try again later
    if _is_node_local_path(cinc):
        _NVRTC_STAGE.append("")
        return ""                                  # headers already on local tmpfs
    user = os.environ.get("USER") or str(os.getuid())
    base = f"/tmp/lorrax-{user}/nvrtc-include/{_nvrtc_stage_key(src, cinc)}"
    _NVRTC_STAGE.append(base)
    if os.path.exists(os.path.join(base, ".complete")):
        return base
    try:
        os.makedirs(os.path.dirname(base), exist_ok=True)
        lock_fd = os.open(base + ".lock", os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(lock_fd)
            return base                            # another rank on this node holds LOCK_EX
    except OSError:
        return base
    try:
        threading.Thread(
            target=_copy_nvrtc_headers, args=(src, cinc, base, lock_fd),
            name="lorrax-nvrtc-headers", daemon=True,
        ).start()
    except Exception:                              # noqa: BLE001
        try:
            os.close(lock_fd)
        except OSError:
            pass
    return base


def stage_rtc_headers(mesh: Mesh | None = None) -> str:
    """Stage platform RTC headers to node-local storage when required (no-op off CUDA)."""
    if mesh is not None:
        from ffi.gate import mesh_ffi_platform
        if mesh_ffi_platform(mesh) != "CUDA":
            return ""
    return stage_nvrtc_headers()


def kconv_demotions() -> dict[str, str]:
    """Active k-convolution runtime demotions (family -> reason)."""
    out: dict[str, str] = {}
    if _MATHDX_DOWN:
        out["kconv"] = f"nvidia-mathdx -> XLA: {_MATHDX_DOWN[0]}"
    if _KDFT_DOWN:
        key = "kconv(kdft)" if "kconv" in out else "kconv"
        out[key] = f"kdft -> XLA: {_KDFT_DOWN[0]}"
    return out


def supports_zeta_prewarm(mesh: Mesh) -> bool:
    """True when the zeta k-convolution path benefits from ahead-of-time RTC prewarm."""
    return kconv_backend(mesh) == "mathdx"


def _nvrtc_stage_key(src: str, cinc: str) -> str:
    """16 hex: FNV-1a 64 over (basename + 0x1e + content) of the cuFFTDx, commonDx,
    CUTLASS and CCCL version files, then ``mathdx-dist:`` + the sorted
    ``nvidia_mathdx-*.dist-info`` names each followed by ``;`` (``rtc_build.cc``)."""
    import os

    def fnv(data: bytes, h: int) -> int:
        for b in data:
            h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        return h

    cccl = f"{cinc}/cccl/cuda/std/__cccl/version.h"
    if not os.path.exists(cccl):
        cccl = f"{cinc}/cuda/std/__cccl/version.h"
    h = 1469598103934665603
    for f in (f"{src}/include/cufftdx/cufftdx_version.hpp", f"{src}/include/commondx/commondx_version.hpp",
              f"{src}/external/cutlass/include/cutlass/version.h", cccl):
        try:
            with open(f, "rb") as fh:
                body = fh.read()
        except OSError:
            body = b""
        h = fnv(os.path.basename(f).encode() + b"\x1e" + body, h)
    try:
        names = sorted(n for n in os.listdir(os.path.join(src, "..", ".."))
                       if n.startswith("nvidia_mathdx-") and len(n) > 10 and n.endswith(".dist-info"))
    except OSError:
        names = []
    h = fnv(("mathdx-dist:" + "".join(n + ";" for n in names)).encode(), h)
    return f"{h:016x}"


def _parallel_copy_tree(pool, roots: list, extra_files: list = ()) -> None:
    """Parallel BFS directory scan + raw-byte file copy (avoids slow per-file copystat RPCs on DVS/CFS)."""
    pending = deque(roots)
    files = list(extra_files)

    def scan_dir(item):
        sdir, ddir, skip = item
        os.makedirs(ddir, exist_ok=True)
        subdirs, local_files = [], []
        for e in os.scandir(sdir):
            if e.name in skip:
                continue
            dp = os.path.join(ddir, e.name)
            if e.is_dir(follow_symlinks=False):
                subdirs.append((e.path, dp, ()))
            elif e.is_file(follow_symlinks=False):
                local_files.append((e.path, dp))
        return subdirs, local_files

    while pending:
        batch = [pending.popleft() for _ in range(len(pending))]
        for subdirs, local_files in pool.map(scan_dir, batch):
            pending.extend(subdirs)
            files.extend(local_files)

    def copy_one(pair):
        with open(pair[0], "rb") as rf, open(pair[1], "wb") as wf:
            wf.write(rf.read())

    for _ in pool.map(copy_one, files):
        pass


def _copy_nvrtc_headers(src: str, cinc: str, base: str, lock_fd: int | None = None) -> None:
    def _atomic_install_dir(src_dir: str, dst_dir: str) -> None:
        stale_dir = None
        if os.path.exists(dst_dir):
            stale_dir = f"{dst_dir}.stale.{os.getpid()}.{secrets.token_hex(4)}"
            os.rename(dst_dir, stale_dir)
        os.rename(src_dir, dst_dir)
        if stale_dir is not None:
            shutil.rmtree(stale_dir, ignore_errors=True)

    tmp1: str | None = None
    tmp2: str | None = None
    try:
        os.makedirs(os.path.dirname(base), exist_ok=True)
        if lock_fd is None:
            lock_fd = os.open(base + ".lock", os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
        workers = min(8, max(2, os.cpu_count() or 4))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            if not (os.path.exists(os.path.join(base, ".complete"))
                    or os.path.exists(os.path.join(base, ".complete_cufftdx"))):
                tmp1 = f"{base}.p1.{os.getpid()}.{secrets.token_hex(4)}"
                shutil.rmtree(tmp1, ignore_errors=True)
                # Phase 1: cuFFTDx + commonDx + CCCL cuda/nv + top-level CUDA headers (~2-3 s).
                skip_dx = ("cublasdx", "cublasdx.hpp", "curanddx", "curanddx.hpp",
                           "cusolverdx", "cusolverdx.hpp", "nvcompdx", "nvcompdx.hpp")
                roots = [(os.path.join(src, "include"), os.path.join(tmp1, "nvidia/mathdx/include"), skip_dx)]
                cccl_dir = os.path.join(cinc, "cccl")
                if os.path.isdir(cccl_dir):
                    for sub in ("cuda", "nv"):
                        sp = os.path.join(cccl_dir, sub)
                        if os.path.isdir(sp):
                            roots.append((sp, os.path.join(tmp1, "cuda_include/cccl", sub), ()))
                else:
                    for sub in ("cuda", "nv"):
                        sp = os.path.join(cinc, sub)
                        if os.path.isdir(sp):
                            roots.append((sp, os.path.join(tmp1, "cuda_include", sub), ()))
                crt_dir = os.path.join(cinc, "crt")
                if os.path.isdir(crt_dir):
                    roots.append((crt_dir, os.path.join(tmp1, "cuda_include/crt"), ()))
                dst_cinc = os.path.join(tmp1, "cuda_include")
                os.makedirs(dst_cinc, exist_ok=True)
                top_files = [(e.path, os.path.join(dst_cinc, e.name))
                             for e in os.scandir(cinc) if e.is_file(follow_symlinks=False)]
                _parallel_copy_tree(pool, roots, top_files)
                with open(os.path.join(tmp1, ".complete_cufftdx"), "w"):
                    pass
                _atomic_install_dir(tmp1, base)
                tmp1 = None
            if not os.path.exists(os.path.join(base, ".complete")):
                # Phase 2: cuBLASDx + CUTLASS headers staged into sibling tmp2, then
                # installed atomically without touching live Phase-1 files.
                tmp2 = f"{base}.p2.{os.getpid()}.{secrets.token_hex(4)}"
                shutil.rmtree(tmp2, ignore_errors=True)
                os.makedirs(tmp2, exist_ok=True)
                roots2, files2 = [], []
                cublas_src = os.path.join(src, "include", "cublasdx")
                cublas_tmp = os.path.join(tmp2, "cublasdx")
                if os.path.isdir(cublas_src):
                    roots2.append((cublas_src, cublas_tmp, ()))
                hpp_src = os.path.join(src, "include", "cublasdx.hpp")
                hpp_tmp = os.path.join(tmp2, "cublasdx.hpp")
                if os.path.isfile(hpp_src):
                    files2.append((hpp_src, hpp_tmp))
                cut_src = os.path.join(src, "external/cutlass/include")
                cut_tmp = os.path.join(tmp2, "cutlass_include")
                if os.path.isdir(cut_src):
                    roots2.append((cut_src, cut_tmp, ()))
                if roots2 or files2:
                    _parallel_copy_tree(pool, roots2, files2)
                os.makedirs(os.path.join(base, "nvidia/mathdx/include"), exist_ok=True)
                if os.path.isdir(cublas_tmp):
                    _atomic_install_dir(cublas_tmp, os.path.join(base, "nvidia/mathdx/include/cublasdx"))
                if os.path.isfile(hpp_tmp):
                    os.replace(hpp_tmp, os.path.join(base, "nvidia/mathdx/include/cublasdx.hpp"))
                if os.path.isdir(cut_tmp):
                    os.makedirs(os.path.join(base, "nvidia/mathdx/external/cutlass"), exist_ok=True)
                    _atomic_install_dir(cut_tmp, os.path.join(base, "nvidia/mathdx/external/cutlass/include"))
                tmp_marker = os.path.join(base, f".complete.tmp.{os.getpid()}.{secrets.token_hex(4)}")
                with open(tmp_marker, "w"):
                    pass
                os.replace(tmp_marker, os.path.join(base, ".complete"))
    except Exception:                                         # noqa: BLE001
        pass                                                  # never block caller; wheel path stays in use
    finally:
        if tmp1 is not None:
            shutil.rmtree(tmp1, ignore_errors=True)
        if tmp2 is not None:
            shutil.rmtree(tmp2, ignore_errors=True)
        if lock_fd is not None:
            try:
                os.close(lock_fd)
            except OSError:
                pass


class _ThreadLocalStack(threading.local):
    """Per-thread list proxy so truthiness and stack ops stay isolated per thread."""

    def _items(self) -> list:
        items = getattr(self, "items", None)
        if items is None:
            items = []
            self.items = items
        return items

    def __bool__(self) -> bool:
        return bool(self._items())

    def __len__(self) -> int:
        return len(self._items())

    def __getitem__(self, idx):
        return self._items()[idx]

    def append(self, value) -> None:
        self._items().append(value)

    def pop(self):
        return self._items().pop()

    def clear(self) -> None:
        self._items().clear()


#: Non-empty on the active thread inside :func:`xla_reference`.
_XLA_REFERENCE = _ThreadLocalStack()


@contextlib.contextmanager
def xla_reference():
    """Build every factory inside this block on the XLA backend, on any platform.

    The reference a kept vendor route is gated against on the same device
    (``tests/test_kconv_xla_gate.py``) and timed against.  A factory decides
    its backend when it is built, so the callables it returns keep it after
    the block ends.  It is a Python argument of the caller, not an environment
    variable, so no deployment can select it by accident.
    """
    _XLA_REFERENCE.append(True)
    try:
        yield
    finally:
        _XLA_REFERENCE.pop()


#: Why the mathdx family cannot run on this job's devices: set once by
#: :func:`require_kconv` when its probe compile fails on any process.
_MATHDX_DOWN: list = []
#: True when startup deferred the cold-cache mathdx toolchain probe until the first kconv plan compile.
_MATHDX_PROBE_DEFERRED: list[bool] = [False]
_MATHDX_PROBE_LOCK = threading.RLock()
#: True when startup deferred the cold-cache ROCM kdft probe until the first ROCM kconv plan build.
_KDFT_PROBE_DEFERRED: list[bool] = [False]
_KDFT_PROBE_LOCK = threading.RLock()
#: Monotonic sequence counters for dedicated kconv startup/probe KV keys.
_MATHDX_DEFER_SEQ: list[int] = [0]
_KDFT_DEFER_SEQ: list[int] = [0]
_KCONV_DEMOTE_SEQ: list[int] = [0]
_KDFT_PROBE_SEQ: list[int] = [0]
_OUTER_DECODE_PREP_SEQ: list[int] = [0]


def mathdx_refusal(kgrid, *, kminor: bool = False, optin: int | None = None) -> str:
    """Why the mathdx family cannot serve ``kgrid`` on this device ("" when it can).

    Decided from the grid and the device's opt-in shared memory per block
    (``optin``, default the attribute), so every rank of a job decides alike:
    an axis above :data:`KCONV_AXIS_MAX`; a split-arm plane tile of 16
    columns (every k-box mode's floor at ns <= 4) beyond the opt-in memory;
    for the k-minor modes 4/5, which have no split arm, one k-box column
    beyond it; or a failed probe compile at startup.
    """
    if _MATHDX_DOWN:
        return _MATHDX_DOWN[0]
    nx, ny, nz = (int(v) for v in kgrid)
    if max(nx, ny, nz) > KCONV_AXIS_MAX:
        return f"an axis above {KCONV_AXIS_MAX}, the fp64 cuFFTDx thread-FFT limit"
    have = _optin_smem_bytes() if optin is None else int(optin)
    if have is None:
        return ""
    plane, column = 16 * 16 * ((ny * (nz | 1)) | 1), 16 * ((nx * ny * (nz | 1)) | 1)
    # ponytail: one floor for every k-box mode; a single-pass mode-2/3 tile could still fit a
    # grid with nx < 8 that this sends to XLA.
    if kminor and column > have:
        return (f"one k-box column needs {column} B > {have} B of opt-in shared memory "
                "(the k-minor modes 4 and 5 have no split arm)")
    if plane > have:
        return f"a split-arm plane tile needs {plane} B > {have} B of opt-in shared memory"
    return ""


def kconv_backend(mesh: Mesh, kgrid=None, *, kminor: bool = False) -> str:
    """``'mathdx'`` on a CUDA mesh, ``'plan'`` on a cpu mesh, ``'xla'`` on every
    other platform and inside :func:`xla_reference`.  With ``kgrid`` (and
    ``kminor`` for modes 4/5), a CUDA mesh takes ``'xla'`` where
    :func:`mathdx_refusal` names a reason, announced once per grid as a warning."""
    from ffi.gate import mesh_ffi_platform
    if _XLA_REFERENCE:
        return "xla"
    backend = {"CUDA": "mathdx", "cpu": "plan"}.get(mesh_ffi_platform(mesh), "xla")
    if backend != "mathdx" or (kgrid is None and not _MATHDX_DOWN):
        return backend
    why = _MATHDX_DOWN[0] if kgrid is None else mathdx_refusal(kgrid, kminor=kminor)
    if not why:
        return backend
    from ffi.gate import announce_once
    grid = "" if kgrid is None else f" for k-grid {tuple(int(v) for v in kgrid)}"
    msg = (f"[kconv] k-convolution router: CUDA -> XLA (jnp.fft){grid}"
           f"{' (k-minor)' if kminor else ''}, not nvidia-mathdx: {why}")
    if announce_once(("kconv", "xla", None if kgrid is None else tuple(kgrid), kminor), msg):
        import warnings
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return "xla"


def _kgrid_attrs(kg, **extra) -> dict:
    return dict(nkx=np.int64(kg[0]), nky=np.int64(kg[1]), nkz=np.int64(kg[2]), **extra)


def _local_mesh_dev(mesh: Mesh):
    local = [d for d in mesh.devices.flat if d.process_index == jax.process_index()]
    return local[0] if local else jax.local_devices()[0]


#: Why the kdft family cannot run on this job's devices (set once by :func:`require_kconv`).
_KDFT_DOWN: list = []


def _kdft_grid_refusal(kgrid, axis_max: int, nk_max: int, label: str) -> str:
    kg = tuple(int(v) for v in kgrid)
    nk = kg[0] * kg[1] * kg[2]
    if max(kg) > axis_max:
        return f"GATE kdft-axis: got k-grid {kg}; want every axis <= {axis_max} ({label})"
    if nk > nk_max:
        return f"GATE kdft-nk: got nk={nk}; want nk <= {nk_max} ({label})"
    return ""


def kdft_refusal(kgrid) -> str:
    """Why kdft cannot serve ``kgrid`` ("" when it can): beyond its verified range."""
    return _kdft_grid_refusal(kgrid, KDFT_AXIS_MAX, KDFT_NK_MAX, "kdft's verified range")


def kdft_kminor_refusal(kgrid) -> str:
    """Why the k-minor kdft pair cannot serve ``kgrid`` ("" when it can)."""
    return _kdft_grid_refusal(kgrid, KDFT_KMINOR_AXIS_MAX, KDFT_KMINOR_NK_MAX,
                              "the k-minor pair's verified range")


_KDFT_REFUSAL = {"kconv_kminor": kdft_kminor_refusal, "kfft_kminor": kdft_kminor_refusal}


def _rocm_target(mesh: Mesh, target: str | None, why_fn, key: tuple, what: str, *,
                 fallback: str = "XLA, not kdft", probe: bool = True,
                 stacklevel: int = 4) -> str | None:
    """Unified ROCM kdft router: returns ``target`` when usable, else ``None`` (announcing once)."""
    from ffi.gate import mesh_ffi_platform
    if _XLA_REFERENCE or _KDFT_DOWN or mesh_ffi_platform(mesh) != "ROCM" or not target:
        return None
    if probe:
        from ffi.common import ffi_loader
        ok, why = ffi_loader.probe_target(target, "ROCM")
        why = why_fn() if ok else f"no {target} handler ({why})"
    else:
        why = why_fn()
    if why:
        from ffi.gate import announce_once
        msg = f"[kconv] k-convolution router: ROCM {what} -> {fallback}: {why}"
        if announce_once(key, msg):
            import warnings
            warnings.warn(msg, RuntimeWarning, stacklevel=stacklevel)
        return None
    _note_rocm_target(target)
    return target


def rocm_klead_target(mesh: Mesh, kgrid, factory: str) -> str | None:
    """The kdft target serving ``factory`` on ``mesh``, or ``None`` (XLA backend)."""
    kg = tuple(int(v) for v in kgrid)
    return _rocm_target(mesh, _ROCM_KLEAD_TARGETS.get(factory),
                        lambda: _KDFT_REFUSAL.get(factory, kdft_refusal)(kg),
                        ("kconv", "kdft", factory, kg), factory,
                        fallback="XLA (jnp.fft), not kdft", probe=False, stacklevel=3)


def _kbox_single_arm(kgrid, group: int, operands: int, lds: int) -> tuple[int, int]:
    """``(tr, per_col)`` of ``lrx_kbox::kbox_plan`` (kbox_stage.cuh) for c128, ``min_tr = 1``."""
    nx, ny, nz = (int(v) for v in kgrid)
    per_col = int(operands) * int(group) * (((nx * ny * (nz | 1)) | 1) * 16)
    lines = nx * ny * nz // max(nx, ny, nz)
    want = 8
    while want * group * lines < 256:
        want *= 2
    cap = 1
    while 2 * cap * per_col <= lds // 2:
        cap *= 2
    tr = min(want, cap)
    return (tr if tr * per_col <= lds else 0), per_col


def _align16(n: int) -> int:
    return ((int(n) + 15) // 16) * 16


def _kdft_kbox_m7_plan(kgrid, ns: int, lds: int = KDFT_KBOX_LDS) -> tuple[str | None, bool, bool, bool, int, int]:
    """Mirror of ``kbox_unfold_ffi.cc::plan_m7``: ``(arm, single_fits, col_fits, split_fits, split_tile, pr_bytes)``."""
    import os
    nx, ny, nz = (int(v) for v in kgrid)
    ss = int(ns) * int(ns)
    lds_i = int(lds)
    tr, per_col = _kbox_single_arm((nx, ny, nz), ss, 1, lds_i)
    prune_static = _align16(2 * ny * nz) + _align16(2 * nz) + 32
    single_fits = bool(tr) and (tr * ss >= 2) and (tr * per_col + prune_static <= lds_i)

    pr_bytes = (((ny * (nz | 1)) | 1) * 16)
    fwd_static = _align16(nz) + 16
    split_avail = lds_i - fwd_static
    split_tile = max(1, split_avail // pr_bytes // ss) * ss
    split_fits = (split_tile * pr_bytes) <= split_avail
    col_bytes = (((nx * ny * (nz | 1)) | 1) * 16)
    col_fits = split_fits and (col_bytes + prune_static <= lds_i)

    raw_force = os.environ.get("LORRAX_KDFT_KBOX_ARM", "")
    force = 1 if raw_force == "single" else (2 if raw_force == "split" else (3 if raw_force == "col" else 0))
    want_single = single_fits if force == 1 else (False if force >= 2 else single_fits)
    if want_single:
        arm: str | None = "single"
    elif col_fits and force != 2:
        arm = "col"
    elif split_fits:
        arm = "split"
    else:
        arm = None
    return arm, single_fits, col_fits, split_fits, split_tile, pr_bytes


def kdft_kbox_refusal(kgrid, ns: int, lds: int = KDFT_KBOX_LDS) -> str:
    """Why the ROCM k-box stage cannot serve mode 7 on ``kgrid`` at ``ns`` ("" when it can)."""
    kg = tuple(int(v) for v in kgrid)
    if max(kg) > KDFT_KBOX_AXIS_MAX:
        return (f"GATE kdft-axis: got k-grid {kg}; want every axis <= "
                f"{KDFT_KBOX_AXIS_MAX} (the k-box stage's direct-DFT line transform)")
    why = kdft_refusal(kg)
    if why:
        return why
    if int(ns) not in (1, 2, 4):
        return f"GATE kdft-kbox-operands: got ns={ns}; want ns in (1, 2, 4)"
    arm, _single_fits, _col_fits, _split_fits, split_tile, pr_bytes = _kdft_kbox_m7_plan(kg, ns, lds)
    if arm is not None:
        return ""
    ss = int(ns) * int(ns)
    return (f"GATE kdft-kbox-residency: got k-grid {kg} ns={ns}, whose split plane tile of one "
            f"spin group ({ss} columns) needs {split_tile * pr_bytes} B; want it in a block's "
            f"{lds // 1024} KiB of LDS; the router keeps such grids on XLA")


def kdft_kbox_m7_scratch_bytes(kgrid, ns: int, n_pairs: int, lds: int = KDFT_KBOX_LDS) -> int:
    """Per-rank runtime scratch bytes for ROCM mode 7 (0 on single arm; 1 GiB cap on split/col arms).

    Exact byte-for-byte mirror of ``kbox_unfold_ffi.cc::KleadUnfold``'s ``ScratchAllocator``
    allocation (``chunk * per_pair`` with ``per_pair = nk * ns^2 * 16`` and ``kSplitScratchCap = 1 GiB``).
    """
    pairs = int(n_pairs)
    if pairs <= 0 or kdft_kbox_refusal(kgrid, ns, lds):
        return 0
    arm, *_ = _kdft_kbox_m7_plan(kgrid, ns, lds)
    if arm is None or arm == "single":
        return 0
    nx, ny, nz = (int(v) for v in kgrid)
    nk = nx * ny * nz
    per_pair = nk * int(ns) * int(ns) * 16
    cap = 1 << 30
    chunk = max(1, min(pairs, cap // per_pair))
    return chunk * per_pair


def kdft_kbox_arm(mode: int, kgrid, ns: int, nsr: int | None = None,
                  lds: int = KDFT_KBOX_LDS) -> tuple[str | None, int]:
    """``(arm, tile_columns)`` for ROCM k-box mode 9 or 11 (mirror of ``kbox_rspace_ffi.cc``)."""
    import os
    nx, ny, nz = (int(v) for v in kgrid)
    group = int(ns) * int(ns if nsr is None else nsr)
    operands = 2 if int(mode) == 11 else 1
    tr, per_col = _kbox_single_arm((nx, ny, nz), group, operands, lds)
    single_fits = bool(tr)
    lines = tr * group * operands * nx * ny * nz // max(nx, ny, nz)
    single_rule = single_fits and (2 * tr * per_col <= lds and lines >= KDFT_KBOX_CHI_SINGLE_MIN_LINES
                                   if int(mode) == 11 else tr * group >= KDFT_KBOX_WEDGE_MIN_COLS)
    pr = (ny * (nz | 1)) | 1
    grp = group * operands
    tile = max(1, lds // (pr * 16) // group) * group
    if int(mode) == 11 and tile >= grp:
        tile = (tile // grp) * grp
    split_fits = tile * pr * 16 <= lds
    force = os.environ.get("LORRAX_KDFT_KBOX_ARM", "")
    if single_fits if force == "single" else (not split_fits and single_rule) if force.startswith("split") \
            else single_rule:
        return "single", tr * group * operands
    three = nz > 1 and (force == "split3" or (force != "split2" and (not split_fits or tile < KDFT_KBOX_PLANE_MIN_COLS)))
    if three:
        zt = max(1, lds // ((nz | 1) * 16) // group) * group
        if int(mode) == 11 and zt >= grp:
            zt = (zt // grp) * grp
        if zt * (nz | 1) * 16 <= lds and ((ny | 1) * 16) <= lds:
            return "split3", zt
    return ("split", tile) if split_fits else (None, 0)


def _kbox_rspace_refusal(mode: int, kg, ns: int, nsr: int | None, lds: int) -> str:
    name = "kdft_kbox_wedge_refusal" if mode == 9 else "kdft_kbox_chi_refusal"
    amax = KDFT_KBOX_WEDGE_AXIS_MAX if mode == 9 else KDFT_KBOX_CHI_AXIS_MAX
    if max(kg) > amax:
        return (f"GATE kdft-axis: got k-grid {kg}; want every axis <= {amax} "
                f"(k-box mode {mode}'s direct-DFT line transform)")
    nk = kg[0] * kg[1] * kg[2]
    if nk > KDFT_KBOX_RSPACE_NK_MAX:
        return (f"GATE kdft-nk: got k-grid {kg} (nk={nk}); want nk <= {KDFT_KBOX_RSPACE_NK_MAX} "
                f"(k-box mode {mode}'s verified range: KDFT_KBOX_RSPACE_NK_MAX)")
    if mode == 11 and kg[2] == 1 and max(kg[0], kg[1]) > KDFT_KBOX_CHI_2D_AXIS_MAX:
        return (f"GATE kdft-kbox-chi-2d: got the 2-D k-grid {kg}; want both axes <= {KDFT_KBOX_CHI_2D_AXIS_MAX} "
                "(k-box mode 11 on longer 2-D axes measured slower than the XLA route: KDFT_KBOX_CHI_2D_AXIS_MAX)")
    arm, _ = kdft_kbox_arm(mode, kg, ns, nsr, lds)
    if arm is None:
        group = int(ns) * int(ns if nsr is None else nsr)
        pr = (kg[1] * (kg[2] | 1)) | 1
        return (f"GATE kdft-kbox-residency: got k-grid {kg} widths ({ns}, {nsr or ns}), whose split plane tile "
                f"of one spin group ({group} columns of a padded (ky, kz) plane, or of a z-line) needs "
                f"{group * pr * 16} B; want it in a block's {lds // 1024} KiB of LDS (k-box mode {mode}; ffi.fft.{name})")
    return ""


def kdft_kbox_wedge_refusal(kgrid, ns: int, nsr: int | None = None, lds: int = KDFT_KBOX_LDS) -> str:
    """Why ROCM k-box cannot serve mode 9 on ``kgrid`` with widths ``(ns, nsr)`` ("" when it can)."""
    return _kbox_rspace_refusal(9, tuple(int(v) for v in kgrid), ns, nsr, lds)


def kdft_kbox_chi_refusal(kgrid, ns: int, lds: int = KDFT_KBOX_LDS) -> str:
    """Why ROCM k-box cannot serve mode 11 on ``kgrid`` at ``ns`` ("" when it can)."""
    return _kbox_rspace_refusal(11, tuple(int(v) for v in kgrid), ns, None, lds)


def kdft_kbox_chi_scratch_bytes(kgrid, ns: int, tile_bytes: int, lds: int = KDFT_KBOX_LDS) -> int:
    """Per-rank runtime scratch bytes for ROCM mode 11 (0 on single arm)."""
    if not (kdft_kbox_arm(11, kgrid, ns, None, lds)[0] or "").startswith("split"):
        return 0
    nk = int(np.prod([int(v) for v in kgrid]))
    return max(nk * 2 * int(ns) * int(ns) * 16, min(int(tile_bytes), 1 << 30))


def _kdft_kbox_wparent_plan(
    kgrid, ns: int, wa: int = 1, wb: int = 1, lds: int = KDFT_KBOX_LDS
) -> tuple[str | None, bool, bool, bool, int, int, int]:
    """Mirror of ``kbox_unfold_ffi.cc::plan_wparent``:
    ``(arm, single_fits, col_fits, split_fits, split_tile_g, split_tile_w, pr_bytes)``.
    """
    import os
    nx, ny, nz = (int(v) for v in kgrid)
    ss = int(ns) * int(ns)
    ws = int(wa) * int(wb)
    tgrp = ss + ws
    lds_i = int(lds)
    prune_static = _align16(2 * ny * nz) + _align16(2 * nz) + 32
    avail = lds_i - prune_static
    tr, per_col = _kbox_single_arm((nx, ny, nz), tgrp, 1, avail) if avail > 0 else (0, 0)
    single_fits = (avail > 0) and (tr >= 1) and (tr * per_col <= avail)

    pr_bytes = (((ny * (nz | 1)) | 1) * 16)
    fwd_static = _align16(nz) + 16
    split_avail = lds_i - fwd_static
    split_tile_g = max(1, split_avail // pr_bytes // ss) * ss
    split_tile_w = max(1, lds_i // pr_bytes // ws) * ws
    split_fits = (split_tile_g * pr_bytes <= split_avail) and (split_tile_w * pr_bytes <= lds_i)
    col_bytes = (((nx * ny * (nz | 1)) | 1) * 16)
    col_fits = split_fits and (int(wa) == 1 and int(wb) == 1) and (col_bytes + prune_static <= lds_i)

    raw_force = os.environ.get("LORRAX_KDFT_KBOX_ARM", "")
    force = 1 if raw_force == "single" else (2 if raw_force == "split" else (3 if raw_force == "col" else 0))
    want_single = single_fits if force == 1 else (False if force >= 2 else single_fits)
    if want_single:
        arm: str | None = "single"
    elif col_fits and force != 2:
        arm = "col"
    elif split_fits:
        arm = "split"
    else:
        arm = None
    return arm, single_fits, col_fits, split_fits, split_tile_g, split_tile_w, pr_bytes


def kdft_kbox_wparent_refusal(kgrid, ns: int, wa: int = 1, wb: int = 1,
                              lds: int = KDFT_KBOX_LDS) -> str:
    """Why ROCM mode-7 fused W-parent cannot serve ``kgrid`` at ``(ns, wa, wb)`` ("" when it can)."""
    kg = tuple(int(v) for v in kgrid)
    if len(kg) != 3 or min(kg) < 1 or max(kg) > KDFT_KBOX_AXIS_MAX:
        return (f"GATE kdft-axis: got k-grid {kg}; want every axis in [1, "
                f"{KDFT_KBOX_AXIS_MAX}] (the k-box stage's direct-DFT line transform)")
    why = kdft_refusal(kg)
    if why:
        return why
    if int(ns) not in (1, 2, 4) or not (1 <= int(wa) <= 4) or not (1 <= int(wb) <= 4):
        return (f"GATE kdft-kbox-operands: got ns={ns}, W=({wa},{wb}); "
                "want ns in (1, 2, 4) and 1 <= wa, wb <= 4")
    arm, _single_fits, _col_fits, _split_fits, split_tile_g, split_tile_w, pr_bytes = (
        _kdft_kbox_wparent_plan(kg, ns, wa, wb, lds)
    )
    if arm is not None:
        return ""
    return (f"GATE kdft-kbox-residency: got k-grid {kg} ns={ns} W=({wa},{wb}), whose split plane "
            f"tile needs G={split_tile_g * pr_bytes} B, W={split_tile_w * pr_bytes} B; want each "
            f"in a block's {int(lds) // 1024} KiB of LDS")


def kdft_kbox_wparent_scratch_bytes(
    kgrid, ns: int, n_pairs: int, wa: int = 1, wb: int = 1, lds: int = KDFT_KBOX_LDS
) -> int:
    """Per-rank runtime scratch bytes for ROCM mode-7 fused W-parent (0 on single arm; 1 GiB cap on split/col arms).

    Exact byte-for-byte mirror of ``kbox_unfold_ffi.cc::KleadUnfoldWParent``'s ``ScratchAllocator``
    allocation (``chunk * per_pair`` with ``per_pair = nk * (ns^2 + wa * wb) * 16`` and
    ``kSplitScratchCap = 1 GiB``).
    """
    pairs = int(n_pairs)
    if pairs <= 0 or kdft_kbox_wparent_refusal(kgrid, ns, wa, wb, lds):
        return 0
    arm, *_ = _kdft_kbox_wparent_plan(kgrid, ns, wa, wb, lds)
    if arm is None or arm == "single":
        return 0
    nx, ny, nz = (int(v) for v in kgrid)
    nk = nx * ny * nz
    per_pair = nk * (int(ns) * int(ns) + int(wa) * int(wb)) * 16
    cap = 1 << 30
    chunk = min(pairs, max(1, cap // per_pair))
    return chunk * per_pair


_KBOX_REFUSAL = {
    "kconv_klead_unfold": lambda kg, ns, nsr: kdft_kbox_refusal(kg, ns),
    "kfft_klead_unfold": kdft_kbox_wedge_refusal,
    "kconv_chi_unfold": lambda kg, ns, nsr: kdft_kbox_chi_refusal(kg, ns),
    "kconv_chi_unfold_q": lambda kg, ns, nsr: kdft_kbox_chi_refusal(kg, ns),
    "kconv_chi_vertex": lambda kg, ns, nsr: kdft_kbox_chi_refusal(kg, ns),
}


def rocm_kbox_target(mesh: Mesh, kgrid, factory: str, ns: int, nsr: int | None = None) -> str | None:
    """The ROCM k-box target serving ``factory`` on ``mesh``, or ``None`` (XLA route)."""
    kg = tuple(int(v) for v in kgrid)
    probe = factory == "kconv_chi_unfold_q"
    return _rocm_target(mesh, _ROCM_KBOX_TARGETS.get(factory),
                        lambda: _KBOX_REFUSAL[factory](kg, ns, nsr),
                        ("kconv", "kbox", factory, kg, int(ns), int(ns if nsr is None else nsr)),
                        factory, fallback="XLA unfold + kdft, not the k-box stage", probe=probe, stacklevel=3)


def rocm_kbox_wparent_target(mesh: Mesh, kgrid, ns: int, wa: int = 1, wb: int = 1) -> str | None:
    """The ROCM mode-7 fused W-parent target on ``mesh``, or ``None``."""
    kg = tuple(int(v) for v in kgrid)
    return _rocm_target(mesh, KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET,
                        lambda: kdft_kbox_wparent_refusal(kg, ns, wa, wb),
                        ("kconv", "kbox_wparent", kg, int(ns), int(wa), int(wb)),
                        "kconv_klead_unfold_wparent",
                        fallback="XLA / split unfold + kdft, not fused W-parent", probe=True, stacklevel=3)


def has_fused_w_parent(
    mesh: Mesh | None,
    kgrid,
    ns: int,
    *,
    platform: str | None = None,
    backend: str | None = None,
) -> bool:
    """Platform-neutral capability query: True when scalar Mode-7 fused W-parent runs natively.

    When ``platform`` is provided, evaluates analytically with zero JAX/driver/FFI probing.
    Otherwise evaluates live against ``mesh`` (respecting ``backend`` override, ``xla_reference()``,
    and lightweight mock meshes without ``.devices``).
    """
    if platform is not None:
        from lxkit import normalize_platform
        plat = normalize_platform(platform)
        if plat == "CUDA":
            return True
        if plat == "ROCM":
            return kdft_kbox_wparent_refusal(kgrid, ns, 1, 1) == ""
        return False
    if _XLA_REFERENCE:
        return False
    if backend == "mathdx":
        return True
    if mesh is not None and hasattr(mesh, "devices"):
        if backend is None and kconv_backend(mesh, kgrid) == "mathdx":
            return True
        _ensure_kdft_probed(mesh)
        return rocm_kbox_wparent_target(mesh, kgrid, ns, 1, 1) is not None
    # Lightweight mock/analytical meshes without .devices (e.g. SimpleNamespace in planner tests).
    if backend is None:
        try:
            if kconv_backend(mesh, kgrid) == "mathdx":
                return True
        except (AttributeError, IndexError, TypeError):
            pass
    try:
        from distrib_la import mesh_platform
        from lxkit import normalize_platform
        plat = normalize_platform(mesh_platform(mesh))
        if plat == "CUDA" and backend is None:
            return mathdx_refusal(kgrid) == ""
        if plat == "ROCM" and not _KDFT_DOWN:
            return kdft_kbox_wparent_refusal(kgrid, ns, 1, 1) == ""
    except Exception:  # noqa: BLE001
        pass
    return False


def sigma_kconv_stores_rows_in_kernel(
    kgrid,
    ns: int,
    *,
    mesh: Mesh | None = None,
    platform: str | None = None,
    backend: str | None = None,
    fused_w: bool = False,
) -> bool:
    """True when Sigma mode-7 stores parent rows inside the k-conv kernel rather than full-k."""
    from lxkit import normalize_platform
    if platform is not None:
        plat = normalize_platform(platform)
        if plat == "CUDA":
            return True
        if plat == "ROCM":
            return (kdft_kbox_refusal(kgrid, ns) == "") and not bool(fused_w)
        return False
    eff_backend = backend
    if eff_backend is None and mesh is not None:
        try:
            eff_backend = kconv_backend(mesh, kgrid)
        except (AttributeError, IndexError, TypeError):
            eff_backend = None
    if eff_backend == "mathdx":
        return True
    rocm_kbox_ok = False
    if mesh is not None and hasattr(mesh, "devices"):
        rocm_kbox_ok = rocm_kbox_target(mesh, kgrid, "kconv_klead_unfold", ns) is not None
    elif mesh is not None:
        try:
            from distrib_la import mesh_platform
            if normalize_platform(mesh_platform(mesh)) == "ROCM" and not _KDFT_DOWN:
                rocm_kbox_ok = kdft_kbox_refusal(kgrid, ns) == ""
        except Exception:  # noqa: BLE001
            rocm_kbox_ok = False
    return bool(rocm_kbox_ok and not bool(fused_w))


def kconv_plane_supports_in_kernel_qsel(mesh: Mesh, kgrid) -> bool:
    """True iff Mode-6 ``make_fused_conv_kplane`` fuses ``q_sel`` pruning in-kernel (CUDA mathdx only)."""
    return kconv_backend(mesh, kgrid) == "mathdx"


def kconv_plane_supports_equal_windows(mesh: Mesh, kgrid, ns: int = 1) -> bool:
    """True iff Mode-6 ``make_fused_conv_kplane`` natively accepts ``equal_windows=True``
    (CUDA mathdx or ROCm kdft Mode 6 with ``LRX_EQ_WIN=1``)."""
    if kconv_backend(mesh, kgrid) == "mathdx":
        return True
    if _XLA_REFERENCE or _KDFT_DOWN:
        return False
    try:
        if mesh is not None and hasattr(mesh, "devices"):
            return rocm_plane_target(mesh, kgrid, ns, equal_windows=True) is not None
        from distrib_la import mesh_platform
        if str(mesh_platform(mesh)).upper() == "ROCM":
            return kdft_plane_refusal(kgrid, ns, equal_windows=True) == ""
    except (RuntimeError, ValueError, TypeError, AttributeError, ImportError):
        return False
    return False


def kconv_parent_supports_equal_windows(mesh: Mesh, kgrid, ns: int = 1) -> bool:
    """True iff Mode-1 ``make_fused_conv_kparent`` natively accepts ``equal_windows=True``
    (CUDA mathdx or ROCm kdft Mode 1 with ``LRX_EQ_WIN=1``)."""
    if kconv_backend(mesh, kgrid) == "mathdx":
        return True
    if _XLA_REFERENCE or _KDFT_DOWN:
        return False
    try:
        if mesh is not None and hasattr(mesh, "devices"):
            return rocm_parent_target(mesh, kgrid, ns, equal_windows=True) is not None
        from distrib_la import mesh_platform
        if str(mesh_platform(mesh)).upper() == "ROCM":
            return kdft_parent_refusal(kgrid, ns, equal_windows=True) == ""
    except (RuntimeError, ValueError, TypeError, AttributeError, ImportError):
        return False
    return False


def _kdft_outer_bank_rs(kgrid) -> tuple[int, int, int]:
    """``(reg_mode, bank_xor, rs)`` mirroring ``kconv_outer_rocm_ffi.cc::select_reg_mode`` / ``bank_rs``."""
    nx, ny, nz = (int(v) for v in kgrid)
    nk = nx * ny * nz
    reg_mode = 1 if nk <= 8 else 0
    bank_xor = 1 if (reg_mode == 0 and nk == 64) else 0
    if reg_mode == 1:
        rs = nk | 1
    elif bank_xor:
        rs = nk
    else:
        rs = (nx * ny * (nz | 1)) | 1
    return reg_mode, bank_xor, rs


def kdft_outer_tile(
    kgrid,
    lds: int = KDFT_KBOX_LDS,
    *,
    use_mfma: bool = False,
    prefer_half_lds: bool = False,
) -> tuple[int, int]:
    """``(xb, yb)`` of ROCM outer-load / decode tile on ``kgrid`` (exact mirror of ``kconv_outer_rocm_ffi.cc::plan_tile``)."""
    nx, ny, nz = (int(v) for v in kgrid)
    nk = nx * ny * nz
    _, _, rs = _kdft_outer_bank_rs((nx, ny, nz))
    col = 16 * rs
    lines_min = nk // max(nx, ny, nz)
    if use_mfma:
        for xb, yb in ((4, 16), (4, 8), (4, 4)):
            if xb * yb * col <= lds // 2 or xb * yb * col <= lds:
                return xb, yb
        return 0, 0
    if 64 * col <= lds // 2:
        return 8, 8
    if 32 * col <= lds // 2:
        if not prefer_half_lds and 32 * lines_min < KDFT_OUTER_THREADS and 64 * col <= lds:
            return 8, 8
        return 4, 8
    for xb, yb in ((8, 8), (4, 8), (4, 4)):
        if xb * yb * col <= lds:
            return xb, yb
    for budget in (lds // 2, lds):
        for xb, yb in ((2, 4), (1, 8), (1, 4), (1, 2), (1, 1)):
            if xb * yb * col <= budget:
                return xb, yb
    return 0, 0


def kdft_outer_refusal(kgrid, lds: int = KDFT_KBOX_LDS) -> str:
    """Why the ROCM outer load cannot serve ``kgrid`` ("" when it can)."""
    if not _kdft_outer_enabled():
        return ("GATE kdft-kconv-outer-disabled: LORRAX_KDFT_OUTER is explicitly disabled; "
                "unset LORRAX_KDFT_OUTER to restore ROCm native outer convolution")
    kg = tuple(int(v) for v in kgrid)
    if max(kg) > KDFT_OUTER_AXIS_MAX:
        return (f"GATE kdft-axis: got k-grid {kg}; want every axis <= {KDFT_OUTER_AXIS_MAX} "
                "(the outer load's direct-DFT line transform)")
    _, _, rs = _kdft_outer_bank_rs(kg)
    col = 16 * rs
    if kdft_outer_tile(kg, lds)[0] == 0:
        return (f"GATE kdft-kconv-outer-tile: got k-grid {kg}, whose padded column needs "
                f"{col} B; want it in a block's {lds // 1024} KiB of LDS")
    return ""


def kdft_outer_decode_refusal(
    kgrid, n_c: int, lds: int = KDFT_KBOX_LDS, *, mfma: bool = True
) -> str:
    """Why the ROCM outer-decode kernel cannot serve ``(kgrid, n_c)`` ("" when it can).

    Exact mirror of ``kconv_outer_rocm_ffi.cc::build``: enabled by default on ROCm for
    every grid/``n_c`` supported by half-LDS scalar decode (``n_c < 8``), CDNA2+ MFMA
    decode (``kw <= 4`` at 1024 threads on full-LDS ``max_axis <= 6`` or ``kw <= 8`` at
    512 threads, with ``cblk <= 8``), or coalesced ``(k, c, yi)`` scalar decode
    (``ceil(nk * nc * yb / threads) <= 32`` at 512/1024 threads).  Set
    ``LORRAX_KDFT_OUTER=0`` or ``off`` to disable explicitly.
    """
    why = kdft_outer_refusal(kgrid, lds)
    if why:
        return why
    kg = tuple(int(v) for v in kgrid)
    nk = kg[0] * kg[1] * kg[2]
    nc = int(n_c)
    if nc < 1:
        return f"GATE kdft-kconv-outer-decode-tile: got n_c={nc}; want >= 1"
    _, _, rs = _kdft_outer_bank_rs(kg)
    col = 16 * rs
    if nc < 8 and 32 * col <= lds // 2:
        return ""
    if mfma:
        mxb, myb = kdft_outer_tile(kg, lds, use_mfma=True)
        if mxb >= 4 and myb >= 4:
            mb16 = -(-nc // 16)
            bpc = max(1, lds // (mxb * myb * col))
            cand_thr = KDFT_OUTER_THREADS
            tile_max = KDFT_OUTER_MFMA_TILE_MAX
            if bpc == 1 and max(kg) <= 6:
                kw16 = -(-nk // (KDFT_OUTER_THREADS_1024 // 64))
                if kw16 <= KDFT_OUTER_MFMA_TILE_MAX_1024:
                    cand_thr = KDFT_OUTER_THREADS_1024
                    tile_max = KDFT_OUTER_MFMA_TILE_MAX_1024
            nw = cand_thr // 64
            kw = -(-nk // nw)
            if kw <= tile_max:
                cand_mb = min(mb16, max(1, tile_max // kw))
                cand_cblk = -(-mb16 // cand_mb)
                if cand_cblk <= KDFT_OUTER_MAX_CBLOCKS:
                    return ""
    _, yb = kdft_outer_tile(kg, lds, use_mfma=False)
    kcy = nk * nc * yb
    threads = KDFT_OUTER_THREADS
    cand = -(-kcy // threads)
    if cand > KDFT_OUTER_ACC_MAX:
        threads = 2 * KDFT_OUTER_THREADS
        cand = -(-kcy // threads)
    if cand > KDFT_OUTER_ACC_MAX:
        return (f"GATE kdft-kconv-outer-decode-tile: got k-grid {kg} n_c={nc}, {cand} decode accumulators "
                f"per thread at {threads} threads; want <= {KDFT_OUTER_ACC_MAX}")
    return ""


def kdft_plane_no(kgrid, ns: int, lds: int = KDFT_KBOX_LDS, *, equal_windows: bool = False) -> int:
    """Output columns per tile of ROCM mode 6 (2-bank streaming mirror of ``kbox_plane_ffi.cc``)."""
    nx, ny, nz = (int(v) for v in kgrid)
    nk = nx * ny * nz
    rs = 64 if nk == 64 else ((nx * ny * (nz | 1)) | 1)
    nbanks = 1 if (equal_windows and int(ns) == 1) else 2
    per = nbanks * 16 * rs
    for budget in (lds // 2, lds):
        if budget // per >= 1:
            return min(16, budget // per)
    return 0


def kdft_plane_refusal(kgrid, ns: int, lds: int = KDFT_KBOX_LDS, *, equal_windows: bool = False) -> str:
    """Why ROCM mode 6 cannot serve ``kgrid`` at ``ns`` ("" when it can)."""
    kg = tuple(int(v) for v in kgrid)
    if max(kg) > KDFT_PLANE_AXIS_MAX:
        return (f"GATE kdft-axis: got k-grid {kg}; want every axis <= {KDFT_PLANE_AXIS_MAX} "
                "(k-box mode 6's direct-DFT line transform)")
    if int(ns) not in (1, 2, 4):
        return f"GATE kdft-kconv-plane-tile: got ns={ns}; want 1, 2 or 4"
    if kdft_plane_no(kg, ns, lds, equal_windows=equal_windows) == 0:
        nk = kg[0] * kg[1] * kg[2]
        rs = 64 if nk == 64 else ((kg[0] * kg[1] * (kg[2] | 1)) | 1)
        nbanks = 1 if (equal_windows and int(ns) == 1) else 2
        return (f"GATE kdft-kconv-plane-tile: got k-grid {kg} ns={ns}"
                f"{' eq_win=1' if equal_windows else ''}, whose output column needs "
                f"{nbanks * 16 * rs} B; "
                f"want it in a block's {lds // 1024} KiB of LDS")
    return ""


def rocm_plane_target(mesh: Mesh, kgrid, ns: int, *, close_conj: bool = False,
                      equal_windows: bool = False) -> str | None:
    """The ROCM mode-6 target for :func:`make_fused_conv_kplane`, or ``None``."""
    kg = tuple(int(v) for v in kgrid)
    target = KDFT_KCONV_PLANE_CONJ_TARGET if close_conj else KDFT_KCONV_PLANE_TARGET
    name = "kconv_plane_conj" if close_conj else "kconv_plane"
    return _rocm_target(mesh, target, lambda: kdft_plane_refusal(kg, ns, equal_windows=equal_windows),
                        ("kconv", name, kg, int(ns), bool(equal_windows)), name,
                        fallback="XLA (the plane composition), not kdft", stacklevel=3)


def kdft_parent_refusal(kgrid, ns: int, lds: int = KDFT_KBOX_LDS, *, equal_windows: bool = False) -> str:
    """Why ROCM mode 1 cannot serve ``kgrid`` at ``ns`` ("" when it can; retains ``ns^2`` bank)."""
    kg = tuple(int(v) for v in kgrid)
    if max(kg) > KDFT_PLANE_AXIS_MAX:
        return (f"GATE kdft-axis: got k-grid {kg}; want every axis <= {KDFT_PLANE_AXIS_MAX} "
                "(k-box mode 1's direct-DFT line transform)")
    if int(ns) not in (1, 2, 4):
        return f"GATE kdft-kconv-parent-tile: got ns={ns}; want 1, 2 or 4"
    rs = (kg[0] * kg[1] * (kg[2] | 1)) | 1
    n_sides = 1 if equal_windows else 2
    per = n_sides * int(ns) ** 2 * 16 * rs
    if lds // per < 1:
        return (f"GATE kdft-kconv-parent-tile: got k-grid {kg} ns={ns}"
                f"{' eq_win=1' if equal_windows else ''}, whose output column needs "
                f"{per} B; want it in a block's {lds // 1024} KiB of LDS")
    return ""


def rocm_parent_target(mesh: Mesh, kgrid, ns: int, *, close_conj: bool = False,
                       equal_windows: bool = False) -> str | None:
    """The ROCM mode-1 target for :func:`make_fused_conv_kparent`, or ``None``."""
    kg = tuple(int(v) for v in kgrid)
    target = KDFT_KCONV_PARENT_CONJ_TARGET if close_conj else KDFT_KCONV_PARENT_TARGET
    name = "kconv_parent_conj" if close_conj else "kconv_parent"
    return _rocm_target(mesh, target, lambda: kdft_parent_refusal(kg, ns, equal_windows=equal_windows),
                        ("kconv", name, kg, int(ns), bool(equal_windows)),
                        f"{name} (the typed parent load + pair tail)")


KDFT_PLANE_FFT_FACTOR_MAX = 40
KDFT_PLANE_FFT_PB_MAX = 8
# All power-of-2 / composite axes <= 40^2 now use Cooley-Tukey 2-factor splits (e.g. 32 = 8x4)
# on ROCm mode 10, achieving full-wavefront occupancy without VGPR pressure.
KDFT_PLANE_FFT_SLOW_AXES: tuple[int, ...] = ()


def _kdft_plane_fft_lds(nb: int, nc: int, rows: int, pb: int) -> int:
    return 16 * nb * (nc | 1) * pb + nb + 4 * max(1, rows) + 8 * pb + 32


def kdft_plane_fft_pb(nb: int, nc: int, rows: int, lds: int = KDFT_KBOX_LDS) -> int:
    """Planes per block of ROCM mode 10 (mirror of ``plane_gather_ffi.cc``)."""
    nb, nc, rows = int(nb), int(nc), int(rows)
    pb = max([p for p in range(1, KDFT_PLANE_FFT_PB_MAX + 1) if _kdft_plane_fft_lds(nb, nc, rows, p) <= lds // 2],
             default=0)
    return pb or (1 if _kdft_plane_fft_lds(nb, nc, rows, 1) <= lds else 0)


def kdft_plane_fft_refusal(nb: int, nc: int, rows: int, lds: int = KDFT_KBOX_LDS) -> str:
    """Why ROCM mode 10 cannot serve plane ``(nb, nc)`` with ``rows`` occupied rows."""
    nb, nc = int(nb), int(nc)
    if plane_fft_split(nb, allow_noncoprime=True) is None or plane_fft_split(nc, allow_noncoprime=True) is None:
        return (f"GATE kdft-plane-split: got plane ({nb},{nc}); want each axis n = n1*n2 with "
                f"2 <= n1 <= {KDFT_PLANE_FFT_FACTOR_MAX} and 1 <= n2 <= {KDFT_PLANE_FFT_FACTOR_MAX} "
                "(the mixed-radix factor line)")
    if kdft_plane_fft_pb(nb, nc, rows, lds) == 0:
        return (f"GATE kdft-plane-residency: got plane ({nb},{nc}), whose resident plane needs "
                f"{_kdft_plane_fft_lds(nb, nc, rows, 1)} B; want it in a block's {lds // 1024} KiB of LDS")
    return ""


def rocm_plane_fft_target(mesh: Mesh, nb: int, nc: int, rows: int) -> str | None:
    """The ROCM mode-10 target for :func:`make_plane_fft_gather`, or ``None``."""
    def _why():
        r = kdft_plane_fft_refusal(nb, nc, rows)
        slow = [n for n in (int(nb), int(nc)) if n in KDFT_PLANE_FFT_SLOW_AXES]
        return r or (f"GATE kdft-plane-slower: got plane ({nb},{nc}) with axis {slow[0]}, measured slower than "
                     "the XLA route (ffi.fft.KDFT_PLANE_FFT_SLOW_AXES)" if slow else "")
    return _rocm_target(mesh, KDFT_PLANE_FFT_GATHER_TARGET, _why,
                        ("plane_fft", "rocm", int(nb), int(nc)), f"plane_fft_gather plane ({nb},{nc})")


def rocm_outer_target(mesh: Mesh, kgrid, factory: str, n_c: int | None = None) -> str | None:
    """The ROCM outer target serving ``factory`` on ``mesh``, or ``None``."""
    kg = tuple(int(v) for v in kgrid)
    return _rocm_target(
        mesh, _ROCM_OUTER_TARGETS[factory],
        lambda: kdft_outer_decode_refusal(kg, n_c) if n_c is not None else kdft_outer_refusal(kg),
        ("kconv", "outer", factory, kg, n_c), factory,
        fallback="XLA encode + kdft mode 2, not the outer load", stacklevel=3)


def rocm_outer_refusal(mesh: Mesh, kgrid, factory: str, n_c: int | None = None) -> str | None:
    """``None`` off ROCM (or inside :func:`xla_reference`), "" when usable, else refusal reason."""
    from ffi.gate import mesh_ffi_platform
    if _XLA_REFERENCE or mesh_ffi_platform(mesh) != "ROCM":
        return None
    if _KDFT_DOWN:
        return _KDFT_DOWN[0]
    from ffi.common import ffi_loader
    target = _ROCM_OUTER_TARGETS[factory]
    ok, why = ffi_loader.probe_target(target, "ROCM")
    if not ok:
        return f"no {target} handler ({why})"
    return kdft_outer_decode_refusal(kgrid, n_c) if n_c is not None else kdft_outer_refusal(kgrid)


_KBOX_PREBUILT: set = set()


def _kbox_prebuild(mesh: Mesh, mode: int, kg, ns: int, nsr: int, variant: int, live: bool) -> None:
    """Prebuild/load ROCM k-box mode 9/11 image on this process's mesh devices at trace time.

    At ``P > 1`` with an active JAX KV client, coordinates per-node/global leader
    (``eff_rank == 0`` via :func:`_cubin_cache_locality`) so the leader compiles the
    ``.hsaco`` once and signals peers before peers call ``lrx_kbox_rspace_prebuild``
    (eliminating concurrent ``.hsaco.lock`` contention storms).
    """
    import ctypes
    import os
    devs = sorted({int(getattr(d, "local_hardware_id", d.id)) for d in mesh.devices.flat
                   if d.process_index == jax.process_index()})
    kg_t = tuple(int(v) for v in kg)
    arm_env = os.environ.get("LORRAX_KDFT_KBOX_ARM", "")
    key = (int(mode), kg_t, int(ns), int(nsr), int(variant), bool(live), arm_env, tuple(devs))
    if key in _KBOX_PREBUILT:
        return
    from ffi.common import ffi_loader
    fn = getattr(ffi_loader.get_lib("ROCM"), "lrx_kbox_rspace_prebuild", None)
    if fn is None:
        raise RuntimeError("GATE kdft-kbox-build: got a ROCM library without lrx_kbox_rspace_prebuild_rocm; want "
                           "the leg built from this tree (config/frontier/build_ffi_rocm.sh)")
    cdir = cubin_cache_dir()
    cdir_b = cdir.encode()
    n_proc = int(jax.process_count())
    full_world = int(getattr(mesh, "size", 0) or 0) == int(jax.device_count())
    client = _prewarm_kv_client() if (n_proc > 1 and full_world) else None
    prebuild_key = None
    eff_rank = 0
    if client is not None:
        _shared, eff_rank, _eff_world, host_tag = _cubin_cache_locality(cdir)
        scope = _prewarm_scope_digest(
            "kbox_prebuild", int(mode), kg_t, int(ns), int(nsr),
            int(variant), bool(live), arm_env, host_tag,
        )
        prebuild_key = f"lorrax/ffi/kbox_prebuild/{scope}/ready"
        if eff_rank != 0:
            try:
                from ffi.common.broadcast import wait_for_key
                wait_for_key(
                    client, prebuild_key, _agreement_timeout_ms(),
                    what="ROCm kbox prebuild",
                )
            except Exception as exc:  # noqa: BLE001
                import logging
                logging.getLogger(__name__).debug(
                    "[ffi.fft] _kbox_prebuild(%s) KV wait skipped: %s", prebuild_key, exc)
    why = ctypes.create_string_buffer(4096)
    try:
        for dev in devs:
            if fn(dev, int(mode), *kg_t, int(ns), int(nsr), int(variant), int(bool(live)),
                  cdir_b, why, len(why)):
                raise RuntimeError(f"GATE kdft-kbox-build: {why.value.decode(errors='replace')}")
    finally:
        if client is not None and prebuild_key is not None and eff_rank == 0:
            try:
                client.key_value_set_bytes(prebuild_key, b"1")
            except Exception:  # noqa: BLE001
                pass
    _KBOX_PREBUILT.add(key)


_ROCM_KBOX_OPTIONAL_TARGETS = frozenset({
    KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET,
    KDFT_KCONV_CHI_UNFOLD_Q_TARGET,
})


def _require_kdft_targets() -> None:
    for target in (*_ROCM_KLEAD_TARGETS.values(), *_ROCM_KBOX_TARGETS.values()):
        if target in _ROCM_KBOX_OPTIONAL_TARGETS:
            continue
        _require_target(target, "ROCM")


@partial(jax.jit, static_argnums=(1,))
def _probe_kdft_jit(x, cubin_dir: str):
    return jax.ffi.ffi_call(
        KDFT_KFFT_KLEAD_TARGET, jax.ShapeDtypeStruct(x.shape, x.dtype), input_output_aliases={0: 0}
    )(x, nkx=np.int64(2), nky=np.int64(1), nkz=np.int64(1), scale=np.float64(1.0),
      forward=np.int64(1), cubin_dir=cubin_dir)


def _rtc_runtime_version(platform: str, symbol: str) -> str | None:
    """Query ``symbol(int* maj, int* minor)`` from an already-loaded FFI library."""
    try:
        import ctypes
        from ffi.common import ffi_loader
        lib = ffi_loader.loaded_lib(platform)
        fn = getattr(lib, symbol, None) if lib is not None else None
        if fn is not None:
            maj, minor = ctypes.c_int(0), ctypes.c_int(0)
            if fn(ctypes.byref(maj), ctypes.byref(minor)) == 0:
                return f"{maj.value}.{minor.value}"
    except Exception:                                               # noqa: BLE001
        pass
    return None


def _resolved_leg_path(platform: str) -> str:
    """Loaded ``.so`` path for ``platform``, else the first existing candidate path."""
    from ffi.common import ffi_loader
    lib_path = ffi_loader.loaded_lib_path(platform)
    if lib_path:
        return lib_path
    for cand in ffi_loader._candidate_paths(platform):
        if cand.is_file():
            return str(cand)
    return ""


def _kdft_hiprtc_version() -> str:
    """Content identity of the active hipRTC/HIP runtime on ROCm."""
    parts: list[str] = []
    ver = _rtc_runtime_version("ROCM", "hiprtcVersion")
    if ver is not None:
        parts.append(f"hiprtc={ver}")
    try:
        from lxkit import native_provider
        for p, soname in native_provider._mapped_sonames().items():
            if soname.startswith(("libhiprtc.so", "libamdhip64.so")):
                parts.append(f"{soname}={native_provider._sha256(p)[:16]}")
    except Exception:                                               # noqa: BLE001
        pass
    return "|".join(sorted(set(parts)))


def _kdft_ready_stamp_payload(dev) -> dict | None:
    """Content key ``(device_kind, hiprtc_version, liblorrax_ffi_rocm_sha256)`` or None."""
    device_kind = str(getattr(dev, "device_kind", "") or "").strip()
    if not device_kind:
        return None
    lib_sha = _file_sha256_cached(_resolved_leg_path("ROCM"))
    hiprtc_ver = _kdft_hiprtc_version()
    if not lib_sha or not hiprtc_ver:
        return None
    return {
        "schema": 1,
        "kind": "rocm_kdft",
        "device_kind": device_kind,
        "hiprtc_version": hiprtc_ver,
        "liblorrax_ffi_rocm_sha256": lib_sha,
    }


def has_valid_kdft_ready_stamp(mesh: Mesh) -> bool:
    """Return True iff the content-keyed ROCM kdft readiness stamp is already valid on disk."""
    try:
        dev = _local_mesh_dev(mesh)
        cubin_dir = cubin_cache_dir()
        stamp_payload = _kdft_ready_stamp_payload(dev)
        return _has_valid_kconv_ready_stamp(cubin_dir, stamp_payload)
    except Exception:  # noqa: BLE001
        return False


def _probe_kdft(mesh: Mesh) -> None:
    dev = _local_mesh_dev(mesh)
    cubin_dir = cubin_cache_dir()
    stamp_payload = _kdft_ready_stamp_payload(dev)
    local_valid = _has_valid_kconv_ready_stamp(cubin_dir, stamp_payload)
    n_proc = int(jax.process_count())
    _shared, eff_rank, _eff_world, host_tag = _cubin_cache_locality(cubin_dir)
    if n_proc > 1:
        from ffi.common.broadcast import reduce_bytes_to_all
        _KDFT_PROBE_SEQ[0] += 1
        agreed = reduce_bytes_to_all(
            np.asarray([int(not local_valid)], dtype=np.uint8),
            key=f"lorrax/kconv/kdft_need_probe/v1/{_KDFT_PROBE_SEQ[0]}",
            reduce=lambda rows: np.asarray(
                [int(any(int(r[0]) for r in rows))], dtype=np.uint8),
        )
        need_probe = bool(int(agreed[0]))
    else:
        need_probe = not local_valid
    if not need_probe:
        return
    try:
        client = _prewarm_kv_client() if n_proc > 1 else None
        with jax.default_device(dev):
            if client is not None and hasattr(_probe_kdft_jit, "lower"):
                # Lockstep lower+compile across all ranks keeps XLA compile-agreement
                # identical; eff_rank == 0 executes first so only one rank per cache
                # compiles the .hsaco while peers wait on KV (0 .hsaco.lock spin).
                hsaco_key = f"lorrax/kconv/kdft_probe_hsaco/v1/{_KDFT_PROBE_SEQ[0]}{host_tag}/ready"
                if eff_rank == 0:
                    try:
                        x_in = jnp.asarray([[1.0], [0.0]], jnp.complex128)
                        compiled = _probe_kdft_jit.lower(x_in, cubin_dir).compile()
                        y = np.asarray(compiled(x_in))
                    finally:
                        try:
                            client.key_value_set_bytes(hsaco_key, b"1")
                        except Exception:  # noqa: BLE001
                            pass
                else:
                    x_in = jnp.asarray([[1.0], [0.0]], jnp.complex128)
                    compiled = _probe_kdft_jit.lower(x_in, cubin_dir).compile()
                    try:
                        from ffi.common.broadcast import wait_for_key
                        wait_for_key(
                            client, hsaco_key, _agreement_timeout_ms(),
                            what="kdft probe hsaco",
                        )
                    except Exception:  # noqa: BLE001
                        pass
                    y = np.asarray(compiled(x_in))
            else:
                x_in = jnp.asarray([[1.0], [0.0]], jnp.complex128)
                y = np.asarray(_probe_kdft_jit(x_in, cubin_dir))
        err = "" if np.allclose(y.ravel(), [1.0, 1.0]) else f"wrong result: FFT [1, 0] -> {y.ravel().tolist()}"
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    if err:
        raise RuntimeError(f"GATE kdft-probe: got a kdft probe failure on {dev.device_kind}; want the "
                           f"hipRTC-built k-leading transform to compile and run; cause: {err}")
    if n_proc <= 1 or eff_rank == 0:
        _write_kconv_ready_stamp(cubin_dir, stamp_payload)


def _ensure_kdft_probed(mesh: Mesh) -> None:
    """Run deferred cold-cache ROCM kdft probe once on the first full-world ROCM kconv plan build."""
    if not _KDFT_PROBE_DEFERRED[0] or mesh is None:
        return
    try:
        from ffi.gate import mesh_ffi_platform
        if _XLA_REFERENCE or mesh_ffi_platform(mesh) != "ROCM":
            return
        mesh_size = getattr(mesh, "size", None)
        if mesh_size is None or int(mesh_size) != int(jax.device_count()):
            return
    except Exception:  # noqa: BLE001
        return
    with _KDFT_PROBE_LOCK:
        if not _KDFT_PROBE_DEFERRED[0]:
            return
        _KDFT_PROBE_DEFERRED[0] = False
        _demote_if_any_failed(
            _probe_kdft, mesh, _KDFT_DOWN, "kdft",
            "a peer process failed the kdft probe",
            "the ROCm k-leading pair runs on the XLA backend.")


def _demote_if_any_failed(probe_fn, mesh: Mesh, down_slot: list,
                           label: str, peer_msg: str, banner: str) -> bool:
    try:
        probe_fn(mesh)
        why = ""
    except RuntimeError as e:
        why = str(e)
    from ffi.common.broadcast import reduce_bytes_to_all
    _KCONV_DEMOTE_SEQ[0] += 1
    verdict = reduce_bytes_to_all(
        np.asarray([int(bool(why))], dtype=np.uint8),
        key=f"lorrax/kconv/probe_verdict/{label}/v1/{_KCONV_DEMOTE_SEQ[0]}",
        reduce=lambda rows: np.asarray([int(any(int(r[0]) for r in rows))], dtype=np.uint8),
    )
    if not int(verdict[0]):
        return False
    down_slot[:] = [why or peer_msg]
    from common.jax_compile_cache import record_demotion
    record_demotion("kconv", f"{label} -> XLA: {down_slot[0]}")
    if jax.process_index() == 0:
        print(f"*** [kconv] DEMOTED: {banner} Cause: {down_slot[0]} ***",
              file=sys.stderr, flush=True)
    return True


def _ensure_mathdx_probed(mesh: Mesh) -> None:
    """Run deferred cold-cache mathdx probe once on the first full-world mathdx kconv plan build."""
    if not _MATHDX_PROBE_DEFERRED[0] or mesh is None:
        return
    try:
        if kconv_backend(mesh) != "mathdx":
            return
        mesh_size = getattr(mesh, "size", None)
        if mesh_size is None or int(mesh_size) != int(jax.device_count()):
            return
    except Exception:  # noqa: BLE001
        return
    with _MATHDX_PROBE_LOCK:
        if not _MATHDX_PROBE_DEFERRED[0]:
            return
        _MATHDX_PROBE_DEFERRED[0] = False
        _demote_if_any_failed(
            _probe_kconv_compile, mesh, _MATHDX_DOWN, "nvidia-mathdx",
            "a peer process failed the mathdx probe compile",
            "every k-convolution (Sigma, zeta fit, ladder W) runs on the XLA backend, "
            "a full-k copy per call (docs/architecture/kconv.md#why-fused). ")


def require_kconv(mesh: Mesh, *, announce: bool = True, defer_probe: bool = False) -> str:
    """Startup check of the router's backend on this mesh; returns it or refuses."""
    from ffi.gate import announce_once, mesh_ffi_platform
    precondition = _KCONV_DEVICE_PRECONDITION.get(mesh_ffi_platform(mesh))
    if precondition is not None:
        precondition()
    backend = kconv_backend(mesh)
    if backend == "mathdx":
        root = mathdx_root()
        for target in KCONV_TARGETS:
            _require_target(target, "CUDA")
        if defer_probe:
            if int(jax.process_count()) <= 1:
                _MATHDX_PROBE_DEFERRED[0] = not has_valid_kconv_ready_stamp(mesh)
            else:
                need = 0
                if int(jax.process_index()) == 0:
                    need = int(not has_valid_kconv_ready_stamp(mesh))
                from ffi.common.broadcast import broadcast_bytes
                _MATHDX_DEFER_SEQ[0] += 1
                agreed = broadcast_bytes(
                    np.asarray([need], dtype=np.uint8),
                    key=f"lorrax/kconv/mathdx_defer/v1/{_MATHDX_DEFER_SEQ[0]}",
                )
                _MATHDX_PROBE_DEFERRED[0] = bool(int(agreed[0]))
        else:
            _MATHDX_PROBE_DEFERRED[0] = False
            if _demote_if_any_failed(
                    _probe_kconv_compile, mesh, _MATHDX_DOWN, "nvidia-mathdx",
                    "a peer process failed the mathdx probe compile",
                    "every k-convolution (Sigma, zeta fit, ladder W) runs on the XLA backend, "
                    "a full-k copy per call (docs/architecture/kconv.md#why-fused). "):
                return kconv_backend(mesh)
        if announce and int(jax.process_index()) == 0:
            announce_once(("kconv", "backend", backend),
                          f"[kconv] k-convolution router: CUDA -> nvidia-mathdx ({root}); "
                          f"cubin cache {_cubin_cache_summary()}",
                          scope="rank0", emit=True)
    elif backend == "plan":
        for target in (FLAT_K_TARGET, GW_CONV_TARGET):
            _require_target(target, "cpu")
        _probe_host_engines(mesh)
        if announce:
            announce_once(("kconv", "backend", backend),
                          "[kconv] k-convolution router: cpu -> FFTW3-ABI host plan route",
                          scope="rank0", emit=True)
    elif mesh_ffi_platform(mesh) == "ROCM" and not _XLA_REFERENCE:
        if defer_probe:
            local_valid = has_valid_kdft_ready_stamp(mesh)
            if int(jax.process_count()) <= 1:
                _KDFT_PROBE_DEFERRED[0] = not local_valid
            else:
                from ffi.common.broadcast import reduce_bytes_to_all
                _KDFT_DEFER_SEQ[0] += 1
                agreed = reduce_bytes_to_all(
                    np.asarray([int(not local_valid)], dtype=np.uint8),
                    key=f"lorrax/kconv/kdft_defer/v1/{_KDFT_DEFER_SEQ[0]}",
                    reduce=lambda rows: np.asarray(
                        [int(any(int(r[0]) for r in rows))], dtype=np.uint8),
                )
                _KDFT_PROBE_DEFERRED[0] = bool(int(agreed[0]))
        else:
            _KDFT_PROBE_DEFERRED[0] = False
            _demote_if_any_failed(
                _probe_kdft, mesh, _KDFT_DOWN, "kdft",
                "a peer process failed the kdft probe",
                "the ROCm k-leading pair runs on the XLA backend.")
        if announce and int(jax.process_index()) == 0:
            announce_once(("kconv", "backend", backend),
                          "[kconv] k-convolution router: ROCM -> XLA (jnp.fft k-axis transforms); "
                          + ("k-leading pair also XLA (kdft demoted)" if _KDFT_DOWN else
                             f"k-leading pair -> kdft (hipRTC; cache {_cubin_cache_summary()})"),
                          scope="rank0", emit=True)
    else:
        if announce:
            announce_once(("kconv", "backend", backend),
                          f"[kconv] k-convolution router: {mesh_ffi_platform(mesh)} -> XLA "
                          f"(jnp.fft k-axis transforms)", scope="rank0", emit=True)
    return backend


def _require_sm80() -> None:
    """Refuse a CUDA device below compute capability 8.0 (required for cp.async)."""
    for dev in jax.local_devices():
        cc = str(getattr(dev, "compute_capability", "") or "")
        try:
            old = tuple(int(v) for v in cc.split(".")[:2]) < (8, 0)
        except ValueError:
            continue
        if old:
            raise RuntimeError(
                f"GATE cuda-sm80: got {dev.device_kind} (compute capability {cc}); want "
                "compute capability 8.0 or newer; why: liblorrax_ffi.so is built for "
                "compute_80 and the mathdx kernels use cp.async; fix: run on an A100 or "
                "newer GPU, or on CPU.")


_KCONV_DEVICE_PRECONDITION = {"CUDA": _require_sm80, "ROCM": _require_kdft_targets}


@jax.jit
def _probe_host_fft_jit(x):
    return _host_flat_k(x, (2, 1, 1), "fftn")


@jax.jit
def _probe_host_gemm_jit(a, b):
    from ffi.gemm import gemm_batch
    return gemm_batch(a, b)


def _probe_host_engines(mesh: Mesh) -> None:
    """Probe the host FFTW3-ABI FFT and (when enabled) CBLAS GEMM engines at startup."""
    from ffi.gemm import gemm_ffi_enabled
    with jax.default_device(_local_mesh_dev(mesh)):
        try:
            fft = np.asarray(_probe_host_fft_jit(jnp.asarray([1.0, 0.0], jnp.complex128)))
            gemm = (np.asarray(_probe_host_gemm_jit(jnp.full((1, 1, 1), 2.0), jnp.full((1, 1, 1), 3.0)))
                    if gemm_ffi_enabled() else np.full((1, 1, 1), 6.0))
            err = "" if (np.allclose(fft, [1.0, 1.0]) and np.allclose(gemm, 6.0)) else (
                f"wrong results: FFT [1, 0] -> {fft.tolist()}, GEMM 2*3 -> {gemm.ravel().tolist()}")
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
    if err:
        raise RuntimeError(
            f"GATE plan-engine: got a host FFT/GEMM engine that does not run ({err}); want "
            "the FFTW3-ABI FFT and the batched CBLAS GEMM of liblorrax_ffi_host.so to load "
            "and compute; fix: put the engine libraries the host library was linked against "
            "on LD_LIBRARY_PATH (docs/architecture/ffi_layout.md#3c-which-fft-engine-the-host-library-binds).")


@partial(jax.jit, static_argnums=(0, 1))
def _probe_kconv_jit_legacy(root: str, cubin_dir: str):
    x = jnp.zeros((2, 1), jnp.complex128)
    return jax.ffi.ffi_call(
        KFFT_KLEAD_TARGET, jax.ShapeDtypeStruct(x.shape, x.dtype), input_output_aliases={0: 0}
    )(x, nkx=np.int64(2), nky=np.int64(1), nkz=np.int64(1), scale=np.float64(1.0),
      forward=np.int64(1), mathdx_root=root, cubin_dir=cubin_dir)


def _probe_kconv_jit(root: str, cubin_dir: str):
    """Fast (~25 ms) toolchain probe via ctypes; falls back to legacy XLA probe on older .so."""
    import ctypes
    from ffi.common import ffi_loader
    lib = ffi_loader.get_lib("CUDA")
    fn = getattr(lib, "lrx_kconv_probe_toolchain", None)
    if fn is None:
        if int(jax.process_count()) > 1:
            raise RuntimeError(
                "liblorrax_ffi.so lacks lrx_kconv_probe_toolchain; refusing "
                "rank-0-only legacy XLA-JIT probe at P > 1 to prevent "
                "cross-rank compile-agreement deadlock. Rebuild "
                "liblorrax_ffi.so with config/perlmutter/build_ffi_cuda.sh."
            )
        stage_nvrtc_headers()
        return _probe_kconv_jit_legacy(root, cubin_dir)
    dev_obj = jax.config.jax_default_device or jax.local_devices()[0]
    dev_id = int(getattr(dev_obj, "local_hardware_id", 0) or 0)
    err_buf = ctypes.create_string_buffer(2048)
    rc = fn(dev_id, root.encode(), err_buf, ctypes.sizeof(err_buf))
    if rc != 0:
        raise RuntimeError(err_buf.value.decode("utf-8", errors="replace") or f"probe failed (rc={rc})")
    return None


_DIST_INFO_INDEX: dict[tuple[str, ...], dict[str, str]] = {}
_PKG_VERSION_CACHE: dict[tuple[str, tuple[str, ...]], str | None] = {}


def _canonical_dist_name(name: str) -> str:
    return "-".join(p for p in name.lower().replace("_", "-").replace(".", "-").split("-") if p)


def _scan_dist_info_paths(paths: tuple[str, ...]) -> dict[str, str]:
    """Single-pass ``os.scandir`` index ``canonical_name -> dist-info dir`` over ``sys.path``.

    Avoids repeated CFS ``site-packages`` directory listings on missing
    ``importlib.metadata.version(...)`` lookups and avoids importing
    ``importlib.metadata`` altogether in the un-monkeypatched case.
    """
    cached = _DIST_INFO_INDEX.get(paths)
    if cached is not None:
        return cached
    import os
    index: dict[str, str] = {}
    for base in paths:
        if not base:
            continue
        try:
            with os.scandir(base) as it:
                for entry in it:
                    ename = entry.name
                    if not ename.endswith(".dist-info"):
                        continue
                    dist_part, sep, _ = ename[:-10].rpartition("-")
                    if not sep or not dist_part:
                        continue
                    key = _canonical_dist_name(dist_part)
                    if key not in index:
                        index[key] = entry.path
        except OSError:
            continue
    if len(_DIST_INFO_INDEX) >= 4:
        _DIST_INFO_INDEX.clear()
    _DIST_INFO_INDEX[paths] = index
    return index


def _read_dist_info_version(dist_info_dir: str) -> str | None:
    import os
    meta_path = os.path.join(dist_info_dir, "METADATA")
    try:
        with open(meta_path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("Version:"):
                    return line.partition(":")[2].strip() or None
                if not line.strip():
                    break
    except OSError:
        pass
    base = os.path.basename(dist_info_dir)
    if base.endswith(".dist-info"):
        _, sep, ver = base[:-10].rpartition("-")
        if sep and ver:
            return ver
    return None


def _pkg_version_cached(name: str) -> str | None:
    """Memoized wheel version lookup without repeated CFS ``importlib.metadata`` miss storms."""
    import sys
    # Honour explicit test monkeypatches on importlib.metadata.version transparently
    # without caching by raw id(ver_fn) (zero CFS overhead on test stubs).
    md = sys.modules.get("importlib.metadata")
    if md is not None:
        ver_fn = getattr(md, "version", None)
        if ver_fn is not None and (
            getattr(ver_fn, "__module__", "") != "importlib.metadata"
            or getattr(ver_fn, "__qualname__", "") != "version"
        ):
            try:
                return ver_fn(name)
            except Exception:                                     # noqa: BLE001
                return None

    paths = tuple(sys.path)
    key = (name, paths)
    if key in _PKG_VERSION_CACHE:
        return _PKG_VERSION_CACHE[key]
    index = _scan_dist_info_paths(paths)
    dist_dir = index.get(_canonical_dist_name(name))
    ver = _read_dist_info_version(dist_dir) if dist_dir is not None else None
    if len(_PKG_VERSION_CACHE) >= 32:
        _PKG_VERSION_CACHE.clear()
    _PKG_VERSION_CACHE[key] = ver
    return ver


def _file_sha256_cached(path: str) -> str:
    """SHA-256 hex digest of ``path``, sharing ``lxkit.native_provider``'s verified cache."""
    if not path:
        return ""
    try:
        from lxkit import native_provider
        return native_provider._sha256(Path(path))
    except OSError:
        return ""


def _kconv_nvrtc_version() -> str:
    """Content identity of the active NVRTC toolchain (wheel version + runtime major.minor)."""
    parts = []
    try:
        for pkg in ("nvidia-cuda-nvrtc", "nvidia-cuda-nvrtc-cu13", "nvidia-cuda-nvrtc-cu12"):
            ver = _pkg_version_cached(pkg)
            if ver is not None:
                parts.append(f"{pkg}={ver}")
    except Exception:                                               # noqa: BLE001
        pass
    rt_ver = _rtc_runtime_version("CUDA", "nvrtcVersion")
    if rt_ver is not None:
        parts.append(f"runtime={rt_ver}")
    return "|".join(parts)


def _kconv_ready_stamp_payload(dev) -> dict | None:
    """Content key ``(sm_arch, mathdx_version, nvrtc_version, liblorrax_ffi_sha256)`` or None.

    Returns ``None`` if any mandatory identity component cannot be determined,
    so the probe runs fail-safe whenever the toolchain identity is incomplete.
    """
    import os

    sm_arch = str(getattr(dev, "compute_capability", "") or "").strip()
    if not sm_arch:
        return None
    lib_sha = _file_sha256_cached(_resolved_leg_path("CUDA"))
    if not lib_sha:
        return None
    wheel = _pkg_version_cached("nvidia-mathdx") or ""
    hdr_sha = ""
    try:
        hdr = os.path.join(mathdx_root(), "include", "cufftdx", "cufftdx_version.hpp")
        hdr_sha = _file_sha256_cached(hdr)[:16]
    except Exception:                                               # noqa: BLE001
        pass
    mathdx_ver = f"{wheel}|{hdr_sha}" if (wheel or hdr_sha) else ""
    nvrtc_ver = _kconv_nvrtc_version()
    if not mathdx_ver or not nvrtc_ver:
        return None
    return {
        "schema": 1,
        "sm_arch": sm_arch,
        "mathdx_version": mathdx_ver,
        "nvrtc_version": nvrtc_ver,
        "liblorrax_ffi_sha256": lib_sha,
    }


def _kconv_ready_stamp_path(cubin_dir: str, payload: dict) -> str:
    import hashlib
    import json
    import os
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    return os.path.join(cubin_dir, f".kconv_probe_ready_{digest}.json")


def _has_valid_kconv_ready_stamp(cubin_dir: str, payload: dict | None) -> bool:
    import json
    if not cubin_dir or payload is None:
        return False
    path = _kconv_ready_stamp_path(cubin_dir, payload)
    try:
        with open(path, encoding="utf-8") as fh:
            stored = json.load(fh)
        return isinstance(stored, dict) and stored == payload
    except (OSError, ValueError):
        return False


def _write_kconv_ready_stamp(cubin_dir: str, payload: dict | None) -> None:
    import json
    import os
    import uuid
    if not cubin_dir or payload is None:
        return
    path = _kconv_ready_stamp_path(cubin_dir, payload)
    tmp = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        os.makedirs(cubin_dir, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, sort_keys=True)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def wait_nvrtc_headers_cufftdx(staged: str, *, timeout_s: float = 15.0) -> bool:
    """Wait on the cold-cache path for Phase-1 cuFFTDx headers in ``staged`` (bounded by ``timeout_s``)."""
    import os
    import time

    if not staged:
        return False
    done_cufftdx = os.path.join(staged, ".complete_cufftdx")
    done_all = os.path.join(staged, ".complete")
    if os.path.exists(done_all) or os.path.exists(done_cufftdx):
        return True
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while not (os.path.exists(done_all) or os.path.exists(done_cufftdx)):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True


def has_valid_kconv_ready_stamp(mesh: Mesh) -> bool:
    """Return True iff the content-keyed mathdx readiness stamp is already valid on disk."""
    try:
        dev = _local_mesh_dev(mesh)
        cubin_dir = cubin_cache_dir()
        stamp_payload = _kconv_ready_stamp_payload(dev)
        return _has_valid_kconv_ready_stamp(cubin_dir, stamp_payload)
    except Exception:  # noqa: BLE001
        return False


def _probe_kconv_compile(mesh: Mesh) -> None:
    """Compile/run one 2x1x1 mathdx probe at startup on rank 0 only, skipped on valid readiness stamp.

    On a cold cache (stamp miss) at ``P > 1``, only process rank 0 runs
    ``probe_toolchain()`` and writes ``.kconv_probe_ready_*.json`` atomically;
    peer ranks skip concurrent NVRTC compiles over CFS/DVS and receive the
    pass/fail verdict from rank 0 through ``_demote_if_any_failed``'s
    control-store collective.
    """
    if int(jax.process_count()) > 1:
        from ffi.common import ffi_loader
        loaded = ffi_loader.loaded_lib("CUDA")
        if loaded is not None and getattr(loaded, "lrx_kconv_probe_toolchain", None) is None:
            raise RuntimeError(
                "GATE mathdx-probe: legacy liblorrax_ffi.so lacks "
                "lrx_kconv_probe_toolchain; refusing rank-0-only legacy "
                "XLA-JIT probe at P > 1 to prevent cross-rank compile-agreement "
                "deadlock. Rebuild liblorrax_ffi.so with "
                "config/perlmutter/build_ffi_cuda.sh."
            )
        if int(jax.process_index()) != 0:
            return
    dev = _local_mesh_dev(mesh)
    cubin_dir = cubin_cache_dir()
    stamp_payload = _kconv_ready_stamp_payload(dev)
    if _has_valid_kconv_ready_stamp(cubin_dir, stamp_payload):
        return
    try:
        with jax.default_device(dev):
            res = _probe_kconv_jit(mathdx_root(), cubin_dir)
            if res is not None:
                jax.block_until_ready(res)
    except Exception as e:  # noqa: BLE001
        wheel = _pkg_version_cached("nvidia-mathdx") or "?"
        cc = getattr(dev, "compute_capability", "?")
        raise RuntimeError(
            f"GATE mathdx-probe: got a probe compile failure on {dev.device_kind} (compute "
            f"capability {cc}) with nvidia-mathdx {wheel}; want every mathdx kernel to compile "
            "for this device; why: cuFFTDx defines a fixed list of SM targets and the kernels "
            "are built by NVRTC for the device's own; fix: a nvidia-mathdx wheel that supports "
            f"this architecture. Cause: {e}") from e
    _write_kconv_ready_stamp(cubin_dir, stamp_payload)


def _cubin_cache_summary() -> str:
    """``<dir>: N images, X MB`` for the startup line (one flat directory, no walk)."""
    import os
    d = cubin_cache_dir()
    try:
        sizes = [e.stat().st_size for e in os.scandir(d)
                 if e.is_file() and e.name.endswith(RTC_IMAGE_EXTS)]
    except FileNotFoundError:
        sizes = []
    linked = seed_cubin_cache(str(CUBIN_STORE), d)
    return (f"{d}: {len(sizes)} images, {sum(sizes) / 1e6:.1f} MB"
            + (f" ({linked} linked from the store {CUBIN_STORE})" if CUBIN_STORE.is_dir() else ""))


def _require_target(target: str, platform: str) -> None:
    from ffi.common import ffi_loader
    from lxkit import LEGS
    ok, why = ffi_loader.probe_target(target, platform)
    if not ok:
        leg = LEGS.get(platform)
        so_name = leg.so_name if leg is not None else "liblorrax_ffi"
        build_script = getattr(leg, "build_script", "") if leg is not None else ""
        build_hint = build_script or ffi_loader._BUILD_HINTS.get(
            platform,
            "config/frontier/build_ffi_rocm.sh" if platform == "ROCM"
            else ("config/frontier/build_ffi_host.sh" if platform == "cpu"
                  else "config/perlmutter/build_ffi_cuda.sh"),
        )
        raise RuntimeError(
            f"GATE kconv-target: got a {so_name} without {target} on "
            f"{platform} ({why}); want the handler this router selects; fix: "
            f"rebuild the native library ({build_hint}) from this tree.")


def _check_kgrid(kgrid, backend: str) -> tuple[int, int, int]:
    """Validate three positive k axes (and <= ``KCONV_AXIS_MAX`` on ``mathdx``)."""
    kg = tuple(int(v) for v in kgrid)
    if len(kg) != 3 or min(kg) < 1:
        raise RuntimeError(
            f"GATE kconv-kgrid: got k-grid {kg}; want three positive axes; fix: "
            "pass the (nkx, nky, nkz) of the run's k-grid.")
    if backend == "mathdx" and max(kg) > KCONV_AXIS_MAX:
        raise RuntimeError(
            f"GATE mathdx-kconv-axis: got k-grid {kg}; want every axis in "
            f"[1,{KCONV_AXIS_MAX}]; why: the fp64 cuFFTDx thread-FFT limit; fix: "
            "a smaller k-grid.")
    return kg


_PREWARM_COORD_LOCK = threading.Lock()
_PREWARM_PENDING: dict[str, tuple[tuple[int, ...], int]] = {}
_PREWARM_DONE: set[str] = set()
_PREWARM_KGRIDS: set[tuple[int, int, int]] = set()
_PREWARM_PLANES: set[tuple[int, int]] = set()


def _prewarm_scope_active(
    kgrid: tuple[int, ...] | None = None,
    *,
    plane: tuple[int, int] | None = None,
) -> bool:
    """True at P > 1 once a partitioned prewarm scope covers ``kgrid`` or ``plane``.

    Scoped per-``kgrid`` / per-``plane`` so a later distinct grid in the same
    process (e.g. BSE fine-grid or multi-grid tests) still gets factory prewarm.
    """
    if int(jax.process_count()) <= 1:
        return False
    with _PREWARM_COORD_LOCK:
        if kgrid is not None:
            return tuple(int(v) for v in kgrid) in _PREWARM_KGRIDS
        if plane is not None:
            return (int(plane[0]), int(plane[1])) in _PREWARM_PLANES
        return bool(_PREWARM_PENDING or _PREWARM_DONE)


def _cubin_cache_locality(cache: str) -> tuple[bool, int, int, str]:
    """Return ``(is_shared, eff_rank, eff_world, scope_suffix)`` for ``cache``.

    - On shared filesystems (Lustre/GPFS/NFS/etc.) or single-node runs, returns
      ``(True, global_rank, process_count, "")`` so one global leader seeds and
      global ranks ``0..min(P, K)-1`` partition prewarm targets.
    - On multi-node runs where ``cache`` resides on a node-local filesystem
      (e.g. ``/tmp`` ``tmpfs``), scopes seeding and prewarm partitioning per
      node using ``(local_rank, local_size, "|<hostname>")`` so every node
      populates its own node-local cache without stalling on remote nodes.
    """
    import os
    import socket

    n_proc = max(1, int(jax.process_count()))
    g_rank = int(jax.process_index())
    if n_proc <= 1:
        return True, 0, 1, ""
    is_shared = True
    try:
        from file_io._rank_local_scratch import _SHARED_FS_TYPES, fstype_of_path
        ft = fstype_of_path(cache)
        if ft:
            is_shared = ft in _SHARED_FS_TYPES
        elif _is_node_local_path(cache):
            is_shared = False
    except Exception:  # noqa: BLE001
        is_shared = not _is_node_local_path(cache)
    if is_shared:
        return True, g_rank, n_proc, ""

    local_rank: int | None = None
    for var in ("SLURM_LOCALID", "PMI_LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", "MV2_COMM_WORLD_LOCAL_RANK"):
        raw = os.environ.get(var, "").strip()
        if raw:
            try:
                local_rank = int(raw)
                break
            except ValueError:
                pass
    local_size: int | None = None
    for var in ("SLURM_NTASKS_PER_NODE", "PMI_LOCAL_SIZE", "OMPI_COMM_WORLD_LOCAL_SIZE", "MV2_COMM_WORLD_LOCAL_SIZE"):
        raw = os.environ.get(var, "").strip()
        if raw:
            try:
                val = int(raw.split("(")[0].split(",")[0])
                if val >= 1:
                    local_size = val
                    break
            except ValueError:
                pass
    if local_size is None:
        raw_tasks = os.environ.get("SLURM_TASKS_PER_NODE", "").strip()
        if raw_tasks:
            try:
                val = int(raw_tasks.split("(")[0].split(",")[0])
                if val >= 1:
                    local_size = val
            except ValueError:
                pass
    nnodes = 1
    raw_nn = os.environ.get("SLURM_NNODES", os.environ.get("SLURM_JOB_NUM_NODES", "")).strip()
    if raw_nn:
        try:
            nnodes = max(1, int(raw_nn))
        except ValueError:
            nnodes = 1
    if local_rank is not None and (
        (local_size is not None and local_size < n_proc) or nnodes > 1
    ):
        eff_world = max(1, min(n_proc, local_size if local_size is not None else max(1, n_proc // nnodes)))
        eff_rank = max(0, min(eff_world - 1, local_rank))
        return False, eff_rank, eff_world, f"|{socket.gethostname()}"
    return True, g_rank, n_proc, ""


def _prewarm_kv_client():
    """Return the live JAX distributed KV client when ``process_count() > 1``, else ``None``."""
    try:
        if int(jax.process_count()) <= 1:
            return None
        from jax._src.distributed import global_state
        return getattr(global_state, "client", None)
    except Exception:  # noqa: BLE001
        return None


_ROCM_PREWARM_THREADS_LOCK = threading.Lock()
_ROCM_PREWARM_THREADS: list[threading.Thread] = []


def _drain_rocm_prewarm_threads(only: threading.Thread | None = None) -> None:
    """Join active Python background ROCM k-box prewarm threads (best-effort, non-fatal)."""
    if only is not None:
        try:
            only.join()
        except Exception:  # noqa: BLE001
            pass
        with _ROCM_PREWARM_THREADS_LOCK:
            if only in _ROCM_PREWARM_THREADS:
                _ROCM_PREWARM_THREADS.remove(only)
        return
    with _ROCM_PREWARM_THREADS_LOCK:
        threads = list(_ROCM_PREWARM_THREADS)
        _ROCM_PREWARM_THREADS.clear()
    for th in threads:
        try:
            th.join()
        except Exception:  # noqa: BLE001
            pass


def _drain_rtc_prewarm(platform: str | None = None, *, _ffi_loader=None) -> None:
    """Drain this process's local C++ RTC prewarm pool (CUDA or ROCM; best-effort, non-fatal)."""
    if platform in (None, "ROCM"):
        _drain_rocm_prewarm_threads()
    try:
        if _ffi_loader is None:
            from ffi.common import ffi_loader as _ffi_loader
        if platform is None:
            for cand in ("CUDA", "ROCM"):
                if _ffi_loader.loaded_lib(cand) is not None:
                    platform = cand
                    break
            else:
                platform = "CUDA"
        lib = _ffi_loader.loaded_lib(platform)
        if lib is None:
            lib = _ffi_loader.get_lib(platform)
        for sym in ("lrx_kconv_prewarm_drain", "lrx_rtc_prewarm_drain"):
            fn = getattr(lib, sym, None)
            if fn is not None:
                fn()
                break
    except Exception:  # noqa: BLE001
        pass


def _prewarm_scope_digest(*parts) -> str:
    import hashlib
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()[:24]


def _register_prewarm_coordination(
    scope_key: str,
    leader_ranks: tuple[int, ...],
    *,
    drain_fn=None,
    my_rank: int | None = None,
    platform: str | None = None,
) -> str | None:
    """Register a P > 1 cold-cache KV-store coordination token for prewarm leaders.

    Zero-overhead no-op at ``P == 1`` or when no distributed KV client is active.
    Leader ranks drain their local RTC ``PrewarmPool`` asynchronously on a daemon
    thread and signal completion in the JAX coordination KV store; follower ranks
    later wait on that key via :func:`wait_prewarm_ready` (0 Lustre MDS RPCs while
    leaders compile) and hit ``disk_load`` on try #1.
    """
    if int(jax.process_count()) <= 1 or not leader_ranks:
        return None
    client = _prewarm_kv_client()
    if client is None:
        return None
    leaders = tuple(sorted({int(r) for r in leader_ranks}))
    rank = int(jax.process_index()) if my_rank is None else int(my_rank)
    kv_key = f"lorrax/ffi/prewarm/{scope_key}"
    with _PREWARM_COORD_LOCK:
        if kv_key in _PREWARM_DONE or kv_key in _PREWARM_PENDING:
            return kv_key
        _PREWARM_PENDING[kv_key] = (leaders, rank)
    if rank in leaders:
        n_leaders = len(leaders)
        # Hoist imports onto the calling thread before spawning: background
        # threads must never run Python `import` (which holds the GIL across
        # dlopen / _dl_load_write_lock).
        from ffi.common.broadcast import _arrive
        if drain_fn is None:
            from ffi.common import ffi_loader as _ffi_loader
            drain = lambda _fl=_ffi_loader: _drain_rtc_prewarm(platform, _ffi_loader=_fl)
        else:
            drain = drain_fn

        def _notify_leader() -> None:
            try:
                drain()
            except Exception:  # noqa: BLE001
                pass
            finally:
                try:
                    _arrive(client, kv_key, n_leaders)
                except Exception:  # noqa: BLE001
                    pass

        threading.Thread(
            target=_notify_leader,
            name="lorrax-prewarm-coord",
            daemon=True,
        ).start()
    return kv_key


def _agreement_timeout_ms(override_ms: int | None = None) -> int:
    """KV wait deadline in ms for prewarm/seed agreement (``0`` = unbounded heartbeat wait)."""
    if override_ms is not None:
        return int(override_ms)
    try:
        from common.jax_compile_cache import _STATE, _timeout_ms
        return int(_timeout_ms(float(getattr(_STATE, "compile_agreement_timeout_s", 0.0))))
    except Exception:  # noqa: BLE001
        return 0


def wait_prewarm_ready(
    *, timeout_ms: int | None = None, drain_fn=None, platform: str | None = None,
) -> int:
    """Wait on KV-store completion for any pending P > 1 RTC prewarm leaders.

    Zero-overhead no-op at ``P == 1`` or when no prewarm coordination tokens are
    pending. Follower ranks block purely on ``wait_for_key`` (0 Lustre MDS RPCs)
    until leader ranks finish draining their RTC prewarm pool, then proceed to
    ``disk_load`` on try #1 without ``.cubin.lock`` spin storms.
    """
    if int(jax.process_count()) <= 1:
        return 0
    with _PREWARM_COORD_LOCK:
        pending = [
            (k, leaders_and_rank)
            for k, leaders_and_rank in _PREWARM_PENDING.items()
            if k not in _PREWARM_DONE
        ]
        for k, _ in pending:
            _PREWARM_PENDING.pop(k, None)
    if not pending:
        return 0
    client = _prewarm_kv_client()
    if client is None:
        with _PREWARM_COORD_LOCK:
            for k, _ in pending:
                _PREWARM_DONE.add(k)
        return 0
    def _is_leader(entry) -> bool:
        if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], tuple):
            return int(entry[1]) in entry[0]
        return int(jax.process_index()) in entry

    if any(_is_leader(entry) for _, entry in pending):
        try:
            ((lambda: _drain_rtc_prewarm(platform)) if drain_fn is None else drain_fn)()
        except Exception:  # noqa: BLE001
            pass
    from ffi.common.broadcast import wait_for_key
    eff_timeout_ms = _agreement_timeout_ms(timeout_ms)
    waited = 0
    for kv_key, _leaders_and_rank in pending:
        try:
            wait_for_key(
                client, f"{kv_key}/complete", eff_timeout_ms,
                what=f"NVRTC prewarm ({kv_key})",
            )
            waited += 1
        except Exception as exc:  # noqa: BLE001
            import logging
            logging.getLogger(__name__).debug(
                "[ffi.fft] wait_prewarm_ready(%s) skipped: %s", kv_key, exc)
        finally:
            with _PREWARM_COORD_LOCK:
                _PREWARM_DONE.add(kv_key)
    return waited


def _mathdx_common(*, wait_prewarm: bool = False) -> dict:
    """String attributes every mathdx handler takes (triggers node-local header staging).

    ``wait_prewarm`` defaults to ``False`` so JAX tracing/lowering never drains
    ``PrewarmPool`` in the foreground before WFN I/O completes; runtime execution
    entry points call :func:`wait_prewarm_ready` explicitly.
    """
    stage_nvrtc_headers()
    cdir = cubin_cache_dir()
    if wait_prewarm:
        wait_prewarm_ready()
    return dict(mathdx_root=mathdx_root(), cubin_dir=cdir)


def _prewarm_mathdx(mesh: Mesh, kind: str, *ints: int) -> None:
    """Fire-and-forget background NVRTC precompile into the disk cubin cache."""
    try:
        from ffi.common import ffi_loader
        lib = ffi_loader.get_lib("CUDA")
        if kind == "plane":
            sym, call_ints = "lrx_kconv_prewarm_plane", ints
        elif kind == "run":
            sym, call_ints = "lrx_kconv_prewarm_run", ints
        elif len(ints) == 6 and hasattr(lib, "lrx_kconv_prewarm_run"):
            mode, nkx, nky, nkz, ns, pair_variant = ints
            chi_flags = (4 | 8) | (16 if int(mode) == 6 else 0)
            sym, call_ints = "lrx_kconv_prewarm_run", (nkx, nky, nkz, ns, pair_variant, chi_flags)
        else:
            sym, call_ints = "lrx_kconv_prewarm_grid", ints[:5]
        fn = getattr(lib, sym, None)
        if fn is None:
            return
        dev = int(getattr(_local_mesh_dev(mesh), "local_hardware_id", 0) or 0)
        common = _mathdx_common(wait_prewarm=False)
        fn(dev, *(int(v) for v in call_ints), common["mathdx_root"].encode(), common["cubin_dir"].encode())
    except Exception:  # noqa: BLE001
        pass


def _rocm_cfunc(lib, base_name: str, _argtypes: tuple = ()):
    """Resolve an optional ROCm C prebuild symbol (ABI declared once in ``ffi_loader``)."""
    fn = getattr(lib, base_name, None)
    if fn is None:
        fn = getattr(lib, f"{base_name}_rocm", None)
    return fn


def _spawn_rocm_c_prewarm(work_fn: Callable[[], None], *, name: str = "lorrax-rocm-prewarm") -> threading.Thread:
    """Spawn one tracked daemon thread running pure-C hipRTC prebuild work (zero JAX/MPI/imports)."""
    th = threading.Thread(target=work_fn, name=name, daemon=True)
    with _ROCM_PREWARM_THREADS_LOCK:
        _ROCM_PREWARM_THREADS.append(th)
    th.start()
    return th


def _prewarm_plane_fft_rocm(
    mesh: Mesh, nb: int, nc: int, rows: int, *, leader_rank: int | None = None,
) -> bool:
    """Leader-partitioned background hipRTC prewarm of ROCm mode-10 ``plane_fft_gather``.

    Returns ``True`` when ``mesh`` is a ROCM mesh (handled), else ``False``.
    """
    import ctypes
    from ffi.common import ffi_loader
    from ffi.gate import mesh_ffi_platform
    if _XLA_REFERENCE or mesh is None or not hasattr(mesh, "devices"):
        return False
    if mesh_ffi_platform(mesh) != "ROCM":
        return False
    eff_rows = max(1, int(rows))
    if (_KDFT_DOWN or nb in KDFT_PLANE_FFT_SLOW_AXES or nc in KDFT_PLANE_FFT_SLOW_AXES
            or kdft_plane_fft_refusal(nb, nc, eff_rows)):
        return True
    sb = plane_fft_split(nb, allow_noncoprime=True)
    sc = plane_fft_split(nc, allow_noncoprime=True)
    if sb is None or sc is None:
        return True
    lib = ffi_loader.loaded_lib("ROCM")
    if lib is None:
        lib = ffi_loader.get_lib("ROCM")
    fn = _rocm_cfunc(
        lib, "lrx_plane_gather_prebuild",
        (ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
         ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int),
    )
    if fn is None:
        return True
    dev = int(getattr(_local_mesh_dev(mesh), "local_hardware_id", 0) or 0)
    cdir = cubin_cache_dir()
    cdir_b = cdir.encode()

    def _run_c() -> None:
        why = ctypes.create_string_buffer(4096)
        try:
            fn(dev, int(nb), int(nc), int(sb[0]), int(sc[0]), eff_rows, cdir_b, why, len(why))
        except Exception:  # noqa: BLE001
            pass

    n_proc = int(jax.process_count())
    if n_proc <= 1:
        _spawn_rocm_c_prewarm(_run_c, name="lorrax-rocm-plane-prewarm")
        return True
    _shared, eff_rank, eff_world, host_tag = _cubin_cache_locality(cdir)
    owner = 0 if leader_rank is None else (int(leader_rank) % eff_world)
    worker: threading.Thread | None = None
    try:
        if eff_rank == owner:
            worker = _spawn_rocm_c_prewarm(_run_c, name="lorrax-rocm-plane-prewarm")
    finally:
        if leader_rank is None:
            with _PREWARM_COORD_LOCK:
                _PREWARM_PLANES.add((int(nb), int(nc)))
            scope = _prewarm_scope_digest("plane_rocm", nb, nc, eff_rows, host_tag)
            drain = (
                (lambda _th=worker: _drain_rocm_prewarm_threads(_th))
                if worker is not None else (lambda: None)
            )
            _register_prewarm_coordination(
                scope, (owner,), drain_fn=drain, my_rank=eff_rank, platform="ROCM",
            )
    return True


def prewarm_plane_fft(mesh: Mesh, nb: int, nc: int, rows: int, *, leader_rank: int | None = None) -> None:
    """Best-effort background RTC precompile of mode-10 ``plane_fft_gather`` (CUDA & ROCM)."""
    try:
        nb, nc = int(nb), int(nc)
        if nb < 1 or nc < 1:
            return
        if kconv_backend(mesh) != "mathdx":
            _prewarm_plane_fft_rocm(mesh, nb, nc, rows, leader_rank=leader_rank)
            return
        sb = plane_fft_split(nb, allow_noncoprime=True)
        sc = plane_fft_split(nc, allow_noncoprime=True)
        if sb is None or sc is None:
            return
        have = _optin_smem_bytes()
        if have is None or plane_resident_bytes(nb, nc) > have:
            return
        n_proc = int(jax.process_count())
        if n_proc > 1:
            cdir = cubin_cache_dir()
            _shared, eff_rank, eff_world, host_tag = _cubin_cache_locality(cdir)
            owner = 0 if leader_rank is None else (int(leader_rank) % eff_world)
            try:
                if eff_rank == owner:
                    _prewarm_mathdx(mesh, "plane", nb, nc, sb[0], sc[0], max(1, int(rows)))
            finally:
                if leader_rank is None:
                    scope = _prewarm_scope_digest("plane", nb, nc, max(1, int(rows)), host_tag)
                    _register_prewarm_coordination(scope, (owner,), my_rank=eff_rank)
            return
        _prewarm_mathdx(mesh, "plane", nb, nc, sb[0], sc[0], max(1, int(rows)))
    except Exception:  # noqa: BLE001
        pass


@lru_cache(maxsize=32)
def _outer_decode_prewarm_program(
    kg: tuple[int, int, int],
    h: int,
    mb: int,
    conj_r: int,
    v_real: int,
    root: str,
    cubin_dir: str,
):
    """Tiny 1-block ``kconv_outer_dec`` FFI program to warm NVRTC cubin cache."""
    nk = kg[0] * kg[1] * kg[2]
    nc = 8 * mb
    attrs = _kgrid_attrs(
        kg, scale=np.float64(1.0 / float(nk)), ksum=np.int64(0),
        mathdx_root=root, cubin_dir=cubin_dir,
    )
    out_shape = (nk, nc, 1, 8)
    v_dtype = jnp.float64 if v_real else jnp.complex128

    def _run():
        lr = jnp.zeros((1, 1, nk, h, 8, 4), jnp.complex128)
        rr = jnp.zeros((1, 1, nk, h, 8, 4), jnp.complex128)
        vr = jnp.zeros((8, 8, nk), v_dtype)
        pcr = jnp.zeros((1, 1, nk, mb, 2, 8, 4), jnp.complex128)
        return jax.ffi.ffi_call(
            KCONV_KLEAD_OUTER_DECODE_TARGET,
            jax.ShapeDtypeStruct(out_shape, jnp.complex128),
        )(lr, rr, vr, pcr, conj_r=np.int64(bool(conj_r)), **attrs)

    return jax.jit(_run)


def _bse_outer_decode_specs(
    mesh: Mesh,
    kg: tuple[int, int, int],
    *,
    n_val: int | None = None,
    n_cond: int | None = None,
    tda: bool = True,
    v_real: bool | None = None,
) -> tuple[tuple[int, int, int, int], ...]:
    """Return ``((K, mb, conj_r, v_real), ...)`` outer-decode cubin keys for BSE."""
    n_c = int(n_cond) if (n_cond is not None and int(n_cond) > 0) else 8
    n_v = int(n_val) if (n_val is not None and int(n_val) > 0) else 4
    shape = getattr(mesh, "shape", None)
    px = int(shape.get("x", 1) or 1) if isinstance(shape, dict) else 1
    py = int(shape.get("y", 1) or 1) if isinstance(shape, dict) else 1
    n_c_pad = n_c + ((-n_c) % px)
    n_v_pad = n_v + ((-n_v) % py)
    if klead_outer_decode_refusal(mesh, kg, n_c_pad) is not None:
        return ()
    mb = -(-n_c_pad // 8)
    kr = min(n_v_pad, n_c_pad) if tda else 2 * min(n_v_pad, n_c_pad)
    h = max(1, -(-kr // 4))
    k_width = 4 * h
    vr = 1 if v_real is None else int(bool(v_real))
    return (
        (k_width, mb, 0, vr),
        (k_width, mb, 1, vr),
    )


def _prepare_outer_decode_prewarm(
    mesh: Mesh,
    outer_targets: list[tuple],
) -> dict[tuple, object]:
    """Lockstep-compile tiny outer-decode prewarm XLA executables across all ranks.

    Prevents cross-rank compile-agreement divergence when ``leader_partition=True``
    runs NVRTC compilation only on leader ranks (each rank lowers & compiles the
    identical 1-op HLO; NVRTC itself executes only inside the FFI call on leaders).
    Returns ``{}`` when a native C prewarm hook exists, the CUDA leg is absent, or
    any rank cannot prepare (collectively agreed across all ranks when ``P > 1``).
    """
    if not outer_targets:
        return {}
    ready = False
    dev = None
    root = cdir = ""
    try:
        from ffi.common import ffi_loader
        lib = ffi_loader.loaded_lib("CUDA")
        if lib is None:
            lib = ffi_loader.get_lib("CUDA")
        if getattr(lib, "lrx_kconv_prewarm_outer_decode", None) is None:
            _require_target(KCONV_KLEAD_OUTER_DECODE_TARGET, "CUDA")
            dev = _local_mesh_dev(mesh)
            common = _mathdx_common(wait_prewarm=False)
            root, cdir = common["mathdx_root"], common["cubin_dir"]
            ready = bool(root and cdir)
    except Exception:  # noqa: BLE001
        ready = False
    if int(jax.process_count()) > 1 and _prewarm_kv_client() is not None:
        try:
            from ffi.common.broadcast import reduce_bytes_to_all
            _OUTER_DECODE_PREP_SEQ[0] += 1
            agreed = reduce_bytes_to_all(
                np.asarray([int(ready)], dtype=np.uint8),
                key=f"lorrax/kconv/outer_dec_prep/v1/{_OUTER_DECODE_PREP_SEQ[0]}",
                reduce=lambda rows: np.asarray(
                    [int(all(int(r[0]) for r in rows))], dtype=np.uint8),
            )
            ready = bool(int(agreed[0]))
        except Exception:  # noqa: BLE001
            ready = False
    if not ready:
        return {}
    try:
        compiled: dict[tuple, object] = {}
        with jax.default_device(dev):
            for t in outer_targets:
                _, nkx, nky, nkz, k_width, mb, conj_r, vr = t
                fn = _outer_decode_prewarm_program(
                    (int(nkx), int(nky), int(nkz)),
                    max(1, int(k_width) // 4),
                    int(mb),
                    int(bool(conj_r)),
                    int(bool(vr)),
                    root,
                    cdir,
                )
                compiled[t] = fn.lower().compile()
        return compiled
    except Exception:  # noqa: BLE001
        return {}


def _prewarm_outer_decode(
    mesh: Mesh,
    nkx: int,
    nky: int,
    nkz: int,
    k_width: int,
    mb: int,
    conj_r: int,
    v_real: int = 1,
    *,
    compiled=None,
) -> None:
    """Best-effort NVRTC prewarm of ``kconv_outer_dec`` for one ``(kgrid, K, mb, conj_r, v_real)``.

    Never lowers or compiles a JAX program on a subset of ranks: when the optional
    C hook ``lrx_kconv_prewarm_outer_decode`` is absent and no lockstep-compiled
    executable was supplied via ``compiled``, skips cleanly so ``P > 1`` leader
    ranks cannot diverge in ``_compile_sequence`` / compile agreement.
    """
    try:
        from ffi.common import ffi_loader
        lib = ffi_loader.get_lib("CUDA")
        c_fn = getattr(lib, "lrx_kconv_prewarm_outer_decode", None)
        if c_fn is not None:
            dev_id = int(getattr(_local_mesh_dev(mesh), "local_hardware_id", 0) or 0)
            common = _mathdx_common(wait_prewarm=False)
            c_fn(
                dev_id, int(nkx), int(nky), int(nkz),
                int(k_width), int(mb), int(bool(conj_r)), int(bool(v_real)),
                common["mathdx_root"].encode(), common["cubin_dir"].encode(),
            )
            return
        if compiled is None:
            return
        dev = _local_mesh_dev(mesh)
        with jax.default_device(dev):
            out = compiled()
            jax.block_until_ready(out)
    except Exception:  # noqa: BLE001
        pass


_ROCM_BSE_PREP_SEQ = [0]


@lru_cache(maxsize=32)
def _rocm_kfft_kminor_prewarm_program(kg: tuple[int, int, int], cubin_dir: str):
    """Tiny 1-row ROCm ``kfft_kminor`` FFI program to warm the hipRTC ``.hsaco`` cache."""
    nk = kg[0] * kg[1] * kg[2]
    attrs = _kgrid_attrs(kg, scale=np.float64(1.0), forward=np.int64(0), cubin_dir=cubin_dir)

    def _run():
        x = jnp.zeros((1, nk), jnp.complex128)
        return jax.ffi.ffi_call(
            KDFT_KFFT_KMINOR_TARGET,
            jax.ShapeDtypeStruct((1, nk), jnp.complex128),
            input_output_aliases={0: 0},
        )(x, **attrs)

    return jax.jit(_run)


@lru_cache(maxsize=32)
def _rocm_kconv_klead_prewarm_program(kg: tuple[int, int, int], cubin_dir: str):
    """Tiny 1-column ROCm ``kconv_klead`` FFI program to warm the hipRTC ``.hsaco`` cache."""
    nk = kg[0] * kg[1] * kg[2]
    attrs = _kgrid_attrs(kg, scale=np.float64(1.0 / float(nk)), cubin_dir=cubin_dir)

    def _run():
        t = jnp.zeros((nk, 1, 1, 1, 1), jnp.complex128)
        v = jnp.zeros((nk, 1, 1), jnp.complex128)
        return jax.ffi.ffi_call(
            KDFT_KCONV_KLEAD_TARGET,
            jax.ShapeDtypeStruct((nk, 1, 1, 1, 1), jnp.complex128),
            input_output_aliases={0: 0},
        )(t, v, **attrs)

    return jax.jit(_run)


@lru_cache(maxsize=32)
def _rocm_kconv_outer_prewarm_program(
    kg: tuple[int, int, int],
    k_exact: int,
    nc: int,
    conj_r: int,
    v_real: int,
    cubin_dir: str,
):
    """Tiny ROCm ``kconv_outer`` / ``kconv_outer_dec`` FFI fallback when C prebuild is absent."""
    nk = kg[0] * kg[1] * kg[2]
    attrs = _kgrid_attrs(kg, scale=np.float64(1.0 / float(nk)), cubin_dir=cubin_dir)
    v_dtype = jnp.float64 if v_real else jnp.complex128

    def _run():
        l = jnp.zeros((nk, 1, 1, k_exact), jnp.complex128)
        r = jnp.zeros((nk, k_exact, 1, 1), jnp.complex128)
        v = jnp.zeros((1, 1, nk), v_dtype)
        if nc > 0:
            pc = jnp.zeros((nk, nc, 1, 1), jnp.complex128)
            return jax.ffi.ffi_call(
                KDFT_KCONV_KLEAD_OUTER_DECODE_TARGET,
                jax.ShapeDtypeStruct((nk, nc, 1, 1), jnp.complex128),
            )(l, r, v, pc, conj_r=np.int64(bool(conj_r)), **attrs)
        return jax.ffi.ffi_call(
            KDFT_KCONV_KLEAD_OUTER_TARGET,
            jax.ShapeDtypeStruct((nk, 1, 1, 1, 1), jnp.complex128),
        )(l, r, v, conj_r=np.int64(bool(conj_r)), **attrs)

    return jax.jit(_run)


def _prepare_rocm_bse_ffi_prewarm(
    mesh: Mesh,
    ffi_targets: list[tuple],
    cubin_dir: str,
) -> dict[tuple, object]:
    """Lockstep-compile tiny ROCm BSE prewarm FFI programs across all ranks (0 compile divergence)."""
    if not ffi_targets:
        return {}
    ready = False
    dev = None
    try:
        dev = _local_mesh_dev(mesh)
        ready = bool(dev is not None and cubin_dir)
    except Exception:  # noqa: BLE001
        ready = False
    if int(jax.process_count()) > 1 and _prewarm_kv_client() is not None:
        try:
            from ffi.common.broadcast import reduce_bytes_to_all
            _ROCM_BSE_PREP_SEQ[0] += 1
            agreed = reduce_bytes_to_all(
                np.asarray([int(ready)], dtype=np.uint8),
                key=f"lorrax/kconv/rocm_bse_prep/v1/{_ROCM_BSE_PREP_SEQ[0]}",
                reduce=lambda rows: np.asarray(
                    [int(all(int(r[0]) for r in rows))], dtype=np.uint8),
            )
            ready = bool(int(agreed[0]))
        except Exception:  # noqa: BLE001
            ready = False
    if not ready:
        return {}
    try:
        compiled: dict[tuple, object] = {}
        with jax.default_device(dev):
            for t in ffi_targets:
                kind = t[0]
                if kind == "kfft_kminor":
                    fn = _rocm_kfft_kminor_prewarm_program((int(t[1]), int(t[2]), int(t[3])), cubin_dir)
                elif kind == "kconv_klead":
                    fn = _rocm_kconv_klead_prewarm_program((int(t[1]), int(t[2]), int(t[3])), cubin_dir)
                else:
                    fn = _rocm_kconv_outer_prewarm_program(
                        (int(t[1]), int(t[2]), int(t[3])),
                        int(t[4]), int(t[5]), int(bool(t[6])), int(bool(t[7])), cubin_dir,
                    )
                compiled[t] = fn.lower().compile()
        return compiled
    except Exception:  # noqa: BLE001
        return {}


def _rocm_bse_prewarm_targets(
    mesh: Mesh,
    kg: tuple[int, int, int],
    *,
    n_val: int | None,
    n_cond: int | None,
    tda: bool,
    v_real: bool | None,
    include_grid: bool,
    include_outer_decode: bool,
    has_outer_cfunc: bool,
) -> tuple[list[tuple], list[tuple]]:
    """Return ``(c_targets, ffi_targets)`` for ROCm :func:`prewarm_bse_kgrid`."""
    from ffi.common import ffi_loader
    c_targets: list[tuple] = []
    ffi_targets: list[tuple] = []
    if include_grid:
        if kdft_kminor_refusal(kg) == "" and ffi_loader.probe_target(KDFT_KFFT_KMINOR_TARGET, "ROCM")[0]:
            ffi_targets.append(("kfft_kminor", *kg))
        if kdft_refusal(kg) == "" and ffi_loader.probe_target(KDFT_KCONV_KLEAD_TARGET, "ROCM")[0]:
            ffi_targets.append(("kconv_klead", *kg))
    if include_outer_decode:
        n_c = int(n_cond) if (n_cond is not None and int(n_cond) > 0) else 8
        n_v = int(n_val) if (n_val is not None and int(n_val) > 0) else 4
        shape = getattr(mesh, "shape", None)
        px = int(shape.get("x", 1) or 1) if isinstance(shape, dict) else 1
        py = int(shape.get("y", 1) or 1) if isinstance(shape, dict) else 1
        n_c_pad = n_c + ((-n_c) % px)
        n_v_pad = n_v + ((-n_v) % py)
        kr = min(n_v_pad, n_c_pad) if tda else 2 * min(n_v_pad, n_c_pad)
        k_exact = max(1, int(kr))
        vr = 1 if v_real is None else int(bool(v_real))
        outer_dst = c_targets if has_outer_cfunc else ffi_targets
        if (kdft_outer_decode_refusal(kg, n_c_pad) == ""
                and ffi_loader.probe_target(KDFT_KCONV_KLEAD_OUTER_DECODE_TARGET, "ROCM")[0]):
            outer_dst.append(("outer_dec", *kg, k_exact, n_c_pad, 0, vr))
            outer_dst.append(("outer_dec", *kg, k_exact, n_c_pad, 1, vr))
        if (kdft_outer_refusal(kg) == ""
                and ffi_loader.probe_target(KDFT_KCONV_KLEAD_OUTER_TARGET, "ROCM")[0]):
            outer_dst.append(("outer", *kg, k_exact, 0, 0, vr))
            outer_dst.append(("outer", *kg, k_exact, 0, 1, vr))
    return c_targets, ffi_targets


def _prewarm_bse_kgrid_rocm(
    mesh: Mesh,
    kg: tuple[int, int, int],
    ns: int,
    *,
    leader_partition: bool,
    n_val: int | None,
    n_cond: int | None,
    tda: bool,
    v_real: bool | None,
    include_grid: bool,
    include_outer_decode: bool,
) -> bool:
    """Leader-partitioned ROCm BSE prewarm (``kfft_kminor``, ``kconv_klead``, ``kconv_outer``, ``kconv_outer_dec``).

    Mirrors :func:`_prewarm_gw_kgrid_rocm`: ``kconv_outer`` / ``kconv_outer_dec`` compile on a
    background daemon thread via ``lrx_kconv_outer_prebuild_rocm`` (pure C, zero XLA compiles),
    while FFI-only targets (``kfft_kminor``, ``kconv_klead``, or outer fallback) lockstep-compile
    across all ranks and execute only on their owning leader rank on the main thread.
    Returns ``True`` when ``mesh`` is a ROCM mesh (handled), else ``False``.
    """
    import ctypes
    from ffi.common import ffi_loader
    from ffi.gate import mesh_ffi_platform
    if _XLA_REFERENCE or mesh is None or not hasattr(mesh, "devices"):
        return False
    if mesh_ffi_platform(mesh) != "ROCM":
        return False
    if _KDFT_DOWN or not (len(kg) == 3 and min(kg) >= 1 and math.prod(kg) > 2):
        return True
    lib = ffi_loader.loaded_lib("ROCM")
    if lib is None:
        lib = ffi_loader.get_lib("ROCM")
    outer_cfunc = _rocm_cfunc(
        lib, "lrx_kconv_outer_prebuild",
        (ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
         ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int),
    ) if lib is not None else None
    c_targets, ffi_targets = _rocm_bse_prewarm_targets(
        mesh, kg, n_val=n_val, n_cond=n_cond, tda=tda, v_real=v_real,
        include_grid=include_grid, include_outer_decode=include_outer_decode,
        has_outer_cfunc=(outer_cfunc is not None),
    )
    all_targets = [*c_targets, *ffi_targets]
    if not all_targets:
        return True
    dev_obj = _local_mesh_dev(mesh)
    dev_id = int(getattr(dev_obj, "local_hardware_id", 0) or 0)
    cdir = cubin_cache_dir()
    cdir_b = cdir.encode()

    def _spawn_outer(sub_c: list[tuple]) -> threading.Thread:
        def _worker() -> None:
            why = ctypes.create_string_buffer(4096)
            for _kind, nkx, nky, nkz, k_exact, nc, conj_r, vr in sub_c:
                try:
                    outer_cfunc(
                        dev_id, int(nkx), int(nky), int(nkz),
                        int(k_exact), int(bool(conj_r)), int(nc), int(bool(vr)),
                        cdir_b, why, len(why),
                    )
                except Exception:  # noqa: BLE001
                    pass

        return _spawn_rocm_c_prewarm(_worker, name="lorrax-rocm-bse-prewarm")

    def _exec_ffi(sub_ffi: list[tuple], prepared: dict[tuple, object]) -> None:
        if not sub_ffi or not prepared:
            return
        for t in sub_ffi:
            comp = prepared.get(t)
            if comp is not None:
                out = comp()
                jax.block_until_ready(out)

    n_proc = int(jax.process_count())
    if n_proc > 1 and leader_partition:
        _shared, eff_rank, eff_world, host_tag = _cubin_cache_locality(cdir)
        leaders = tuple(range(min(eff_world, len(all_targets))))
        my_targets = [t for i, t in enumerate(all_targets) if (i % eff_world) == eff_rank]
        c_set = set(c_targets)
        my_c = [t for t in my_targets if t in c_set]
        my_ffi = [t for t in my_targets if t not in c_set]
        prepared = _prepare_rocm_bse_ffi_prewarm(mesh, ffi_targets, cdir) if ffi_targets else {}
        worker: threading.Thread | None = None
        try:
            if my_c and outer_cfunc is not None:
                worker = _spawn_outer(my_c)
            _exec_ffi(my_ffi, prepared)
        finally:
            with _PREWARM_COORD_LOCK:
                _PREWARM_KGRIDS.add(kg)
            scope = _prewarm_scope_digest("bse_rocm", kg, int(ns), tuple(all_targets), host_tag)
            drain = (
                (lambda _th=worker: _drain_rocm_prewarm_threads(_th))
                if worker is not None else (lambda: None)
            )
            _register_prewarm_coordination(
                scope, leaders, drain_fn=drain, my_rank=eff_rank, platform="ROCM",
            )
        return True
    prepared = _prepare_rocm_bse_ffi_prewarm(mesh, ffi_targets, cdir) if ffi_targets else {}
    if c_targets and outer_cfunc is not None:
        _spawn_outer(c_targets)
    _exec_ffi(ffi_targets, prepared)
    return True


def prewarm_bse_kgrid(
    mesh: Mesh,
    kgrid,
    ns: int = 1,
    *,
    leader_partition: bool = True,
    n_val: int | None = None,
    n_cond: int | None = None,
    tda: bool = True,
    v_real: bool | None = None,
    include_grid: bool = True,
    include_outer_decode: bool = True,
) -> None:
    """Best-effort background RTC prewarm of BSE k-FFT/k-conv + ``kconv_outer[_dec]`` images (CUDA & ROCM).

    At ``P > 1`` with ``leader_partition=True``, partitions the BSE targets round-robin
    across leader ranks ``0..min(P, K)-1`` (or per node when the cubin cache is node-local)
    so non-leaders skip prewarm completely and wait via the KV-store cold-cache coordination helper.
    """
    try:
        kg = tuple(int(v) for v in kgrid)
        if not (len(kg) == 3 and min(kg) >= 1 and math.prod(kg) > 2):
            return
        if kconv_backend(mesh, kg) != "mathdx":
            _prewarm_bse_kgrid_rocm(
                mesh, kg, int(ns), leader_partition=leader_partition,
                n_val=n_val, n_cond=n_cond, tda=tda, v_real=v_real,
                include_grid=include_grid, include_outer_decode=include_outer_decode,
            )
            return
        if max(kg) > KCONV_AXIS_MAX:
            return
        outer_specs = (
            _bse_outer_decode_specs(
                mesh, kg, n_val=n_val, n_cond=n_cond, tda=tda, v_real=v_real,
            )
            if include_outer_decode else ()
        )
        targets: list[tuple] = (
            [("grid", 5, *kg, int(ns)), ("grid", 2, *kg, int(ns))]
            if include_grid else []
        )
        outer_targets: list[tuple] = [
            ("outer_dec", *kg, k_w, mb, conj_r, vr)
            for k_w, mb, conj_r, vr in outer_specs
        ]
        targets.extend(outer_targets)
        if not targets:
            return
        n_proc = int(jax.process_count())
        if n_proc > 1 and leader_partition:
            cdir = cubin_cache_dir()
            _shared, eff_rank, eff_world, host_tag = _cubin_cache_locality(cdir)
            leaders = tuple(range(min(eff_world, len(targets))))
            my_targets = [t for i, t in enumerate(targets) if (i % eff_world) == eff_rank]
            prepared = _prepare_outer_decode_prewarm(mesh, outer_targets) if outer_targets else {}
            try:
                if my_targets:
                    stage_nvrtc_headers()
                    for t in my_targets:
                        if t[0] == "outer_dec":
                            _prewarm_outer_decode(mesh, *t[1:], compiled=prepared.get(t))
                        else:
                            _prewarm_mathdx(mesh, *t)
            finally:
                with _PREWARM_COORD_LOCK:
                    _PREWARM_KGRIDS.add(kg)
                scope = _prewarm_scope_digest("bse", kg, int(ns), outer_specs, host_tag)
                _register_prewarm_coordination(scope, leaders, my_rank=eff_rank)
            return
        prepared = _prepare_outer_decode_prewarm(mesh, outer_targets) if outer_targets else {}
        stage_nvrtc_headers()
        for t in targets:
            if t[0] == "outer_dec":
                _prewarm_outer_decode(mesh, *t[1:], compiled=prepared.get(t))
            else:
                _prewarm_mathdx(mesh, *t)
    except Exception as exc:  # noqa: BLE001
        import logging
        logging.getLogger(__name__).debug("[ffi.fft] prewarm_bse_kgrid skipped: %s", exc)


_RTC_FFI_PREP_SEQ = [0]


def _has_cached_rtc_image(cdir: str, prefix: str) -> bool:
    """Return True iff ``cdir`` already contains a non-empty cached RTC image matching ``prefix``."""
    if not cdir:
        return False
    try:
        with os.scandir(cdir) as it:
            for entry in it:
                if (
                    entry.is_file()
                    and entry.name.startswith(prefix)
                    and entry.name.endswith(RTC_IMAGE_EXTS)
                ):
                    try:
                        if entry.stat().st_size > 0:
                            return True
                    except OSError:
                        continue
    except OSError:
        return False
    return False


@lru_cache(maxsize=8)
def _active_gemm_prewarm_program(cubin_dir: str):
    """Tiny 1x1 ``lorrax_active_gemm_device_out`` FFI program to warm its RTC image cache."""
    def _run():
        a = jnp.zeros((1, 1, 1), jnp.complex128)
        b = jnp.zeros((1, 1, 1), jnp.complex128)
        w = jnp.zeros((1,), jnp.complex128)
        bounds = jnp.zeros((1, 2), jnp.int32)
        out = jax.ShapeDtypeStruct((1, 1, 1), jnp.complex128)
        return jax.ffi.ffi_call(
            "lorrax_active_gemm_device_out", out, vmap_method="sequential",
        )(
            a, b, w, bounds,
            nq=1, m=1, k=1, n=1, weighted=0,
            alpha_re=1.0, alpha_im=0.0, conj_b=0,
            cubin_dir=cubin_dir,
        )

    return jax.jit(_run)


@lru_cache(maxsize=8)
def _lg_project_prewarm_program(cubin_dir: str):
    """Tiny 1x1x1 ``lorrax_lg_project`` FFI program to warm its RTC image cache."""
    def _run():
        z1 = jnp.zeros((1, 1, 1), jnp.complex128)
        out_spec = jax.ShapeDtypeStruct((1, 1, 1), jnp.complex128)
        return jax.ffi.ffi_call(
            "lorrax_lg_project", (out_spec, out_spec), vmap_method="sequential",
        )(
            z1, z1,
            jnp.int32(0), jnp.int32(0),
            jnp.zeros((1, 1), jnp.int32), jnp.zeros((1, 1), jnp.int32),
            jnp.zeros((1, 1, 3), jnp.int32),
            jnp.asarray([0, 1], dtype=jnp.int32),
            jnp.asarray([0], dtype=jnp.int32),
            jnp.asarray([0], dtype=jnp.int32),
            jnp.asarray([0], dtype=jnp.int32),
            jnp.asarray([1.0], dtype=jnp.float64),
            jnp.zeros((1, 3), jnp.float64),
            jnp.zeros((1, 3), jnp.int32),
            partner_transposed=0,
            cubin_dir=cubin_dir,
        )

    return jax.jit(_run)


@lru_cache(maxsize=8)
def _active_subspace_prewarm_program(cubin_dir: str):
    """Tiny 1x1 ``lorrax_active_subspace_store`` FFI program to warm its RTC image cache."""
    def _run():
        v = jnp.zeros((1, 1), jnp.complex128)
        hv = jnp.zeros((1, 1), jnp.complex128)
        p = jnp.zeros((1, 1), jnp.complex128)
        hp = jnp.zeros((1, 1), jnp.complex128)
        rng = jnp.zeros((2,), jnp.int32)
        spec = jax.ShapeDtypeStruct((1, 1), jnp.complex128)
        return jax.ffi.ffi_call(
            "lorrax_active_subspace_store", (spec, spec),
            input_layouts=[(0, 1), (0, 1), (0, 1), (0, 1), (0,)],
            output_layouts=[(0, 1), (0, 1)],
            input_output_aliases={0: 0, 1: 1},
            vmap_method="sequential",
        )(v, hv, p, hp, rng, cubin_dir=cubin_dir)

    return jax.jit(_run)


def _prewarm_rtc_ffi_target(
    mesh: Mesh,
    *,
    tag: str,
    target: str,
    cache_subdir: str,
    prefix: str,
    build_program,
    leader_rank: int | None = None,
    probe_fn=None,
) -> bool:
    """Cache-warm-fast, lockstep-compiled RTC FFI prewarm for CUDA & ROCm targets.

    Returns ``True`` when this process compiled/executed a cold prewarm, and
    ``False`` on CPU, unsupported legs, or the zero-cost cache-warm fast path.
    """
    if _XLA_REFERENCE or mesh is None or not hasattr(mesh, "devices"):
        return False
    try:
        from ffi.common import ffi_loader
        from ffi.gate import mesh_ffi_platform
        from lxkit import user_cache_dir

        plat = mesh_ffi_platform(mesh)
        if plat not in ("CUDA", "ROCM"):
            return False
        if probe_fn is not None:
            ok = bool(probe_fn(target, plat))
        else:
            ok, _why = ffi_loader.probe_target(target, plat)
        if not ok:
            return False
        cdir = str(user_cache_dir(cache_subdir))
        try:
            os.makedirs(cdir, exist_ok=True)
        except OSError:
            return False
        local_warm = _has_cached_rtc_image(cdir, prefix)
        n_proc = int(jax.process_count())
        if n_proc <= 1:
            if local_warm:
                return False
            dev = _local_mesh_dev(mesh)
            with jax.default_device(dev):
                out = build_program(cdir)()
                jax.block_until_ready(out)
            return True

        need_prewarm = not local_warm
        if _prewarm_kv_client() is not None:
            from ffi.common.broadcast import reduce_bytes_to_all
            _RTC_FFI_PREP_SEQ[0] += 1
            agreed = reduce_bytes_to_all(
                np.asarray([int(need_prewarm)], dtype=np.uint8),
                key=f"lorrax/rtc_prewarm/{tag}/v1/{_RTC_FFI_PREP_SEQ[0]}",
                reduce=lambda rows: np.asarray(
                    [int(any(int(r[0]) for r in rows))], dtype=np.uint8),
            )
            need_prewarm = bool(int(agreed[0]))
        if not need_prewarm:
            return False

        _shared, eff_rank, eff_world, host_tag = _cubin_cache_locality(cdir)
        owner = 0 if leader_rank is None else (int(leader_rank) % max(1, eff_world))
        dev = _local_mesh_dev(mesh)
        scope = _prewarm_scope_digest(f"rtc_{tag}", plat, cdir, host_tag)
        ran_ok = False
        # Lockstep lower/compile across every rank (0 compile-agreement divergence),
        # then execute only on the owning leader rank; always register coordination
        # in finally: so an owner error never hangs peer ranks in wait_prewarm_ready().
        try:
            with jax.default_device(dev):
                compiled = build_program(cdir).lower().compile()
                if eff_rank == owner:
                    out = compiled()
                    jax.block_until_ready(out)
                    ran_ok = True
        finally:
            _register_prewarm_coordination(
                scope, (owner,), drain_fn=(lambda: None), my_rank=eff_rank, platform=plat,
            )
        return ran_ok
    except Exception:  # noqa: BLE001
        return False


def prewarm_active_gemm(mesh: Mesh, *, leader_rank: int | None = None) -> bool:
    """Warm the ``lorrax_active_gemm_device`` NVRTC/hipRTC image cache (zero-cost when warm)."""
    return _prewarm_rtc_ffi_target(
        mesh,
        tag="active_gemm",
        target="lorrax_active_gemm_device_out",
        cache_subdir="active_gemm",
        prefix="active_gemm_",
        build_program=_active_gemm_prewarm_program,
        leader_rank=leader_rank,
    )


def prewarm_lg_project(mesh: Mesh, *, leader_rank: int | None = None) -> bool:
    """Warm the ``lorrax_lg_project`` NVRTC/hipRTC image cache (zero-cost when warm)."""
    return _prewarm_rtc_ffi_target(
        mesh,
        tag="lg_project",
        target="lorrax_lg_project",
        cache_subdir="lg_project",
        prefix="lg_project_",
        build_program=_lg_project_prewarm_program,
        leader_rank=leader_rank,
    )


def _probe_distrib_la_target(target: str, plat: str) -> bool:
    """Probe a ``distrib_la`` FFI target via the top-level :mod:`distrib_la` API."""
    try:
        import distrib_la
        return bool(distrib_la.has_target(target, str(plat).upper()))
    except Exception:  # noqa: BLE001
        return False


def prewarm_active_subspace(mesh: Mesh, *, leader_rank: int | None = None) -> bool:
    """Warm the ``lorrax_active_subspace`` NVRTC/hipRTC image cache (zero-cost when warm)."""
    return _prewarm_rtc_ffi_target(
        mesh,
        tag="active_subspace",
        target="lorrax_active_subspace_store",
        cache_subdir="active_subspace",
        prefix="active_dev_",
        build_program=_active_subspace_prewarm_program,
        leader_rank=leader_rank,
        probe_fn=_probe_distrib_la_target,
    )


def _rocm_gw_kbox_targets(
    kg: tuple[int, int, int],
    ns: int,
    *,
    minimax: bool,
    tangential: bool,
    include_m7: bool,
) -> list[tuple[int, int, int, int, int, int, int, int]]:
    """Real ROCM ``lrx_kbox_rspace_prebuild`` targets for :func:`prewarm_gw_kgrid`."""
    from ffi.common import ffi_loader
    targets: list[tuple[int, int, int, int, int, int, int, int]] = []
    chi_ok = (kdft_kbox_chi_refusal(kg, ns) == "")
    if tangential and chi_ok:
        ok_q, _ = ffi_loader.probe_target(KDFT_KCONV_CHI_UNFOLD_Q_TARGET, "ROCM")
        if ok_q:
            # Mode 11 universal q-store (complete=1 | m11q=4), live=0
            targets.append((11, *kg, int(ns), int(ns), 1 | 4, 0))
    if minimax and chi_ok:
        # Mode 11 minimax (complete=1 | acc_f64=8 and complete=1 c128), live=0
        targets.append((11, *kg, int(ns), int(ns), 1 | 8, 0))
        targets.append((11, *kg, int(ns), int(ns), 1, 0))
    if (include_m7 or minimax) and kdft_kbox_wedge_refusal(kg, 1, 1) == "":
        # Mode 9 scalar W unfold IFFT, live=0
        targets.append((9, *kg, 1, 1, 0, 0))
    return targets


def _spawn_rocm_kbox_prewarm(
    prebuild_cfunc, dev: int, cdir: str, targets: list[tuple[int, int, int, int, int, int, int, int]],
) -> threading.Thread:
    """Spawn one best-effort daemon thread running ``lrx_kbox_rspace_prebuild`` over ``targets``."""
    import ctypes
    cdir_b = cdir.encode()

    def _worker() -> None:
        why = ctypes.create_string_buffer(4096)
        for mode, nkx, nky, nkz, t_ns, t_nsr, variant, live in targets:
            try:
                prebuild_cfunc(dev, int(mode), int(nkx), int(nky), int(nkz),
                               int(t_ns), int(t_nsr), int(variant), int(live),
                               cdir_b, why, len(why))
            except Exception:  # noqa: BLE001
                pass

    th = threading.Thread(target=_worker, name="lorrax-rocm-prewarm", daemon=True)
    with _ROCM_PREWARM_THREADS_LOCK:
        _ROCM_PREWARM_THREADS.append(th)
    th.start()
    return th


def _prewarm_gw_kgrid_rocm(
    mesh: Mesh,
    kg: tuple[int, int, int],
    ns: int,
    *,
    minimax: bool,
    tangential: bool,
    include_m7: bool,
) -> bool:
    """Leader-partitioned background hipRTC prewarm via ``lrx_kbox_rspace_prebuild_rocm``.

    Returns ``True`` when ``mesh`` is a ROCM mesh (handled), else ``False``.
    """
    from ffi.common import ffi_loader
    from ffi.gate import mesh_ffi_platform
    if _XLA_REFERENCE or mesh is None or not hasattr(mesh, "devices"):
        return False
    if mesh_ffi_platform(mesh) != "ROCM":
        return False
    if _KDFT_DOWN or not (len(kg) == 3 and min(kg) >= 1 and math.prod(kg) > 2):
        return True
    lib = ffi_loader.loaded_lib("ROCM")
    if lib is None:
        lib = ffi_loader.get_lib("ROCM")
    fn = getattr(lib, "lrx_kbox_rspace_prebuild", None)
    if fn is None:
        return True
    rocm_targets = _rocm_gw_kbox_targets(
        kg, int(ns), minimax=bool(minimax), tangential=bool(tangential), include_m7=bool(include_m7),
    )
    if not rocm_targets:
        return True
    dev = int(getattr(_local_mesh_dev(mesh), "local_hardware_id", 0) or 0)
    cdir = cubin_cache_dir()
    n_proc = int(jax.process_count())
    if n_proc <= 1:
        _spawn_rocm_kbox_prewarm(fn, dev, cdir, rocm_targets)
        return True
    _shared, eff_rank, eff_world, host_tag = _cubin_cache_locality(cdir)
    leaders = tuple(range(min(eff_world, len(rocm_targets))))
    my_targets = [t for i, t in enumerate(rocm_targets) if (i % eff_world) == eff_rank]
    worker: threading.Thread | None = None
    try:
        if my_targets:
            worker = _spawn_rocm_kbox_prewarm(fn, dev, cdir, my_targets)
    finally:
        with _PREWARM_COORD_LOCK:
            _PREWARM_KGRIDS.add(kg)
        scope = _prewarm_scope_digest(
            "gw_rocm", kg, int(ns), bool(minimax), bool(tangential), bool(include_m7), host_tag,
        )
        _register_prewarm_coordination(
            scope, leaders,
            drain_fn=(lambda _th=worker: _drain_rocm_prewarm_threads(_th)),
            my_rank=eff_rank, platform="ROCM",
        )
    return True


def prewarm_gw_kgrid(
    mesh: Mesh,
    kgrid,
    ns: int,
    *,
    pair_variant: int,
    minimax: bool = False,
    tangential: bool = False,
    include_m7: bool = True,
    plane_spec: tuple[int, int, int] | None = None,
    fourier_pair: tuple[int, int, int, int] | None = None,
    include_active_gemm: bool = False,
    include_lg_project: bool = False,
    include_active_subspace: bool = False,
) -> None:
    """Best-effort background RTC precompile of GWJAX kconv + zeta images (CUDA & ROCM).

    On CUDA, partitions independent NVRTC targets round-robin across leader ranks
    and coordinates followers via the JAX KV store.  On ROCm, partitions real
    ``lrx_kbox_rspace_prebuild_rocm`` (mode 9 / mode 11) targets across leader
    ranks on background threads with the same KV-store coordination.
    When ``include_active_gemm`` / ``include_lg_project`` / ``include_active_subspace``
    are set, also warms those RTC FFI caches (zero-cost fast path when already cached).
    """
    def _prewarm_aux_rtc() -> None:
        if include_active_gemm:
            prewarm_active_gemm(mesh, leader_rank=2)
        if include_lg_project:
            prewarm_lg_project(mesh, leader_rank=3)
        if include_active_subspace:
            prewarm_active_subspace(mesh, leader_rank=1)

    try:
        n_proc = int(jax.process_count())
        kg = tuple(int(v) for v in kgrid)
        kconv_ok = (
            len(kg) == 3 and min(kg) >= 1 and max(kg) <= KCONV_AXIS_MAX
            and math.prod(kg) > 2 and kconv_backend(mesh, kg) == "mathdx"
        )
        if not kconv_ok:
            if _prewarm_gw_kgrid_rocm(
                mesh, kg, int(ns),
                minimax=minimax, tangential=tangential, include_m7=include_m7,
            ):
                _prewarm_aux_rtc()
                return
        staged_pair = False
        if kconv_ok:
            _pair_refusal = pair_resident_refusal(kg)
            staged_pair = bool(_pair_refusal) and not str(_pair_refusal).startswith("no CUDA driver")
        if n_proc <= 1:
            if plane_spec is not None:
                nb, nc, rows = (int(v) for v in plane_spec)
                prewarm_plane_fft(mesh, nb, nc, rows)
            if fourier_pair is not None:
                n1, k1, n2, k2 = (int(v) for v in fourier_pair)
                try:
                    prewarm_fourier_pair(mesh, n1, k1, n2, k2, has_pre_k=True)
                except TypeError:
                    prewarm_fourier_pair(mesh, n1, k1, n2, k2)
            if kconv_ok:
                chi_flags = (
                    ((1 | 2) if minimax else 0)
                    | (4 if tangential else 0)
                    | (8 if include_m7 else 0)
                )
                if staged_pair:
                    # Skip doomed mode 1/6 (trigger_mode=6 immediately refuses SMEM)
                    # and prewarm mode=3 via kPrewarmChiM11fWhole (bit 1).
                    chi_flags |= (16 | 1)
                _prewarm_mathdx(mesh, "run", *kg, int(ns), int(pair_variant), int(chi_flags))
            _prewarm_aux_rtc()
            return

        # Seed cubin cache up front on every rank before target partitioning so
        # no leader/follower AB-BA deadlock can form between seed_cubin_cache and
        # wait_prewarm_ready.
        cdir = cubin_cache_dir()
        _shared, eff_rank, eff_world, host_tag = _cubin_cache_locality(cdir)
        targets: list[tuple | None] = []
        if plane_spec is not None:
            nb, nc, rows = (int(v) for v in plane_spec)
            targets.append(("plane", nb, nc, rows))
        if fourier_pair is not None:
            n1, k1, n2, k2 = (int(v) for v in fourier_pair)
            targets.append(("pair", n1, k1, n2, k2))
        elif plane_spec is not None and eff_world > 1:
            # Reserve slot 1 for the deferred _prewarm_zeta_fourier_pair(leader_rank=1)
            # call so fourier_pair does not pile onto rank 0 or collide with Stage-1 kconv.
            targets.append(None)
        if kconv_ok:
            if staged_pair:
                # Resident mode 1/6 exceeds opt-in SMEM; skip doomed mode 1/6 and emit
                # chi_flags = 16|1 so C++ enqueue_siblings prewarms mode=3 immediately.
                targets.append(("run", *kg, int(ns), int(pair_variant), 16 | 1))
            else:
                targets.append(("run", *kg, int(ns), int(pair_variant), 0))
            # Prioritize tangential (m11q) and mode-7/mode-3 ahead of auxiliary minimax
            # branches so 4-GPU node-local partitions drain critical Stage 2/3 cubins first.
            if tangential:
                targets.append(("run", *kg, int(ns), int(pair_variant), 16 | 4))
            if include_m7:
                targets.append(("run", *kg, int(ns), int(pair_variant), 16 | 8))
            if minimax:
                if not staged_pair:
                    targets.append(("run", *kg, int(ns), int(pair_variant), 16 | 1))
                targets.append(("run", *kg, int(ns), int(pair_variant), 16 | 2))
        if not any(t is not None for t in targets):
            return
        leaders = tuple(sorted({i % eff_world for i, t in enumerate(targets) if t is not None}))
        my_targets = [
            t for i, t in enumerate(targets)
            if t is not None and (i % eff_world) == eff_rank
        ]
        try:
            for t in my_targets:
                kind = t[0]
                if kind == "plane":
                    try:
                        prewarm_plane_fft(mesh, t[1], t[2], t[3], leader_rank=eff_rank)
                    except TypeError:
                        prewarm_plane_fft(mesh, t[1], t[2], t[3])
                elif kind == "pair":
                    try:
                        prewarm_fourier_pair(
                            mesh, t[1], t[2], t[3], t[4],
                            has_pre_k=True, leader_rank=eff_rank, _register_coord=False,
                        )
                    except TypeError:
                        prewarm_fourier_pair(mesh, t[1], t[2], t[3], t[4])
                else:
                    _prewarm_mathdx(mesh, *t)
        finally:
            with _PREWARM_COORD_LOCK:
                if kconv_ok:
                    _PREWARM_KGRIDS.add(kg)
                if plane_spec is not None:
                    _PREWARM_PLANES.add((int(plane_spec[0]), int(plane_spec[1])))
            scope = _prewarm_scope_digest(
                "gw", kg, int(ns), int(pair_variant), bool(minimax),
                bool(tangential), bool(include_m7), bool(staged_pair),
                plane_spec, fourier_pair, host_tag,
            )
            _register_prewarm_coordination(scope, leaders, my_rank=eff_rank)
        _prewarm_aux_rtc()
    except Exception:  # noqa: BLE001
        pass


def prewarm_fourier_pair(
    mesh,
    n1: int,
    k1: int,
    n2: int,
    k2: int,
    *,
    has_pre_k: bool = False,
    leader_rank: int | None = None,
    _register_coord: bool = True,
) -> None:
    """Best-effort background NVRTC precompile of a LocalFourierPlan cuBLASDx pair (CUDA-only)."""
    try:
        from ffi.common import ffi_loader
        from ffi.gate import device_vendor, mesh_ffi_platform
        if mesh is not None:
            if mesh_ffi_platform(mesh) != "CUDA":
                return
        elif device_vendor(jax.devices()[0]) != "cuda":
            return
        # Validate build attributes and symbol availability BEFORE leader/follower
        # branching so ranks never register a KV wait key when the owner returns early.
        try:
            attrs = pair_build_attrs(wait_prewarm=False)
        except TypeError:
            attrs = pair_build_attrs()
        root, cdir = attrs.get("mathdx_root", ""), attrs.get("cubin_dir", "")
        if not root or not cdir:
            return
        lib = ffi_loader.get_lib("CUDA")
        fn_ex = getattr(lib, "lrx_fourier_plan_prewarm_pair_ex", None) if has_pre_k else None
        fn = None if fn_ex is not None else getattr(lib, "lrx_fourier_plan_prewarm_pair", None)
        if fn_ex is None and fn is None:
            return

        n_proc = int(jax.process_count())
        if n_proc > 1:
            _shared, eff_rank, eff_world, host_tag = _cubin_cache_locality(cdir)
            owner = 0 if leader_rank is None else (int(leader_rank) % eff_world)
            try:
                if eff_rank == owner:
                    stage_nvrtc_headers()
                    dev_obj = _local_mesh_dev(mesh) if mesh is not None else jax.local_devices()[0]
                    dev = int(getattr(dev_obj, "local_hardware_id", 0) or 0)
                    if fn_ex is not None:
                        fn_ex(dev, int(n1), int(k1), int(n2), int(k2), root.encode(), cdir.encode(), 1)
                    else:
                        fn(dev, int(n1), int(k1), int(n2), int(k2), root.encode(), cdir.encode())
            finally:
                if _register_coord:
                    scope = _prewarm_scope_digest(
                        "fourier_pair", int(n1), int(k1), int(n2), int(k2),
                        bool(has_pre_k), int(owner), host_tag)
                    _register_prewarm_coordination(scope, (owner,), my_rank=eff_rank)
            return

        stage_nvrtc_headers()
        dev_obj = _local_mesh_dev(mesh) if mesh is not None else jax.local_devices()[0]
        dev = int(getattr(dev_obj, "local_hardware_id", 0) or 0)
        if fn_ex is not None:
            fn_ex(dev, int(n1), int(k1), int(n2), int(k2), root.encode(), cdir.encode(), 1)
        else:
            fn(dev, int(n1), int(k1), int(n2), int(k2), root.encode(), cdir.encode())
    except Exception:  # noqa: BLE001
        pass


def _frontier_nvme_cache_base() -> Path | None:
    """Writable node-local NVMe base (``BBPATH`` -> ``/mnt/bb/$USER`` -> non-tmpfs ``SLURM_TMPDIR``)."""
    from common.gpu_utils import node_local_nvme_dir
    nvme = node_local_nvme_dir()
    if nvme:
        return Path(nvme) / "lorrax" / "kconv_mathdx"
    return None


def cubin_cache_dir() -> str:
    """Per-user content-addressed disk cache directory for compiled RTC kernels (.cubin / .hsaco)."""
    import os
    from lxkit import user_cache_dir
    explicit = os.environ.get("LORRAX_CACHE_ROOT", "").strip()
    scratch = os.environ.get("SCRATCH", "").strip()
    scratch_ok = bool(scratch and os.path.isdir(scratch) and os.access(scratch, os.W_OK | os.X_OK))
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if explicit or scratch_ok or xdg:
        base = user_cache_dir("kconv_mathdx")
    else:
        nvme = _frontier_nvme_cache_base()
        base = nvme if nvme is not None else user_cache_dir("kconv_mathdx")
    d = str(base / "images")
    prefix = os.environ.get("LORRAX_PREFIX", "").strip()
    if prefix:
        seed_cubin_cache(str(Path(prefix) / "share" / "lorrax" / "cubin_store"), d)
    seed_cubin_cache(str(CUBIN_STORE), d)
    return d


CUBIN_STORE = Path(__file__).resolve().parents[2] / "cubin_store"


@lru_cache(maxsize=None)
def seed_cubin_cache(store: str, cache: str) -> int:
    """Symlink any missing ``.cubin`` / ``.hsaco`` files from ``store`` into ``cache`` atomically; returns count.

    At ``P > 1``, only process rank 0 (or local rank 0 for node-local caches) scans
    ``store`` and populates ``cache`` and publishes a KV-store readiness signal so
    peer ranks skip concurrent ``os.scandir``/``os.symlink``/``os.replace`` storms
    on shared filesystems.
    """
    import hashlib
    import os
    import secrets
    import socket
    import warnings

    n_proc = int(jax.process_count())
    _shared, eff_rank, _eff_world, host_tag = _cubin_cache_locality(cache)
    client = _prewarm_kv_client() if n_proc > 1 else None
    seed_key = None
    if n_proc > 1:
        digest = hashlib.sha256(
            f"{os.path.abspath(store)}|{os.path.abspath(cache)}{host_tag}".encode("utf-8")
        ).hexdigest()[:24]
        seed_key = f"lorrax/ffi/cubin_seed/{digest}/ready"
        if eff_rank != 0:
            if client is not None:
                try:
                    from ffi.common.broadcast import wait_for_key
                    wait_for_key(
                        client, seed_key, _agreement_timeout_ms(),
                        what="kconv cubin cache seed",
                    )
                except Exception as exc:  # noqa: BLE001
                    import logging
                    logging.getLogger(__name__).warning(
                        "[ffi.fft] seed_cubin_cache(%s) KV wait failed: %s",
                        seed_key, exc,
                    )
            return 0

    n = 0
    try:
        try:
            names = [e.name for e in os.scandir(store) if e.name.endswith(RTC_IMAGE_EXTS)]
            os.makedirs(cache, exist_ok=True)
        except OSError:
            return 0
        host = socket.gethostname()
        pid = os.getpid()
        for name in names:
            dst = os.path.join(cache, name)
            if os.path.exists(dst):
                continue
            tmp = f"{dst}.link.{host}.{pid}.{secrets.token_hex(4)}"
            created = False
            try:
                os.symlink(os.path.join(store, name), tmp)
                created = True
                os.replace(tmp, dst)
                created = False
                n += 1
            except OSError as e:
                if created:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                if not os.path.exists(dst):
                    warnings.warn(f"[kconv] cubin store image {name} not linked into {cache}: {e}; "
                                  "it compiles once into the cache instead", RuntimeWarning, stacklevel=2)
    finally:
        if n_proc > 1 and eff_rank == 0 and client is not None and seed_key is not None:
            try:
                client.key_value_set_bytes(seed_key, b"1")
            except Exception:  # noqa: BLE001
                pass
    return n


# ---- the plan (cpu) and XLA backends: one composition, two transform engines ----

#: The host FFTW3-ABI flat-k transform and fused Σ convolution of the plan backend.
FLAT_K_TARGET = "lorrax_mklfft_flat_k"
GW_CONV_TARGET = "lorrax_mklfft_gw_conv"
HOST_KCONV_KMINOR_TARGET = "lorrax_mklfft_kconv_kminor"
HOST_KCONV_KLEAD_TARGET = "lorrax_mklfft_kconv_klead"


# Kernel lessons: the plan backend's host FFTW3-ABI handlers (numbers: sandbox claim ids).
# Over plain JAX: one CrI3 6x6 P4 rank tile (6x6x1 k, 489 x 489 centroids, ns 2) on 128 Milan
#   cores, the Sigma tau convolution 0.16 s against 1.20 s for jnp.fft and the chi0 transform
#   pair 0.34 s against 1.32 s; peak RSS 5.6 against 4.2 GB (3979).
def _host_flat_k(x_flat, kgrid, kind: str, scale: float = 1.0):
    """``scale·FFT^±`` of the leading flat-k axis on the host FFTW3-ABI handler (complex128)."""
    _require_target(FLAT_K_TARGET, "cpu")
    kg = tuple(int(v) for v in kgrid)
    if x_flat.dtype != jnp.complex128:
        raise TypeError(f"the host flat-k transform is complex128 only, got {x_flat.dtype}")
    if int(x_flat.shape[0]) != kg[0] * kg[1] * kg[2]:
        raise ValueError(f"flat-k input leading extent {x_flat.shape[0]} != prod({kg})")
    return jax.ffi.ffi_call(
        FLAT_K_TARGET, jax.ShapeDtypeStruct(x_flat.shape, x_flat.dtype),
        input_output_aliases={0: 0},
    )(x_flat, nkx=np.int64(kg[0]), nky=np.int64(kg[1]), nkz=np.int64(kg[2]),
      forward=np.int64(0 if kind == "ifftn" else 1), scale=np.float64(scale))


def _host_gw_conv_local(kgrid, norm: str | None, mult: float) -> Callable:
    """Rank-local ``fn(G, W) -> sigma`` on the host gw_conv handler (the plan backend):
    ``sigma = fftn(ifftn(G) * ifftn(W)[:, None, :, None, :] * mult)``, all three
    transforms and the product in one chunked call, so the R-space G tile never
    materialises.  ``W`` stays in k space (the plan backend's ``prep`` is the identity)."""
    _require_target(GW_CONV_TARGET, "cpu")
    kg = tuple(int(v) for v in kgrid)
    nk = kg[0] * kg[1] * kg[2]
    attrs = dict(nkx=np.int64(kg[0]), nky=np.int64(kg[1]), nkz=np.int64(kg[2]),
                 scale_i=np.float64(ffi_fft_scale('ifftn', norm, nk)),
                 scale_f=np.float64(ffi_fft_scale('fftn', norm, nk) * float(mult)))

    def _local(g_local, w_local):
        return jax.ffi.ffi_call(GW_CONV_TARGET, jax.ShapeDtypeStruct(g_local.shape, g_local.dtype),
                                input_output_aliases={0: 0})(g_local, w_local, **attrs)
    return _local


# XLA dense DFT GEMM cap by leg key: avoids transpose+FFT+transpose for small nk (measured 2-3.4x on MI250X).
XLA_KDFT_MAX_NK = {"ROCM": 144, "cpu": 144}


def xla_kdft_max_nk() -> int:
    """Dense-DFT cap for ``jax.devices()[0]``'s leg (0 = always ``jnp.fft``)."""
    from lxkit import leg_for_vendor
    from ffi.gate import device_vendor
    leg = leg_for_vendor(device_vendor(jax.devices()[0]))
    return XLA_KDFT_MAX_NK.get(leg.key, 0) if leg is not None else 0


@functools.lru_cache(maxsize=None)
def _kdft_matrix(kg: tuple[int, int, int], kind: str) -> np.ndarray:
    """Unnormalised symmetric flat-k DFT matrix ``F^±`` ``(N_k, N_k)`` (C order, kx slowest)."""
    sign = 1.0 if kind == "ifftn" else -1.0
    F = np.ones((1, 1), np.complex128)
    for n in kg:
        j = np.arange(n)
        F = np.kron(F, np.exp(sign * 2j * np.pi * (np.outer(j, j) % n) / n))
    F.setflags(write=False)
    return F


def _uses_kdft(kgrid, backend: str) -> bool:
    return backend == "xla" and int(np.prod([int(v) for v in kgrid])) <= xla_kdft_max_nk()


def _kdft(x, kgrid, kind: str, *, kminor: bool):
    kg = tuple(int(v) for v in kgrid)
    nk = kg[0] * kg[1] * kg[2]
    F = jnp.asarray(_kdft_matrix(kg, kind), dtype=jnp.result_type(x.dtype, jnp.complex64))
    hi = jax.lax.Precision.HIGHEST
    if kminor:
        return jnp.matmul(x.reshape(-1, nk), F, precision=hi).reshape(x.shape)
    return jnp.matmul(F, x.reshape(nk, -1), precision=hi).reshape(x.shape)


def _kfft(x_flat, kgrid, kind: str, backend: str):
    """Unnormalised leading flat-k transform (plan -> host FFTW3, small XLA -> dense GEMM, else jnp.fft)."""
    if backend == "plan":
        return _host_flat_k(x_flat, kgrid, kind)
    if _uses_kdft(kgrid, backend):
        return _kdft(x_flat, kgrid, kind, kminor=False)
    from common.fft_helpers import local_fftn3, local_ifftn3   # see the import-cycle note
    kg = tuple(int(v) for v in kgrid)
    norm = "forward" if kind == "ifftn" else "backward"          # both unnormalised
    f = local_ifftn3 if kind == "ifftn" else local_fftn3
    return f(x_flat.reshape(kg + tuple(x_flat.shape[1:])), axes=(0, 1, 2), norm=norm).reshape(x_flat.shape)


def _pack_pair_vertices(ns: int, perm_l, phase_l, perm_r, phase_r, vertices=None):
    """Normalize 1..4 pair-convolution vertices into ``(vlist, stacked, pl, phl, pr, phr)``."""
    if vertices is None:
        raw, stacked = [(perm_l, phase_l, perm_r, phase_r)], False
    else:
        raw, stacked = list(vertices), True
        if not 1 <= len(raw) <= 4:
            raise ValueError(f"k-conv pair vertices: expected 1..4 vertex tuples, got {len(raw)}")
    vlist, pls, phls, prs, phrs = [], [], [], [], []
    for pl, phl, pr, phr in raw:
        pl_a = _check_perm(pl, ns, "left")
        pr_a = _check_perm(pr, ns, "right")
        phl_c = np.asarray(phl, np.complex128).reshape(-1)
        phr_c = np.asarray(phr, np.complex128).reshape(-1)
        pls.append(pl_a)
        phls.append(_conv_kpair_phase_codes(phl_c, ns, "left"))
        prs.append(pr_a)
        phrs.append(_conv_kpair_phase_codes(phr_c, ns, "right"))
        vlist.append((pl_a, phl_c, pr_a, phr_c))
    return (vlist, stacked, np.concatenate(pls), np.concatenate(phls),
            np.concatenate(prs), np.concatenate(phrs))


def _pair_ffi_attrs(kg, scale, pl, phl, pr, phr, build_attrs: dict, **extra) -> dict:
    return _kgrid_attrs(kg, scale=np.float64(scale), perm_l=pl, phase_l=phl,
                        perm_r=pr, phase_r=phr, **extra, **build_attrs)


def _pair_tail_multi(P_l, P_r, kgrid, vlist, scale, backend, *,
                     close_conj: bool = False, equal_windows: bool = False,
                     q_sel=None, stacked: bool = False):
    """Multi-vertex / conj-closure / equal-windows / q-selected pair convolution tail."""
    ns = int(P_l.shape[1])
    I_r = _kfft(P_l if equal_windows else P_r, kgrid, "ifftn", backend)
    I_l = jnp.conj(I_r) if equal_windows else jnp.conj(_kfft(P_l, kgrid, "ifftn", backend))
    q_arr = None if q_sel is None else jnp.asarray(q_sel, dtype=jnp.int32)
    outs = []
    for pl, phl, pr, phr in vlist:
        Z = 0
        for a in range(ns):
            for b in range(ns):
                w = complex(phl[a]) * complex(phr[b])
                Z = Z + w * I_l[:, a, ..., b] * I_r[:, int(pl[a]), ..., int(pr[b])]
        if close_conj:
            Z = (2.0 * jnp.real(Z)).astype(Z.dtype)
        U = _kfft(Z, kgrid, "fftn", backend) * scale
        if q_arr is not None:
            U = jnp.take(U, q_arr, axis=0)
        outs.append(U)
    return jnp.stack(outs, axis=0) if stacked else outs[0]


def _parent_open_spin(D, tables, right: bool):
    """The typed parent load of every full-k child: ``(nk, ns, mu, nu, ns)``.

    The same map as the mathdx kernel's load: umklapp phases of both
    endpoints, antiunitary conjugation, then ``P = conj(Σ_cd coef·T(D_cd))``.
    """
    irr, sym, left, rightp, L, R, q, trs, coef_l, coef_r = tables
    ns = int(D.shape[1])
    coef = (coef_r if right else coef_l).reshape(-1, ns, ns, ns, ns)   # (k, a, b, c, e)
    lm = jnp.take(left, sym, axis=0)                                    # (k, mu)
    rn = jnp.take(rightp, sym, axis=0)                                  # (k, nu)
    qp = jnp.take(q, irr, axis=0)                                       # (k, 3)
    pl = jnp.exp(2j * jnp.pi * jnp.einsum('ki,kmi->km', qp, jnp.take(L, sym, axis=0)))
    pr = jnp.exp(-2j * jnp.pi * jnp.einsum('ki,kni->kn', qp, jnp.take(R, sym, axis=0)))
    G = jnp.take(D, irr, axis=0)                                        # (k, c, mu, e, nu)
    G = jnp.take_along_axis(G, lm[:, None, :, None, None], axis=2)
    G = jnp.take_along_axis(G, rn[:, None, None, None, :], axis=4)
    V = pl[:, None, :, None, None] * G * pr[:, None, None, None, :]
    V = jnp.where((trs != 0)[:, None, None, None, None], jnp.conj(V), V)
    return jnp.conj(jnp.einsum('kabce,kcmen->kamnb', coef, V))   # spin axes 1 and -1


def pair_resident_refusal(kgrid, *, optin=None, n_vtx: int = 1) -> str:
    """Why modes 0/1/6 need the staged route; same ``(2 + n_vtx)``-bank rule as CUDA.

    The decision changes execution only. The staged route uses the existing
    k-axis transform factory on each complete-P spatial tile, never a full-spin
    unfolded bank. Both routes have O(nk log(nk) mu nu / P) work and O(nk mu nu / P)
    scratch for bounded spin dimension (2/4); no new vendor or driver route.
    """
    kg = _check_kgrid(kgrid, "mathdx")
    have = _optin_smem_bytes() if optin is None else int(optin)
    need = (2 + int(n_vtx)) * 16 * (int(np.prod(kg)) | 1)
    if have is None:
        return "no CUDA driver to read the opt-in shared memory"
    why = f"resident pair row needs {need} B > {have} B opt-in shared memory" if need > have else ""
    if why:
        from ffi.gate import announce_once
        announce_once(("kconv", "pair-staged", kg, have, int(n_vtx)),
                      f"[kconv] pair convolution -> staged spin/spatial tiles through the native k-axis FFT: {why}; "
                      "scratch columns<=2048, no full-spin unfolded banks", scope="rank0")
    return why


def _stream_pair_components(kgrid, ns, perm_l, phase_l, perm_r, phase_r,
                            scale, left, right, shape, fft, ifft, *,
                            close_conj: bool = False, equal_windows: bool = False):
    """Sum open-spin components with only scalar-spin k tiles live.

    ``left(a,b)``/``right(a,b)`` return (nk,mu,nu); their typed load owns
    symmetry, conjugation and phases. A loop keeps XLA from constructing
    the ns² full-k transform banks which the resident kernel avoids.
    """
    pl = jnp.asarray(_check_perm(perm_l, ns, "left"))
    pr = jnp.asarray(_check_perm(perm_r, ns, "right"))
    phl = jnp.asarray(np.asarray(phase_l, np.complex128).reshape(ns))
    phr = jnp.asarray(np.asarray(phase_r, np.complex128).reshape(ns))

    def add(i, total):
        a, b = i // ns, i % ns
        # Seal counter-indexed loads against post-loop-write rematerialization.
        L = jax.lax.optimization_barrier(left(a, b))
        il = ifft(L)
        if equal_windows:
            same = (pl[a] == a) & (pr[b] == b)
            R = jax.lax.optimization_barrier(right(pl[a], pr[b]))
            ir = jnp.where(same, il, ifft(R))
        else:
            R = jax.lax.optimization_barrier(right(pl[a], pr[b]))
            ir = ifft(R)
        weight = jax.lax.optimization_barrier(phl[a] * phr[b])
        return total + weight * jnp.conj(il) * ir

    z = jax.lax.fori_loop(0, ns * ns, add, jnp.zeros(shape, jnp.complex128), unroll=False)
    if close_conj:
        z = (2.0 * jnp.real(z)).astype(z.dtype)
    return fft(z) * scale


def _staged_pair_ffts(mesh, kgrid):
    """Existing NVIDIA k-box/CPU transform factories, with unnormalized transforms."""
    return (make_local_kfft_klead(mesh, kgrid, kind="fftn", norm="backward"),
            make_local_kfft_klead(mesh, kgrid, kind="ifftn", norm="forward"))


def _parent_spin_component(D, tables, right, a, b, mu_start=0, mu_size=None, nu_start=0, nu_size=None):
    """One component of _parent_open_spin, without its ns² full-k bank."""
    irr, sym, left, rightp, L, R, q, trs, coef_l, coef_r = tables
    ns = int(D.shape[1])
    coef = (coef_r if right else coef_l).reshape(-1, ns, ns, ns, ns)
    mu_size = int(D.shape[2]) if mu_size is None else int(mu_size)
    nu_size = int(D.shape[4]) if nu_size is None else int(nu_size)
    lm = jax.lax.dynamic_slice_in_dim(jnp.take(left, sym, axis=0), mu_start, mu_size, axis=1)
    rn = jax.lax.dynamic_slice_in_dim(jnp.take(rightp, sym, axis=0), nu_start, nu_size, axis=1)
    Lv = jax.lax.dynamic_slice_in_dim(jnp.take(L, sym, axis=0), mu_start, mu_size, axis=1)
    Rv = jax.lax.dynamic_slice_in_dim(jnp.take(R, sym, axis=0), nu_start, nu_size, axis=1)
    qp = jnp.take(q, irr, axis=0)
    pl = jnp.exp(2j * jnp.pi * jnp.einsum('ki,kmi->km', qp, Lv))
    pr = jnp.exp(-2j * jnp.pi * jnp.einsum('ki,kni->kn', qp, Rv))

    def add(i, total):
        c, e = i // ns, i % ns
        # One gather of the requested spatial tile. Taking all k rows before
        # slicing endpoints would secretly rebuild the full scalar-spin bank.
        G = D[irr[:, None, None], c, lm[:, :, None], e, rn[:, None, :]]
        G = jax.lax.optimization_barrier(G)
        V = pl[:, :, None] * G * pr[:, None, :]
        V = jnp.where((trs != 0)[:, None, None], jnp.conj(V), V)
        w = jax.lax.optimization_barrier(coef[:, a, b, c, e])
        return total + w[:, None, None] * V

    out = jax.lax.fori_loop(0, ns * ns, add,
                           jnp.zeros((irr.shape[0], mu_size, nu_size), D.dtype),
                           unroll=False)
    return jnp.conj(out)


def _stream_pair_tiles(kgrid, ns, perm_l, phase_l, perm_r, phase_r,
                       scale, left, right, shape, fft, ifft, *,
                       close_conj: bool = False, equal_windows: bool = False, q_sel=None):
    """Complete-P output, with <=2048 spatial columns of scalar-spin scratch."""
    nk, mu, nu = shape
    mt, nt = min(mu, 32), min(nu, 64)
    nm, nn = (mu + mt - 1) // mt, (nu + nt - 1) // nt
    q_arr = None if q_sel is None else jnp.asarray(q_sel, dtype=jnp.int32)
    out_q = nk if q_arr is None else int(q_arr.shape[0])

    def tile(i, out):
        m = jax.lax.optimization_barrier(jnp.minimum((i // nn) * mt, mu - mt))
        n = jax.lax.optimization_barrier(jnp.minimum((i % nn) * nt, nu - nt))
        value = _stream_pair_components(
            kgrid, ns, perm_l, phase_l, perm_r, phase_r, scale,
            lambda a, b: left(a, b, m, mt, n, nt),
            lambda a, b: right(a, b, m, mt, n, nt),
            (nk, mt, nt), fft, ifft, close_conj=close_conj, equal_windows=equal_windows)
        if q_arr is not None:
            value = jnp.take(value, q_arr, axis=0)
        return jax.lax.dynamic_update_slice(out, value, (0, m, n))

    return jax.lax.fori_loop(0, nm * nn, tile, jnp.zeros((out_q, mu, nu), jnp.complex128), unroll=False)


def _staged_kparent(mesh, kgrid, ns, vlist, scale, *, close_conj=False, equal_windows=False,
                    q_sel=None, stacked=False):
    fft, ifft = _staged_pair_ffts(mesh, kgrid)

    def apply(D_l, D_r, tables, q_rows=None):
        _check_parent_operands(D_l, D_r, ns)
        qs = q_sel if q_rows is None else q_rows
        outs = []
        for pl, phl, pr, phr in vlist:
            outs.append(_stream_pair_tiles(
                kgrid, ns, pl, phl, pr, phr, scale,
                lambda a, b, m, mt, n, nt: _parent_spin_component(D_l, tables, False, a, b, m, mt, n, nt),
                lambda a, b, m, mt, n, nt: _parent_spin_component(
                    D_l if equal_windows else D_r, tables, not equal_windows, a, b, m, mt, n, nt),
                (int(np.prod(kgrid)), int(D_l.shape[2]), int(D_l.shape[4])), fft, ifft,
                close_conj=close_conj, equal_windows=equal_windows, q_sel=qs))
        return jnp.stack(outs, axis=0) if stacked else outs[0]
    return apply


# ---- the router's pair-convolution factories --------------------------------

# Kernel lessons: the zeta-fit pair convolution and plane FFT, modes 0, 1, 6 and 10 (numbers:
# sandbox claim ids).
# Over plain JAX: mode 10 against run concat + jnp.fft.fftn, 1.49-2.33x, production planes 54^2
#   1.69x and 80^2 1.53x (2749), zeta charge loop -18.7% / -20.6% (2750); mode 6 (Bloch phase and
#   L/R split on load) against the XLA moveaxis/phase/split + mode 1, route-G device time -30.7%
#   (2704).
# Paid: mode 10 at 512 threads, 80^2 3.26 -> 2.60 ms; its cp.async gather 1.11-1.37x (2785).
# Did not pay: mode 1's typed parent load, 0.84-0.95x of XLA at VI3 12x12x1, 1.2-1.9x on TaAs
#   (2650); a DFT GEMM on a full axis, never faster than cuFFT (2748); the CUDA leg on FFT-only
#   plans, 1.20-1.33x slower than the XLA leg (2786); plan supports for density, mtxel and the
#   zeta cylinder, <= 2% of FFT time (2785); one plane per block at N <= 40 (2749).
# Decides it: HBM passes (mode 10 writes each plane once; route G runs at 64% of HBM) until
#   residency binds: mode 6 at Fe 8^3 is 1 block per SM with 62% excess bank wavefronts (2796).
def make_fused_conv_kpair(
    mesh: Mesh,
    kgrid: tuple[int, int, int],
    *,
    perm_l,
    phase_l,
    perm_r,
    phase_r,
    norm: str | None = "forward",
    mult: float = 1.0,
) -> Callable:
    """ISDF CCT/ZCT post-pair convolution ``fn(A, B) -> U`` on ``(nkx,nky,nkz,ns,col,mu,ns)`` c128."""
    ns = int(np.asarray(perm_l).size)
    kg = tuple(int(v) for v in kgrid)
    nk = kg[0] * kg[1] * kg[2]
    scale = conv_kpair_scale(norm, nk, mult)
    vlist, _, pl_a, phl_a, pr_a, phr_a = _pack_pair_vertices(ns, perm_l, phase_l, perm_r, phase_r)
    backend = kconv_backend(mesh, kgrid)
    if backend == "mathdx" and pair_resident_refusal(kgrid):
        fft, ifft = _staged_pair_ffts(mesh, kgrid)

        def _staged(A, B):
            _check_pair_operands(A, B, kg, ns)
            Af, Bf = A.reshape((nk,) + A.shape[3:]), B.reshape((nk,) + B.shape[3:])

            def component(X, a, b, m, mt, n, nt):
                return jax.lax.dynamic_slice(X, (0, a, m, n, b), (nk, 1, mt, nt, 1))[:, 0, :, :, 0]
            U = _stream_pair_tiles(
                kgrid, ns, perm_l, phase_l, perm_r, phase_r, scale,
                lambda a, b, m, mt, n, nt: component(Af, a, b, m, mt, n, nt),
                lambda a, b, m, mt, n, nt: component(Bf, a, b, m, mt, n, nt),
                (nk,) + A.shape[4:6], fft, ifft)
            return U.reshape(A.shape[:3] + A.shape[4:6])
        return _staged
    if backend == "mathdx":
        _require_target(KCONV_PAIR_TARGET, "CUDA")
        attrs = _pair_ffi_attrs(_check_kgrid(kgrid, "mathdx"), scale, pl_a, phl_a, pr_a, phr_a, _mathdx_common())

        def _mathdx(A, B):
            _check_pair_operands(A, B, kg, ns)
            out = jax.ShapeDtypeStruct(A.shape[:3] + A.shape[4:6], A.dtype)
            return jax.ffi.ffi_call(KCONV_PAIR_TARGET, out)(A, B, **attrs)
        return _mathdx

    def _xla(A, B):
        _check_pair_operands(A, B, kg, ns)
        U = _pair_tail_multi(A.reshape((nk,) + A.shape[3:]), B.reshape((nk,) + B.shape[3:]),
                             kg, vlist, scale, backend)
        return U.reshape(A.shape[:3] + A.shape[4:6])
    return _xla


def make_fused_conv_kparent(mesh, kgrid, ns, trailing_shape, *,
                            perm_l=None, phase_l=None, perm_r=None, phase_r=None,
                            centroid_major=False, close_conj: bool = False,
                            equal_windows: bool = False, q_sel=None, vertices=None) -> Callable:
    """ISDF parent-load pair convolution ``fn(D_l, D_r, tables, q_rows=None) -> U``."""
    del trailing_shape
    ns = int(ns)
    kg = tuple(int(v) for v in kgrid)
    nk = kg[0] * kg[1] * kg[2]
    scale = conv_kpair_scale("forward", nk, 1.0)
    close_conj, equal_windows = bool(close_conj), bool(equal_windows)
    vlist, stacked, pl_all, phl_all, pr_all, phr_all = _pack_pair_vertices(
        ns, perm_l, phase_l, perm_r, phase_r, vertices=vertices)
    n_vtx = len(vlist)
    q_static = None if q_sel is None else np.asarray(q_sel, dtype=np.int32).reshape(-1)
    backend = kconv_backend(mesh, kgrid)
    if backend == "mathdx" and pair_resident_refusal(kgrid, n_vtx=n_vtx):
        return _staged_kparent(mesh, kgrid, ns, vlist, scale,
                               close_conj=close_conj, equal_windows=equal_windows,
                               q_sel=q_static, stacked=stacked)
    if backend == "mathdx":
        _require_target(KCONV_PARENT_TARGET, "CUDA")
        pair_variant = (int(close_conj) | (2 if equal_windows else 0)
                        | ((n_vtx - 1) << 2) | (16 if (q_static is not None or close_conj) else 0))
        if not _prewarm_scope_active(kg):
            _prewarm_mathdx(mesh, "grid", 1, *kg, ns, pair_variant)
        cm = int(bool(centroid_major)) | (2 if close_conj else 0) | (4 if equal_windows else 0)
        attrs = _pair_ffi_attrs(kg, scale, pl_all, phl_all, pr_all, phr_all, _mathdx_common(),
                                centroid_major=np.int64(cm))
        layout = (0, 4, 3, 2, 1) if centroid_major else None

        def _mathdx(D_l, D_r, tables, q_rows=None):
            _check_parent_operands(D_l, D_r, ns)
            qs = q_static if q_rows is None else q_rows
            extra = () if qs is None else (jnp.asarray(qs, dtype=jnp.int32),)
            n_q = nk if qs is None else int(np.asarray(qs).shape[0] if isinstance(qs, np.ndarray) else qs.shape[0])
            shape = ((n_vtx, n_q, D_l.shape[2], D_l.shape[4]) if stacked
                     else (n_q, D_l.shape[2], D_l.shape[4]))
            return jax.ffi.ffi_call(
                KCONV_PARENT_TARGET, jax.ShapeDtypeStruct(shape, D_l.dtype),
                input_layouts=(layout, layout, *(None for _ in tables), *(None for _ in extra)),
            )(D_l, D_r, *tables, *extra, **attrs)
        return _mathdx

    if q_static is None and not stacked:
        target = rocm_parent_target(mesh, kgrid, ns, close_conj=close_conj, equal_windows=equal_windows)
        if target is not None:
            fn_rocm = _kdft_parent_fn(target, kgrid, ns, *vlist[0], scale, centroid_major,
                                      close_conj=close_conj, equal_windows=equal_windows)

            def _rocm_wrap(D_l, D_r, tables, q_rows=None):
                u = fn_rocm(D_l, D_r, tables)
                return u if q_rows is None else jnp.take(u, jnp.asarray(q_rows, dtype=jnp.int32), axis=0)
            return _rocm_wrap

    def _xla(D_l, D_r, tables, q_rows=None):
        _check_parent_operands(D_l, D_r, ns)
        Pl = _parent_open_spin(D_l, tables, False)
        Pr = Pl if equal_windows else _parent_open_spin(D_r, tables, True)
        return _pair_tail_multi(Pl, Pr, kgrid, vlist, scale, backend,
                                close_conj=close_conj, equal_windows=equal_windows,
                                q_sel=q_static if q_rows is None else q_rows, stacked=stacked)
    return _xla


def _kdft_parent_fn(target, kgrid, ns, perm_l, phase_l, perm_r, phase_r, scale, centroid_major,
                    *, close_conj: bool = False, equal_windows: bool = False) -> Callable:
    """ROCM mode-1 call of :func:`make_fused_conv_kparent`."""
    kg = tuple(int(v) for v in kgrid)
    nk = kg[0] * kg[1] * kg[2]
    _, _, pl, phl, pr, phr = _pack_pair_vertices(ns, perm_l, phase_l, perm_r, phase_r)
    extra = dict(conj_close=np.int64(1)) if close_conj else {}
    cm_attr = int(bool(centroid_major)) | (4 if equal_windows else 0)
    attrs = _pair_ffi_attrs(kg, scale, pl, phl, pr, phr, dict(cubin_dir=cubin_cache_dir()),
                            centroid_major=np.int64(cm_attr), **extra)
    layout = (0, 4, 3, 2, 1) if centroid_major else None

    def _kdft(D_l, D_r, tables):
        _check_parent_operands(D_l, D_r, ns)
        out = jax.ShapeDtypeStruct((nk, D_l.shape[2], D_l.shape[4]), D_l.dtype)
        return jax.ffi.ffi_call(target, out, input_layouts=(layout, layout, *(None for _ in tables)))(
            D_l, D_r, *tables, **attrs)
    return _kdft


def make_fused_conv_kplane(mesh, kgrid, ns, *, perm_l=None, phase_l=None, perm_r=None, phase_r=None,
                           close_conj: bool = False, equal_windows: bool = False,
                           q_sel=None, vertices=None) -> Callable:
    """Route-G pair convolution ``fn(D, F) -> U`` read from the D-plane FFT output."""
    ns = int(ns)
    kg = tuple(int(v) for v in kgrid)
    nk = kg[0] * kg[1] * kg[2]
    scale = conv_kpair_scale("forward", nk, 1.0)
    close_conj, equal_windows = bool(close_conj), bool(equal_windows)
    vlist, stacked, pl_all, phl_all, pr_all, phr_all = _pack_pair_vertices(
        ns, perm_l, phase_l, perm_r, phase_r, vertices=vertices)
    n_vtx = len(vlist)
    q_static = None if q_sel is None else np.asarray(q_sel, dtype=np.int32).reshape(-1)
    n_q = nk if q_static is None else int(q_static.size)
    backend = kconv_backend(mesh, kgrid)
    if backend == "mathdx" and pair_resident_refusal(kgrid, n_vtx=n_vtx):
        fft, ifft = _staged_pair_ffts(mesh, kgrid)

        def _staged(D, F):
            c = _check_plane_operands(D, F, nk, ns, equal_windows=equal_windows)

            def component(a, b, offset, m, mt, n, nt):
                cols = n + jnp.arange(nt)
                gv, pv = cols // D.shape[5], cols % D.shape[5]
                rows = offset + m + jnp.arange(mt)
                X = D[jnp.arange(nk)[:, None, None], gv[None, None, :], a,
                      rows[None, :, None], b, pv[None, None, :]]
                return jnp.conj(X * F[:, gv, pv][:, None, :])
            r_off = 0 if equal_windows else c
            outs = [_stream_pair_tiles(
                kgrid, ns, pl, phl, pr, phr, scale,
                lambda a, b, m, mt, n, nt: component(a, b, 0, m, mt, n, nt),
                lambda a, b, m, mt, n, nt: component(a, b, r_off, m, mt, n, nt),
                (nk, c, D.shape[1] * D.shape[5]), fft, ifft,
                close_conj=close_conj, equal_windows=equal_windows, q_sel=q_static)
                for pl, phl, pr, phr in vlist]
            return jnp.stack(outs, axis=0) if stacked else outs[0]
        return _staged

    native_target = None
    is_rocm_plane = False
    if backend == "mathdx":
        _require_target(KCONV_PLANE_TARGET, "CUDA")
        pair_variant = (int(close_conj) | (2 if equal_windows else 0)
                        | ((n_vtx - 1) << 2) | (16 if (q_static is not None or close_conj) else 0))
        if not _prewarm_scope_active(kg):
            _prewarm_mathdx(mesh, "grid", 6, *kg, ns, pair_variant)
        native_target, build_attrs = KCONV_PLANE_TARGET, _mathdx_common()
    elif not stacked:
        target = rocm_plane_target(mesh, kgrid, ns, close_conj=close_conj, equal_windows=equal_windows)
        if target is not None:
            native_target = target
            build_attrs = dict(cubin_dir=cubin_cache_dir(),
                               **({"conj_close": np.int64(1)} if close_conj else {}))
            is_rocm_plane = True
    if native_target is not None:
        attrs = _pair_ffi_attrs(kg, scale, pl_all, phl_all, pr_all, phr_all, build_attrs)

        def _native(D, F):
            c = _check_plane_operands(D, F, nk, ns, equal_windows=equal_windows)
            if is_rocm_plane:
                shape = (nk, c, D.shape[1] * D.shape[5])
                out = jax.ffi.ffi_call(native_target, jax.ShapeDtypeStruct(shape, D.dtype))(D, F, **attrs)
                return out if q_static is None else jnp.take(out, jnp.asarray(q_static, dtype=jnp.int32), axis=0)
            shape = ((n_vtx, n_q, c, D.shape[1] * D.shape[5]) if stacked
                     else (n_q, c, D.shape[1] * D.shape[5]))
            if close_conj:
                q_buf = jnp.empty((0,), jnp.int32) if q_static is None else jnp.asarray(q_static, dtype=jnp.int32)
                extra = (q_buf, jnp.ones((1,), jnp.int32))
            elif q_static is not None:
                extra = (jnp.asarray(q_static, dtype=jnp.int32),)
            else:
                extra = ()
            return jax.ffi.ffi_call(native_target, jax.ShapeDtypeStruct(shape, D.dtype))(D, F, *extra, **attrs)
        return _native

    def _xla(D, F):
        c = _check_plane_operands(D, F, nk, ns, equal_windows=equal_windows)
        X = jnp.moveaxis(D * F[:, :, None, None, None, :], 1, 4)    # (k, a, c_dim, b, g, p)
        X = jnp.conj(jnp.moveaxis(X.reshape(nk, ns, int(D.shape[3]), ns, -1), 3, 4))
        Xl = X[:, :, :c]
        return _pair_tail_multi(Xl, Xl if equal_windows else X[:, :, c:], kgrid, vlist, scale, backend,
                                close_conj=close_conj, equal_windows=equal_windows,
                                q_sel=q_static, stacked=stacked)
    return _xla


def _check_plane_operands(D, F, nk: int, ns: int, *, equal_windows: bool = False) -> int:
    if (D.ndim != 6 or F.ndim != 3 or D.dtype != jnp.complex128 or F.dtype != jnp.complex128
            or int(D.shape[0]) != nk or int(D.shape[2]) != ns or int(D.shape[4]) != ns
            or (not equal_windows and int(D.shape[3]) % 2)
            or tuple(F.shape) != (nk, D.shape[1], D.shape[5])):
        raise ValueError(
            f"k-conv plane expects c128 D (nk={nk}, g, ns={ns}, {'c' if equal_windows else '2c'}, ns, p) "
            f"and F (nk, g, p); got {D.shape} {D.dtype} / {F.shape} {F.dtype}")
    return int(D.shape[3]) if equal_windows else int(D.shape[3]) // 2


def _check_pair_operands(A, B, kg, ns) -> None:
    if A.dtype != jnp.complex128 or B.dtype != jnp.complex128:
        raise TypeError(f"k-conv pair is complex128 only; got {A.dtype}/{B.dtype}")
    if A.ndim != 7 or A.shape != B.shape or tuple(int(v) for v in A.shape[:3]) != kg \
            or int(A.shape[3]) != ns or int(A.shape[6]) != ns:
        raise ValueError(
            f"k-conv pair expects equal (nkx,nky,nkz,ns,col,mu,ns) operands with "
            f"k-grid {kg}, ns={ns}; got {A.shape}/{B.shape}")


def _check_parent_operands(D_l, D_r, ns) -> None:
    if (D_l.ndim != 5 or D_l.shape != D_r.shape or D_l.shape[1] != ns or D_l.shape[3] != ns
            or D_l.dtype != jnp.complex128 or D_r.dtype != jnp.complex128):
        raise ValueError("k-conv parent requires matching c128 (parent,ns,mu,ns,nu) operands")


# ===========================================================================
# THE k-CONVOLUTION ROUTER — stored-kernel convolutions and k-axis transforms
# ===========================================================================
# Same routing as the pair family above: CUDA -> nvidia-mathdx (modes 2-5 of
# cpp/cufft/kconv_mathdx_cuda_ffi.cc), cpu -> the plan backend, other -> XLA.
# The k axis is either LEADING (the Σ/COHSEX dot layout, flat k first)
# or MINOR (the BSE ring layout, the three k axes last); a caller asks for the
# factory that matches the tile it holds, and never transposes to reach another.
#
#     make_kconv_klead   Σ, COHSEX   U = mult·fftn(ifftn(T)·ifftn(W)[:,None,:,None,:])
#     make_kconv_kminor  BSE rung    U = mult·fftn_k(ifftn_k(X)·K_R)   (K_R already R space)
#     make_kfft_klead    flat-k      Y = fftn|ifftn over the leading k axis
#     make_kfft_kminor   BSE         Y = fftn|ifftn over the three trailing k axes
#
# The *_local variants are the same callables for code already inside a
# shard_map (which cannot nest); the plain ones wrap their own.

class KConvStored(NamedTuple):
    """A stored-kernel k-leading convolution, split at its one W-only seam.

    ``prep(W) -> W_prep`` is everything that depends on W alone, paid once per
    W; ``apply(T, W_prep) -> U`` is the rest, paid per T.  ``W_prep`` is the
    R-space form: pass it only to the ``apply`` of the same pair.
    """
    prep: Callable
    apply: Callable


def _rows_kfft_call(target, x2, kg, *, forward: bool, scale: float, build_attrs: dict):
    attrs = _kgrid_attrs(kg, scale=np.float64(scale), forward=np.int64(1 if forward else 0), **build_attrs)
    return jax.ffi.ffi_call(target, jax.ShapeDtypeStruct(x2.shape, x2.dtype),
                            input_output_aliases={0: 0})(x2, **attrs)


def _check_complex(*xs):
    """Require all operands complex128 or all complex64 (never casts)."""
    dts = {jnp.dtype(x.dtype) for x in xs}
    if len(dts) != 1 or dts.pop() not in (jnp.dtype(jnp.complex128), jnp.dtype(jnp.complex64)):
        raise TypeError(f"the k-convolution router takes all-complex128 or all-complex64 "
                        f"operands; got {[str(x.dtype) for x in xs]} (it never casts)")


def _check_vr_dtype(v_r, label: str) -> None:
    if jnp.dtype(v_r.dtype) not in (jnp.dtype(jnp.complex128), jnp.dtype(jnp.float64)):
        raise TypeError(f"{label} expects V_R complex128 or float64, got {v_r.dtype}")


def _check_kminor_axes(x, kg) -> None:
    if tuple(int(v) for v in x.shape[-3:]) != kg:
        raise ValueError(f"k-minor transform expects trailing k axes {kg}; got {x.shape}")


def _check_fft_kind(kind: str) -> None:
    if kind not in ("ifftn", "fftn"):
        raise ValueError(f"kind must be 'ifftn' or 'fftn', got {kind!r}")


def _resolve_rows_target(mesh: Mesh, kg, *, backend: str, cuda_target: str, rocm_factory: str):
    """Return ``(target, build_attrs)`` for CUDA mathdx or ROCM kdft rows/conv, else ``(None, None)``."""
    if backend == "mathdx":
        _require_target(cuda_target, "CUDA")
        return cuda_target, _mathdx_common()
    target = rocm_klead_target(mesh, kg, rocm_factory)
    if target is not None:
        return target, dict(cubin_dir=cubin_cache_dir())
    return None, None


def make_local_kfft_klead(mesh: Mesh, kgrid, *, kind: str, norm: str | None) -> Callable:
    """Rank-local ``fn(X) -> Y`` over the LEADING flat-k axis of ``X (nk, *trail)``."""
    _check_fft_kind(kind)
    backend = kconv_backend(mesh, kgrid)
    kg = _check_kgrid(kgrid, backend)
    nk = kg[0] * kg[1] * kg[2]
    scale = ffi_fft_scale(kind, norm, nk)
    if nk == 1:
        def _gamma(x):
            _check_complex(x)
            if x.ndim < 1 or int(x.shape[0]) != 1:
                raise ValueError(f"k-leading transform expects leading axis nk=1; got {x.shape}")
            return x
        return _gamma
    if backend == "plan":
        return lambda x: _host_flat_k(x, kg, kind, scale)
    target, build_attrs = _resolve_rows_target(mesh, kg, backend=backend,
                                               cuda_target=KFFT_KLEAD_TARGET, rocm_factory="kfft_klead")
    if target is not None:
        def _native(x):
            _check_complex(x)
            return _rows_kfft_call(target, x.reshape(nk, -1), kg, forward=kind == "fftn",
                                   scale=scale, build_attrs=build_attrs).reshape(x.shape)
        return _native

    def _xla(x):
        _check_complex(x)
        return _kfft(x, kg, kind, "xla") * scale
    return _xla


def make_local_kfft_kminor(mesh: Mesh, kgrid, *, kind: str, norm: str | None) -> Callable:
    """Rank-local ``fn(X) -> Y`` over the three TRAILING k axes of ``X (..., nkx, nky, nkz)``."""
    _check_fft_kind(kind)
    backend = kconv_backend(mesh, kgrid, kminor=True)
    kg = _check_kgrid(kgrid, backend)
    nk = kg[0] * kg[1] * kg[2]
    scale = ffi_fft_scale(kind, norm, nk)
    if nk == 1:
        def _gamma(x):
            _check_complex(x)
            _check_kminor_axes(x, kg)
            return x
        return _gamma
    target, build_attrs = _resolve_rows_target(mesh, kg, backend=backend,
                                               cuda_target=KFFT_KMINOR_TARGET, rocm_factory="kfft_kminor")
    if target is not None:
        def _native(x):
            _check_complex(x)
            _check_kminor_axes(x, kg)
            return _rows_kfft_call(target, x.reshape(-1, nk), kg, forward=kind == "fftn",
                                   scale=scale, build_attrs=build_attrs).reshape(x.shape)
        return _native

    def _kminor(x):
        _check_complex(x)
        _check_kminor_axes(x, kg)
        if _uses_kdft(kg, backend):
            return _kdft(x, kg, kind, kminor=True) * scale
        return (_kfft(x.reshape(-1, nk).T, kg, kind, backend) * scale).T.reshape(x.shape)
    return _kminor


def live_row_mask(live, n_rows: int, per_row: int = 1):
    """The mask of a padded pass's live rows: ``live`` (int32 [2]) is ``[lo, hi)`` in rows of
    ``per_row`` entries; an axis of ``n_rows * per_row`` entries.  The mathdx kconv calls take ``live``
    as an optional last operand, skip the rest and store them as zeros (mode 11: add nothing);
    the XLA compositions zero them with this."""
    r = jnp.arange(n_rows * per_row) // per_row
    return (r >= live[0]) & (r < live[1])


def _sharded(local, mesh, in_specs, out_spec):
    from jax import shard_map
    return shard_map(local, mesh=mesh, in_specs=in_specs, out_specs=out_spec,
                     check_vma=False)


def make_kfft_klead(mesh: Mesh, kgrid, spec: P, *, kind: str, norm: str | None) -> Callable:
    """Sharded ``fn(X) -> Y`` over the leading flat-k axis; ``spec`` is the 3-D-form spec."""
    flat = validate_flat_spec(spec, "the input")
    return _sharded(make_local_kfft_klead(mesh, kgrid, kind=kind, norm=norm),
                    mesh, (flat,), flat)


def make_kfft_kminor(mesh: Mesh, kgrid, spec: P, *, kind: str, norm: str | None) -> Callable:
    """Sharded ``fn(X) -> Y`` over the three trailing k axes; they must be replicated."""
    axes = tuple(spec)
    if len(axes) < 3 or any(a is not None for a in axes[-3:]):
        raise ValueError(f"k-minor transform needs the three trailing k axes replicated; got {spec}")
    return _sharded(make_local_kfft_kminor(mesh, kgrid, kind=kind, norm=norm),
                    mesh, (spec,), spec)



def plane_fft_split(n: int, *, allow_noncoprime: bool = False) -> tuple[int, int] | None:
    """The 2-factor split ``n = n1·n2`` mode 10 transforms an axis of ``n`` points as.

    Prefers the most balanced coprime Good-Thomas split ``n1 >= n2 >= 2`` with
    ``n1 <= KCONV_AXIS_MAX`` (zero twiddles); else, when ``allow_noncoprime=True``
    (CUDA & ROCm mode 10 Cooley-Tukey) and ``n > 16``, the most balanced composite split
    ``n = n1·n2`` with ``2 <= n2 <= n1 <= KCONV_AXIS_MAX`` (splitting ``32 = 8x4`` for full
    wavefront occupancy and covering prime powers ``64 = 8x8``, ``81 = 9x9``, ``125 = 25x5``,
    ``128 = 16x8`` and supercell grids up to ``40^2``); else ``(n, 1)`` for
    ``2 <= n <= KCONV_AXIS_MAX``.
    """
    n = int(n)
    best = None
    for n1 in range(2, min(n, KCONV_AXIS_MAX + 1)):
        n2 = n // n1
        if n % n1 == 0 and 2 <= n2 <= n1 and math.gcd(n1, n2) == 1 and (best is None or n1 < best[0]):
            best = (n1, n2)
    if best is None and allow_noncoprime and n > 16:
        for n1 in range(2, min(n, KCONV_AXIS_MAX + 1)):
            n2 = n // n1
            if n % n1 == 0 and 2 <= n2 <= n1 and (best is None or n1 < best[0]):
                best = (n1, n2)
    if best is None and 2 <= n <= KCONV_AXIS_MAX:
        best = (n, 1)
    return best


def _plane_runs(pfc: np.ndarray, n_col: int) -> tuple:
    """The cylinder -> plane zero fill as maximal runs of the flat plane.

    ``(start, stop)`` for cells holding the consecutive columns ``[start,
    stop)``, ``(-1, length)`` for empty cells; concatenating ``F[...,
    start:stop]`` and zero blocks is ``take(F, pfc, mode='fill')`` bit for bit.
    Kept 2026-09-25 (FP, close call): the XLA route serves every plane mode 10
    cannot, among them the 80² production planes on sm_86/89/120 (99 KiB), and the
    runs cut that plane stage 5.54 -> 4.98 ms on A100 (claim 2746), ~2-5% of FFT time.
    """
    empty = pfc >= n_col
    brk = np.flatnonzero(np.r_[True, (empty[1:] != empty[:-1])
                               | (~empty[1:] & (pfc[1:] != pfc[:-1] + 1))])
    ends = np.r_[brk[1:], pfc.size]
    return tuple((-1, int(e - s)) if empty[s] else (int(pfc[s]), int(pfc[e - 1]) + 1)
                 for s, e in zip(brk, ends))


def _resolve_local_cuda_ordinal(ordinal: int | None = None) -> int:
    """Resolve this rank's local CUDA device ordinal in the process's visible device space."""
    if ordinal is not None:
        return int(ordinal)
    import os
    import sys
    bridge = sys.modules.get("jax._src.xla_bridge")
    if bridge and getattr(bridge, "_backends", None):
        try:
            local = jax.local_devices()
            if local and getattr(local[0], "platform", "cpu") != "cpu":
                hw_id = getattr(local[0], "local_hardware_id", None)
                if hw_id is not None:
                    return int(hw_id)
        except Exception:                                     # noqa: BLE001
            pass
    raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw_vis:
        entries = [e.strip() for e in raw_vis.split(",") if e.strip()]
        if len(entries) == 1:
            return 0
        for var in ("SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK", "PMI_LOCAL_RANK", "LOCAL_RANK"):
            val = os.environ.get(var, "").strip()
            if val.isdigit():
                idx = int(val)
                if 0 <= idx < len(entries):
                    return idx
        return 0
    for var in ("SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK", "PMI_LOCAL_RANK", "LOCAL_RANK"):
        val = os.environ.get(var, "").strip()
        if val.isdigit():
            return int(val)
    return 0


@lru_cache(maxsize=None)
def _optin_smem_bytes_for_ordinal(ordinal: int, clamp_to_count: bool = False) -> int | None:
    """The device's opt-in shared memory per block (libcuda attribute 97); None without a driver."""
    try:
        import ctypes
        cu = ctypes.CDLL("libcuda.so.1")
        dev, v = ctypes.c_int(), ctypes.c_int()
        if cu.cuInit(0):
            return None
        ord_val = int(ordinal)
        if clamp_to_count:
            count = ctypes.c_int()
            if not cu.cuDeviceGetCount(ctypes.byref(count)) and count.value > 0:
                if ord_val < 0 or ord_val >= count.value:
                    ord_val = ord_val % count.value
        if (cu.cuDeviceGet(ctypes.byref(dev), ord_val)
                or cu.cuDeviceGetAttribute(ctypes.byref(v), 97, dev)):
            return None
        return int(v.value)
    except Exception:                                         # noqa: BLE001
        return None


def _optin_smem_bytes(ordinal: int | None = None) -> int | None:
    """The device's opt-in shared memory per block (libcuda attribute 97); None without a driver."""
    ord_val = _resolve_local_cuda_ordinal(ordinal)
    return _optin_smem_bytes_for_ordinal(ord_val, ordinal is None)


_optin_smem_bytes.cache_clear = _optin_smem_bytes_for_ordinal.cache_clear


def plane_resident_bytes(nb: int, nc: int) -> int:
    """Shared memory one mode-10 block needs for an ``(nb, nc)`` plane, static included.

    The dynamic plane ``16·nb·(nc|1)`` plus the kernel's static tables
    ``live[nb]`` (1 B), ``rowb[rows]`` (4 B, rows <= nb) and ``foff[PB]`` (8 B,
    PB = 1 for any plane near the limit), with 16 B of alignment slack.  Mode 10
    serves the plane only when this fits the device's opt-in shared memory per
    block; the handler's build() applies the same bound (and adds the
    asynchronous gather's staging only when that fits as well).
    """
    nb, nc = int(nb), int(nc)
    return 16 * nb * (nc | 1) + 5 * nb + 8 + 16


def _check_plane_c128(F) -> None:
    if jnp.dtype(F.dtype) != jnp.dtype(jnp.complex128):
        raise TypeError(f"GATE plane-fft-dtype: got F {F.dtype}; want complex128 (mode 10 and "
                        "its XLA route keep one contract; the kernel is fp64); fix: pass complex128")


def make_plane_fft_gather(mesh: Mesh, plane_from_col, n_col: int, plane_shape) -> Callable:
    """Rank-local ``fn(F[, start, size]) -> Y``: route-G 2-D plane FFT gathered from cylinder ``F``."""
    nb, nc = (int(v) for v in plane_shape)
    n_col = int(n_col)
    pfc = np.asarray(plane_from_col, dtype=np.int64).reshape(-1)
    if pfc.size != nb * nc:
        raise ValueError(f"plane_from_col has {pfc.size} cells; want n_b·n_c = {nb * nc}")
    if pfc.size and not (0 <= int(pfc.min()) and int(pfc.max()) <= n_col):
        raise ValueError(f"plane_from_col entries must lie in [0, n_col={n_col}] (n_col = "
                         f"empty); got [{int(pfc.min())}, {int(pfc.max())}]")
    runs = _plane_runs(pfc, n_col)

    def _xla(F, start=None, size=None):
        _check_plane_c128(F)
        if start is not None:
            F = jax.lax.dynamic_slice_in_dim(F, start, int(size), axis=1)
        z = lambda n: jnp.zeros(F.shape[:-1] + (n,), F.dtype)
        st = jnp.concatenate([F[..., a:e] if a >= 0 else z(e) for a, e in runs], axis=-1)
        from common.fft_helpers import local_fftn3
        return local_fftn3(st.reshape(F.shape[:-1] + (nb, nc)), axes=(-2, -1), norm="backward")

    _xla.route = "xla"
    if kconv_backend(mesh) != "mathdx":
        n_rows = int((pfc < n_col).reshape(nb, nc).any(axis=1).sum())
        target = rocm_plane_fft_target(mesh, nb, nc, n_rows)
        return _xla if target is None else _kdft_plane_fft_fn(target, pfc, n_col, nb, nc)
    from ffi.gate import announce_once
    sb, sc = plane_fft_split(nb, allow_noncoprime=True), plane_fft_split(nc, allow_noncoprime=True)
    need, have = plane_resident_bytes(nb, nc), _optin_smem_bytes()
    why = ("an axis has no 2-factor split into cuFFTDx thread FFTs (<= "
           f"{KCONV_AXIS_MAX})" if sb is None or sc is None else
           f"the resident plane needs {need} B > {have} B of opt-in shared memory"
           if have is None or need > have else "")
    if why:
        announce_once(("plane_fft", nb, nc),
                      f"[plane_fft] plane ({nb},{nc}): XLA route (run concatenate + "
                      f"cuFFT 2-D), not mathdx mode 10: {why}", scope="rank0")
        return _xla
    _require_target(PLANE_FFT_GATHER_TARGET, "CUDA")
    rows, gidx = _plane_gather_tables(pfc, n_col, nb, nc)
    if not _prewarm_scope_active(plane=(int(nb), int(nc))):
        _prewarm_mathdx(mesh, "plane", nb, nc, sb[0], sc[0], max(1, int(rows.size)))
    attrs = dict(nb=np.int64(nb), nc=np.int64(nc), b1=np.int64(sb[0]), c1=np.int64(sc[0]),
                 **_mathdx_common())
    announce_once(("plane_fft", nb, nc),
                  f"[plane_fft] plane ({nb},{nc}): mathdx mode 10, splits {sb} x {sc}, "
                  f"{rows.size} of {nb} rows occupied", scope="rank0")
    fn = _plane_gather_call(PLANE_FFT_GATHER_TARGET, attrs, n_col, nb, nc, gidx, rows)
    fn.route = "mathdx"
    return fn


def _plane_gather_tables(pfc: np.ndarray, n_col: int, nb: int, nc: int):
    occ = (pfc < n_col).reshape(nb, nc)
    rows = np.flatnonzero(occ.any(axis=1)).astype(np.int32)
    gidx = np.where(occ[rows], pfc.reshape(nb, nc)[rows], -1).astype(np.int32)
    return rows, gidx


def _plane_gather_call(target, attrs, n_col, nb, nc, gidx, rows) -> Callable:
    def call(F, start=None, size=None):
        _check_plane_c128(F)
        if int(F.shape[-1]) != n_col:
            raise ValueError(f"plane FFT expects F (..., n_col={n_col}); got {F.shape}")
        lead = F.shape[:-1]
        if start is not None:
            if F.ndim < 3 or not 0 < int(size) <= F.shape[1]:
                raise ValueError(f"slab form needs F (A, S, ..., n_col) and 0 < size <= S; got "
                                 f"{F.shape}, size={size}")
            lead = (F.shape[0], int(size)) + F.shape[2:-1]
        out = jax.ShapeDtypeStruct(lead + (nb, nc), F.dtype)
        s0 = jnp.asarray(0 if start is None else start, jnp.int32)
        return jax.ffi.ffi_call(target, out)(F, jnp.asarray(gidx), jnp.asarray(rows), s0, **attrs)
    return call


def _kdft_plane_fft_fn(target, pfc, n_col, nb, nc) -> Callable:
    rows, gidx = _plane_gather_tables(pfc, n_col, nb, nc)
    sb = plane_fft_split(nb, allow_noncoprime=True)
    sc = plane_fft_split(nc, allow_noncoprime=True)
    attrs = dict(nb=np.int64(nb), nc=np.int64(nc), b1=np.int64(sb[0]), c1=np.int64(sc[0]),
                 cubin_dir=cubin_cache_dir())
    from ffi.gate import announce_once
    announce_once(("plane_fft", "kdft", nb, nc),
                  f"[plane_fft] plane ({nb},{nc}): kdft mode 10, splits {sb} x {sc}, {rows.size} of {nb} rows "
                  f"occupied, {kdft_plane_fft_pb(nb, nc, rows.size)} planes per block", scope="rank0")
    fn = _plane_gather_call(target, attrs, n_col, nb, nc, gidx, rows)
    fn.route = "kdft"
    return fn


def make_kconv_klead(mesh: Mesh, kgrid, t_spec: P, w_spec: P, *,
                     norm: str | None = "ortho", mult: float = 1.0) -> KConvStored:
    """Sharded Σ-family k-LEADING convolution ``KConvStored(prep, apply)``."""
    kg = _check_kgrid(kgrid, kconv_backend(mesh, kgrid))
    nk = kg[0] * kg[1] * kg[2]
    t_flat, w_flat = validate_flat_spec(t_spec, "T"), validate_flat_spec(w_spec, "W")
    prep_local, apply_local = _klead_locals(mesh, kg, norm, mult)
    prep_sm = _sharded(prep_local, mesh, (w_flat,), w_flat)
    apply_sm = _sharded(apply_local, mesh, (t_flat, w_flat), t_flat)

    def prep(W):
        _check_complex(W)
        if W.ndim != 3 or int(W.shape[0]) != nk:
            raise ValueError(f"k-leading conv expects W (nk={nk}, mx, my); got {W.shape}")
        return prep_sm(W)

    def apply(T, W_prep):
        _check_complex(T, W_prep)
        if T.ndim != 5 or int(T.shape[0]) != nk:
            raise ValueError(f"k-leading conv expects T (nk={nk}, a, mx, b, my); got {T.shape}")
        return apply_sm(T, W_prep)
    return KConvStored(prep=prep, apply=apply)


def make_local_kconv_klead(mesh: Mesh, kgrid, *, norm: str | None = "ortho",
                           mult: float = 1.0) -> Callable:
    """Rank-local k-LEADING stored-kernel convolution ``fn(T, V_R) -> U`` (``V_R`` in R space)."""
    backend = kconv_backend(mesh, kgrid)
    kg = _check_kgrid(kgrid, backend)
    nk = kg[0] * kg[1] * kg[2]
    scale = ffi_fft_scale("ifftn", norm, nk) * ffi_fft_scale("fftn", norm, nk) * float(mult)
    if nk == 1:
        def _gamma(t, v_r):
            _check_complex(t)
            if jnp.iscomplexobj(v_r):
                _check_complex(t, v_r)
            elif jnp.dtype(v_r.dtype) not in (jnp.dtype(jnp.float64), jnp.dtype(jnp.float32)):
                raise TypeError(f"kconv_klead expects V_R complex or float64/float32, got {v_r.dtype}")
            if t.ndim != 5 or int(t.shape[0]) != 1 or v_r.ndim != 3 or int(v_r.shape[0]) != 1:
                raise ValueError(
                    f"k-leading conv (nk=1) expects T (1, a, mx, b, my) and V_R (1, mx, my); "
                    f"got {t.shape} / {v_r.shape}")
            out = t * v_r[:, None, :, None, :]
            if scale != 1.0:
                out = out * jnp.asarray(scale, dtype=t.real.dtype)
            return out.astype(t.dtype)
        _gamma.accepts_real_vr = True
        return _gamma
    if backend == "plan":
        _require_target(HOST_KCONV_KLEAD_TARGET, "cpu")
        target, build_attrs = HOST_KCONV_KLEAD_TARGET, {}
    else:
        target, build_attrs = _resolve_rows_target(
            mesh, kg, backend=backend, cuda_target=KCONV_KLEAD_TARGET, rocm_factory="kconv_klead")
    if target is not None:
        attrs = _kgrid_attrs(kg, scale=np.float64(scale), **build_attrs)

        def _native(t, v_r):
            _check_complex(t, v_r)
            return jax.ffi.ffi_call(target, jax.ShapeDtypeStruct(t.shape, t.dtype),
                                    input_output_aliases={0: 0})(t, v_r, **attrs)
        _native.accepts_real_vr = False
        return _native

    def _xla(t, v_r):
        t_r = _kfft(t, kg, "ifftn", backend) * scale
        return _kfft(t_r * v_r[:, None, :, None, :], kg, "fftn", backend)
    _xla.accepts_real_vr = True
    return _xla


def klead_outer_refusal(mesh: Mesh, kgrid, optin: int | None = None) -> str | None:
    """``None`` when :func:`make_local_kconv_klead_outer` serves this mesh and grid, else refusal reason."""
    backend = kconv_backend(mesh, kgrid)
    kg = _check_kgrid(kgrid, backend)
    if backend != "mathdx":
        rocm_why = rocm_outer_refusal(mesh, kg, "kconv_klead_outer")
        if rocm_why is None:
            return f"the {backend} backend materializes T and U"
        return rocm_why or None
    from ffi.common import ffi_loader
    ok, why = ffi_loader.probe_target(KCONV_KLEAD_OUTER_TARGET, "CUDA")
    if not ok:
        return f"no {KCONV_KLEAD_OUTER_TARGET} handler ({why})"
    have = _optin_smem_bytes() if optin is None else int(optin)
    if have is None:
        return "no CUDA driver to read the opt-in shared memory"
    bank = 64 * 16 * ((kg[0] * kg[1] * (kg[2] | 1)) | 1)
    if bank > have:
        return f"the 64-column bank needs {bank} B; the device has {have} B of opt-in shared memory"
    return None


def make_local_kconv_klead_outer(mesh: Mesh, kgrid, *, norm: str | None = "ortho",
                                 mult: float = 1.0) -> Callable:
    """Rank-local ``fn(L, R, V_R, conj_r=False) -> U``: :func:`make_local_kconv_klead` of ``T = Σ_K L R``."""
    backend = kconv_backend(mesh, kgrid)
    kg = _check_kgrid(kgrid, backend)
    nk = kg[0] * kg[1] * kg[2]
    scale = ffi_fft_scale("ifftn", norm, nk) * ffi_fft_scale("fftn", norm, nk) * float(mult)
    if nk == 1:
        def _gamma(l, r, v_r, conj_r=False):
            _check_complex(l, r)
            if jnp.iscomplexobj(v_r):
                _check_complex(l, v_r)
            elif jnp.dtype(v_r.dtype) not in (jnp.dtype(jnp.float64), jnp.dtype(jnp.float32)):
                raise TypeError(f"kconv_klead_outer expects V_R complex or float64/float32, got {v_r.dtype}")
            t = jnp.einsum("kaxK,kKby->kaxby", l, jnp.conj(r) if conj_r else r)
            out = t * jnp.moveaxis(v_r, -1, 0)[:, None, :, None, :]
            if scale != 1.0:
                out = out * jnp.asarray(scale, dtype=l.real.dtype)
            return out.astype(l.dtype)
        return _gamma
    if backend == "mathdx":
        _require_target(KCONV_KLEAD_OUTER_TARGET, "CUDA")
        native_target, build_attrs, is_cuda = KCONV_KLEAD_OUTER_TARGET, _mathdx_common(), True
    else:
        native_target = rocm_outer_target(mesh, kg, "kconv_klead_outer")
        build_attrs, is_cuda = dict(cubin_dir=cubin_cache_dir()), False
    if native_target is not None:
        attrs = _kgrid_attrs(kg, scale=np.float64(scale), **build_attrs)

        def _native(l, r, v_r, conj_r=False):
            if not is_cuda:
                _check_complex(l, r)
                _check_vr_dtype(v_r, "kconv_klead_outer")
            shape = (l.shape[0], l.shape[1], l.shape[2], r.shape[2], r.shape[3])
            if is_cuda:
                pad = -l.shape[3] % 4
                if pad:
                    l = jnp.pad(l, ((0, 0), (0, 0), (0, 0), (0, pad)))
                    r = jnp.pad(r, ((0, 0), (0, pad), (0, 0), (0, 0)))
            return jax.ffi.ffi_call(native_target, jax.ShapeDtypeStruct(shape, l.dtype))(
                l, r, v_r, conj_r=np.int64(bool(conj_r)), **attrs)
        return _native
    apply = make_local_kconv_klead(mesh, kg, norm=norm, mult=mult)

    def _xla(l, r, v_r, conj_r=False):
        vr = jnp.moveaxis(v_r, -1, 0)
        if not getattr(apply, "accepts_real_vr", False) and not jnp.iscomplexobj(vr):
            vr = vr.astype(l.dtype)
        return apply(jnp.einsum("kaxK,kKby->kaxby", l, jnp.conj(r) if conj_r else r), vr)
    return _xla


def _cuda_outer_decode_reg_mode(kg: tuple[int, int, int]) -> int:
    """Mirror ``kconv_outer_cuda_ffi.cc::select_reg_mode``."""
    nk = kg[0] * kg[1] * kg[2]
    if nk <= 8:
        return 1
    if nk <= 64 and all(1 <= d <= 8 and (d & (d - 1)) == 0 for d in kg):
        return 2
    return 0


def klead_outer_decode_refusal(mesh: Mesh, kgrid, n_c: int, optin: int | None = None) -> str | None:
    """``None`` when :func:`make_local_kconv_klead_outer_decode` serves this mesh, grid and ``n_c``."""
    why = klead_outer_refusal(mesh, kgrid, optin)
    if why is not None:
        return why
    backend = kconv_backend(mesh, kgrid)
    if backend != "mathdx":
        rocm_why = rocm_outer_refusal(mesh, _check_kgrid(kgrid, "xla"), "kconv_klead_outer_decode", int(n_c))
        if rocm_why is None:
            return f"the {backend} backend materializes T and U"
        return rocm_why or None
    from ffi.common import ffi_loader
    ok, why = ffi_loader.probe_target(KCONV_KLEAD_OUTER_DECODE_TARGET, "CUDA")
    if not ok:
        return f"no {KCONV_KLEAD_OUTER_DECODE_TARGET} handler ({why})"
    kg = _check_kgrid(kgrid, "mathdx")
    nk = kg[0] * kg[1] * kg[2]
    nc = int(n_c)
    if nc < 1:
        return f"the decode band count n_c={nc} must be >= 1"
    have = _optin_smem_bytes() if optin is None else int(optin)
    reg_mode = _cuda_outer_decode_reg_mode(kg)
    rs = (nk | 1) if reg_mode > 0 else ((kg[0] * kg[1] * (kg[2] | 1)) | 1)
    need = 2 * 64 * 16 * rs
    if have is None or need + 128 > have:
        return f"the two banks need {need} B (+ 128 B block state); the device has {have} B of opt-in shared memory"
    kw = -(-nk // 16)
    if kw > 8:
        return f"the decode accumulator needs kw={kw} k-blocks per lane (nk {nk}); the limit is 8"
    return None


def _outer_decode_xla(outer, l, r, v_r, pc, conj_r):
    if l.ndim == 5 or r.ndim == 5:
        bt = max(l.shape[0] if l.ndim == 5 else 1, r.shape[0] if r.ndim == 5 else 1)

        def _step(_, i):
            li = l[i] if l.ndim == 5 else l
            ri = r[i] if r.ndim == 5 else r
            return None, jnp.einsum("kctM,ktMsN->kcsN", jnp.conj(pc), outer(li, ri, v_r, conj_r=conj_r))
        return jax.lax.scan(_step, None, jnp.arange(bt), unroll=1)[1]
    return jnp.einsum("kctM,ktMsN->kcsN", jnp.conj(pc), outer(l, r, v_r, conj_r=conj_r))


# Kernel lessons: the BSE W term's outer-product load and fused decode (numbers: sandbox claim ids).
# Over plain JAX: one-trial matvec 9.76 -> 4.8 ms against the XLA encode and decode ZGEMMs around
#   mode 2 (2.0x; 2844, 2874); CrI3 8x8 SOC Haydock step 55.0 -> 13.6 ms with the layout fixes
#   (4.0x; 2834, 2874).
# Paid: T formed on the load on DMMA and never stored, 9.76 -> 6.80 ms (2844); the decode in the
#   store, U never stored, 7.0 -> 5.4 ms (2846); ping-pong of 2 x 8 warps, kernel 1.14x (2874);
#   row-fastest FFT lines, mode 2 6.0 -> 4.4 ms (2845).
# Did not pay: the FMA K sum, 8.85 against 4.97 ms on DMMA (2846; kept buildable); prefetch, unroll
#   and L2-persisting variants (2844); a reordered decode, no speed while memory-bound (2844); the
#   Mid folded into the inverse x pass 4.73 vs 4.65 ms, psi_c loads hoisted per k pair 5.06 ms,
#   per-warp base pointers 4.69 ms, an even stream-K split 6.12 ms from L2 thrash (2846); 1 or 4 k
#   in flight in the load, 3% slower than 2 (2874); a pair tile reusing both ISDF legs does not fit
#   one SM (I).
# Decides it: T bytes (the encode is ~7 flop/B) until T and U leave HBM; then one block per SM,
#   fixed by the 128 KB register accumulator; now L2 operand latency (long_scoreboard 38%, pipe
#   58%; 2874).  DMMA and named barriers are CUDA-only; the ROCm port (kconv_outer_rocm_ffi.cc)
#   keeps the load, the items and the decode's slots on the FMA pipe with one block-wide group.
def make_local_kconv_klead_outer_decode(mesh: Mesh, kgrid, *, norm: str | None = "ortho") -> tuple:
    """Rank-local ``(prep, apply)``: outer-product load with BSE ``(t, μ)`` decode fused in store."""
    backend = kconv_backend(mesh, kgrid)
    kg = _check_kgrid(kgrid, backend)
    nk = kg[0] * kg[1] * kg[2]
    scale = ffi_fft_scale("ifftn", norm, nk) * ffi_fft_scale("fftn", norm, nk)
    if nk == 1:
        outer_gamma = make_local_kconv_klead_outer(mesh, kg, norm=norm)

        def _apply_gamma(l, r, v_r, pc, conj_r=False, *, l_tiled=False, r_tiled=False):
            l, r = (l[0] if l_tiled else l), (r[0] if r_tiled else r)
            return _outer_decode_xla(outer_gamma, l, r, v_r, pc, conj_r)

        _apply_gamma.prep_l = lambda l: (l, l.shape[-2])
        _apply_gamma.prep_r = lambda r: (r, r.shape[-1])
        return (lambda pc: pc), _apply_gamma
    if backend != "mathdx":
        rocm_ok = rocm_outer_refusal(mesh, kg, "kconv_klead_outer_decode", 1) == ""
        attrs = _kgrid_attrs(kg, scale=np.float64(scale), cubin_dir=cubin_cache_dir()) if rocm_ok else None
        outer = None if rocm_ok else make_local_kconv_klead_outer(mesh, kg, norm=norm)

        def _apply_non_cuda(l, r, v_r, pc, conj_r=False, *, l_tiled=False, r_tiled=False):
            l, r = (l[0] if l_tiled else l), (r[0] if r_tiled else r)
            if rocm_ok:
                _check_complex(l, r, pc)
                _check_vr_dtype(v_r, "kconv_klead_outer_decode")
                target = rocm_outer_target(mesh, kg, "kconv_klead_outer_decode", int(pc.shape[1]))
                if target is not None:
                    batched = l.ndim == 5 or r.ndim == 5
                    if batched:
                        bt = max(l.shape[0] if l.ndim == 5 else 1, r.shape[0] if r.ndim == 5 else 1)
                        out_shape = (bt, l.shape[1 if l.ndim == 5 else 0], pc.shape[1], r.shape[-2], r.shape[-1])
                    else:
                        out_shape = (l.shape[0], pc.shape[1], r.shape[2], r.shape[3])
                    return jax.ffi.ffi_call(target, jax.ShapeDtypeStruct(out_shape, l.dtype))(
                        l, r, v_r, pc, conj_r=np.int64(bool(conj_r)), **attrs)
                return _outer_decode_xla(make_local_kconv_klead_outer(mesh, kg, norm=norm), l, r, v_r, pc, conj_r)
            return _outer_decode_xla(outer, l, r, v_r, pc, conj_r)

        _apply_non_cuda.prep_l = lambda l: (l, l.shape[-2])
        _apply_non_cuda.prep_r = lambda r: (r, r.shape[-1])
        if rocm_ok:
            _note_rocm_target(KDFT_KCONV_KLEAD_OUTER_DECODE_TARGET)
        return (lambda pc: pc), _apply_non_cuda

    _require_target(KCONV_KLEAD_OUTER_TARGET, "CUDA")
    _require_target(KCONV_KLEAD_OUTER_DECODE_TARGET, "CUDA")
    attrs = _kgrid_attrs(kg, scale=np.float64(scale), ksum=np.int64(0), **_mathdx_common())

    def _prep(pc):                              # (nk, c, a, mx) -> (a, nxb, nk, MB, 2, 8, 4)
        n_k, n_c, na, mx = pc.shape
        mb, nxb = -(-n_c // 8), -(-mx // 8)
        pc = jnp.pad(pc, ((0, 0), (0, 8 * mb - n_c), (0, 0), (0, 8 * nxb - mx)))
        return pc.reshape(n_k, mb, 8, na, nxb, 2, 4).transpose(3, 4, 0, 1, 5, 2, 6), n_c

    def _prep_l(l):                             # ([bt,] nk, a, mx, kr) -> ([bt,] a, nxb, nk, H, 8, 4)
        bat = l.shape[:-4]
        n_k, na, mx, kr = l.shape[-4:]
        h, nxb = -(-kr // 4), -(-mx // 8)
        lr = jnp.pad(l, ((0, 0),) * len(bat) + ((0, 0), (0, 0), (0, 8 * nxb - mx), (0, 4 * h - kr)))
        o = len(bat)
        perm = tuple(range(o)) + (o + 1, o + 2, o, o + 4, o + 3, o + 5)
        return lr.reshape(*bat, n_k, na, nxb, 8, h, 4).transpose(perm), mx

    def _prep_r(r):                             # ([bt,] nk, kr, b, my) -> ([bt,] b, nyb, nk, H, 8, 4)
        bat = r.shape[:-4]
        n_k, kr, nb, my = r.shape[-4:]
        h, nyb = -(-kr // 4), -(-my // 8)
        rr = jnp.pad(r, ((0, 0),) * len(bat) + ((0, 0), (0, 4 * h - kr), (0, 0), (0, 8 * nyb - my)))
        o = len(bat)
        perm = tuple(range(o)) + (o + 3, o + 4, o, o + 1, o + 5, o + 2)
        return rr.reshape(*bat, n_k, h, 4, nb, nyb, 8).transpose(perm), my

    def _apply(l, r, v_r, pc_t, conj_r=False, *, l_tiled=False, r_tiled=False):
        pcr, n_c = pc_t
        lr, _ = l if l_tiled else _prep_l(l)
        rr, my = r if r_tiled else _prep_r(r)
        l_bat, r_bat = (lr.ndim == 7), (rr.ndim == 7)
        n_k, nb = lr.shape[3 if l_bat else 2], rr.shape[1 if r_bat else 0]
        if l_bat or r_bat:
            bt = max(lr.shape[0] if l_bat else 1, rr.shape[0] if r_bat else 1)
            out_shape = (bt, n_k, n_c, nb, my)
        else:
            out_shape = (n_k, n_c, nb, my)
        return jax.ffi.ffi_call(KCONV_KLEAD_OUTER_DECODE_TARGET, jax.ShapeDtypeStruct(out_shape, lr.dtype))(
            lr, rr, v_r, pcr, conj_r=np.int64(bool(conj_r)), **attrs)
    _apply.prep_l = _prep_l
    _apply.prep_r = _prep_r
    return _prep, _apply


def _klead_locals(mesh, kg, norm, mult):
    """Rank-local ``(prep, apply)`` of :func:`make_kconv_klead`: ``ifftn(W)`` into R
    space, then the T·W_R pass; on the plan backend the identity and the host
    gw_conv handler, which transforms W itself."""
    if kg[0] * kg[1] * kg[2] == 1:
        return (make_local_kfft_klead(mesh, kg, kind="ifftn", norm=norm),
                make_local_kconv_klead(mesh, kg, norm=norm, mult=mult))
    if kconv_backend(mesh, kg) == "plan":
        return (lambda w: w), _host_gw_conv_local(kg, norm, mult)
    return (make_local_kfft_klead(mesh, kg, kind="ifftn", norm=norm),
            make_local_kconv_klead(mesh, kg, norm=norm, mult=mult))


def _store_row_map(store_rows, nk: int, label: str) -> tuple[np.ndarray, np.ndarray]:
    """``(rows, kout)``: the stored full-k rows and the (nk,) map k -> output row (-1 = none)."""
    rows = np.asarray(store_rows, dtype=np.int64).reshape(-1)
    if rows.size == 0 or rows.min() < 0 or rows.max() >= nk or np.unique(rows).size != rows.size:
        raise ValueError(f"{label}: store_rows must be distinct full-k rows in [0, {nk}); "
                         f"got {rows.tolist()}")
    kout = np.full(nk, -1, dtype=np.int32)
    kout[rows] = np.arange(rows.size, dtype=np.int32)
    return rows, kout


def x_block_rows(rows) -> np.ndarray:
    """The local left centroid of every row of an x block ``(x0, bx, xs, xn)``: ``(r // bx)*xs + x0 + r % bx``."""
    x0, bx, xs, xn = (int(v) for v in rows)
    r = np.arange(xn * bx)
    return (r // bx) * xs + x0 + r % bx


# Kernel lessons: the k-box k-convolution, modes 2-5, 7-9 and 11 (numbers: sandbox claim ids).
# Over plain JAX: BSE W conv, jnp.fft chain -> mode 4, 33.5 -> 7.1 ms (4.7x, 3x3x1 mu2048; 2672);
#   kpair 8^3, cuFFT plan chain -> fused cuFFTDx, 115 -> 12.5 ms (9.2x; 2651); mode 7's load vs the
#   XLA unfold + spin FFI + mode 2, 26.0 -> 17.2 ms per tau node (2705).
# Paid: tile tables at n_s 4, mode 7 1.90x, mode 11 1.73x (2799); mode 7 on the stage with
#   conflict-free lines and 2 blocks/SM, Fe 8^3 1.68x (2943); mode 11 accumulating on every thread,
#   1.44x (2789); x blocks instead of d x d spin blocks, mu3088 d=1 201.8 -> 58.5 s (2841); tile
#   super-order, Fe 8^3 1.28x (2956, branch); mode 11 on the metal direct stream: the freed memory,
#   not the kernel, cut Green pairs 344 -> 100 per Fe 8^3 map (2950); mode 11's split arm (a pair
#   above the opt-in memory, 20^3 ns 2) with a warp-shuffle pencil and 16 warps per SM, P64 tile
#   316 -> 204 ms per tau node, bitwise (3077): both passes had held one block of 8 warps.
# Residency: mode 8's split vertex pencil staged nkx*ty*(ns^2+17) elements at ty 128/ns^2 and
#   refused the two-spinor Dirac quarters at >= 16^3; ty now comes from the opt-in budget (3080).
# Paid (one warp group pencil, kbox_stage.cuh pencil_group_warp_pass): mode 8's vertex pencil on one
#   warp per pair, 20^3 ns-2 Dirac-quarter kconv call 848 -> 646 ms (pencil 2.3x), ns 4 1.14x (3080);
#   modes 7/9 on the modes 2/3 split arm where a block cannot hold a group of two or more columns,
#   P64 tile mode 7 555 -> 237 ms (the 11-row sub-tile pass 22.6 -> 11.6 ms), mode 9 64.9 -> 32.0 ms
#   (3086): one column per block had re-gathered the pair's group per column (1.3 TB of L2).
# Paid (B9, 3112): mode 7's split passes as separate entry points (one kernel held every pass at
#   the x-pencil Mid's 240 registers, 8 warps per SM; the gather alone needs 104, so 16 warps),
#   plane tiles of the most whole groups the opt-in memory holds (16 -> 24 columns at 20^3 ns 2),
#   and where one column's padded box fits a block (20^3: 134 of 163 KB) the x pencil + Mid, the
#   forward plane and the pencil + store as one column-resident pass (the intermediate read once,
#   not three reads and writes), and the gather's plane tiles in tile-major order (a tile's planes
#   together, so star members find their parents in L2: DRAM 1.46 -> 1.15 GB, 1.05x): pass shape
#   11.66 -> 7.9 ms, P64 tile 237 -> 173 ms, bitwise.
# Did not pay: phase-balanced thread counts 1.014-1.029x (2827); cp.async double buffering -21%
#   (2799); a staged load reading its tables per cell, 1.63x slower on mode 11, 1.10x on mode 7
#   (2789); padded shared rows +7% on mode 11, +19% on mode 7 (2845); a per-member vertex Mid
#   0.76-0.94x (2947); tile tables at n_s 2, CrI3 8x8 Sigma tau 5.58 -> 6.24 s (2799); small-grid
#   butterflies, kernel -28%, tau sweep flat (2320); tau batching, Sigma_mn projection fusion and
#   W-prep fusion have no mechanism, FP32 adds an error source (I); ping-pong: HIP has no named
#   barriers and mode 7 already keeps 3-4 blocks per SM (I); mode 11's split plane pass as two
#   8-column tiles per SM, 1.17x slower than one 16-column tile (a tile's pairs share their tables
#   in L1), and at a carveout of 100, 1.10x slower (3077); a column-resident mode 11 cannot fit an
#   A100: the pair's two transformed columns and its accumulator are 384 KB against 163 KB (I);
#   modes 7/9 split at one 4-column group per block (12^3 ns 2) 0.84x, and 1-column plane tiles
#   (16-byte runs) left mode 9 at its single-arm wall (3086); mode 7's entries at 512 threads each
#   (the Mid spills at 128 registers) 0.92x of 512/256/512, two 12-column plane blocks per SM 0.94x
#   of one 24-column block; B bracket Greens per W load: 2-4 % at most, W_prep is already formed
#   once per pass for every bracket (not built, 3112).  Left (3112): with G fully L2-resident the
#   gather is still 2.73 ms (L2 traffic, 16 warps), so the parent regather bounds a gain at ~12 % of
#   mode 7; tile-major order rereads the per-(k, nu) unfold tables per tile (0.32 -> 0.77 GB), which
#   only op-indexed tables would avoid; a single-sweep column pass would redo each pair's 2x2 unfold
#   per spin column (~4x the gather's L2), more than the intermediate round trip it saves (~1.8 ms).
# Paid (B10, 3120): mode 8's split passes on two entry points (every pass but W_R's plane at 512
#   threads, the vertex pencil included at a 112-byte spill: 3.54 -> 2.59 ms a chunk; W_R's plane,
#   212 registers, at 256), wide plane tiles and tile-major gathers: 20^3 ns 2 Dirac quarter
#   648.6 -> 554.9 ms, ns 4 366.6 -> 315.4 ms; mode 11's pencil on its own entry (the vertex pencil
#   kept 256 threads at nkx > 12 for both passes) and a tile-major plane: 20^3 vertex 123.6 -> 113.1
#   ms, plain 207.0 -> 194.9 ms; all bitwise.
# Did not pay (B10, 3120): mode 9 at ns 1 as one column-resident sweep (one pair per block: every
#   (k, pair) reads its own tables, L2-bound) 31.3 -> 58.8 ms at 512 threads; mode 9's gather
#   tile-major 0.96x; the vertex pencil at two 256-thread blocks per SM (500-byte spill) 0.98x; mode
#   11's plane tile at 24 columns 0.97x (plain); W_R's plane at two blocks per SM (its tile holds one)
#   0.93x on that pass.
# Decides it: blocks resident per SM (<= 64 registers, >= 2 blocks) and odd, conflict-free shared
#   strides, not HBM or FP64 (Fe 8^3 mode 7 at ~50 GB/s and 0.8 TF/s; 2935); after that the
#   unfold gather's L2 latency (long_scoreboard 49%; 2956).
# Paid (U2c): the fused product forms of the unfold load and the chi trace (lrx_mulf, lrx_cmac),
#   FP64 pipe busy time per chi0 tau node 62 -> 45 ms at base clock (6x6 bispinor, A100).  Did not
#   pay: the tile-table gather with k fastest across threads, 6% slower (mode 11, A100).
# Paid (kconv/final, 2026-10-17; A100, real Fe 8^3 tables, ms per call; the evidence directory
#   cs_claude/sigma_depth2/kc_final): m7f, the fused single-arm tile of mode 7 at n_s <= 2 (cp.async
#   gather, orbit-blocked tile order, x pencils in registers; Fe 8^3 mode 7 7.84 -> 4.08 with the
#   k-fastest tables below); W2, mode 9's batched scalar gather with the fixed-column store (Fe 8^3
#   1.317 -> 0.950; 8^3 1.359 -> 0.981 at two blocks a SM, 1.011-1.221 at four; 4^3 0.93x, so from
#   nk 128); m7s, mode 7's arm 2 at n_s 2 (20^3, pass 16 x 640, LRX_M7S bits: none 34.97, L2
#   evict-first stores 32.96, pair-major W_R 31.48, both 31.91, G evict-last 33.85 (slower), W_R +
#   the persistent per-tile plane loop 29.14 (kept), + evict-first 29.48, + x-fastest pairs 32.84;
#   measured 1.10-1.30x over 14^3-21^3); m11f, mode 11's fused single arm at n_s 2 (9.92 -> ~5 ms,
#   2.0-3.3x with acc=None and the q-row store; the gather is the L1 address-divergence bound).
# Pruned (cleanup/kconv-prune, owner 2026-10-17: below 1.15x, a host rule and kernel text each):
#   M7KF, k-fastest copies of mode 7's index tables per call by a kernel into handler scratch (an
#   unpriced 4 N_k (ml + nl) B workspace; 1.03x Fe 8^3, 1.13x 12^3 n_s 1), replaced by the same
#   copies formed in XLA by this factory (klead_unfold_kf) and read by m7f alone: kernel 0.984-1.009x
#   of M7KF's call on 4^3-13^3 (never slower at any tile size), end to end with placed tables
#   1.000-1.006x at Fe 8^3, 12^3, 13^3 and 1.00-1.02x at 4^3-8^3 (kc_prune/m7cmp.log, res_kf.json); m7s at n_s 1 (bits 4 alone for a column box <= 64 KB,
#   14^3 / 15^3 only on A100, 1.007-1.124x; 14^3 previous arm 2 / bits 12 / bits 4 3.63 / 3.26 /
#   3.26, 15^3 4.28 / 4.81 / 3.99, 32 x 240 3.17 / 3.36 / 3.01; 16^3+ bits 4 did not pay); W2 at
#   4 blocks a SM below nk 256 and its fixed-column exception (6^3 only: 0.338 plain -> 0.296 at
#   four blocks, 0.387 at two; the fixed-column store beside it was 1.05x slower); m9b, mode 9's persistent orbit-blocked
#   split plane pass where the tiles fill 90% of their waves (20^3 427 tiles 6.33 -> 5.96, 24^3
#   17.3 -> 13.6; 0.995-1.006x on 18 of 24 measured rows, 15^3 0.88x).  Their measured cost on the
#   45-case sweep (prune / previous, per call): mode 7 14^3 n_s 1 1.123, 15^3s 1.07, 15^3 1.06 (before the
#   XLA tables also Fe 8^3 1.033, 12^3 n_s 1 1.127, 13^3 n_s 2 1.077); mode 9 6^3 1.20-1.22 (W2 at two blocks; W2 off below nk 256 instead
#   measured 6^3 1.10 and 12x12x1 1.33, so W2 from nk 128), 14^3-24^3 1.11-1.23; the rest
#   <= 1.02 (kc_prune/sweep_ratio.csv, w2_ratio.csv).
def klead_unfold_kf(src, ns: int):
    """The k-fastest copy of one rank's endpoint table: ``(nk, m*ns)`` -> ``(m, nk, ns)`` int32.

    Mode 7's fused single arm reads a pair's ``ns`` source slots at every k of a warp's items from
    one run along k (the measured record above :func:`make_kconv_klead_unfold`).  Formed in XLA by
    :func:`make_kconv_klead_unfold` from the tables it is handed: constant-folded once per plan from
    baked host tables, one transpose of a pass's cut tables when the consumer passes ``load``
    (``4·N_k·(μ_x + ν_y)·n_s`` B, counted by the program's ``memory_analysis``).
    """
    nk, w = (int(v) for v in src.shape)
    return jnp.transpose(src.reshape(nk, w // int(ns), int(ns)), (1, 0, 2))


def _validate_unfold_tables(mesh: Mesh, nk: int, tables, label: str, *,
                            check_mesh: bool = True, require_green_pair: bool = False):
    """Validate UnfoldLoadTables against ``(mesh, nk)``; return ``(ns, spin_host, mesh_shape)``."""
    if int(tables.row.shape[0]) != nk:
        raise ValueError(f"{label}: tables cover {tables.row.shape[0]} k, grid has {nk}")
    if require_green_pair and (int(tables.conj_trs) != 0 or tables.spin_r is not None):
        raise ValueError(f"{label}: a Green pair's tables use the pair-transpose rule and one spin action")
    mesh_shape = (int(mesh.shape["x"]), int(mesh.shape["y"]))
    if check_mesh and tuple(tables.mesh_shape) != mesh_shape:
        raise ValueError(f"{label}: tables were cut for a {tuple(tables.mesh_shape)} mesh; "
                         f"this mesh is {mesh_shape}")
    spin_host = np.asarray(tables.spin)
    return int(spin_host.shape[-1]), spin_host, mesh_shape


def _resolve_load_tables(tables, placed_fields):
    from symmetry_maps import DeviceLoadTables, local_unfold_load_tables
    if placed_fields:
        return tables._replace(**dict(zip(DeviceLoadTables._fields, placed_fields)))
    return local_unfold_load_tables(tables)


def _unpack_live_load(rest, has_live: bool, placed: bool, tables):
    live, load = (rest[0], rest[1:]) if has_live else (None, rest)
    return live, _resolve_load_tables(tables, load if placed else ())


def _cached_sharded(mesh: Mesh, build_fn: Callable) -> Callable:
    cache: dict = {}

    def get(*key):
        fn = cache.get(key)
        if fn is None:
            local_fn, in_specs, out_spec = build_fn(*key)
            fn = cache[key] = _sharded(local_fn, mesh, in_specs, out_spec)
        return fn
    return get


def _check_green_pair(Gv, Gc, Gvt, Gct, ns: int, label: str):
    if Gv.ndim != 5 or int(Gv.shape[2]) != ns or int(Gv.shape[4]) != ns or Gc.shape != Gv.shape:
        raise ValueError(f"{label} expects Gv = Gc (n_parent, mu, {ns}, nu, {ns}); "
                         f"got {Gv.shape} / {Gc.shape}")
    if (Gvt is None) != (Gct is None):
        raise ValueError(f"{label}: pass both partners or neither")
    conj_src = Gvt is None
    if conj_src:
        Gvt, Gct = Gv, Gc
    elif Gvt.shape != Gv.shape or Gct.shape != Gv.shape:
        raise ValueError(f"{label}: the partners must match the Greens' shape")
    return Gvt, Gct, conj_src


def make_kconv_klead_unfold(mesh: Mesh, kgrid, tables, *, store_rows, norm: str | None = "ortho",
                            mult: float = 1.0, w_tables=None) -> Callable:
    """Σ k-leading convolution read from raw-parent Green: ``fn(G, Gt, W_prep, ...) -> U``."""
    from symmetry_maps import DEVICE_LOAD_SPECS, DeviceLoadTables, apply_unfold_load_tables_local
    backend = kconv_backend(mesh, kgrid)
    kg = _check_kgrid(kgrid, backend)
    nk = kg[0] * kg[1] * kg[2]
    ns, spin_host, mesh_shape = _validate_unfold_tables(mesh, nk, tables, "k-leading unfold conv")
    rows, kout = _store_row_map(store_rows, nk, "k-leading unfold conv")
    n_out = int(rows.size)
    needs_partner = bool(np.any(np.asarray(tables.trs)))
    fused_w = w_tables is not None
    w_spin_l = w_spin_r = None
    w_conj = 0
    w_needs_partner = False
    if fused_w:
        if int(w_tables.row.shape[0]) != nk:
            raise ValueError(f"k-leading unfold conv: w_tables cover {w_tables.row.shape[0]} k, grid has {nk}")
        w_spin_l = np.asarray(w_tables.spin)
        w_spin_r = w_spin_l if w_tables.spin_r is None else np.asarray(w_tables.spin_r)
        if int(w_spin_l.shape[-1]) != 1 or int(w_spin_r.shape[-1]) != 1:
            raise ValueError("k-leading unfold conv: fused w_tables requires scalar W (n_l = n_r = 1)")
        w_conj = int(w_tables.conj_trs)
        w_needs_partner = bool(np.any(np.asarray(w_tables.trs))) and not w_conj
    si, sf = ffi_fft_scale("ifftn", norm, nk), ffi_fft_scale("fftn", norm, nk)
    stores_rows_in_kernel = False

    def _call_m7(target, g, gt, t, v_r, block, live, extra_args, conj_attr, attrs):
        multi_br = (g.ndim == 6)
        if multi_br:
            n_br, n_par, mx, _, my, _ = (int(v) for v in g.shape)
            flat = lambda a: a.reshape(n_br, n_par, mx * ns, my * ns)
        else:
            n_par, mx, _, my, _ = (int(v) for v in g.shape)
            flat = lambda a: a.reshape(n_par, mx * ns, my * ns)
        x0, bx, xs, xn = (0, 0, 0, 0) if block is None else block
        nx = xn * bx if bx else mx
        out_shape = (n_br, n_out, ns, nx, ns, my) if multi_br else (n_out, ns, nx, ns, my)
        return jax.ffi.ffi_call(target, jax.ShapeDtypeStruct(out_shape, g.dtype))(
            flat(g), flat(gt), t.row, t.trs, t.lsrc, t.rsrc, t.mph, t.nph, t.spin,
            jnp.asarray(kout), v_r, *extra_args, *(() if live is None else (live,)),
            conj_src=np.int64(conj_attr), x0=np.int64(x0), bx=np.int64(bx),
            xs=np.int64(xs), xn=np.int64(xn), **attrs)

    if backend == "mathdx":
        use_kf = ns <= 2 and klead_unfold_scratch_bytes(kg, ns, 1, fused_w=fused_w) == 0
        target = KCONV_KLEAD_UNFOLD_TARGET if use_kf else KCONV_KLEAD_UNFOLD_XBLOCK_TARGET
        _require_target(target, "CUDA")
        stores_rows_in_kernel = True
        eff_scale = (si * si if fused_w else si) * sf * float(mult)
        attrs = _kgrid_attrs(kg, scale=np.float64(eff_scale), **_mathdx_common())

        def apply_tables(g, gt, v_r, t, conj_src, block, live, wt=None, tw=None):
            kf_args = (klead_unfold_kf(t.lsrc, ns), klead_unfold_kf(t.rsrc, ns)) if use_kf else ()
            if fused_w:
                w_args = (wt, tw.row, tw.trs, tw.lsrc, tw.rsrc, tw.mph, tw.nph,
                          tw.spin, tw.spin if tw.spin_r is None else tw.spin_r)
                conj_attr = int(bool(conj_src)) | (w_conj << 1)
            else:
                w_args, conj_attr = (), int(bool(conj_src))
            return _call_m7(target, g, gt, t, v_r, block, live, (*kf_args, *w_args), conj_attr, attrs)
    else:
        kbox_wparent = rocm_kbox_wparent_target(mesh, kg, ns, 1, 1) if fused_w else None
        kbox = rocm_kbox_target(mesh, kg, "kconv_klead_unfold", ns)
        if kbox is not None or kbox_wparent is not None:
            # KDftKconvKleadUnfoldWParentFfi does not take output_blocks (block is None
            # only), so only advertise stores_rows_in_kernel when unfused kbox owns the
            # call; otherwise sigma_pass_bytes could emit block != None and bypass wparent.
            stores_rows_in_kernel = (kbox is not None) and (kbox_wparent is None)
            attrs = _kgrid_attrs(kg, scale=np.float64(si * sf * float(mult)), cubin_dir=cubin_cache_dir())
            empty_i64 = np.empty((0,), dtype=np.int64)
            wparent_attrs = _kgrid_attrs(
                kg, scale=np.float64(si * sf * float(mult)), scale_w=np.float64(si),
                w_conj_trs=np.int64(w_conj), perm_l=empty_i64, phase_l=empty_i64,
                perm_r=empty_i64, phase_r=empty_i64, cubin_dir=cubin_cache_dir())
            w_prep_local = make_local_kfft_klead(mesh, kg, kind="ifftn", norm=norm) if fused_w else None
        else:
            w_prep_local = ((lambda o: o) if backend == "plan"
                            else make_local_kfft_klead(mesh, kg, kind="ifftn", norm=norm)) if fused_w else None
        if kbox is None:
            _, conv_local = _klead_locals(mesh, kg, norm, mult)

        def apply_tables(g, gt, v_r, t, conj_src, block, live, wt=None, tw=None):
            if fused_w and kbox_wparent is not None and block is None:
                wspin_r_arr = tw.spin if tw.spin_r is None else tw.spin_r
                multi_br = (g.ndim == 6)
                if multi_br:
                    n_br, n_par, mx, _, my, _ = (int(v) for v in g.shape)
                    flat = lambda a: a.reshape(n_br, n_par, mx * ns, my * ns)
                    out_shape = (n_br, n_out, ns, mx, ns, my)
                else:
                    n_par, mx, _, my, _ = (int(v) for v in g.shape)
                    flat = lambda a: a.reshape(n_par, mx * ns, my * ns)
                    out_shape = (n_out, ns, mx, ns, my)
                out = jax.ShapeDtypeStruct(out_shape, g.dtype)
                return jax.ffi.ffi_call(kbox_wparent, out)(
                    flat(g), flat(gt), t.row, t.trs, t.lsrc, t.rsrc, t.mph, t.nph, t.spin,
                    jnp.asarray(kout), v_r, wt, tw.row, tw.trs, tw.lsrc, tw.rsrc,
                    tw.mph, tw.nph, tw.spin, wspin_r_arr,
                    *(() if live is None else (live,)),
                    conj_src=np.int64(bool(conj_src)), **wparent_attrs)
            if fused_w:
                Ow = apply_unfold_load_tables_local(
                    v_r, wt, tw, w_spin_l, None if w_tables.spin_r is None else w_spin_r)
                v_r = w_prep_local(Ow.reshape(nk, int(v_r.shape[1]), int(v_r.shape[2])))
            if kbox is not None:
                return _call_m7(kbox, g, gt, t, v_r, block, live, (), int(bool(conj_src)), attrs)

            def _one(g1, gt1):
                n_par, mx, _, my, _ = (int(v) for v in g1.shape)
                flat = lambda a: a.reshape(n_par, mx * ns, my * ns)
                O = apply_unfold_load_tables_local(flat(g1), flat(jnp.conj(g1) if conj_src else gt1), t, spin_host)
                U = jnp.take(conv_local(jnp.transpose(O, (0, 2, 1, 4, 3)), v_r), jnp.asarray(rows), axis=0)
                if block is not None:
                    idx = x_block_rows(block)
                    U = jnp.where(jnp.asarray(idx < mx)[None, None, :, None, None],
                                  jnp.take(U, jnp.asarray(np.minimum(idx, mx - 1)), axis=2), 0)
                if live is not None:
                    U = jnp.where(live_row_mask(live, int(U.shape[2]))[None, None, :, None, None], U, 0)
                return U
            return jnp.stack([_one(g[b], gt[b]) for b in range(int(g.shape[0]))], axis=0) if g.ndim == 6 else _one(g, gt)

    n_dl = len(DeviceLoadTables._fields)

    def local(g, gt, v_r, *rest, conj_src=False, block=None, has_live=False, placed=False, w_placed=False):
        pos = 0
        wt = rest[pos] if fused_w else None
        pos += int(fused_w)
        live = rest[pos] if has_live else None
        pos += int(has_live)
        t = _resolve_load_tables(tables, rest[pos:pos + n_dl] if placed else ())
        pos += n_dl if placed else 0
        tw = _resolve_load_tables(w_tables, rest[pos:pos + n_dl] if w_placed else ()) if fused_w else None
        return apply_tables(g, gt, v_r, t, conj_src, block, live, wt=wt, tw=tw)

    def _build_sm(multi_br, conj_src, block, placed, w_placed, has_live):
        g_spec = P(None, None, "x", None, "y", None) if multi_br else P(None, "x", None, "y", None)
        u_spec = P(None, None, None, "x", None, "y") if multi_br else P(None, None, "x", None, "y")
        w_spec = P(None, "x", "y")
        in_specs = ((g_spec, g_spec, w_spec) + ((w_spec,) if fused_w else ())
                    + ((P(None),) if has_live else ())
                    + (DEVICE_LOAD_SPECS if placed else ())
                    + (DEVICE_LOAD_SPECS if (fused_w and w_placed) else ()))
        return (partial(local, conj_src=conj_src, block=block, has_live=has_live,
                        placed=placed, w_placed=w_placed), in_specs, u_spec)

    sharded = _cached_sharded(mesh, _build_sm)

    def apply(G, Gt, W_prep, *, conj_partner=False, rows=None, load=None, live=None, Wt=None, w_load=None):
        _check_complex(G, W_prep)
        if G.ndim not in (5, 6):
            raise ValueError(f"k-leading unfold conv expects G ([B,] n_parent, mu, {ns}, nu, {ns}); got {G.shape}")
        multi_br = (G.ndim == 6)
        go = int(multi_br)
        if int(G.shape[go + 2]) != ns or int(G.shape[go + 4]) != ns:
            raise ValueError(f"k-leading unfold conv expects G ([B,] n_parent, mu, {ns}, nu, {ns}); got {G.shape}")
        if conj_partner and Gt is not None:
            raise ValueError("k-leading unfold conv: conj_partner reads conj(G); pass Gt=None")
        if Gt is None:
            if needs_partner and not conj_partner:
                raise ValueError("k-leading unfold conv: the plan has antiunitary rows, so the "
                                 "transposed parent Green Gt is required")
            Gt = G
        mu_g, nu_g = int(G.shape[go + 1]), int(G.shape[go + 3])
        if fused_w:
            if Gt.shape != G.shape or W_prep.shape != (int(w_tables.n_parent), mu_g, nu_g):
                raise ValueError(f"k-leading unfold conv (fused W): Gt {Gt.shape} / Wp {W_prep.shape} do not "
                                 f"match G {G.shape} and n_w={w_tables.n_parent}")
            if Wt is None:
                if w_needs_partner:
                    raise ValueError("k-leading unfold conv (fused W): W tables use pair_transpose, so Wt is required")
                Wt = W_prep
            elif Wt.shape != W_prep.shape:
                raise ValueError(f"k-leading unfold conv (fused W): Wt {Wt.shape} != Wp {W_prep.shape}")
        else:
            if Wt is not None or w_load is not None:
                raise ValueError("k-leading unfold conv: Wt/w_load require w_tables=... at factory build")
            if Gt.shape != G.shape or W_prep.shape != (nk, mu_g, nu_g):
                raise ValueError(f"k-leading unfold conv: Gt {Gt.shape} / W_prep {W_prep.shape} do not "
                                 f"match G {G.shape} and nk={nk}")
        if (int(G.shape[go]) != int(tables.n_parent)
                or mu_g * ns != int(tables.lsrc.shape[1]) or nu_g * ns != int(tables.rsrc.shape[1])):
            raise ValueError(
                f"k-leading unfold conv: G {G.shape} does not match its tables (n_parent="
                f"{tables.n_parent}, endpoints {tables.lsrc.shape[1]}/{tables.rsrc.shape[1]} merged over ns={ns})")
        if rows is not None:
            mx = mu_g // mesh_shape[0]
            x0, bx, xs, xn = rows = tuple(int(v) for v in rows)
            if not (bx >= 1 and xn >= 1 and 0 <= x0 < mx and x0 + bx <= xs):
                raise ValueError(f"k-leading unfold conv: x block {rows} must be pieces [x0, x0+bx) "
                                 f"at stride xs >= x0+bx starting inside the local extent {mx}")
            if rows == (0, mx, mx, 1):
                rows = None
        return sharded(multi_br, bool(conj_partner and needs_partner), rows,
                       load is not None, w_load is not None, live is not None)(
            G, Gt, W_prep, *((Wt,) if fused_w else ()), *(() if live is None else (live,)),
            *(() if load is None else tuple(load)),
            *(() if (not fused_w or w_load is None) else tuple(w_load)))
    apply.stores_rows_in_kernel = stores_rows_in_kernel
    apply.fused_w = fused_w
    return apply


def _vertex_tables(vertices, ns: int, label: str) -> tuple[np.ndarray, np.ndarray]:
    if not 1 <= len(vertices) <= 4:
        raise ValueError(f"k-conv {label}: 1..4 Lorentz vertices per side, got {len(vertices)}")
    perms = [_check_perm(perm, ns, f"{label} vertex {i}") for i, (perm, _) in enumerate(vertices)]
    codes = [_conv_kpair_phase_codes(phase, ns, f"{label} vertex {i}") for i, (_, phase) in enumerate(vertices)]
    return np.concatenate(perms).astype(np.int64), np.concatenate(codes).astype(np.int64)


def make_kconv_lorentz_unfold(mesh: Mesh, kgrid, tables, *, w_tables, left_vertices, right_vertices,
                              store_rows, norm: str | None = "ortho", mult: float = 1.0) -> Callable:
    """Four-current Σ convolution read from raw-parent ``G`` and ``W``: ``fn(G, Gt, W, Wt) -> U``."""
    from symmetry_maps import DEVICE_LOAD_SPECS, DeviceLoadTables, apply_unfold_load_tables_local
    backend = kconv_backend(mesh, kgrid)
    kg = _check_kgrid(kgrid, backend)
    nk = kg[0] * kg[1] * kg[2]
    ns, spin_host, _ = _validate_unfold_tables(mesh, nk, tables, "k-leading lorentz conv")
    _, w_spin_l, _ = _validate_unfold_tables(mesh, nk, w_tables, "k-leading lorentz conv")
    if int(w_tables.conj_trs):
        raise ValueError("k-leading lorentz conv: W tables must use the pair_transpose rule")
    rows, kout = _store_row_map(store_rows, nk, "k-leading lorentz conv")
    n_out = int(rows.size)
    w_spin_r = w_spin_l if w_tables.spin_r is None else np.asarray(w_tables.spin_r)
    needs_partner = bool(np.any(np.asarray(tables.trs)))
    w_partner = bool(np.any(np.asarray(w_tables.trs)))
    perm_l, phase_l = _vertex_tables(left_vertices, ns, "left")
    perm_r, phase_r = _vertex_tables(right_vertices, ns, "right")
    na, nb = len(left_vertices), len(right_vertices)
    if (int(w_spin_l.shape[-1]), int(w_spin_r.shape[-1])) != (na, nb):
        raise ValueError(f"k-leading lorentz conv: W tables act on ({w_spin_l.shape[-1]}, "
                         f"{w_spin_r.shape[-1]}) components; the vertices are ({na}, {nb})")
    si, sf = ffi_fft_scale("ifftn", norm, nk), ffi_fft_scale("fftn", norm, nk)
    n_fields = len(DeviceLoadTables._fields)

    def _unpack(rest, has_live):
        live, loads = (rest[0], rest[1:]) if has_live else (None, rest)
        return (live, _resolve_load_tables(tables, loads[:n_fields]),
                _resolve_load_tables(w_tables, loads[n_fields:]))

    rocm_lorentz_target = None
    if backend != "mathdx":
        # kbox_unfold_kernel.h's WA==1 && WB==1 arm assumes identity vertices.
        scalar_id = (na == 1 and nb == 1
                     and np.array_equal(perm_l, np.arange(ns)) and not np.any(phase_l)
                     and np.array_equal(perm_r, np.arange(ns)) and not np.any(phase_r))
        if na > 1 or nb > 1 or scalar_id:
            rocm_lorentz_target = rocm_kbox_wparent_target(mesh, kg, ns, na, nb)

    if backend == "mathdx":
        _require_target(KCONV_KLEAD_LORENTZ_TARGET, "CUDA")
        attrs = _kgrid_attrs(kg, scale_g=np.float64(si), scale_f=np.float64(sf), mult=np.float64(mult),
                             scale_w=np.float64(si), perm_l=perm_l, phase_l=phase_l, perm_r=perm_r,
                             phase_r=phase_r, **_mathdx_common())

        def local(g, gt, w, wt, *rest, conj_src=False, has_live=False):
            live, t, tw = _unpack(rest, has_live)
            n_par, mx, _, my, _ = (int(d) for d in g.shape)
            flat = lambda a: a.reshape(n_par, mx * ns, my * ns)
            wflat = lambda a: a.reshape(int(w.shape[0]), mx * na, my * nb)
            return jax.ffi.ffi_call(KCONV_KLEAD_LORENTZ_TARGET, jax.ShapeDtypeStruct((n_out, ns, mx, ns, my), g.dtype))(
                flat(g), flat(gt), t.row, t.trs, t.lsrc, t.rsrc, t.mph, t.nph, t.spin,
                jnp.asarray(kout), wflat(w), wflat(wt), tw.row, tw.trs, tw.lsrc, tw.rsrc,
                tw.mph, tw.nph, tw.spin, tw.spin if tw.spin_r is None else tw.spin_r,
                *(() if live is None else (live,)),
                conj_src=np.int64(bool(conj_src)), **attrs)
    elif rocm_lorentz_target is not None:
        attrs = _kgrid_attrs(
            kg, scale=np.float64(si * sf * float(mult)), scale_w=np.float64(si),
            w_conj_trs=np.int64(0), perm_l=perm_l, phase_l=phase_l, perm_r=perm_r,
            phase_r=phase_r, cubin_dir=cubin_cache_dir())

        def local(g, gt, w, wt, *rest, conj_src=False, has_live=False):
            live, t, tw = _unpack(rest, has_live)
            n_par, mx, _, my, _ = (int(d) for d in g.shape)
            flat = lambda a: a.reshape(n_par, mx * ns, my * ns)
            wflat = lambda a: a.reshape(int(w.shape[0]), mx * na, my * nb)
            wspin_r_arr = tw.spin if tw.spin_r is None else tw.spin_r
            return jax.ffi.ffi_call(rocm_lorentz_target, jax.ShapeDtypeStruct((n_out, ns, mx, ns, my), g.dtype))(
                flat(g), flat(gt), t.row, t.trs, t.lsrc, t.rsrc, t.mph, t.nph, t.spin,
                jnp.asarray(kout), wflat(w), wflat(wt), tw.row, tw.trs, tw.lsrc, tw.rsrc,
                tw.mph, tw.nph, tw.spin, wspin_r_arr, *(() if live is None else (live,)),
                conj_src=np.int64(bool(conj_src)), **attrs)
    else:
        prep_local = make_local_kfft_klead(mesh, kg, kind="ifftn", norm=norm)
        forward_local = make_local_kfft_klead(mesh, kg, kind="fftn", norm=norm)
        quarter = np.asarray([1, 1j, -1, -1j], dtype=np.complex128)
        left = [(perm_l[i * ns:(i + 1) * ns], quarter[phase_l[i * ns:(i + 1) * ns]]) for i in range(na)]
        right = [(perm_r[j * ns:(j + 1) * ns], quarter[phase_r[j * ns:(j + 1) * ns]]) for j in range(nb)]

        def local(g, gt, w, wt, *rest, conj_src=False, has_live=False):
            live, t, tw = _unpack(rest, has_live)
            n_par, mx, _, my, _ = (int(d) for d in g.shape)
            flat = lambda a: a.reshape(n_par, mx * ns, my * ns)
            wflat = lambda a: a.reshape(int(w.shape[0]), mx * na, my * nb)
            O = apply_unfold_load_tables_local(flat(g), flat(jnp.conj(g) if conj_src else gt), t, spin_host)
            green = prep_local(jnp.transpose(O, (0, 2, 1, 4, 3)))
            v_r = prep_local(apply_unfold_load_tables_local(wflat(w), wflat(wt), tw, w_spin_l, w_spin_r))
            total = jnp.zeros_like(green)
            for i, (pl, hl) in enumerate(left):
                for j, (pr, hr) in enumerate(right):
                    value = jnp.take(green, jnp.asarray(pl), axis=1) * jnp.asarray(hl).reshape(1, ns, 1, 1, 1)
                    value = jnp.take(value, jnp.asarray(pr), axis=3) * jnp.asarray(np.conj(hr)).reshape(1, 1, 1, ns, 1)
                    total = total + value * v_r[:, None, :, i, None, :, j]
            U = jnp.take(forward_local(total) * mult, jnp.asarray(rows), axis=0)
            return U if live is None else jnp.where(live_row_mask(live, mx)[None, None, :, None, None], U, 0)

    g_spec = P(None, "x", None, "y", None)
    sharded = _cached_sharded(
        mesh, lambda c, placed, has_live: (
            partial(local, conj_src=c, has_live=has_live),
            (g_spec, g_spec, g_spec, g_spec) + ((P(None),) if has_live else ())
            + ((*DEVICE_LOAD_SPECS, *DEVICE_LOAD_SPECS) if placed else ()),
            P(None, None, "x", None, "y")))

    def apply(G, Gt, W, Wt, *, conj_partner=False, load=None, w_load=None, live=None):
        if (load is None) != (w_load is None):
            raise ValueError("k-leading lorentz conv: pass both placed loads or neither")
        _check_complex(G, W)
        if G.ndim != 5 or int(G.shape[2]) != ns or int(G.shape[4]) != ns:
            raise ValueError(f"k-leading lorentz conv expects G (n_parent, mu, {ns}, nu, {ns}); got {G.shape}")
        if conj_partner and Gt is not None:
            raise ValueError("k-leading lorentz conv: conj_partner reads conj(G); pass Gt=None")
        if Gt is None:
            if needs_partner and not conj_partner:
                raise ValueError("k-leading lorentz conv: the plan has antiunitary rows, so the "
                                 "transposed parent Green Gt is required")
            Gt = G
        if Wt is None:
            if w_partner:
                raise ValueError("k-leading lorentz conv: the q plan has antiunitary rows, so the "
                                 "parent W's partner Wt is required")
            Wt = W
        if (Gt.shape != G.shape or Wt.shape != W.shape
                or tuple(W.shape[1:]) != (G.shape[1], na, G.shape[3], nb)
                or int(W.shape[0]) != int(w_tables.n_parent)):
            raise ValueError(f"k-leading lorentz conv: Gt {Gt.shape} / W {W.shape} / Wt {Wt.shape} do "
                             f"not match G {G.shape}, ({na}, {nb}) vertices and {w_tables.n_parent} q parents")
        if (int(G.shape[0]) != int(tables.n_parent)
                or int(G.shape[1]) * ns != int(tables.lsrc.shape[1]) or int(G.shape[3]) * ns != int(tables.rsrc.shape[1])
                or int(W.shape[1]) * na != int(w_tables.lsrc.shape[1]) or int(W.shape[3]) * nb != int(w_tables.rsrc.shape[1])):
            raise ValueError(
                f"k-leading lorentz conv: G {G.shape} / W {W.shape} do not match their tables "
                f"(n_parent={tables.n_parent}, endpoints {tables.lsrc.shape[1]}/{tables.rsrc.shape[1]} "
                f"merged over ns={ns}; W endpoints {w_tables.lsrc.shape[1]}/{w_tables.rsrc.shape[1]})")
        placed = load is not None
        return sharded(bool(conj_partner and needs_partner), placed, live is not None)(
            G, Gt, W, Wt, *(() if live is None else (live,)), *((*load, *w_load) if placed else ()))
    return apply


def make_kfft_klead_unfold(mesh: Mesh, kgrid, tables, *, norm: str | None = "ortho") -> Callable:
    """Interaction R-space transform read from its q wedge: ``fn(Wp, Wt=None, load=None, live=None) -> Y``."""
    from symmetry_maps import DEVICE_LOAD_SPECS, apply_unfold_load_tables_local
    backend = kconv_backend(mesh, kgrid)
    kg = _check_kgrid(kgrid, backend)
    nk = kg[0] * kg[1] * kg[2]
    n_l, spin_l, _ = _validate_unfold_tables(mesh, nk, tables, "k-leading unfold fft", check_mesh=False)
    spin_r = spin_l if tables.spin_r is None else np.asarray(tables.spin_r)
    n_r = int(spin_r.shape[-1])
    conj = int(tables.conj_trs)
    needs_partner = bool(np.any(np.asarray(tables.trs))) and not conj
    if backend == "mathdx":
        _require_target(KFFT_KLEAD_UNFOLD_TARGET, "CUDA")
        native_target, build_attrs, is_rocm = KFFT_KLEAD_UNFOLD_TARGET, _mathdx_common(), False
    else:
        native_target = rocm_kbox_target(mesh, kg, "kfft_klead_unfold", n_l, n_r)
        build_attrs, is_rocm = dict(cubin_dir=cubin_cache_dir()), True
    if native_target is not None:
        attrs = _kgrid_attrs(kg, scale=np.float64(ffi_fft_scale("ifftn", norm, nk)),
                             conj_trs=np.int64(conj), **build_attrs)

        def apply_tables(w, wt, t, live):
            if is_rocm:
                _kbox_prebuild(mesh, 9, kg, n_l, n_r, 0, live is not None)
            out = jax.ShapeDtypeStruct((nk, int(w.shape[1]), int(w.shape[2])), w.dtype)
            return jax.ffi.ffi_call(native_target, out)(
                w, wt, t.row, t.trs, t.lsrc, t.rsrc, t.mph, t.nph, t.spin,
                t.spin if t.spin_r is None else t.spin_r,
                *(() if live is None else (live,)), **attrs)
    else:
        prep_local = (lambda o: o) if backend == "plan" else make_local_kfft_klead(mesh, kg, kind="ifftn", norm=norm)

        def apply_tables(w, wt, t, live):
            O = apply_unfold_load_tables_local(w, wt, t, spin_l, None if tables.spin_r is None else spin_r)
            Y = prep_local(O.reshape(nk, int(w.shape[1]), int(w.shape[2])))
            return Y if live is None else jnp.where(live_row_mask(live, int(w.shape[1]) // n_l, n_l)[None, :, None], Y, 0)

    def local(w, wt, *rest, has_live=False, placed=False):
        live, t = _unpack_live_load(rest, has_live, placed, tables)
        return apply_tables(w, wt, t, live)

    spec = P(None, "x", "y")
    sharded = _cached_sharded(
        mesh, lambda placed, has_live: (
            partial(local, has_live=has_live, placed=placed),
            (spec, spec) + ((P(None),) if has_live else ()) + (DEVICE_LOAD_SPECS if placed else ()),
            spec))

    def fn(Wp, Wt=None, load=None, live=None):
        _check_complex(Wp)
        if Wp.ndim != 3 or int(Wp.shape[1]) % n_l or int(Wp.shape[2]) % n_r:
            raise ValueError(f"k-leading unfold fft expects Wp (n_wedge, mx*{n_l}, my*{n_r}); got {Wp.shape}")
        if int(Wp.shape[0]) != int(tables.n_parent):
            raise ValueError(f"k-leading unfold fft: Wp has {Wp.shape[0]} wedge rows, the tables {tables.n_parent}")
        if Wt is None:
            if needs_partner:
                raise ValueError("k-leading unfold fft: the tables read the transposed partner on "
                                 "antiunitary rows (pair_transpose), so Wt is required")
            Wt = Wp
        return sharded(load is not None, live is not None)(
            Wp, Wt, *(() if live is None else (live,)), *(() if load is None else tuple(load)))
    return fn


def chi_unfold_scratch_bytes(
    kgrid,
    ns: int,
    tile_bytes: int,
    optin: int | None = None,
    *,
    pairs: int | None = None,
    n_parent: int = 1,
    q_store: bool = False,
) -> int:
    """Per-rank runtime scratch bytes for CUDA mode 11 (0 on single arm).

    Matches ``KleadChiUnfoldImpl`` / ``KleadChiUnfoldQ`` in
    ``kconv_mathdx_cuda_ffi.cc``: when the single-arm SMEM kernel fits,
    runtime scratch is 0; otherwise ``KleadChiUnfold`` (``q_store=False``)
    allocates up to ``min(tile_bytes, 1 GiB)`` (or ``chunk * per_pair``
    when ``pairs`` is given), whereas ``KleadChiUnfoldQ`` (``q_store=True``)
    allocates ``chunk * per_pair`` with ``per_pair = nk * (2*ns^2 + 1) * 16``
    and ``chunk = max(1, min(pairs, (1 << 30) // per_pair))`` (up to 1 GiB).
    """
    nx, ny, nz = (int(v) for v in kgrid)
    have = _optin_smem_bytes() if optin is None else int(optin)
    ns_i = int(ns)
    grp = 2 * ns_i * ns_i
    q_stat = (
        (((2 * ny * nz + 15) // 16) * 16 + ((2 * nz + 15) // 16) * 16 + 16)
        if q_store else 0
    )
    if have is not None and grp * (((nx * ny * (nz | 1)) | 1) * 16) + q_stat <= have:
        return 0
    nk = nx * ny * nz
    per_pair = nk * (grp + (1 if q_store else 0)) * 16
    cap = 1 << 30
    if pairs is not None:
        p_i = max(1, int(pairs))
        eff = cap if q_store else max(0, min(int(tile_bytes), cap))
        chunk = max(1, min(p_i, eff // per_pair))
        return chunk * per_pair
    if q_store:
        if int(tile_bytes) <= 1:
            return per_pair
        pairs_upper = max(1, int(tile_bytes) // (16 * max(1, int(n_parent)) * ns_i * ns_i))
        chunk = max(1, min(pairs_upper, cap // per_pair))
        return chunk * per_pair
    return max(per_pair, min(int(tile_bytes), cap))


def klead_unfold_scratch_bytes(kgrid, ns: int, pairs: int, optin: int | None = None,
                               *, fused_w: bool = False) -> int:
    """Per-rank runtime scratch bytes for CUDA mode 7 (0 on single arm)."""
    nx, ny, nz = (int(v) for v in kgrid)
    have = _optin_smem_bytes() if optin is None else int(optin)
    grp = int(ns) * int(ns)
    rs = ((nx * ny * (nz | 1)) | 1) * 16
    if have is not None and (grp + int(fused_w)) * rs <= have and (fused_w or grp > 1 or 4 * grp * rs <= have):
        return 0
    nk = nx * ny * nz
    per_pair = nk * (grp + int(fused_w)) * 16
    if not fused_w and have is not None and int(ns) == 2 and rs <= have:     # arm 2: m7s
        pr = ((ny * (nz | 1)) | 1) * 16
        tile = max(1, have // pr // grp) * grp
        if tile * pr + (tile // grp) * 16 <= have and rs + ny * nz * 8 <= have:
            per_pair += nk * 16
    return max(1, min(int(pairs), (1 << 30) // per_pair)) * per_pair


_ANALYTICAL_DEFAULT_OPTIN_SMEM = 166912


def chi_kconv_scratch_bytes(
    kgrid,
    ns: int,
    tile_bytes: int,
    *,
    mesh: Mesh | None = None,
    platform: str | None = None,
    backend: str | None = None,
    optin: int | None = None,
    pairs: int | None = None,
    n_parent: int = 1,
    q_store: bool | None = None,
) -> int:
    """Platform-neutral per-rank scratch bytes for mode-11 chi0 k-convolution.

    Analytical mode (``platform`` provided): pure analytical calculation with zero
    JAX, driver, or FFI probing.  Live mode (``mesh`` provided): respects
    ``kconv_backend(mesh, kgrid)`` / ``backend`` override and lightweight mock meshes.
    """
    from lxkit import normalize_platform
    tile_b = int(tile_bytes)
    n_par = int(n_parent)
    if platform is not None:
        plat = normalize_platform(platform)
        if plat == "CUDA":
            eff_optin = _ANALYTICAL_DEFAULT_OPTIN_SMEM if optin is None else int(optin)
            q_store_active = (int(ns) in (1, 2, 4)) if q_store is None else bool(q_store)
            return int(chi_unfold_scratch_bytes(
                kgrid, ns, tile_b, optin=eff_optin,
                pairs=pairs, n_parent=n_par, q_store=q_store_active,
            ))
        if plat == "ROCM":
            if kdft_kbox_chi_refusal(kgrid, ns) == "":
                return int(kdft_kbox_chi_scratch_bytes(kgrid, ns, tile_b))
            if kdft_refusal(kgrid) != "":
                return int(chi_unfold_scratch_bytes(
                    kgrid, ns, tile_b, optin=0,
                    pairs=pairs, n_parent=n_par, q_store=False,
                ))
        return 0
    eff_backend = backend
    if eff_backend is None and mesh is not None:
        try:
            eff_backend = kconv_backend(mesh, kgrid)
        except (AttributeError, IndexError, TypeError):
            eff_backend = None
    if eff_backend == "mathdx":
        q_store_active = (int(ns) in (1, 2, 4)) if q_store is None else bool(q_store)
        return int(chi_unfold_scratch_bytes(
            kgrid, ns, tile_b, optin=optin,
            pairs=pairs, n_parent=n_par, q_store=q_store_active,
        ))
    plat = None
    if mesh is not None:
        try:
            from distrib_la import mesh_platform
            plat = normalize_platform(mesh_platform(mesh))
        except Exception:  # noqa: BLE001
            plat = None
    if eff_backend is None and plat == "CUDA":
        q_store_active = (int(ns) in (1, 2, 4)) if q_store is None else bool(q_store)
        return int(chi_unfold_scratch_bytes(
            kgrid, ns, tile_b, optin=optin,
            pairs=pairs, n_parent=n_par, q_store=q_store_active,
        ))
    if plat == "ROCM":
        if not _KDFT_DOWN and kdft_kbox_chi_refusal(kgrid, ns) == "":
            return int(kdft_kbox_chi_scratch_bytes(kgrid, ns, tile_b))
        if _KDFT_DOWN or kdft_refusal(kgrid) != "":
            return int(chi_unfold_scratch_bytes(
                kgrid, ns, tile_b, optin=0,
                pairs=pairs, n_parent=n_par, q_store=False,
            ))
    return 0


def sigma_kconv_scratch_bytes(
    kgrid,
    ns: int,
    pairs: int,
    *,
    mesh: Mesh | None = None,
    platform: str | None = None,
    backend: str | None = None,
    optin: int | None = None,
    fused_w: bool = False,
) -> int:
    """Platform-neutral per-rank scratch bytes for mode-7 Sigma k-convolution.

    Analytical mode (``platform`` provided): pure analytical calculation with zero
    JAX, driver, or FFI probing.  Live mode (``mesh`` provided): respects
    ``kconv_backend(mesh, kgrid)`` / ``backend`` override and lightweight mock meshes.
    """
    from lxkit import normalize_platform
    n_pairs = int(pairs)
    if n_pairs <= 0:
        return 0
    if platform is not None:
        plat = normalize_platform(platform)
        if plat == "CUDA":
            eff_optin = _ANALYTICAL_DEFAULT_OPTIN_SMEM if optin is None else int(optin)
            return int(klead_unfold_scratch_bytes(
                kgrid, ns, n_pairs, optin=eff_optin, fused_w=bool(fused_w),
            ))
        if plat == "ROCM":
            if fused_w and kdft_kbox_wparent_refusal(kgrid, ns, 1, 1) == "":
                return int(kdft_kbox_wparent_scratch_bytes(kgrid, ns, n_pairs))
            if kdft_kbox_refusal(kgrid, ns) == "":
                return int(kdft_kbox_m7_scratch_bytes(kgrid, ns, n_pairs))
            if kdft_refusal(kgrid) != "":
                return int(klead_unfold_scratch_bytes(
                    kgrid, ns, n_pairs, optin=0, fused_w=False,
                ))
        return 0
    eff_backend = backend
    if eff_backend is None and mesh is not None:
        try:
            eff_backend = kconv_backend(mesh, kgrid)
        except (AttributeError, IndexError, TypeError):
            eff_backend = None
    if eff_backend == "mathdx":
        return int(klead_unfold_scratch_bytes(
            kgrid, ns, n_pairs, optin=optin, fused_w=bool(fused_w),
        ))
    plat = None
    if mesh is not None:
        try:
            from distrib_la import mesh_platform
            plat = normalize_platform(mesh_platform(mesh))
        except Exception:  # noqa: BLE001
            plat = None
    if eff_backend is None and plat == "CUDA":
        return int(klead_unfold_scratch_bytes(
            kgrid, ns, n_pairs, optin=optin, fused_w=bool(fused_w),
        ))
    if plat == "ROCM":
        if fused_w and not _KDFT_DOWN and kdft_kbox_wparent_refusal(kgrid, ns, 1, 1) == "":
            return int(kdft_kbox_wparent_scratch_bytes(kgrid, ns, n_pairs))
        if not _KDFT_DOWN and kdft_kbox_refusal(kgrid, ns) == "":
            return int(kdft_kbox_m7_scratch_bytes(kgrid, ns, n_pairs))
        if _KDFT_DOWN or kdft_refusal(kgrid) != "":
            return int(klead_unfold_scratch_bytes(
                kgrid, ns, n_pairs, optin=0, fused_w=False,
            ))
    return 0


_CHI_WRITE_PLACEHOLDER = (1,)


def chi_q_store_ok(mesh: Mesh, kgrid, ns: int, n_out: int) -> bool:
    """True when universal q-row store (CUDA or ROCM) serves this grid."""
    if int(ns) not in (1, 2, 4) or int(n_out) != 1:
        return False
    if kconv_backend(mesh, kgrid) == "mathdx":
        return True
    return rocm_kbox_target(mesh, kgrid, "kconv_chi_unfold_q", ns) is not None


def _make_chi_unfold_impl(mesh: Mesh, kgrid, tables, *, label: str, norm: str | None,
                          scratch_bytes: int | None, n_out: int = 1, complete: bool = False,
                          left_vertices=None, right_vertices=None, sign_c=None) -> Callable:
    """Shared implementation of :func:`make_kconv_chi_unfold` and :func:`make_kconv_chi_vertex`."""
    from symmetry_maps import DEVICE_LOAD_SPECS, apply_unfold_load_tables_local
    is_vertex = left_vertices is not None
    backend = kconv_backend(mesh, kgrid)
    kg = _check_kgrid(kgrid, backend)
    nk = kg[0] * kg[1] * kg[2]
    ns, spin_host, _ = _validate_unfold_tables(mesh, nk, tables, label, require_green_pair=True)
    si, sf = ffi_fft_scale("ifftn", norm, nk), ffi_fft_scale("fftn", norm, nk)
    flat = lambda g: g.reshape(g.shape[0], g.shape[1] * ns, g.shape[3] * ns)
    if is_vertex:
        perm_l, phase_l = _vertex_tables(left_vertices, ns, "chi left")
        perm_r, phase_r = _vertex_tables(right_vertices, ns, "chi right")
        na, nb = len(left_vertices), len(right_vertices)
        if na > 3 or nb > 3:
            raise ValueError("chi vertex: at most three vertices per side")
        n_out = na * nb
        signed = sign_c is not None
        sign_host = np.ones(nk) if sign_c is None else np.asarray(sign_c, dtype=np.float64).reshape(-1)
        if sign_host.shape != (nk,) or not np.all(np.abs(sign_host) == 1.0):
            raise ValueError("chi vertex: sign_c must be (nk,) of +-1")
        q_store = False
    else:
        n_out, complete = int(n_out), bool(complete)
        q_store = chi_q_store_ok(mesh, kg, ns, n_out)

    cuda_target = KCONV_CHI_VERTEX_TARGET if is_vertex else KCONV_CHI_UNFOLD_TARGET
    rocm_factory = "kconv_chi_vertex" if is_vertex else "kconv_chi_unfold"
    if backend == "mathdx":
        _require_target(cuda_target, "CUDA")
        native_target, is_rocm = cuda_target, False
        use_kf = (not is_vertex) and ns <= 2 and chi_unfold_scratch_bytes(kg, ns, 1, q_store=q_store) == 0
    else:
        native_target = rocm_kbox_target(mesh, kg, rocm_factory, ns)
        is_rocm, use_kf = native_target is not None, False

    def _chi_kf_args(t):
        return (klead_unfold_kf(t.lsrc, ns), klead_unfold_kf(t.rsrc, ns)) if use_kf else ()

    apply_q = None
    if native_target is not None:
        build_attrs = dict(cubin_dir=cubin_cache_dir()) if is_rocm else _mathdx_common()
        extra_attrs = (dict(signed_c=np.int64(signed), perm_l=perm_l, phase_l=phase_l,
                            perm_r=perm_r, phase_r=phase_r, na=np.int64(na), nb=np.int64(nb))
                       if is_vertex else dict(complete=np.int64(complete)))

        q_target = None
        if not is_vertex and q_store:
            q_target = KDFT_KCONV_CHI_UNFOLD_Q_TARGET if is_rocm else KCONV_CHI_UNFOLD_Q_TARGET
        if q_target is not None:
            def _apply_q(gv, gc, alpha, gvt, gct, conj_src, t, live, qsel):
                if is_rocm:
                    _kbox_prebuild(mesh, 11, kg, ns, ns,
                                   int(complete) | 4 | (8 if alpha.dtype == jnp.float64 else 0),
                                   live is not None)
                out = jax.ShapeDtypeStruct((1, int(qsel.shape[0]), int(gv.shape[1]), int(gv.shape[3])), jnp.complex128)
                return jax.ffi.ffi_call(q_target, out)(
                    flat(gv), flat(gvt), flat(gc), flat(gct), t.row, t.trs, t.lsrc, t.rsrc,
                    t.mph, t.nph, t.spin, alpha, qsel, *(() if live is None else (live,)), *_chi_kf_args(t),
                    **_kgrid_attrs(kg, si=np.float64(si), sf=np.float64(sf),
                                   conj_trs=np.int64(2 if conj_src else 0), complete=np.int64(complete), **build_attrs))
            apply_q = _apply_q

        def apply_tables(acc, gv, gc, alpha, gvt, gct, conj_src, t, live):
            if scratch_bytes is not None:
                budget = int(scratch_bytes)
            elif is_rocm:
                budget = kdft_kbox_chi_scratch_bytes(kg, ns, int(gv.size) * 16)
            else:
                budget = chi_unfold_scratch_bytes(kg, ns, int(gv.size) * 16, q_store=False)
            base_args = (flat(gv), flat(gvt), flat(gc), flat(gct),
                         t.row, t.trs, t.lsrc, t.rsrc, t.mph, t.nph, t.spin)
            attrs = _kgrid_attrs(kg, si=np.float64(si), conj_trs=np.int64(2 if conj_src else 0),
                                 scratch_bytes=np.int64(budget), **extra_attrs, **build_attrs)
            if is_vertex:
                if is_rocm:
                    _kbox_prebuild(mesh, 11, kg, ns, ns, 2, live is not None)
                call = jax.ffi.ffi_call(native_target, jax.ShapeDtypeStruct(acc.shape, acc.dtype),
                                        input_output_aliases={13: 0})
                return call(*base_args, jnp.ones((1,), jnp.complex128), jnp.asarray(sign_host), acc,
                            *(() if live is None else (live,)), **attrs)
            real_acc = (alpha.dtype == jnp.float64) if acc is None else (acc.dtype == jnp.float64)
            if is_rocm:
                _kbox_prebuild(mesh, 11, kg, ns, ns,
                               int(complete) | (8 if real_acc else 0), live is not None)
            acc_dtype = alpha.dtype if acc is None else acc.dtype
            if acc is None:
                call = jax.ffi.ffi_call(native_target, jax.ShapeDtypeStruct(
                    (n_out, nk, int(gv.shape[1]), int(gv.shape[3])), acc_dtype))
                acc = jnp.zeros(_CHI_WRITE_PLACEHOLDER, acc_dtype)
            else:
                call = jax.ffi.ffi_call(native_target, jax.ShapeDtypeStruct(acc.shape, acc.dtype),
                                        input_output_aliases={12: 0})
            return call(*base_args, alpha, acc, *(() if live is None else (live,)), *_chi_kf_args(t), **attrs)
    else:
        ifft_local = make_local_kfft_klead(mesh, kg, kind="ifftn", norm=norm)
        if is_vertex:
            codes = np.asarray([1, 1j, -1, -1j])
            pl, hl = perm_l.reshape(na, ns), codes[phase_l.reshape(na, ns)]
            pr, hr = perm_r.reshape(nb, ns), codes[phase_r.reshape(nb, ns)]

        def apply_tables(acc, gv, gc, alpha, gvt, gct, conj_src, t, live):
            if conj_src:
                gvt, gct = jnp.conj(gv), jnp.conj(gc)
            _, mx, _, my, _ = (int(v) for v in gv.shape)

            def unfolded(g, gt, sign=None):
                O = apply_unfold_load_tables_local(flat(g), flat(gt), t, spin_host)
                if sign is not None:
                    O = O * jnp.asarray(sign)[:, None, None, None, None]
                return ifft_local(O.reshape(nk, mx * ns, my * ns)).reshape(nk, mx, ns, my, ns)

            if is_vertex:
                lower = unfolded(gv, gvt)
                upper = unfolded(gc, gct, sign_host if signed else None)
                planes = jnp.stack([
                    jnp.einsum("kxayb,ab,kxayb->kxy",
                               jnp.conj(upper[:, :, pl[i]][:, :, :, :, pr[j]]),
                               np.conj(hl[i])[:, None] * hr[j][None, :], lower)
                    for i in range(na) for j in range(nb)])
                if live is not None:
                    planes = jnp.where(live_row_mask(live, mx)[None, None, :, None], planes, 0)
                return acc + planes
            real_acc = (alpha.dtype == jnp.float64) if acc is None else (acc.dtype == jnp.float64)
            if acc is None:
                acc = jnp.zeros((n_out, nk, mx, my), jnp.float64 if real_acc else jnp.complex128)
            chi = jnp.einsum("kxayb,kxayb->kxy", jnp.conj(unfolded(gc, gct)), unfolded(gv, gvt))
            if complete:
                chi = (2.0 * jnp.real(chi)) if real_acc else (chi + jnp.conj(chi))
            if live is not None:
                chi = jnp.where(live_row_mask(live, mx)[None, :, None], chi, 0)
            return acc + alpha[:, None, None, None] * chi[None]

    g_spec, acc_spec = P(None, "x", None, "y", None), P(None, None, "x", "y")
    if is_vertex:
        def local_v(acc, gv, gc, gvt, gct, *rest, conj_src=False, placed=False, has_live=False):
            live, t = _unpack_live_load(rest, has_live, placed, tables)
            return apply_tables(acc, gv, gc, None, gvt, gct, conj_src, t, live)

        sharded = _cached_sharded(
            mesh, lambda conj_src, placed, has_live: (
                partial(local_v, conj_src=conj_src, placed=placed, has_live=has_live),
                (acc_spec, g_spec, g_spec, g_spec, g_spec) + ((P(None),) if has_live else ())
                + (DEVICE_LOAD_SPECS if placed else ()), acc_spec))

        def fn(acc, Gv, Gc, Gvt=None, Gct=None, load=None, live=None):
            _check_complex(acc, Gv, Gc)
            Gvt, Gct, conj_src = _check_green_pair(Gv, Gc, Gvt, Gct, ns, label)
            if tuple(acc.shape) != (n_out, nk, int(Gv.shape[1]), int(Gv.shape[3])):
                raise ValueError(f"{label}: acc {acc.shape} is not ({n_out}, {nk}, mu, nu)")
            return sharded(conj_src, load is not None, live is not None)(
                acc, Gv, Gc, Gvt, Gct, *(() if live is None else (live,)), *(() if load is None else tuple(load)))
        return fn

    def local(acc, gv, gc, alpha, gvt, gct, *rest, conj_src=False, placed=False, has_live=False):
        live, t = _unpack_live_load(rest, has_live, placed, tables)
        return apply_tables(acc, gv, gc, alpha, gvt, gct, conj_src, t, live)

    def local_write(*args, **kw):
        return local(None, *args, **kw)

    def local_q(qsel, gv, gc, alpha, gvt, gct, *rest, conj_src=False, placed=False, has_live=False):
        live, t = _unpack_live_load(rest, has_live, placed, tables)
        return apply_q(gv, gc, alpha, gvt, gct, conj_src, t, live, qsel)

    sharded = _cached_sharded(
        mesh, lambda conj_src, placed, has_live, write=False: (
            partial({False: local, True: local_write, "q": local_q}[write],
                    conj_src=conj_src, placed=placed, has_live=has_live),
            {False: (acc_spec,), True: (), "q": (P(None),)}[write]
            + (g_spec, g_spec, P(None), g_spec, g_spec)
            + ((P(None),) if has_live else ()) + (DEVICE_LOAD_SPECS if placed else ()), acc_spec))

    def fn(acc, Gv, Gc, alpha, Gvt=None, Gct=None, load=None, live=None, rows=None):
        write = acc is None
        if rows is not None and not (write and q_store):
            raise ValueError(f"{label}: rows= takes acc=None on a grid with fn.q_store (CUDA universal m11q, n_out 1)")
        real_acc = (alpha.dtype == jnp.float64) if write else (acc.dtype == jnp.float64)
        if real_acc:
            if not complete or rows is not None:
                raise ValueError(f"{label}: float64 acc/alpha requires complete=True and rows=None")
            if alpha.dtype != jnp.float64 or (not write and acc.dtype != jnp.float64):
                raise TypeError(f"{label}: float64 acc and alpha must both have dtype float64")
            _check_complex(Gv, Gc)
        else:
            _check_complex(*(() if write else (acc,)), Gv, Gc, alpha)
        Gvt, Gct, conj_src = _check_green_pair(Gv, Gc, Gvt, Gct, ns, label)
        acc_shape = (n_out, nk, int(Gv.shape[1]), int(Gv.shape[3])) if write else tuple(acc.shape)
        if acc_shape != (n_out, nk, int(Gv.shape[1]), int(Gv.shape[3])) or alpha.shape != (n_out,):
            raise ValueError(f"{label}: acc {acc_shape} / alpha {alpha.shape} do not match "
                             f"n_out={n_out}, nk={nk} and G {Gv.shape}")
        if rows is not None:
            if isinstance(rows, (list, tuple, np.ndarray)):
                q = np.asarray(rows)
                if q.ndim != 1 or q.size < 1 or q.min() < 0 or q.max() >= nk:
                    raise ValueError(f"{label}: rows= takes 1 to n q rows in [0, {nk}); got {q.tolist()}")
                q = jnp.asarray(q.astype(np.int32))
            else:
                q = rows
            return sharded(conj_src, load is not None, live is not None, "q")(
                q, Gv, Gc, alpha, Gvt, Gct, *(() if live is None else (live,)),
                *(() if load is None else tuple(load)))
        return sharded(conj_src, load is not None, live is not None, write)(
            *(() if write else (acc,)), Gv, Gc, alpha, Gvt, Gct, *(() if live is None else (live,)),
            *(() if load is None else tuple(load)))
    fn.q_store = q_store
    return fn


def make_kconv_chi_unfold(mesh: Mesh, kgrid, tables, *, n_out: int, complete: bool,
                          norm: str | None = "ortho", scratch_bytes: int | None = None) -> Callable:
    """Mode 11 χ₀ pass from raw-parent Greens: ``fn(acc, Gv, Gc, alpha, Gvt=None, Gct=None, load=None, live=None, rows=None)``."""
    return _make_chi_unfold_impl(mesh, kgrid, tables, label="k-leading chi unfold", norm=norm,
                                 scratch_bytes=scratch_bytes, n_out=n_out, complete=complete)


def make_kconv_chi_vertex(mesh: Mesh, kgrid, tables, *, left_vertices, right_vertices,
                          sign_c=None, norm: str | None = "ortho",
                          scratch_bytes: int | None = None) -> Callable:
    """Mode 11 χ₀ pass with channel vertices: ``fn(acc, Gv, Gc, Gvt=None, Gct=None, load=None, live=None) -> acc``."""
    return _make_chi_unfold_impl(mesh, kgrid, tables, label="chi vertex", norm=norm,
                                 scratch_bytes=scratch_bytes, left_vertices=left_vertices,
                                 right_vertices=right_vertices, sign_c=sign_c)


def kconv_kminor_out_shape(x_shape, out_layout: int) -> tuple[int, ...]:
    """Output shape of :func:`make_kconv_kminor` for ``X`` of ``x_shape``."""
    d0, d1, d2, d3, d4, nk = (int(v) for v in x_shape)
    if out_layout == 0:
        return (d0, d1, d2, d3, d4, nk)
    if out_layout == 1:
        return (d0, nk, d3, d1, d4, d2)
    raise ValueError(f"out_layout must be 0 or 1, got {out_layout!r}")


def kminor_workspace_bytes(kgrid, x_shape, dtype, *, mode: int = 4, out_layout: int = 1) -> int:
    """Exact per-rank dynamic scratch of the ROCm k-minor provider, in bytes.

    ``x_shape`` is the rank-local input geometry, not the global tensor.
    The loaded leg evaluates its own CPU-only plan. A missing query or a
    refused geometry names a rebuild/refusal; it never guesses zero bytes.
    CUDA's one-pass mathdx route and the XLA FFT route do not use this query.
    """
    from ffi.common import ffi_loader
    shape = tuple(int(v) for v in x_shape)
    kg = tuple(int(v) for v in kgrid)
    itemsize = int(np.dtype(dtype).itemsize)
    if len(kg) != 3 or len(shape) != 6 or min(shape) < 0 or shape[-1] != math.prod(kg):
        raise ValueError(f"GATE kminor-workspace: invalid local shape {shape} for grid {kg}")
    if np.dtype(dtype).kind != "c" or itemsize not in (8, 16):
        raise ValueError(f"GATE kminor-workspace: want complex64/complex128, got {dtype}")
    library = ffi_loader.get_lib("ROCM")
    try:
        query = library.lrx_kminor_workspace_bytes
    except AttributeError as exc:
        raise RuntimeError("GATE kminor-workspace-query: the loaded ROCm leg lacks "
            "lrx_kminor_workspace_bytes_rocm; rebuild it from this checkout with "
            "config/frontier/build_ffi_rocm.sh in a new build directory") from exc
    rows, stride = math.prod(shape[:-1]), math.prod(shape[1:-1])
    if any(not -(1 << 31) <= v < (1 << 31) for v in (*kg, int(mode), int(out_layout))) or max(rows, stride) >= (1 << 63):
        raise ValueError("GATE kminor-workspace-query: geometry exceeds C query integer range")
    result = int(query(*kg, int(mode), int(out_layout), rows, stride, itemsize))
    if result < 0:
        raise ValueError(f"GATE kminor-workspace-query: provider refused local shape {shape}, "
                         f"grid {kg}, mode {mode}, layout {out_layout} (status {result})")
    return result


def _kminor_out_spec(x_spec: P, out_layout: int) -> P:
    ax = tuple(x_spec)
    return P(*ax) if out_layout == 0 else P(ax[0], ax[5], ax[3], ax[1], ax[4], ax[2])


def make_local_kconv_kminor(mesh: Mesh, kgrid, *, norm: str | None = "ortho",
                            mult: float = 1.0, out_layout: int = 0) -> Callable:
    """Rank-local ``fn(X, K_R) -> U`` of :func:`make_kconv_kminor`."""
    if out_layout not in (0, 1):
        raise ValueError(f"out_layout must be 0 or 1, got {out_layout!r}")
    backend = kconv_backend(mesh, kgrid, kminor=True)
    kg = _check_kgrid(kgrid, backend)
    nk = kg[0] * kg[1] * kg[2]
    scale = ffi_fft_scale("ifftn", norm, nk) * ffi_fft_scale("fftn", norm, nk) * float(mult)
    if nk == 1:
        def _gamma(x, k_r):
            _check_complex(x, k_r)
            if x.ndim != 6 or k_r.ndim != 3 or int(x.shape[5]) != 1 or int(k_r.shape[2]) != 1:
                raise ValueError(
                    f"k-minor conv (nk=1) expects X (d0..d4, 1) and K (d1, d2, 1); "
                    f"got {x.shape} / {k_r.shape}")
            u = x * k_r[None, :, :, None, None, :]
            if scale != 1.0:
                u = u * jnp.asarray(scale, dtype=x.real.dtype)
            return u if out_layout == 0 else jnp.transpose(u, (0, 5, 3, 1, 4, 2))
        return _gamma
    if backend == "plan":
        _require_target(HOST_KCONV_KMINOR_TARGET, "cpu")
        target, build_attrs = HOST_KCONV_KMINOR_TARGET, {}
    else:
        target, build_attrs = _resolve_rows_target(
            mesh, kg, backend=backend, cuda_target=KCONV_KMINOR_TARGET, rocm_factory="kconv_kminor")
    if target is not None:
        attrs = _kgrid_attrs(kg, scale=np.float64(scale), out_layout=np.int64(out_layout), **build_attrs)
        kw = {"input_output_aliases": {0: 0}} if out_layout == 0 else {}

        def _native(x, k_r):
            _check_complex(x, k_r)
            out = jax.ShapeDtypeStruct(kconv_kminor_out_shape(x.shape, out_layout), x.dtype)
            return jax.ffi.ffi_call(target, out, **kw)(x, k_r, **attrs)
        return _native

    def _xla(x, k_r):
        _check_complex(x, k_r)
        if _uses_kdft(kg, backend):
            u = _kdft(_kdft(x, kg, "ifftn", kminor=True) * k_r[None, :, :, None, None, :],
                      kg, "fftn", kminor=True) * scale
        else:
            lead = jnp.moveaxis(x, -1, 0)
            u = _kfft(_kfft(lead, kg, "ifftn", backend)
                      * jnp.moveaxis(k_r, -1, 0)[:, None, :, :, None, None], kg, "fftn", backend)
            u = jnp.moveaxis(u * scale, 0, -1)
        return u if out_layout == 0 else jnp.transpose(u, (0, 5, 3, 1, 4, 2))
    return _xla


def make_kconv_kminor(mesh: Mesh, kgrid, x_spec: P, k_spec: P, *,
                      norm: str | None = "ortho", mult: float = 1.0,
                      out_layout: int = 0) -> Callable:
    """Sharded BSE k-MINOR stored-kernel convolution ``fn(X, K_R) -> U``."""
    if out_layout not in (0, 1):
        raise ValueError(f"out_layout must be 0 or 1, got {out_layout!r}")
    kg = _check_kgrid(kgrid, kconv_backend(mesh, kgrid, kminor=True))
    nk = kg[0] * kg[1] * kg[2]
    xax, kax = tuple(x_spec), tuple(k_spec)
    if len(xax) != 6 or xax[5] is not None or len(kax) != 3 or kax[2] is not None \
            or (kax[0], kax[1]) != (xax[1], xax[2]):
        raise ValueError(f"k-minor conv wants X (d0..d4, nk) and K (d1, d2, nk) with k "
                         f"replicated and (d1, d2) on the same mesh axes; got {x_spec} / {k_spec}")
    sm = _sharded(make_local_kconv_kminor(mesh, kg, norm=norm, mult=mult, out_layout=out_layout),
                  mesh, (x_spec, k_spec), _kminor_out_spec(x_spec, out_layout))

    def conv(X, K_R):
        _check_complex(X, K_R)
        if X.ndim != 6 or K_R.ndim != 3 or int(X.shape[5]) != nk or int(K_R.shape[2]) != nk:
            raise ValueError(f"k-minor conv expects X (d0..d4, {nk}) and K (d1, d2, {nk}); "
                             f"got {X.shape} / {K_R.shape}")
        return sm(X, K_R)
    return conv


# =============================================================================
# LocalFourierPlan device legs (``common.fourier_plan.LocalFourierPlan``)
# =============================================================================
FOURIER_PLAN_TARGET = "lorrax_fourier_plan_mathdx"
FOURIER_PLAN_TARGETS = {"CUDA": FOURIER_PLAN_TARGET, "ROCM": "lorrax_fourier_plan_rocm"}
_FOURIER_PLAN_ATTRS = {"CUDA": ("mathdx_root", "cubin_dir"), "ROCM": ("cubin_dir",)}
PAIR_MATHDX_MIN_VERSION = (25, 6, 0)
PAIR_MATHDX_WHEELS = ("25.6.0",)


def _parse_version_tuple(ver: str | None) -> tuple[int, int, int] | None:
    if not ver:
        return None
    parts: list[int] = []
    for tok in str(ver).strip().split("."):
        digits = ""
        for ch in tok:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    if not parts:
        return None
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def _mathdx_wheel_supported(wheel: str | None) -> bool:
    if wheel in PAIR_MATHDX_WHEELS:
        return True
    parsed = _parse_version_tuple(wheel)
    return parsed is not None and parsed >= PAIR_MATHDX_MIN_VERSION

_FOURIER_PLAN_ANNOUNCE = {
    "CUDA": "(cuBLAS Fourier GEMMs, the fused cuBLASDx pair on a validated nvidia-mathdx "
            "wheel, one cuFFT group)",
    "ROCM": "(rocBLAS Fourier GEMMs, one hipFFT group, hipRTC remap; no fused pair)",
}


def require_fourier_plan(mesh: Mesh, *, announce: bool = True) -> str:
    """Startup check of ``LocalFourierPlan``'s leg on ``mesh``."""
    from ffi.gate import announce_once, mesh_ffi_platform
    leg = mesh_ffi_platform(mesh)
    target = FOURIER_PLAN_TARGETS.get(leg)
    if target is None:
        return "xla"
    _require_target(target, leg)
    if announce:
        announce_once(("fourier_plan", leg.lower()),
                      f"[fourier_plan] LocalFourierPlan {leg} leg: {target} "
                      f"{_FOURIER_PLAN_ANNOUNCE[leg]}", scope="rank0", emit=True)
    return "ffi"


def fourier_plan_build_attrs(leg: str, *, n_gemm: int) -> dict:
    """Build attributes for ``leg``'s :data:`FOURIER_PLAN_TARGETS` row."""
    names = _FOURIER_PLAN_ATTRS[leg]
    if "mathdx_root" in names:
        pair = pair_build_attrs() if n_gemm >= 2 else {}
        return {k: pair.get(k, "") for k in names}
    return {k: cubin_cache_dir() for k in names}


def fourier_plan_supports_fused_pair(leg: str, build_attrs: dict | None = None) -> bool:
    """True when ``LocalFourierPlan``'s native leg supports fusing a 2-axis GEMM pair."""
    from lxkit import normalize_platform
    return normalize_platform(leg) == "CUDA" and bool((build_attrs or {}).get("mathdx_root"))


def fourier_plan_pre_phase_before_gemm(leg: str) -> bool:
    """True when ``LocalFourierPlan``'s native leg applies ``pre_kvecs`` before the leading GEMM."""
    from lxkit import normalize_platform
    return normalize_platform(leg) == "ROCM"


def pair_build_attrs(*, wait_prewarm: bool = False) -> dict:
    """Fused cuBLASDx pair build attributes when installed wheel meets :data:`PAIR_MATHDX_MIN_VERSION`, else ``{}``.

    ``wait_prewarm`` defaults to ``False`` so JAX tracing/lowering never blocks
    on background ``PrewarmPool`` builds before WFN I/O completes.
    """
    from ffi.gate import announce_once
    root = mathdx_root()
    wheel = _pkg_version_cached("nvidia-mathdx")
    if not _mathdx_wheel_supported(wheel):
        min_str = ".".join(str(v) for v in PAIR_MATHDX_MIN_VERSION)
        announce_once(("fourier_plan", "pair-wheel", wheel),
                      f"[fourier_plan] fused pair off: nvidia-mathdx {wheel} is below minimum "
                      f"version {min_str}; GEMM pairs run as the cuBLAS chain "
                      f"(upgrade nvidia-mathdx >= {min_str})", scope="rank0")
        return {}
    cdir = cubin_cache_dir()
    if wait_prewarm:
        wait_prewarm_ready()
    return dict(mathdx_root=root, cubin_dir=cdir)


def _fourier_plan_workspace_bytes(x_shape, attrs):
    """Exact temporary arena bytes for the loaded ROCm plan (never guesses zero on failure)."""
    import ctypes
    from ffi.common import ffi_loader
    library = ffi_loader.get_lib("ROCM")
    try:
        query = library.lrx_fourier_plan_workspace_bytes
    except AttributeError as exc:
        raise RuntimeError("GATE fourier-plan-workspace: the loaded ROCm leg lacks "
                           "the plan query; rebuild the whole native pair") from exc
    i64 = ctypes.POINTER(ctypes.c_int64)
    arrays = [attrs[k] for k in ("n", "kin", "kout", "in_idx", "out_idx",
                                "sup_in", "sup_out", "gemm")]
    size, error = ctypes.c_uint64(), ctypes.create_string_buffer(512)
    d = len(attrs["n"])
    status = query(d, math.prod(x_shape[:-d]),
        *(a.ctypes.data_as(i64) for a in arrays),
        attrs["scale"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        attrs["order"].ctypes.data_as(i64), len(attrs["order"]), int(attrs["sign"]),
        ctypes.byref(size), error, ctypes.sizeof(error))
    if status:
        raise RuntimeError("GATE fourier-plan-workspace: "
                           + error.value.decode("utf-8", errors="replace"))
    return int(size.value)


def fourier_plan_ffi(x, *, n, kin, kout, in_idx, out_idx, sup_in, sup_out, gemm, scale,
                     order, sign, leg="CUDA", mathdx_root="", cubin_dir="",
                     pre_kvecs=None, post_kvecs=None):
    """Custom call of ``leg``'s :data:`FOURIER_PLAN_TARGETS` row over the ``len(n)`` trailing axes."""
    d = len(n)
    out = jax.ShapeDtypeStruct(tuple(x.shape[:-d]) + tuple(int(k) for k in kout), x.dtype)
    i64 = lambda v: np.ascontiguousarray(v, dtype=np.int64)
    build = dict(mathdx_root=mathdx_root, cubin_dir=cubin_dir)
    attrs = dict(n=i64(n), kin=i64(kin), kout=i64(kout), in_idx=i64(in_idx), out_idx=i64(out_idx),
        sup_in=i64(sup_in), sup_out=i64(sup_out), gemm=i64(gemm),
        scale=np.ascontiguousarray(scale, dtype=np.float64), order=i64(order), sign=np.int64(sign),
        **{k: build[k] for k in _FOURIER_PLAN_ATTRS[leg]})
    if pre_kvecs is None and post_kvecs is None:
        args = (x,)
    elif pre_kvecs is None:
        args = (x, jnp.asarray(post_kvecs, dtype=jnp.float64))
    else:
        post_arg = (jnp.zeros((0, d), dtype=jnp.float64) if post_kvecs is None
                    else jnp.asarray(post_kvecs, dtype=jnp.float64))
        args = (x, jnp.asarray(pre_kvecs, dtype=jnp.float64), post_arg)
    ffi_kw = {}
    if getattr(jax.ffi.ffi_call, "__module__", "").startswith("jax."):
        # CUDA no-phase custom call handles arbitrary leading batch dims natively; ROCm
        # workspace size depends on the rank-local batch count so vmap runs sequentially.
        ffi_kw["vmap_method"] = (
            "expand_dims" if (leg == "CUDA" and pre_kvecs is None and post_kvecs is None)
            else "sequential"
        )
    if leg == "ROCM":
        workspace = jax.ShapeDtypeStruct((_fourier_plan_workspace_bytes(x.shape, attrs),), jnp.uint8)
        return jax.ffi.ffi_call(FOURIER_PLAN_TARGETS[leg], (out, workspace), **ffi_kw)(*args, **attrs)[0]
    return jax.ffi.ffi_call(FOURIER_PLAN_TARGETS[leg], out, **ffi_kw)(*args, **attrs)


# ---------------------------------------------------------------------------------------------
# ROCM route receipts.  Every public factory, built on a ROCm mesh outside xla_reference(),
# announces once (rank 0, per factory, k-grid and route) the route it took: its own native kdft
# target, or the XLA composition and the kdft targets that composition calls inside.  The CUDA
# and cpu legs are untouched (the wrapper returns the factory's result unchanged and prints only
# on ROCM).  A nested factory reports into the outermost one, so one receipt names the whole route.
# ---------------------------------------------------------------------------------------------
_ROUTE_TRACE = _ThreadLocalStack()


def _note_rocm_target(target: str | None) -> None:
    """Record a kdft target chosen while a ROCm factory is being built (no-op outside one)."""
    if target is not None and _ROUTE_TRACE:
        _ROUTE_TRACE[-1].append(target)


def _rocm_route_name(factory_name: str) -> str:
    """``make_local_kconv_klead`` -> ``kconv_klead``: the router-table spelling of a factory."""
    n = factory_name.removeprefix("make_").removeprefix("local_")
    return {"fused_conv_kpair": "kconv_pair", "fused_conv_kparent": "kconv_parent",
            "fused_conv_kplane": "kconv_plane"}.get(n, n)


_ROCM_OWN_EXTRA_TARGETS = {
    "kconv_parent": (KDFT_KCONV_PARENT_CONJ_TARGET,),
    "kconv_plane": (KDFT_KCONV_PLANE_CONJ_TARGET,),
    "kconv_chi_unfold": (KDFT_KCONV_CHI_UNFOLD_Q_TARGET,),
    "kconv_klead_unfold": (KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET,),
    "kconv_lorentz_unfold": (KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET,),
}


def _rocm_route_receipt(factory: Callable) -> Callable:
    name = _rocm_route_name(factory.__name__)
    _sig: list = []

    @functools.wraps(factory)
    def built(mesh, *args, **kwargs):
        if _MATHDX_PROBE_DEFERRED[0]:
            _ensure_mathdx_probed(mesh)
        if _KDFT_PROBE_DEFERRED[0]:
            _ensure_kdft_probed(mesh)
        from ffi.gate import announce_once, mesh_ffi_platform
        try:
            rocm = not _XLA_REFERENCE and mesh_ffi_platform(mesh) == "ROCM"
        except (AttributeError, IndexError, TypeError):  # not a Mesh: the factory itself refuses it
            rocm = False
        if not rocm:
            return factory(mesh, *args, **kwargs)
        _ROUTE_TRACE.append([])
        try:
            fn = factory(mesh, *args, **kwargs)
        finally:
            used = list(dict.fromkeys(_ROUTE_TRACE.pop()))
        if _ROUTE_TRACE:                                  # nested: the outer factory announces
            _ROUTE_TRACE[-1].extend(used)
            return fn
        own_primary = (_ROCM_KLEAD_TARGETS.get(name) or _ROCM_KBOX_TARGETS.get(name)
                       or _ROCM_OUTER_TARGETS.get(name) or _ROCM_PAIR_TARGETS.get(name))
        own_set = ({own_primary} if own_primary is not None else set()) | set(_ROCM_OWN_EXTRA_TARGETS.get(name, ()))
        if own_set and any(t in used for t in own_set):
            route = " + ".join(used)
        else:
            route = "XLA" + (f" around {' + '.join(used)}" if used else " (no native ROCM target)")
        if not _sig:
            import inspect
            _sig.append(inspect.signature(factory))
        kg = _sig[0].bind_partial(mesh, *args, **kwargs).arguments.get("kgrid")
        grid = None if kg is None else tuple(int(v) for v in kg)
        announce_once(("kconv", "rocm-route", name, grid, route),
                      f"[kconv] k-convolution router: ROCM {name} k-grid {grid} -> {route}", scope="rank0")
        return fn
    return built


for _f in [n for n in __all__ if n.startswith("make_")]:
    globals()[_f] = _rocm_route_receipt(globals()[_f])
del _f
