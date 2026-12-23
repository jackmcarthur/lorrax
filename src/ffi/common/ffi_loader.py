"""Locate, load, and register the LORRAX FFI shared libraries.

Plain C shared objects loaded via :class:`ctypes.CDLL`, one per XLA platform
(:data:`lxkit.legs.LEGS`), registering shared target names under platform keys
so ``jax.ffi.ffi_call`` sites stay platform-agnostic:

    CUDA  liblorrax_ffi.so       cuSOLVERMp/cuBLAS/phdf5/mathdx k-conv
    ROCM  liblorrax_ffi_rocm.so  phdf5 / ELPA / kdft (hipRTC) / rocSOLVER
    cpu   liblorrax_ffi_host.so  phdf5 / ScaLAPACK / FFTW3-ABI / CBLAS GEMM

Environment overrides: ``LORRAX_FFI_SO`` (CUDA), ``LORRAX_FFI_ROCM_SO`` (ROCM),
``LORRAX_FFI_HOST_SO`` (cpu).
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
import warnings
from pathlib import Path
from typing import Dict, Optional

from ffi import _services

_services.ensure_on_path()

import jax
import jax.ffi
from lxkit import FFI_PLATFORM_MAP, device_vendor, native_provider as _native
from lxkit import LEGS, accelerator_leg_to_open_first
from lxkit import platform_from_env  # noqa: F401  (re-exported: pre-backend platform key)

from ffi.common.families import built_prefixes as _built_prefixes

__all__ = ["get_lib", "has_target", "probe_target", "has_phdf5_read",
           "has_phdf5_write", "loaded_lib_path", "platform_from_env",
           "LORRAX_FFI_ABI_VERSION", "FfiAbiMismatch"]

_LOG = logging.getLogger(__name__)
_LOCK = threading.RLock()
_LIBS: Dict[str, ctypes.CDLL] = {}
_LIB_PATHS: Dict[str, str] = {}
_PHDF5_HANDLE_PLATFORMS: Dict[int, str] = {}

# XLA FFI handler symbols (plain C via XLA_FFI_DEFINE_HANDLER_SYMBOL), per leg.
_CUDA_TARGET_SYMBOLS = {
    "lorrax_cusolvermp_eigh": "EighMpFfi",
    "lorrax_cusolvermp_batched_eigh": "CusolverMpBatchedEighFfi",
    "lorrax_cusolvermp_batched_eigh_donated": "CusolverMpBatchedEighDonatedFfi",
    "lorrax_cusolvermp_batched_potrf": "CusolverMpBatchedPotrfFfi",
    "lorrax_cusolvermp_batched_potrs": "CusolverMpBatchedPotrsFfi",
    "lorrax_cusolvermp_batched_solve_lu_factors": "CusolverMpBatchedSolveLuFactorsFfi",
    "lorrax_cusolvermp_batched_solve_lu_rm": "CusolverMpBatchedSolveLuRowMajorFfi",
    "lorrax_cusolvermp_batched_solve_lu_rm_donated": "CusolverMpBatchedSolveLuRowMajorDonatedFfi",
    "lorrax_cublas_local_active_range_gemm": "CublasLocalActiveRangeGemmFfi",
    "lorrax_cublas_local_active_range_gemm_out": "CublasLocalActiveRangeGemmOutFfi",
    "lorrax_cublas_local_prepared_active_range_gemm": "CublasLocalPreparedActiveRangeGemmFfi",
    "lorrax_active_gemm_device": "ActiveGemmDeviceFfi",
    "lorrax_active_gemm_device_out": "ActiveGemmDeviceOutFfi",
    "lorrax_lg_project": "LgProjectFfi",
    # NVIDIA mathdx k-convolution family (cpp/cufft/kconv_mathdx_cuda_ffi.cc).
    "lorrax_mathdx_kconv_pair": "KConvMathdxPairCudaFfi",
    "lorrax_mathdx_kconv_parent": "KConvMathdxParentCudaFfi",
    "lorrax_mathdx_kconv_plane": "KConvMathdxPlaneCudaFfi",
    "lorrax_mathdx_kconv_klead": "KConvMathdxKleadCudaFfi",
    "lorrax_mathdx_kconv_klead_outer": "KConvMathdxKleadOuterCudaFfi",
    "lorrax_mathdx_kconv_klead_outer_ksum": "KConvMathdxKleadOuterKsumCudaFfi",
    "lorrax_mathdx_kconv_klead_outer_decode": "KConvMathdxKleadOuterDecodeCudaFfi",
    "lorrax_mathdx_kconv_klead_unfold_xblock": "KConvMathdxKleadUnfoldXBlockCudaFfi",
    "lorrax_mathdx_kconv_klead_unfold_kf": "KConvMathdxKleadUnfoldKfCudaFfi",
    "lorrax_mathdx_kconv_klead_lorentz_wparent": "KConvMathdxKleadLorentzWParentCudaFfi",
    "lorrax_mathdx_kfft_klead_unfold": "KFftMathdxKleadUnfoldCudaFfi",
    "lorrax_mathdx_kconv_chi_unfold": "KConvMathdxChiUnfoldCudaFfi",
    "lorrax_mathdx_kconv_chi_unfold_q": "KConvMathdxChiUnfoldQCudaFfi",
    "lorrax_mathdx_kconv_chi_vertex": "KConvMathdxChiVertexCudaFfi",
    "lorrax_mathdx_kfft_klead": "KFftMathdxKleadCudaFfi",
    "lorrax_mathdx_kconv_kminor": "KConvMathdxKminorCudaFfi",
    "lorrax_mathdx_kfft_kminor": "KFftMathdxKminorCudaFfi",
    "lorrax_mathdx_plane_fft_gather": "PlaneFftGatherMathdxCudaFfi",
    "lorrax_fourier_plan": "LorraxFourierPlanCudaFfi",
    "lorrax_fourier_plan_mathdx": "LorraxFourierPlanMathdxCudaFfi",
    "lorrax_phdf5_write": "PhdfWriteFfi",
    "lorrax_phdf5_write_independent": "PhdfWriteIndependentFfi",
    "lorrax_phdf5_read": "PhdfReadFfi",
    "lorrax_phdf5_read_kchunk_union": "PhdfReadKchunkUnionFfi",
    "lorrax_phdf5_read_multi": "PhdfReadMultiFfi",
}

# Host leg targets (platform="cpu").  C++ symbols carry the HostFfi suffix so
# device and host .so's can coexist under RTLD_GLOBAL without ODR collision.
_HOST_TARGET_SYMBOLS = {
    "lorrax_scalapack_batched_solve_lu_factors": "ScalapackBatchedSolveLuFactorsHostFfi",
    "lorrax_scalapack_eigh": "ScalapackEighHostFfi",
    "lorrax_mklfft_flat_k": "MklFftFlatKHostFfi",
    "lorrax_mklfft_gw_conv": "MklFftGwConvHostFfi",
    "lorrax_mklfft_kconv_kminor": "MklFftKminorConvHostFfi",
    "lorrax_mklfft_kconv_klead": "MklFftKleadStoredHostFfi",
    "lorrax_mklblas_gemm_batch": "MklBlasGemmBatchHostFfi",
    "lorrax_lg_project": "LgProjectHostFfi",
    "lorrax_phdf5_read": "PhdfReadHostFfi",
    "lorrax_phdf5_read_kchunk_union": "PhdfReadKchunkUnionHostFfi",
    "lorrax_phdf5_read_multi": "PhdfReadMultiHostFfi",
    "lorrax_phdf5_write": "PhdfWriteHostFfi",
    "lorrax_phdf5_write_independent": "PhdfWriteIndependentHostFfi",
}

_ROCM_FAMILIES = tuple(p for p in _built_prefixes("ROCM")
                       if any(t.startswith(p) for t in _CUDA_TARGET_SYMBOLS))
_ROCM_OWN_TARGET_SYMBOLS = {
    "lorrax_kdft_kconv_klead": "KDftKconvKleadFfi",
    "lorrax_kdft_kfft_klead": "KDftKfftKleadFfi",
    "lorrax_kdft_kconv_kminor": "KDftKconvKminorFfi",
    "lorrax_kdft_kfft_kminor": "KDftKfftKminorFfi",
    "lorrax_kdft_kconv_klead_unfold": "KDftKconvKleadUnfoldFfi",
    "lorrax_kdft_kconv_klead_unfold_wparent": "KDftKconvKleadUnfoldWParentFfi",
    "lorrax_elpa_eigh": "ElpaEighFfi",
    "lorrax_elpa_batched_eigh": "ElpaBatchedEighFfi",
    "lorrax_kdft_kfft_klead_unfold": "KDftKfftKleadUnfoldFfi",
    "lorrax_kdft_kconv_chi_unfold": "KDftKconvChiUnfoldFfi",
    "lorrax_kdft_kconv_chi_unfold_q": "KDftKconvChiUnfoldQFfi",
    "lorrax_kdft_kconv_chi_vertex": "KDftKconvChiVertexFfi",
    "lorrax_kdft_kconv_klead_outer": "KDftKconvKleadOuterFfi",
    "lorrax_kdft_kconv_klead_outer_decode": "KDftKconvKleadOuterDecodeFfi",
    "lorrax_kdft_kconv_plane": "KDftKconvPlaneFfi",
    "lorrax_kdft_kconv_plane_conj": "KDftKconvPlaneConjFfi",
    "lorrax_kdft_kconv_parent": "KDftKconvParentFfi",
    "lorrax_kdft_kconv_parent_conj": "KDftKconvParentConjFfi",
    "lorrax_kdft_plane_fft_gather": "KDftPlaneFftGatherFfi",
    "lorrax_rocsolver_batched_eigh": "RocsolverBatchedEighFfi",
    "lorrax_rocsolver_lu_solve": "RocsolverLuSolveFfi",
    "lorrax_rocsolver_tri_solve": "RocsolverTriSolveFfi",
    "lorrax_fourier_plan_rocm": "LorraxFourierPlanRocmFfi",
}
_ROCM_TARGET_SYMBOLS = {**{target: symbol for target, symbol in _CUDA_TARGET_SYMBOLS.items()
                           if target.startswith(_ROCM_FAMILIES)},
                        **_ROCM_OWN_TARGET_SYMBOLS}

_TARGETS = {"CUDA": _CUDA_TARGET_SYMBOLS, "ROCM": _ROCM_TARGET_SYMBOLS,
            "cpu": _HOST_TARGET_SYMBOLS}
_BUILD_HINTS = {
    "CUDA": "bash config/perlmutter/build_ffi_cuda.sh (Perlmutter; docs/installation/perlmutter.md)",
    "ROCM": "bash config/frontier/build_ffi_rocm.sh (Frontier; docs/architecture/ffi_layout.md)",
    "cpu": "bash src/ffi/cpp/build_host.sh",
}
_PLATFORMS = {
    key: dict(so_name=leg.so_name, env=leg.so_env, build_subdir=leg.build_subdir,
              targets=_TARGETS[key], build_hint=_BUILD_HINTS[key])
    for key, leg in LEGS.items()
}
_ERR_CAP = 512

#: Mirror of ``src/ffi/cpp/common/lorrax_ffi_abi.h`` (verified by
#: ``tests/test_cusolvermp_release_floor.py``).
LORRAX_FFI_ABI_VERSION = 15
_ABI_SYMBOLS = {key: leg.abi_symbol for key, leg in LEGS.items()}


class FfiLibraryNotBuilt(FileNotFoundError):
    """No FFI .so exists for this platform anywhere on the search path."""


class FfiLibraryUnusable(OSError):
    """An FFI .so was located but failed to load or failed attestation."""


class FfiAbiMismatch(FfiLibraryUnusable):
    """The library loaded but reports a different ``LORRAX_FFI_ABI_VERSION``."""


def _default_platform() -> str:
    # NOTE: initializes the XLA backend; pre-init multi-rank code should pass
    # platform_from_env() explicitly instead of get_lib(None).
    vendor = device_vendor(jax.devices()[0])
    if vendor in FFI_PLATFORM_MAP:
        return FFI_PLATFORM_MAP[vendor]
    raise RuntimeError(
        f"lorrax_ffi: no FFI leg for the {vendor!r} devices of this process "
        f"(legs: {sorted(LEGS)}); its operations run the XLA path.")


def _candidate_paths(platform: str) -> list[Path]:
    spec = _PLATFORMS[platform]
    paths: list[Path] = []
    env = os.environ.get(spec["env"])
    if env:
        paths.append(Path(env))
    build_dir = Path(__file__).resolve().parent.parent / "cpp" / spec["build_subdir"]
    paths.append(build_dir / spec["so_name"])
    for p in sys.path:
        pp = Path(p)
        if pp.is_dir():
            paths.append(pp / spec["so_name"])
    seen, unique = set(), []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def _locate_so(platform: str) -> Path:
    return _native.locate_library(
        platform, specs=_PLATFORMS,
        candidates={name: _candidate_paths(name) for name in _PLATFORMS},
        expected_abi=LORRAX_FFI_ABI_VERSION,
        not_built_cls=FfiLibraryNotBuilt,
        unusable_cls=FfiLibraryUnusable)


# Shared C ABI entry points compiled into multiple legs with per-leg suffixes
# (cpp/common/c_abi.h LRX_C_ENTRY) so RTLD_GLOBAL loads do not collide.
_SHARED_C_ENTRY_POINTS = (
    "lrx_phdf5_open",
    "lrx_phdf5_close",
    "lrx_phdf5_close_timed",
    "lrx_phdf5_init_mpi",
    "lrx_phdf5_ensure_dataset",
    "lrx_phdf5_open_dataset_ro",
    "lrx_phdf5_dataset_geometry",
    "lrx_phdf5_read_whole",
    "lrx_phdf5_staging_totals",
    "lrx_phdf5_post_control",
    "lrx_phdf5_retract_control",
    "lrx_phdf5_pending_controls",
    "lrx_kbox_rspace_prebuild",
    "lrx_plane_gather_prebuild",
    "lrx_kconv_outer_prebuild",
    "lrx_active_gemm_prebuild",
    "lrx_lg_project_prebuild",
    "lrx_active_subspace_prebuild",
    "lrx_kminor_workspace_bytes",
    "lrx_fourier_plan_workspace_bytes",
)
_C_ABI_SUFFIX = {key: leg.c_abi_suffix for key, leg in LEGS.items()}


def _bind_c_abi(lib: ctypes.CDLL, platform: str) -> None:
    """Bind this leg's suffixed C entry points under their unsuffixed names."""
    suffix = _C_ABI_SUFFIX.get(platform, "")
    if not suffix:
        return
    for base in _SHARED_C_ENTRY_POINTS:
        fn = getattr(lib, base + suffix, None)
        if fn is not None:
            setattr(lib, base, fn)
            sig = _PHDF5_C_SIGS.get(base) or _SHARED_EXTRA_C_SIGS.get(base)
            if sig is not None:
                fn.argtypes, fn.restype = sig


_I32 = ctypes.c_int
_I64 = ctypes.c_int64
_U64 = ctypes.c_uint64
_F64 = ctypes.c_double
_SIZE = ctypes.c_size_t
_P32 = ctypes.POINTER(_I32)
_P64 = ctypes.POINTER(_I64)
_PU64 = ctypes.POINTER(_U64)
_PF64 = ctypes.POINTER(_F64)
_STR = ctypes.c_char_p
_PTR = ctypes.c_void_p

# Declarative ctypes signatures: symbol -> (argtypes, restype).
_CUDA_C_SIGS = {
    "lrx_nccl_unique_id_bytes": ([], _I32),
    "lrx_fill_nccl_unique_id": ([_PTR, _STR, _I32], _I32),
    "lrx_create_cusolvermp_context": ([_I32, _I32, _PTR, _I32, _I32, _I32, _I32, _P64, _STR, _I32], _I32),
    "lrx_destroy_cusolvermp_context": ([_I64], None),
    "lrx_cusolvermp_release_workspace": ([], None),
    "lrx_smoke_allreduce_sum": ([_I64, _PTR, _I32], _I32),
    "lrx_version_info": ([_P32, _P32, _P32], _I32),
}
_RTC_PREBUILD_SIG = ([_I32, _STR, _STR, _I32], _I32)
_CUDA_OPTIONAL_C_SIGS = {
    "nvrtcVersion": ([_P32, _P32], _I32),
    "lrx_kconv_probe_toolchain": ([_I32, _STR, _STR, _I32], _I32),
    "lrx_kconv_prewarm_grid": ([_I32] * 6 + [_STR, _STR], None),
    "lrx_kconv_prewarm_run": ([_I32] * 7 + [_STR, _STR], None),
    "lrx_kconv_prewarm_plane": ([_I32] * 6 + [_STR, _STR], None),
    "lrx_kconv_prewarm_drain": ([], None),
    "lrx_fourier_plan_prewarm_pair": ([_I32, _I64, _I64, _I64, _I64, _STR, _STR], None),
    "lrx_fourier_plan_prewarm_pair_ex": ([_I32, _I64, _I64, _I64, _I64, _STR, _STR, _I32], None),
    "lrx_active_gemm_prebuild": _RTC_PREBUILD_SIG,
    "lrx_lg_project_prebuild": _RTC_PREBUILD_SIG,
    "lrx_active_subspace_prebuild": _RTC_PREBUILD_SIG,
}
_ROCM_OPTIONAL_C_SIGS = {
    "hiprtcVersion": ([_P32, _P32], _I32),
    "lrx_kbox_rspace_prebuild": ([_I32] * 9 + [_STR, _STR, _I32], _I32),
    "lrx_plane_gather_prebuild": ([_I32] * 6 + [_STR, _STR, _I32], _I32),
    "lrx_kconv_outer_prebuild": ([_I32] * 8 + [_STR, _STR, _I32], _I32),
    "lrx_active_gemm_prebuild": _RTC_PREBUILD_SIG,
    "lrx_lg_project_prebuild": _RTC_PREBUILD_SIG,
    "lrx_active_subspace_prebuild": _RTC_PREBUILD_SIG,
    "lrx_kminor_workspace_bytes": ([_I32] * 5 + [_I64] * 2 + [_I32], _I64),
    "lrx_fourier_plan_workspace_bytes": (
        [_I32, _I64] + [_P64] * 8 + [_PF64, _P64, _I64, _I64, _PU64, _PTR, _SIZE],
        _I32,
    ),
}
_SHARED_EXTRA_C_SIGS = {
    "lrx_kbox_rspace_prebuild": _ROCM_OPTIONAL_C_SIGS["lrx_kbox_rspace_prebuild"],
    "lrx_plane_gather_prebuild": _ROCM_OPTIONAL_C_SIGS["lrx_plane_gather_prebuild"],
    "lrx_kconv_outer_prebuild": _ROCM_OPTIONAL_C_SIGS["lrx_kconv_outer_prebuild"],
    "lrx_active_gemm_prebuild": _RTC_PREBUILD_SIG,
    "lrx_lg_project_prebuild": _RTC_PREBUILD_SIG,
    "lrx_active_subspace_prebuild": _RTC_PREBUILD_SIG,
    "lrx_kminor_workspace_bytes": _ROCM_OPTIONAL_C_SIGS["lrx_kminor_workspace_bytes"],
    "lrx_fourier_plan_workspace_bytes": _ROCM_OPTIONAL_C_SIGS["lrx_fourier_plan_workspace_bytes"],
}
_PHDF5_C_SIGS = {
    "lrx_phdf5_open": ([_STR, _I32, _I32, _I32, _I32, _I32, _P64, _STR, _I32], _I32),
    "lrx_phdf5_close": ([_I64], None),
    "lrx_phdf5_init_mpi": ([], None),
    "lrx_phdf5_ensure_dataset": ([_I64, _STR, _P64, _I32, _I32, _P64, _STR, _I32], _I32),
    "lrx_phdf5_open_dataset_ro": ([_I64, _STR, _P64, _STR, _I32], _I32),
    "lrx_phdf5_dataset_geometry": ([_I64, _STR, _P64, _I32, _P32, _P32, _STR, _I32], _I32),
    "lrx_phdf5_read_whole": ([_I64, _STR, _I32, _PTR, _I64, _STR, _I32], _I32),
    "lrx_phdf5_staging_totals": ([_I64, _P64, _P64], _I32),
    "lrx_phdf5_post_control": ([_U64, _I64, _P64, _I64], _I32),
    "lrx_phdf5_retract_control": ([_U64, _I64], _I32),
    "lrx_phdf5_pending_controls": ([], _I64),
    "lrx_phdf5_close_timed": ([_I64, _P64], None),
}
_DEVICE_STACK_SIGS = {"CUDA": _CUDA_C_SIGS}
_OPTIONAL_STACK_SIGS = {"CUDA": _CUDA_OPTIONAL_C_SIGS, "ROCM": _ROCM_OPTIONAL_C_SIGS}


def _apply_c_sigs(lib: ctypes.CDLL, sigs: dict, *, optional: bool = False) -> None:
    for name, (argtypes, restype) in sigs.items():
        if optional and not hasattr(lib, name):
            continue
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype


def _set_argtypes(lib: ctypes.CDLL, platform: str) -> None:
    """Declare argtypes/restype ONCE for the lrx_* / RTC entry points ``lib`` exports."""
    _bind_c_abi(lib, platform)
    if platform in _DEVICE_STACK_SIGS:
        # optional=True so single-node CUDA builds (-DLORRAX_FFI_MPI=OFF, which omit
        # cusolvermp/c_api.cc) load cleanly, matching distrib_la/loader.py:_declare_cusolvermp.
        _apply_c_sigs(lib, _DEVICE_STACK_SIGS[platform], optional=True)
    if platform in _OPTIONAL_STACK_SIGS:
        _apply_c_sigs(lib, _OPTIONAL_STACK_SIGS[platform], optional=True)
    if hasattr(lib, "lrx_phdf5_open"):
        _apply_c_sigs(lib, _PHDF5_C_SIGS, optional=True)


def _register_ffi_targets(lib: ctypes.CDLL, platform: str) -> None:
    with _LOCK:
        for target_name, cpp_symbol in _PLATFORMS[platform]["targets"].items():
            if not hasattr(lib, cpp_symbol):
                continue
            fn = getattr(lib, cpp_symbol)
            try:
                jax.ffi.register_ffi_target(
                    target_name, jax.ffi.pycapsule(fn), platform=platform)
            except Exception as exc:
                if "already registered" not in str(exc).lower():
                    raise


def probe_target(target_name: str, platform: str) -> tuple[bool, str]:
    """``(usable, reason)`` for XLA target ``target_name`` on ``platform``.

    Distinguishes ``unknown target``, ``library could not be loaded`` (path /
    dependency closure), and ``loaded ... but it does not export <symbol>``
    (partial build).  Never raises.
    """
    spec = _PLATFORMS.get(platform)
    if spec is None:
        return False, f"unknown FFI platform {platform!r} (known: {sorted(_PLATFORMS)})"
    sym = spec["targets"].get(target_name)
    if sym is None:
        return False, (f"unknown target: {target_name!r} is not a target of "
                       f"the {platform} FFI library (known: "
                       f"{', '.join(sorted(spec['targets'])) or 'none yet'})")
    try:
        lib = get_lib(platform)
    except Exception as exc:
        return False, (
            f"the {platform} FFI library could not be loaded: "
            f"{type(exc).__name__}: {exc}  "
            f"NOTE: this says nothing about whether {target_name} is "
            f"compiled — fix the library path/dependencies first "
            f"({spec['env']} selects the .so; verify LD_LIBRARY_PATH with `ldd <so>`).")
    if not hasattr(lib, sym):
        return False, (
            f"loaded {_loaded_path(platform)} but it does not export {sym} — "
            f"this library was built WITHOUT the {target_name} handler.  "
            f"Rebuild with {spec['build_hint']}.")
    return True, "available"


def has_target(target_name: str, platform: str) -> bool:
    """True when ``platform``'s FFI library loads and exports ``target_name``.  Never raises."""
    return probe_target(target_name, platform)[0]


def has_phdf5_read(platform: str) -> bool:
    """True when ``platform``'s library exports collective kchunk-union WFN read."""
    return has_target("lorrax_phdf5_read_kchunk_union", platform)


def has_phdf5_write(platform: str) -> bool:
    """True when ``platform``'s library exports collective sharded-slab write."""
    return has_target("lorrax_phdf5_write", platform)


_ACCELERATOR_FIRST_TRIED: set = set()


def _open_accelerator_before_host() -> None:
    """Open the process's device leg ahead of the host leg when applicable."""
    with _LOCK:
        key = accelerator_leg_to_open_first("cpu", _LIBS, _ACCELERATOR_FIRST_TRIED)
        if key is None:
            return
        try:
            get_lib(key)
        except FfiLibraryNotBuilt:
            return
        except (FfiAbiMismatch, FfiLibraryUnusable) as exc:
            from common.log import message as _log_msg
            msg = (f"lorrax_ffi: pre-opening {key} accelerator leg before host failed "
                   f"({type(exc).__name__}: {exc}); continuing with host leg only")
            _LOG.warning(
                "%s", msg,
                extra=_log_msg(
                    "ffi_accelerator_preopen_failed",
                    found=(f"{key} leg", f"{type(exc).__name__}: {exc}"),
                    lines=("continuing with host leg only",),
                ),
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=2)


def loaded_platforms_in_order() -> list:
    """The platforms whose library this process has opened, in order."""
    with _LOCK:
        return list(_LIBS)


def loaded_lib(platform: str) -> Optional[ctypes.CDLL]:
    """Already-loaded CDLL for ``platform``, or None without triggering a load."""
    with _LOCK:
        return _LIBS.get(platform)


def get_lib(platform: Optional[str] = None) -> ctypes.CDLL:
    """Return the loaded FFI library for ``platform`` (idempotent, thread-safe)."""
    if platform is None:
        platform = _default_platform()
    if platform not in _PLATFORMS:
        raise ValueError(
            f"lorrax_ffi: unknown platform {platform!r} (known: {sorted(_PLATFORMS)}).")
    with _LOCK:
        lib = _LIBS.get(platform)
        if lib is not None:
            return lib
        if platform == "cpu":
            _open_accelerator_before_host()
            lib = _LIBS.get(platform)
            if lib is not None:
                return lib
        path = _locate_so(platform)
        lib, actual_origin = _native.open_and_attest(
            path, platform=platform, expected_abi=LORRAX_FFI_ABI_VERSION,
            abi_symbols=_ABI_SYMBOLS, strict_unstamped=True,
            build_hint=str(_PLATFORMS[platform]["build_hint"]),
            unusable_cls=FfiLibraryUnusable, mismatch_cls=FfiAbiMismatch)
        _set_argtypes(lib, platform)
        _register_ffi_targets(lib, platform)
        _LIBS[platform] = lib
        _LIB_PATHS[platform] = str(actual_origin)
        return lib


def _loaded_path(platform: str) -> str:
    with _LOCK:
        return _LIB_PATHS.get(platform, f"<{platform} library>")


def library_provenance(platform: str) -> str:
    """Single-line build provenance of the .so loaded for ``platform``."""
    with _LOCK:
        path = _LIB_PATHS.get(platform)
    return _native.describe_library(path) if path else f"{platform}: no library loaded"


def loaded_lib_path(platform: str) -> Optional[str]:
    """Loaded .so path for ``platform``, or None without triggering a load."""
    with _LOCK:
        return _LIB_PATHS.get(platform)


# ---------------------------------------------------------------------------
# Thin Pythonic helpers over lrx_* C entry points
# ---------------------------------------------------------------------------
def _call_checked(fn, *args) -> None:
    err = ctypes.create_string_buffer(_ERR_CAP)
    rc = fn(*args, err, _ERR_CAP)
    if rc != 0:
        msg = err.value.decode("utf-8", errors="replace")
        raise RuntimeError(f"lorrax_ffi error ({rc}): {msg}")


def _call_out_i64(fn, *args) -> int:
    out = ctypes.c_int64(0)
    _call_checked(fn, *args, ctypes.byref(out))
    return int(out.value)


def nccl_unique_id_bytes() -> int:
    return int(get_lib("CUDA").lrx_nccl_unique_id_bytes())


def fill_nccl_unique_id(addr: int) -> None:
    _call_checked(get_lib("CUDA").lrx_fill_nccl_unique_id, addr)


def create_cusolvermp_context(
    rank: int, world_size: int,
    nccl_unique_id_addr: int, nccl_unique_id_nbytes: int,
    p: int, q: int, grid_layout_col_major: bool = True,
) -> int:
    return _call_out_i64(
        get_lib("CUDA").lrx_create_cusolvermp_context,
        int(rank), int(world_size), int(nccl_unique_id_addr),
        int(nccl_unique_id_nbytes), int(p), int(q),
        1 if grid_layout_col_major else 0)


def destroy_cusolvermp_context(ctx_handle: int) -> None:
    get_lib("CUDA").lrx_destroy_cusolvermp_context(int(ctx_handle))


def smoke_allreduce_sum(ctx_handle: int, device_ptr: int, nelems: int) -> int:
    return int(get_lib("CUDA").lrx_smoke_allreduce_sum(
        int(ctx_handle), int(device_ptr), int(nelems)))


def version_info() -> dict:
    rt, drv, nccl = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
    get_lib("CUDA").lrx_version_info(ctypes.byref(rt), ctypes.byref(drv), ctypes.byref(nccl))
    return {"cuda_runtime": rt.value, "cuda_driver": drv.value, "nccl": nccl.value}


# ---- phdf5 ----------------------------------------------------------------
def phdf5_handle_platform(ctx_handle: int) -> Optional[str]:
    """Return the platform key recorded when ``ctx_handle`` was opened, or None."""
    with _LOCK:
        return _PHDF5_HANDLE_PLATFORMS.get(int(ctx_handle))


def phdf5_open(path: str, p: int, q: int, rank: int, world_size: int,
               mode_flag: int, platform: Optional[str] = None) -> int:
    """Collective open/create of a parallel-HDF5 file (mode_flag: 0=w, 1=a, 2=r)."""
    eff_platform = _default_platform() if platform is None else platform
    ctx = _call_out_i64(
        get_lib(eff_platform).lrx_phdf5_open, path.encode("utf-8"),
        int(p), int(q), int(rank), int(world_size), int(mode_flag))
    if ctx:
        with _LOCK:
            _PHDF5_HANDLE_PLATFORMS[int(ctx)] = eff_platform
    return ctx


def phdf5_close(ctx_handle: int, platform: Optional[str] = None,
                *, timing: bool = False):
    with _LOCK:
        tracked = _PHDF5_HANDLE_PLATFORMS.pop(int(ctx_handle), None)
    if platform is None:
        platform = tracked
    lib = get_lib(platform)
    if timing:
        values = (ctypes.c_int64 * 6)()
        lib.lrx_phdf5_close_timed(int(ctx_handle), values)
        return tuple(values)
    lib.lrx_phdf5_close(int(ctx_handle))


def has_phdf5_timing(platform: Optional[str] = None) -> bool:
    return hasattr(get_lib(platform), "lrx_phdf5_close_timed")


def phdf5_init_mpi(platform: Optional[str] = None) -> None:
    """Eagerly init MPI_THREAD_MULTIPLE (collective, idempotent)."""
    get_lib(platform).lrx_phdf5_init_mpi()


def phdf5_staging_totals(ctx_handle: int = 0, platform: Optional[str] = None):
    """``(live_ctxs, staging_bytes)`` for this process, or None if unsupported."""
    fn = getattr(get_lib(platform), "lrx_phdf5_staging_totals", None)
    if fn is None:
        return None
    n_live, staged = ctypes.c_int64(0), ctypes.c_int64(0)
    fn(int(ctx_handle), ctypes.byref(n_live), ctypes.byref(staged))
    return int(n_live.value), int(staged.value)


#: Handler kinds of the posted-control registry (cpp/phdf5/ctx.h ControlKind).
PHDF5_CONTROL_KIND = {"read": 1, "read_multi": 2, "write": 3, "write_independent": 4,
                      "read_kchunk_union": 5}


def phdf5_post_control(address: int, kind: str, values, *, platform: str) -> None:
    """Post one call's control values under its buffer ``address`` (ABI 7)."""
    vals = [int(x) - (1 << 64) if int(x) >= (1 << 63) else int(x) for x in values]
    buf = (ctypes.c_int64 * max(len(vals), 1))(*vals)
    rc = get_lib(platform).lrx_phdf5_post_control(
        ctypes.c_uint64(int(address)), PHDF5_CONTROL_KIND[kind], buf, len(vals))
    if rc != 0:
        raise RuntimeError(
            f"GATE phdf5_posted_control: got: a {kind} control already pending for buffer "
            f"0x{int(address):x}; want: one call in flight per buffer and kind; why: the "
            f"handler finds its control by its buffer's address")


def phdf5_retract_control(address: int, kind: str, *, platform: str) -> bool:
    """Withdraw a post whose call did not dispatch; True when one was pending."""
    return get_lib(platform).lrx_phdf5_retract_control(
        ctypes.c_uint64(int(address)), PHDF5_CONTROL_KIND[kind]) == 0


def phdf5_pending_controls(*, platform: str) -> int:
    """Posted controls no handler has taken yet (0 when no call is in flight)."""
    return int(get_lib(platform).lrx_phdf5_pending_controls())


# Mapping from numpy/jax dtype name to integer tag matching xla::ffi::DataType.
_DTYPE_TAG = {
    "float32": 1, "float64": 2, "int32": 3, "int64": 4,
    "complex64": 5, "complex128": 6,
}
_TAG_DTYPE = {tag: name for name, tag in _DTYPE_TAG.items()}
_GEOM_MAX_NDIM = 8


def phdf5_ensure_dataset(ctx_handle: int, ds_name: str, shape, dtype_name: str,
                         platform: Optional[str] = None) -> int:
    """Collective create/open of an N-D HDF5 dataset.  Returns hid_t as int64."""
    if dtype_name not in _DTYPE_TAG:
        raise ValueError(f"phdf5_ensure_dataset: unsupported dtype {dtype_name}")
    shape = tuple(int(s) for s in shape)
    if not shape:
        raise ValueError("phdf5_ensure_dataset: shape must be non-empty")
    shape_buf = (ctypes.c_int64 * len(shape))(*shape)
    return _call_out_i64(
        get_lib(platform).lrx_phdf5_ensure_dataset, int(ctx_handle),
        ds_name.encode("utf-8"), shape_buf, len(shape), _DTYPE_TAG[dtype_name])


def phdf5_open_dataset_ro(ctx_handle: int, ds_name: str,
                          platform: Optional[str] = None) -> int:
    """Collective H5Dopen of an existing dataset.  Returns hid_t as int64."""
    return _call_out_i64(
        get_lib(platform).lrx_phdf5_open_dataset_ro,
        int(ctx_handle), ds_name.encode("utf-8"))


def has_phdf5_metadata_api(platform: Optional[str] = None) -> bool:
    """True when the loaded library exports both phdf5 metadata C entry points."""
    try:
        lib = get_lib(platform)
    except Exception:
        return False
    return (hasattr(lib, "lrx_phdf5_dataset_geometry")
            and hasattr(lib, "lrx_phdf5_read_whole"))


def _require_phdf5_sym(lib: ctypes.CDLL, sym: str, caller: str):
    fn = getattr(lib, sym, None)
    if fn is None:
        raise RuntimeError(
            f"{caller}: the loaded FFI library does not export {sym}; rebuild the FFI library.")
    return fn


def phdf5_dataset_geometry(ctx_handle: int, ds_name: str,
                           platform: Optional[str] = None) -> tuple[tuple, str]:
    """``(shape, dtype_name)`` of an existing dataset via the open phdf5 context."""
    fn = _require_phdf5_sym(get_lib(platform), "lrx_phdf5_dataset_geometry",
                            "phdf5_dataset_geometry")
    shape_buf = (ctypes.c_int64 * _GEOM_MAX_NDIM)()
    ndim_out, tag_out = ctypes.c_int(0), ctypes.c_int(0)
    _call_checked(fn, int(ctx_handle), ds_name.encode("utf-8"), shape_buf,
                  _GEOM_MAX_NDIM, ctypes.byref(ndim_out), ctypes.byref(tag_out))
    tag = int(tag_out.value)
    if tag not in _TAG_DTYPE:
        raise RuntimeError(
            f"phdf5_dataset_geometry({ds_name!r}): unknown dtype tag {tag} "
            f"(known: {sorted(_TAG_DTYPE)}); rebuild the .so from this tree.")
    return tuple(int(shape_buf[i]) for i in range(int(ndim_out.value))), _TAG_DTYPE[tag]


def phdf5_read_whole(ctx_handle: int, ds_name: str, *, shape, dtype_name: str,
                     platform: Optional[str] = None):
    """Read a whole small/scalar dataset into a fresh host ``np.ndarray``."""
    import numpy as _np
    fn = _require_phdf5_sym(get_lib(platform), "lrx_phdf5_read_whole", "phdf5_read_whole")
    if dtype_name not in _DTYPE_TAG:
        raise ValueError(f"phdf5_read_whole: unsupported dtype {dtype_name}")
    out = _np.zeros(tuple(int(s) for s in shape), dtype=_np.dtype(dtype_name))
    _call_checked(fn, int(ctx_handle), ds_name.encode("utf-8"), _DTYPE_TAG[dtype_name],
                  out.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(int(out.size)))
    return out
