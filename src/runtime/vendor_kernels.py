"""The leg's vendor-library first-use policy: persistent kernel stores and the BLAS warm-up.

Two vendor costs of a ROCm process sit outside XLA and outside JAX's compile
cache (``docs/architecture/compilation.md`` section 3).  :data:`lxkit.LEGS`
declares them per leg and this module implements the declarations; a leg that
declares none (CUDA, the host) gets no-ops, so its behaviour is unchanged.

* ``PlatformLeg.runtime_kernel_stores``: rocFFT compiles each new FFT kernel
  with hipRTC.  Its kernels are keyed by their own content (name, arch, HIP
  version, generator checksum), like LORRAX's kconv image store
  (:func:`ffi.fft.cubin_cache_dir`), so they live in
  ``lxkit.user_cache_dir(name)/<ffi-tag>`` (the enforced native closure
  identity) and outlive any compile-cache namespace.  The
  library reads one snapshot (``reader_env``) and writes new kernels to one
  file per process (``writer_env``; several writers on one SQLite file on
  Lustre spin without progress).  At exit each process folds its file into a
  copy of the snapshot and renames the copy into place, so a reader never sees
  a torn file; two processes folding at once can drop each other's rows, which
  the next run rebuilds.
* ``PlatformLeg.blas_host_warmup``: synchronously warm rocBLAS's Tensile
  adapter before the first collective.  Under the default ``lazy`` mode
  (``LORRAX_ROCM_BLAS_PRELOAD=lazy|eager|off``), runs tiny 16x16
  ``rocblas_dgemm`` (``NN/NT/TN/TT``) and ``rocblas_zgemm``
  (``NN/NT/TN/TT/CN/NC``) calls through the attested FFI scope so
  ``tensile_lazy_load_enabled`` stays true and only FP64/CF64 Tensile ``.co``
  files load (avoiding ``rocblas_initialize()``'s 18-28 s eager glob over
  all lower-precision ML kernels and its ~1 GB HBM / ~2.7 GB RSS leak).
  ``eager`` opts into ``rocblas_initialize()`` for diagnostics; ``off`` skips
  startup warmup.

Stores remain best-effort. A requested BLAS warmup that cannot run refuses
before the first collective rather than restoring asynchronous first use.
"""
from __future__ import annotations

import atexit
import os
import shutil
import socket
import time
from pathlib import Path

__all__ = ["arm_runtime_kernel_stores", "fold_into_snapshot", "start_blas_host_warmup",
           "receipt"]

_STORES: list = []        # one record per armed store
_WARMUP: dict = {}        # the BLAS warm-up record (empty: none started)

_BLAS_PRELOAD_ENV = "LORRAX_ROCM_BLAS_PRELOAD"
_BLAS_PRELOAD_MODES = ("lazy", "eager", "off")
_ROCBLAS_OP_N = 111
_ROCBLAS_OP_T = 112
_ROCBLAS_OP_C = 113
_DGEMM_OPS = (
    ("N", "N", _ROCBLAS_OP_N, _ROCBLAS_OP_N),
    ("N", "T", _ROCBLAS_OP_N, _ROCBLAS_OP_T),
    ("T", "N", _ROCBLAS_OP_T, _ROCBLAS_OP_N),
    ("T", "T", _ROCBLAS_OP_T, _ROCBLAS_OP_T),
)
_ZGEMM_OPS = (
    ("N", "N", _ROCBLAS_OP_N, _ROCBLAS_OP_N),
    ("N", "T", _ROCBLAS_OP_N, _ROCBLAS_OP_T),
    ("T", "N", _ROCBLAS_OP_T, _ROCBLAS_OP_N),
    ("T", "T", _ROCBLAS_OP_T, _ROCBLAS_OP_T),
    ("C", "N", _ROCBLAS_OP_C, _ROCBLAS_OP_N),
    ("N", "C", _ROCBLAS_OP_N, _ROCBLAS_OP_C),
    ("C", "C", _ROCBLAS_OP_C, _ROCBLAS_OP_C),
    ("C", "T", _ROCBLAS_OP_C, _ROCBLAS_OP_T),
    ("T", "C", _ROCBLAS_OP_T, _ROCBLAS_OP_C),
)
_WARMUP_GEMM_N = 16
# Three disjoint 16x16 complex128 buffers (4 KiB each = 12 KiB total).
_WARMUP_MAT_BYTES = _WARMUP_GEMM_N * _WARMUP_GEMM_N * 16
_WARMUP_SCRATCH_BYTES = 3 * _WARMUP_MAT_BYTES


def _process_leg():
    import jax
    from lxkit import device_vendor, leg_for_vendor
    return leg_for_vendor(device_vendor(jax.local_devices()[0]))


def _peer_local_writer_dir(name: str, tag: str) -> Path | None:
    """Return a writable node-local directory for peer-rank rocFFT SQLite caches.

    Prefers verified node-local NVMe (``node_local_nvme_dir()``), falling back to
    user-private ``/tmp/lorrax-rocfft-<uid>/<name>/<tag>`` (never Lustre/NFS).
    """
    uid = int(os.getuid()) if hasattr(os, "getuid") else 0
    try:
        from common.gpu_utils import node_local_nvme_dir

        nvme = node_local_nvme_dir()
        if nvme:
            cand = Path(nvme) / "lorrax" / f"rocfft-{uid}" / name / tag
            cand.mkdir(parents=True, exist_ok=True)
            return cand
    except Exception:                                      # noqa: BLE001
        pass
    try:
        root = Path(f"/tmp/lorrax-rocfft-{uid}")
        if not root.is_symlink():
            root.mkdir(mode=0o700, exist_ok=True)
            if root.lstat().st_uid == uid and root.is_dir():
                cand = root / name / tag
                cand.mkdir(parents=True, exist_ok=True)
                return cand
    except OSError:
        pass
    try:
        import tempfile

        cand = Path(tempfile.gettempdir()) / f"lorrax-rocfft-{uid}-{os.getpid()}" / name / tag
        cand.mkdir(parents=True, exist_ok=True)
        return cand
    except OSError:
        return None


def arm_runtime_kernel_stores(*, proc_idx: int = 0, say=print) -> list:
    """Point the leg's vendor kernel stores at ``lxkit.user_cache_dir``; the armed records.

    Runs after the backend exists and before the first FFT, which is when
    rocFFT reads its variables.  A caller that exported either variable owns
    the library's cache, and the store is not armed.

    Only Rank 0 (``proc_idx == 0``) creates directories under the shared store
    and folds its writer DB into the snapshot at exit. Peer ranks
    (``proc_idx != 0``) read the snapshot if present, never ``mkdir`` on the
    shared filesystem, route ``writer_env`` to a node-local per-PID SQLite file
    (never leaving ``writer_env`` unset, which would default to NFS ``~/.cache``),
    and unlink their local writer file at exit without touching the snapshot.
    """
    try:
        leg = _process_leg()
    except Exception:                                      # noqa: BLE001
        return []
    from lxkit import user_cache_dir
    try:
        from common.jax_compile_cache import native_cache_tag
        tag = native_cache_tag()
    except Exception as exc:                               # noqa: BLE001
        if proc_idx == 0 and leg is not None and leg.runtime_kernel_stores:
            say(f"  [vendor-kernels] no native closure identity ({type(exc).__name__}: "
                f"{exc}); the {leg.key} kernel stores are not armed.")
        return []
    armed = []
    for writer_env, reader_env, name in (leg.runtime_kernel_stores if leg is not None else ()):
        if os.environ.get(writer_env) or os.environ.get(reader_env):
            if proc_idx == 0:
                say(f"  [vendor-kernels] {name}: {writer_env} or {reader_env} exported by "
                    f"the caller; the {leg.key} kernel store is not armed.")
            continue
        # One store per native closure: kernels compiled by one vendor library
        # set are never read by another (lxkit.native_provider).
        root = user_cache_dir(name) / tag
        snapshot = root / f"{name}_kernel_cache.db"
        if proc_idx == 0:
            writer = root / "writers" / f"{socket.gethostname()}.{os.getpid()}.db"
            try:
                writer.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                say(f"  [vendor-kernels] {name}: cannot create {writer.parent} ({exc}); "
                    f"its kernels compile again in every process.")
                continue
        else:
            local_dir = _peer_local_writer_dir(name, tag)
            if local_dir is None:
                continue
            writer = local_dir / f"{socket.gethostname()}.{os.getpid()}.db"
        present = snapshot.is_file()
        if present:
            os.environ[reader_env] = str(snapshot)
        os.environ[writer_env] = str(writer)
        rec = {"name": name, "snapshot": str(snapshot), "writer": str(writer),
               "snapshot_present": present, "folded": None, "proc_idx": proc_idx}
        _STORES.append(rec)
        armed.append(rec)
    if armed:
        atexit.register(_fold_at_exit, say)
    return armed


def fold_into_snapshot(writer: Path, snapshot: Path) -> int:
    """Fold ``writer``'s rows into ``snapshot`` (copy, insert-or-ignore, rename); rows added.

    Generic over the tables the writer holds: the vendor's schema is read from
    the writer itself.  The writer is removed afterwards.  An empty or absent
    writer (every kernel came from the snapshot) adds nothing and writes nothing.
    """
    writer, snapshot = Path(writer), Path(snapshot)
    if not writer.is_file():
        return 0
    import sqlite3
    src = sqlite3.connect(f"file:{writer}?mode=ro", uri=True)
    try:
        tables = src.execute(
            "select name, sql from sqlite_master where type = 'table'").fetchall()
        rows = sum(src.execute(f'select count(*) from "{t}"').fetchone()[0] for t, _ in tables)
    finally:
        src.close()
    if rows == 0:
        writer.unlink(missing_ok=True)
        return 0
    tmp = snapshot.with_name(f"{snapshot.name}.tmp.{socket.gethostname()}.{os.getpid()}")
    if snapshot.is_file():
        shutil.copyfile(snapshot, tmp)
    db = sqlite3.connect(f"file:{tmp}", uri=True)
    try:
        db.execute("attach database ? as w", (f"file:{writer}?mode=ro",))
        before = db.total_changes
        for t, sql in tables:
            db.execute(sql.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS", 1))
            db.execute(f'insert or ignore into main."{t}" select * from w."{t}"')
        added = db.total_changes - before
        db.commit()
        db.execute("detach database w")
    finally:
        db.close()
    with open(tmp, "rb+") as handle:          # durable before it becomes the snapshot
        os.fsync(handle.fileno())
    os.replace(tmp, snapshot)
    writer.unlink(missing_ok=True)
    return added


def _fold_at_exit(say) -> None:
    for rec in _STORES:
        writer = Path(rec["writer"])
        if int(rec.get("proc_idx", 0)) != 0:
            try:
                writer.unlink(missing_ok=True)
                for suffix in ("-wal", "-shm", "-journal"):
                    Path(f"{writer}{suffix}").unlink(missing_ok=True)
            except OSError:
                pass
            rec["folded"] = 0
            continue
        try:
            rec["folded"] = fold_into_snapshot(writer, Path(rec["snapshot"]))
        except Exception as exc:                           # noqa: BLE001
            rec["folded"] = f"{type(exc).__name__}: {exc}"
            say(f"  [vendor-kernels] {rec['name']}: new kernels not folded into "
                f"{rec['snapshot']} ({rec['folded']}); the next run compiles them again.")
            continue
        if rec["folded"]:
            say(f"  [vendor-kernels] {rec['name']}: {rec['folded']} new kernels folded "
                f"into {rec['snapshot']}")


def _resolve_rocm_blas_preload_mode() -> str:
    """Resolve ``LORRAX_ROCM_BLAS_PRELOAD`` (``lazy`` | ``eager`` | ``off``, default ``lazy``)."""
    raw = os.environ.get(_BLAS_PRELOAD_ENV)
    if raw is None or not raw.strip():
        return "lazy"
    mode = raw.strip().lower()
    if mode not in _BLAS_PRELOAD_MODES:
        raise ValueError(
            f"{_BLAS_PRELOAD_ENV}={raw!r} is invalid; expected one of "
            f"{' | '.join(_BLAS_PRELOAD_MODES)} (default 'lazy')."
        )
    return mode


def _require_symbol(lib, name: str, *, context: str):
    fn = getattr(lib, name, None)
    if fn is None:
        raise RuntimeError(
            f"{context}: required native symbol {name!r} is missing from "
            "the attested ROCm FFI dependency scope; rebuild liblorrax_ffi_rocm.so."
        )
    return fn


_ROCBLAS_SONAMES = ("librocblas.so.5", "librocblas.so.4")


def _resolve_rocblas_lib(lib, *, probe_symbol: str = "rocblas_create_handle"):
    """Resolve ``rocblas_*`` from ``ffi_loader.get_lib`` first, with ``RTLD_NOLOAD``-only
    fallback on already-mapped ``librocblas.so.{5,4}`` (ELPA-less ROCm builds)."""
    if getattr(lib, probe_symbol, None) is not None:
        return lib
    import ctypes

    noload = getattr(os, "RTLD_NOLOAD", 0)
    if not noload:
        return lib
    mode = noload | getattr(os, "RTLD_NOW", 0)
    for soname in _ROCBLAS_SONAMES:
        try:
            cand = ctypes.CDLL(soname, mode=mode)
        except OSError:
            continue
        if getattr(cand, probe_symbol, None) is not None:
            return cand
    return lib


def _warmup_rocblas_lazy_on_device(lib, ordinal: int, *, blas_lib=None) -> None:
    """Warm FP64/CF64 Tensile kernels on ``ordinal`` without defeating lazy loading.

    Unlike ``rocblas_initialize()``, handle creation + tiny 16x16 ``dgemm`` and
    ``zgemm`` calls keep ``tensile_lazy_load_enabled = true`` so rocBLAS loads
    only the FP64/CF64 code objects LORRAX uses instead of globbing every
    lower-precision ML kernel from disk.
    """
    import ctypes

    ctx = f"ROCm BLAS lazy warmup (device {ordinal})"
    rb_lib = lib if blas_lib is None else blas_lib

    class _RocblasDoubleComplex(ctypes.Structure):
        _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

    hip_malloc = _require_symbol(lib, "hipMalloc", context=ctx)
    hip_free = _require_symbol(lib, "hipFree", context=ctx)
    hip_sync = _require_symbol(lib, "hipDeviceSynchronize", context=ctx)
    hip_memset = getattr(lib, "hipMemset", None)
    create_handle = _require_symbol(rb_lib, "rocblas_create_handle", context=ctx)
    destroy_handle = _require_symbol(rb_lib, "rocblas_destroy_handle", context=ctx)
    dgemm = _require_symbol(rb_lib, "rocblas_dgemm", context=ctx)
    zgemm = _require_symbol(rb_lib, "rocblas_zgemm", context=ctx)

    hip_malloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    hip_malloc.restype = ctypes.c_int
    hip_free.argtypes = [ctypes.c_void_p]
    hip_free.restype = ctypes.c_int
    hip_sync.argtypes = []
    hip_sync.restype = ctypes.c_int
    if hip_memset is not None:
        hip_memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        hip_memset.restype = ctypes.c_int

    create_handle.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    create_handle.restype = ctypes.c_int
    destroy_handle.argtypes = [ctypes.c_void_p]
    destroy_handle.restype = ctypes.c_int

    dgemm.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p, ctypes.c_int,
    ]
    dgemm.restype = ctypes.c_int

    zgemm.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(_RocblasDoubleComplex),
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(_RocblasDoubleComplex),
        ctypes.c_void_p, ctypes.c_int,
    ]
    zgemm.restype = ctypes.c_int

    scratch = ctypes.c_void_p()
    rc = hip_malloc(ctypes.byref(scratch), ctypes.c_size_t(_WARMUP_SCRATCH_BYTES))
    if rc or not scratch.value:
        raise RuntimeError(f"{ctx}: hipMalloc({_WARMUP_SCRATCH_BYTES}) failed (rc={rc})")

    handle = ctypes.c_void_p()
    err: Exception | None = None
    try:
        if hip_memset is not None:
            rc = hip_memset(scratch, 0, ctypes.c_size_t(_WARMUP_SCRATCH_BYTES))
            if rc:
                raise RuntimeError(f"{ctx}: hipMemset failed (rc={rc})")
        base_addr = int(scratch.value)
        a_ptr = ctypes.c_void_p(base_addr)
        b_ptr = ctypes.c_void_p(base_addr + _WARMUP_MAT_BYTES)
        c_ptr = ctypes.c_void_p(base_addr + 2 * _WARMUP_MAT_BYTES)

        rc = create_handle(ctypes.byref(handle))
        if rc or not handle.value:
            raise RuntimeError(f"{ctx}: rocblas_create_handle failed (rc={rc})")

        try:
            n = _WARMUP_GEMM_N
            d_alpha = ctypes.c_double(1.0)
            d_beta = ctypes.c_double(0.0)
            for ta_name, tb_name, ta_op, tb_op in _DGEMM_OPS:
                rc = dgemm(
                    handle, ta_op, tb_op, n, n, n,
                    ctypes.byref(d_alpha), a_ptr, n, b_ptr, n,
                    ctypes.byref(d_beta), c_ptr, n,
                )
                if rc:
                    raise RuntimeError(
                        f"{ctx}: rocblas_dgemm({ta_name}{tb_name}) failed (rc={rc})"
                    )

            z_alpha = _RocblasDoubleComplex(1.0, 0.0)
            z_beta = _RocblasDoubleComplex(0.0, 0.0)
            for ta_name, tb_name, ta_op, tb_op in _ZGEMM_OPS:
                rc = zgemm(
                    handle, ta_op, tb_op, n, n, n,
                    ctypes.byref(z_alpha), a_ptr, n, b_ptr, n,
                    ctypes.byref(z_beta), c_ptr, n,
                )
                if rc:
                    raise RuntimeError(
                        f"{ctx}: rocblas_zgemm({ta_name}{tb_name}) failed (rc={rc})"
                    )

            rc = hip_sync()
            if rc:
                raise RuntimeError(f"{ctx}: hipDeviceSynchronize failed (rc={rc})")
        except Exception as exc:                           # noqa: BLE001
            err = exc
        finally:
            if handle.value:
                d_rc = destroy_handle(handle)
                if d_rc and err is None:
                    err = RuntimeError(f"{ctx}: rocblas_destroy_handle failed (rc={d_rc})")
    except Exception as exc:                               # noqa: BLE001
        if err is None:
            err = exc
    finally:
        if scratch.value:
            f_rc = hip_free(scratch)
            if f_rc and err is None:
                err = RuntimeError(f"{ctx}: hipFree failed (rc={f_rc})")
    if err is not None:
        raise err


def _warmup_rocblas_eager_on_device(lib, ordinal: int) -> None:
    """Explicit ``LORRAX_ROCM_BLAS_PRELOAD=eager`` opt-in: call ``rocblas_initialize()``."""
    ctx = f"ROCm BLAS eager preload (device {ordinal})"
    rb_lib = _resolve_rocblas_lib(lib, probe_symbol="rocblas_initialize")
    initialize = _require_symbol(rb_lib, "rocblas_initialize", context=ctx)
    initialize.argtypes, initialize.restype = [], None
    initialize()


def start_blas_host_warmup(*, proc_idx: int = 0, say=print) -> dict:
    """Warm the attested rocBLAS dependency synchronously on each local HIP device.

    Called at startup step 5e, before any GEMM or collective can initialize a
    Tensile adapter lazily. Controlled by ``LORRAX_ROCM_BLAS_PRELOAD``:

    * ``lazy`` (default): ``rocblas_create_handle`` + tiny 16x16
      ``rocblas_dgemm`` (``NN/NT/TN/TT``) and ``rocblas_zgemm``
      (``NN/NT/TN/TT/CN/NC``) on a 12 KiB ``hipMalloc`` scratch +
      ``hipDeviceSynchronize`` + cleanup. Preserves
      ``tensile_lazy_load_enabled = true`` so only FP64/CF64 Tensile ``.co``
      files load.
    * ``eager``: explicit diagnostic opt-in calling ``rocblas_initialize()``
      (loads all current-architecture precisions).
    * ``off``: skips startup BLAS warmup.
    """
    leg = _process_leg()
    if leg is None or not leg.blas_host_warmup:
        return {}
    if _WARMUP:
        if _WARMUP.get("error"):
            raise RuntimeError(_WARMUP["error"])
        return dict(_WARMUP)
    mode = _resolve_rocm_blas_preload_mode()
    if mode == "off":
        _WARMUP.update(
            leg=leg.key, mode="off", method="off", devices=[],
            run_s=0.0, error=None, done=True,
        )
        if proc_idx == 0:
            say(f"  [vendor-kernels] ROCm BLAS warmup skipped "
                f"(mode=off; {_BLAS_PRELOAD_ENV}=off)")
        return dict(_WARMUP)

    import ctypes
    import jax
    from ffi.common import ffi_loader
    # dlsym on the already-attested provider's dependency scope first; for ELPA-less
    # ROCm builds without direct roc::rocblas linkage, fall back via RTLD_NOLOAD only
    # to the already-mapped librocblas.so.{5,4} loaded by XLA/JAX.
    lib = ffi_loader.get_lib(leg.key)
    blas_lib = _resolve_rocblas_lib(lib) if mode == "lazy" else lib
    ctx = f"ROCm BLAS initialization (mode={mode})"
    get_device = _require_symbol(lib, "hipGetDevice", context=ctx)
    set_device = _require_symbol(lib, "hipSetDevice", context=ctx)
    get_device.argtypes, get_device.restype = [ctypes.POINTER(ctypes.c_int)], ctypes.c_int
    set_device.argtypes, set_device.restype = [ctypes.c_int], ctypes.c_int
    previous = ctypes.c_int()
    if get_device(ctypes.byref(previous)):
        raise RuntimeError(f"{ctx}: hipGetDevice failed")
    devices = sorted({int(d.local_hardware_id) for d in jax.local_devices()})
    method = "rocblas_lazy_gemm_warmup" if mode == "lazy" else "rocblas_initialize"
    record = dict(
        leg=leg.key, mode=mode, method=method, devices=devices,
        run_s=None, error=None, done=False,
    )
    if mode == "lazy":
        record["dtypes"] = ("float64", "complex128")
    _WARMUP.update(record)
    t0 = time.perf_counter()
    error = None
    try:
        for ordinal in devices:
            if set_device(ordinal):
                raise RuntimeError(f"{ctx}: hipSetDevice({ordinal}) failed")
            if mode == "eager":
                _warmup_rocblas_eager_on_device(lib, ordinal)
            else:
                _warmup_rocblas_lazy_on_device(lib, ordinal, blas_lib=blas_lib)
    except Exception as exc:                               # noqa: BLE001
        error = exc
    finally:
        if set_device(previous.value) and error is None:
            error = RuntimeError(f"{ctx}: restoring HIP device failed")
    if error is not None:
        _WARMUP["error"] = f"{type(error).__name__}: {error}"
        raise error
    _WARMUP.update(run_s=time.perf_counter() - t0, done=True)
    if proc_idx == 0:
        if mode == "lazy":
            say(f"  [vendor-kernels] ROCm BLAS FP64/CF64 Tensile kernels warmed before collectives "
                f"(mode=lazy, {_WARMUP['run_s']:.2f} s)")
        else:
            say(f"  [vendor-kernels] ROCm BLAS code objects initialized before collectives "
                f"(mode=eager, {_WARMUP['run_s']:.2f} s)")
    return dict(_WARMUP)


def receipt() -> dict:
    """What this process armed and warmed (for the startup facts and a run's stats)."""
    return {"stores": [dict(r) for r in _STORES], "blas_warmup": dict(_WARMUP)}
