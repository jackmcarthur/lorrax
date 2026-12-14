"""Wave 29H H1 unit tests: distrib_la donation/tracing contract, ROCm eigh stability,
and ffi/fft + multi-rank startup collective & atomic header-staging fixes.
"""
from __future__ import annotations

import ctypes
import fcntl
import importlib
import os
import pathlib
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < int(np.prod(shape)):
        pytest.skip(f"requires >= {int(np.prod(shape))} XLA devices, got {devs.size}")
    return Mesh(devs[: int(np.prod(shape))].reshape(shape), ("x", "y"))


class _FakeKVClient:
    """Thread-safe in-memory mock of JAX's distributed coordination KV client."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._store: dict[str, bytes] = {}
        self._counters: dict[str, int] = {}

    def key_value_set_bytes(self, key: str, value: bytes) -> None:
        with self._cond:
            self._store[str(key)] = bytes(value)
            self._cond.notify_all()

    def key_value_increment(self, key: str, amount: int) -> int:
        with self._cond:
            val = self._counters.get(str(key), 0) + int(amount)
            self._counters[str(key)] = val
            self._cond.notify_all()
            return val

    def blocking_key_value_get_bytes(self, key: str, timeout_ms: int) -> bytes:
        deadline = time.monotonic() + max(0.001, timeout_ms / 1000.0)
        with self._cond:
            while str(key) not in self._store:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"DEADLINE_EXCEEDED waiting for {key}")
                self._cond.wait(timeout=rem)
            return self._store[str(key)]

    def key_value_dir_get_bytes(self, prefix: str) -> list[tuple[str, bytes]]:
        pfx = str(prefix).rstrip("/") + "/"
        with self._cond:
            return [(k, v) for k, v in self._store.items() if k.startswith(pfx)]

    def key_value_delete(self, prefix: str) -> None:
        pfx = str(prefix).rstrip("/")
        with self._cond:
            for k in [k for k in self._store if k == pfx or k.startswith(pfx + "/")]:
                del self._store[k]
            for k in [k for k in self._counters if k == pfx or k.startswith(pfx + "/")]:
                del self._counters[k]


def _compile_cpu_cusolvermp_and_scalapack_stubs(tmp_path: pathlib.Path):
    """Compile minimal CPU XLA FFI stubs to exercise real XLA buffer donation & aliasing."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available for CPU XLA FFI stub")

    inc = jax.ffi.include_dir()
    src = tmp_path / "w29h_ffi_stubs.cc"
    so = tmp_path / "w29h_ffi_stubs.so"
    src.write_text(
        '#include "xla/ffi/api/ffi.h"\n'
        '#include <cstring>\n'
        "namespace ffi = xla::ffi;\n"
        "static void copy_buf(const ffi::AnyBuffer& in, ffi::Result<ffi::AnyBuffer> out) {\n"
        "  if (in.untyped_data() != out->untyped_data()) {\n"
        "    std::memcpy(out->untyped_data(), in.untyped_data(), out->size_bytes());\n"
        "  }\n"
        "}\n"
        "static ffi::Error lu_don(ffi::AnyBuffer a, ffi::AnyBuffer b, "
        "ffi::Result<ffi::AnyBuffer> x, ffi::Result<ffi::AnyBuffer> a_dead, "
        "int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {\n"
        "  copy_buf(b, x); copy_buf(a, a_dead); return ffi::Error::Success();\n"
        "}\n"
        "static ffi::Error lu_rm(ffi::AnyBuffer, ffi::AnyBuffer b, "
        "ffi::Result<ffi::AnyBuffer> x, "
        "int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {\n"
        "  copy_buf(b, x); return ffi::Error::Success();\n"
        "}\n"
        "static ffi::Error potrf_fn(ffi::AnyBuffer a, ffi::Result<ffi::AnyBuffer> l, "
        "int64_t, int64_t, int64_t, int64_t, int64_t) {\n"
        "  copy_buf(a, l); return ffi::Error::Success();\n"
        "}\n"
        "static ffi::Error potrs_fn(ffi::AnyBuffer, ffi::AnyBuffer b, "
        "ffi::Result<ffi::AnyBuffer> x, "
        "int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {\n"
        "  copy_buf(b, x); return ffi::Error::Success();\n"
        "}\n"
        "static ffi::Error scalapack_lu_fn(ffi::AnyBuffer a, ffi::AnyBuffer b, "
        "ffi::Result<ffi::AnyBuffer> x, ffi::Result<ffi::AnyBuffer> lu, "
        "int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {\n"
        "  copy_buf(b, x); copy_buf(a, lu); return ffi::Error::Success();\n"
        "}\n"
        "static ffi::Error eigh_don(ffi::AnyBuffer a, ffi::Result<ffi::AnyBuffer> w, "
        "ffi::Result<ffi::AnyBuffer> q, ffi::Result<ffi::AnyBuffer> infos, "
        "ffi::Result<ffi::AnyBuffer> dead, "
        "int64_t, int64_t, int64_t, int64_t, int64_t, bool, bool) {\n"
        "  std::memset(infos->untyped_data(), 0, infos->size_bytes());\n"
        "  copy_buf(a, dead); copy_buf(a, q);\n"
        "  double* wp = static_cast<double*>(w->untyped_data());\n"
        "  for (size_t i = 0; i < w->element_count(); ++i) wp[i] = 1.0;\n"
        "  return ffi::Error::Success();\n"
        "}\n"
        "static ffi::Error eigh_nodon(ffi::AnyBuffer a, ffi::Result<ffi::AnyBuffer> w, "
        "ffi::Result<ffi::AnyBuffer> q, ffi::Result<ffi::AnyBuffer> infos, "
        "int64_t, int64_t, int64_t, int64_t, int64_t, bool) {\n"
        "  std::memset(infos->untyped_data(), 0, infos->size_bytes());\n"
        "  copy_buf(a, q);\n"
        "  double* wp = static_cast<double*>(w->untyped_data());\n"
        "  for (size_t i = 0; i < w->element_count(); ++i) wp[i] = 1.0;\n"
        "  return ffi::Error::Success();\n"
        "}\n"
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W29hLuDon, lu_don, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()"
        ".Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("nrhs")'
        '.Attr<int64_t>("mb_a").Attr<int64_t>("nb_a")'
        '.Attr<int64_t>("mb_b").Attr<int64_t>("nb_b").Attr<int64_t>("ctx_key"));\n'
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W29hLuRm, lu_rm, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()"
        ".Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("nrhs")'
        '.Attr<int64_t>("mb_a").Attr<int64_t>("nb_a")'
        '.Attr<int64_t>("mb_b").Attr<int64_t>("nb_b").Attr<int64_t>("ctx_key"));\n'
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W29hPotrf, potrf_fn, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("mb")'
        '.Attr<int64_t>("nb").Attr<int64_t>("ctx_key"));\n'
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W29hPotrs, potrs_fn, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("mrhs")'
        '.Attr<int64_t>("mb_a").Attr<int64_t>("nb_a")'
        '.Attr<int64_t>("mb_b").Attr<int64_t>("nb_b").Attr<int64_t>("ctx_key"));\n'
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W29hScalapackLu, scalapack_lu_fn, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()"
        ".Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("nrhs")'
        '.Attr<int64_t>("g").Attr<int64_t>("nb_b").Attr<int64_t>("ctx_key"));\n'
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W29hEighDon, eigh_don, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        ".Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("mb").Attr<int64_t>("nb")'
        '.Attr<int64_t>("ctx_key").Attr<bool>("compute_evecs").Attr<bool>("transpose_q"));\n'
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W29hEighNoDon, eigh_nodon, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        ".Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("mb").Attr<int64_t>("nb")'
        '.Attr<int64_t>("ctx_key").Attr<bool>("compute_evecs"));\n',
        encoding="utf-8",
    )
    subprocess.run(
        [gxx, "-O2", "-shared", "-fPIC", "-std=c++17", f"-I{inc}", str(src), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    targets = {
        "w29h_lu_don": "W29hLuDon",
        "w29h_lu_rm": "W29hLuRm",
        "w29h_potrf": "W29hPotrf",
        "w29h_potrs": "W29hPotrs",
        "w29h_scalapack_lu": "W29hScalapackLu",
        "w29h_eigh_don": "W29hEighDon",
        "w29h_eigh_nodon": "W29hEighNoDon",
    }
    for tgt, sym in targets.items():
        try:
            jax.ffi.register_ffi_target(tgt, jax.ffi.pycapsule(getattr(lib, sym)), platform="cpu")
        except Exception as exc:  # noqa: BLE001
            if "already registered" not in str(exc).lower():
                raise
    return lib, targets


# ===========================================================================
# 1. Mission 1: distrib_la Donation & Tracing Contract
# ===========================================================================


def test_w29h_plan_donates_default_and_cholesky_lu_buffer_preservation(tmp_path, monkeypatch):
    """DONATES defaults to (); donate=False preserves A/B across cusolvermp, scalapack,
    cholesky_factor, cholesky_solve; donate=True donates buffers cleanly with zero nested donation."""
    from distrib_la import (
        _cholesky_face as cf,
        _cusolvermp as mp,
        _scalapack as sp,
        loader,
    )
    plan_mod = importlib.import_module("distrib_la.plan")

    _lib, tgts = _compile_cpu_cusolvermp_and_scalapack_stubs(tmp_path)
    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    face_t = NamedSharding(mesh, P(None, "y", "x"))

    monkeypatch.setattr(mp, "_SOLVE_LU_RM_DONATED_TARGET", "w29h_lu_don")
    monkeypatch.setattr(mp, "_SOLVE_LU_RM_TARGET", "w29h_lu_rm")
    monkeypatch.setattr(mp, "_POTRF_TARGET", "w29h_potrf")
    monkeypatch.setattr(mp, "_POTRS_TARGET", "w29h_potrs")
    monkeypatch.setattr(mp, "_BATCHED_EIGH_DONATED_TARGET", "w29h_eigh_don")
    monkeypatch.setattr(mp, "_BATCHED_EIGH_TARGET", "w29h_eigh_nodon")
    monkeypatch.setattr(sp, "_SOLVE_LU_TARGET", "w29h_scalapack_lu")

    monkeypatch.setattr(
        loader, "has_target",
        lambda t, _p: t in set(tgts.keys()),
    )
    monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
    monkeypatch.setattr(mp, "context_key", lambda _m, col_major=False: 2901)
    monkeypatch.setattr(mp, "_validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(sp, "ensure_registered", lambda _m: None)
    monkeypatch.setattr(sp, "context_key", lambda _m: 2902)
    monkeypatch.setattr(sp, "validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(cf, "resolve_cholesky_face_backend", lambda _m, _r="auto": "cusolvermp")

    # 1a. DONATES & DONATABLE contract
    assert plan_mod.DONATES == {"eigh": (), "cholesky": (), "solve_lu": ()}
    assert plan_mod.DONATABLE == {"eigh": (0,), "cholesky": (0,), "solve_lu": (0, 1)}

    saved_mp = dict(mp._JIT_CACHE)
    saved_sp = dict(sp._JIT_CACHE)
    saved_scan = dict(plan_mod._SCAN_CACHE)
    try:
        mp._JIT_CACHE.clear()
        sp._JIT_CACHE.clear()
        plan_mod._SCAN_CACHE.clear()

        n = 16
        eye_np = np.broadcast_to(np.eye(n, dtype=np.complex128)[None], (1, n, n)).copy()
        rhs_np = (np.arange(n * n, dtype=np.float64).reshape(1, n, n) + 1.0).astype(np.complex128)

        # 1b. cholesky_factor / cholesky_solve: donate=False keeps A/B alive (prevents CUDA LU fallback crash!)
        for transposed in (False, True):
            sh_in = face_t if transposed else face
            A_keep = jax.device_put(eye_np, sh_in)
            L_h, bk = cf.cholesky_factor(A_keep, mesh=mesh, transposed=transposed, donate=False)
            assert bk == "cusolvermp"
            assert not A_keep.is_deleted()
            np.testing.assert_array_equal(np.asarray(A_keep), eye_np)

            B_keep = jax.device_put(rhs_np, face)
            X_keep = cf.cholesky_solve(L_h, B_keep, mesh=mesh, donate=False)
            assert not B_keep.is_deleted()
            np.testing.assert_array_equal(np.asarray(B_keep), rhs_np)
            assert X_keep.shape == rhs_np.shape

            # donate=True actually deletes A and B!
            A_don = jax.device_put(eye_np, sh_in)
            L_d, _ = cf.cholesky_factor(A_don, mesh=mesh, transposed=transposed, donate=True)
            assert A_don.is_deleted()

            B_don = jax.device_put(rhs_np, face)
            X_don = cf.cholesky_solve(L_d, B_don, mesh=mesh, donate=True)
            assert B_don.is_deleted()
            assert X_don.shape == rhs_np.shape

        # 1c. Real-L + complex-B bridge in cholesky_solve preserves caller's complex B
        eye_real = np.broadcast_to(np.eye(n, dtype=np.float64)[None], (1, n, n)).copy()
        A_r = jax.device_put(eye_real, face)
        L_r, _ = cf.cholesky_factor(A_r, mesh=mesh, donate=False)
        B_c = jax.device_put(rhs_np + 1j * rhs_np, face)
        X_c = cf.cholesky_solve(L_r, B_c, mesh=mesh, donate=False)
        assert not B_c.is_deleted()
        assert X_c.dtype == jnp.complex128 and X_c.shape == rhs_np.shape

        # 1d. ScaLAPACK solve_lu: donate=False preserves A/B, donate=True deletes A/B
        A_sp_k = jax.device_put(eye_np, face)
        B_sp_k = jax.device_put(rhs_np, face)
        X_sp_k = sp.batched_distributed_solve_lu(A_sp_k, B_sp_k, mesh=mesh, donate=False)
        assert not A_sp_k.is_deleted() and not B_sp_k.is_deleted()
        np.testing.assert_array_equal(np.asarray(X_sp_k), rhs_np)

        A_sp_d = jax.device_put(eye_np, face)
        B_sp_d = jax.device_put(rhs_np, face)
        X_sp_d = sp.batched_distributed_solve_lu(A_sp_d, B_sp_d, mesh=mesh, donate=True)
        assert A_sp_d.is_deleted() and B_sp_d.is_deleted()
        np.testing.assert_array_equal(np.asarray(X_sp_d), rhs_np)

        # 1e. Trace-safe inside outer jax.jit (ZERO nested donate_argnums errors!)
        @jax.jit
        def _traced_all(a, b):
            x_lu_nd = mp.batched_distributed_solve_lu(a, b, mesh=mesh, donate=False)
            x_sp_nd = sp.batched_distributed_solve_lu(a, b, mesh=mesh, donate=False)
            l_tr = mp.batched_distributed_cholesky(a, mesh=mesh, donate=False)
            x_po = mp.batched_distributed_potrs(l_tr, b, mesh=mesh, donate=False)
            w_e, q_e = mp.batched_distributed_eigh(a, mesh=mesh, block=n // 2, side=n, _columns=True, donate=False)
            return x_lu_nd, x_sp_nd, x_po, w_e, q_e

        outs = _traced_all(jax.device_put(eye_np, face), jax.device_put(rhs_np, face))
        assert outs[0].shape == rhs_np.shape and outs[3].shape == (1, n)

        @partial_jit_donate_b
        def _traced_donated_lu(a, b):
            return mp.batched_distributed_solve_lu(a, b, mesh=mesh, donate=True)

        A_td = jax.device_put(eye_np, face)
        B_td = jax.device_put(rhs_np, face)
        X_td = _traced_donated_lu(A_td, B_td)
        assert B_td.is_deleted()
        assert X_td.shape == rhs_np.shape

        # 1f. Plan("solve_lu", backend="cusolvermp") eager 3-stage contract:
        #     - donate=False preserves A and B
        #     - donate=True executes eager staged/zero-copy path, deletes A & B, verifies residual!
        lu_plan = plan_mod.Plan(
            op="solve_lu", requested="cusolvermp", backend="cusolvermp", mesh=mesh, n=n,
            in_sharding=NamedSharding(mesh, P("x", "y")),
            batch_in_sharding=face, requested_batched_route="auto",
        )
        assert lu_plan.donates == ()
        assert lu_plan.donatable == (0, 1)

        A_p_keep = jax.device_put(eye_np, face)
        B_p_keep = jax.device_put(rhs_np, face)
        X_p_keep = lu_plan.batched(A_p_keep, B_p_keep, donate=False)
        assert not A_p_keep.is_deleted() and not B_p_keep.is_deleted()
        np.testing.assert_allclose(np.asarray(X_p_keep), rhs_np, rtol=1e-12, atol=1e-12)

        A_p_don = jax.device_put(eye_np, face)
        B_p_don = jax.device_put(rhs_np, face)
        X_p_don = lu_plan.batched(A_p_don, B_p_don, donate=True)
        assert A_p_don.is_deleted() and B_p_don.is_deleted()
        np.testing.assert_allclose(np.asarray(X_p_don), rhs_np, rtol=1e-12, atol=1e-12)

        # 1f2. Plan("solve_lu", backend="scalapack") eager 3-stage contract:
        sp_plan = plan_mod.Plan(
            op="solve_lu", requested="scalapack", backend="scalapack", mesh=mesh, n=n,
            in_sharding=NamedSharding(mesh, P("x", "y")),
            batch_in_sharding=face, requested_batched_route="auto",
        )
        A_sp_pk = jax.device_put(eye_np, face)
        B_sp_pk = jax.device_put(rhs_np, face)
        X_sp_pk = sp_plan.batched(A_sp_pk, B_sp_pk, donate=False)
        assert not A_sp_pk.is_deleted() and not B_sp_pk.is_deleted()
        np.testing.assert_allclose(np.asarray(X_sp_pk), rhs_np, rtol=1e-12, atol=1e-12)

        A_sp_pd = jax.device_put(eye_np, face)
        B_sp_pd = jax.device_put(rhs_np, face)
        X_sp_pd = sp_plan.batched(A_sp_pd, B_sp_pd, donate=True)
        assert A_sp_pd.is_deleted() and B_sp_pd.is_deleted()
        np.testing.assert_allclose(np.asarray(X_sp_pd), rhs_np, rtol=1e-12, atol=1e-12)

        # 1g. Plan("eigh", backend="cusolvermp") eager 3-stage contract (3D & 2D):
        #     A = I has exact eigenpairs (1, I) which our stub returns -> passes Stage-3 postcheck!
        eig_plan = plan_mod.Plan(
            op="eigh", requested="cusolvermp", backend="cusolvermp", mesh=mesh, n=n,
            in_sharding=NamedSharding(mesh, P("x", "y")),
            batch_in_sharding=face, requested_batched_route="auto",
        )
        A_e3 = jax.device_put(eye_np, face)
        W_e3, Q_e3 = eig_plan.batched(A_e3, donate=True)
        assert A_e3.is_deleted()
        np.testing.assert_allclose(np.asarray(W_e3), 1.0, atol=1e-12)
        assert Q_e3.shape == (1, n, n)

        # Single-matrix 2D distributed_eigh via Plan.__call__(..., donate=True) deletes 2D A!
        A_e2 = jax.device_put(eye_np[0], NamedSharding(mesh, P("x", "y")))
        W_e2, Q_e2 = eig_plan(A_e2, donate=True)
        assert A_e2.is_deleted()
        np.testing.assert_allclose(np.asarray(W_e2), 1.0, atol=1e-12)
        assert Q_e2.shape == (n, n)

        # 1h. Traced Plan("eigh").batched(..., donate=True) inside make_donated_first_jit
        #     runs with ZERO nested donate_argnums!
        fn_first = eig_plan.make_donated_first_jit(
            lambda c: eig_plan.batched(c, donate=True),
            in_shardings=face,
            out_shardings=(NamedSharding(mesh, P()), face),
            donate_argnums=(0,),
        )
        A_m = jax.device_put(eye_np, face)
        (W_m, Q_m), status_m = fn_first(A_m)
        assert A_m.is_deleted()
        assert not eig_plan.status_failed(status_m)
        np.testing.assert_allclose(np.asarray(W_m), 1.0, atol=1e-12)
    finally:
        mp._JIT_CACHE.clear()
        mp._JIT_CACHE.update(saved_mp)
        sp._JIT_CACHE.clear()
        sp._JIT_CACHE.update(saved_sp)
        plan_mod._SCAN_CACHE.clear()
        plan_mod._SCAN_CACHE.update(saved_scan)


def partial_jit_donate_b(fn):
    return jax.jit(fn, donate_argnums=(1,))


def test_w29h_plan_eager_donated_eigh_deflate_and_staged_pad(monkeypatch):
    """3-stage eager donated Plan eigh reaches backend with concrete A (is_traced=False),
    handles exact-zero rows + indefinite spectrum via in-place deflate/restore, and
    Plan.__call__ forwards donate=True through one_device -> _library_plan()."""
    from distrib_la import _cusolvermp as mp
    plan_mod = importlib.import_module("distrib_la.plan")

    mesh = _mesh4((2, 2))
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    face2 = NamedSharding(mesh, P("x", "y"))
    n = 8
    rng = np.random.default_rng(2903)
    raw = rng.standard_normal((n - 2, n - 2)) + 1j * rng.standard_normal((n - 2, n - 2))
    sub = 0.5 * (raw + raw.conj().T)
    # Force an indefinite live submatrix (both negative and positive eigenvalues) + 2 exact-zero rows!
    evals_sub, evecs_sub = np.linalg.eigh(sub)
    evals_target = np.array([-3.5, -1.2, 0.4, 1.5, 2.8, 4.1], dtype=np.float64)
    sub_indef = (evecs_sub * evals_target[None, :]) @ evecs_sub.conj().T
    full_mat = np.zeros((2, n, n), dtype=np.complex128)
    full_mat[0, : n - 2, : n - 2] = sub_indef
    full_mat[1, : n - 2, : n - 2] = 0.5 * sub_indef

    seen_traced: list[tuple[bool, bool]] = []

    def fake_batched_eigh(A, *, mesh, _columns=False, donate=False, **_kw):
        seen_traced.append((isinstance(A, jax.core.Tracer), bool(donate)))
        A_np = np.asarray(A)
        # Verify deflate_zero_rows replaced the exact-zero rows with distinct negative sentinels!
        assert np.all(np.abs(np.diag(A_np[0, n - 2 :, n - 2 :])) > 1.0)
        w, v = np.linalg.eigh(A_np)
        return (
            jax.device_put(w, NamedSharding(mesh, P())),
            jax.device_put(v, face3),
        )

    monkeypatch.setattr(mp, "batched_distributed_eigh", fake_batched_eigh)
    saved_scan = dict(plan_mod._SCAN_CACHE)
    try:
        plan_mod._SCAN_CACHE.clear()
        eig_plan = plan_mod.Plan(
            op="eigh", requested="cusolvermp", backend="cusolvermp", mesh=mesh, n=n,
            in_sharding=face2, batch_in_sharding=face3, requested_batched_route="auto",
        )
        A_dev = jax.device_put(full_mat, face3)
        W_got, Q_got = eig_plan.batched(A_dev, donate=True)
        assert seen_traced == [(False, True)]
        assert A_dev.is_deleted()
        w_ref, _ = np.linalg.eigh(full_mat)
        np.testing.assert_allclose(np.asarray(W_got), w_ref, rtol=1e-12, atol=1e-12)
        Q_np = np.asarray(Q_got)
        for q in range(2):
            res = np.linalg.norm(full_mat[q] @ Q_np[q] - Q_np[q] * np.asarray(W_got)[q][None, :])
            assert res < 1e-11
            orth = np.linalg.norm(Q_np[q].conj().T @ Q_np[q] - np.eye(n))
            assert orth < 1e-11

        # Verify Plan.__call__ one_device -> _library_plan() forwards donate=True
        captured_donate: list[bool] = []
        fake_lib = lambda A, *a, donate=False, **kw: (captured_donate.append(bool(donate)) or (A, A))
        od_plan = plan_mod.Plan(
            op="eigh", requested="distributed", backend=plan_mod.ONE_DEVICE, mesh=mesh, n=n,
            in_sharding=face2, batch_in_sharding=face3, requested_batched_route="auto",
            budget_bytes=1 << 30,
        )
        monkeypatch.setattr(plan_mod, "_measured_rounds", lambda *_a, **_k: 0)
        monkeypatch.setattr(plan_mod.Plan, "_library_plan", lambda _self: fake_lib)
        od_plan(jax.device_put(full_mat[0], face2), donate=True)
        assert captured_donate == [True]
    finally:
        plan_mod._SCAN_CACHE.clear()
        plan_mod._SCAN_CACHE.update(saved_scan)


def test_w29h_batch_reshard_local_share_lt_2_sequential_scan_and_panel_fp64_guard(monkeypatch):
    """_batch_reshard uses sequential lax.scan when local_share0 < 2 (no +1..3M pipeline overshoot)
    with exact parity for both eigh and solve_lu; _panel_contraction guards fp64=False."""
    from distrib_la import _batch_reshard as br, _panel_matmul as pm

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(2904)
    n = 8

    # nb=4, rounds=4 -> m0=1, local_share0=ceil(1/4)=1 < 2
    # nb=6, rounds=3 -> m0=2, local_share0=ceil(2/4)=1 < 2
    for nb, rounds in ((4, 4), (6, 3)):
        raw = rng.standard_normal((nb, n, n)) + 1j * rng.standard_normal((nb, n, n))
        herm = 0.5 * (raw + np.swapaxes(raw.conj(), -1, -2)) + 6.0 * np.eye(n)[None]
        rhs = rng.standard_normal((nb, n, n)) + 1j * rng.standard_normal((nb, n, n))

        A_d = jax.device_put(herm, face)
        B_d = jax.device_put(rhs, face)

        w_seq, z_seq = br.reshard_rounds_call("eigh", mesh, A_d, rounds=rounds)
        w_ref, _ = np.linalg.eigh(herm)
        np.testing.assert_allclose(np.asarray(w_seq), w_ref, rtol=1e-12, atol=1e-12)
        z_np = np.asarray(z_seq)
        for i in range(nb):
            assert np.linalg.norm(herm[i] @ z_np[i] - z_np[i] * np.asarray(w_seq)[i][None, :]) < 1e-11

        x_seq = br.reshard_rounds_call("solve_lu", mesh, A_d, B_d, rounds=rounds)
        x_ref = np.linalg.solve(herm, rhs)
        np.testing.assert_allclose(np.asarray(x_seq), x_ref, rtol=1e-12, atol=1e-12)

    # _panel_contraction must NOT route fp32/c64 operands to fp64-only device FFI targets!
    monkeypatch.setattr(pm, "active_local_route", lambda _p: "device")
    monkeypatch.setattr(
        "distrib_la._active_local_device.require_active_local_device",
        lambda _p: pytest.fail("fp64=False must not invoke fp64-only active_local_device"),
    )
    c_fn = pm._panel_contraction(mesh, active=True, fp64=False)
    a32 = jnp.ones((1, 4, 4), dtype=jnp.float32)
    b32 = jnp.ones((1, 4, 4), dtype=jnp.float32)
    bnds = jnp.array([[0, 4]], dtype=jnp.int32)
    out32 = c_fn(a32, b32, bnds, None)
    np.testing.assert_allclose(np.asarray(out32), 4.0 * np.ones((1, 4, 4), dtype=np.float32))


# ===========================================================================
# 2. Spec 7B Fix 1: ROCm eigh Stability, Subspace, Polar, CholQR
# ===========================================================================


def test_w29h_local_eigh_scalar_guard_and_rocm_real_jacobi_retry(monkeypatch):
    """_reflected_eigh substitutes a well-separated diagonal before _solve on scalar/zero slots;
    ROCm real-dtype 2D and batched stacks retry non-finite pairs via eigh_local_jacobi."""
    from distrib_la import local_eigh as le

    # 2a. Scalar/zero slot guard BEFORE _solve in _reflected_eigh
    rng = np.random.default_rng(2905)
    n = 8
    raw = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    h_gen = 0.5 * (raw + raw.conj().T)
    batch = jnp.stack([
        jnp.zeros((n, n), dtype=jnp.complex128),
        (3.5 + 0.0j) * jnp.eye(n, dtype=jnp.complex128),
        jnp.asarray(h_gen),
    ], axis=0)

    seen_inputs = []

    def spy_solve(b):
        b_np = np.asarray(b)
        seen_inputs.append(b_np)
        # Neither slot 0 (zero) nor slot 1 (3.5*I) may reach _solve as a scalar/zero matrix!
        for slot in (0, 1):
            w_s = np.linalg.eigvalsh(b_np[slot])
            assert np.ptp(w_s) > 0.5, f"slot {slot} reached _solve with degenerate spectrum {w_s}"
        return jnp.linalg.eigh(b)

    w, v = le._reflected_eigh(batch, None, True, solve=spy_solve)
    assert len(seen_inputs) == 1
    np.testing.assert_allclose(np.asarray(w[0]), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(v[0]), np.eye(n), atol=1e-14)
    np.testing.assert_allclose(np.asarray(w[1]), 3.5, atol=1e-14)
    np.testing.assert_allclose(np.asarray(v[1]), np.eye(n), atol=1e-14)
    w_ref, _ = np.linalg.eigh(h_gen)
    np.testing.assert_allclose(np.asarray(w[2]), w_ref, rtol=1e-12, atol=1e-12)

    # 2b. ROCm real-dtype 2D (row is None) retries finite-w / NaN-v via eigh_local_jacobi
    r_mat = rng.standard_normal((12, 12))
    r_sym = jnp.asarray(0.5 * (r_mat + r_mat.T), dtype=jnp.float64)
    jacobi_calls = []
    orig_jnp_eigh = jnp.linalg.eigh

    def fake_jacobi(mat):
        jacobi_calls.append(tuple(mat.shape))
        return le.EighResult(*orig_jnp_eigh(mat))

    monkeypatch.setattr(le, "_process_leg_key", lambda: "ROCM")
    monkeypatch.setattr(le, "eigh_local_jacobi", fake_jacobi)
    monkeypatch.setattr(
        jnp.linalg, "eigh",
        lambda a, **_kw: (
            jnp.ones(a.shape[:-1], dtype=jnp.float64),
            jnp.full(a.shape, jnp.nan, dtype=a.dtype),
        ),
    )
    w2, v2 = le.eigh_local(r_sym)
    assert jacobi_calls == [(12, 12)]
    assert np.all(np.isfinite(np.asarray(w2))) and np.all(np.isfinite(np.asarray(v2)))
    np.testing.assert_allclose(np.asarray(w2), np.linalg.eigvalsh(np.asarray(r_sym)), rtol=1e-12, atol=1e-12)

    # 2c. ROCm real-dtype batched in-window (row is not None: b=2, n=40) also retries via Jacobi!
    jacobi_calls.clear()
    r_batch = rng.standard_normal((2, 40, 40))
    r_batch = jnp.asarray(0.5 * (r_batch + np.swapaxes(r_batch, -1, -2)), dtype=jnp.float64)
    monkeypatch.setattr(
        le, "_native_batched_eigh",
        lambda _row, a: (
            jnp.ones(a.shape[:-1], dtype=jnp.float64),
            jnp.full(a.shape, jnp.nan, dtype=a.dtype),
        ),
    )
    wb, vb = le.eigh_local(r_batch)
    assert len(jacobi_calls) >= 1
    assert np.all(np.isfinite(np.asarray(wb))) and np.all(np.isfinite(np.asarray(vb)))
    np.testing.assert_allclose(np.asarray(wb), np.linalg.eigvalsh(np.asarray(r_batch)), rtol=1e-12, atol=1e-12)

    # 2d. Non-finite input NEVER enters Jacobi retry
    jacobi_calls.clear()
    r_bad = r_sym.at[0, 0].set(jnp.nan)
    wn, vn = le.eigh_local(r_bad)
    assert jacobi_calls == []
    assert not np.all(np.isfinite(np.asarray(vn)))


def test_w29h_subspace_distinct_sentinels_and_polar_cholqr_finite_guards(monkeypatch):
    """XlaSubspacePlan uses distinct sentinels; checked_local_eigh works for 2D/3D/4D and
    poisons w on NaN v; polar & chol_qr detect NaN eigenvectors even when eigenvalues are finite."""
    from distrib_la import (
        _batch_reshard as br,
        _result_check as rc,
        chol_qr,
        polar,
        subspace,
    )
    plan_mod = importlib.import_module("distrib_la.plan")

    # 2a. XlaSubspacePlan.eigh distinct sentinels (no degenerate constant sentinel block!)
    cap, n_eig, m = 16, 4, 6
    rng = np.random.default_rng(2906)
    raw = rng.standard_normal((cap, cap)) + 1j * rng.standard_normal((cap, cap))
    h_mat = 0.5 * (raw + raw.conj().T)
    # Inject small imaginary noise on diagonal to prove lower-triangle symmetrization cleans it
    h_noisy = h_mat + 1j * np.diag(np.full(cap, 1e-13))

    captured_mats = []
    orig_checked = subspace.checked_local_eigh

    def spy_checked(a):
        captured_mats.append(np.asarray(a))
        return orig_checked(a)

    monkeypatch.setattr(subspace, "checked_local_eigh", spy_checked)
    xla_plan = subspace.XlaSubspacePlan(capacity=cap, n_eig=n_eig)
    cpu_plan = subspace.CpuSubspacePlan(capacity=cap, n_eig=n_eig)
    wx, vx = xla_plan.eigh(jnp.asarray(h_noisy), m)
    wc, vc = cpu_plan.eigh(jnp.asarray(h_mat), m)
    assert len(captured_mats) == 1
    inactive_diag = np.real(np.diag(captured_mats[0]))[m:]
    assert len(np.unique(np.round(inactive_diag, 10))) == cap - m, (
        f"expected distinct sentinels, got {inactive_diag}"
    )
    np.testing.assert_allclose(np.asarray(wx), np.asarray(wc), rtol=1e-12, atol=1e-12)

    # 2b. checked_local_eigh works on 2D, 3D, and 4D, and repairs NaN eigenvectors on GPU
    h2 = jnp.asarray(h_mat[:4, :4])
    h3 = jnp.stack([h2, 2.0 * h2], axis=0)
    h4 = jnp.stack([h3, 3.0 * h3], axis=0)
    for arr in (h2, h3, h4):
        w_ok, v_ok = rc.checked_local_eigh(arr)
        assert w_ok.shape == arr.shape[:-1] and v_ok.shape == arr.shape
        assert np.all(np.isfinite(np.asarray(w_ok))) and np.all(np.isfinite(np.asarray(v_ok)))

    # 2c. _normal_svd poisons s when eigh returns finite eigenvalues with NaN eigenvectors
    s_bad, v_bad = polar._normal_svd(
        h3, lambda a: (jnp.ones(a.shape[:-1], dtype=jnp.float64), jnp.full_like(a, jnp.nan))
    )
    assert np.all(np.isnan(np.asarray(s_bad)))

    # 2d. _retry_batch_normal recovers slice with finite s and NaN v
    mesh = _mesh4((2, 2))
    batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    rep_sh = NamedSharding(mesh, P())
    w_stack = jax.device_put(np.broadcast_to(h_mat[:4, :4][None], (4, 4, 4)).copy(), batch_sh)
    s_fin = jax.device_put(np.ones((4, 4), dtype=np.float64), rep_sh)
    v_corrupt = np.broadcast_to(np.eye(4, dtype=np.complex128)[None], (4, 4, 4)).copy()
    v_corrupt[1, 0, 0] = np.nan
    s_rec, v_rec = polar._retry_batch_normal(mesh)(w_stack, s_fin, jax.device_put(v_corrupt, batch_sh))
    assert np.all(np.isfinite(np.asarray(s_rec)))
    assert np.all(np.isfinite(np.asarray(v_rec)))
    s_true = np.linalg.svd(h_mat[:4, :4], compute_uv=False)[::-1]
    np.testing.assert_allclose(np.asarray(s_rec)[1], s_true, rtol=1e-12, atol=1e-12)

    # 2e. Plan.batched batch-layout refuses finite W with NaN Z
    monkeypatch.setattr(
        br, "batch_layout_eigh_call",
        lambda _op, _mesh, a, **_k: (
            jax.device_put(np.ones(a.shape[:-1], dtype=np.float64), rep_sh),
            jax.device_put(np.full(a.shape, np.nan, dtype=a.dtype), batch_sh),
        ),
    )
    ep = plan_mod.plan("eigh", mesh, backend="off")
    with pytest.raises(RuntimeError, match="not finite"):
        ep.batched(w_stack)

    # 2f. chol_qr: rank-deficient matrix (rank < ell) + NaN eigenvector detection
    u_rk = rng.standard_normal((12, 3)) + 1j * rng.standard_normal((12, 3))
    a_rk = jnp.asarray(u_rk @ u_rk.conj().T, dtype=jnp.complex128)
    vals_rk, vecs_rk, conv_rk = chol_qr.batched_hermitian_subspace_eigh(
        a_rk[None], width=4, oversample=2, return_converged=True,
    )
    assert bool(np.asarray(conv_rk)[0])
    assert np.all(np.isfinite(np.asarray(vals_rk))) and np.all(np.isfinite(np.asarray(vecs_rk)))
    np.testing.assert_allclose(
        np.asarray(vals_rk)[0], np.linalg.eigvalsh(np.asarray(a_rk))[::-1][:4], rtol=1e-10, atol=1e-10,
    )

    # Inject finite eigenvalues + NaN eigenvectors into chol_qr.native_eigh -> converged MUST be False!
    monkeypatch.setattr(
        chol_qr, "native_eigh",
        lambda a: (jnp.ones(a.shape[:-1], dtype=jnp.float64), jnp.full_like(a, jnp.nan)),
    )
    _, _, ok_full = chol_qr.batched_hermitian_subspace_eigh(
        a_rk[None], width=4, oversample=12, return_converged=True,
    )
    assert not bool(np.asarray(ok_full)[0])
    _, _, ok_fb = chol_qr.batched_hermitian_subspace_eigh(
        a_rk[None], width=2, oversample=2, max_iter=2, fallback_to_eigh=True, return_converged=True,
    )
    assert not bool(np.asarray(ok_fb)[0])


# ===========================================================================
# 3. Mission 2: ffi/fft.py, jax_compile_cache.py, runtime/__init__.py, run_session.py
# ===========================================================================


def test_w29h_stage_nvrtc_headers_sync_lock_and_atomic_publish(tmp_path, monkeypatch):
    """stage_nvrtc_headers holds LOCK_EX synchronously before returning; Phase 1 & Phase 2
    publish atomically without rmtree(base) or truncating live Phase-1 files, and lock_fd closes."""
    from ffi import fft as F

    src = tmp_path / "mathdx"
    cinc = tmp_path / "cuda_inc"
    (src / "include" / "cufftdx").mkdir(parents=True)
    (src / "include" / "commondx").mkdir(parents=True)
    (src / "include" / "cublasdx").mkdir(parents=True)
    (src / "external" / "cutlass" / "include" / "cutlass").mkdir(parents=True)
    (cinc / "cccl" / "cuda" / "std" / "__cccl").mkdir(parents=True)

    (src / "include" / "cufftdx" / "cufftdx_version.hpp").write_text("v1\n")
    (src / "include" / "commondx" / "commondx_version.hpp").write_text("v1\n")
    (src / "include" / "cublasdx" / "cublasdx_core.hpp").write_text("cublas_v1\n")
    (src / "include" / "cublasdx.hpp").write_text("cublas_top\n")
    (src / "external" / "cutlass" / "include" / "cutlass" / "version.h").write_text("cut_v1\n")
    (cinc / "cccl" / "cuda" / "std" / "__cccl" / "version.h").write_text("cccl_v1\n")
    (cinc / "cuda_runtime.h").write_text("rt_v1\n")

    user_tag = f"w29h_test_{os.getpid()}_{time.time_ns()}"
    monkeypatch.setenv("USER", user_tag)
    monkeypatch.setattr(F, "mathdx_root", lambda: str(src))
    monkeypatch.setattr(F, "_nvrtc_cuda_include", lambda: str(cinc))
    monkeypatch.setattr(F, "_is_node_local_path", lambda _p: False)

    # Gate the worker thread so we can inspect LOCK_EX right after stage_nvrtc_headers() returns!
    entered = threading.Event()
    release = threading.Event()
    orig_copy = F._copy_nvrtc_headers

    def gated_copy(s, c, b, lock_fd=None):
        entered.set()
        release.wait(timeout=5.0)
        return orig_copy(s, c, b, lock_fd)

    monkeypatch.setattr(F, "_copy_nvrtc_headers", gated_copy)
    saved_stage = list(F._NVRTC_STAGE)
    base = ""
    try:
        F._NVRTC_STAGE.clear()
        base = F.stage_nvrtc_headers()
        assert base and os.path.exists(base + ".lock")
        assert entered.wait(timeout=2.0)

        # LOCK_EX MUST already be held by the stager BEFORE stage_nvrtc_headers() returned!
        probe_fd = os.open(base + ".lock", os.O_RDONLY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(probe_fd)

        # A peer caller on the same node sees BlockingIOError and returns immediately without spawning!
        F._NVRTC_STAGE.clear()
        spawned_peer = []
        orig_thread = threading.Thread

        class _NoPeerThread:
            def __init__(self, *a, **k):
                spawned_peer.append((a, k))
                raise AssertionError("peer rank must not spawn staging thread while LOCK_EX is held")

        monkeypatch.setattr(threading, "Thread", _NoPeerThread)
        assert F.stage_nvrtc_headers() == base
        assert spawned_peer == []
        monkeypatch.setattr(threading, "Thread", orig_thread)

        # Let staging finish Phase 1 + Phase 2
        release.set()
        deadline = time.monotonic() + 5.0
        while not os.path.exists(os.path.join(base, ".complete")) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert os.path.exists(os.path.join(base, ".complete_cufftdx"))
        assert os.path.exists(os.path.join(base, ".complete"))
        assert (pathlib.Path(base) / "nvidia/mathdx/include/cufftdx/cufftdx_version.hpp").read_text() == "v1\n"
        assert (pathlib.Path(base) / "nvidia/mathdx/include/cublasdx.hpp").read_text() == "cublas_top\n"
        assert (pathlib.Path(base) / "nvidia/mathdx/external/cutlass/include/cutlass/version.h").read_text() == "cut_v1\n"

        # Lock MUST be released after worker exits (finally: os.close(lock_fd))!
        deadline = time.monotonic() + 2.0
        acquired = False
        while time.monotonic() < deadline:
            fd2 = os.open(base + ".lock", os.O_RDWR)
            try:
                fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                time.sleep(0.01)
            finally:
                os.close(fd2)
        assert acquired, "lock_fd was not closed/released after _copy_nvrtc_headers finished"

        # Phase-2-only resume (Phase 1 already complete): Phase-1 file inode MUST stay untouched!
        p1_file = pathlib.Path(base) / "nvidia/mathdx/include/cufftdx/cufftdx_version.hpp"
        ino_before = p1_file.stat().st_ino
        os.unlink(os.path.join(base, ".complete"))
        orig_copy(str(src), str(cinc), base)
        assert p1_file.stat().st_ino == ino_before
        assert os.path.exists(os.path.join(base, ".complete"))
    finally:
        release.set()
        F._NVRTC_STAGE[:] = saved_stage
        stage_root = pathlib.Path(f"/tmp/lorrax-{user_tag}")
        if stage_root.exists():
            shutil.rmtree(stage_root, ignore_errors=True)


def test_w29h_fft_cuda_prewarm_seed_collision_and_multirank_probe_agreement(tmp_path, monkeypatch):
    """Covers Fix 2A & 2C in src/ffi/fft.py:
    - prewarm_fourier_pair checks != 'cuda' (not 'nvidia')
    - seed_cubin_cache uses unique temp link + unlinks on error + suppresses warning if peer created dst
    - require_kconv(defer_probe=True) broadcasts rank-0 decision over dedicated KV key
    - _probe_kconv_compile skips cubin_cache_dir on rank != 0
    - _demote_if_any_failed uses reduce_bytes_to_all with dedicated key (never all_gather_processes)
    """
    from ffi import fft as F

    # 3a. prewarm_fourier_pair(None, ...) recognizes device_vendor == 'cuda' and skips 'rocm'
    called_lib = []
    monkeypatch.setattr(F, "pair_build_attrs", lambda: {"mathdx_root": "/m", "cubin_dir": "/c"})
    monkeypatch.setattr(F, "stage_nvrtc_headers", lambda: "/tmp/s")
    monkeypatch.setattr("ffi.common.ffi_loader.get_lib", lambda p: (called_lib.append(p) or SimpleNamespace()))
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="gpu", device_kind="NVIDIA A100")])
    monkeypatch.setattr(jax, "local_devices", lambda: [SimpleNamespace(platform="gpu", device_kind="NVIDIA A100", local_hardware_id=0)])
    F.prewarm_fourier_pair(None, 4, 4, 4, 4)
    assert called_lib == ["CUDA"]

    called_lib.clear()
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="gpu", device_kind="AMD Instinct MI250X")])
    F.prewarm_fourier_pair(None, 4, 4, 4, 4)
    assert called_lib == []

    # 3b. seed_cubin_cache unique temp name + cleanup on os.replace OSError
    store = tmp_path / "store"
    cache = tmp_path / "cache"
    store.mkdir()
    cache.mkdir()
    (store / "a.cubin").write_bytes(b"imgA")
    (store / "b.cubin").write_bytes(b"imgB")
    F.seed_cubin_cache.cache_clear()
    assert F.seed_cubin_cache(str(store), str(cache)) == 2
    assert (cache / "a.cubin").is_symlink()

    # Simulate os.replace failure where dst does not exist -> temp symlink MUST be unlinked!
    (store / "c.cubin").write_bytes(b"imgC")
    F.seed_cubin_cache.cache_clear()
    orig_replace = os.replace
    monkeypatch.setattr(os, "replace", lambda s, d: (_ for _ in ()).throw(OSError("simulated replace fail")))
    with pytest.warns(RuntimeWarning, match="not linked"):
        F.seed_cubin_cache(str(store), str(cache))
    monkeypatch.setattr(os, "replace", orig_replace)
    assert [p.name for p in cache.glob("*.link.*")] == []

    # 3c. _probe_kconv_compile skips cubin_cache_dir on rank != 0
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(jax, "process_index", lambda: 2)
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: pytest.fail("rank != 0 must not call cubin_cache_dir"))
    F._probe_kconv_compile(SimpleNamespace())

    # 3d. _demote_if_any_failed uses reduce_bytes_to_all with dedicated key (NOT all_gather_processes)
    monkeypatch.setattr(
        "common.collectives.all_gather_processes",
        lambda *_a, **_k: pytest.fail("_demote_if_any_failed must not use anonymous all_gather_processes"),
    )
    seen_keys = []

    def fake_reduce(buf, *, key, reduce, **_kw):
        seen_keys.append(key)
        return reduce([buf])

    monkeypatch.setattr("ffi.common.broadcast.reduce_bytes_to_all", fake_reduce)
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    down: list = []
    monkeypatch.setattr("common.jax_compile_cache.record_demotion", lambda *_a, **_k: None)
    assert F._demote_if_any_failed(
        lambda _m: (_ for _ in ()).throw(RuntimeError("boom")),
        SimpleNamespace(), down, "nvidia-mathdx", "peer", "banner",
    ) is True
    assert len(seen_keys) == 1 and seen_keys[0].startswith("lorrax/kconv/probe_verdict/nvidia-mathdx/v1/")
    assert down == ["boom"]

    # 3e. require_kconv(defer_probe=True) at P > 1 broadcasts rank-0 stamp verdict to all peers
    bcast_calls = []

    def fake_bcast(buf, *, key, **_kw):
        bcast_calls.append((key, int(buf[0])))
        return np.asarray([0], dtype=np.uint8)  # rank 0 warm stamp => False on all ranks!

    monkeypatch.setattr("ffi.common.broadcast.broadcast_bytes", fake_bcast)
    monkeypatch.setattr(F, "_KCONV_DEVICE_PRECONDITION", {})
    monkeypatch.setattr(F, "kconv_backend", lambda _m: "mathdx")
    monkeypatch.setattr(F, "mathdx_root", lambda: "/fake/mathdx")
    monkeypatch.setattr(F, "_require_target", lambda _t, _p: None)
    # Peer rank has cold/missing stamp (False), yet MUST receive rank-0's broadcast (False => not deferred)!
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(jax, "process_index", lambda: 3)
    monkeypatch.setattr(F, "has_valid_kconv_ready_stamp", lambda _m: pytest.fail("peer rank must not read stamp"))
    prev_def = F._MATHDX_PROBE_DEFERRED[0]
    try:
        mesh_stub = SimpleNamespace(
            size=4,
            devices=np.array([SimpleNamespace(platform="cpu", device_kind="cpu")]),
        )
        assert F.require_kconv(mesh_stub, announce=False, defer_probe=True) == "mathdx"
        assert F._MATHDX_PROBE_DEFERRED[0] is False
        assert len(bcast_calls) == 1 and bcast_calls[0][0].startswith("lorrax/kconv/mathdx_defer/v1/")
    finally:
        F._MATHDX_PROBE_DEFERRED[0] = prev_def


def test_w29h_jax_compile_cache_1rank_failure_agreement_and_probe_err(tmp_path, monkeypatch):
    """Covers Fix 2D.1:
    - _agree_cache_arm_ok disarms ALL ranks when 1 rank fails local FS/mkdir (zero 60 s stall!)
    - _detect_cache_writer writes b'ERR' on rank-0 probe open failure so peers exit immediately!
    """
    from common import jax_compile_cache as jcc

    # 3a. 4 simulated ranks: rank 2 fails local FS -> ALL 4 ranks agree False in < 1 s!
    kv = _FakeKVClient()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(jcc._agree_cache_arm_ok, r != 2, r, 4, kv)
            for r in range(4)
        ]
        verdicts = [f.result(timeout=5.0) for f in futs]
    assert verdicts == [False, False, False, False]

    # All 4 ranks succeed -> ALL 4 ranks agree True!
    kv2 = _FakeKVClient()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(jcc._agree_cache_arm_ok, True, r, 4, kv2)
            for r in range(4)
        ]
        verdicts2 = [f.result(timeout=5.0) for f in futs]
    assert verdicts2 == [True, True, True, True]

    # 3b. _detect_cache_writer: rank 0 fails os.open(probe_file) -> writes b'ERR', peers exit fast!
    kv3 = _FakeKVClient()
    monkeypatch.setattr(jcc, "_is_single_node_job", lambda _n: False)
    missing_dir = tmp_path / "does_not_exist_rank0"
    ok_dir = tmp_path / "ok_peers"
    ok_dir.mkdir()
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(jcc._detect_cache_writer, missing_dir if r == 0 else ok_dir, r, 4, kv3)
            for r in range(4)
        ]
        res = [f.result(timeout=5.0) for f in futs]
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0, f"peers stalled instead of exiting on b'ERR': {elapsed:.2f}s"
    assert res == [(True, False), (False, False), (False, False), (False, False)]


def test_w29h_runtime_device_memory_facts_no_collective_and_run_session_pre_publish_barrier(
    tmp_path, monkeypatch,
):
    """Covers Fix 2D.2 & 2D.4:
    - runtime._device_memory_facts(verbose=True) NEVER calls all_gather_processes
    - RunSession.complete calls barrier('<prefix>.pre_publish_check') BEFORE published_artifacts()
    """
    import runtime
    from runtime.run_session import RunSession

    # 3a. _device_memory_facts with verbose=True must NOT call all_gather_processes!
    monkeypatch.setattr(
        "common.collectives.all_gather_processes",
        lambda *_a, **_k: pytest.fail("_device_memory_facts must never enter all_gather_processes under verbose"),
    )
    monkeypatch.setattr("runtime.xla_memory.outside_pool_bytes", lambda _ord: 1_234_567)
    monkeypatch.setattr("common.gpu_utils.device_budget_bytes", lambda: 60_000_000_000)
    facts = runtime._device_memory_facts(
        SimpleNamespace(local_hardware_id=0), total=80_000_000_000, verbose=True,
    )
    assert facts["outside_max"] == 1_234_567
    line, _warn = runtime.device_memory_summary(facts)
    assert line is not None and "0.00 GB" in line

    # 3b. RunSession.complete orders barrier(pre_publish_check) -> published_artifacts -> barrier(report_written)
    events: list[str] = []
    monkeypatch.setattr(
        "common.collectives.barrier",
        lambda tag: events.append(f"barrier:{tag}"),
    )
    monkeypatch.setattr(
        "runtime.run_session.published_artifacts",
        lambda rows, *, print_fn: (events.append("published_artifacts") or True),
    )

    art = tmp_path / "out.h5"
    art.write_bytes(b"ok")
    rt_stub = SimpleNamespace(process_index=0, process_count=1, facts={})
    with RunSession(rt_stub, "gw", None, stages=()) as sess:
        sess.complete(published=[("Sigma", str(art), True)])

    assert events == [
        "barrier:gw.pre_publish_check",
        "published_artifacts",
        "barrier:gw.report_written",
    ]
