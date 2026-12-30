"""Wave 28F unit tests: CUDA cuSOLVERMp buffer donation, in-place transpose,
INT32_MIN-safe eigh info poisoning (W + Q), and NVRTC cold-start fixes.
"""
from __future__ import annotations

import ctypes
import pathlib
import shutil
import subprocess
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

_REPO = pathlib.Path(__file__).resolve().parents[2]


def _mesh(p: int) -> Mesh:
    devs = np.array(jax.devices())
    if devs.size < p * p:
        pytest.skip(f"needs {p * p} devices, got {devs.size}")
    return Mesh(devs[: p * p].reshape(p, p), ("x", "y"))


def _decode_upper_tile_py(num_tiles: int, gx: int, gy: int) -> tuple[int, int]:
    """Exact Python mirror of decode_upper_tile in transpose_inplace.cu."""
    if (num_tiles & 1) != 0:
        if gy <= gx:
            return gy, gx
        return num_tiles - gy, num_tiles - 1 - gx
    if gx < num_tiles and gy <= gx:
        return gy, gx
    if gx == num_tiles:
        half = num_tiles >> 1
        return half + gy, half + gy
    return num_tiles - 1 - gy, num_tiles - 1 - gx


def test_transpose_inplace_upper_tile_bijection():
    """Folded 2-D launch grid covers every upper-triangle tile (0 <= r <= c < T) exactly once."""
    for t in range(1, 66):
        grid_x = t if (t & 1) else (t + 1)
        grid_y = ((t + 1) >> 1) if (t & 1) else (t >> 1)
        seen = [
            _decode_upper_tile_py(t, gx, gy)
            for gy in range(grid_y)
            for gx in range(grid_x)
        ]
        expected = [(r, c) for r in range(t) for c in range(r, t)]
        assert len(seen) == len(expected) == t * (t + 1) // 2
        assert sorted(seen) == expected


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
@pytest.mark.parametrize("donate", [False, True])
@pytest.mark.parametrize("nq", [1, 3])
def test_batched_eigh_info_poisoning_int32_min_poisons_w_and_q(monkeypatch, dtype, donate, nq):
    """INT32_MIN, negative, and positive infos poison BOTH W and Q on the failing slice(s)."""
    from distrib_la import _cusolvermp as mp, loader

    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    n, p, mb = 32, 2, 16
    rng = np.random.default_rng(2801)
    arr = rng.standard_normal((nq, n, n))
    if dtype == jnp.complex128:
        arr = arr + 1j * rng.standard_normal((nq, n, n))
    arr = arr.astype(np.dtype(dtype))

    # Inject INT32_MIN on rank 0 only for slice 0 (where jnp.abs(INT32_MIN) used to
    # overflow to -2147483648 and pmax with rank 1..3's 0 returned 0, dropping the error!).
    # For nq == 3 also test negative (-7) on slice 2 while slice 1 stays healthy (info == 0).
    def fake_ffi_call(target, outputs, **kwargs):
        def _invoke(local_A, **attrs):
            nq_l = local_A.shape[0]
            W = jnp.ones((nq_l, attrs["n"]), jnp.float64)
            Q = local_A * jnp.asarray(1.0, dtype=local_A.dtype)
            is_r0 = (jax.lax.axis_index("x") == 0) & (jax.lax.axis_index("y") == 0)
            if nq_l == 1:
                bad_vec = jnp.array([-2147483648], dtype=jnp.int32)
            else:
                bad_vec = jnp.array([-2147483648, 0, -7], dtype=jnp.int32)
            infos = jnp.where(is_r0, bad_vec, jnp.zeros((nq_l,), dtype=jnp.int32))
            if target == mp._BATCHED_EIGH_DONATED_TARGET:
                return W, Q, infos, local_A
            return W, Q, infos
        return _invoke

    monkeypatch.setattr(
        loader, "has_target",
        lambda t, _p: t in (mp._BATCHED_EIGH_TARGET, mp._BATCHED_EIGH_DONATED_TARGET),
    )
    monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
    monkeypatch.setattr(mp, "context_key", lambda _m, col_major=False: 2801)
    monkeypatch.setattr(mp, "_validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)

    saved = dict(mp._JIT_CACHE)
    try:
        mp._JIT_CACHE.clear()
        A_d = jax.device_put(arr, face)
        W, Q = mp.batched_distributed_eigh(
            A_d, mesh=mesh, block=mb, side=n, _columns=True, donate=donate
        )
        W_np, Q_np = np.asarray(W), np.asarray(Q)
        assert np.all(np.isnan(W_np[0])), f"INT32_MIN slice 0 W not poisoned: {W_np[0]}"
        assert np.all(np.isnan(Q_np[0])), f"INT32_MIN slice 0 Q not poisoned"
        if nq == 3:
            assert np.all(np.isfinite(W_np[1])) and np.all(np.isfinite(Q_np[1]))
            assert np.all(np.isnan(W_np[2])) and np.all(np.isnan(Q_np[2]))
    finally:
        mp._JIT_CACHE.clear()
        mp._JIT_CACHE.update(saved)


def test_solve_lu_and_eigh_fallback_when_donated_symbols_absent(monkeypatch):
    """Older ABI-15 libraries lacking donated symbols fall back cleanly without raising."""
    from distrib_la import _cusolvermp as mp, loader
    from ffi.common import ffi_loader

    assert loader.LORRAX_FFI_ABI_VERSION == ffi_loader.LORRAX_FFI_ABI_VERSION == 15

    mesh = _mesh(1)
    captured = []

    def fake_ffi_call(target, outputs, **kwargs):
        def _invoke(*args, **attrs):
            captured.append((target, kwargs.get("input_output_aliases"), attrs))
            if isinstance(outputs, tuple):
                return tuple(jnp.zeros(o.shape, o.dtype) for o in outputs)
            return jnp.zeros(outputs.shape, outputs.dtype)
        return _invoke

    monkeypatch.setattr(
        loader, "has_target",
        lambda t, _p: t in (mp._SOLVE_LU_RM_TARGET, mp._BATCHED_EIGH_TARGET),
    )
    monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
    monkeypatch.setattr(loader, "loaded_lib_path", lambda _p: "/fake/old_abi15.so")
    monkeypatch.setattr(mp, "context_key", lambda _m, col_major=False: 2802)
    monkeypatch.setattr(mp, "_validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)

    saved_jit = dict(mp._JIT_CACHE)
    saved_opt = set(mp._OPTIONAL_TARGETS_REGISTERED)
    try:
        mp._JIT_CACHE.clear()
        mp._OPTIONAL_TARGETS_REGISTERED.clear()
        A = jnp.eye(8, dtype=jnp.complex128)[None]
        B = jnp.ones((1, 8, 8), dtype=jnp.complex128)
        X = mp.batched_distributed_solve_lu(A, B, mesh=mesh, donate=True)
        assert X.shape == (1, 8, 8)
        assert captured[-1][0] == mp._SOLVE_LU_RM_TARGET
        assert captured[-1][1] == {1: 0}

        W, Q = mp.batched_distributed_eigh(A, mesh=mesh, block=8, side=8, _columns=True, donate=True)
        assert W.shape == (1, 8) and Q.shape == (1, 8, 8)
        assert captured[-1][0] == mp._BATCHED_EIGH_TARGET
        assert captured[-1][1] is None
    finally:
        mp._JIT_CACHE.clear()
        mp._JIT_CACHE.update(saved_jit)
        mp._OPTIONAL_TARGETS_REGISTERED.clear()
        mp._OPTIONAL_TARGETS_REGISTERED.update(saved_opt)


def test_xla_zero_copy_donation_aliasing_lu_and_eigh(tmp_path, monkeypatch):
    """Compile real XLA FFI stubs on CPU and prove zero-copy aliasing & HBM drop."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available for CPU XLA FFI stub")

    inc = jax.ffi.include_dir()
    src = tmp_path / "w28f_stub.cc"
    so = tmp_path / "w28f_stub.so"
    src.write_text(
        '#include "xla/ffi/api/ffi.h"\n'
        "namespace ffi = xla::ffi;\n"
        "static ffi::Error lu_don(ffi::AnyBuffer, ffi::AnyBuffer, "
        "ffi::Result<ffi::AnyBuffer>, ffi::Result<ffi::AnyBuffer>, "
        "int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) "
        "{ return ffi::Error::Success(); }\n"
        "static ffi::Error lu_rm(ffi::AnyBuffer, ffi::AnyBuffer, "
        "ffi::Result<ffi::AnyBuffer>, "
        "int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) "
        "{ return ffi::Error::Success(); }\n"
        "static ffi::Error eigh_don(ffi::AnyBuffer, ffi::Result<ffi::AnyBuffer>, "
        "ffi::Result<ffi::AnyBuffer>, ffi::Result<ffi::AnyBuffer>, ffi::Result<ffi::AnyBuffer>, "
        "int64_t, int64_t, int64_t, int64_t, int64_t, bool, bool) "
        "{ return ffi::Error::Success(); }\n"
        "static ffi::Error eigh_nodon(ffi::AnyBuffer, ffi::Result<ffi::AnyBuffer>, "
        "ffi::Result<ffi::AnyBuffer>, ffi::Result<ffi::AnyBuffer>, "
        "int64_t, int64_t, int64_t, int64_t, int64_t, bool) "
        "{ return ffi::Error::Success(); }\n"
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W28fLuDon, lu_don, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()"
        ".Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("nrhs")'
        '.Attr<int64_t>("mb_a").Attr<int64_t>("nb_a")'
        '.Attr<int64_t>("mb_b").Attr<int64_t>("nb_b").Attr<int64_t>("ctx_key"));\n'
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W28fLuRm, lu_rm, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()"
        ".Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("nrhs")'
        '.Attr<int64_t>("mb_a").Attr<int64_t>("nb_a")'
        '.Attr<int64_t>("mb_b").Attr<int64_t>("nb_b").Attr<int64_t>("ctx_key"));\n'
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W28fEighDon, eigh_don, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        ".Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("mb").Attr<int64_t>("nb")'
        '.Attr<int64_t>("ctx_key").Attr<bool>("compute_evecs").Attr<bool>("transpose_q"));\n'
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W28fEighNoDon, eigh_nodon, ffi::Ffi::Bind()"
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
    from distrib_la import _cusolvermp as mp, loader

    for tgt, sym in [
        (mp._SOLVE_LU_RM_DONATED_TARGET, "W28fLuDon"),
        (mp._SOLVE_LU_RM_TARGET, "W28fLuRm"),
        (mp._BATCHED_EIGH_DONATED_TARGET, "W28fEighDon"),
        (mp._BATCHED_EIGH_TARGET, "W28fEighNoDon"),
    ]:
        try:
            jax.ffi.register_ffi_target(tgt, jax.ffi.pycapsule(getattr(lib, sym)), platform="cpu")
        except Exception as exc:  # noqa: BLE001
            if "already registered" not in str(exc).lower():
                raise

    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    monkeypatch.setattr(
        loader, "has_target",
        lambda t, _p: t in (
            mp._SOLVE_LU_RM_TARGET,
            mp._SOLVE_LU_RM_DONATED_TARGET,
            mp._BATCHED_EIGH_TARGET,
            mp._BATCHED_EIGH_DONATED_TARGET,
        ),
    )
    monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
    monkeypatch.setattr(mp, "context_key", lambda _m, col_major=False: 2803)
    monkeypatch.setattr(mp, "_validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))

    saved = dict(mp._JIT_CACHE)
    try:
        mp._JIT_CACHE.clear()
        # 1. solve_lu unpadded (N = 256 on 2x2, local = 128, M = 128*128*16 = 262,144 B)
        n, p = 256, 2
        M = (n // p) * (n // p) * 16
        A_keep = jax.device_put(np.zeros((1, n, n), np.complex128), face)
        B_keep = jax.device_put(np.zeros((1, n, n), np.complex128), face)
        X_keep = mp.batched_distributed_solve_lu(A_keep, B_keep, mesh=mesh, donate=False)
        assert not A_keep.is_deleted() and not B_keep.is_deleted() and X_keep.shape == (1, n, n)

        A_don = jax.device_put(np.zeros((1, n, n), np.complex128), face)
        B_don = jax.device_put(np.zeros((1, n, n), np.complex128), face)
        X_don = mp.batched_distributed_solve_lu(A_don, B_don, mesh=mesh, donate=True)
        assert A_don.is_deleted() and B_don.is_deleted() and X_don.shape == (1, n, n)

        # Inspect compiled LU donated executable: ZERO copies, ZERO temp, 2*M full alias!
        lu_don_key = next(
            k for k in mp._JIT_CACHE if k[0] == "solve_lu" and "donate" in k
        )
        c_lu = mp._JIT_CACHE[lu_don_key].lower(A_keep, B_keep).compile()
        ma_lu = c_lu.memory_analysis()
        assert c_lu.as_text().count("copy(") == 0, c_lu.as_text()
        assert ma_lu.temp_size_in_bytes <= 64  # tuple-pointer metadata only; zero matrix temp
        assert ma_lu.alias_size_in_bytes == 2 * M

        # 1b. solve_lu padded (N = 260 on 2x2, local = 130, relabeled/padded -> staged pad deletes A & B)
        n_p = 520  # local=260 > _BLOCK_MAX=256; force one_tile=False so lu_layout pads 260 -> 264
        A_pad_don = jax.device_put(np.zeros((1, n_p, n_p), np.complex128), face)
        B_pad_don = jax.device_put(np.zeros((1, n_p, n_p), np.complex128), face)
        X_pad_don = mp.batched_distributed_solve_lu(
            A_pad_don, B_pad_don, mesh=mesh, one_tile=False, donate=True
        )
        assert A_pad_don.is_deleted() and B_pad_don.is_deleted() and X_pad_don.shape == (1, n_p, n_p)

        # 2. eigh block-cyclic (N = 256, mb = 64 -> C = 2) donated vs non-donated
        A_e_keep = jax.device_put(np.zeros((1, n, n), np.complex128), face)
        W_k, Q_k = mp.batched_distributed_eigh(
            A_e_keep, mesh=mesh, block=64, side=n, _columns=True, donate=False
        )
        assert not A_e_keep.is_deleted() and W_k.shape == (1, n) and Q_k.shape == (1, n, n)

        A_e_don = jax.device_put(np.zeros((1, n, n), np.complex128), face)
        W_d, Q_d = mp.batched_distributed_eigh(
            A_e_don, mesh=mesh, block=64, side=n, _columns=True, donate=True
        )
        assert A_e_don.is_deleted() and W_d.shape == (1, n) and Q_d.shape == (1, n, n)

        # The solve is a program of its own: the operand's tile goes in and out, the raw vectors
        # are its only other tile, and it reserves no temporary beside the solver's workspace.
        eigh_don_key = next(k for k in mp._JIT_CACHE if k[0] == "donated_eigh")
        _pad, solve, _order, _unpad = mp._JIT_CACHE[eigh_don_key]
        ma_eigh = solve.lower(A_e_keep).compile().memory_analysis()
        assert ma_eigh.alias_size_in_bytes == M
        assert ma_eigh.output_size_in_bytes < 2.01 * M
        assert ma_eigh.temp_size_in_bytes < 0.01 * M
    finally:
        mp._JIT_CACHE.clear()
        mp._JIT_CACHE.update(saved)


def test_cpp_sources_have_w28f_donation_and_nvrtc_cold_start_fixes():
    """Verify C++ FFI sources carry W28F symbols, CUTLASS disable, and rtc lock-wait tracking."""
    kouter = (_REPO / "src/ffi/cpp/cufft/kconv_outer_cuda_ffi.cc").read_text(encoding="utf-8")
    assert kouter.count('"-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY"') == 2

    rtc_h = (_REPO / "src/ffi/cpp/common/rtc_build.h").read_text(encoding="utf-8")
    rtc_cc = (_REPO / "src/ffi/cpp/common/rtc_build.cc").read_text(encoding="utf-8")
    assert "double lock_wait_ms = 0.0;" in rtc_h
    assert "double disk_load_ms = 0.0;" in rtc_h
    assert "out->lock_wait_ms = lock_wait_ms;" in rtc_cc
    assert "out->disk_load_ms = disk_load_ms;" in rtc_cc
    assert "peer .lock wait" in rtc_cc

    lu_cc = (_REPO / "src/ffi/cpp/cusolvermp/batched_solve_lu_ffi.cc").read_text(encoding="utf-8")
    eigh_cc = (_REPO / "src/ffi/cpp/cusolvermp/eigh_ffi.cc").read_text(encoding="utf-8")
    tr_cu = (_REPO / "src/ffi/cpp/cusolvermp/transpose_inplace.cu").read_text(encoding="utf-8")
    cmake = (_REPO / "src/ffi/cpp/CMakeLists.txt").read_text(encoding="utf-8")
    assert "CusolverMpBatchedSolveLuRowMajorDonatedFfi" in lu_cc
    assert "CusolverMpBatchedEighDonatedFfi" in eigh_cc
    assert "transpose_inplace_square_kernel" in tr_cu
    assert "cusolvermp/transpose_inplace.cu" in cmake
