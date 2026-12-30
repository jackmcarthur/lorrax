"""Wave 30 Builder W30-B unit tests: Python FFI glue, lxkit loader thread-safety,
and distrib_la Python glue fixes (Fleets #10B & #10F).
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import importlib
import json
import logging
import math
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < int(np.prod(shape)):
        pytest.skip(f"requires >= {int(np.prod(shape))} XLA devices, got {devs.size}")
    return Mesh(devs[: int(np.prod(shape))].reshape(shape), ("x", "y"))


def _make_unfold_tables(nk: int, mu: int, ns: int, mesh_shape=(2, 2), *,
                        n_parent: int = 1, conj_trs: int = 0, spin_r=None):
    from symmetry_maps import UnfoldLoadTables
    n_end = mu * ns
    return UnfoldLoadTables(
        row=np.zeros((nk,), dtype=np.int32),
        trs=np.zeros((nk,), dtype=np.int32),
        lsrc=np.broadcast_to(np.arange(n_end, dtype=np.int32), (nk, n_end)).copy(),
        rsrc=np.broadcast_to(np.arange(n_end, dtype=np.int32), (nk, n_end)).copy(),
        mph=np.ones((nk, n_end), dtype=np.complex128),
        nph=np.ones((nk, n_end), dtype=np.complex128),
        spin=np.broadcast_to(np.eye(ns, dtype=np.complex128), (nk, ns, ns)).copy(),
        n_parent=n_parent,
        mesh_shape=tuple(mesh_shape),
        conj_trs=conj_trs,
        spin_r=spin_r,
    )


@pytest.fixture(scope="module")
def cpu_distrib_la_stubs(tmp_path_factory):
    """Compile minimal CPU XLA FFI stubs once per module for real XLA donation & aliasing."""
    tmp_path = tmp_path_factory.mktemp("w30b_ffi_stubs")
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available for CPU XLA FFI stub")

    inc = jax.ffi.include_dir()
    src = tmp_path / "w30b_ffi_stubs.cc"
    so = tmp_path / "w30b_ffi_stubs.so"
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
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W30bLuDon, lu_don, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()"
        ".Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("nrhs")'
        '.Attr<int64_t>("mb_a").Attr<int64_t>("nb_a")'
        '.Attr<int64_t>("mb_b").Attr<int64_t>("nb_b").Attr<int64_t>("ctx_key"));\n'
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W30bLuRm, lu_rm, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()"
        ".Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("nrhs")'
        '.Attr<int64_t>("mb_a").Attr<int64_t>("nb_a")'
        '.Attr<int64_t>("mb_b").Attr<int64_t>("nb_b").Attr<int64_t>("ctx_key"));\n'
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W30bScalapackLu, scalapack_lu_fn, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()"
        ".Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("nrhs")'
        '.Attr<int64_t>("g").Attr<int64_t>("nb_b").Attr<int64_t>("ctx_key"));\n'
        "XLA_FFI_DEFINE_HANDLER_SYMBOL(W30bEighDon, eigh_don, ffi::Ffi::Bind()"
        ".Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        ".Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()"
        '.Attr<int64_t>("nq").Attr<int64_t>("n").Attr<int64_t>("mb").Attr<int64_t>("nb")'
        '.Attr<int64_t>("ctx_key").Attr<bool>("compute_evecs").Attr<bool>("transpose_q"));\n',
        encoding="utf-8",
    )
    subprocess.run(
        [gxx, "-O2", "-shared", "-fPIC", "-std=c++17", f"-I{inc}", str(src), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    targets = {
        "w30b_lu_don": "W30bLuDon",
        "w30b_lu_rm": "W30bLuRm",
        "w30b_scalapack_lu": "W30bScalapackLu",
        "w30b_eigh_don": "W30bEighDon",
    }
    for tgt, sym in targets.items():
        try:
            jax.ffi.register_ffi_target(tgt, jax.ffi.pycapsule(getattr(lib, sym)), platform="cpu")
        except Exception as exc:  # noqa: BLE001
            if "already registered" not in str(exc).lower():
                raise
    return lib, targets


# ===========================================================================
# 1. src/ffi/io.py (P0-3, P1-7)
# ===========================================================================


def test_io_phdf5_read_calls_declare_has_side_effect_true(monkeypatch):
    """P0-3: all three PHDF5 read FFI calls must pass has_side_effect=True to XLA."""
    from ffi import io as fio

    seen: list[tuple[str, dict]] = []
    orig_ffi_call = jax.ffi.ffi_call

    def spy_ffi_call(target_name, result_shape_dtypes, **kwargs):
        seen.append((target_name, dict(kwargs)))
        return orig_ffi_call(target_name, result_shape_dtypes, **kwargs)

    monkeypatch.setattr(jax.ffi, "ffi_call", spy_ffi_call)

    a = jnp.zeros((4, 4), dtype=jnp.complex128)
    b = jnp.zeros((4, 4), dtype=jnp.complex128)

    hlo_read = jax.jit(
        lambda x: fio.ffi_read_call(x, mesh_shape=(2, 2), axis_count_per_dim=(1, 1), axis_flat=(0, 1))
    ).lower(a).as_text()
    hlo_multi = jax.jit(
        lambda x, y: fio.ffi_read_multi_call([x, y], mesh_shape=(2, 2), axis_count_per_dim=(1, 1), axis_flat=(0, 1))
    ).lower(a, b).as_text()
    hlo_union = jax.jit(
        lambda x: fio.ffi_read_kchunk_union_call(
            x, mesh_shape=(2, 2), axis_count_per_dim=(1, 1), axis_flat=(0, 1),
            n_kchunk=2, kchunk_axis=0)
    ).lower(a).as_text()

    by_target = {tgt: kw for tgt, kw in seen}
    for tgt, expected_alias in (
        (fio._TARGET_READ, {0: 0}),
        (fio._TARGET_READ_MULTI, {0: 0, 1: 1}),
        (fio._TARGET_READ_KCHUNK_UNION, {0: 0}),
    ):
        assert tgt in by_target
        assert by_target[tgt].get("has_side_effect") is True
        assert by_target[tgt].get("input_output_aliases") == expected_alias

    # Verify lowered StableHLO actually carries has_side_effect = true for all three.
    for hlo in (hlo_read, hlo_multi, hlo_union):
        assert "has_side_effect = true" in hlo


def test_io_open_dataset_memo_thread_safety_and_forget(monkeypatch):
    """P1-7: _open_dataset_memo and _forget_datasets_for_ctx are lock-protected."""
    from ffi import io as fio

    assert isinstance(fio._LOCK, type(threading.RLock()))
    mesh = _mesh4((2, 2))
    calls = []
    call_lock = threading.Lock()
    barrier = threading.Barrier(8)

    def slow_open(fh, ds_name, m):
        with call_lock:
            calls.append((fh, ds_name))
        time.sleep(0.02)
        return int(fh) * 100 + len(ds_name)

    monkeypatch.setattr(fio, "_register_and_open_dataset", slow_open)
    monkeypatch.setattr(fio, "_DS_ID_MEMO", {})

    def worker(fh, ds):
        barrier.wait(timeout=5.0)
        return fio._open_dataset_memo(fh, ds, mesh)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(worker, 77, "wfn") for _ in range(8)]
        results = [f.result(timeout=5.0) for f in futs]

    assert results == [7703] * 8
    assert len(calls) == 1

    # Add a second handle, then forget only handle 77.
    other = fio._open_dataset_memo(88, "wfn", mesh)
    assert other == 8803
    fio._forget_datasets_for_ctx(77)
    assert (77, "wfn", mesh) not in fio._DS_ID_MEMO
    assert (88, "wfn", mesh) in fio._DS_ID_MEMO


def test_io_close_file_raw_handle_platform_tracking(monkeypatch):
    """P1-7: close_file(raw_handle) tracks platform cleanly when not in _FILE_CTXS."""
    from ffi import io as fio
    from ffi.common import ffi_loader

    closed: list[tuple[int, str | None, bool]] = []

    def fake_close(ctx, *, platform=None, timing=False):
        closed.append((int(ctx), platform, bool(timing)))
        return {"ok": True} if timing else None

    monkeypatch.setattr(fio, "_FILE_CTXS", {})
    monkeypatch.setattr(fio, "_HANDLE_PLATFORMS", {})
    monkeypatch.setattr(fio, "_DS_ID_MEMO", {})
    monkeypatch.setattr(ffi_loader, "_PHDF5_HANDLE_PLATFORMS", {})
    monkeypatch.setattr(ffi_loader, "phdf5_close", fake_close)
    monkeypatch.setattr(ffi_loader, "loaded_platforms_in_order", lambda: ["CUDA", "cpu"])

    # Case 1: tracked in _HANDLE_PLATFORMS even though absent from _FILE_CTXS.
    fio._HANDLE_PLATFORMS[101] = "CUDA"
    assert fio.platform_for_handle(101) == "CUDA"
    fio.close_file(101)
    assert closed[-1] == (101, "CUDA", False)
    assert 101 not in fio._HANDLE_PLATFORMS

    # Case 2: tracked only in ffi_loader._PHDF5_HANDLE_PLATFORMS (direct loader open).
    ffi_loader._PHDF5_HANDLE_PLATFORMS[202] = "ROCM"
    assert fio.platform_for_handle(202) == "ROCM"
    fio.close_file(202, timing=True)
    assert closed[-1] == (202, "ROCM", True)

    # Case 3: untracked raw handle when MULTIPLE platforms are loaded -> refuses clearly.
    with pytest.raises(RuntimeError, match="multiple FFI platforms"):
        fio.close_file(303)

    # Explicit platform override succeeds even with multiple platforms loaded.
    fio.close_file(303, platform="cpu")
    assert closed[-1] == (303, "cpu", False)

    # Case 4: untracked raw handle when a SINGLE platform is loaded -> routes to it.
    monkeypatch.setattr(ffi_loader, "loaded_platforms_in_order", lambda: ["cpu"])
    fio.close_file(404)
    assert closed[-1] == (404, "cpu", False)


# ===========================================================================
# 2. src/ffi/fft.py, src/ffi/common/ffi_loader.py, src/ffi/lg_project.py
# ===========================================================================


def test_fft_ensure_mathdx_probed_guard_and_submesh_safety(monkeypatch):
    """P0-5: _ensure_mathdx_probed never disarms early and never runs on sub-meshes."""
    from ffi import fft as F

    demote_calls = []

    def fake_demote(probe_fn, mesh, down_slot, label, peer_msg, banner):
        time.sleep(0.01)
        demote_calls.append((mesh.size, label))
        return False

    monkeypatch.setattr(F, "_demote_if_any_failed", fake_demote)
    monkeypatch.setattr(jax, "device_count", lambda: 4)
    monkeypatch.setattr(F, "kconv_backend", lambda m: "xla" if F._XLA_REFERENCE else getattr(m, "bk", "mathdx"))

    prev_def = F._MATHDX_PROBE_DEFERRED[0]
    try:
        F._MATHDX_PROBE_DEFERRED[0] = True

        # 1. mesh is None -> stays armed.
        F._ensure_mathdx_probed(None)
        assert F._MATHDX_PROBE_DEFERRED[0] is True
        assert demote_calls == []

        # 2. Non-mathdx mesh -> stays armed.
        F._ensure_mathdx_probed(SimpleNamespace(size=4, bk="xla"))
        F._ensure_mathdx_probed(SimpleNamespace(size=4, bk="kdft"))
        assert F._MATHDX_PROBE_DEFERRED[0] is True
        assert demote_calls == []

        # 3. Inside xla_reference() on full-world mesh -> stays armed.
        full_mesh = SimpleNamespace(size=4, bk="mathdx")
        with F.xla_reference():
            F._ensure_mathdx_probed(full_mesh)
        assert F._MATHDX_PROBE_DEFERRED[0] is True
        assert demote_calls == []

        # 4. Asymmetric sub-mesh (size=2 != device_count=4) -> stays armed (no collective hang!).
        F._ensure_mathdx_probed(SimpleNamespace(size=2, bk="mathdx"))
        assert F._MATHDX_PROBE_DEFERRED[0] is True
        assert demote_calls == []

        # 5. Full-world mathdx mesh under concurrent threads -> runs ONCE and disarms.
        barrier = threading.Barrier(6)

        def call_probe():
            barrier.wait(timeout=5.0)
            F._ensure_mathdx_probed(full_mesh)

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(call_probe) for _ in range(6)]
            for fut in futs:
                fut.result(timeout=5.0)

        assert F._MATHDX_PROBE_DEFERRED[0] is False
        assert demote_calls == [(4, "nvidia-mathdx")]
    finally:
        F._MATHDX_PROBE_DEFERRED[0] = prev_def


def test_fft_rocm_chi_unfold_native_f64_no_complex128_upcast(monkeypatch):
    """P1-4: ROCm _make_chi_unfold_impl uses native float64 acc/alpha and (1,) placeholder."""
    from ffi import fft as F

    mesh = _mesh4((2, 2))
    kg = (2, 2, 1)
    nk = 4
    mu, ns = 2, 1
    tables = _make_unfold_tables(nk, mu, ns, mesh_shape=(2, 2), n_parent=1)

    prebuild_calls = []
    ffi_records = []

    monkeypatch.setattr(F, "kconv_backend", lambda _m, _kg=None: "kdft")
    monkeypatch.setattr(F, "chi_q_store_ok", lambda *_a, **_k: False)
    monkeypatch.setattr(F, "rocm_kbox_target", lambda _m, _kg, factory, _ns: (
        F.KDFT_KCONV_CHI_VERTEX_TARGET if factory == "kconv_chi_vertex" else F.KDFT_KCONV_CHI_UNFOLD_TARGET
    ))
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: "/tmp/fake_cubin")
    monkeypatch.setattr(F, "kdft_kbox_chi_scratch_bytes", lambda *_a, **_k: 0)
    monkeypatch.setattr(F, "_kbox_prebuild", lambda m, mode, k, nl, nr, var, has_live: prebuild_calls.append(
        (mode, tuple(k), nl, nr, int(var), bool(has_live))
    ))

    def fake_ffi_call(target, out_struct, **kwargs):
        def _invoke(*args, **attrs):
            ffi_records.append((target, out_struct, dict(kwargs), args, dict(attrs)))
            return jnp.zeros(out_struct.shape, out_struct.dtype)
        return _invoke

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)

    face_g = NamedSharding(mesh, P(None, "x", None, "y", None))
    face_acc = NamedSharding(mesh, P(None, None, "x", "y"))
    gv = jax.device_put(np.ones((1, mu, ns, mu, ns), dtype=np.complex128), face_g)
    gc = jax.device_put(np.ones((1, mu, ns, mu, ns), dtype=np.complex128), face_g)

    # Case A: acc=None, float64 alpha, complete=True -> native f64, (1,) placeholder, variant = 1 | 8 = 9.
    fn_b = F.make_kconv_chi_unfold(mesh, kg, tables, n_out=2, complete=True)
    alpha_f64 = jnp.asarray([1.0, 2.0], dtype=jnp.float64)
    out_a = fn_b(None, gv, gc, alpha_f64)
    assert out_a.dtype == jnp.float64
    assert prebuild_calls[-1] == (11, kg, 1, 1, 9, False)
    tgt, out_s, kw, args, _attrs = ffi_records[-1]
    assert tgt == F.KDFT_KCONV_CHI_UNFOLD_TARGET
    assert out_s.dtype == jnp.float64
    assert "input_output_aliases" not in kw
    alpha_arg, acc_arg = args[11], args[12]
    assert alpha_arg.dtype == jnp.float64
    assert acc_arg.dtype == jnp.float64 and acc_arg.shape == (1,)

    # Case B: float64 acc + float64 alpha, complete=True -> variant = 1 | 8 = 9, alias {12: 0}.
    acc_f64 = jax.device_put(np.zeros((2, nk, mu, mu), dtype=np.float64), face_acc)
    out_b = fn_b(acc_f64, gv, gc, alpha_f64)
    assert out_b.dtype == jnp.float64
    assert prebuild_calls[-1] == (11, kg, 1, 1, 9, False)
    _, out_s, kw, args, _ = ffi_records[-1]
    assert out_s.dtype == jnp.float64
    assert kw.get("input_output_aliases") == {12: 0}
    assert args[11].dtype == jnp.float64 and args[12].dtype == jnp.float64

    # Case C: acc=None, complex128 alpha, complete=False -> variant = 0 (bit 3 clear), (1,) c128.
    fn_a = F.make_kconv_chi_unfold(mesh, kg, tables, n_out=2, complete=False)
    alpha_c128 = jnp.asarray([1.0 + 0.5j, 2.0], dtype=jnp.complex128)
    out_c0 = fn_a(None, gv, gc, alpha_c128)
    assert out_c0.dtype == jnp.complex128
    assert prebuild_calls[-1] == (11, kg, 1, 1, 0, False)
    _, out_s, _, args, _ = ffi_records[-1]
    assert out_s.dtype == jnp.complex128
    assert args[12].dtype == jnp.complex128 and args[12].shape == (1,)

    # Case D: acc=None, complex128 alpha, complete=True -> variant = 1 (bit 3 clear), (1,) c128.
    out_c1 = fn_b(None, gv, gc, alpha_c128)
    assert out_c1.dtype == jnp.complex128
    assert prebuild_calls[-1] == (11, kg, 1, 1, 1, False)
    _, out_s, _, args, _ = ffi_records[-1]
    assert out_s.dtype == jnp.complex128
    assert args[12].dtype == jnp.complex128 and args[12].shape == (1,)

    # Case E: vertex mode -> variant = 2, alias {13: 0}.
    id_vtx = ((np.array([0], dtype=np.int32), np.array([1.0 + 0j], dtype=np.complex128)),)
    fn_v = F.make_kconv_chi_vertex(
        mesh, kg, tables, left_vertices=id_vtx, right_vertices=id_vtx,
    )
    acc_v = jax.device_put(np.zeros((1, nk, mu, mu), dtype=np.complex128), face_acc)
    out_v = fn_v(acc_v, gv, gc)
    assert out_v.dtype == jnp.complex128
    assert prebuild_calls[-1] == (11, kg, 1, 1, 2, False)
    _, _, kw, _, _ = ffi_records[-1]
    assert kw.get("input_output_aliases") == {13: 0}


def test_fft_smem_and_lds_slack_guards(monkeypatch):
    """P1-5: klead_outer_decode_refusal uses +128 B block state; kdft_plane_fft uses +32 B LDS."""
    from ffi import fft as F
    from ffi.common import ffi_loader

    mesh = _mesh4((2, 2))
    kg = (2, 2, 2)
    monkeypatch.setattr(F, "klead_outer_refusal", lambda *_a, **_k: None)
    monkeypatch.setattr(F, "kconv_backend", lambda *_a, **_k: "mathdx")
    monkeypatch.setattr(ffi_loader, "probe_target", lambda *_a, **_k: (True, "available"))

    need = 2 * 64 * 16 * ((kg[0] * kg[1] * kg[2]) | 1)
    assert F.klead_outer_decode_refusal(mesh, kg, 4, optin=need + 16) is not None
    assert F.klead_outer_decode_refusal(mesh, kg, 4, optin=need + 127) is not None
    assert "+ 128 B" in F.klead_outer_decode_refusal(mesh, kg, 4, optin=need + 127)
    assert F.klead_outer_decode_refusal(mesh, kg, 4, optin=need + 128) is None
    kg_smem = (3, 3, 2)
    need_smem = 2 * 64 * 16 * ((kg_smem[0] * kg_smem[1] * (kg_smem[2] | 1)) | 1)
    assert F.klead_outer_decode_refusal(mesh, kg_smem, 4, optin=need_smem + 127) is not None
    assert F.klead_outer_decode_refusal(mesh, kg_smem, 4, optin=need_smem + 128) is None

    # kdft_plane_fft_pb / _kdft_plane_fft_lds +32 B LDS slack boundary.
    nb, nc, rows = 8, 8, 6
    base = 16 * nb * (nc | 1) * 1 + nb + 4 * max(1, rows) + 8 * 1
    assert F._kdft_plane_fft_lds(nb, nc, rows, 1) == base + 32
    assert F.kdft_plane_fft_pb(nb, nc, rows, lds=base + 16) == 0
    assert F.kdft_plane_fft_pb(nb, nc, rows, lds=base + 31) == 0
    assert F.kdft_plane_fft_refusal(nb, nc, rows, lds=base + 31) != ""
    assert F.kdft_plane_fft_pb(nb, nc, rows, lds=base + 32) == 1
    assert F.kdft_plane_fft_refusal(nb, nc, rows, lds=base + 32) == ""


def test_ffi_loader_thread_safety_accelerator_guard_and_single_argtypes(monkeypatch, caplog):
    """P1-7: RLock around get_lib/_register_ffi_targets, narrowed accelerator guard,
    centralized _set_argtypes, and zero runtime argtypes/restype mutations in fft.py."""
    from ffi.common import ffi_loader

    assert isinstance(ffi_loader._LOCK, type(threading.RLock()))

    # 1. Multi-threaded get_lib("cpu") loads, binds, and registers EXACTLY ONCE.
    open_count = 0
    bind_count = 0
    reg_count = 0
    fake_lib = SimpleNamespace(tag="fake_cpu_lib")

    def fake_open(*_a, **_k):
        nonlocal open_count
        time.sleep(0.02)
        open_count += 1
        return fake_lib, "/tmp/fake_cpu.so"

    def fake_set_argtypes(lib, plat):
        nonlocal bind_count
        bind_count += 1

    def fake_register(lib, plat):
        nonlocal reg_count
        reg_count += 1

    monkeypatch.setattr(ffi_loader, "_LIBS", {})
    monkeypatch.setattr(ffi_loader, "_LIB_PATHS", {})
    monkeypatch.setattr(ffi_loader, "_ACCELERATOR_FIRST_TRIED", set())
    monkeypatch.setattr(ffi_loader, "_open_accelerator_before_host", lambda: None)
    monkeypatch.setattr(ffi_loader, "_locate_so", lambda _p: "/tmp/fake_cpu.so")
    monkeypatch.setattr(ffi_loader._native, "open_and_attest", fake_open)
    monkeypatch.setattr(ffi_loader, "_set_argtypes", fake_set_argtypes)
    monkeypatch.setattr(ffi_loader, "_register_ffi_targets", fake_register)

    barrier = threading.Barrier(10)

    def load_worker():
        barrier.wait(timeout=5.0)
        return ffi_loader.get_lib("cpu")

    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(load_worker) for _ in range(10)]
        got = [f.result(timeout=5.0) for f in futs]

    assert all(x is fake_lib for x in got)
    assert open_count == 1 and bind_count == 1 and reg_count == 1

    # 2. _open_accelerator_before_host: suppresses FfiLibraryNotBuilt silently,
    #    logs + warns on FfiAbiMismatch / FfiLibraryUnusable, propagates unexpected errors.
    monkeypatch.undo()
    monkeypatch.setattr(ffi_loader, "_LIBS", {})
    monkeypatch.setattr(ffi_loader, "_ACCELERATOR_FIRST_TRIED", set())
    monkeypatch.setattr(ffi_loader, "accelerator_leg_to_open_first", lambda *_a: "CUDA")

    # 2a. Missing library -> silent return.
    monkeypatch.setattr(ffi_loader, "get_lib", lambda _k: (_ for _ in ()).throw(
        ffi_loader.FfiLibraryNotBuilt("not built")))
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        ffi_loader._open_accelerator_before_host()
    assert wrec == []

    # 2b. ABI mismatch -> logs warning AND emits RuntimeWarning.
    monkeypatch.setattr(ffi_loader, "get_lib", lambda _k: (_ for _ in ()).throw(
        ffi_loader.FfiAbiMismatch("abi 14 != 15")))
    with caplog.at_level(logging.WARNING, logger=ffi_loader._LOG.name):
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            ffi_loader._open_accelerator_before_host()
    assert any("FfiAbiMismatch" in str(w.message) for w in wrec)
    assert any("FfiAbiMismatch" in r.message for r in caplog.records)

    # 2c. Library unusable -> logs warning AND emits RuntimeWarning.
    caplog.clear()
    monkeypatch.setattr(ffi_loader, "get_lib", lambda _k: (_ for _ in ()).throw(
        ffi_loader.FfiLibraryUnusable("closure broken")))
    with caplog.at_level(logging.WARNING, logger=ffi_loader._LOG.name):
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            ffi_loader._open_accelerator_before_host()
    assert any("FfiLibraryUnusable" in str(w.message) for w in wrec)
    assert any("FfiLibraryUnusable" in r.message for r in caplog.records)

    # 2d. Unexpected error -> NOT swallowed!
    monkeypatch.setattr(ffi_loader, "get_lib", lambda _k: (_ for _ in ()).throw(
        RuntimeError("unexpected internal bug")))
    with pytest.raises(RuntimeError, match="unexpected internal bug"):
        ffi_loader._open_accelerator_before_host()

    # 3. _set_argtypes & _bind_c_abi declare all shared/CUDA/ROCm entry points ONCE.
    cuda_syms = (
        *ffi_loader._CUDA_C_SIGS.keys(),
        *ffi_loader._CUDA_OPTIONAL_C_SIGS.keys(),
        *ffi_loader._PHDF5_C_SIGS.keys(),
    )
    fake_cuda = SimpleNamespace(**{s: SimpleNamespace(argtypes=None, restype=None) for s in cuda_syms})
    ffi_loader._set_argtypes(fake_cuda, "CUDA")
    for s, expected_ret in (
        ("nvrtcVersion", ctypes.c_int),
        ("lrx_kconv_probe_toolchain", ctypes.c_int),
        ("lrx_kconv_prewarm_grid", None),
        ("lrx_kconv_prewarm_run", None),
        ("lrx_kconv_prewarm_plane", None),
        ("lrx_kconv_prewarm_drain", None),
        ("lrx_fourier_plan_prewarm_pair", None),
        ("lrx_fourier_plan_prewarm_pair_ex", None),
        ("lrx_active_gemm_prebuild", ctypes.c_int),
        ("lrx_lg_project_prebuild", ctypes.c_int),
        ("lrx_active_subspace_prebuild", ctypes.c_int),
    ):
        assert getattr(fake_cuda, s).argtypes is not None
        assert getattr(fake_cuda, s).restype == expected_ret

    rocm_syms = (
        *ffi_loader._ROCM_OPTIONAL_C_SIGS.keys(),
        *ffi_loader._PHDF5_C_SIGS.keys(),
    )
    fake_rocm = SimpleNamespace(**{s: SimpleNamespace(argtypes=None, restype=None) for s in rocm_syms})
    ffi_loader._set_argtypes(fake_rocm, "ROCM")
    assert fake_rocm.lrx_kbox_rspace_prebuild.restype == ctypes.c_int
    assert fake_rocm.lrx_active_gemm_prebuild.restype == ctypes.c_int
    assert fake_rocm.lrx_lg_project_prebuild.restype == ctypes.c_int
    assert fake_rocm.lrx_active_subspace_prebuild.restype == ctypes.c_int
    assert fake_rocm.lrx_kminor_workspace_bytes.restype == ctypes.c_int64
    assert fake_rocm.lrx_fourier_plan_workspace_bytes.restype == ctypes.c_int
    assert fake_rocm.hiprtcVersion.restype == ctypes.c_int

    # Direct _bind_c_abi binds suffixed *_rocm exports and sets their argtypes/restype.
    fake_rocm2 = SimpleNamespace(**{
        s + "_rocm": SimpleNamespace(argtypes=None, restype=None)
        for s in ffi_loader._SHARED_EXTRA_C_SIGS
    })
    ffi_loader._bind_c_abi(fake_rocm2, "ROCM")
    assert fake_rocm2.lrx_kminor_workspace_bytes.restype == ctypes.c_int64
    assert fake_rocm2.lrx_fourier_plan_workspace_bytes.restype == ctypes.c_int
    assert fake_rocm2.lrx_kbox_rspace_prebuild.restype == ctypes.c_int
    for pre_sym in ("lrx_active_gemm_prebuild", "lrx_lg_project_prebuild", "lrx_active_subspace_prebuild"):
        fn = getattr(fake_rocm2, pre_sym)
        assert fn.argtypes == [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        assert fn.restype == ctypes.c_int

    # 4. AST check: ZERO runtime .argtypes or .restype mutations remain in src/ffi/fft.py!
    fft_src = (_REPO_ROOT / "src" / "ffi" / "fft.py").read_text(encoding="utf-8")
    tree = ast.parse(fft_src)
    mutations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            if node.attr in ("argtypes", "restype"):
                mutations.append((node.lineno, node.attr))
    assert mutations == [], f"Unexpected runtime ctypes mutations in src/ffi/fft.py: {mutations}"


def test_fft_kconv_targets_and_dead_ksum_removal():
    """P1-8 & P2: XBLOCK and CHI_VERTEX are in KCONV_TARGETS; dead KSUM removed from fft.py."""
    from ffi import fft as F
    from ffi.common import ffi_loader

    assert F.KCONV_KLEAD_UNFOLD_XBLOCK_TARGET == "lorrax_mathdx_kconv_klead_unfold_xblock"
    assert F.KCONV_KLEAD_UNFOLD_XBLOCK_TARGET in F.KCONV_TARGETS
    assert F.KCONV_CHI_VERTEX_TARGET in F.KCONV_TARGETS
    assert not hasattr(F, "KCONV_KLEAD_OUTER_KSUM_TARGET")
    # ABI-15 symbol registration remains intact in ffi_loader.
    assert "lorrax_mathdx_kconv_klead_outer_ksum" in ffi_loader._CUDA_TARGET_SYMBOLS


def test_fft_and_lg_project_p2_spin_r_guard_thread_local_and_pkg_version_key(monkeypatch):
    """P2: spin_r=None guards in CUDA lorentz/kfft unfold, thread-local toggles,
    and tuple(sys.path) cache key in _pkg_version_cached."""
    import ffi as ffi_pkg
    from ffi import fft as F
    from ffi import lg_project as LGP

    # 1. spin_r=None guard in CUDA make_kconv_lorentz_unfold and make_kfft_klead_unfold.
    mesh = _mesh4((2, 2))
    kg = (2, 2, 1)
    nk, mu, ns = 4, 2, 1
    t_g = _make_unfold_tables(nk, mu, ns, mesh_shape=(2, 2), n_parent=1, spin_r=None)
    t_w = _make_unfold_tables(nk, mu, ns, mesh_shape=(2, 2), n_parent=1, spin_r=None)

    captured_calls = []

    def fake_ffi_call(target, out_struct, **_kw):
        def _invoke(*args, **_attrs):
            captured_calls.append((target, args))
            return jnp.zeros(out_struct.shape, out_struct.dtype)
        return _invoke

    monkeypatch.setattr(F, "kconv_backend", lambda _m, _kg=None: "mathdx")
    monkeypatch.setattr(F, "_require_target", lambda *_a, **_k: None)
    monkeypatch.setattr(F, "_mathdx_common", lambda: {"mathdx_include": "/tmp", "cubin_dir": "/tmp"})
    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)

    face_5d = NamedSharding(mesh, P(None, "x", None, "y", None))
    face_3d = NamedSharding(mesh, P(None, "x", "y"))
    g = jax.device_put(np.ones((1, mu, ns, mu, ns), dtype=np.complex128), face_5d)
    w5 = jax.device_put(np.ones((1, mu, 1, mu, 1), dtype=np.complex128), face_5d)
    eye1 = ((np.array([0], dtype=np.int32), np.array([1.0 + 0j], dtype=np.complex128)),)

    fn_lorentz = F.make_kconv_lorentz_unfold(
        mesh, kg, t_g, w_tables=t_w, store_rows=np.arange(nk, dtype=np.int32),
        left_vertices=eye1, right_vertices=eye1,
    )
    fn_lorentz(g, None, w5, None)
    tgt_l, args_l = captured_calls[-1]
    assert tgt_l == F.KCONV_KLEAD_LORENTZ_TARGET
    # Operands 18 and 19 are (tw.spin, tw.spin_r); spin_r must not be None!
    assert args_l[19] is not None and args_l[19].shape == args_l[18].shape

    fn_kfft = F.make_kfft_klead_unfold(mesh, kg, t_w)
    w3 = jax.device_put(np.ones((1, mu, mu), dtype=np.complex128), face_3d)
    fn_kfft(w3)
    tgt_f, args_f = captured_calls[-1]
    assert tgt_f == F.KFFT_KLEAD_UNFOLD_TARGET
    # Operands 8 and 9 are (t.spin, t.spin_r); spin_r must not be None!
    assert args_f[9] is not None and args_f[9].shape == args_f[8].shape

    # 2. Thread-local isolation of _XLA_REFERENCE, _ROUTE_TRACE, and lg_project._XLA_REFERENCE.
    assert isinstance(F._XLA_REFERENCE, threading.local)
    assert isinstance(F._ROUTE_TRACE, threading.local)
    assert isinstance(LGP._XLA_REFERENCE, threading.local)

    enter_b = threading.Barrier(2)
    exit_b = threading.Barrier(2)
    observed = {}

    def thread_a():
        with F.xla_reference(), LGP.xla_reference():
            F._ROUTE_TRACE.append(["fake_target"])
            try:
                observed["a_dial"] = ffi_pkg.ffi_dial_key()
                observed["a_trace"] = bool(F._ROUTE_TRACE)
                enter_b.wait(timeout=5.0)
                exit_b.wait(timeout=5.0)
            finally:
                F._ROUTE_TRACE.pop()

    def thread_b():
        enter_b.wait(timeout=5.0)
        observed["b_dial"] = ffi_pkg.ffi_dial_key()
        observed["b_fft"] = bool(F._XLA_REFERENCE)
        observed["b_lgp"] = bool(LGP._XLA_REFERENCE)
        observed["b_trace"] = bool(F._ROUTE_TRACE)
        exit_b.wait(timeout=5.0)

    t1 = threading.Thread(target=thread_a)
    t2 = threading.Thread(target=thread_b)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    a_dial = dict(observed["a_dial"])
    b_dial = dict(observed["b_dial"])
    assert a_dial["kconv_context"][0] is True and a_dial["lg_project_ref"] is True
    assert observed["a_trace"] is True
    assert b_dial["kconv_context"][0] is False and b_dial["lg_project_ref"] is False
    assert observed["b_fft"] is False
    assert observed["b_lgp"] is False
    assert observed["b_trace"] is False
    assert bool(F._XLA_REFERENCE) is False and bool(LGP._XLA_REFERENCE) is False

    # Nested contexts restore cleanly even on exception.
    with pytest.raises(RuntimeError, match="inner"):
        with F.xla_reference(), LGP.xla_reference():
            with F.xla_reference(), LGP.xla_reference():
                assert bool(F._XLA_REFERENCE) and bool(LGP._XLA_REFERENCE)
                raise RuntimeError("inner")
    assert bool(F._XLA_REFERENCE) is False and bool(LGP._XLA_REFERENCE) is False

    # 3. _pkg_version_cached keys on tuple(sys.path), NOT hash(tuple(sys.path)).
    monkeypatch.setattr(F, "_PKG_VERSION_CACHE", {})
    ver = F._pkg_version_cached("numpy")
    assert ver is not None
    expected_key = ("numpy", tuple(sys.path))
    assert expected_key in F._PKG_VERSION_CACHE
    assert isinstance(next(iter(F._PKG_VERSION_CACHE.keys()))[1], tuple)


# ===========================================================================
# 3. services/lxkit/src/lxkit/native_provider.py
# ===========================================================================


def test_lxkit_native_provider_thread_safe_caches_and_open_and_attest(tmp_path, monkeypatch, capsys):
    """lxkit.native_provider protects _read_bundle and open_and_attest with _STATE_LOCK."""
    from lxkit import native_provider as npv

    assert isinstance(npv._STATE_LOCK, type(threading.RLock()))

    # Isolate global mutable caches for this test.
    for attr, val in (
        ("_SHA256_CACHE", {}),
        ("_BUNDLE_CACHE", {}),
        ("_ENFORCED", {}),
        ("_PLATFORM_LEG", {}),
        ("_DLOPEN_ORDER", []),
        ("_ANNOUNCED", set()),
        ("_PRIVATE_HANDLES", {}),
        ("_REVERIFIED", [False]),
    ):
        monkeypatch.setattr(npv, attr, val)

    # 1. Concurrent _read_bundle on a valid sealed bundle manifest -> parses ONCE under _STATE_LOCK.
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    host_so = bundle_dir / "liblorrax_ffi_host.so"
    cuda_so = bundle_dir / "liblorrax_ffi.so"
    host_so.write_bytes(b"host-leg-v1" * 128)
    cuda_so.write_bytes(b"cuda-leg-v1" * 128)
    host_sha = hashlib.sha256(host_so.read_bytes()).hexdigest()
    cuda_sha = hashlib.sha256(cuda_so.read_bytes()).hexdigest()
    doc = {
        "schema": npv._MANIFEST_SCHEMA,
        "ffi_abi": 15,
        "source": {"revision": "a" * 40, "dirty": False},
        "libraries": {
            "cpu": {"path": host_so.name, "sha256": host_sha, "bytes": host_so.stat().st_size},
            "CUDA": {"path": cuda_so.name, "sha256": cuda_sha, "bytes": cuda_so.stat().st_size},
        },
        "private_libraries": [],
        "closures": {
            "cpu": {"schema": npv.CLOSURE_SCHEMA, "platform": "cpu", "leg_sha256": host_sha, "libraries": []},
            "CUDA": {"schema": npv.CLOSURE_SCHEMA, "platform": "CUDA", "leg_sha256": cuda_sha, "libraries": []},
        },
    }
    doc["bundle_id"] = npv._canonical_manifest_id(doc)
    manifest = bundle_dir / "native_bundle.json"
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    # Exceed _stat_sig's mtime-granularity safety window (50 ms) so cache arming engages.
    time.sleep(0.065)

    parse_calls = 0
    orig_loads = json.loads

    def slow_loads(text):
        nonlocal parse_calls
        time.sleep(0.01)
        parse_calls += 1
        return orig_loads(text)

    monkeypatch.setattr(json, "loads", slow_loads)
    b1 = threading.Barrier(8)

    def read_worker():
        b1.wait(timeout=5.0)
        return npv._read_bundle(manifest, expected_abi=15, unusable_cls=npv.LibraryUnusable)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(read_worker) for _ in range(8)]
        bundles = [f.result(timeout=5.0) for f in futs]

    assert parse_calls == 1
    assert all(b is bundles[0] and b.bundle_id == doc["bundle_id"] for b in bundles)

    # 2. Concurrent open_and_attest runs cleanly without duplicate dlopen/state corruption.
    monkeypatch.setattr(json, "loads", orig_loads)
    leg = tmp_path / "liblorrax_ffi_single.so"
    dep = tmp_path / "libdep.so.1"
    leg.write_bytes(b"leg-w30b" * 256)
    dep.write_bytes(b"dep-w30b" * 256)
    npv.closure_record_path(leg).write_text(json.dumps({
        "schema": npv.CLOSURE_SCHEMA,
        "platform": "CUDA",
        "leg_sha256": hashlib.sha256(leg.read_bytes()).hexdigest(),
        "libraries": [{
            "soname": dep.name,
            "path": str(dep),
            "sha256": hashlib.sha256(dep.read_bytes()).hexdigest(),
            "bytes": dep.stat().st_size,
            "mtime_ns": 0,
            "role": "pinned",
            "family": "libdep",
        }],
    }), encoding="utf-8")
    time.sleep(0.065)

    cdll_paths = []
    fake_lib = SimpleNamespace(lorrax_ffi_abi_version=lambda: 15)

    def fake_cdll(path, mode=0):
        time.sleep(0.01)
        cdll_paths.append(pathlib.Path(path).name)
        return fake_lib

    monkeypatch.setattr(npv, "_prefer_process_hdf5", lambda **_k: False)
    monkeypatch.setattr(npv, "_mapped_sonames", lambda: {dep.resolve(): dep.name, leg.resolve(): leg.name})
    monkeypatch.setattr(npv, "_mapped_paths", lambda: {dep.resolve(), leg.resolve()})
    monkeypatch.setattr(npv, "_actual_symbol_origin", lambda _lib, _sym: leg.resolve())
    monkeypatch.setattr(npv.ctypes, "CDLL", fake_cdll)

    b2 = threading.Barrier(8)

    def open_worker():
        b2.wait(timeout=5.0)
        return npv.open_and_attest(
            leg, platform="CUDA", expected_abi=15,
            abi_symbols={"CUDA": "lorrax_ffi_abi_version"}, build_hint="test",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(open_worker) for _ in range(8)]
        results = [f.result(timeout=5.0) for f in futs]

    assert all(lib is fake_lib for lib, _origin in results)
    assert cdll_paths == [dep.name, leg.name]
    assert leg.resolve() in npv._ENFORCED and "CUDA" in npv._PLATFORM_LEG
    assert len(npv._DLOPEN_ORDER) == 1
    assert ("closure", str(leg.resolve())) in npv._ANNOUNCED
    err_out = capsys.readouterr().err
    assert err_out.count("closure CUDA enforced:") == 1


# ===========================================================================
# 4. services/distrib_la/src/distrib_la/ (P0-13, P2-3, P1-6, P1-5, P2-1)
# ===========================================================================


def test_distrib_la_solve_lu_aliased_a_is_b_donate_true(cpu_distrib_la_stubs, monkeypatch):
    """P0-13: batched_distributed_solve_lu and plan.batched with A is B and donate=True
    must never crash across cusolvermp (unpadded & staged_pad), scalapack, and Plan."""
    from distrib_la import _cusolvermp as mp, _scalapack as sp, loader
    plan_mod = importlib.import_module("distrib_la.plan")

    _lib, tgts = cpu_distrib_la_stubs
    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))

    monkeypatch.setattr(mp, "_SOLVE_LU_RM_DONATED_TARGET", "w30b_lu_don")
    monkeypatch.setattr(mp, "_SOLVE_LU_RM_TARGET", "w30b_lu_rm")
    monkeypatch.setattr(sp, "_SOLVE_LU_TARGET", "w30b_scalapack_lu")
    monkeypatch.setattr(loader, "has_target", lambda t, _p: t in set(tgts.keys()))
    monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
    monkeypatch.setattr(mp, "context_key", lambda _m, col_major=False: 3001)
    monkeypatch.setattr(mp, "_validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))
    monkeypatch.setattr(sp, "ensure_registered", lambda _m: None)
    monkeypatch.setattr(sp, "context_key", lambda _m: 3002)
    monkeypatch.setattr(sp, "validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))

    saved_mp = dict(mp._JIT_CACHE)
    saved_sp = dict(sp._JIT_CACHE)
    saved_scan = dict(plan_mod._SCAN_CACHE)
    try:
        mp._JIT_CACHE.clear()
        sp._JIT_CACHE.clear()
        plan_mod._SCAN_CACHE.clear()

        n = 16
        eye_np = np.broadcast_to(np.eye(n, dtype=np.complex128)[None], (1, n, n)).copy()

        # 1. cusolvermp unpadded (staged_pad=False), A is B, donate=True.
        A1 = jax.device_put(eye_np, face)
        X1 = mp.batched_distributed_solve_lu(A1, A1, mesh=mesh, donate=True)
        np.testing.assert_allclose(np.asarray(X1), eye_np, atol=1e-12)
        assert A1.is_deleted()

        # 2. cusolvermp padded (staged_pad=True), A is B, donate=True.
        #    Force lu_layout to pad side 16 -> 20 so staged_pad=True runs!
        monkeypatch.setattr(mp, "lu_layout", lambda _n, px, py, *a, **k: (20, 10, 10))
        monkeypatch.setattr(mp, "rhs_layout", lambda _nrhs, py, relabeled: (20, 10))
        A2 = jax.device_put(eye_np, face)
        X2 = mp.batched_distributed_solve_lu(A2, A2, mesh=mesh, donate=True)
        assert X2.shape == eye_np.shape
        np.testing.assert_allclose(np.asarray(X2), eye_np, atol=1e-12)
        assert A2.is_deleted()
        monkeypatch.undo()

        # Re-apply mocks for scalapack and Plan.
        monkeypatch.setattr(mp, "_SOLVE_LU_RM_DONATED_TARGET", "w30b_lu_don")
        monkeypatch.setattr(mp, "_SOLVE_LU_RM_TARGET", "w30b_lu_rm")
        monkeypatch.setattr(sp, "_SOLVE_LU_TARGET", "w30b_scalapack_lu")
        monkeypatch.setattr(loader, "has_target", lambda t, _p: t in set(tgts.keys()))
        monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
        monkeypatch.setattr(mp, "context_key", lambda _m, col_major=False: 3001)
        monkeypatch.setattr(mp, "_validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))
        monkeypatch.setattr(sp, "ensure_registered", lambda _m: None)
        monkeypatch.setattr(sp, "context_key", lambda _m: 3002)
        monkeypatch.setattr(sp, "validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))

        # 3. scalapack solve_lu, A is B, donate=True.
        A3 = jax.device_put(eye_np, face)
        X3 = sp.batched_distributed_solve_lu(A3, A3, mesh=mesh, donate=True)
        np.testing.assert_allclose(np.asarray(X3), eye_np, atol=1e-12)
        assert A3.is_deleted()

        # 4. Plan("solve_lu").batched(A, A, donate=True) on both cusolvermp and scalapack.
        for bk in ("cusolvermp", "scalapack"):
            lu_plan = plan_mod.Plan(
                op="solve_lu", requested=bk, backend=bk, mesh=mesh, n=n,
                in_sharding=NamedSharding(mesh, P("x", "y")),
                batch_in_sharding=face, requested_batched_route="auto",
            )
            Ap = jax.device_put(eye_np, face)
            Xp = lu_plan.batched(Ap, Ap, donate=True)
            np.testing.assert_allclose(np.asarray(Xp), eye_np, atol=1e-12)
            assert Ap.is_deleted()
    finally:
        mp._JIT_CACHE.clear()
        mp._JIT_CACHE.update(saved_mp)
        sp._JIT_CACHE.clear()
        sp._JIT_CACHE.update(saved_sp)
        plan_mod._SCAN_CACHE.clear()
        plan_mod._SCAN_CACHE.update(saved_scan)


def test_distrib_la_staged_pad_no_invalid_donation_and_exception_cleanup(cpu_distrib_la_stubs, monkeypatch):
    """P2-3: shape-changing pad/unpad JITs carry NO donate_argnums, and mid-pipeline
    exceptions delete intermediate buffers (operand/vectors and A_p/B_p/X/a_dead)."""
    from distrib_la import _cusolvermp as mp, loader

    _lib, tgts = cpu_distrib_la_stubs
    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))

    monkeypatch.setattr(mp, "_SOLVE_LU_RM_DONATED_TARGET", "w30b_lu_don")
    monkeypatch.setattr(mp, "_SOLVE_LU_RM_TARGET", "w30b_lu_rm")
    monkeypatch.setattr(mp, "_BATCHED_EIGH_DONATED_TARGET", "w30b_eigh_don")
    monkeypatch.setattr(mp, "_BATCHED_EIGH_TARGET", "w30b_eigh_don")
    monkeypatch.setattr(loader, "has_target", lambda t, _p: t in set(tgts.keys()))
    monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
    monkeypatch.setattr(mp, "context_key", lambda _m, col_major=False: 3003)
    monkeypatch.setattr(mp, "_validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))

    jit_calls: list[tuple[str, tuple]] = []
    orig_jit = jax.jit

    def spy_jit(fn, *args, **kwargs):
        jit_calls.append((getattr(fn, "__name__", ""), tuple(kwargs.get("donate_argnums", ()))))
        return orig_jit(fn, *args, **kwargs)

    monkeypatch.setattr(jax, "jit", spy_jit)

    saved_mp = dict(mp._JIT_CACHE)
    try:
        mp._JIT_CACHE.clear()
        n = 16
        eye_np = np.broadcast_to(np.eye(n, dtype=np.complex128)[None], (1, n, n)).copy()

        # 1. Staged-pad batched_distributed_eigh (side=20 > n=16): pad/unpad JITs have NO donate_argnums.
        A_e = jax.device_put(eye_np, face)
        W_e, Q_e = mp.batched_distributed_eigh(
            A_e, mesh=mesh, block=10, side=20, _columns=True, donate=True,
        )
        assert A_e.is_deleted()
        assert W_e.shape == (1, n) and Q_e.shape == (1, n, n)
        assert not W_e.is_deleted() and not Q_e.is_deleted()
        by_name = dict(jit_calls)
        assert by_name["_pad_only"] == ()
        assert by_name["_unpad_only"] == ()
        assert by_name["_solve"] == (0,)

        # Inject mid-pipeline exceptions in the padded eigh and verify cleanup!
        eigh_key = next(k for k in mp._JIT_CACHE if k[0] == "donated_eigh")
        jit_pad, jit_solve, jit_order, jit_unpad = mp._JIT_CACHE[eigh_key]

        # 1a. Failure inside the solve -> the padded operand must be deleted.
        captured_whole = []

        def wrap_pad(x):
            w = jit_pad(x)
            captured_whole.append(w)
            return w

        def boom(*_a):
            raise RuntimeError("boom in eigh program")

        mp._JIT_CACHE[eigh_key] = (wrap_pad, boom, jit_order, jit_unpad)
        with pytest.raises(RuntimeError, match="boom in eigh program"):
            mp.batched_distributed_eigh(
                jax.device_put(eye_np, face), mesh=mesh, block=10, side=20, _columns=True, donate=True)
        assert len(captured_whole) == 1 and captured_whole[0].is_deleted()

        # 1b. Failure while ordering -> the operand's tile and the raw vectors must be deleted.
        captured = []

        def wrap_solve(w):
            captured.extend(jit_solve(w))
            return tuple(captured)

        mp._JIT_CACHE[eigh_key] = (jit_pad, wrap_solve, boom, jit_unpad)
        with pytest.raises(RuntimeError, match="boom in eigh program"):
            mp.batched_distributed_eigh(
                jax.device_put(eye_np, face), mesh=mesh, block=10, side=20, _columns=True, donate=True)
        used, _values, raw, _bad = captured
        assert used.is_deleted() and raw.is_deleted()

        # 1c. Failure while unpadding -> the ordered vectors must be deleted.
        ordered = []

        def wrap_order(q, bad):
            ordered.append(jit_order(q, bad))
            return ordered[-1]

        mp._JIT_CACHE[eigh_key] = (jit_pad, jit_solve, wrap_order, boom)
        with pytest.raises(RuntimeError, match="boom in eigh program"):
            mp.batched_distributed_eigh(
                jax.device_put(eye_np, face), mesh=mesh, block=10, side=20, _columns=True, donate=True)
        assert len(ordered) == 1 and ordered[0].is_deleted()

        # 2. Staged-pad batched_distributed_solve_lu (side=20 > n=16): pad/unpad JITs have NO donate_argnums.
        jit_calls.clear()
        monkeypatch.setattr(mp, "lu_layout", lambda _n, px, py, *a, **k: (20, 10, 10))
        monkeypatch.setattr(mp, "rhs_layout", lambda _nrhs, py, relabeled: (20, 10))

        A_s = jax.device_put(eye_np, face)
        B_s = jax.device_put(eye_np, face)
        X_s = mp.batched_distributed_solve_lu(A_s, B_s, mesh=mesh, donate=True)
        assert A_s.is_deleted() and B_s.is_deleted() and not X_s.is_deleted()
        by_name_lu = dict(jit_calls)
        assert by_name_lu["_pad_a"] == ()
        assert by_name_lu["_pad_b"] == ()
        assert by_name_lu["_unpad_x"] == ()
        assert by_name_lu["_solve_rm_donated_core"] == (0, 1)

        # Inject mid-pipeline exceptions in staged_pad solve_lu and verify cleanup!
        lu_key = next(k for k in mp._JIT_CACHE if k[0] == "solve_lu")
        jit_pad_a, jit_pad_b, jit_core, jit_unpad_x = mp._JIT_CACHE[lu_key]

        # 2a. Failure in jit_pad_b -> A_p must be deleted.
        cap_ap = []

        def wrap_pad_a(x):
            ap = jit_pad_a(x)
            cap_ap.append(ap)
            return ap

        mp._JIT_CACHE[lu_key] = (
            wrap_pad_a,
            lambda _b: (_ for _ in ()).throw(RuntimeError("boom pad_b")),
            jit_core,
            jit_unpad_x,
        )
        with pytest.raises(RuntimeError, match="boom pad_b"):
            mp.batched_distributed_solve_lu(
                jax.device_put(eye_np, face), jax.device_put(eye_np, face), mesh=mesh, donate=True)
        assert len(cap_ap) == 1 and cap_ap[0].is_deleted()

        # 2b. Failure in jit_core -> A_p and B_p must be deleted.
        cap_ap2, cap_bp2 = [], []
        mp._JIT_CACHE[lu_key] = (
            lambda x: (cap_ap2.append(jit_pad_a(x)), cap_ap2[-1])[1],
            lambda y: (cap_bp2.append(jit_pad_b(y)), cap_bp2[-1])[1],
            lambda _a, _b: (_ for _ in ()).throw(RuntimeError("boom core")),
            jit_unpad_x,
        )
        with pytest.raises(RuntimeError, match="boom core"):
            mp.batched_distributed_solve_lu(
                jax.device_put(eye_np, face), jax.device_put(eye_np, face), mesh=mesh, donate=True)
        assert cap_ap2[0].is_deleted() and cap_bp2[0].is_deleted()

        # 2c. Failure in jit_unpad_x -> X and a_dead must be deleted.
        cap_core = []

        def wrap_core(a_r, b_r):
            ad, x = jit_core(a_r, b_r)
            cap_core.append((ad, x))
            return ad, x

        mp._JIT_CACHE[lu_key] = (
            jit_pad_a,
            jit_pad_b,
            wrap_core,
            lambda _x: (_ for _ in ()).throw(RuntimeError("boom unpad_x")),
        )
        with pytest.raises(RuntimeError, match="boom unpad_x"):
            mp.batched_distributed_solve_lu(
                jax.device_put(eye_np, face), jax.device_put(eye_np, face), mesh=mesh, donate=True)
        assert cap_core[0][0].is_deleted() and cap_core[0][1].is_deleted()
    finally:
        mp._JIT_CACHE.clear()
        mp._JIT_CACHE.update(saved_mp)


def test_distrib_la_cusolvermp_validation_nonsquare_lu_layout_and_cuda_guard(monkeypatch):
    """P1-6: n==0/nrhs==0 validation, non-square lu_layout(one_tile=False) divisibility by
    lcm(Px, Py), and CUDA platform guard in _validate_mesh."""
    from distrib_la import _cusolvermp as mp

    # 1. Zero-dimension refusals (descriptive ValueError, never max() empty crash or mb=0).
    for fn, args in (
        (mp.lu_layout, (0, 2, 2)),
        (mp.lu_layout, (16, 0, 2)),
        (mp.lu_layout, (1, 2, 2)),
        (mp.lu_one_tile, (0, 2, 2)),
        (mp.rhs_layout, (0, 2, False)),
        (mp.rhs_layout, (1, 2, False)),
        (mp.rhs_layout, (4, 0, False)),
        (mp.solve_layout, (0, 2)),
        (mp.solve_layout, (4, 0)),
    ):
        with pytest.raises(ValueError):
            fn(*args)

    # 2. Non-square lu_layout(n, Px, Py, one_tile=False): side % lcm(Px, Py) == 0 and block divides tiles!
    for px, py in ((2, 4), (4, 2), (2, 3), (3, 2), (3, 4)):
        lcm = math.lcm(px, py)
        for n in (lcm, 12 * lcm, 120 * lcm, 500 * lcm, 1001 * lcm, 4097 * lcm):
            side, mb, nb = mp.lu_layout(n, px, py, one_tile=False)
            assert side >= n
            assert side % lcm == 0, f"side={side} not divisible by lcm({px},{py})={lcm}"
            assert mb == nb >= 1
            assert (side // px) % mb == 0, f"side//Px={side // px} not divisible by mb={mb}"
            assert (side // py) % nb == 0, f"side//Py={side // py} not divisible by nb={nb}"

    # 3. _validate_mesh CUDA platform guard: rejects CPU and ROCm, accepts CUDA.
    mesh = _mesh4((2, 2))
    with pytest.raises(ValueError, match="CUDA"):
        mp._validate_mesh(mesh)

    monkeypatch.setattr(mp, "mesh_platform", lambda _m: "ROCM")
    with pytest.raises(ValueError, match="CUDA"):
        mp._validate_mesh(mesh)

    monkeypatch.setattr(mp, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    assert mp._validate_mesh(mesh) == (2, 2)

    # 4. Public entrypoints reject n == 0 / nrhs == 0 / mrhs == 0 cleanly.
    face_3d = NamedSharding(mesh, P(None, "x", "y"))
    face_2d = NamedSharding(mesh, P("x", "y"))
    a0_2d = jax.device_put(np.zeros((0, 0), dtype=np.complex128), face_2d)
    a0_3d = jax.device_put(np.zeros((1, 0, 0), dtype=np.complex128), face_3d)
    a4_3d = jax.device_put(np.zeros((1, 4, 4), dtype=np.complex128), face_3d)
    b0_3d = jax.device_put(np.zeros((1, 4, 0), dtype=np.complex128), face_3d)

    with pytest.raises(ValueError, match=">= 1"):
        mp.distributed_eigh(a0_2d, mesh=mesh)
    with pytest.raises(ValueError, match=">= 1"):
        mp.batched_distributed_eigh(a0_3d, mesh=mesh)
    with pytest.raises(ValueError, match=">= 1"):
        mp.batched_distributed_cholesky(a0_3d, mesh=mesh)
    l0 = mp.CusolverMpBatchedLowerL(raw=a0_3d, mesh=mesh, n=0, mb=0, nb=0, nbatch=1)
    l4 = mp.CusolverMpBatchedLowerL(raw=a4_3d, mesh=mesh, n=4, mb=2, nb=2, nbatch=1)
    with pytest.raises(ValueError, match=">= 1"):
        mp.batched_distributed_potrs(l0, a0_3d, mesh=mesh)
    with pytest.raises(ValueError, match=">= 1"):
        mp.batched_distributed_potrs(l4, b0_3d, mesh=mesh)
    with pytest.raises(ValueError, match=">= 1"):
        mp.batched_distributed_solve_lu(a0_3d, a0_3d, mesh=mesh)
    with pytest.raises(ValueError, match=">= 1"):
        mp.batched_distributed_solve_lu(a4_3d, b0_3d, mesh=mesh)


def test_distrib_la_batch_reshard_rounds_refuses_cholesky_and_polar():
    """P1-5: reshard_rounds_call refuses unsupported ops (cholesky, polar) explicitly."""
    from distrib_la._batch_reshard import reshard_rounds_call

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    A = jax.device_put(np.broadcast_to(np.eye(4, dtype=np.complex128)[None], (2, 4, 4)).copy(), face)

    for bad_op in ("cholesky", "polar", "bogus_op"):
        for rounds in (1, 2):
            with pytest.raises(ValueError, match="unsupported op"):
                reshard_rounds_call(bad_op, mesh, A, rounds=rounds)

    with pytest.raises(ValueError, match="shifted=True"):
        reshard_rounds_call("solve_lu", mesh, A, A, rounds=2, shifted=True)

    with pytest.raises(ValueError, match="at least one operand"):
        reshard_rounds_call("eigh", mesh, rounds=2)


def test_distrib_la_panel_matmul_zero_extents_no_zero_division():
    """P2-1: panel_matmul and _interleaved_width handle q==0 / zero extents without ZeroDivisionError."""
    from distrib_la._panel_matmul import _interleaved_width, panel_matmul

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))

    assert _interleaved_width(0, 2, 1) == 0

    # q == 0 (single and partner=True).
    a_q0 = jax.device_put(np.zeros((0, 4, 4), dtype=np.complex128), face)
    b_q0 = jax.device_put(np.zeros((0, 4, 4), dtype=np.complex128), face)
    out_q0 = panel_matmul(a_q0, b_q0, mesh=mesh, panel_bytes=1 << 20)
    assert out_q0.shape == (0, 4, 4) and out_q0.dtype == jnp.complex128

    p0, p1 = panel_matmul(a_q0, b_q0, mesh=mesh, panel_bytes=1 << 20, partner=True)
    assert p0.shape == (0, 4, 4) and p1.shape == (0, 4, 4)

    # m == 0 and n == 0 (per_column == 0).
    a_m0 = jax.device_put(np.zeros((2, 0, 4), dtype=np.complex128), face)
    b_n0 = jax.device_put(np.zeros((2, 4, 0), dtype=np.complex128), face)
    out_mn0 = panel_matmul(a_m0, b_n0, mesh=mesh, panel_bytes=1 << 20)
    assert out_mn0.shape == (2, 0, 0)

    # k == 0 without c -> zeros; k == 0 with c and beta=2.0 -> 2*c.
    a_k0 = jax.device_put(np.zeros((2, 4, 0), dtype=np.float64), face)
    b_k0 = jax.device_put(np.zeros((2, 0, 4), dtype=np.float64), face)
    out_k0 = panel_matmul(a_k0, b_k0, mesh=mesh, panel_bytes=1 << 20)
    assert out_k0.shape == (2, 4, 4) and np.all(np.asarray(out_k0) == 0.0)

    c_np = np.arange(2 * 4 * 4, dtype=np.float64).reshape(2, 4, 4)
    c_arr = jax.device_put(c_np, face)
    out_k0_c = panel_matmul(a_k0, b_k0, mesh=mesh, panel_bytes=1 << 20, c=c_arr, beta=2.0)
    np.testing.assert_allclose(np.asarray(out_k0_c), 2.0 * c_np)
