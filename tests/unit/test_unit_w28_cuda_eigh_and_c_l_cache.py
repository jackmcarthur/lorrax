"""W28 unit tests: CUDA local_eigh Jacobi NaN fallback & budget-aware downfold c_L cache.

Covers two surgical upstream fixes caught during the 80 Ry 8x8 ZG MoS2 run:
1. ``distrib_la.local_eigh`` (``eigh_local`` and ``_solve``): CUDA non-finite
   (NaN/Inf) fallback to ``eigh_local_jacobi`` for both 2D and batched (3D+)
   finite Hermitian matrices, with one-shot structured warning and strict
   non-hiding of NaN/Inf inputs.
2. ``gw.downfold_run._project_lr_Z_distributed``: budget-aware per-process host
   RAM cap for caching ``c_L`` WFN slabs (replacing the hardcoded 4 GiB cap so
   7.92 GiB caches on Perlmutter while tight-RAM nodes still decline safely).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest


def _make_hermitian(rng: np.random.Generator, shape: tuple[int, ...], dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.complexfloating):
        raw = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    else:
        raw = rng.normal(size=shape)
    h = 0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))
    return h.astype(dtype)


def test_w28_cuda_eigh_local_and_solve_jacobi_fallback_single_and_batched(monkeypatch, caplog):
    """CUDA eigh_local/_solve retry finite Hermitian NaN/Inf outputs via Jacobi (2D & 3D) and never hide NaN inputs."""
    import jax
    import jax.numpy as jnp
    from distrib_la import local_eigh as le

    jax.config.update("jax_enable_x64", True)
    monkeypatch.setattr(le, "_process_leg_key", lambda: "CUDA")
    monkeypatch.setattr(le, "_JACOBI_FALLBACK_WARNED", set())

    real_eigh = jnp.linalg.eigh
    jacobi_calls: list[np.ndarray] = []

    def fake_jacobi(a):
        jax.debug.callback(lambda x: jacobi_calls.append(np.asarray(x).copy()), a)
        return real_eigh(a)

    # Simulate cuSOLVER returning NaN vectors (silent failure) when a[..., 0, 0].real < -10,
    # and +Inf eigenvalues when a[..., 0, 0].real > +10.
    def flaky_cusolver_eigh(a, UPLO=None, symmetrize_input=True):
        w, v = real_eigh(a, UPLO=UPLO, symmetrize_input=symmetrize_input)
        diag0 = jnp.real(a[..., 0, 0])
        bad_nan = diag0 < -10.0
        bad_inf = diag0 > 10.0
        v_out = jnp.where(bad_nan[..., None, None], jnp.nan, v)
        w_out = jnp.where(bad_inf[..., None], jnp.inf, w)
        return w_out, v_out

    monkeypatch.setattr(le, "eigh_local_jacobi", fake_jacobi)
    monkeypatch.setattr(jnp.linalg, "eigh", flaky_cusolver_eigh)

    rng = np.random.default_rng(20261213)

    # ------------------------------------------------------------------
    # (1) Batched 3D (4, 12, 12) complex128 under jax.jit (SVQB Gram path):
    #     slice 0, 3 healthy; slice 1 NaN-fail; slice 2 NaN INPUT (must NOT retry).
    # ------------------------------------------------------------------
    batch = _make_hermitian(rng, (4, 12, 12), np.complex128)
    for i in range(4):
        batch[i, 0, 0] = 2.0  # keep healthy diagonal in (-10, 10)
    batch[1, 0, 0] = -25.0  # finite Hermitian, triggers flaky_cusolver NaN
    batch_finite_1 = batch[1].copy()
    batch[2, 3, 3] = np.nan  # non-finite INPUT: must NOT be retried or hidden

    eigh_jit = jax.jit(le.eigh_local)
    with caplog.at_level(logging.WARNING, logger="lorrax.distrib_la"):
        w_b, v_b = eigh_jit(jnp.asarray(batch))
        jax.block_until_ready((w_b, v_b))
        jax.effects_barrier()

    w_b_np, v_b_np = np.asarray(w_b), np.asarray(v_b)
    # Only slice 1 entered Jacobi!
    assert len(jacobi_calls) == 1
    np.testing.assert_array_equal(jacobi_calls[0], batch_finite_1)
    # Healthy slices 0 and 3 match primary eigh bit-for-bit
    for idx in (0, 3):
        w_ref, v_ref = real_eigh(jnp.asarray(batch[idx]))
        np.testing.assert_array_equal(w_b_np[idx], np.asarray(w_ref))
        np.testing.assert_array_equal(v_b_np[idx], np.asarray(v_ref))
    # Failed finite slice 1 is cleanly repaired to machine precision
    np.testing.assert_allclose(batch_finite_1 @ v_b_np[1], v_b_np[1] * w_b_np[1][None], atol=1e-13)
    np.testing.assert_allclose(v_b_np[1].conj().T @ v_b_np[1], np.eye(12), atol=1e-13)
    # Non-finite input slice 2 stays non-finite (never hidden)
    assert not (np.isfinite(w_b_np[2]).all() and np.isfinite(v_b_np[2]).all())
    # Structured warning emitted once for (CUDA, complex128)
    fb_recs = [r for r in caplog.records if getattr(r, "lorrax", {}).get("id") == "local_eigh_jacobi_fallback"]
    assert len(fb_recs) == 1

    # ------------------------------------------------------------------
    # (2) Single 2D _solve + eigh_local (Inf failure, float64, UPLO='L' with NaN upper triangle)
    #     and verify one-shot warning does NOT spam on repeat complex128 failures.
    # ------------------------------------------------------------------
    jacobi_calls.clear()
    a_inf = _make_hermitian(rng, (8, 8), np.complex128)
    a_inf[0, 0] = 25.0  # triggers +Inf eigenvalues
    w_s, v_s = jax.jit(le._solve)(jnp.asarray(a_inf))
    jax.block_until_ready((w_s, v_s))
    jax.effects_barrier()
    assert len(jacobi_calls) == 1
    np.testing.assert_allclose(a_inf @ np.asarray(v_s), np.asarray(v_s) * np.asarray(w_s)[None], atol=1e-13)
    # Still only ONE complex128 warning (one-shot deduplication)
    fb_c128 = [r for r in caplog.records if "complex128" in r.getMessage()]
    assert len(fb_c128) == 1

    # UPLO='L', symmetrize_input=False with NaN in the UNREAD upper triangle
    jacobi_calls.clear()
    a_low = _make_hermitian(rng, (6, 6), np.complex128)
    a_low[0, 0] = -25.0
    a_low_ref = a_low.copy()
    a_low[np.triu_indices(6, 1)] = np.nan
    w_l, v_l = le.eigh_local(jnp.asarray(a_low), UPLO="L", symmetrize_input=False)
    assert len(jacobi_calls) == 1
    np.testing.assert_allclose(a_low_ref @ np.asarray(v_l), np.asarray(v_l) * np.asarray(w_l)[None], atol=1e-13)

    # Real float64 eager fallback
    jacobi_calls.clear()
    a_f64 = _make_hermitian(rng, (6, 6), np.float64)
    a_f64[0, 0] = -25.0
    w_r, v_r = le.eigh_local(jnp.asarray(a_f64))
    assert len(jacobi_calls) == 1
    np.testing.assert_allclose(a_f64 @ np.asarray(v_r), np.asarray(v_r) * np.asarray(w_r)[None], atol=1e-13)
    fb_f64 = [r for r in caplog.records if "float64" in r.getMessage()]
    assert len(fb_f64) == 1

    # ------------------------------------------------------------------
    # (3) jax.vmap(eigh_local) on an ALL-HEALTHY batch must NOT emit false warnings
    # ------------------------------------------------------------------
    monkeypatch.setattr(le, "_JACOBI_FALLBACK_WARNED", set())
    caplog.clear()
    healthy = _make_hermitian(rng, (4, 6, 6), np.complex128)
    for i in range(4):
        healthy[i, 0, 0] = 1.5
    with caplog.at_level(logging.WARNING, logger="lorrax.distrib_la"):
        w_v, v_v = jax.jit(jax.vmap(le.eigh_local))(jnp.asarray(healthy))
        jax.block_until_ready((w_v, v_v))
        jax.effects_barrier()
    assert len(caplog.records) == 0
    assert np.isfinite(np.asarray(w_v)).all() and np.isfinite(np.asarray(v_v)).all()

    # ------------------------------------------------------------------
    # (4) If BOTH primary and Jacobi fail, non-finite stays non-finite;
    #     and CPU leg stays untouched (never calls Jacobi).
    # ------------------------------------------------------------------
    monkeypatch.setattr(
        le, "eigh_local_jacobi",
        lambda a: (jnp.full(a.shape[:-1], jnp.nan, dtype=a.real.dtype), jnp.full_like(a, jnp.nan)),
    )
    w_both, v_both = jax.jit(le.eigh_local)(jnp.asarray(a_inf))
    assert np.isnan(np.asarray(w_both)).all() and np.isnan(np.asarray(v_both)).all()

    monkeypatch.setattr(le, "_process_leg_key", lambda: "CPU")
    monkeypatch.setattr(
        le, "eigh_local_jacobi",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("CPU must not invoke Jacobi")),
    )
    w_cpu, v_cpu = le.eigh_local(jnp.asarray(a_inf))
    assert np.isinf(np.asarray(w_cpu)).all()


def test_w28_downfold_c_l_host_cache_budget_policy(monkeypatch):
    """7.92 GiB c_L footprint caches when host RAM has headroom and declines safely when tight or unreadable."""
    from common import gpu_utils
    from gw.downfold_run import (
        _C_L_CACHE_FALLBACK_CAP_BYTES,
        _C_L_CACHE_HOST_FRACTION,
        _should_cache_c_l_on_host,
    )

    est_80ry_mos2 = 7.92 * (1 << 30)  # 7.92 GiB/proc live Perlmutter 80 Ry / 320 Ry case

    # 1. Perlmutter 256 GiB / 4-GPU node (~56 GiB/proc live MemAvailable -> ~28 GiB cap): caches!
    ok, cap = _should_cache_c_l_on_host(est_80ry_mos2, host_avail_per_proc_bytes=56.0 * (1 << 30))
    assert ok is True
    assert cap == pytest.approx(56.0 * (1 << 30) * _C_L_CACHE_HOST_FRACTION)

    # 2. Moderate headroom (16 GiB/proc -> 8 GiB cap): 7.92 GiB still caches safely
    ok, cap = _should_cache_c_l_on_host(est_80ry_mos2, host_avail_per_proc_bytes=16.0 * (1 << 30))
    assert ok is True
    assert cap == pytest.approx(8.0 * (1 << 30))

    # 3. Tight host RAM (12 GiB/proc -> 6 GiB cap): 7.92 GiB safely declines (no OOM)
    ok, cap = _should_cache_c_l_on_host(est_80ry_mos2, host_avail_per_proc_bytes=12.0 * (1 << 30))
    assert ok is False
    assert cap == pytest.approx(6.0 * (1 << 30))

    # 4. Unreadable /proc/meminfo (host_bytes_per_process returns ~1e21): conservative 4 GiB fallback
    seen_fractions: list[float] = []

    def _fake_unreadable(fraction: float = 0.9) -> float:
        seen_fractions.append(float(fraction))
        return 1e12 * 1e9

    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", _fake_unreadable)
    ok_big, cap_fb = _should_cache_c_l_on_host(est_80ry_mos2)
    assert seen_fractions == [_C_L_CACHE_HOST_FRACTION]
    assert cap_fb == _C_L_CACHE_FALLBACK_CAP_BYTES
    assert ok_big is False
    ok_small, _ = _should_cache_c_l_on_host(3.5 * (1 << 30))
    assert ok_small is True

    # 5. Live host_bytes_per_process path: generous budget caches 7.92 GiB, tight declines
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 28.0 * (1 << 30))
    ok_live_hi, _ = _should_cache_c_l_on_host(est_80ry_mos2)
    assert ok_live_hi is True

    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 5.0 * (1 << 30))
    ok_live_lo, _ = _should_cache_c_l_on_host(est_80ry_mos2)
    assert ok_live_lo is False


def test_w28_project_lr_z_distributed_caches_or_streams_by_host_budget_p4(monkeypatch, caplog):
    """End-to-end _project_lr_Z_distributed switches c_L caching cleanly on host budget with exact Z parity."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    import ffi.fft as ffi_fft
    from common import gpu_utils
    from common.centroid_basis import PackedCentroidBasis
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from file_io.centroids import load_centroid_basis
    from gw.downfold_run import _project_lr_Z_distributed
    from symmetry_maps import bgw_integer_q_to_fractional
    from vcoul import lr_channels as vc_lr_channels
    from wfn_loader import WfnLoader

    jax.config.update("jax_enable_x64", True)
    devices = jax.devices()[:4]
    if len(devices) < 4:
        pytest.skip(f"need 4 devices, got {len(devices)}")
    mesh_xy = Mesh(np.array(devices).reshape(2, 2), ("x", "y"))

    fixture_dir = Path(__file__).resolve().parents[1] / "hsuite" / "fixture_na"
    wfn_path = fixture_dir / "WFN.h5"
    cent_path = fixture_dir / "centroids_frac_56.txt"
    if not wfn_path.exists() or not cent_path.exists():
        pytest.skip("fixture_na WFN.h5 / centroids_frac_56.txt not present")

    with ffi_fft.xla_reference():
        wfn = WfnLoader(str(wfn_path), mesh=mesh_xy)
        try:
            kgrid = tuple(int(x) for x in wfn.kgrid)
            fft_grid = tuple(int(x) for x in wfn.fft_grid)
            sym = wfn.symmetry()
            centroids_L = load_centroid_basis(str(cent_path), fft_grid, sym=sym)
            parent_k_frac = np.asarray(wfn.kvecs(k=sym.parent_k_domain), dtype=np.float64)
            basis_L = PackedCentroidBasis.build(
                centroids_L.centroid_indices, sym, centroids_L.lattice, mesh_xy
            )
            mu_packed = int(basis_L.n_packed)
            plan_L = build_centroid_k_unfold_plan(
                sym, centroids_L.centroid_indices, centroids_L.lattice, mesh_xy,
                nspinor=int(wfn.nspinor), parent_k_frac=parent_k_frac, layout=basis_L.layout,
            )

            nk_p = int(parent_k_frac.shape[0])
            nb_tot = min(8, int(wfn.nbands))
            # Use distinct left/right windows so complete_lr=True exercises repeated _get_c_l reads!
            left_abs = (0, 4)
            right_abs = (4, nb_tot)
            nb_pad = ((nb_tot + 3) // 4) * 4
            rng = np.random.default_rng(2802)
            psi_host = (
                rng.normal(size=(nk_p, nb_pad, int(wfn.nspinor), mu_packed))
                + 1j * rng.normal(size=(nk_p, nb_pad, int(wfn.nspinor), mu_packed))
            ).astype(np.complex128)
            psi_host[:, nb_tot:, :, :] = 0.0
            psi_all_packed = jax.device_put(
                jnp.asarray(psi_host), NamedSharding(mesh_xy, P(None, None, None, "x"))
            )

            bvec = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)
            q_frac = bgw_integer_q_to_fractional(np.asarray(sym.q_irr_kgrid_int, dtype=np.int64), kgrid)
            ch = vc_lr_channels(q_frac, bvec=bvec, sys_dim=3, n_z=0)
            gvec_lr_all = np.asarray(ch.gvec, dtype=np.int64)

            orig_load = wfn.load
            load_calls = [0]

            def _counting_load(*args, **kwargs):
                load_calls[0] += 1
                return orig_load(*args, **kwargs)

            monkeypatch.setattr(wfn, "load", _counting_load)

            # Run A: generous host RAM budget -> c_L cached on host
            load_calls[0] = 0
            monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 32.0 * (1 << 30))
            with caplog.at_level(logging.INFO):
                Z_cached = _project_lr_Z_distributed(
                    wfn=wfn, psi_all_packed=psi_all_packed, plan_L=plan_L, basis_L=basis_L,
                    b0_p=0, left_abs=left_abs, right_abs=right_abs, kgrid=kgrid,
                    q_frac=q_frac, gvec_lr_all=gvec_lr_all, mesh_xy=mesh_xy,
                )
            calls_cached = load_calls[0]
            assert any("c_L host cache: ON" in r.getMessage() for r in caplog.records)

            # Run B: tight host RAM budget (0 B) -> c_L streams on demand without OOM
            caplog.clear()
            load_calls[0] = 0
            monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 0.0)
            with caplog.at_level(logging.INFO):
                Z_streamed = _project_lr_Z_distributed(
                    wfn=wfn, psi_all_packed=psi_all_packed, plan_L=plan_L, basis_L=basis_L,
                    b0_p=0, left_abs=left_abs, right_abs=right_abs, kgrid=kgrid,
                    q_frac=q_frac, gvec_lr_all=gvec_lr_all, mesh_xy=mesh_xy,
                )
            calls_streamed = load_calls[0]
            assert any("c_L host cache: OFF" in r.getMessage() for r in caplog.records)
            assert calls_cached < calls_streamed, (
                f"expected c_L caching to cut wfn.load calls ({calls_cached} vs {calls_streamed})"
            )
            np.testing.assert_allclose(Z_cached, Z_streamed, atol=1e-13, rtol=1e-13)
        finally:
            wfn.close()
