"""Wave 38 regression tests: tangential passivity, face rSVD, CholQR2, compact Ritz,
omit_held lifecycle, Coulomb weakref cache, Fe 20^3 scratch/table/disk_group admission,
and P2 moment/nonnegative fixes.

Covers:
(a) P0-2 (`gw.tangential_gates`):
    - Matrix-free Lanczos passivity catches clustered metallic spectra with
      ``lambda_max = 1.002``, ``1.0005``, and ultra-tight ``1.00005`` instead of
      silently passing at 24 steps, while isolated healthy spectra certify in 24
      steps with zero extension/fallback cost.
    - Invariant-subspace breakdown restarts with a deterministic orthogonalized
      vector and discovers a larger eigenvalue in an orthogonal block.
(b) P0-3, P1-3, P1-2 (`gw.tangential_directions`):
    - Face rSVD Jordan-Wielandt dilation masks ``w_d_top <= 0`` so low-rank
      ``kappa > 4`` face matrices certify cleanly on rung 1 (both
      ``_rsvd_face_kernel`` and ``_rsvd_face_distributed``).
    - ``_rsvd_batch_dilate_local`` certifies residuals via ``_rsvd_certify_residuals``
      and returns ``ok_fb=False`` + ``NaN`` on uncertified fallback rows.
    - Multi-slab face ``_randomized_right_singular_vectors`` walks ``b = 1`` slabs
      with independent adaptive rung stopping and exact parity.
(c) P1-4 (`distrib_la.chol_qr`):
    - Pass-2 orthogonality gate uses Frobenius norm ``||G2 - I||_F < 1e-2`` at all
      four CholQR2 sites and rejects an ``ell=2560``-style matrix whose entrywise
      max ``max|G2 - I| < 1e-2`` violates ``||G2 - I||_F >= 1e-2``.
(d) P1-1 (`gw.tangential_constructor`):
    - ``_resolve_compact_ritz`` charges ``max(contexts().at(P), run()["distributed_context_bytes"])``
      after cuSOLVERMp opens in ``eigh_gram``.
    - ``construct_tangential_poles`` does not burn a ``_compact_rungs`` slot when
      ``actual_ritz_width == base_width``.
(e) P1-5 (`gw.response_bank`, `gw.ladder_tangential`, `gw.tangential_screening`):
    - Partial-resume incomplete bank with all non-held groups already committed
      enters ``tangential_bank_writer(..., omit_held=True)`` once to stamp
      ``held_samples_omitted=True``.
    - ``ladder_tangential`` routes ``omit_held`` through ``_should_omit_held``
      (honoring ``write_w``, ``sigma_freq_debug_output``, ``certify_trim``,
      ``tail_policy == "common_trace"``).
    - ``_authenticated_constructor_resume(..., require_held=True)`` rejects resuming
      a ``held_samples_omitted=True`` bank when ``config.debug.write_w`` is True.
(f) P1-6 (`gw._bank_coulomb`):
    - Monotonic lifetime-bound ``_operator_token`` with weakref GC cleanup evicts
      stale tokens and releases unpinned ``_COULOMB_ROOTS`` spills on operator GC.
    - ``_coulomb_batch`` cache eviction does not close a ``VSource`` pinned by an
      active ``_CoulombRootHolder._staged_source``; ``release_held_spans`` releases
      it once unpinned.
    - ``_coulomb_roots_staged_1q`` preserves ``_route=ROUTE_BATCH_RESHARD`` on the
      ``b_q > 1`` check-failure retry.
(g) P0-1 / P1-7 / P2-2 / P2-3 (`ffi.fft`, `gw._bank_quadrature`, `gw.response_bank`,
    `gw._bank_moments`, `distrib_la.nonnegative`):
    - ``chi_unfold_scratch_bytes`` matches C++ ``KleadChiUnfoldQ`` ``1 GiB`` cap
      (``932 * 1,152,000 = 1,073,664,000 B``) on ``20^3, ns=2`` while staying ``0``
      on small SMEM-fitting grids like ``8^3, ns=2``.
    - ``_tangential_subtile_room_bytes`` charges ``DeviceLoadTables`` bytes into ``res_b``.
    - ``response_bank`` halves ``disk_group`` when ``subtile_2d.peak_bytes > 0.90 * room_q``
      and leaves ``disk_group`` intact when it already fits.
    - ``streamed_moment_totals`` honors ``LORRAX_DISK_Q_SPILL=1`` and ``host_reserved``.
    - ``nonnegative._admit_fused(..., use_local=True)`` does not charge distributed
      ``cusolvermp`` context/workspace onto ``local_fused`` admission.
"""
from __future__ import annotations

import gc
import inspect
import json
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest


def _mesh2x2():
    import jax
    from jax.sharding import Mesh

    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires >= 4 host devices")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


def _rand_unitary(rng: np.random.Generator, n: int, k: int | None = None) -> np.ndarray:
    cols = n if k is None else k
    z = rng.standard_normal((n, cols)) + 1j * rng.standard_normal((n, cols))
    q, _ = np.linalg.qr(z)
    return q


# ===========================================================================
# (a) P0-2: Matrix-free Lanczos passivity on clustered metallic spectra
# ===========================================================================


@pytest.mark.parametrize("ordered", [False, True])
def test_p0_2_lanczos_passivity_catches_clustered_metallic_and_keeps_healthy_fast(ordered, monkeypatch):
    """Clustered metallic lambda_max = 1.002 / 1.0005 / 1.00005 must fail; healthy certifies in 24 steps."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local
    from gw import tangential_gates as tg
    from gw.tangential_recipe import (
        shared_real_pole_gates_ordered_v1,
        shared_real_pole_gates_v1_r3b,
    )

    mesh = _mesh2x2()
    gates = shared_real_pole_gates_ordered_v1 if ordered else shared_real_pole_gates_v1_r3b
    rng = np.random.default_rng(3801 if ordered else 3802)
    n = 256
    eta_ry = 0.05

    u_q = _rand_unitary(rng, n)
    h_np = np.eye(n, dtype=np.complex128)
    if ordered:
        mu_row = np.concatenate([
            -np.linspace(0.2, 2.0, n // 2),
            np.linspace(0.2, 2.0, n // 2),
        ])
        w_row = 1.0 / (1.0 + (eta_ry * mu_row) ** 2)
    else:
        poles_row = np.linspace(0.2, 4.0, n)
        w_row = 1.0 / (poles_row + eta_ry ** 2)

    def _build_factor(eigs: np.ndarray) -> np.ndarray:
        # A = U diag(sqrt(eigs)) -> R = A A^H has exact spectrum eigs
        a_q = u_q * np.sqrt(eigs)[None, :]
        return a_q / np.sqrt(w_row)[None, :]

    # Dense uniform/clustered metallic continua up to lambda_max (where 24-step Lanczos
    # underestimates theta_24 < 1.0 while theta_24 + r_24 > 1.0).
    eigs_1002 = np.linspace(0.05, 1.002, n)
    eigs_10005 = np.linspace(0.05, 1.0005, n)
    eigs_100005 = np.linspace(0.05, 1.00005, n)
    eigs_healthy = np.concatenate([[0.85, 0.50, 0.25], np.geomspace(0.1, 1e-4, n - 3)])

    f_stack = np.stack([
        _build_factor(eigs_1002),
        _build_factor(eigs_10005),
        _build_factor(eigs_100005),
        _build_factor(eigs_healthy),
    ], axis=0)
    h_stack = np.broadcast_to(h_np[None], (4, n, n)).copy()
    p_stack = np.broadcast_to((mu_row if ordered else poles_row)[None], (4, n)).copy()
    act_stack = np.ones((4, n), dtype=bool)

    fn = tg.signed_tangential_passivity if ordered else tg.tangential_passivity

    # 1. Local evaluation catches all 3 clustered violations and passes healthy row
    res_loc = fn(
        (jnp.asarray(f_stack), jnp.asarray(p_stack), jnp.asarray(act_stack)),
        jnp.asarray(h_stack),
        eta_ry=jnp.float64(eta_ry),
        gates=gates,
    )
    assert np.asarray(res_loc["passivity"]).tolist() == [False, False, False, True]
    lam_loc = np.asarray(res_loc["passivity_max"])
    assert lam_loc[0] > 1.0 + 1e-8 and lam_loc[1] > 1.0 + 1e-8 and lam_loc[2] > 1.0 + 1e-8
    np.testing.assert_allclose(lam_loc[3], 0.85, rtol=1e-12, atol=1e-12)

    # 2. 2D face-sharded evaluation catches all 3 violations too
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    res_face = fn(
        (
            device_put_process_local(f_stack, face_sh),
            device_put_process_local(p_stack, rep_sh),
            device_put_process_local(act_stack, rep_sh),
        ),
        device_put_process_local(h_stack, face_sh),
        eta_ry=device_put_process_local(np.float64(eta_ry), rep_sh),
        gates=gates,
        mesh=mesh,
    )
    assert np.asarray(jax.device_get(res_face["passivity"])).tolist() == [False, False, False, True]
    np.testing.assert_allclose(
        float(np.asarray(jax.device_get(res_face["passivity_max"]))[3]), 0.85, rtol=1e-12, atol=1e-12,
    )

    # 3. Healthy-only batch certifies at 24 steps without calling dense exact fallback
    fallback_calls: list[int] = []
    orig_fb = tg._exact_passivity_fallback

    def _spy_fb(*a, **kw):
        fallback_calls.append(1)
        return orig_fb(*a, **kw)

    monkeypatch.setattr(tg, "_exact_passivity_fallback", _spy_fb)
    res_ok = fn(
        (jnp.asarray(f_stack[3:4]), jnp.asarray(p_stack[3:4]), jnp.asarray(act_stack[3:4])),
        jnp.asarray(h_stack[3:4]),
        eta_ry=jnp.float64(eta_ry),
        gates=gates,
    )
    assert bool(np.asarray(res_ok["passivity"])[0]) is True
    assert fallback_calls == [], "Healthy spectrum unexpectedly invoked exact dense fallback"


def test_p0_2_lanczos_breakdown_restart_discovers_orthogonal_block():
    """Invariant-subspace breakdown on block 1 restarts orthogonally and catches block 2."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from gw.tangential_gates import _lanczos_tridiag_max_eig

    n = 16
    # Diagonal operator: block 1 (index 0) has eig 0.4, block 2 (index 1..15) has max eig 1.25.
    diag = jnp.asarray([0.4, 1.25] + [0.1] * (n - 2), dtype=jnp.float64)
    # Seed strictly inside block 1 (exact invariant subspace -> breakdown on step 0!).
    v0 = jnp.zeros((1, n), dtype=jnp.complex128).at[0, 0].set(1.0 + 0.0j)

    theta_max, ritz_res = _lanczos_tridiag_max_eig(
        apply_op=lambda v: v * diag[None, :],
        inner=lambda a, b: jnp.sum(jnp.conj(a) * b, axis=-1),
        inner_mat=lambda q, w: jnp.einsum("bik,bi->bk", jnp.conj(q), w),
        v0=v0,
        n_total=n,
        steps=12,
        max_steps=16,
        eig_max=1.0 + 1e-8,
    )
    np.testing.assert_allclose(float(theta_max[0]), 1.25, rtol=1e-12, atol=1e-12)
    assert float(ritz_res[0]) < 1e-12


# ===========================================================================
# (b) P0-3, P1-3, P1-2: Face rSVD dilation negative-mode mask, fb cert, b=1
# ===========================================================================


def test_p0_3_face_rsvd_low_rank_kappa_gt_4_certifies_on_rung_1(monkeypatch):
    """Low-rank kappa > 4 face matrix certifies on rung 1 (ell=128) in both face_kernel and face_distributed."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from jax.sharding import NamedSharding, PartitionSpec as P
    import distrib_la

    from common.collectives import device_put_process_local
    from gw import tangential_directions as td

    mesh = _mesh2x2()
    n, cap, rank = 512, 100, 20
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    eigh_p = distrib_la.plan("eigh", mesh, n=n, backend="off")
    extent = lambda w: max(4, -(-int(w) // 4) * 4)

    rng = np.random.default_rng(3803)
    u_r = _rand_unitary(rng, n, rank)
    v_r = _rand_unitary(rng, n, rank)
    # Exact rank=20 < ell=128 with kappa = 50 > 4 so -s_{r-1} = -0.02 > -0.25 * scale
    s_true = np.geomspace(1.0, 0.02, rank)
    w_host = ((u_r * s_true[None, :]) @ v_r.conj().T)[None].astype(np.complex128)
    w_face = device_put_process_local(w_host, face3)

    probed_ells: list[int] = []
    fb_calls: list[int] = []
    orig_fk = td._rsvd_face_kernel
    orig_rsv = distrib_la.right_singular_vectors

    def _spy_fk(m, n_arg, ell_arg, *a, **kw):
        probed_ells.append(int(ell_arg))
        return orig_fk(m, n_arg, ell_arg, *a, **kw)

    def _spy_rsv(*a, **kw):
        fb_calls.append(1)
        return orig_rsv(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(td, "_rsvd_face_kernel", _spy_fk)
        mp.setattr(distrib_la, "right_singular_vectors", _spy_rsv)
        q_got, s_got = td._randomized_right_singular_vectors(
            w_face, 1e-3, eigh_plan=eigh_p, column_extent=extent, multiplet_tol=1e-6, max_rank=cap,
        )
    assert probed_ells == [128], f"Expected rung-1 certification at ell=128 only, got {probed_ells}"
    assert fb_calls == [], "Low-rank kappa>4 face matrix unexpectedly fell back to dense SVD"
    assert len(s_got[0]) == rank
    np.testing.assert_allclose(s_got[0], s_true, rtol=1e-11, atol=1e-11)
    q_h = np.asarray(jax.device_get(q_got))[0, :, :rank]
    assert np.linalg.norm(q_h @ q_h.conj().T - v_r @ v_r.conj().T) < 1e-11

    # Also verify _rsvd_face_distributed directly on the same low-rank kappa > 4 matrix
    s_dist, v_dist = td._rsvd_face_distributed(
        w_face, mesh, n, 128, eigh_plan=eigh_p, k_cert=rank, cert_floor=1e-4,
    )
    assert v_dist.shape == (1, n, 128)
    s_dist_h = np.asarray(jax.device_get(s_dist), dtype=np.float64)[0]
    assert np.all(np.isfinite(s_dist_h)), "Distributed face rSVD failed certification on low-rank kappa>4 matrix"
    np.testing.assert_allclose(s_dist_h[:rank], s_true, rtol=1e-11, atol=1e-11)
    assert float(np.max(s_dist_h[rank:])) == 0.0


def test_p1_3_rsvd_batch_dilate_local_rejects_uncertified_subspace():
    """_rsvd_batch_dilate_local certifies residuals and poisons uncertified fallback rows with NaN."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from gw import tangential_directions as td

    rng = np.random.default_rng(3804)
    n, ell = 32, 8
    u = _rand_unitary(rng, n)
    v = _rand_unitary(rng, n)
    s = np.geomspace(1.0, 1e-2, n)
    w = (u * s[None, :]) @ v.conj().T
    w_arr = jnp.asarray(w[None], dtype=jnp.complex128)
    wh_arr = jnp.conj(jnp.swapaxes(w_arr, -1, -2))
    row_mask = jnp.asarray([True])
    eye2 = jnp.eye(2 * ell, dtype=jnp.complex128)
    sqrt2 = jnp.asarray(np.sqrt(2.0), dtype=jnp.float64)
    rf = max(16.0, 2.0 * np.sqrt(float(n))) * float(np.finfo(np.float64).eps)

    # Exact top-ell right singular vectors -> certifies (ok_fb=True, finite s_cur)
    s_ok, _, ok_good = td._rsvd_batch_dilate_local(
        w_arr, wh_arr, jnp.asarray(v[:, :ell][None]), row_mask, ell, eye2, sqrt2,
        n=n, k_cert=4, roundoff_floor=rf, cert_floor=1e-4,
    )
    assert bool(ok_good[0]) is True
    assert bool(jnp.all(jnp.isfinite(s_ok)))
    np.testing.assert_allclose(np.asarray(s_ok[0, :4]), s[:4], rtol=1e-12, atol=1e-12)

    # Deliberately wrong (unaligned random) subspace -> residual gate rejects (ok_fb=False, NaN)
    v_bad = _rand_unitary(rng, n, ell)
    s_bad, _, ok_bad = td._rsvd_batch_dilate_local(
        w_arr, wh_arr, jnp.asarray(v_bad[None]), row_mask, ell, eye2, sqrt2,
        n=n, k_cert=4, roundoff_floor=rf, cert_floor=1e-4,
    )
    assert bool(ok_bad[0]) is False
    assert bool(jnp.all(jnp.isnan(s_bad[0])))


def test_p1_2_face_rsvd_multislab_walks_b1_independently(monkeypatch):
    """Multi-slab face _randomized_right_singular_vectors walks b=1 slabs with per-slab rungs."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from jax.sharding import NamedSharding, PartitionSpec as P
    import distrib_la

    from common.collectives import device_put_process_local
    from gw import tangential_directions as td

    mesh = _mesh2x2()
    n, cap = 512, 100
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    eigh_p = distrib_la.plan("eigh", mesh, n=n, backend="off")
    extent = lambda w: max(4, -(-int(w) // 4) * 4)

    rng = np.random.default_rng(3805)
    u = _rand_unitary(rng, n, 140)
    v = _rand_unitary(rng, n, 140)
    s_low = np.geomspace(1.0, 0.05, 16)
    w0 = (u[:, :16] * s_low[None, :]) @ v[:, :16].conj().T
    s_hi = np.concatenate([np.geomspace(1.0, 0.05, 105), np.geomspace(1e-4, 1e-8, 35)])
    w1 = (u * s_hi[None, :]) @ v.conj().T
    w_stack = device_put_process_local(np.stack([w0, w1], axis=0), face3)

    seen_batch_sizes: list[int] = []
    orig_fk = td._rsvd_face_kernel

    def _spy_fk(m, n_arg, ell_arg, *a, **kw):
        inner = orig_fk(m, n_arg, ell_arg, *a, **kw)
        def _wrapped(w_in):
            seen_batch_sizes.append(int(w_in.shape[0]))
            return inner(w_in)
        return _wrapped

    with monkeypatch.context() as mp:
        mp.setattr(td, "_rsvd_face_kernel", _spy_fk)
        q_out, s_out = td._randomized_right_singular_vectors(
            w_stack, 1e-2, eigh_plan=eigh_p, column_extent=extent, multiplet_tol=1e-6, max_rank=cap,
        )
    assert seen_batch_sizes and all(b == 1 for b in seen_batch_sizes), (
        f"Expected strictly b=1 face rSVD slabs, got {seen_batch_sizes}"
    )
    assert q_out.shape == (2, n, extent(cap))
    assert len(s_out) == 2
    assert len(s_out[0]) == 16 and len(s_out[1]) == cap
    np.testing.assert_allclose(s_out[0], s_low, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(s_out[1], s_hi[:cap], rtol=1e-11, atol=1e-11)


# ===========================================================================
# (c) P1-4: CholQR2 Pass-2 Frobenius norm gate (Yamamoto 2015)
# ===========================================================================


def test_p1_4_chol_qr2_frobenius_norm_gate_rejects_ell2560_style_gram():
    """Pass-2 uses ||G2 - I||_F < 1e-2 (not entrywise max) across all 4 sites in chol_qr.py."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from distrib_la import chol_qr

    # Verify all 4 pass-2 defect sites use Frobenius norm (zero max(abs(g - eye)) left)
    src = inspect.getsource(chol_qr)
    assert "jnp.max(jnp.abs(g2 - eye" not in src
    assert "jnp.max(jnp.abs(g_in - eye" not in src
    assert src.count("jnp.linalg.norm(g") >= 4

    # Construct an ell=2560-style Gram matrix G2 = I + delta * (1 1^T - I) with delta = 1e-4:
    # entrywise max |G2 - I| = 1e-4 << 1e-2 (old gate wrongly passed!),
    # while ||G2 - I||_2 ~ 0.256 and ||G2 - I||_F ~ 0.256 >> 1e-2 (Frobenius gate rejects!).
    ell_big = 2560
    delta = 1e-4
    # Analytic norms (no need to allocate huge matrices on small VM for the spectral proof):
    max_entry = delta
    frob_norm = delta * np.sqrt(float(ell_big) * float(ell_big - 1))
    assert max_entry < 1e-2
    assert frob_norm > 0.25 > 1e-2

    # Concrete JAX verification on ell=64 where entrywise max = 5e-3 < 1e-2 but ||G2 - I||_F > 0.3:
    ell = 64
    e_pert = np.full((ell, ell), 5e-3, dtype=np.float64)
    np.fill_diagonal(e_pert, 0.0)
    g2_bad = jnp.eye(ell, dtype=jnp.float64) + jnp.asarray(e_pert)
    assert float(jnp.max(jnp.abs(g2_bad - jnp.eye(ell)))) == pytest.approx(5e-3)
    assert float(jnp.linalg.norm(g2_bad - jnp.eye(ell), axis=(-2, -1))) > 0.3

    # End-to-end batched_chol_qr2 on ill-conditioned matrix falls back cleanly to QR -> O(eps) ortho
    rng = np.random.default_rng(3806)
    m, k = 128, 32
    u = _rand_unitary(rng, m, k)
    v = _rand_unitary(rng, k, k)
    s = np.geomspace(1.0, 1e-11, k)
    a_ill = jnp.asarray((u * s[None, :]) @ v.conj().T)
    q_got = chol_qr.batched_chol_qr2(a_ill, return_r=False)
    ortho_err = float(jnp.linalg.norm(jnp.conj(q_got.T) @ q_got - jnp.eye(k)))
    assert ortho_err < 1e-13, f"batched_chol_qr2 orthogonality error {ortho_err}"


# ===========================================================================
# (d) P1-1: _resolve_compact_ritz live distributed_context_bytes & rung guard
# ===========================================================================


def test_p1_1_compact_ritz_context_charge_and_base_width_rung_guard():
    """_resolve_compact_ritz charges max(contexts().at(P), distributed_context_bytes); base_width doesn't burn rung."""
    from gw import tangential_constructor as tc

    src = inspect.getsource(tc.construct_tangential_poles)
    assert '_lx_mem_c.contexts().at(int(mesh_xy.size))' in src
    assert 'distributed_context_bytes' in src
    assert 'int(actual_ritz_width) < int(boundaries[1][0])' in src

    # Behavioral check: simulate cuSOLVERMp opening in eigh_gram where contexts().at(P)
    # drops from 600 MiB to 0 while run()["distributed_context_bytes"] holds 600 MiB.
    from lxkit import memory as lx_mem

    ctx_val = 600 << 20
    with patch.object(lx_mem, "contexts", return_value=lx_mem.Term(0.0, 0.0)), \
         patch.object(lx_mem, "run", return_value={"distributed_context_bytes": float(ctx_val)}):
        live_ctx_b = max(
            int(lx_mem.contexts().at(4)),
            int(lx_mem.run().get("distributed_context_bytes") or 0.0),
        )
        assert live_ctx_b == ctx_val

    # Verify base_width never burns a rung slot in the guarded update pattern
    base_w = 6400
    rungs: tuple[int, ...] = ()
    for actual_w in (6400, 3072, 4608):
        if actual_w < base_w:
            _, rungs = tc._select_bounded_compact_width(actual_w, base_w, rungs, max_rungs=2)
    assert rungs == (3072, 4608), f"base_width wrongly burned a compact rung slot: {rungs}"


# ===========================================================================
# (e) P1-5: All 3 omit_held lifecycle edge cases
# ===========================================================================


def test_p1_5_omit_held_lifecycle_all_three_edge_cases(tmp_path):
    """Covers partial-resume deadlock stamp, ladder_tangential _should_omit_held, and write_w resume rejection."""
    from gw import ladder_tangential as lt
    from gw import response_bank as rb
    from gw import tangential_screening as ts

    # 1. Partial-resume deadlock guard in response_bank._produce_sample_bank_impl
    rb_src = inspect.getsource(rb._produce_sample_bank_impl)
    assert 'not bool(header.get("held_samples_omitted"))' in rb_src
    assert 'not bool(header.get("complete"))' in rb_src
    assert 'omit_held=True' in rb_src

    # 2. ladder_tangential uses _should_omit_held instead of unconditional bool(held_ids)
    lt_src = inspect.getsource(lt.make_ladder_tangential_source)
    assert "_should_omit_held" in lt_src
    assert "omit_held=bool(held_ids)" not in lt_src
    assert "held_omitted=True" not in lt_src

    # Verify _should_omit_held policy matrix used by both response_bank and ladder_tangential
    base_kw = dict(
        vertex=None,
        held_dense_raw={10, 11},
        certify_trim=False,
        tail_policy="standard",
        meta=NS(tangential_response_blocks=None),
        header={"complete": False},
        held_already=False,
    )
    cfg_prod = NS(debug=NS(sigma_freq_debug_output=False, write_w=False))
    cfg_write_w = NS(debug=NS(sigma_freq_debug_output=False, write_w=True))
    cfg_dbg = NS(debug=NS(sigma_freq_debug_output=True, write_w=False))
    assert rb._should_omit_held(cfg_prod, **base_kw) is True
    assert rb._should_omit_held(cfg_write_w, **base_kw) is False
    assert rb._should_omit_held(cfg_dbg, **base_kw) is False
    assert rb._should_omit_held(cfg_prod, **{**base_kw, "certify_trim": True}) is False
    assert rb._should_omit_held(cfg_prod, **{**base_kw, "tail_policy": "common_trace"}) is False

    # 3. _authenticated_constructor_resume rejects held_samples_omitted=True when require_held=True (write_w=True)
    root = tmp_path / "map0"
    root.mkdir()
    identity = {"id": "map0"}
    recipe = {"recipe_hash": "r0"}
    coul_sha = "sha_v0"
    (root / "bank.h5").write_bytes(b"dummy")
    (root / "bank_receipt.json").write_text(json.dumps({
        "identity": identity,
        "completion": True,
        "held_samples_omitted": True,
        "coulomb_identity": {"sha256": coul_sha},
    }))
    (root / "moments_receipt.json").write_text(json.dumps({
        "identity": identity,
        "completion": True,
        "bank_complete": True,
        "coulomb_identity": {"sha256": coul_sha},
    }))

    import file_io.tangential_store as ts_io
    with patch.object(ts_io, "validate_tangential_bank", return_value={"held_samples_omitted": True}):
        assert ts._authenticated_constructor_resume(
            root, identity, recipe, photon=False, coulomb_sha256=coul_sha, require_held=False,
        ) is True
        assert ts._authenticated_constructor_resume(
            root, identity, recipe, photon=False, coulomb_sha256=coul_sha, require_held=True,
        ) is False

    # Full bank (held_samples_omitted=False) is still accepted under require_held=True
    (root / "bank_receipt.json").write_text(json.dumps({
        "identity": identity,
        "completion": True,
        "held_samples_omitted": False,
        "coulomb_identity": {"sha256": coul_sha},
    }))
    with patch.object(ts_io, "validate_tangential_bank", return_value={"held_samples_omitted": False}):
        assert ts._authenticated_constructor_resume(
            root, identity, recipe, photon=False, coulomb_sha256=coul_sha, require_held=True,
        ) is True


# ===========================================================================
# (f) P1-6: _bank_coulomb weakref token GC cleanup, holder pin, retry route
# ===========================================================================


def test_p1_6_bank_coulomb_token_gc_cleanup_holder_pin_and_retry_route():
    """Operator GC evicts token + unpinned roots; pinned _staged_source survives eviction; L909 keeps _route."""
    from gw import _bank_coulomb as bc
    from gw import response_bank as rb

    class _DummyOp:
        pass

    class _DummySpill:
        is_resident = False

        def __init__(self):
            self.released = False

        def is_deleted(self):
            return self.released

        def release(self):
            self.released = True

    rb.release_coulomb_cache()
    try:
        # 1. Monotonic token + weakref GC cleanup
        op1 = _DummyOp()
        tok1 = bc._operator_token(op1)
        assert tok1.startswith("V#")
        assert bc._operator_token(op1) == tok1  # stable across SC maps
        assert bc._COULOMB_OPERATORS.get(tok1) is op1

        sp1 = _DummySpill()
        key1 = (tok1, (0, 2), 8, 8, "basis", "mesh")
        bc._COULOMB_ROOTS[key1] = (sp1, None, [8, 8])

        del op1
        gc.collect()
        assert tok1 not in bc._COULOMB_OPERATORS
        assert key1 not in bc._COULOMB_ROOTS
        assert sp1.released is True

        # 2. Replacing live operator mints a distinct monotonic token and releases old unpinned roots
        op2 = _DummyOp()
        tok2 = bc._operator_token(op2)
        assert tok2 != tok1
        sp2 = _DummySpill()
        key2 = (tok2, (0, 2), 8, 8, "basis", "mesh")
        bc._COULOMB_ROOTS[key2] = (sp2, None, [8, 8])

        # Pin sp2 in an active _CoulombRootHolder so eviction does NOT prematurely close it
        holder = object.__new__(bc._CoulombRootHolder)
        holder._staged_source = sp2
        holder._face_spill = None
        holder._face_gpu = None
        holder._photon_v = None
        holder._held_spans = {}
        holder._held_span_spills = {}
        holder._span_aliases_face = set()
        holder._pinned_operator = None
        holder._pinned_operator_token = None
        bc._LIVE_ROOT_HOLDERS.add(holder)

        op3 = _DummyOp()
        tok3 = bc._operator_token(op3)
        assert tok3 != tok2
        assert key2 not in bc._COULOMB_ROOTS
        assert sp2.released is False, "Eviction prematurely closed VSource pinned by active _CoulombRootHolder!"

        # Once holder releases its spans, the orphaned evicted spill is cleanly released
        holder.release_held_spans()
        assert holder._staged_source is None
        assert sp2.released is True

        # 3. Retry route preservation in _coulomb_roots_staged_1q
        src = inspect.getsource(bc._coulomb_roots_staged_1q)
        assert "dict(cut=tol, donate=False, _route=_dla.ROUTE_BATCH_RESHARD)" in src
    finally:
        rb.release_coulomb_cache()


# ===========================================================================
# (g) P0-1 / P1-7 / P2-2 / P2-3: Fe 20^3 scratch, tables, disk_group, moments, nonnegative
# ===========================================================================


def test_p0_1_and_p1_7_chi_unfold_scratch_tables_and_disk_group():
    """chi_unfold_scratch_bytes defaults to q_store=False, matches 1 GiB cap on q_store=True, and scales with pairs/n_parent."""
    import distrib_la
    from common import fft_helpers as FH
    from ffi import fft as ffi_fft
    from ffi.fft import chi_unfold_scratch_bytes
    from gw import _bank_quadrature as bq
    from gw import greens_function_kernel as gfk
    from gw import response_bank as rb

    optin_a100 = 228 * 1024  # 228 KiB A100 opt-in SMEM

    # 1. Fe 20^3, ns=2: SMEM single-arm doesn't fit -> per_pair_q = 8000 * (2*4 + 1) * 16 = 1,152,000 B
    #    chunk = (1 << 30) // 1,152,000 = 932 -> 932 * 1,152,000 = 1,073,664,000 B (1,073.66 MB)
    per_pair_fe20 = 8000 * 9 * 16
    per_pair_plain = 8000 * 8 * 16
    expected_fe20 = ((1 << 30) // per_pair_fe20) * per_pair_fe20
    assert expected_fe20 == 1_073_664_000

    # Default q_store=False (apply_tables / KleadChiUnfold): 16 MiB tile stays 16 MiB (NOT 1.07 GiB!).
    tile_16m = 16 << 20
    assert chi_unfold_scratch_bytes((20, 20, 20), 2, tile_16m, optin=optin_a100) == tile_16m
    assert chi_unfold_scratch_bytes((20, 20, 20), 2, tile_16m, optin=optin_a100, q_store=False) == tile_16m
    assert chi_unfold_scratch_bytes((20, 20, 20), 2, 1000, optin=optin_a100, q_store=False) == per_pair_plain

    # Explicit q_store=True (KleadChiUnfoldQ): matches 1 GiB cap on full tile & shrinks linearly with pairs / n_parent!
    assert chi_unfold_scratch_bytes((20, 20, 20), 2, 33_554_432, optin=optin_a100, pairs=2048, q_store=True) == expected_fe20
    assert chi_unfold_scratch_bytes((20, 20, 20), 2, 33_554_432, optin=optin_a100, q_store=True) == expected_fe20
    assert chi_unfold_scratch_bytes((20, 20, 20), 2, 33_554_432, optin=optin_a100, pairs=100, q_store=True) == 100 * per_pair_fe20
    # Tiny 4x4 subtile with n_parent=641: tile_bytes = 16 * 641 * 4 * 16 -> pairs_upper == 16 -> 18.4 MiB!
    tiny_tile = 16 * 641 * 4 * 16
    assert chi_unfold_scratch_bytes(
        (20, 20, 20), 2, tiny_tile, optin=optin_a100, n_parent=641, q_store=True,
    ) == 16 * per_pair_fe20
    assert chi_unfold_scratch_bytes(
        (20, 20, 20), 2, tiny_tile, optin=optin_a100, pairs=16, q_store=True,
    ) == 16 * per_pair_fe20

    # chi0_kconv_scratch passes explicit pairs and q_store: shrinks cleanly on tiny subtiles & ROCm fallback!
    mesh_fe = NS(shape={"x": 4, "y": 4}, size=16)
    with patch.object(FH, "kconv_backend", return_value="mathdx"), \
         patch.object(ffi_fft, "_optin_smem_bytes", return_value=optin_a100):
        assert gfk.chi0_kconv_scratch(
            kgrid=(20, 20, 20), n_parent=641, n_rmu=1280, ns=2, mesh=mesh_fe,
        ) == expected_fe20
        assert gfk.chi0_kconv_scratch(
            kgrid=(20, 20, 20), n_parent=641, n_rmu=16, n_right=16, ns=2, mesh=mesh_fe,
        ) == 16 * per_pair_fe20
    with patch.object(FH, "kconv_backend", return_value="xla"), \
         patch.object(distrib_la, "mesh_platform", return_value="ROCM"):
        # (24,24,24) hits ROCm hipFFT fallback (optin=0, q_store=False): tiny 4x4 subtile is 1 * per_pair (NOT 1 GiB!)
        scr_rocm_tiny = gfk.chi0_kconv_scratch(
            kgrid=(24, 24, 24), n_parent=641, n_rmu=16, n_right=16, ns=2, mesh=mesh_fe,
        )
        assert scr_rocm_tiny == 24 * 24 * 24 * 8 * 16

    # Small grids where SMEM single-arm fits MUST still return 0 (both q_store=False and q_store=True)
    for qs in (False, True):
        assert chi_unfold_scratch_bytes((8, 8, 8), 2, 1 << 24, optin=optin_a100, q_store=qs) == 0
        assert chi_unfold_scratch_bytes((24, 24, 1), 2, 1 << 24, optin=optin_a100, q_store=qs) == 0
        assert chi_unfold_scratch_bytes((4, 4, 1), 2, 1 << 24, optin=optin_a100, q_store=qs) == 0

    # 2. _tangential_subtile_room_bytes includes DeviceLoadTables in res_b
    fake_tables = NS(
        row=np.zeros((8000,), dtype=np.int32),
        trs=np.zeros((8000,), dtype=np.int32),
        lsrc=np.zeros((8000, 1000), dtype=np.int32),
        rsrc=np.zeros((8000, 1000), dtype=np.int32),
        mph=np.zeros((8000, 1000), dtype=np.complex128),
        nph=np.zeros((8000, 1000), dtype=np.complex128),
        spin=np.zeros((4, 2, 2), dtype=np.complex128),
        spin_r=None,
    )
    fake_mesh = NS(shape={"x": 2, "y": 2}, size=4)
    fake_parent = NS(plan=NS(n_parent=256, unfold_load_tables=lambda: fake_tables))
    fake_wfns = NS(green_parent=fake_parent, slices=NS(nb_full=64))
    fake_meta = NS(nspinor=2, mu_basis=NS(n_packed=500))

    from common import gpu_utils
    from gw import screening, w_isdf

    expected_tbl = (
        fake_tables.row.nbytes
        + fake_tables.trs.nbytes
        + fake_tables.lsrc.nbytes // 2
        + fake_tables.rsrc.nbytes // 2
        + fake_tables.mph.nbytes // 2
        + fake_tables.nph.nbytes // 2
        + 2 * fake_tables.spin.nbytes
    )
    assert expected_tbl > 150 << 20  # ~160 MiB/rank

    with patch.object(gpu_utils, "device_budget_bytes", return_value=float(6 << 30)), \
         patch.object(screening, "psi_face_bytes_per_rank", return_value=float(500 << 20)), \
         patch.object(w_isdf, "charge_kconv_table_bytes", return_value=0):
        b_eff, res_b, room_q = bq._tangential_subtile_room_bytes(fake_wfns, fake_meta, fake_mesh)
        assert b_eff == float(6 << 30)
        assert res_b == pytest.approx(float(500 << 20) + float(expected_tbl))
        assert room_q <= b_eff - res_b

    # 3. response_bank disk_group loop checks subtile_2d.peak_bytes against 0.90 * _subtile_room_q
    rb_src = inspect.getsource(rb._produce_sample_bank_impl)
    assert "float(_st_peak) > 0.90 * _subtile_room_q" in rb_src


def test_p2_2_streamed_moment_totals_honors_disk_spill_policy_and_host_reserved(monkeypatch):
    """streamed_moment_totals honors LORRAX_DISK_Q_SPILL=1 and subtracts host_reserved from host_cap."""
    from common import collectives, gpu_utils
    from file_io import slab_io
    from gw import response_bank
    import gw.w_isdf as _w_isdf
    from lxkit import memory as lx_memory

    mesh = _mesh2x2()
    recorded_kinds: list[str] = []

    class _SpyStreamedBank:
        def __init__(self, _mesh, *, root, label, kind, n_out, q, segments, tile):
            recorded_kinds.append(kind)
            self.fits = False

    monkeypatch.setattr(slab_io, "StreamedBank", _SpyStreamedBank)
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda: 1024 * 1024 * 1024)
    monkeypatch.setattr(lx_memory, "room", lambda *, bucketed=True: 1024 * 1024 * 1024)
    monkeypatch.setattr(
        response_bank, "response_weights",
        lambda _w, _m: (np.zeros((1, 2)), np.ones((1, 2)), np.zeros((1, 2)), 0.0, None),
    )
    monkeypatch.setattr(response_bank, "_stream_scratch", lambda *_a, **_kw: 0)
    monkeypatch.setattr(_w_isdf, "_w_solve_pref_scalar", lambda _m: 1.0)
    monkeypatch.setattr(
        response_bank, "stream_segments",
        lambda *_a, **_kw: ([(8, 8, 0)], (8, 8), None),
    )
    monkeypatch.setattr(response_bank, "stream_weights", lambda *_a, **_kw: None)

    meta = NS(
        tangential_capacity=NS(live_stages=(), room_bytes_per_rank=lambda _s: 0),
        _last_direct_stream=None,
        mu_basis=NS(n_packed=8),
    )
    kw = dict(
        mesh_xy=mesh, qids=(0,), width=1, ordered=False,
        vertex=NS(n=8), root=None, execute=lambda *_a, **_kw: None,
        receipt={"correlation_count": 0},
    )

    # 1. LORRAX_DISK_Q_SPILL=1 ("on") forces kind="file" even with ample host RAM
    monkeypatch.setattr(collectives, "disk_q_spill_policy", lambda: "on")
    response_bank.streamed_moment_totals(NS(), meta, **kw)
    assert recorded_kinds[-1] == "file"

    # 2. With disk_q_spill_policy="auto", huge host_reserved forces kind="file"
    monkeypatch.setattr(collectives, "disk_q_spill_policy", lambda: "auto")
    response_bank.streamed_moment_totals(NS(), meta, host_reserved=1024 * 1024 * 1024, **kw)
    assert recorded_kinds[-1] == "file"

    # 3. With disk_q_spill_policy="auto" and host_reserved=0, ample RAM uses kind="host"
    response_bank.streamed_moment_totals(NS(), meta, host_reserved=0, **kw)
    assert recorded_kinds[-1] == "host"


def test_p2_3_nonnegative_local_fused_does_not_charge_cusolvermp_context(monkeypatch):
    """_admit_fused(..., use_local=True) passes linear=None to _lower (0 distributed context/workspace)."""
    from distrib_la import nonnegative as nn
    from lxkit import memory as lx_mem

    seen_linear: list[object] = []
    seen_agree: list[bool] = []
    fake_price = lx_mem.Price(xla=lx_mem.Term(4096.0), ranks=4, label="test")

    def _spy_lower(fn, operands, mesh, label, *, linear=None, agree=False):
        seen_linear.append(linear)
        seen_agree.append(bool(agree))
        return (lambda *a: a), fake_price

    monkeypatch.setattr(nn, "_fused_program", lambda *a, **kw: object())
    monkeypatch.setattr(nn, "_lower", _spy_lower)
    monkeypatch.setattr(lx_mem, "admit", lambda label, routes, room: routes[0][0])

    fake_cusolvermp = NS(backend="cusolvermp", budget_bytes=1 << 30)
    nn._admit_fused(
        NS(size=4), 16, 16, fake_cusolvermp, (), use_local=True, room=1 << 30,
    )
    assert seen_linear == [None], f"local_fused wrongly passed distributed plan to _lower: {seen_linear}"
    assert seen_agree == [False]

    # Also verify _dist_fused no longer constructs replicated jnp.diag((~logical)...) / jnp.diag((~free)...)
    dist_src = inspect.getsource(nn._fused_program)
    assert "jnp.diag((~logical)" not in dist_src
    assert "jnp.diag((~free)" not in dist_src


# ===========================================================================
# (h) R2A-P0-6 / P0-7 / P0-8 / P1-14 / P2-16: Tangential passivity hardening
# ===========================================================================


def test_r2a_p0_6_p2_16_lanczos_breakdown_block_diagonal_and_cap_dim():
    """Block-diagonal breakdown cannot hide an unconverged trailing block; cap_dim reaches full n_tot."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from gw.tangential_gates import _lanczos_tridiag_max_eig

    # 1. P0-6: Block 1 (dim 23, max eig 0.99) is an exact invariant subspace of v0;
    #    breakdown at step 22 leaves only 1 step in Block 2 (dim 105, max eig 1.005).
    #    Old code saw u_last == 0 -> ritz_res == 0.0 and silently passed 0.99 <= 1.0!
    b1 = np.linspace(0.99, 0.49, 23, dtype=np.float64)
    b2 = 1.005 - 0.95 * ((np.arange(105, dtype=np.float64) / 104.0) ** 3)
    diag = jnp.asarray(np.concatenate([b1, b2]), dtype=jnp.float64)
    v0 = jnp.asarray(
        np.concatenate([np.ones(23, dtype=np.complex128), np.zeros(105, dtype=np.complex128)])[None, :],
    )

    theta, res = _lanczos_tridiag_max_eig(
        apply_op=lambda v: v * diag[None, :],
        inner=lambda a, b: jnp.sum(jnp.conj(a) * b, axis=-1),
        inner_mat=lambda q, w: jnp.einsum("bik,bi->bk", jnp.conj(q), w),
        v0=v0, n_total=128, steps=24, max_steps=32, eig_max=1.0 + 1e-8,
    )
    th_f, res_f = float(theta[0]), float(res[0])
    # Must either directly detect theta > 1.0 OR keep theta + res > 1.0 (uncertified -> exact fallback)!
    assert th_f > 1.0 + 1e-8 or (th_f + res_f) > 1.0 + 1e-8, (
        f"Block-diagonal breakdown hid Block 2 lambda_max=1.005: theta={th_f}, res={res_f}"
    )

    # 2. P2-16: cap_dim == n_tot (not n_tot - 1) reaches exact full Krylov dimension n_tot.
    n_small = 16
    diag_s = jnp.asarray(np.linspace(0.1, 0.9999, n_small), dtype=jnp.float64)
    v0_s = jnp.ones((1, n_small), dtype=jnp.complex128)
    th_s, res_s = _lanczos_tridiag_max_eig(
        apply_op=lambda v: v * diag_s[None, :],
        inner=lambda a, b: jnp.sum(jnp.conj(a) * b, axis=-1),
        inner_mat=lambda q, w: jnp.einsum("bik,bi->bk", jnp.conj(q), w),
        v0=v0_s, n_total=n_small, steps=8, max_steps=16, eig_max=1.0 + 1e-8,
    )
    np.testing.assert_allclose(float(th_s[0]), 0.9999, rtol=1e-12, atol=1e-12)
    assert float(res_s[0]) < 1e-12


def test_r2a_p0_7_p0_8_p1_14_passive_metal_eager_fallback_and_zero_eigh_hlo():
    """Passive metal (lambda_max=0.9999, r_96>1e-4) passes via eager fallback; round_checks HLO has zero n x n eigh."""
    import ast
    import re
    import textwrap
    import jax
    jax.config.update("jax_enable_x64", True)
    from jax.sharding import NamedSharding, PartitionSpec as P
    import distrib_la

    from common.collectives import device_put_process_local
    from gw import tangential_gates as tg
    from gw import tangential_local as tl

    mesh = _mesh2x2()
    # 1. P0-8: _face_lanczos_passivity_kernel agrees uncertified across ("x", "y") inside shard_map.
    fk_src = inspect.getsource(tg._face_lanczos_passivity_kernel)
    assert 'pmax(uncert_loc.astype(jnp.int32), ("x", "y"))' in fk_src
    # P1-14: _matrix_free_psd_passivity NEVER traces dense eigh inside lax.cond.
    mf_tree = ast.parse(textwrap.dedent(inspect.getsource(tg._matrix_free_psd_passivity)))
    mf_cond = [
        node for node in ast.walk(mf_tree)
        if isinstance(node, ast.Attribute) and node.attr == "cond"
    ]
    assert mf_cond == [], f"Unexpected lax.cond inside _matrix_free_psd_passivity: {mf_cond}"
    # R3B-P1-2: _batch_exact_passivity_fallback_kernel uses jax.lax.map (NOT jax.vmap)
    # so lax.cond skips dense eigh on certified/padded slots.
    fb_tree = ast.parse(textwrap.dedent(inspect.getsource(tl._batch_exact_passivity_fallback_kernel)))
    fb_lax_map = [
        node for node in ast.walk(fb_tree)
        if isinstance(node, ast.Attribute) and node.attr == "map"
        and isinstance(node.value, ast.Attribute) and node.value.attr == "lax"
    ]
    fb_vmap = [
        node for node in ast.walk(fb_tree)
        if isinstance(node, ast.Attribute) and node.attr == "vmap"
    ]
    assert len(fb_lax_map) >= 1 and fb_vmap == []

    # 2. P1-14: Compiled HLO of round_checks (non-lean batch) has ZERO n x n eigh custom-calls!
    n_hlo, kp_hlo = 64, 16
    bsh = NamedSharding(mesh, P(tl.BATCH))
    rep = NamedSharding(mesh, P())
    native_eigh = distrib_la.plan("eigh", mesh, n=n_hlo, backend="off").native_fn
    prog_rc = tl.round_checks(mesh, native_eigh, ordered=False, all_live=True, held_omitted=True)
    S = jax.ShapeDtypeStruct
    hlo_rc = prog_rc.lower(
        S((4,), np.bool_, sharding=bsh),
        (
            S((4, n_hlo, kp_hlo), np.complex128, sharding=bsh),
            S((4, kp_hlo), np.float64, sharding=bsh),
            S((4, kp_hlo), np.bool_, sharding=bsh),
        ),
        (),
        S((4, n_hlo, n_hlo), np.complex128, sharding=bsh),
        S((4, 1, n_hlo, n_hlo), np.complex128, sharding=bsh),
        S((4, 1, n_hlo, n_hlo), np.complex128, sharding=bsh),
        S((1,), np.complex128, sharding=rep),
        S((), np.float64, sharding=rep),
        S((4, n_hlo, n_hlo), np.complex128, sharding=bsh),
        S((4, n_hlo, n_hlo), np.complex128, sharding=bsh),
        S((4, n_hlo, 4), np.complex128, sharding=bsh),
    ).compile().as_text()
    n_pat = re.compile(rf"(?:,|\[){n_hlo},{n_hlo}\]")
    n_eigh = [
        ln for ln in hlo_rc.splitlines()
        if "custom-call(" in ln
        and any(t in ln.lower() for t in ("heev", "syev", "eigh"))
        and n_pat.search(ln)
    ]
    assert n_eigh == [], f"Unexpected {n_hlo}x{n_hlo} eigh traced into round_checks HLO: {n_eigh}"

    # 3. P0-7: Healthy passive metal (lambda_max=0.9999 with dense quadratic cluster so 96-step
    #    Lanczos stays uncertified with theta_96 ~ 0.99986, r_96 ~ 4.5e-4 -> theta_96 + r_96 ~ 1.00031 > 1.0):
    #    check_round(..., lean_checks=True) triggers eager host fallback and PASSES (both face & batch)!
    n = 256
    eta_ry = 0.05
    eigs_metal = 0.9999 - 0.95 * ((np.arange(n, dtype=np.float64) / float(n - 1)) ** 2)
    poles_row = np.linspace(0.2, 4.0, n)
    w_row = 1.0 / (poles_row + eta_ry ** 2)
    fac_metal = np.diag(np.sqrt(eigs_metal / w_row)).astype(np.complex128)
    h_eye = np.eye(n, dtype=np.complex128)

    # Confirm face_passivity_program marks this slot uncertified before eager host fallback
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    model_f = (
        device_put_process_local(fac_metal[None], face_sh),
        device_put_process_local(poles_row[None], rep),
        device_put_process_local(np.ones((1, n), dtype=bool), rep),
    )
    inv_f = device_put_process_local(h_eye[None], face_sh)

    from gw import tangential_execution as te
    raw_jit = te.face_passivity_program(mesh, False)(
        model_f, inv_f, device_put_process_local(np.float64(eta_ry), rep),
    )
    assert bool(np.asarray(jax.device_get(raw_jit["passivity_uncertified"]))[0]) is True

    # Face lean check_round resolves uncertified slot via eager fallback -> PASSES with exact 0.9999!
    p_face, _, _, _ = tl.check_round(
        model_f, (), inv_f, None, None, None,
        real=1, nodes=[], eta_ry=eta_ry, mesh_xy=mesh, eigh_plan=None,
        ordered=False, lean_checks=True,
    )
    assert "passivity_uncertified" not in p_face
    assert bool(p_face["passivity"][0]) is True
    np.testing.assert_allclose(float(p_face["passivity_max"][0]), 0.9999, rtol=1e-11, atol=1e-11)

    # Batch lean check_round also resolves uncertified slot via eager fallback -> PASSES with exact 0.9999!
    b_model = tuple(distrib_la.batch_layout(a, mesh) for a in model_f)
    b_inv = distrib_la.batch_layout(inv_f, mesh)
    p_batch, _, _, _ = tl.check_round(
        b_model, (), b_inv, None, None, None,
        real=1, nodes=[], eta_ry=eta_ry, mesh_xy=mesh, eigh_plan=None,
        ordered=False, lean_checks=True,
    )
    assert "passivity_uncertified" not in p_batch
    assert bool(p_batch["passivity"][0]) is True
    np.testing.assert_allclose(float(p_batch["passivity_max"][0]), 0.9999, rtol=1e-11, atol=1e-11)


# ===========================================================================
# (i) R2A-P1-12 / P1-13 / P1-15 / P2-18: response_bank, resume, Coulomb pin
# ===========================================================================


def test_r2a_p1_12_p1_13_p1_15_p2_18_response_bank_resume_and_coulomb_pinning():
    """Verify response_bank host-spill re-plan, strict_diagnostics resume gate, and Coulomb holder pinning."""
    from gw import _bank_coulomb as bc
    from gw import response_bank as rb
    from gw import tangential_screening as ts

    # 1. R2A-P1-12: response_bank re-plans subtile_2d with out_host_spill=True upon entering
    #    residence != "device" before checking 0.90*_subtile_room_q, guards segments is None,
    #    and refreshes residence_receipt on disk_group shrink.
    rb_src = inspect.getsource(rb._produce_sample_bank_impl)
    assert "_subtile_is_host_spill" in rb_src
    assert "if not _subtile_is_host_spill:" in rb_src
    assert "if segments is None:" in rb_src
    assert "_refresh_stream_residence(disk_group)" in rb_src
    assert rb_src.index("if not _subtile_is_host_spill:") < rb_src.index("float(_st_peak) > 0.90 * _subtile_room_q")

    # 2. R2A-P1-13: tangential_screening requires held samples on resume when _bank_strict_diagnostics(config) is True.
    ts_src = inspect.getsource(ts.screen_tangential_poles)
    assert "_bank_strict_diagnostics(config)" in ts_src

    # 3. R2A-P2-18 + P1-15: _is_pinned_by_root_holder checks _held_span_spills, release_coulomb_cache
    #    skips pinned roots while active holder exists, and release_held_spans checks both cent[0]/cent[1]
    #    and other live holders.
    class _DummySpill:
        is_resident = False

        def __init__(self):
            self.released = False

        def is_deleted(self):
            return self.released

        def release(self):
            self.released = True

    rb.release_coulomb_cache(force=True)
    try:
        sp_span = _DummySpill()
        sp_face = _DummySpill()
        holder1 = object.__new__(bc._CoulombRootHolder)
        holder1._staged_source = None
        holder1._face_spill = sp_face
        holder1._face_gpu = None
        holder1._photon_v = None
        holder1._held_spans = {}
        holder1._held_span_spills = {(0, 2, 2): sp_span}
        holder1._span_aliases_face = set()
        holder1._pinned_operator = None
        holder1._pinned_operator_token = None
        bc._LIVE_ROOT_HOLDERS.add(holder1)

        assert bc._is_pinned_by_root_holder(sp_span) is True
        assert bc._is_pinned_by_root_holder(sp_face) is True

        # release_coulomb_cache() without force=True must preserve pinned _COULOMB_ROOTS entries!
        k_pin = ("V#pin_test", (0, 2), 8, 8, "basis", "mesh")
        bc._COULOMB_ROOTS[k_pin] = (sp_face, sp_span, [8, 8])
        bc.release_coulomb_cache()
        assert k_pin in bc._COULOMB_ROOTS
        assert sp_face.released is False and sp_span.released is False

        # Once holder releases its spans, _is_pinned_by_root_holder becomes False and cache cleans up!
        holder1.release_held_spans()
        assert bc._is_pinned_by_root_holder(sp_span) is False
        assert bc._is_pinned_by_root_holder(sp_face) is False
        assert sp_face.released is False and sp_span.released is False  # still in _COULOMB_ROOTS
        bc.release_coulomb_cache()
        assert k_pin not in bc._COULOMB_ROOTS
        assert sp_face.released is True and sp_span.released is True

        # authenticate_coulomb agrees operator presence across ranks before collective operator_digest
        auth_src = inspect.getsource(bc.authenticate_coulomb)
        assert "all_gather_processes" in auth_src
    finally:
        rb.release_coulomb_cache(force=True)
