"""Wave 37 Audit Fix Pass 1 (C1) regression tests.

Covers all 9 verified code fixes from Audits 1A & 1C:
- P0-2: ``ppm_tau_kernel.choose_sigma_subtile_plan`` disables SUMMA crossover cap for
        ``static=True`` / ``is_tangential_synth=True`` so ``(4, 4)`` never cliffs to ``32x32 R=1``.
- P0-3: ``qsgw_density.distributed_eigh_bands`` / ``_eigh_pad_sentinel_kernel`` writes strictly
        distinct spread pad-diagonal sentinels via ``shard_map`` with zero replicated ``nb_pad^2`` mask.
- P0-4: ``isdf.galerkin._weighted_gram_kernel`` / ``_loewdin_spread_pad_kernel`` / ``_loewdin``
        stamp strictly distinct positive spread pad sentinels above physical Gershgorin bound,
        compute roundoff floor & ``max|vals - 1|`` strictly on physical modes ``:nb``, and keep
        the decoupled pad block of ``inv_half`` clean.
- P1-1: ``subtile_stream.select_subtile_2d_grid`` never flips ``ht_max_area`` to ``None`` when
        ``ht < 0.70 * base_target``.
- P1-2: ``chi0_kernels.choose_chi_subtile_2d`` prices ``1.0x acc_sub`` on spill (synchronous D2H),
        ``acc_full + acc_sub`` when resident, and includes ``_direct_chunk_buf`` in ``need_1x1``.
- P1-3: ``ppm_tau_kernel._max_r_fitting`` integer binary search + min-area sort key in
        ``choose_sigma_3axis_plan``.
- P1-4: ``common.stage_plan.choose_q_batch_width`` ``max_stage_bytes < mat_bytes`` guard,
        ``choose_q_tier(..., is_cpu=True)`` unified RAM host tier, and ``w_dyson`` fallback
        using ``memory.room_or_none(bucketed=True)``.
- P2-3: ``sigma_tangential._build_tangential_lg_realizer`` fail-closed ``policy.trs_measured``
        and updated ``nq >= P`` docstrings.
- P1-9: ``tangential_directions._resolve_rep_eigh_room`` quantizes live room with ``bucketed=True``
        while preserving ``0.0`` / ``RoomExhausted`` and ``use_live_room=False``.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


@pytest.fixture(scope="module")
def mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires >= 4 host XLA devices")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _fake_mesh(px: int, py: int):
    return SimpleNamespace(shape={"x": px, "y": py}, size=px * py)


# ===========================================================================
# P0-2: static=True / is_tangential_synth=True never cliffs from (4,4) to 32x32 R=1
# ===========================================================================


@pytest.mark.parametrize("static,is_tan", [(True, False), (False, True)])
def test_p0_2_sigma_subtile_no_summa_cliff_for_static_or_tangential(static, is_tan):
    """When (4,4) fits for static or tangential synth, n_tau_eff=1 must NOT force 32x32 R=1."""
    from gw.ppm_tau_kernel import choose_sigma_subtile_plan

    # Geometry with orbit cuts (width 64) sized so n_col <= 3 exceeds 0.90*room (13.5 GB),
    # while (4,4) fits cleanly (~13.0 GB). With the old n_tau_eff=(1 if static else n_tau_eff),
    # max_c_summa=4 rejected n_col=4 (1 + 4 > 4) and slammed straight into 32x32 R=1!
    sizes = dict(
        nk=9, n_parent=5, n_w=5, n_rmu=60000, nb=20032, nb_sig=1216, ns=1,
        px=4, py=4, partner=(0 if static else 1), static=static,
    )
    cuts_64 = list(range(64, 15000, 64))
    res = choose_sigma_subtile_plan(
        analytical=True,
        sizes=sizes,
        kgrid=(3, 3, 1),
        platform="CUDA",
        base_no_poles=12.0e9,
        pole_store=1.0e9,
        budget_bytes=27.0e9,
        static=static,
        is_tangential_synth=is_tan,
        fused_w=True,
        stores_rows_in_kernel=True,
        scratch_for=lambda _nu: (lambda _r: 0),
        cuts_fn=lambda: cuts_64,
        n_tau_eff=1,
    )
    assert res is not None
    n_r, n_c = res["subtile_2d"]
    expected_grid = (7, 3) if static else (7, 4)
    assert (n_r, n_c) == expected_grid, (
        f"static={static} is_tan={is_tan} failed to select cost-optimal grid {expected_grid}: {res}"
    )
    assert res["R"] >= 256, f"static={static} is_tan={is_tan} collapsed to tiny R: {res}"


def test_p0_2_gnppm_keeps_summa_crossover_for_face_fallback():
    """Non-static pole-batch (GN-PPM) with n_tau_eff=1 still respects SUMMA crossover (returns None -> face)."""
    from gw.ppm_tau_kernel import choose_sigma_subtile_plan

    sizes = dict(
        nk=9, n_parent=5, n_w=5, n_rmu=60000, nb=20032, nb_sig=1216, ns=1,
        px=4, py=4, partner=1, static=False,
    )
    cuts_64 = list(range(64, 15000, 64))
    # Exact same geometry as above: (4,4) would fit, but n_tau_eff=1 caps (1 + n_col) <= 4
    # so GN-PPM returns None and yields to the lower-memory "face" SUMMA fallback.
    res = choose_sigma_subtile_plan(
        analytical=True,
        sizes=sizes,
        kgrid=(3, 3, 1),
        platform="CUDA",
        base_no_poles=12.0e9,
        pole_store=1.0e9,
        budget_bytes=27.0e9,
        static=False,
        is_tangential_synth=False,
        fused_w=True,
        stores_rows_in_kernel=True,
        scratch_for=lambda _nu: (lambda _r: 0),
        cuts_fn=lambda: cuts_64,
        n_tau_eff=1,
    )
    assert res is None, f"GN-PPM with n_tau_eff=1 should yield to face SUMMA fallback, got {res}"


# ===========================================================================
# P0-3: qsgw_density distinct spread pad-diagonal sentinels & zero replicated nb_pad^2 mask
# ===========================================================================


def test_p0_3_qsgw_eigh_spread_pad_sentinels_and_parity(mesh2x2):
    """_eigh_pad_sentinel_kernel stamps distinct spread pad diagonals with zero replicated mask."""
    from common.collectives import device_put_process_local, gather_to_host
    from gw import qsgw_density as qd

    src = inspect.getsource(qd.distributed_eigh_bands)
    assert "np.arange(nb_pad)" not in src
    assert "on_pad_diag" not in src

    rng = np.random.default_rng(3703)
    nk, nb, nb_pad = 3, 5, 8  # 3 pad diagonal entries: g = 5, 6, 7
    H_phys = np.zeros((nk, nb, nb), dtype=np.complex128)
    for k in range(nk):
        a = rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
        H_phys[k] = 0.5 * (a + a.conj().T)

    H_pad_np = np.zeros((nk, nb_pad, nb_pad), dtype=np.complex128)
    H_pad_np[:, :nb, :nb] = H_phys
    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    H_pad = device_put_process_local(H_pad_np, face)
    sentinel = qd._eigh_pad_sentinel(H_pad)
    sent_h = np.asarray(gather_to_host(sentinel))

    stamped = qd._eigh_pad_sentinel_kernel(mesh2x2, nb)(H_pad)
    assert stamped.sharding.is_equivalent_to(face, 3)
    stamped_h = np.asarray(gather_to_host(stamped))

    # Physical block bitwise identical; pad off-diagonals strictly zero; pad diagonals strictly spread!
    np.testing.assert_array_equal(stamped_h[:, :nb, :nb], H_phys)
    for k in range(nk):
        pad_blk = stamped_h[k, nb:, nb:]
        pad_diag = np.diag(pad_blk).real
        assert np.max(np.abs(pad_blk - np.diag(np.diag(pad_blk)))) == 0.0
        assert np.max(np.abs(stamped_h[k, :nb, nb:])) == 0.0
        assert np.max(np.abs(stamped_h[k, nb:, :nb])) == 0.0
        # Strictly increasing and strictly above physical spectrum bound sentinel[k].
        expected_diag = sent_h[k] * (1.0 + np.arange(nb, nb_pad) / float(nb_pad))
        np.testing.assert_allclose(pad_diag, expected_diag, rtol=1e-14, atol=1e-14)
        assert np.all(np.diff(pad_diag) > 0.0)
        assert pad_diag[0] > sent_h[k] and pad_diag[-1] < 2.0 * sent_h[k]

    # End-to-end distributed_eigh_bands parity with non-divisible nb=5 (padded to 8 on 2x2 mesh).
    E_got, U_got = qd.distributed_eigh_bands(
        H_phys, mesh=mesh2x2, distrib_la_backend="off", distrib_la_batched_route="batch_reshard",
    )
    E_only, U_none = qd.distributed_eigh_bands(
        H_phys, mesh=mesh2x2, distrib_la_backend="off", distrib_la_batched_route="batch_reshard",
        eigenvalues_only=True,
    )
    assert U_none is None
    E_h = np.asarray(gather_to_host(E_got))
    U_h = np.asarray(gather_to_host(U_got))
    assert E_h.shape == (nk, nb) and U_h.shape == (nk, nb, nb)
    np.testing.assert_allclose(np.asarray(gather_to_host(E_only)), E_h, rtol=1e-13, atol=1e-13)
    for k in range(nk):
        e_ref = np.linalg.eigvalsh(H_phys[k])
        np.testing.assert_allclose(E_h[k], e_ref, rtol=1e-12, atol=1e-12)
        recon = (U_h[k] * E_h[k][None, :]) @ U_h[k].conj().T
        np.testing.assert_allclose(recon, H_phys[k], rtol=1e-12, atol=1e-12)


# ===========================================================================
# P0-4: isdf.galerkin distinct spread pad-diagonal sentinels & physical-only floor/eps
# ===========================================================================


def test_p0_4_galerkin_spread_pad_sentinels_local_and_distributed(mesh2x2, monkeypatch):
    """_weighted_gram_kernel and _loewdin stamp distinct positive spread pad sentinels (never repeated 1.0)."""
    import distrib_la
    from common.collectives import device_put_process_local, gather_to_host
    from isdf import galerkin

    rng = np.random.default_rng(3704)
    face = NamedSharding(mesh2x2, P(None, "x", "y"))

    # 1. _weighted_gram produces strictly distinct spread pad diagonals when nb < nb_pad.
    nk, nb, ns, nnode = 2, 5, 1, 12  # nb=5 -> nb_pad=6 (or test nb=5, n_pad=8 directly below)
    phi_np = rng.standard_normal((nk, nb, ns, nnode)) + 1j * rng.standard_normal((nk, nb, ns, nnode))
    phi_sh = device_put_process_local(phi_np, NamedSharding(mesh2x2, P(None, None, None, "y")))
    w = rng.uniform(0.3, 1.2, size=nnode)
    g_w = galerkin._weighted_gram(phi_sh, w, mesh2x2)
    g_w_h = np.asarray(gather_to_host(g_w))
    g_ref_phys = np.einsum("kmsv,v,knsv->kmn", phi_np.conj(), w, phi_np)
    np.testing.assert_allclose(g_w_h[:, :nb, :nb], g_ref_phys, atol=1e-12)
    for k in range(nk):
        row_bound = float(np.max(np.sum(np.abs(g_ref_phys[k]), axis=-1))) + 1.0
        # Pad entry at index 5 must be ~ 2.0 * row_bound, NOT 1.0!
        assert g_w_h[k, 5, 5].real > 1.9 * row_bound

    # 2. _loewdin on multi-pad matrix (nb=5, n_pad=8 -> 3 pad entries) in BOTH local & distributed paths.
    nb_p, n_pad = 5, 8
    gram_unit_pad = np.broadcast_to(np.eye(n_pad, dtype=np.complex128), (nk, n_pad, n_pad)).copy()
    for k in range(nk):
        m = rng.standard_normal((nb_p + 3, nb_p)) + 1j * rng.standard_normal((nb_p + 3, nb_p))
        g_p = (m.conj().T @ m) / float(nb_p + 3) + 0.25 * np.eye(nb_p)
        gram_unit_pad[k, :nb_p, :nb_p] = 0.5 * (g_p + g_p.conj().T)

    # Spy on distributed eigh input to prove repeated 1.0 pad diagonals are replaced by distinct spread sentinels!
    seen_eigh_inputs: list[np.ndarray] = []
    orig_plan = distrib_la.plan

    def _spy_plan(op, mesh, **kw):
        call_kw = dict(kw)
        if call_kw.get("backend") == "distributed":
            call_kw["backend"] = "off"
            call_kw["batched_route"] = "batch_reshard"
            call_kw["budget_bytes"] = 4 << 30
        pl = orig_plan(op, mesh, **call_kw)
        if op == "eigh":
            class _PlanProxy:
                def __init__(self, inner):
                    self._inner = inner

                def batched(self, mat, *a, **k):
                    seen_eigh_inputs.append(np.asarray(gather_to_host(mat)))
                    return self._inner.batched(mat, *a, **k)

                def __getattr__(self, name):
                    return getattr(self._inner, name)

            return _PlanProxy(pl)
        return pl

    monkeypatch.setattr(distrib_la, "plan", _spy_plan)
    gram_sh = device_put_process_local(gram_unit_pad, face)

    # Local path
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
    inv_loc, eps_loc = galerkin._loewdin(gram_sh, mesh_xy=mesh2x2, n_bands=nb_p)

    # Distributed path (even when caller passed unit-padded 1.0 Gram!)
    monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
    inv_dist, eps_dist = galerkin._loewdin(gram_sh, mesh_xy=mesh2x2, n_bands=nb_p)
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)

    assert len(seen_eigh_inputs) == 1
    eigh_in = seen_eigh_inputs[0]
    for k in range(nk):
        pad_d = np.diag(eigh_in[k, nb_p:, nb_p:]).real
        assert pad_d.size == n_pad - nb_p == 3
        assert np.all(np.diff(pad_d) > 0.0), f"pad diagonals not strictly increasing: {pad_d}"
        assert len(set(np.round(pad_d, 10))) == 3
        max_phys_eig = float(np.linalg.eigvalsh(gram_unit_pad[k, :nb_p, :nb_p]).max())
        assert pad_d[0] > 2.0 * max_phys_eig

    # Exact physical G^{-1/2}, clean identity pad block, and exact physical eps (unpolluted by sentinels!)
    loc_h = np.asarray(gather_to_host(inv_loc))
    dist_h = np.asarray(gather_to_host(inv_dist))
    np.testing.assert_allclose(loc_h, dist_h, rtol=1e-12, atol=1e-12)
    assert abs(eps_loc - eps_dist) < 1e-12
    expected_eps = 0.0
    for k in range(nk):
        v_p, u_p = np.linalg.eigh(gram_unit_pad[k, :nb_p, :nb_p])
        expected_eps = max(expected_eps, float(np.max(np.abs(v_p - 1.0))))
        ref_p = (u_p * (v_p ** -0.5)[None, :]) @ u_p.conj().T
        np.testing.assert_allclose(loc_h[k, :nb_p, :nb_p], ref_p, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(loc_h[k, nb_p:, nb_p:], np.eye(n_pad - nb_p), atol=1e-12)
        np.testing.assert_allclose(loc_h[k, :nb_p, nb_p:], 0.0, atol=1e-12)
    assert abs(eps_loc - expected_eps) < 1e-12

    # Rank-deficient physical block with padding still refused cleanly!
    gram_sing = gram_unit_pad.copy()
    gram_sing[0, nb_p - 1, :nb_p] = 0.0
    gram_sing[0, :nb_p, nb_p - 1] = 0.0
    with pytest.raises(ValueError, match="not positive definite"):
        galerkin._loewdin(device_put_process_local(gram_sing, face), mesh_xy=mesh2x2, n_bands=nb_p)


# ===========================================================================
# P1-1: select_subtile_2d_grid algebraic F > 57% B headroom rule + while_loop aliasing
# ===========================================================================


def test_p1_1_select_subtile_2d_grid_headroom_regimes():
    """Verify comfortable (F <= 57% B) caps Pass 1 at 8/16 slabs while high-resident (F > 57% B) unlocks Pass 1."""
    from gw.subtile_stream import select_subtile_2d_grid

    L = 4096
    room = 100.0
    base_target = 0.90 * room  # 90.0

    # Regime 1 (F <= 57% B -> ht >= 0.70 * base_target): Pass 1 capped at 8 (or 16 for nt_eff >= 32),
    # so comfortable runs do not over-shatter to chase 84% when 0.90*room is already safe.
    ht_comfy = 0.75 * base_target  # 67.5
    sel_comfy = select_subtile_2d_grid(
        L, L, need_bytes_fn=lambda sr, sc: 640.0 * (sr / L) * (sc / L),
        room_bytes=room, safety=0.90, headroom_target_bytes=ht_comfy,
        max_slabs=32, ns=1,
    )
    assert sel_comfy is not None
    # Area 8 (4x2) gives 80 <= 90 (Pass 2) while ht_comfy=67.5 needs area 10 (> cap 8) -> falls back to area 8.
    assert sel_comfy[0] * sel_comfy[1] == 8, f"Comfortable regime over-shattered: {sel_comfy}"

    # Regime 2 (F > 57% B -> ht < 0.70 * base_target, e.g. MoS2 8x8 86.9k where Pass 2 reaches 97% B):
    # Pass 1 unlocks so peak is pulled down to <= 84% budget instead of crowding OOM territory.
    ht_tight = 0.50 * base_target  # 45.0
    sel_tight = select_subtile_2d_grid(
        L, L, need_bytes_fn=lambda sr, sc: 480.0 * (sr / L) * (sc / L),
        room_bytes=room, safety=0.90, headroom_target_bytes=ht_tight,
        max_slabs=32, ns=1,
    )
    assert sel_tight is not None
    # Area 11 (11x1) gives 43.6 <= 45.0 (hits safe 84% headroom target; area 6 would exceed ht_tight).
    assert sel_tight[0] * sel_tight[1] == 11, f"High-resident regime failed to unlock 84% headroom: {sel_tight}"


def test_subtile_kernels_use_while_loop_no_cond_on_accumulator():
    """All three 2D sub-tile kernels iterate live row windows via while_loop (no lax.cond carrying acc)."""
    import inspect
    from gw import chi0_kernels as ck
    from gw import ppm_tau_kernel as ptk

    for fn in (
        ck._get_chi_minimax_kernel_subtile_2d,
        ck._get_chi_direct_kernel_subtile_2d,
        ptk._sigma_subtile_kernel,
    ):
        src = inspect.getsource(fn)
        assert "lax.cond(hi > lo" not in src, f"{fn.__name__} must not carry accumulator through lax.cond(hi > lo)"
        assert "lax.while_loop" in src, f"{fn.__name__} must iterate live windows via lax.while_loop"


# ===========================================================================
# P1-2: chi0_kernels 1.0x acc_sub on spill, acc_full+acc_sub on resident, chunk_buf in need_1x1
# ===========================================================================


def test_p1_2_chi0_subtile_1x_acc_sub_and_direct_chunk_buf_in_1x1(monkeypatch):
    """choose_chi_subtile_2d prices 1x acc_sub (spill), acc_full+acc_sub (resident), and 1x1 chunk_buf."""
    import distrib_la
    import ffi.fft as F
    from common import fft_helpers as FH
    from gw import chi0_kernels as ck

    fake_mesh = _fake_mesh(4, 4)
    kgrid = (4, 4, 4)
    nk_in, nb_full, n_rmu, ns = 16, 40, 1024, 1
    face_shape = (nk_in, nb_full, n_rmu, ns)
    local_rows = n_rmu // 4
    orb = ((np.arange(local_rows, dtype=np.int32) // 4) * 4)[:, None] * ns + np.arange(ns, dtype=np.int32)[None, :]
    lsrc = np.broadcast_to(orb[None, None, :, :], (1, 4, local_rows, ns)).reshape(1, n_rmu * ns)
    fake_tables = SimpleNamespace(lsrc=lsrc, rsrc=lsrc)
    fake_unfold = SimpleNamespace(
        unfold_load_tables=lambda: fake_tables,
        sym_idx=np.arange(1, dtype=np.int32),
        n_sym_spatial=1,
    )

    with patch.object(distrib_la, "mesh_platform", return_value="CUDA"), \
         patch.object(F, "kconv_backend", return_value="mathdx"), \
         patch.object(FH, "kconv_backend", return_value="mathdx"):
        # 1. Spill (2.0x acc_sub + bounded D2H strip for minimax n_out>=2; 1.0x acc_sub for direct_stream)
        #    vs resident (acc_full + acc_sub) exact pricing verification.
        from gw.greens_function_kernel import chi0_kconv_scratch

        n_out, n_q_out = 8, 64
        p_spill = ck.choose_chi_subtile_2d(
            mesh_xy=fake_mesh, kgrid=kgrid, k_unfold_plan=fake_unfold,
            face_shape=face_shape, n_out=n_out, n_q_out=n_q_out,
            complex_contour=True, real_times=False, out_host_spill=True,
            budget_bytes=0.5e9, F_bytes=0.05e9, direct_stream=False,
        )
        assert p_spill is not None
        acc_sub = 16.0 * n_out * n_q_out * p_spill.S_rows * p_spill.S_cols
        psi_sub = 16.0 * nk_in * ns * nb_full * (p_spill.S_rows + p_spill.S_cols)
        rb_s = ck._chi_row_bytes_for(
            nk=64, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=n_out,
            greens=2, nu=p_spill.S_cols, n_q_out=n_q_out, direct_stream=False, q_store=False,
        )
        scr_s = float(chi0_kconv_scratch(
            kgrid=kgrid, n_parent=nk_in, n_rmu=4 * p_spill.R,
            n_right=4 * p_spill.S_cols, ns=ns, mesh=fake_mesh, q_store=False,
        ))
        d2h_strip_s = min(float(256 << 20), acc_sub)
        expected_2x = psi_sub + 2.0 * acc_sub + d2h_strip_s + float(p_spill.R) * float(rb_s) + scr_s
        assert p_spill.peak_bytes == pytest.approx(expected_2x, rel=1e-12)

        p_res = ck.choose_chi_subtile_2d(
            mesh_xy=fake_mesh, kgrid=kgrid, k_unfold_plan=fake_unfold,
            face_shape=face_shape, n_out=n_out, n_q_out=n_q_out,
            complex_contour=True, real_times=False, out_host_spill=False,
            budget_bytes=0.5e9, F_bytes=0.05e9, direct_stream=False,
        )
        assert p_res is not None
        acc_full = 16.0 * n_out * n_q_out * local_rows * local_rows
        acc_sub_r = 16.0 * n_out * n_q_out * p_res.S_rows * p_res.S_cols
        psi_sub_r = 16.0 * nk_in * ns * nb_full * (p_res.S_rows + p_res.S_cols)
        rb_r = ck._chi_row_bytes_for(
            nk=64, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=n_out,
            greens=2, nu=p_res.S_cols, n_q_out=n_q_out, direct_stream=False, q_store=False,
        )
        scr_r = float(chi0_kconv_scratch(
            kgrid=kgrid, n_parent=nk_in, n_rmu=4 * p_res.R,
            n_right=4 * p_res.S_cols, ns=ns, mesh=fake_mesh, q_store=False,
        ))
        assert p_res.peak_bytes == pytest.approx(
            psi_sub_r + acc_full + acc_sub_r + float(p_res.R) * float(rb_r) + scr_r, rel=1e-12
        )

        # 2. 1x1 gate includes _direct_chunk_buf when direct_stream=True!
        # Construct a budget where 1x1 fits WITHOUT _direct_chunk_buf, but exceeds gate_1x1 WITH it.
        from gw.subtile_stream import plan_windows
        import minimax as _minimax
        from runtime.tiles import tile_units as _tile_units

        rb_1x1 = ck._chi_row_bytes_for(
            nk=64, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=2,
            greens=2, nu=local_rows, n_q_out=64, direct_stream=True, q_store=False,
        )
        R_1x1, _ = plan_windows(local_rows, rb_1x1, lambda: list(range(4, local_rows, 4)))
        psi_1x1 = 16.0 * nk_in * ns * nb_full * (2 * local_rows)
        acc_1x1 = 16.0 * 2 * 64 * local_rows * local_rows
        scr_1x1 = float(chi0_kconv_scratch(
            kgrid=kgrid, n_parent=nk_in, n_rmu=4 * R_1x1, n_right=n_rmu, ns=ns, mesh=fake_mesh, q_store=False,
        ))
        need_no_chunk = psi_1x1 + acc_1x1 + float(R_1x1) * float(rb_1x1) + scr_1x1
        # Pick live_room slightly above need_no_chunk / 0.90 so without chunk_buf it would return None.
        room_test = need_no_chunk / 0.89
        cb = 2 * 16 * 64 * R_1x1 * local_rows
        ch = max(1, int(_tile_units(cb, int(_minimax.RESPONSE_NODE_CAPACITY), cap_bytes=ck._chi_direct_chunk_cap_bytes(room_test))))
        chunk_buf = float(ch * cb)
        assert need_no_chunk <= 0.90 * room_test < need_no_chunk + chunk_buf

        p_1x1_direct = ck.choose_chi_subtile_2d(
            mesh_xy=fake_mesh, kgrid=kgrid, k_unfold_plan=fake_unfold,
            face_shape=face_shape, n_out=2, n_q_out=64,
            complex_contour=True, real_times=False, out_host_spill=True,
            live_room_bytes=room_test, F_bytes=0.0, direct_stream=True, q_store=False,
        )
        assert p_1x1_direct is not None, "need_1x1 missed _direct_chunk_buf and wrongly returned None!"


# ===========================================================================
# P1-3: _max_r_fitting binary search + choose_sigma_3axis_plan min-area sort key
# ===========================================================================


def test_p1_3_max_r_fitting_and_3axis_sort_key():
    """_max_r_fitting finds exact integer max r; choose_sigma_3axis_plan minimizes nr*nc first."""
    from gw.ppm_tau_kernel import _max_r_fitting, choose_sigma_3axis_plan

    # Step-function scratch: jumps by 1000 above 100 pairs (s_nu=10 -> r=10 fits, r=11 fails).
    scr = lambda pairs: 100.0 if pairs <= 100 else 10_000.0
    assert _max_r_fitting(50, 10, 10.0, 200.0, scr) == 10
    assert _max_r_fitting(50, 10, 10.0, 109.0, scr) == 0   # even r=1 needs 110
    assert _max_r_fitting(50, 10, 10.0, 110.0, scr) == 1
    assert _max_r_fitting(50, 10, 10.0, 100_000.0, scr) == 50

    # Verify choose_sigma_3axis_plan uses binary search across a steep scratch cliff
    # without overshooting or forcing extra slabs.
    # For (1, 1) with s_mu=s_nu=64: full-slab scratch (4096 pairs) is huge (50 GB),
    # while r <= 16 (1024 pairs) has small scratch (0.1 GB). Binary search must pick (1,1), R=16!
    cliff_scr = lambda pairs: 0.1e9 if pairs <= 1024 else 50.0e9
    plan_cliff = choose_sigma_3axis_plan(
        nk=4, n_parent=4, n_w=4, n_mu=128, nb=16, nb_sig=8, ns=1, kmax=32,
        mesh_xy=_fake_mesh(2, 2), kgrid=(2, 2, 1), budget_bytes=2.0e9,
        scratch_fn=cliff_scr,
    )
    assert plan_cliff["slab_grid"] == (1, 1)
    assert plan_cliff["R"] == 16
    assert plan_cliff["peak_bytes"] <= 0.85 * 2.0e9

    # Verify sort key minimizes area nr * nc before |nr - nc|:
    # Asymmetric cuts where (3, 1) (area 3, |3-1|=2) fits while (2, 1)/(1, 2) do not.
    # Old sort key placed (2, 2) (area 4, |2-2|=0) ahead of (3, 1) (area 3, |3-1|=2)!
    # Make n_mu=1200 on 2x2 (L=600) with nb=10000 so psi dominates; tune budget so
    # s_mu+s_nu = 200+600 = 800 fits (3,1), while 300+600=900 does NOT fit (2,1).
    # Note (1,3) also has s_mu+s_nu=800, so tie-break picks (3,1) (smaller nc=1 < nc=3).
    mesh2 = _fake_mesh(2, 2)
    # Compute target where m_res (48 MB) + m_psi(800=128 MB) + margins <= target < m_res + m_psi(900=144 MB):
    # With budget = 223 MB -> 0.84*budget = 187.3 MB! (3,1) takes ~182 MB <= 187.3 MB; (2,1) needs >192 MB!
    plan_area = choose_sigma_3axis_plan(
        nk=1, n_parent=1, n_w=1, n_mu=1200, nb=10000, nb_sig=10, ns=1, kmax=4,
        mesh_xy=mesh2, kgrid=(1, 1, 1), budget_bytes=223e6,
        scratch_fn=lambda _p: 0.0,
    )
    assert plan_area["slab_grid"] == (3, 1), f"expected min-area (3,1) over (2,2), got {plan_area}"


# ===========================================================================
# P1-4: stage_plan max_stage_bytes guard, choose_q_tier(is_cpu=True), w_dyson live room
# ===========================================================================


def test_p1_4_stage_plan_guards_and_w_dyson_live_room(monkeypatch):
    """Verify max_stage_bytes < mat_bytes -> 1, choose_q_tier is_cpu -> host, w_dyson uses bucketed room."""
    from common import stage_plan

    mesh16 = _fake_mesh(4, 4)
    mat_bytes = 64 * 64 * 16  # 65536 B
    # Previously clamped to k=1 -> returned p=16 even when max_stage_bytes < mat_bytes!
    assert stage_plan.choose_q_batch_width(
        64, 64, mesh16, 10e9, max_stage_bytes=mat_bytes - 1,
    ) == 1
    assert stage_plan.choose_q_batch_width(
        64, 64, mesh16, 10e9, op="eigh", max_stage_bytes=0,
    ) == 1
    assert stage_plan.choose_q_batch_width(
        64, 64, _fake_mesh(1, 1), 10e9, max_stage_bytes=mat_bytes - 1,
    ) == 1
    # When max_stage_bytes >= mat_bytes, still allows batched width.
    assert stage_plan.choose_q_batch_width(
        64, 64, mesh16, 10e9, max_stage_bytes=2 * mat_bytes,
    ) >= 16

    # choose_q_tier: CPU unified RAM returns "host" instead of "disk" in auto mode; GPU default returns "disk".
    gib = 1 << 30
    assert stage_plan.choose_q_tier(
        40 * gib, room_bytes=20 * gib, host_budget_bytes=64 * gib,
        disk_policy="auto", tier_pin="auto", is_cpu=False,
    ) == "disk"
    assert stage_plan.choose_q_tier(
        40 * gib, room_bytes=20 * gib, host_budget_bytes=64 * gib,
        disk_policy="auto", tier_pin="auto", is_cpu=True,
    ) == "host"
    # Explicit overrides still win on CPU.
    assert stage_plan.choose_q_tier(
        40 * gib, room_bytes=20 * gib, host_budget_bytes=64 * gib,
        disk_policy="on", tier_pin="auto", is_cpu=True,
    ) == "disk"
    assert stage_plan.choose_q_tier(
        40 * gib, room_bytes=20 * gib, host_budget_bytes=64 * gib,
        disk_policy="auto", tier_pin="disk", is_cpu=True,
    ) == "disk"

    # plan_stage_memory forwards is_cpu=True so CPU unified RAM picks "host" over "disk"
    sp_cpu = stage_plan.plan_stage_memory(
        "screening", mesh_xy=_fake_mesh(2, 2),
        role_bytes={"W0": 40 * gib},
        entry_room_override=20 * gib, host_budget_override=64 * gib,
        is_cpu=True,
    )
    assert sp_cpu.tier_for("W0") == "host"

    # w_dyson.solve_w fallback when stage_plan is None uses memory.room_or_none(bucketed=True),
    # not blind device_budget_bytes!
    from gw import w_dyson

    src = inspect.getsource(w_dyson.solve_w)
    assert "room_or_none(bucketed=True)" in src


# ===========================================================================
# P2-3: sigma_tangential fail-closed policy.trs_measured & nq >= P docstrings
# ===========================================================================


def test_p2_3_sigma_tangential_trs_fail_closed_and_docstrings(mesh2x2, monkeypatch):
    """_build_tangential_lg_realizer fails closed when policy lacks .trs_measured; docstrings say nq >= P."""
    from gw import qgrid_symmetry
    from gw.mpa import sigma_tangential as st

    assert "nq >= P // 2" not in (st.choose_tangential_w_layout.__doc__ or "")
    assert "nq >= P" in (st.choose_tangential_w_layout.__doc__ or "")
    assert "nq >= P // 2" not in (st._tangential_memory_schedule.__doc__ or "")
    assert "nq >= P" in (st._tangential_memory_schedule.__doc__ or "")

    # Missing trs_measured must raise AttributeError instead of silently defaulting to True!
    bad_tables = {
        "certificates": {"x": {"is_local": True}, "y": {"is_local": True}},
        "policy": SimpleNamespace(kgrid=(2, 1, 1)),  # intentionally missing trs_measured
        "packed_perm": np.zeros((1, 4), dtype=np.int32),
    }
    header = {"q_irr_full_idx": np.array([0], dtype=np.int32)}
    monkeypatch.setattr(
        qgrid_symmetry, "tangential_operator_realizer",
        lambda *a, **k: SimpleNamespace(is_identity=True),
    )
    with pytest.raises(AttributeError, match="trs_measured"):
        st._build_tangential_lg_realizer(
            SimpleNamespace(), header, (0, 1), mesh_xy=mesh2x2, tables=bad_tables,
        )


# ===========================================================================
# P1-9: tangential_directions._resolve_rep_eigh_room quantizes live room with bucketed=True
# ===========================================================================


def test_p1_9_resolve_rep_eigh_room_quantized_and_exhausted(monkeypatch):
    """_resolve_rep_eigh_room queries room_or_none(bucketed=True) and preserves 0.0 / RoomExhausted."""
    from common import gpu_utils
    from gw import tangential_directions as td
    from lxkit import memory as lx_mem

    # RoomExhausted and 0.0 stay exact 0.0
    class RoomExhausted(RuntimeError):
        pass

    assert td._resolve_rep_eigh_room(RoomExhausted("oom")) == 0.0
    assert td._resolve_rep_eigh_room(0.0) == 0.0

    # Live room probe must request bucketed=True (never bucketed=False)
    calls: list[bool] = []

    def _spy_room_or_none(*, bucketed: bool = False):
        calls.append(bool(bucketed))
        return int(lx_mem.bucket(20_300_000_000)) if bucketed else 20_300_000_000

    monkeypatch.setattr(lx_mem, "room_or_none", _spy_room_or_none)
    r_live = td._resolve_rep_eigh_room(None, use_live_room=True)
    assert calls == [True]
    assert r_live == float(lx_mem.bucket(20_300_000_000))

    # Caller-supplied >= 1 GiB room is quantized to eliminate sub-GiB jitter
    r1 = td._resolve_rep_eigh_room(20.1e9)
    r2 = td._resolve_rep_eigh_room(20.4e9)
    assert r1 == r2 == float(lx_mem.bucket(int(20.1e9)))

    # use_live_room=False skips live probe and falls back to 0.5 * device_budget_bytes
    calls.clear()
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 64e9)
    assert td._resolve_rep_eigh_room(None, use_live_room=False) == 32e9
    assert calls == []
