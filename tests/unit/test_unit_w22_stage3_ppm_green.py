"""Wave 22 Stage 3 unit tests on P=4 CPU:
- Task 3A: QirrOperator.minus_q_partner bool-native local & non-local paths (no c128 upcast).
- Task 3B: Early V_q & Wci_q release + a_odd buffer donation in GN/HL-PPM fit.
- Task 3C: build_G_parents Opt D1 (skip non-antiunitary parent Gt) + Opt D2 (real-phase cond).
"""
from __future__ import annotations

import gc
import warnings
import weakref
from types import SimpleNamespace as NS

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh4() -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


def _ref_minus_q_partner_c128(op, mask, kgrid, mesh):
    """Reference legacy c128 unfold_isdf_operator implementation for exact comparison."""
    from symmetry_maps.maps import q_negation_index, unfold_isdf_operator

    q_neg = np.asarray(q_negation_index(tuple(int(v) for v in kgrid)), np.int64)
    qn = q_neg[np.asarray(op.full_rows, np.int64)]
    rows = np.asarray(op.irr_idx)[qn].astype(np.int32)
    syms = np.asarray(op.sym_idx)[qn].astype(np.int32)
    L0 = np.zeros_like(np.asarray(op.L_table, dtype=np.float64))
    field = jnp.where(mask, 1.0, 0.0).astype(jnp.complex128)
    moved = unfold_isdf_operator(
        field,
        irr_idx=rows,
        sym_idx=syms,
        sym_perm=op.sym_perm,
        L_table=L0,
        q_irr_frac=op.q_irr_frac,
        mesh_xy=mesh,
        n_sym_spatial=op.n_sym_spatial,
        trs_rule="conj",
    )
    return jnp.real(moved) > 0.5


def _ref_minus_q_partner_numpy(op, mask_host, kgrid):
    from symmetry_maps.maps import q_negation_index

    q_neg = np.asarray(q_negation_index(tuple(int(v) for v in kgrid)), np.int64)
    wanted = []
    for full in np.asarray(op.full_rows, np.int64):
        qn = q_neg[full]
        row = int(op.irr_idx[qn])
        sym = int(op.sym_idx[qn])
        p = np.asarray(op.sym_perm[sym], dtype=np.int64)
        wanted.append(mask_host[row][np.ix_(p, p)])
    return np.asarray(wanted, dtype=bool)


# ---------------------------------------------------------------------------
# Task 3A: QirrOperator.minus_q_partner bool-native path
# ---------------------------------------------------------------------------


def test_3a_minus_q_partner_packed_local_and_canonical_nonlocal_p4():
    from symmetry_maps import QirrOperator

    mesh = _mesh4()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(220301)

    # 1. Orbit-packed (shard-local on 2x2: [0..7] and [8..15] each closed under perm)
    #    Test BOTH spatial (sym=1 < n_sym_spatial=2) and antiunitary/TRS (sym=2,3 >= 2),
    #    including both same-star (-q -> same wedge row) and cross-star (-q -> different row).
    m = 16
    grid = (4, 1, 1)  # q_neg = [0, 3, 2, 1]
    id_p = np.arange(m, dtype=np.int32)
    # Spatial order-2 swap inside each half-shard
    p_sp = np.concatenate([
        np.arange(0, 8, dtype=np.int32).reshape(4, 2)[:, ::-1].ravel(),
        np.arange(8, 16, dtype=np.int32).reshape(4, 2)[:, ::-1].ravel(),
    ])
    # Antiunitary order-4 cycle inside each half-shard (non-involutive!)
    p_trs0 = np.concatenate([
        np.roll(np.arange(0, 8, dtype=np.int32), 1),
        np.roll(np.arange(8, 16, dtype=np.int32), 3),
    ])
    p_trs1 = np.concatenate([
        np.roll(np.arange(0, 8, dtype=np.int32), -2),
        np.roll(np.arange(8, 16, dtype=np.int32), 2),
    ])
    perm_local = np.stack([id_p, p_sp, p_trs0, p_trs1], axis=0)
    L_dummy = rng.integers(-1, 2, size=(4, m, 3)).astype(np.float64)
    L_dummy[0] = 0.0

    # Case 1a: same-star (-q maps wedge rows [0, 1, 2] -> [0, 1, 2] with syms [0, 2, 1])
    op_local_same = QirrOperator(
        values=jax.device_put(np.zeros((3, m, m), dtype=np.complex128), face),
        irr_idx=np.array([0, 1, 2, 1], np.int32),
        sym_idx=np.array([0, 0, 0, 2], np.int32),
        sym_perm=perm_local,
        L_table=L_dummy,
        q_irr_frac=np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        n_sym_spatial=2,
        full_rows=np.array([0, 1, 2], np.int32),
    )
    # Case 1b: cross-star (q=1 and q=3 are separate wedge rows; -q swaps rows 1 <-> 2!)
    op_local_swap = QirrOperator(
        values=jax.device_put(np.zeros((3, m, m), dtype=np.complex128), face),
        irr_idx=np.array([0, 1, 0, 2], np.int32),
        sym_idx=np.array([0, 0, 1, 0], np.int32),
        sym_perm=perm_local,
        L_table=L_dummy,
        q_irr_frac=np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.75, 0.0, 0.0]]),
        n_sym_spatial=2,
        full_rows=np.array([0, 1, 3], np.int32),
    )
    # Also a cross-star with nontrivial sym on -q (q=3 -> parent 2 with sym 3, q=1 -> parent 1 with sym 1)
    grid3 = (3, 2, 1)  # nk=6: q_neg = [0, 1, 4, 5, 2, 3]
    op_local_mix = QirrOperator(
        values=jax.device_put(np.zeros((3, m, m), dtype=np.complex128), face),
        irr_idx=np.array([0, 0, 1, 2, 2, 1], np.int32),
        sym_idx=np.array([0, 1, 0, 0, 3, 2], np.int32),
        sym_perm=perm_local,
        L_table=L_dummy,
        q_irr_frac=np.array([[0.0, 0.0, 0.0], [1 / 3, 0.0, 0.0], [1 / 3, 0.5, 0.0]]),
        n_sym_spatial=2,
        full_rows=np.array([0, 2, 3], np.int32),
    )

    for op, g in [(op_local_same, grid), (op_local_swap, grid), (op_local_mix, grid3)]:
        mask_host = rng.random((op.n_wedge, m, m)) < 0.37
        mask_dev = jax.device_put(mask_host, face)
        fn = op.minus_q_partner(g, mesh)
        jitted = jax.jit(fn)
        out_jit = jitted(mask_dev)
        out_eager = fn(mask_dev)
        ref_c128 = _ref_minus_q_partner_c128(op, mask_dev, g, mesh)
        ref_np = _ref_minus_q_partner_numpy(op, mask_host, g)

        assert out_jit.dtype == jnp.bool_ and out_eager.dtype == jnp.bool_
        assert out_jit.sharding.spec == face.spec
        np.testing.assert_array_equal(np.asarray(out_jit), ref_np)
        np.testing.assert_array_equal(np.asarray(out_eager), ref_np)
        np.testing.assert_array_equal(np.asarray(out_jit), np.asarray(ref_c128))

        # Inspect jaxpr and lowered StableHLO: ZERO complex128 casts and ZERO collectives!
        jaxpr_txt = str(jax.make_jaxpr(fn)(mask_dev))
        hlo_txt = jitted.lower(mask_dev).as_text()
        assert "complex128" not in jaxpr_txt and "complex<f64>" not in hlo_txt
        assert "all_to_all" not in jaxpr_txt and "all_to_all" not in hlo_txt
        assert "all_gather" not in jaxpr_txt and "all_gather" not in hlo_txt

    # 2. Canonical (non-local) permutations crossing BOTH X and Y shards!
    p_cross_sp = np.roll(np.arange(m, dtype=np.int32), 5)
    p_cross_trs0 = (np.arange(m, dtype=np.int32) * 7 + 3) % m  # bijection (gcd(7,16)=1)
    p_cross_trs1 = np.arange(m - 1, -1, -1, dtype=np.int32)
    perm_nonlocal = np.stack([id_p, p_cross_sp, p_cross_trs0, p_cross_trs1], axis=0)
    op_nonlocal = QirrOperator(
        values=jax.device_put(np.zeros((3, m, m), dtype=np.complex128), face),
        irr_idx=np.array([0, 0, 1, 2, 2, 1], np.int32),
        sym_idx=np.array([0, 1, 0, 0, 3, 2], np.int32),
        sym_perm=perm_nonlocal,
        L_table=L_dummy,
        q_irr_frac=np.array([[0.0, 0.0, 0.0], [1 / 3, 0.0, 0.0], [1 / 3, 0.5, 0.0]]),
        n_sym_spatial=2,
        full_rows=np.array([0, 2, 3], np.int32),
    )
    mask_nl_host = rng.random((3, m, m)) < 0.41
    mask_nl_dev = jax.device_put(mask_nl_host, face)
    fn_nl = op_nonlocal.minus_q_partner(grid3, mesh)
    jitted_nl = jax.jit(fn_nl)
    out_nl = jitted_nl(mask_nl_dev)
    out_nl_eager = fn_nl(mask_nl_dev)
    ref_nl_c128 = _ref_minus_q_partner_c128(op_nonlocal, mask_nl_dev, grid3, mesh)
    ref_nl_np = _ref_minus_q_partner_numpy(op_nonlocal, mask_nl_host, grid3)

    assert out_nl.dtype == jnp.bool_ and out_nl_eager.dtype == jnp.bool_
    assert out_nl.sharding.spec == face.spec
    np.testing.assert_array_equal(np.asarray(out_nl), ref_nl_np)
    np.testing.assert_array_equal(np.asarray(out_nl_eager), ref_nl_np)
    np.testing.assert_array_equal(np.asarray(out_nl), np.asarray(ref_nl_c128))

    jaxpr_nl = str(jax.make_jaxpr(fn_nl)(mask_nl_dev))
    hlo_nl = jitted_nl.lower(mask_nl_dev).as_text()
    assert "complex128" not in jaxpr_nl and "complex<f64>" not in hlo_nl
    assert "all_to_all" in hlo_nl

    # 3. Whole-zone shortcut
    wz_arr = jax.device_put(np.zeros((4, m, m), dtype=np.complex128), face)
    op_wz = QirrOperator.whole_zone(wz_arr)
    mask_wz_host = rng.random((4, m, m)) < 0.5
    mask_wz_dev = jax.device_put(mask_wz_host, face)
    fn_wz = op_wz.minus_q_partner(grid, mesh)
    out_wz = jax.jit(fn_wz)(mask_wz_dev)
    assert out_wz.dtype == jnp.bool_
    np.testing.assert_array_equal(np.asarray(out_wz), _ref_minus_q_partner_numpy(op_wz, mask_wz_host, grid))
    assert "complex128" not in str(jax.make_jaxpr(fn_wz)(mask_wz_dev))

    # 4. Closure metadata-only GC safety check (mirrors gate_ppm_face_ownership.py)
    def _bind():
        arr = jax.device_put(np.ones((3, m, m), dtype=np.complex128), face)
        op_tmp = QirrOperator(
            values=arr,
            irr_idx=op_local_mix.irr_idx,
            sym_idx=op_local_mix.sym_idx,
            sym_perm=op_local_mix.sym_perm,
            L_table=op_local_mix.L_table,
            q_irr_frac=op_local_mix.q_irr_frac,
            n_sym_spatial=op_local_mix.n_sym_spatial,
            full_rows=op_local_mix.full_rows,
        )
        return op_tmp.minus_q_partner(grid3, mesh), weakref.ref(arr), weakref.ref(op_tmp)

    fn_gc, w_arr, w_op = _bind()
    gc.collect()
    assert w_arr() is None and w_op() is None
    ops_in_closure = [
        c.cell_contents for c in (fn_gc.__closure__ or ())
        if isinstance(c.cell_contents, QirrOperator)
    ]
    assert len(ops_in_closure) == 1
    assert ops_in_closure[0].values is None and ops_in_closure[0].load is None


# ---------------------------------------------------------------------------
# Task 3B: Early V_q & Wci_q release + a_odd donation
# ---------------------------------------------------------------------------


def test_3b_early_v_and_wci_release_and_a_odd_donation_p4(monkeypatch):
    import gw.minimax_screening as ms
    import gw.ppm_pipeline as PP
    import gw.ppm_sigma as ps
    from symmetry_maps import QirrOperator, q_negation_index

    mesh = _mesh4()
    face = NamedSharding(mesh, P(None, "x", "y"))
    mu = 32
    nq = 4
    r = np.arange(mu)
    active = r < mu - 2
    block = active[:, None] & active[None, :]
    wc = -0.02 / (1.0 + (r[:, None] - r[None, :]) ** 2)
    omega = 0.6 + 2.8 * (r[:, None] + r[None, :]) / (2.0 * (mu - 3))
    wi = wc * omega ** 2 / (omega ** 2 + 4.0)
    odd = 1j * 0.003 / (1.0 + (r[:, None] - r[None, :]) ** 2)
    v = 0.2 * np.eye(mu)
    q_neg = np.asarray(q_negation_index((2, 2, 1)))

    def _put(mat):
        arr = np.broadcast_to(np.where(block, mat, 0.0), (nq, mu, mu)).astype(np.complex128).copy()
        return jax.device_put(arr, face)

    # 1. fit_ppm with on_v_consumed + consume_supports=True (both standard and ordered):
    #    - V_q is deleted BEFORE fit_gn_ppm_from_wc_pair runs.
    #    - Wci_q is deleted BEFORE _coarsen_gn_ppm_extreme_tails runs.
    #    - Outputs match consume_supports=False to < 1e-13.
    for ordered in (False, True):
        V_ref, W0_ref, Wp_ref = _put(v), _put(v + wc), _put(v + wi + (odd if ordered else 0.0))
        ref = ps.fit_ppm(
            W0_ref, Wp_ref, V_ref, 2j, mesh,
            n_mu_logical=mu - 2, mu_active_mask=active,
            q_neg_index=q_neg, coarsen_extreme_tails=True,
            ordered_orientations=ordered, consume_supports=False,
            print_fn=None,
        )

        V_own, W0_own, Wp_own = _put(v), _put(v + wc), _put(v + wi + (odd if ordered else 0.0))
        events: dict[str, object] = {}

        orig_fit_wc = ps.fit_gn_ppm_from_wc_pair
        orig_coarsen = ms._coarsen_gn_ppm_extreme_tails

        def spy_fit_wc(wc0, wci, *args, **kwargs):
            events["v_deleted_before_fit_wc"] = V_own.is_deleted()
            events["wci_ref"] = wci
            return orig_fit_wc(wc0, wci, *args, **kwargs)

        def spy_coarsen(*args, **kwargs):
            events["wci_deleted_before_coarsen"] = events["wci_ref"].is_deleted()
            return orig_coarsen(*args, **kwargs)

        monkeypatch.setattr(ps, "fit_gn_ppm_from_wc_pair", spy_fit_wc)
        monkeypatch.setattr(ms, "_coarsen_gn_ppm_extreme_tails", spy_coarsen)
        try:
            got = ps.fit_ppm(
                W0_own, Wp_own, V_own, 2j, mesh,
                n_mu_logical=mu - 2, mu_active_mask=active,
                q_neg_index=q_neg, coarsen_extreme_tails=True,
                ordered_orientations=ordered, consume_supports=True,
                on_v_consumed=lambda: V_own.delete() if not V_own.is_deleted() else None,
                print_fn=None,
            )
        finally:
            monkeypatch.setattr(ps, "fit_gn_ppm_from_wc_pair", orig_fit_wc)
            monkeypatch.setattr(ms, "_coarsen_gn_ppm_extreme_tails", orig_coarsen)

        assert events["v_deleted_before_fit_wc"] is True
        assert events["wci_deleted_before_coarsen"] is True
        assert V_own.is_deleted() and W0_own.is_deleted() and Wp_own.is_deleted()
        assert not got.Omega_q.is_deleted() and not got.B_q.is_deleted()
        np.testing.assert_allclose(np.asarray(got.Omega_q), np.asarray(ref.Omega_q), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(got.B_q), np.asarray(ref.B_q), rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(np.asarray(got.valid_mask_q), np.asarray(ref.valid_mask_q))
        np.testing.assert_allclose(np.asarray(got.Wc0_q), np.asarray(ref.Wc0_q), rtol=1e-13, atol=1e-13)
        if ordered:
            np.testing.assert_allclose(
                np.asarray(got.B_odd_q), np.asarray(ref.B_odd_q), rtol=1e-13, atol=1e-13)

    # 2. _gn_ppm_odd_residue donates a_odd in-place with zero donation warnings
    a_odd_host = (0.01j * np.broadcast_to(odd, (nq, mu, mu))).astype(np.complex128).copy()
    om_host = np.broadcast_to(np.where(block, omega, 0.0), (nq, mu, mu)).astype(np.float64).copy()
    a_odd_dev = jax.device_put(a_odd_host, face)
    om_dev = jax.device_put(om_host, face)
    z_dev = jnp.asarray(2j, dtype=jnp.complex128)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        d_out = ms._gn_ppm_odd_residue(a_odd_dev, om_dev, z_dev)
        jax.block_until_ready(d_out)
    assert a_odd_dev.is_deleted(), "a_odd must be donated by _gn_ppm_odd_residue"
    donate_warns = [w for w in caught if "donated" in str(w.message).lower()]
    assert not donate_warns, f"unexpected donation warning: {donate_warns}"
    expected_d = np.where(om_host > 0.0, (1j * a_odd_host) * (4.0 + om_host ** 2) / 4.0, 0.0)
    np.testing.assert_allclose(np.asarray(d_out), expected_d, rtol=1e-13, atol=1e-13)

    # 3. compute_ppm_sigma_pipeline HL-PPM non-wedge unfold deletes original wedge W0/Wp
    #    and releases V_q early BEFORE fit_gn_ppm_from_wc_pair runs.
    m_w = 12
    grid_w = (3, 1, 1)
    perm_w = np.stack([
        np.arange(m_w, dtype=np.int32),
        np.arange(m_w, dtype=np.int32).reshape(-1, 2)[:, ::-1].ravel(),
    ])
    tables_w = dict(
        irr_idx=np.array([0, 1, 1], np.int32),
        sym_idx=np.array([0, 0, 1], np.int32),
        sym_perm=perm_w,
        L_table=np.zeros((2, m_w, 3)),
        q_irr_frac=np.array([[0.0, 0.0, 0.0], [1 / 3, 0.0, 0.0]]),
        n_sym_spatial=1,
        full_rows=np.array([0, 1], np.int32),
    )
    rw = np.arange(m_w)
    wc_w = -0.02 / (1.0 + (rw[:, None] - rw[None, :]) ** 2)
    om_w = 0.8 + (rw[:, None] + rw[None, :]) / 20.0
    # Real probe Omega=3.0 Ry for HL-PPM: Wc(Omega) = Wc(0) * om^2 / (om^2 - Omega^2)
    wi_hl = wc_w * om_w ** 2 / (om_w ** 2 - 9.0)
    v_w = 0.2 * np.eye(m_w)
    put_w = lambda a: jax.device_put(np.broadcast_to(a, (2, m_w, m_w)).astype(np.complex128).copy(), face)
    V_w_arr, W0_w_arr, Wp_w_arr = put_w(v_w), put_w(v_w + wc_w), put_w(v_w + wi_hl)
    V_op_w = QirrOperator(values=V_w_arr, **tables_w)
    W0_op_w = QirrOperator(values=W0_w_arr, **tables_w)
    Wp_op_w = QirrOperator(values=Wp_w_arr, **tables_w)

    hl_events: dict[str, bool] = {}
    orig_fit_wc2 = ps.fit_gn_ppm_from_wc_pair

    def spy_hl_fit_wc(*args, **kwargs):
        hl_events["orig_w0_deleted"] = W0_w_arr.is_deleted()
        hl_events["orig_wp_deleted"] = Wp_w_arr.is_deleted()
        hl_events["v_deleted"] = V_w_arr.is_deleted()
        return orig_fit_wc2(*args, **kwargs)

    plan_stub = NS(enabled=False, n_brackets=1, bounds=((0, 4),), counts=(4,))
    monkeypatch.setattr(ps, "fit_gn_ppm_from_wc_pair", spy_hl_fit_wc)
    monkeypatch.setattr(PP, "plan_sigma_band_brackets", lambda *a, **k: plan_stub)
    monkeypatch.setattr(PP, "band_count_point", lambda a, i: a[i])
    monkeypatch.setattr(PP, "_fit_head_correction", lambda *a, **k: None)
    monkeypatch.setattr(PP, "_compute_analytic_head_diag", lambda *a, **k: None)
    monkeypatch.setattr(
        PP, "compute_sigma_c_ppm_omega_grid",
        lambda *a, **k: ps.SigmaOmegaResult(np.zeros((1, 1, 1, 1)), band_axis=None, efermi_ry=0.0),
    )

    meta_hl = NS(kgrid=grid_w, n_rmu=m_w, mu_solve_extent=m_w, mu_active_mask=np.ones(m_w, bool))
    cfg_hl = NS(
        do_screened=True, compute_mode=NS(ppm_model="hl", value="hl_ppm"),
        ppm=NS(omega_p=3.0, fallback_omega=2.0),
        debug=NS(sigma_omega_grid_debug=True, sigma_freq_debug_output=False),
        omega_grid_ry=np.array([0.2]), sigma=None, mpa=None,
        screening=NS(diagrams="w_rpa"), sc_coarse_windows_ev=None,
    )
    release_calls = []
    with PP.release_v_after_fit(
        lambda: (release_calls.append(1), V_w_arr.delete() if not V_w_arr.is_deleted() else None)
    ):
        PP.compute_ppm_sigma_pipeline(
            wfns=NS(), V_q=V_op_w, W_static_q=W0_op_w, W_probe_q=Wp_op_w,
            quad=NS(node_count=3), config=cfg_hl, meta=meta_hl, mesh_xy=mesh,
            head_resolver=None, band_slices=None, wfn=NS(num_electrons=2),
            sym=NS(trs_allowed=True), consume_screening=True,
            print_fn=lambda *a: None,
        )
    assert hl_events == dict(orig_w0_deleted=True, orig_wp_deleted=True, v_deleted=True)
    assert len(release_calls) == 1


# ---------------------------------------------------------------------------
# Task 3C: build_G_parents Opt D1 + Opt D2
# ---------------------------------------------------------------------------


def _make_antiunitary_plan_with_gamma(mesh, ns=1):
    """Build a P=4 CentroidKUnfoldPlan where parent 0 (Gamma) has NO antiunitary children
    and parents 1, 2 DO have antiunitary children."""
    from common.grouped_layout import build_square_grouped_shard_layout
    from gw.centroid_k_unfold import CentroidKUnfoldPlan

    rng = np.random.default_rng(220303 + ns)
    nk = 6
    labels = np.arange(16) // 2
    layout = build_square_grouped_shard_layout(labels, (2, 2))
    mu = layout.axis.n_padded
    canonical = np.tile(np.arange(16), (4, 1))
    for i in range(0, 16, 2):
        canonical[1:, i:i + 2] = [i + 1, i]
    perm = layout.axis.pack_permutations_host(canonical)
    wraps = rng.integers(-1, 2, (4, mu, 3)).astype(np.float64)
    wraps[0] = 0.0
    wraps[:, ~layout.axis.active_mask] = 0.0
    # Parent 0 (Gamma): rows k=0 (sym=0), k=3 (sym=1) -> BOTH spatial (< n_sym_spatial=2)
    # Parent 1: k=1 (sym=0), k=4 (sym=2 >= 2 -> antiunitary!)
    # Parent 2: k=2 (sym=0), k=5 (sym=3 >= 2 -> antiunitary!)
    irr = np.array([0, 1, 2, 0, 1, 2], np.int32)
    sym = np.array([0, 0, 0, 1, 2, 3], np.int32)
    spin = np.broadcast_to(np.eye(ns, dtype=np.complex128), (nk, ns, ns)).copy()
    plan = CentroidKUnfoldPlan(
        mesh, layout, irr, sym, perm, wraps,
        np.array([[0.0, 0.0, 0.0], [1 / 3, 0.0, 0.0], [0.0, 0.5, 0.0]]),
        spin, n_sym_spatial=2, nspinor=ns,
    )
    return plan, mu, rng


def test_3c_build_G_parents_opt_d1_and_opt_d2_p4():
    from distrib_la import gemm_plan
    from gw.greens_function_kernel import (
        _antiunitary_parent_mask,
        build_G_parents,
        green_right_operand,
    )

    mesh = _mesh4()
    plan, mu, rng = _make_antiunitary_plan_with_gamma(mesh, ns=2)
    n_parent, ns, nb = plan.n_parent, 2, 16
    assert np.array_equal(_antiunitary_parent_mask(plan, n_parent), np.array([False, True, True]))

    psi = (
        rng.normal(size=(n_parent, ns, mu, nb)) + 1j * rng.normal(size=(n_parent, ns, mu, nb))
    ) / np.sqrt(nb * mu)
    # Layout='axis': psi_mun is P(None, None, 'x', None), psi_nmu is P(None, None, None, 'y')
    psi_mun_ax = jax.device_put(psi, NamedSharding(mesh, P(None, None, "x", None)))
    psi_nmu_ax = jax.device_put(
        psi.transpose(0, 3, 1, 2), NamedSharding(mesh, P(None, None, None, "y")))
    right_ax = green_right_operand(psi_nmu_ax)

    gm_active = gemm_plan(
        mesh, m=mu * ns, k=nb, n=mu * ns, nq=n_parent,
        dtype=jnp.complex128, layout="axis", enable_active_range=True, warmup=False,
    )
    gm_no_active = gemm_plan(
        mesh, m=mu * ns, k=nb, n=mu * ns, nq=n_parent,
        dtype=jnp.complex128, layout="axis", enable_active_range=False, warmup=False,
    )

    # Complex phases AND purely real (complex128 dtype, Im==0) phases
    w_complex = np.exp((-0.2 - 0.7j) * np.linspace(-1.0, 1.0, nb)[None, :]
                       * (1.0 + 0.1 * np.arange(n_parent)[:, None]))
    w_real = np.exp(-0.4 * np.linspace(0.1, 1.5, nb)[None, :]
                    * (1.0 + 0.1 * np.arange(n_parent)[:, None])).astype(np.complex128)
    assert np.all(np.imag(w_real) == 0.0)

    def _ref_G_Gt(w_np, lo_np, hi_np):
        nb_w = w_np.shape[-1]
        idx = np.arange(nb_w)[None, :]
        mask = (idx >= lo_np[:, None]) & (idx < hi_np[:, None])
        wm = np.where(mask, w_np, 0.0)
        G_ref = np.einsum("pamb,pb,pcnb->pmanc", psi[..., :nb_w], wm, psi[..., :nb_w].conj())
        Gt_ref = np.einsum("pamb,pb,pcnb->pmanc", psi[..., :nb_w].conj(), wm, psi[..., :nb_w])
        return G_ref, Gt_ref

    band_cases = [
        ("none", None, np.zeros(n_parent, int), np.full(n_parent, nb, int)),
        ("scalar", (2, 11), np.full(n_parent, 2, int), np.full(n_parent, 11, int)),
        ("per_parent", (np.array([1, 3, 2], np.int32), np.array([10, 14, 9], np.int32)),
         np.array([1, 3, 2], int), np.array([10, 14, 9], int)),
    ]

    for use_right in (True, False):
        for label, br, lo_np, hi_np in band_cases:
            @jax.jit
            def _run(w_dev, lo_d=None, hi_d=None):
                br_in = None if br is None else (lo_d, hi_d)
                pg = build_G_parents(
                    psi_mun_ax, None if use_right else psi_nmu_ax,
                    phases=w_dev, layout="axis", gemm=gm_active,
                    k_unfold_plan=plan, real_weights=False,
                    band_range=br_in, right=right_ax if use_right else None,
                )
                return pg.G, pg.transpose

            lo_arg = None if br is None else jax.device_put(jnp.asarray(br[0], jnp.int32), NamedSharding(mesh, P()))
            hi_arg = None if br is None else jax.device_put(jnp.asarray(br[1], jnp.int32), NamedSharding(mesh, P()))

            # A) Complex phases -> Opt D1 skips parent 0 (exact 0.0), parents 1..2 match baseline!
            w_c_dev = jax.device_put(w_complex, NamedSharding(mesh, P()))
            G_c, Gt_c = _run(w_c_dev, lo_arg, hi_arg)
            G_ref, Gt_ref = _ref_G_Gt(w_complex, lo_np, hi_np)
            np.testing.assert_allclose(np.asarray(G_c), G_ref, rtol=1e-13, atol=1e-13)
            # Parent 0 (Gamma) has zero antiunitary children -> exact zero (no NaN, GEMM skipped!)
            assert np.all(np.isfinite(np.asarray(Gt_c)))
            np.testing.assert_array_equal(np.asarray(Gt_c)[0], 0.0)
            # Antiunitary parents 1, 2 match reference to < 1e-13!
            np.testing.assert_allclose(np.asarray(Gt_c)[1:], Gt_ref[1:], rtol=1e-13, atol=1e-13)

            # Full unfolded operator must match baseline identically across ALL k (including Gamma!).
            full_opt = plan.unfold_operator(G_c, operator_transpose=Gt_c)
            full_ref = plan.unfold_operator(
                jax.device_put(G_ref, G_c.sharding),
                operator_transpose=jax.device_put(Gt_ref, Gt_c.sharding),
            )
            np.testing.assert_allclose(
                np.asarray(full_opt), np.asarray(full_ref), rtol=1e-13, atol=1e-13)

            # B) Purely-real complex128 phases -> Opt D2 takes conj(G) branch!
            w_r_dev = jax.device_put(w_real, NamedSharding(mesh, P()))
            G_r, Gt_r = _run(w_r_dev, lo_arg, hi_arg)
            G_r_ref, Gt_r_ref = _ref_G_Gt(w_real, lo_np, hi_np)
            np.testing.assert_allclose(np.asarray(G_r), G_r_ref, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(np.asarray(Gt_r), Gt_r_ref, rtol=1e-13, atol=1e-13)
            np.testing.assert_array_equal(np.asarray(Gt_r), np.conj(np.asarray(G_r)))

            # Verify jax.lax.cond is present in lowered HLO (Opt D2 dynamic real-phase bypass)
            hlo = _run.lower(w_c_dev, lo_arg, hi_arg).as_text()
            assert "stablehlo.if" in hlo or "cond" in str(jax.make_jaxpr(_run)(w_c_dev, lo_arg, hi_arg))

    # C) Verify Opt D2 skips the second GEMM at runtime (jax.debug.callback fires only on executed branch)!
    exec_counts: list[int] = []

    class _CountingGemm:
        def __init__(self, inner):
            self._inner = inner
            self.backend = inner.backend
            self.mesh = inner.mesh
            self.in_sharding_a = inner.in_sharding_a
            self.in_sharding_b = inner.in_sharding_b
            self.out_sharding = inner.out_sharding
            self._active_fn_with_c = inner._active_fn_with_c

        def active_range(self, *a, **kw):
            jax.debug.callback(lambda: exec_counts.append(1))
            return self._inner.active_range(*a, **kw)

        def __call__(self, *a, **kw):
            jax.debug.callback(lambda: exec_counts.append(1))
            return self._inner(*a, **kw)

    cg = _CountingGemm(gm_active)

    @jax.jit
    def _run_counted(w_dev):
        pg = build_G_parents(
            psi_mun_ax, None, phases=w_dev, layout="axis", gemm=cg,
            k_unfold_plan=plan, real_weights=False, band_range=(2, 11), right=right_ax,
        )
        return pg.G, pg.transpose

    exec_counts.clear()
    g_r_cnt, gt_r_cnt = _run_counted(jax.device_put(w_real, NamedSharding(mesh, P())))
    jax.block_until_ready((g_r_cnt, gt_r_cnt))
    assert len(exec_counts) == 1, f"expected 1 runtime GEMM on real phases, got {len(exec_counts)}"
    np.testing.assert_array_equal(np.asarray(gt_r_cnt), np.conj(np.asarray(g_r_cnt)))

    exec_counts.clear()
    g_c_cnt, gt_c_cnt = _run_counted(jax.device_put(w_complex, NamedSharding(mesh, P())))
    jax.block_until_ready((g_c_cnt, gt_c_cnt))
    assert len(exec_counts) == 2, f"expected 2 runtime GEMMs on complex phases, got {len(exec_counts)}"
    np.testing.assert_array_equal(np.asarray(gt_c_cnt)[0], 0.0)

    # D) Verify carrier-padded shorter phases (n_w < nb) with Opt D1 produce zero NaNs and exact match!
    w_short = w_complex[:, :10]
    w_short_dev = jax.device_put(w_short, NamedSharding(mesh, P()))
    pg_short = build_G_parents(
        psi_mun_ax, None, phases=w_short_dev, layout="axis", gemm=gm_active,
        k_unfold_plan=plan, real_weights=False, band_range=(1, 9), right=right_ax,
    )
    G_s_ref, Gt_s_ref = _ref_G_Gt(w_short, np.full(n_parent, 1), np.full(n_parent, 9))
    np.testing.assert_allclose(np.asarray(pg_short.G), G_s_ref, rtol=1e-13, atol=1e-13)
    assert np.all(np.isfinite(np.asarray(pg_short.transpose)))
    np.testing.assert_array_equal(np.asarray(pg_short.transpose)[0], 0.0)
    np.testing.assert_allclose(np.asarray(pg_short.transpose)[1:], Gt_s_ref[1:], rtol=1e-13, atol=1e-13)

    # E) Verify enable_active_range=False gracefully bypasses Opt D1 without ValueError!
    pg_no_act = build_G_parents(
        psi_mun_ax, None, phases=jax.device_put(w_complex, NamedSharding(mesh, P())),
        layout="axis", gemm=gm_no_active, k_unfold_plan=plan, real_weights=False,
        band_range=None, right=right_ax,
    )
    G_all_ref, Gt_all_ref = _ref_G_Gt(w_complex, np.zeros(n_parent, int), np.full(n_parent, nb, int))
    np.testing.assert_allclose(np.asarray(pg_no_act.G), G_all_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(pg_no_act.transpose), Gt_all_ref, rtol=1e-13, atol=1e-13)
