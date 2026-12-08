"""Wave 21 Workstreams A & C1: Stage 1 memory, O(M) Coulomb stats, stationary F, donation & leak gates."""
from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh(p: int) -> Mesh:
    devs = np.array(jax.devices())
    if devs.size < p * p:
        pytest.skip(f"needs {p * p} devices, got {devs.size}")
    return Mesh(devs[:p * p].reshape(p, p), ("x", "y"))


def _rand_c128(rng, shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _make_qirr_op(mesh, n=128, nq=12, nq_irr=4, seed=21, sym0=0):
    from symmetry_maps import QirrOperator, QirrTables
    rng = np.random.default_rng(seed)
    face = NamedSharding(mesh, P(None, "x", "y"))
    parents = np.zeros((nq_irr, n, n), np.complex128)
    for p_i in range(nq_irr):
        a = _rand_c128(rng, (n, n))
        parents[p_i] = a @ a.conj().T
    parents[0] = parents[0].real
    perm = np.tile(np.arange(n, dtype=np.int32), (4, 1))
    perm[1] = np.roll(np.arange(n, dtype=np.int32), 7)
    perm[3] = perm[1]
    wraps = np.zeros((4, n, 3), np.int64)
    wraps[1] = rng.integers(-1, 2, (n, 3))
    wraps[3] = wraps[1]
    irr = np.zeros(nq, np.int32)
    sym = np.zeros(nq, np.int32)
    irr[1:nq_irr] = np.arange(1, nq_irr)
    for r in range(1, nq // 2 + 1):
        if r >= nq_irr:
            irr[r], sym[r] = 1 + (r % (nq_irr - 1)), 1
        irr[nq - r], sym[nq - r] = irr[r], sym[r] + 2
    if sym0 != 0:
        # Keep one identity representative row for parent 0 (at nq//2) while q=0 uses sym0.
        irr[nq // 2], sym[nq // 2] = 0, 0
        sym[0] = sym0
    qpts = rng.uniform(-0.5, 0.5, (nq_irr, 3))
    qpts[0] = 0.0
    tables = QirrTables(irr, sym, qpts, perm, wraps, 2)
    return QirrOperator.from_tables(jax.device_put(parents, face), tables)


def test_canonical_coulomb_stats_aot_is_o_of_m_and_matches_exact_totals():
    from common import sanity
    from common.collectives import gather_to_host
    from common.gpu_utils import device_budget_bytes
    from gw.gw_init import (
        _canonical_coulomb_stats,
        _canonical_coulomb_stats_program,
        _gamma_row_stats_program,
    )

    mesh = _mesh(2)
    rep = NamedSharding(mesh, P())
    n, nq = 128, 12
    M_tile = (n // 2) * (n // 2) * 16
    op = _make_qirr_op(mesh, n=n, nq=nq, nq_irr=4, seed=2101)

    # AOT memory must be O(M) (<= 5*M) regardless of nq, with scalar-only output.
    for w in (1, nq):
        prog = _canonical_coulomb_stats_program(
            op.wedge_key(), mesh, w, str(op.values.dtype), True, True)
        r = jax.device_put(np.arange(w, dtype=np.int32), rep)
        v = jax.device_put(np.ones(w, dtype=bool), rep)
        ma = prog.lower(op.values, r, r, v).compile().memory_analysis()
        assert ma.temp_size_in_bytes <= 5 * M_tile, (
            f"w={w}: temp={ma.temp_size_in_bytes} > 5*M ({5 * M_tile})")
        assert ma.output_size_in_bytes <= 64, f"unexpected matrix output: {ma.output_size_in_bytes}"

    gprog = _gamma_row_stats_program(mesh, n, True, False)
    ma_g = gprog.lower(op.values, jax.device_put(np.int32(0), rep)).compile().memory_analysis()
    assert ma_g.temp_size_in_bytes <= 4 * M_tile, (
        f"gamma herm temp={ma_g.temp_size_in_bytes} > 4*M ({4 * M_tile})")
    assert ma_g.output_size_in_bytes <= 64

    # Numerical parity: return_gamma=False vs return_gamma=True, plus non-identity q=0 row (sym_idx[0]=1)
    device_budget_bytes()
    for sym0 in (0, 1):
        op_s = _make_qirr_op(mesh, n=32, nq=12, nq_irr=4, seed=2102 + sym0, sym0=sym0)
        # Inject controlled non-Hermitian & imaginary self-negative defect on q=0 parent
        vals_np = np.asarray(gather_to_host(op_s.values)).copy()
        vals_np[0, 1, 2] += 1e-3 + 2e-3j
        op_s = op_s.with_values(jax.device_put(vals_np, op_s.values.sharding))
        full = np.asarray(gather_to_host(op_s.unfold(mesh)))
        neg = (-np.arange(12)) % 12
        exp_pair = (float(np.max(np.abs(full - np.conj(full[neg])))), float(np.max(np.abs(full))))
        exp_herm = (float(np.max(np.abs(full[0] - full[0].conj().T))), float(np.max(np.abs(full[0]))))
        exp_tr = float(np.trace(full[0]).real)
        with sanity.forced_level("warn"):
            st1, pair1, g1, tr1, h1 = _canonical_coulomb_stats(
                op_s, (12, 1, 1), return_gamma_checks=True, return_gamma=True)
            st0, pair0, g0, tr0, h0 = _canonical_coulomb_stats(
                op_s, (12, 1, 1), return_gamma_checks=True, return_gamma=False)
        assert g1 is not None and g0 is None
        assert st0 == st1 and st1[:2] == (0, 0)
        np.testing.assert_allclose(pair0, exp_pair, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(pair1, exp_pair, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(h0, exp_herm, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(h1, exp_herm, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(tr0, exp_tr, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(tr1, exp_tr, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("p", [1, 2])
def test_stationary_f_apply_matches_dense(p):
    from isdf.zeta_mubatch import _f_apply
    mesh = _mesh(p)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(2103 + p)
    Q, mu, g = 3, 12 * p, 6 * p
    F = _rand_c128(rng, (Q, mu, mu))
    Z = _rand_c128(rng, (Q, mu, g))
    out = _f_apply(mesh, jax.device_put(F, face), jax.device_put(Z, face))
    assert out.sharding.is_equivalent_to(face, 3)
    np.testing.assert_allclose(np.asarray(out), F @ Z, rtol=1e-13, atol=1e-12)


def test_covariance_nonlocal_uses_all_to_all_and_matches_literal():
    from symmetry_maps import qgrid_trs
    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    sh_x = NamedSharding(mesh, P(None, "x"))
    sh_y = NamedSharding(mesh, P(None, "y"))
    rep = NamedSharding(mesh, P())
    n = 64
    M_tile = (n // 2) * (n // 2) * 16
    rng = np.random.default_rng(2104)
    V_np = _rand_c128(rng, (4, n, n))
    V_d = jax.device_put(V_np, face)

    # Non-local permutation crossing shards on both axes
    perm = np.stack([
        np.arange(n, dtype=np.int32),
        np.roll(np.arange(n, dtype=np.int32), 19),
    ], axis=0)
    L_table = np.zeros((2, n, 3), dtype=np.int64)
    L_table[1] = rng.integers(-1, 2, (n, 3))
    q_frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.5, 0.0]])
    q_full_idx = np.array([0, 4, 2, 6], dtype=np.int64)
    sym_mats_k = np.stack([np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)], axis=0)

    got = qgrid_trs.little_group_covariance_residual(
        V_d, q_irr_frac=q_frac, q_irr_full_idx=q_full_idx,
        sym_mats_k=sym_mats_k, sym_perm=perm, L_table=L_table,
        kgrid=(2, 2, 2), n_sym_spatial=2, active_symmetry_rows=np.array([0, 1], np.int32),
    )
    ref = qgrid_trs.little_group_covariance_residual(
        V_np, q_irr_frac=q_frac, q_irr_full_idx=q_full_idx,
        sym_mats_k=sym_mats_k, sym_perm=perm, L_table=L_table,
        kgrid=(2, 2, 2), n_sym_spatial=2, active_symmetry_rows=np.array([0, 1], np.int32),
    )
    np.testing.assert_allclose(got["max_abs"], ref["max_abs"], rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(got["scale"], ref["scale"], rtol=1e-13, atol=1e-14)

    fn = qgrid_trs._covariance_residual_sharded_fn(mesh, "x", "y", is_local=False)
    compiled = fn.lower(
        V_d,
        jax.device_put(np.zeros(4, np.int32), rep),
        jax.device_put(np.tile(perm[1], (4, 1)), sh_x),
        jax.device_put(np.tile(perm[1], (4, 1)), sh_y),
        jax.device_put(np.ones((4, n), np.complex128), sh_x),
        jax.device_put(np.ones((4, n), np.complex128), sh_y),
        jax.device_put(np.zeros(4, bool), rep),
        jax.device_put(np.array([4], np.int32), rep),
    ).compile()
    assert "all-to-all" in compiled.as_text()
    assert compiled.memory_analysis().temp_size_in_bytes <= 4 * M_tile


def test_project_fixed_q_and_identity_pad_donation_aliasing():
    from isdf.core import _identity_pad_block_diagonal, _identity_pad_program
    from symmetry_maps.qgrid_trs import _project_and_stats_sharded_fn, build_qgrid_trs_policy

    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    n, nq = 64, 4
    local_bytes = nq * (n // 2) * (n // 2) * 16
    rng = np.random.default_rng(2105)
    V_np = _rand_c128(rng, (nq, n, n))

    # 1. project_fixed_q(donate=True) aliases input->output and matches non-donating output
    ps_fn = _project_and_stats_sharded_fn(mesh, "x", "y", donate=True)
    mask_d = jax.device_put(np.array([True, False, True, False]).reshape(nq, 1, 1), rep)
    ma_ps = ps_fn.lower(jax.device_put(V_np, face), mask_d).compile().memory_analysis()
    assert ma_ps.alias_size_in_bytes == local_bytes

    policy = build_qgrid_trs_policy(
        trs_measured=True,
        irr_idx_q=np.arange(8, dtype=np.int32) % nq,
        sym_idx_q=np.zeros(8, dtype=np.int32),
        q_irr_full_idx=np.array([0, 1, 2, 4], dtype=np.int32),
        kgrid=(2, 2, 2), n_sym_spatial=1,
    )
    out_keep, rem_keep = policy.project_fixed_q(
        jax.device_put(V_np, face), np.array([0, 1, 2, 4]), donate=False)
    v_don = jax.device_put(V_np, face)
    out_don, rem_don = policy.project_fixed_q(v_don, np.array([0, 1, 2, 4]), donate=True)
    np.testing.assert_array_equal(np.asarray(out_don), np.asarray(out_keep))
    assert rem_don == rem_keep

    # 2. _identity_pad_program(donate=True) aliases input->output and matches exact values
    ip_fn = _identity_pad_program(face, n, n - 4, donate=True)
    ma_ip = ip_fn.lower(jax.device_put(V_np, face)).compile().memory_analysis()
    assert ma_ip.alias_size_in_bytes == local_bytes
    got_pad = _identity_pad_block_diagonal(
        jax.device_put(V_np, face), n_rmu_logical=n - 4, mesh_xy=mesh, donate=True)
    want_pad = V_np.copy()
    for i in range(n - 4, n):
        want_pad[:, i, i] += 1.0
    np.testing.assert_array_equal(np.asarray(got_pad), want_pad)


def test_batched_eigh_scan_postprocess_parity_and_o1_temp(monkeypatch):
    from distrib_la import _cusolvermp as mp, loader

    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    n, nq, p, mb = 64, 5, 2, 16
    single_tile = (n // p) * (n // p) * 16
    rng = np.random.default_rng(2106)
    Q_raw = _rand_c128(rng, (nq, n, n))

    # Mock CUDA batched_eigh FFI to return Q_raw unchanged so we test the exact scan postprocess
    monkeypatch.setattr(loader, "has_target", lambda t, _p: t == mp._BATCHED_EIGH_TARGET)
    monkeypatch.setattr(loader, "get_lib", lambda _p: SimpleNamespace())
    monkeypatch.setattr(mp, "context_key", lambda _m, col_major=False: 99)
    monkeypatch.setattr(mp, "_validate_mesh", lambda m: (int(m.shape["x"]), int(m.shape["y"])))

    def fake_ffi_call(target, outputs, **kwargs):
        assert target == mp._BATCHED_EIGH_TARGET
        def _invoke(local_A, **attrs):
            nq_l = local_A.shape[0]
            W = jnp.zeros((nq_l, attrs["n"]), jnp.float64)
            infos = jnp.zeros((nq_l,), jnp.int32)
            return W, local_A * 1.0, infos
        return _invoke

    monkeypatch.setattr(jax.ffi, "ffi_call", fake_ffi_call)
    saved = dict(mp._JIT_CACHE)
    try:
        mp._JIT_CACHE.clear()
        for cols in (False, True):
            A_d = jax.device_put(Q_raw, face)
            _, Q_got = mp.batched_distributed_eigh(
                A_d, mesh=mesh, block=mb, side=n, _columns=cols)
            # Check compiled cache entry AOT temp is O(1 * single_tile), not O(nq * single_tile)
            jit_fn = mp._JIT_CACHE[
                ("batched_eigh", mp._mesh_key(mesh), A_d.dtype, nq, n, n, mb, mb, True, cols, 99)
            ]
            ma = jit_fn.lower(A_d).compile().memory_analysis()
            assert ma.temp_size_in_bytes <= 3 * single_tile, (
                f"_columns={cols}: temp={ma.temp_size_in_bytes} > 3*tile ({3 * single_tile})")

            # Reference via independent vmap over cyclic_to_block + transpose/ppermute
            across = tuple((r * p + c, c * p + r) for r in range(p) for c in range(p))
            def ref_local(Q_loc):
                Q_b = jax.vmap(lambda z: mp.cyclic_to_block(z, n=n, p=p, mb=mb, axis="y"))(Q_loc)
                if cols:
                    return jnp.transpose(Q_b, (0, 2, 1))
                return jax.lax.ppermute(jnp.conj(Q_b), ("x", "y"), perm=across)
            Q_ref = jax.jit(jax.shard_map(
                ref_local, mesh=mesh, in_specs=P(None, "x", "y"),
                out_specs=P(None, "x", "y"), check_vma=False))(A_d)
            np.testing.assert_array_equal(np.asarray(Q_got), np.asarray(Q_ref))
    finally:
        mp._JIT_CACHE.clear()
        mp._JIT_CACHE.update(saved)


def test_deflate_zero_rows_fast_path_and_dead_rows_parity():
    from distrib_la._result_check import deflate_zero_rows, eigh_layout
    mesh = _mesh(2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    pin = eigh_layout(mesh, 3)
    rng = np.random.default_rng(2107)
    n, nq = 16, 2
    A_dense = np.zeros((nq, n, n), np.complex128)
    for q in range(nq):
        x = _rand_c128(rng, (n, n))
        A_dense[q] = 0.5 * (x + x.conj().T)

    # Case 1: no zero rows (hits ~any(dead) early-exit branch cleanly)
    fn = jax.jit(deflate_zero_rows(jnp.linalg.eigh, constrain=pin, mesh=mesh))
    w, v = fn(jax.device_put(A_dense, face))
    for q in range(nq):
        w_ref, _ = np.linalg.eigh(A_dense[q])
        np.testing.assert_allclose(np.asarray(w[q]), w_ref, rtol=1e-12, atol=1e-12)
        vq = np.asarray(v[q])
        np.testing.assert_allclose(A_dense[q] @ vq, vq * np.asarray(w[q])[None, :], rtol=1e-11, atol=1e-11)

    # Case 2: matrix with exact zero rows and negative live eigenvalues (hits deflate + reorder)
    A_dead = A_dense.copy()
    A_dead[:, -4:, :] = 0.0
    A_dead[:, :, -4:] = 0.0
    w2, v2 = fn(jax.device_put(A_dead, face))
    for q in range(nq):
        w_ref, _ = np.linalg.eigh(A_dead[q])
        np.testing.assert_allclose(np.asarray(w2[q]), w_ref, rtol=1e-12, atol=1e-12)
        vq = np.asarray(v2[q])
        np.testing.assert_allclose(A_dead[q] @ vq, vq * np.asarray(w2[q])[None, :], rtol=1e-11, atol=1e-11)


def test_write_fresh_restart_drains_pre_unfold_when_disabled():
    from gw.gw_init import _write_fresh_restart
    from gw.restart_q_storage import (
        capture_scope,
        deposit_pre_unfold,
        peek_pre_unfold,
        take_pre_unfold,
    )

    arr = np.ones((2, 4, 4), dtype=np.complex128)
    arr_ref = weakref.ref(arr)
    band_slices = SimpleNamespace(full_range=(0, 2), b1=0, b3=2)
    meta = SimpleNamespace(nspinor=1, mu_basis=SimpleNamespace(lattice=np.eye(3)))
    with capture_scope():
        deposit_pre_unfold(
            "V_qmunu", arr, n_rmu_logical=4,
            q_irr_frac=np.zeros((2, 3)), irr_idx_q=np.array([0, 1]),
            sym_idx_q=np.array([0, 0]), sym_perm=np.arange(4)[None, :],
            L_table=np.zeros((1, 4, 3), dtype=np.int64), n_sym_spatial=1)
        del arr
        assert peek_pre_unfold("V_qmunu") is not None
        res = _write_fresh_restart(
            G0=None, V_qmunu=None, _candidate_plan=None, _to_file_order=None,
            band_slices=band_slices, basis_wfn_fingerprint_binding=None,
            centroid_indices=np.zeros((4, 3), dtype=np.int32), cfg=SimpleNamespace(),
            charge_zeta_identity_receipt=None,
            get_enk_bandrange=lambda *a, **k: (np.zeros((1, 2)), None),
            mesh_xy=None, meta=meta, print0=lambda *a, **k: None,
            resolve_restart_q_storage_for_run=lambda *a, **k: SimpleNamespace(),
            restart_tensor_writes_enabled=lambda *a, **k: False,
            sigma_parent_carrier=None, sym=None, take_pre_unfold=take_pre_unfold,
            tensors_filename="", transverse_wfn_data=None, wfn=None, wfns_transverse=None,
        )
        assert res is None
        assert peek_pre_unfold("V_qmunu") is None
        gc.collect()
        assert arr_ref() is None, "Disabled restart writer leaked pre-unfold V_qmunu capture"


def test_coulomb_on_wedge_consume_deletes_canonical_input():
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import build_square_grouped_shard_layout
    from common.gpu_utils import device_budget_bytes
    from gw.gw_init import _coulomb_on_wedge
    from runtime.padding import padded_mu_extent

    mesh = _mesh(2)
    device_budget_bytes()
    n, nq = 37, 3
    labels = np.array([0] * 25 + [1] * 6 + [2] * 6)
    layout = build_square_grouped_shard_layout(labels, (2, 2))
    basis = PackedCentroidBasis(
        mesh, layout,
        np.stack((np.arange(n), np.zeros(n), np.zeros(n)), axis=1).astype(np.int32),
        int(padded_mu_extent(n, mesh)), (n, 1, 1))
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(2108)
    canon = np.zeros((nq, basis.n_canonical, basis.n_canonical), np.complex128)
    canon[:, :n, :n] = _rand_c128(rng, (nq, n, n))
    meta = SimpleNamespace(mu_basis=basis)
    dev = jax.device_put(canon, face)
    packed = _coulomb_on_wedge(dev, q_tables=None, meta=meta, consume=True)
    assert dev.is_deleted()
    expected = basis.pack_host(basis.pack_host(canon, axis=-2), axis=-1)
    np.testing.assert_array_equal(np.asarray(packed.values), expected)


def test_contract_v_face_releases_fit_factor_before_tail_unpack(monkeypatch):
    """When consume_fit_factor=True, self.L_q is released BEFORE tail[0](V) unpack runs."""
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import build_square_grouped_shard_layout
    from common.gpu_utils import device_budget_bytes
    from isdf import zeta_mubatch as zm
    from runtime.padding import padded_axis, padded_mu_extent

    mesh = _mesh(2)
    device_budget_bytes()
    Q, n_log, ngkmax, g_tile = 2, 12, 8, 4
    labels = np.array([0] * 6 + [1] * 6)
    layout = build_square_grouped_shard_layout(labels, (2, 2))
    basis = PackedCentroidBasis(
        mesh, layout,
        np.stack((np.arange(n_log), np.zeros(n_log), np.zeros(n_log)), axis=1).astype(np.int32),
        int(padded_mu_extent(n_log, mesh)), (n_log, 1, 1))
    mu = basis.n_packed
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(2109)
    B_np = _rand_c128(rng, (Q, mu, mu))
    Z_tiles = [_rand_c128(rng, (Q, mu, g_tile)) for _ in range(ngkmax // g_tile)]
    v_tbl = rng.uniform(0.1, 2.0, (Q, ngkmax)).astype(np.complex128)

    class _FakeStore:
        def __init__(self):
            self.Q = Q
            self.Q_pad = Q
            self.mu_pad = mu
            self.g_tile = g_tile
            self.n_Gt = len(Z_tiles)
            self.g_axis = padded_axis(ngkmax, g_tile, name="g")
            self._read_layout = "face"
            self.placement = "host"
            self.t_read = 0.0
            self.mesh = mesh

        def read_tile(self, t):
            return jax.device_put(Z_tiles[t], face)

    z = object.__new__(zm.ZetaG)
    z.store = _FakeStore()
    z.mesh = mesh
    z.mu_basis = basis
    z.solver_kind = "rank_truncate"
    z.L_q = jax.device_put(B_np, face)
    z.lu_piv = None
    z.ngk_per_q = np.full(Q, ngkmax, dtype=np.int32)
    z.pending_file = None
    z.shell = None
    z.shell_slots = None

    observed_l_q_during_tail = []
    orig_tail_plan = zm._tail_plan

    def spy_tail_plan(zetas, V_list, S_list, *, q_owned):
        progs, peak = orig_tail_plan(zetas, V_list, S_list, q_owned=q_owned)
        orig_v_tail = progs[0]
        def wrapped_v_tail(V_in):
            observed_l_q_during_tail.append(z.L_q)
            return orig_v_tail(V_in) if orig_v_tail is not None else V_in
        progs[0] = wrapped_v_tail
        return progs, peak

    monkeypatch.setattr(zm, "_tail_plan", spy_tail_plan)
    monkeypatch.setattr(zm, "_read_programs", lambda st: (
        None, None, jax.ShapeDtypeStruct((Q, mu, g_tile), jnp.complex128, sharding=face), 0))
    V_out = z.contract_v(v_tbl, keep=np.zeros((Q, 1), dtype=np.int32), consume_fit_factor=True)
    assert V_out.shape == (Q, basis.n_canonical, basis.n_canonical)
    assert observed_l_q_during_tail == [None], (
        "Expected self.L_q to be retired (None) BEFORE tail[0](V) unpack executes")


def test_gslot_face_kernel_balanced_tiles_avoid_prime_cliff():
    """Balanced centroid tiling avoids prime-factor mu_t collapse and matches un-tiled DFT to 1e-12."""
    from common import psi_G_store as pgs
    from common.wfn_layout import PSI_MUNT_ACC_SPEC, PSI_NMU_ACC_SPEC

    # 1. Analytic check on CrI3 b3100 U1 dimensions: mu_pad = 14408 = 8 * 1801 (1801 prime).
    mu_pad_big, ngk_l_big, tile_bytes = 14408, 19134, 256 * 2**20
    mu_t_max = max(1, min(mu_pad_big, int(tile_bytes) // (16 * ngk_l_big)))
    n_t = (mu_pad_big + mu_t_max - 1) // mu_t_max
    mu_t_bal = (mu_pad_big + n_t - 1) // n_t
    assert mu_t_max == 876 and n_t == 17 and mu_t_bal == 848, (mu_t_max, n_t, mu_t_bal)

    # 2. Live virtual-P4 execution parity: prime-factored mu_pad = 44 (= 4 * 11) with mu_t = 16
    #    (3 tiles -> mu_tile_pad = 48, 4 inert zero-weight tail cols) vs single-tile mu_t = 44.
    mesh = _mesh(2)
    fft_grid = (8, 8, 8)
    nk, bc_w, ns, ngk_c = 2, 4, 1, 16
    mu_pad, n_rmu = 44, 42
    rng = np.random.default_rng(2026)
    psi_np = (rng.standard_normal((nk, bc_w, ns, ngk_c))
              + 1j * rng.standard_normal((nk, bc_w, ns, ngk_c))).astype(np.complex128)
    sidx_np = np.stack([rng.choice(512, size=ngk_c, replace=False).astype(np.int32)
                        for _ in range(nk)], axis=0)
    kvecs_np = np.array([[0.0, 0.0, 0.0], [0.25, -0.25, 0.0]], dtype=np.float64)
    cidx_np = np.stack([
        rng.integers(0, 8, size=n_rmu, dtype=np.int32),
        rng.integers(0, 8, size=n_rmu, dtype=np.int32),
        rng.integers(0, 8, size=n_rmu, dtype=np.int32),
    ], axis=1)

    rep = NamedSharding(mesh, P())
    psi_d = jax.device_put(psi_np, NamedSharding(mesh, P(None, ("x", "y"), None, None)))
    sidx_d = jax.device_put(sidx_np, rep)
    kvecs_d = jax.device_put(kvecs_np, rep)
    b0_d = jax.device_put(np.int32(0), rep)

    def _run(mu_t: int):
        n_tiles = (mu_pad + mu_t - 1) // mu_t
        tile_pad = n_tiles * mu_t
        r_mu = np.zeros((tile_pad, 3), dtype=np.int32)
        r_mu[:n_rmu] = cidx_np
        w_mu = np.zeros((tile_pad,), dtype=np.float64)
        w_mu[:n_rmu] = 1.0
        ay = jax.device_put(
            np.zeros((nk, bc_w, ns, mu_pad), np.complex128), NamedSharding(mesh, PSI_NMU_ACC_SPEC))
        ax = jax.device_put(
            np.zeros((nk, bc_w, ns, mu_pad), np.complex128), NamedSharding(mesh, PSI_MUNT_ACC_SPEC))
        kern = pgs._gslot_face_kernel(
            mesh, fft_grid, nk, bc_w, ns, ngk_c,
            families=((mu_pad, mu_t, ns, ns, fft_grid),), ngk_in=ngk_c)
        g_out, ay_out, ax_out = kern(
            psi_d, sidx_d, kvecs_d, b0_d,
            jax.device_put(r_mu, rep), jax.device_put(w_mu, rep), ay, ax)
        return np.asarray(g_out), np.asarray(ay_out), np.asarray(ax_out)

    g_ref, ay_ref, ax_ref = _run(mu_pad)
    g_bal, ay_bal, ax_bal = _run(16)
    np.testing.assert_allclose(g_bal, g_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ay_bal, ay_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ax_bal, ax_ref, rtol=1e-12, atol=1e-12)


def test_gslot_to_band_hartree_kernel_slices_before_all_to_all():
    """_gslot_to_band_hartree_kernel temp scales O(nb_hartree), never O(nb_total)."""
    from gw import gw_init
    from runtime.aot_memory import compiled_peak_summary

    mesh = _mesh(2)
    nk, nb_total, nb_hartree, nb_pad, ns, ngk_c, ngk_in = 2, 160, 14, 16, 2, 128, 125
    rng = np.random.default_rng(77)
    psi_np = _rand_c128(rng, (nk, nb_total, ns, ngk_c))
    psi_d = jax.device_put(psi_np, NamedSharding(mesh, P(None, None, None, ("x", "y"))))

    kern = gw_init._gslot_to_band_hartree_kernel(mesh, nb_hartree, nb_pad, ngk_in)
    compiled = kern.lower(psi_d).compile()
    summary = compiled_peak_summary(compiled, name="gslot_to_band_hartree")
    # Input is 10x larger than the Hartree slice; temp must be O(nb_pad), NOT O(nb_total).
    in_local_bytes = 16 * nk * nb_total * ns * (ngk_c // 4)
    slice_local_bytes = 16 * nk * nb_pad * ns * (ngk_c // 4)
    assert summary["temp_bytes"] <= 4 * slice_local_bytes + 4096, (summary, slice_local_bytes)
    assert summary["temp_bytes"] < in_local_bytes // 2, (summary, in_local_bytes)

    out = np.asarray(compiled(psi_d))
    want = np.zeros((nk, nb_pad, ns, ngk_in), dtype=np.complex128)
    want[:, :nb_hartree, :, :] = psi_np[:, :nb_hartree, :, :ngk_in]
    np.testing.assert_allclose(out, want, rtol=1e-12, atol=1e-12)


