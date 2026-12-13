"""Wave 23 Builder A GW surgical HBM & in-memory W0_lr unit tests on P=4 CPU:
- Task 1: W.gate 1-q streaming scan (QirrOperator.q_conjugate_pair_stats) across ALL symmetries
          (whole-zone, local/non-local crystal ops, umklapp L_table, TRS conj, non-TRS pair_transpose
          on square and rectangular meshes, host numpy, NaN propagation, _gate_w semantics).
- Task 2a: Sigma_x occupied-only sum-band slice (insulating, metallic fractional occ, 3D Gij,
           spinor ns=2, nb_sigma > nb_occ_pad, smaller jit(place) operands).
- Task 2b: sigma.exchange spills idle W_by_role entries to host across Sigma_x + Hartree and
           restores cleanly (including keep_static, exception safety, and consume_screening=False).
- Task 3: Invalid-mode static COHSEX (_compute_invalid_static_sigma & _invalid_static_coh_by_bracket)
          forces sum_layout="face" with < 1e-12 parity vs sum_layout="axis".
- Task 4: gn_ppm.fit 1-q in-place donation (Wci_q <- B_q) for TRS and non-TRS (ordered=True)
          with coarsen_extreme_tails=True, verifying full XLA aliasing and < 1e-13 parity.
- Task 5: In-memory bare LR channels (W0_lr) decoupled from tmp/zeta_q.h5 for sys_dim=2 and
          sys_dim=3, verifying < 1e-13 parity vs disk zeta_q.h5, SC multi-read reuse, and cleanup.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace as NS

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape(shape), ("x", "y"))


def _make_wfn_stub(kfrac):
    """Minimal WFN-shaped stub for SymMaps without needing QE files."""
    nk = int(kfrac.shape[0])
    return NS(
        kpoints=np.asarray(kfrac, dtype=np.float64),
        kgrid=tuple(int(v) for v in (2, 2, 1)),
        fft_grid=(2, 2, 2),
        nspin=1,
        nspinor=1,
        n_sym=1,
        sym_matrices=np.eye(3, dtype=np.int32)[None, :, :],
        sym_translations=np.zeros((1, 3), dtype=np.float64),
        bvec=np.eye(3, dtype=np.float64),
        blat=1.0,
        avec=np.eye(3, dtype=np.float64),
        alat=1.0,
        celvol=1.0,
        bdot=np.eye(3, dtype=np.float64),
        adot=np.eye(3, dtype=np.float64),
        nbands=12,
        nk=nk,
        trs_holds=True,
    )


def _build_parent_wfn_fixture(
    mesh: Mesh,
    *,
    nb_full: int = 12,
    nb_sig: int = 8,
    n_occ: int = 3,
    ns: int = 1,
    seed: int = 2301,
    occ_matrix: np.ndarray | None = None,
):
    """Build a P=4 parent-carrier Wavefunctions + Meta + V/W fixture."""
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from symmetry_maps import QirrOperator, SymMaps

    rng = np.random.default_rng(seed)
    kgrid = (2, 2, 1)
    nk = int(np.prod(kgrid))
    kfrac = np.stack(np.unravel_index(np.arange(nk), kgrid), 1) / np.asarray(kgrid, dtype=np.float64)
    sym = SymMaps(_make_wfn_stub(kfrac))
    fft_grid = (2, 2, 2)
    logical_mu = 8
    cidx = np.stack(np.unravel_index(np.arange(logical_mu), fft_grid), 1).astype(np.int32)
    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh)
    plan = build_centroid_k_unfold_plan(
        sym, cidx, fft_grid, mesh, nspinor=ns, parent_k_frac=kfrac, layout=basis.layout,
    )

    psi_raw = (
        rng.normal(size=(nk, nb_full, ns, logical_mu))
        + 1j * rng.normal(size=(nk, nb_full, ns, logical_mu))
    ) / np.sqrt(logical_mu * nb_full * ns)
    packed = basis.pack_host(psi_raw, axis=3)
    e = np.tile(np.linspace(-0.9, 1.5, nb_full), (nk, 1))
    if occ_matrix is None:
        f = np.zeros_like(e)
        f[:, :n_occ] = 1.0
    else:
        f = np.asarray(occ_matrix, dtype=np.float64)

    nmu = device_put_process_local(packed, NamedSharding(mesh, P(None, "x", None, "y")))
    mun = device_put_process_local(
        packed.transpose(0, 2, 3, 1), NamedSharding(mesh, P(None, None, "x", "y"))
    )
    enk = device_put_process_local(e, NamedSharding(mesh, P()))
    occ = device_put_process_local(f, NamedSharding(mesh, P()))
    parent = ParentGreenCarrier(nmu, mun, enk, occ, plan)
    b2 = max(1, min(n_occ, nb_sig))
    slices = BandSlices.from_band_edges(0, 0, b2, nb_sig, nb_full, b4_logical=nb_full)
    wfns = Wavefunctions(enk, occ, slices, green_parent=parent)
    meta = NS(
        kgrid=kgrid,
        nk_tot=nk,
        nb_sigma=nb_sig,
        nelec=n_occ,
        nspin=1,
        nspinor=ns,
        mu_basis=basis,
        n_rmu=logical_mu,
    )

    n_pk = basis.n_packed
    V_np = rng.normal(size=(nk, n_pk, n_pk)) + 1j * rng.normal(size=(nk, n_pk, n_pk))
    V_np = 0.5 * (V_np + np.swapaxes(V_np, -1, -2).conj())
    # Enforce q <-> -q reciprocity on V_np
    from symmetry_maps import q_negation_index
    q_neg = np.asarray(q_negation_index(kgrid), dtype=np.int64)
    V_np = 0.5 * (V_np + np.conj(V_np[q_neg]))
    V_op = QirrOperator.whole_zone(
        device_put_process_local(V_np, NamedSharding(mesh, P(None, "x", "y")))
    )
    return wfns, meta, V_op, rng


# ---------------------------------------------------------------------------
# Task 1: W.gate 1-q streaming scan across ALL symmetries
# ---------------------------------------------------------------------------


def test_task1_w_gate_1q_scan_all_symmetries_p4(monkeypatch):
    from common import sanity
    from common.collectives import device_put_process_local
    from gw.screening import ScreeningRequest, _gate_w
    from symmetry_maps import QirrOperator

    mesh = _mesh4((2, 2))
    mesh_rect = _mesh4((4, 1))
    face = NamedSharding(mesh, P(None, "x", "y"))
    face_rect = NamedSharding(mesh_rect, P(None, "x", "y"))
    rng = np.random.default_rng(23011)

    m = 16
    half = m // 2
    grid = (3, 2, 1)  # 6 full-BZ q points: q=0..5

    # Build shard-local (within [0..7] and [8..15]) AND cross-rank permutations.
    id_p = np.arange(m, dtype=np.int32)
    p_loc_sp = np.concatenate([
        np.roll(np.arange(half, dtype=np.int32), 3),
        half + np.roll(np.arange(half, dtype=np.int32), 5),
    ])
    p_loc_trs0 = np.concatenate([
        np.arange(half - 1, -1, -1, dtype=np.int32),
        half + np.roll(np.arange(half, dtype=np.int32), 2),
    ])
    p_loc_trs1 = np.concatenate([
        np.roll(np.arange(half, dtype=np.int32), 1),
        half + np.arange(half - 1, -1, -1, dtype=np.int32),
    ])
    perm_local = np.stack([id_p, p_loc_sp, p_loc_trs0, p_loc_trs1], axis=0)

    p_cross_sp = np.roll(np.arange(m, dtype=np.int32), 5)
    p_cross_trs0 = (np.arange(m, dtype=np.int32) * 7 + 3) % m
    p_cross_trs1 = np.arange(m - 1, -1, -1, dtype=np.int32)
    perm_nonlocal = np.stack([id_p, p_cross_sp, p_cross_trs0, p_cross_trs1], axis=0)

    # Non-zero integer umklapp wraps L_table (4, m, 3)
    L_tbl = rng.integers(-2, 3, size=(4, m, 3)).astype(np.float64)
    L_tbl[0] = 0.0  # identity action has zero wrap

    # 3 wedge rows mapping full-BZ q=0..5 with both spatial (sym<2) and antiunitary (sym>=2) ops
    irr_idx = np.array([0, 0, 1, 2, 2, 1], dtype=np.int32)
    sym_idx = np.array([0, 1, 0, 0, 3, 2], dtype=np.int32)
    full_rows = np.array([0, 2, 3], dtype=np.int32)
    q_irr_frac = np.array([[0.0, 0.0, 0.0], [1.0 / 3.0, 0.0, 0.0], [1.0 / 3.0, 0.5, 0.0]])

    # Non-Hermitian complex W so pair_transpose (W^T) != conj(W) is strictly tested!
    W_wedge_np = rng.normal(size=(3, m, m)) + 1j * rng.normal(size=(3, m, m))
    W_wz_np = rng.normal(size=(6, m, m)) + 1j * rng.normal(size=(6, m, m))

    # 1. Whole-zone parity + O(1-q) compiled output/temp memory check
    W_wz_dev = device_put_process_local(W_wz_np, face)
    op_wz = QirrOperator.whole_zone(W_wz_dev)
    ref_mirror_wz = np.asarray(op_wz.at_minus_q(grid, mesh))
    ref_dev_wz = float(np.max(np.abs(W_wz_np - np.conj(ref_mirror_wz))))
    ref_scale_wz = float(np.max(np.abs(W_wz_np)))
    got_dev_wz, got_scale_wz = op_wz.q_conjugate_pair_stats(grid, mesh)
    assert abs(got_dev_wz - ref_dev_wz) < 1e-14
    assert abs(got_scale_wz - ref_scale_wz) < 1e-14

    # Host numpy whole-zone fallback
    op_wz_host = QirrOperator.whole_zone(W_wz_np)
    h_dev_wz, h_scale_wz = op_wz_host.q_conjugate_pair_stats(grid, None)
    assert abs(h_dev_wz - ref_dev_wz) < 1e-14
    assert abs(h_scale_wz - ref_scale_wz) < 1e-14

    # 2. Reduced wedge across local/non-local x conj/pair_transpose x square/rectangular meshes
    cases = [
        ("local_conj_2x2", perm_local, "conj", mesh, face),
        ("nonlocal_conj_2x2", perm_nonlocal, "conj", mesh, face),
        ("local_pair_transpose_2x2", perm_local, "pair_transpose", mesh, face),
        ("nonlocal_pair_transpose_2x2", perm_nonlocal, "pair_transpose", mesh, face),
        ("nonlocal_pair_transpose_4x1", perm_nonlocal, "pair_transpose", mesh_rect, face_rect),
    ]
    for cname, perm, rule, cur_mesh, cur_sh in cases:
        W_dev = device_put_process_local(W_wedge_np, cur_sh)
        op = QirrOperator(
            values=W_dev,
            irr_idx=irr_idx,
            sym_idx=sym_idx,
            sym_perm=perm,
            L_table=L_tbl,
            q_irr_frac=q_irr_frac,
            n_sym_spatial=2,
            full_rows=full_rows,
            trs_rule=rule,
        )
        ref_mirror = np.asarray(op.at_minus_q(grid, cur_mesh))
        ref_dev = float(np.max(np.abs(W_wedge_np - np.conj(ref_mirror))))
        ref_scale = float(np.max(np.abs(W_wedge_np)))

        got_dev, got_scale = op.q_conjugate_pair_stats(grid, cur_mesh)
        assert abs(got_dev - ref_dev) < 1e-14, f"{cname}: dev {got_dev} != {ref_dev}"
        assert abs(got_scale - ref_scale) < 1e-14, f"{cname}: scale {got_scale} != {ref_scale}"

        # Host numpy fallback must also match to < 1e-14
        op_np = QirrOperator(
            values=W_wedge_np,
            irr_idx=irr_idx,
            sym_idx=sym_idx,
            sym_perm=perm,
            L_table=L_tbl,
            q_irr_frac=q_irr_frac,
            n_sym_spatial=2,
            full_rows=full_rows,
            trs_rule=rule,
        )
        np_dev, np_scale = op_np.q_conjugate_pair_stats(grid, None)
        assert abs(np_dev - ref_dev) < 1e-14, f"{cname} host: {np_dev} != {ref_dev}"
        assert abs(np_scale - ref_scale) < 1e-14, f"{cname} host: {np_scale} != {ref_scale}"

    # 3. Verify shard-local conj path emits ZERO all_to_all / all_gather and O(1-q) output!
    from symmetry_maps.unfold_load import _q_conjugate_stats_cache
    local_keys = [
        k for k in _q_conjugate_stats_cache
        if k[0] == (3, m, m) and not k[2] and k[4] and k[5] and not k[10]
    ]
    assert local_keys, "expected cached local conj stats kernel"
    local_fn = _q_conjugate_stats_cache[local_keys[0]]
    # Verify HLO has no all-to-all or all-gather on the shard-local path
    # (check via lowered text on fresh dummy operands)
    W_loc_dev = device_put_process_local(W_wedge_np, face)
    op_loc = QirrOperator(
        values=W_loc_dev,
        irr_idx=irr_idx,
        sym_idx=sym_idx,
        sym_perm=perm_local,
        L_table=L_tbl,
        q_irr_frac=q_irr_frac,
        n_sym_spatial=2,
        full_rows=full_rows,
        trs_rule="conj",
    )
    rep_sh = NamedSharding(mesh, P())
    qn = np.array([0, 5, 4], dtype=np.int32)
    rows_l = irr_idx[qn].astype(np.int32)
    syms_l = sym_idx[qn].astype(np.int32)
    used_perm_l = perm_local[syms_l]
    p_loc_x = (used_perm_l % half).astype(np.int16)
    tables_dev = (
        device_put_process_local(rows_l, rep_sh),
        device_put_process_local(q_irr_frac[rows_l], rep_sh),
        device_put_process_local(syms_l >= 2, rep_sh),
        device_put_process_local(L_tbl[syms_l].astype(np.int8), rep_sh),
        device_put_process_local(p_loc_x, rep_sh),
    )
    compiled_loc = local_fn.lower(W_loc_dev, tables_dev).compile()
    hlo_loc = compiled_loc.as_text()
    assert "all-to-all" not in hlo_loc and "all-gather" not in hlo_loc
    mem_loc = compiled_loc.memory_analysis()
    full_w_local_bytes = W_wedge_np.nbytes // 4
    # Output is 2 float64 scalars (16 bytes), NEVER a full (Q, m, m) mirror!
    assert int(mem_loc.output_size_in_bytes) < full_w_local_bytes

    # 4. NaN on a non-zero rank propagates cleanly
    W_nan = W_wz_np.copy()
    W_nan[2, m - 1, m - 1] = np.nan + 0j
    nan_dev, _ = QirrOperator.whole_zone(
        device_put_process_local(W_nan, face)
    ).q_conjugate_pair_stats(grid, mesh)
    assert not np.isfinite(nan_dev)

    # 5. _gate_w semantics: passes reciprocal W, refuses corrupted W under strict, never calls at_minus_q
    at_minus_q_calls = []
    orig_at_minus_q = QirrOperator.at_minus_q

    def _spy_at_minus_q(self, *a, **kw):
        at_minus_q_calls.append(1)
        return orig_at_minus_q(self, *a, **kw)

    monkeypatch.setattr(QirrOperator, "at_minus_q", _spy_at_minus_q)
    monkeypatch.setattr(sanity, "sanity_enabled", lambda: True)

    from symmetry_maps import q_negation_index
    qneg6 = np.asarray(q_negation_index(grid), dtype=np.int64)
    W_good_np = rng.normal(size=(6, m, m)) + 1j * rng.normal(size=(6, m, m))
    W_good_np = 0.5 * (W_good_np + np.swapaxes(W_good_np, -1, -2).conj())
    W_good_np = 0.5 * (W_good_np + np.conj(W_good_np[qneg6]))
    W_good_op = QirrOperator.whole_zone(device_put_process_local(W_good_np, face))

    req = ScreeningRequest(omega_ry=0.0 + 0.0j, role="static")
    msgs: list[str] = []
    _gate_w(W_good_op, req, mesh_xy=mesh, print_fn=msgs.append, kgrid=grid, trs_allowed=True)
    assert not at_minus_q_calls, "_gate_w must NOT call at_minus_q"

    W_bad_np = W_good_np.copy()
    W_bad_np[1, 0, 0] += 0.5j  # breaks W_q = conj(W_{-q}) while keeping q=0 Hermitian
    W_bad_op = QirrOperator.whole_zone(device_put_process_local(W_bad_np, face))
    bad_msgs: list[str] = []
    monkeypatch.setattr(sanity, "warn", lambda msg, print_fn=print: bad_msgs.append(msg))
    _gate_w(W_bad_op, req, mesh_xy=mesh, print_fn=bad_msgs.append, kgrid=grid, trs_allowed=True)
    assert not at_minus_q_calls, "_gate_w must NOT call at_minus_q on failure either"
    assert any("violates q↔−q conjugate reciprocity" in msg for msg in bad_msgs), bad_msgs


# ---------------------------------------------------------------------------
# Task 2a: Sigma_x occupied-only sum-band slice
# ---------------------------------------------------------------------------


def test_task2a_sigma_x_occupied_only_slice_p4(monkeypatch):
    from common.collectives import device_put_process_local
    from ffi import fft as F
    from gw import cohsex_sigma as CS
    from gw import subtile_stream as SS
    from lxkit import memory

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)

    # 1. Insulating spinless (ns=1): nb_full=12, n_occ=3 -> nb_occ_pad=4, nb_sigma=8 > nb_occ_pad!
    wfns, meta, V_op, rng = _build_parent_wfn_fixture(
        mesh, nb_full=12, nb_sig=8, n_occ=3, ns=1, seed=23021,
    )
    head_terms = NS(sigma_x_diag=rng.normal(size=(meta.nk_tot, meta.nb_sigma)))

    observed_green_band_extents: list[tuple[int, int]] = []
    orig_prepare = SS.prepare_green_operands

    def _spy_prepare(operands, *args, **kwargs):
        g_mun, g_nmu = operands[0], operands[1]
        observed_green_band_extents.append((int(g_mun.shape[3]), int(g_nmu.shape[1])))
        return orig_prepare(operands, *args, **kwargs)

    monkeypatch.setattr(SS, "prepare_green_operands", _spy_prepare)
    CS._cohsex_kernel_cache.clear()
    with F.xla_reference():
        sig_x_occ = CS.compute_sigma_x(wfns, V_op, meta, mesh, static_head_terms=head_terms)
        assert observed_green_band_extents == [(4, 4)], (
            f"Expected occupied-only Green faces (4, 4) vs nb_full=12, got {observed_green_band_extents}"
        )

        # Reference via full-band green_cache={} (nb_full=12)
        sx_k, _ = CS._make_cohsex_kernels(mesh, meta.kgrid, meta.nk_tot, **CS._face_kwargs(wfns))
        occ_host = CS._resolve_Gij(None, meta, mesh, None, compact=True, host=True)
        full_cache: dict = {}
        sig_x_full = sx_k(
            wfns, occ_host, V_op,
            finalize_nb=meta.nb_sigma, head_diag=head_terms.sigma_x_diag,
            green_cache=full_cache,
        )
        assert full_cache["nb_sum"] == 12
        full_cache.clear()
        np.testing.assert_allclose(
            np.asarray(sig_x_occ), np.asarray(sig_x_full), rtol=1e-12, atol=1e-12,
        )

        # 2. Metallic fractional occupations extending to band index 5 -> nb_occ_pad=6
        f_metal = np.zeros((meta.nk_tot, 12), dtype=np.float64)
        f_metal[:, :4] = 1.0
        f_metal[1, 4] = 0.6
        f_metal[2, 5] = 0.25
        occ_state = NS(f_kn=f_metal, n_electrons=float(np.mean(np.sum(f_metal, axis=1)) * 2.0))
        observed_green_band_extents.clear()
        sig_x_metal = CS.compute_sigma_x(wfns, V_op, meta, mesh, occupation_state=occ_state)
        assert observed_green_band_extents == [(6, 6)], observed_green_band_extents
        full_cache = {}
        occ_metal = CS._resolve_Gij(None, meta, mesh, occ_state, compact=True, host=True)
        sig_x_metal_ref = sx_k(
            wfns, occ_metal, V_op, finalize_nb=meta.nb_sigma, green_cache=full_cache,
        )
        full_cache.clear()
        np.testing.assert_allclose(
            np.asarray(sig_x_metal), np.asarray(sig_x_metal_ref), rtol=1e-12, atol=1e-12,
        )

        # 3. Explicit 3D diagonal Gij (nk, nb_sigma, nb_sigma)
        g3d = np.zeros((meta.nk_tot, meta.nb_sigma, meta.nb_sigma), dtype=np.complex128)
        for k in range(meta.nk_tot):
            for b in range(3):
                g3d[k, b, b] = 1.0
        g3d_dev = device_put_process_local(g3d, NamedSharding(mesh, P()))
        observed_green_band_extents.clear()
        sig_x_3d = CS.compute_sigma_x(wfns, V_op, meta, mesh, Gij=g3d_dev)
        assert observed_green_band_extents == [(4, 4)], observed_green_band_extents
        full_cache = {}
        sig_x_3d_ref = sx_k(wfns, g3d, V_op, finalize_nb=meta.nb_sigma, green_cache=full_cache)
        full_cache.clear()
        np.testing.assert_allclose(
            np.asarray(sig_x_3d), np.asarray(sig_x_3d_ref), rtol=1e-12, atol=1e-12,
        )

        # 4. Spinor (ns=2) occupied-only slice parity
        wfns_sp, meta_sp, V_sp, _ = _build_parent_wfn_fixture(
            mesh, nb_full=12, nb_sig=8, n_occ=3, ns=2, seed=23022,
        )
        observed_green_band_extents.clear()
        sig_x_sp = CS.compute_sigma_x(wfns_sp, V_sp, meta_sp, mesh)
        assert observed_green_band_extents == [(4, 4)], observed_green_band_extents
        sx_sp_k, _ = CS._make_cohsex_kernels(
            mesh, meta_sp.kgrid, meta_sp.nk_tot, **CS._face_kwargs(wfns_sp)
        )
        occ_sp = CS._resolve_Gij(None, meta_sp, mesh, None, compact=True, host=True)
        full_cache = {}
        sig_x_sp_ref = sx_sp_k(
            wfns_sp, occ_sp, V_sp, finalize_nb=meta_sp.nb_sigma, green_cache=full_cache,
        )
        full_cache.clear()
        np.testing.assert_allclose(
            np.asarray(sig_x_sp), np.asarray(sig_x_sp_ref), rtol=1e-12, atol=1e-12,
        )


# ---------------------------------------------------------------------------
# Task 2b: sigma.exchange spills idle W_by_role entries to host & restores
# ---------------------------------------------------------------------------


def test_task2b_sigma_exchange_spills_idle_w_roles_p4(monkeypatch):
    from common import collectives
    from common.collectives import device_put_process_local
    from gw import cohsex_sigma as CS
    from gw import sigma_dispatch as SD
    from gw.gw_config import ComputeMode
    from symmetry_maps import QirrOperator

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(23023)
    nq, mu = 4, 8

    V_np = rng.normal(size=(nq, mu, mu)) + 1j * rng.normal(size=(nq, mu, mu))
    W0_np = rng.normal(size=(nq, mu, mu)) + 1j * rng.normal(size=(nq, mu, mu))
    Wi_np = rng.normal(size=(nq, mu, mu)) + 1j * rng.normal(size=(nq, mu, mu))
    sig_x_stub = device_put_process_local(
        np.zeros((nq, 4, 4), dtype=np.complex128), NamedSharding(mesh, P())
    )

    cfg = NS(
        bispinor=False,
        bispinor_gw="bare_transverse",
        sigma=NS(band_extrapolation=False),
        debug=NS(sigma_lorentz_debug_output=False),
    )
    meta = NS(nb_sigma=4, nk_tot=nq)

    # 1. consume_screening in (True, "keep_static"): W roles spilled during sigma.exchange, restored before PPM
    for consume_flag in (True, "keep_static"):
        V_dev = device_put_process_local(V_np, face)
        W0_dev = device_put_process_local(W0_np, face)
        Wi_dev = device_put_process_local(Wi_np, face)
        W_by_role = {
            "static": QirrOperator.whole_zone(W0_dev),
            "probe": QirrOperator.whole_zone(Wi_dev),
        }
        seen: dict[str, object] = {}

        def _fake_sigma_x(*args, **kwargs):
            seen["w0_is_spill"] = isinstance(W_by_role["static"].values, collectives.HostSpill)
            seen["wi_is_spill"] = isinstance(W_by_role["probe"].values, collectives.HostSpill)
            seen["orig_w0_deleted"] = W0_dev.is_deleted()
            seen["orig_wi_deleted"] = Wi_dev.is_deleted()
            seen["v_alive"] = not V_dev.is_deleted()
            return sig_x_stub

        def _fake_ppm(V_q_in, W_roles_in, W_static_in, *args, **kwargs):
            seen["ppm_w0_live"] = (
                isinstance(W_roles_in["static"].values, jax.Array)
                and not W_roles_in["static"].values.is_deleted()
            )
            seen["ppm_wi_live"] = (
                isinstance(W_roles_in["probe"].values, jax.Array)
                and not W_roles_in["probe"].values.is_deleted()
            )
            seen["ppm_wstatic_live"] = (
                isinstance(W_static_in.values, jax.Array)
                and not W_static_in.values.is_deleted()
            )
            seen["ppm_w0_vals"] = np.asarray(W_roles_in["static"].values)
            seen["ppm_wi_vals"] = np.asarray(W_roles_in["probe"].values)
            return NS(ok=True)

        monkeypatch.setattr(SD, "_validate_sigma_stage", lambda *a, **kw: None)
        monkeypatch.setattr(CS, "compute_sigma_x", _fake_sigma_x)
        monkeypatch.setattr(SD, "_compute_ppm_sigma", _fake_ppm)
        # Simulate accelerator platform for the spill-and-delete HBM check
        # (on CPU backend, spill_to_host is a zero-copy pass-through).
        monkeypatch.setattr(collectives, "_is_cpu_array", lambda _arr: False)

        out = SD.compute_sigma_xc(
            ComputeMode.GN_PPM,
            wfns=NS(),
            V_q=QirrOperator.whole_zone(V_dev),
            W_by_role=W_by_role,
            e_qp_ev=np.zeros((nq, 4)),
            static_head_terms=None,
            head_resolver=None,
            quad=None,
            config=cfg,
            meta=meta,
            mesh_xy=mesh,
            sym=None,
            wfn=None,
            band_slices=None,
            input_dir=".",
            omit_v_h=True,
            material_class="insulator",
            consume_screening=consume_flag,
        )
        assert out.ok is True
        assert seen["w0_is_spill"] is True and seen["wi_is_spill"] is True
        assert seen["orig_w0_deleted"] is True and seen["orig_wi_deleted"] is True
        assert seen["v_alive"] is True
        assert seen["ppm_w0_live"] is True and seen["ppm_wi_live"] is True
        assert seen["ppm_wstatic_live"] is True
        np.testing.assert_array_equal(seen["ppm_w0_vals"], W0_np)
        np.testing.assert_array_equal(seen["ppm_wi_vals"], Wi_np)

    # 2. Exception during sigma.exchange still restores W_by_role cleanly via finally:
    V_dev = device_put_process_local(V_np, face)
    W0_dev = device_put_process_local(W0_np, face)
    W_by_role_err = {"static": QirrOperator.whole_zone(W0_dev)}
    monkeypatch.setattr(CS, "compute_sigma_x", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        SD.compute_sigma_xc(
            ComputeMode.GN_PPM,
            wfns=NS(),
            V_q=QirrOperator.whole_zone(V_dev),
            W_by_role=W_by_role_err,
            e_qp_ev=np.zeros((nq, 4)),
            static_head_terms=None,
            head_resolver=None,
            quad=None,
            config=cfg,
            meta=meta,
            mesh_xy=mesh,
            sym=None,
            wfn=None,
            band_slices=None,
            input_dir=".",
            omit_v_h=True,
            material_class="insulator",
            consume_screening=True,
        )
    assert isinstance(W_by_role_err["static"].values, jax.Array)
    assert not W_by_role_err["static"].values.is_deleted()
    np.testing.assert_array_equal(np.asarray(W_by_role_err["static"].values), W0_np)

    # 3. consume_screening=False: borrowed W_by_role is NOT deleted or spilled
    V_dev = device_put_process_local(V_np, face)
    W0_dev = device_put_process_local(W0_np, face)
    W_by_role_bor = {"static": QirrOperator.whole_zone(W0_dev)}
    borrowed_check = {}

    def _fake_sx_bor(*args, **kwargs):
        borrowed_check["alive"] = isinstance(W_by_role_bor["static"].values, jax.Array) and not W0_dev.is_deleted()
        return sig_x_stub

    monkeypatch.setattr(CS, "compute_sigma_x", _fake_sx_bor)
    monkeypatch.setattr(SD, "_compute_ppm_sigma", lambda *a, **kw: NS(ok=True))
    SD.compute_sigma_xc(
        ComputeMode.GN_PPM,
        wfns=NS(),
        V_q=QirrOperator.whole_zone(V_dev),
        W_by_role=W_by_role_bor,
        e_qp_ev=np.zeros((nq, 4)),
        static_head_terms=None,
        head_resolver=None,
        quad=None,
        config=cfg,
        meta=meta,
        mesh_xy=mesh,
        sym=None,
        wfn=None,
        band_slices=None,
        input_dir=".",
        omit_v_h=True,
        material_class="insulator",
        consume_screening=False,
    )
    assert borrowed_check["alive"] is True
    assert not W0_dev.is_deleted()


# ---------------------------------------------------------------------------
# Task 3: Invalid-mode static COHSEX uses face layout with < 1e-12 parity
# ---------------------------------------------------------------------------


def test_task3_invalid_static_cohsex_face_layout_p4(monkeypatch):
    from common.collectives import device_put_process_local
    from ffi import fft as F
    from gw import cohsex_sigma as CS
    from gw import ppm_sigma as PS
    from gw import subtile_stream as SS
    from lxkit import memory

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)

    wfns, meta, W_op, rng = _build_parent_wfn_fixture(
        mesh, nb_full=12, nb_sig=8, n_occ=3, ns=1, seed=23031,
    )
    n_pk = int(W_op.values.shape[-1])
    nk = int(meta.nk_tot)
    inv_mask_np = rng.random((nk, n_pk, n_pk)) < 0.35
    inv_mask_np = inv_mask_np | np.swapaxes(inv_mask_np, -1, -2)
    inv_mask = device_put_process_local(inv_mask_np, face)
    brackets = [(0, 4), (4, 8), (8, 12)]

    forced_layouts: list[object] = []
    chosen_layouts: list[str] = []
    orig_prepare = SS.prepare_green_operands

    def _spy_prepare(*args, **kwargs):
        forced_layouts.append(kwargs.get("_force_layout"))
        chosen, prep, ctx = orig_prepare(*args, **kwargs)
        chosen_layouts.append(chosen)
        return chosen, prep, ctx

    monkeypatch.setattr(SS, "prepare_green_operands", _spy_prepare)
    CS._cohsex_kernel_cache.clear()
    with F.xla_reference():
        # Default production call (must force layout="face"!)
        cache_face: dict = {}
        sx_face = PS._compute_invalid_static_sigma(
            wfns, W_op.values, inv_mask, meta, mesh,
            q_wedge=W_op, coulomb_hole=False, green_cache=cache_face,
        )
        coh_diags_face, coh_tot_face = PS._invalid_static_coh_by_bracket(
            wfns, W_op.values, inv_mask, meta, mesh,
            brackets, q_wedge=W_op, return_total=True, green_cache=cache_face,
        )
        tot_face = PS._compute_invalid_static_sigma(
            wfns, W_op.values, inv_mask, meta, mesh,
            q_wedge=W_op, coulomb_hole=True,
        )
        assert cache_face["layout"] == "face"
        cache_face.clear()
        assert forced_layouts and all(v == "face" for v in forced_layouts), forced_layouts
        assert chosen_layouts and all(v == "face" for v in chosen_layouts), chosen_layouts

        # Explicit axis reference for < 1e-12 parity
        cache_axis: dict = {}
        sx_axis = PS._compute_invalid_static_sigma(
            wfns, W_op.values, inv_mask, meta, mesh,
            q_wedge=W_op, coulomb_hole=False, green_cache=cache_axis, sum_layout="axis",
        )
        coh_diags_axis, coh_tot_axis = PS._invalid_static_coh_by_bracket(
            wfns, W_op.values, inv_mask, meta, mesh,
            brackets, q_wedge=W_op, return_total=True, green_cache=cache_axis, sum_layout="axis",
        )
        tot_axis = PS._compute_invalid_static_sigma(
            wfns, W_op.values, inv_mask, meta, mesh,
            q_wedge=W_op, coulomb_hole=True, sum_layout="axis",
        )
        assert cache_axis["layout"] == "axis"
        cache_axis.clear()

        np.testing.assert_allclose(np.asarray(sx_face), np.asarray(sx_axis), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(coh_tot_face), np.asarray(coh_tot_axis), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(coh_diags_face, coh_diags_axis, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(tot_face), np.asarray(tot_axis), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(sx_face + coh_tot_face), np.asarray(tot_axis), rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Task 4: gn_ppm.fit 1-q in-place donation (Wci_q <- B_q)
# ---------------------------------------------------------------------------


def test_task4_gn_ppm_fit_donated_1q_inplace_p4():
    from common.collectives import device_put_process_local
    from gw import minimax_screening as MS
    from runtime.aot_memory import cached_compile, compiled_new_bytes
    from symmetry_maps import q_negation_index

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(23041)

    nq = 5  # non-power-of-2 q count so overlapping-window vs 1-q scan is strictly tested
    mu = 32
    r = np.arange(mu)
    active = r < mu - 2
    block = active[:, None] & active[None, :]
    q_neg = np.asarray(q_negation_index((5, 1, 1)), dtype=np.int32)

    # Distinct q-dependent Hermitian Wc0 and Wci (+ anti-Hermitian odd part for ordered=True)
    q_scale = np.linspace(0.8, 1.3, nq)[:, None, None]
    wc0_base = (-0.03 / (1.0 + (r[:, None] - r[None, :]) ** 2)) * q_scale
    omega_true = (0.5 + 3.0 * (r[:, None] + r[None, :]) / (2.0 * (mu - 3)))[None, :, :] * (
        1.0 + 0.1 * np.arange(nq)[:, None, None]
    )
    z_probe = 2.0j
    wci_even = wc0_base * (omega_true ** 2) / (omega_true ** 2 + 4.0)
    # Include a few invalid modes + extreme tail modes to exercise coarsen_extreme_tails
    wci_even[1, 2, 3] = wc0_base[1, 2, 3] * 1.2
    wci_even[1, 3, 2] = wci_even[1, 2, 3]
    wc0_np = np.where(block[None], wc0_base, 0.0).astype(np.complex128)
    wci_even_np = np.where(block[None], wci_even, 0.0).astype(np.complex128)

    asym = rng.normal(size=(nq, mu, mu))
    asym = 0.002j * (asym - np.swapaxes(asym, -1, -2))
    wci_odd_np = np.where(block[None], wci_even + asym, 0.0).astype(np.complex128)

    for ordered, wci_src in ((False, wci_even_np), (True, wci_odd_np)):
        wc0_ref = device_put_process_local(wc0_np, face)
        wci_ref = device_put_process_local(wci_src, face)
        ref = MS.fit_gn_ppm_from_wc_pair(
            wc0_ref, wci_ref, z_probe,
            fallback_omega=1.0,
            n_mu_logical=mu - 2, mu_active_mask=active,
            q_neg_index=q_neg, coarsen_extreme_tails=True,
            ordered_orientations=ordered, consume_probe=False,
        )

        wc0_own = device_put_process_local(wc0_np, face)
        wci_own = device_put_process_local(wci_src, face)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = MS.fit_gn_ppm_from_wc_pair(
                wc0_own, wci_own, z_probe,
                fallback_omega=1.0,
                n_mu_logical=mu - 2, mu_active_mask=active,
                q_neg_index=q_neg, coarsen_extreme_tails=True,
                ordered_orientations=ordered, consume_probe=True,
            )
            jax.block_until_ready((got.omega_qmunu, got.B_qmunu, got.valid_qmunu))

        donate_warns = [w for w in caught if "donat" in str(w.message).lower()]
        assert not donate_warns, f"ordered={ordered}: unexpected donation warning {donate_warns}"
        assert wci_own.is_deleted(), f"ordered={ordered}: Wci_q must be donated in place"
        assert not wc0_own.is_deleted()

        np.testing.assert_allclose(np.asarray(got.omega_qmunu), np.asarray(ref.omega_qmunu), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(got.B_qmunu), np.asarray(ref.B_qmunu), rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(np.asarray(got.valid_qmunu), np.asarray(ref.valid_qmunu))
        assert abs(got.unfulfilled_fraction - ref.unfulfilled_fraction) < 1e-14
        assert got.n_tail_low == ref.n_tail_low and got.n_tail_high == ref.n_tail_high
        if ordered:
            np.testing.assert_allclose(
                np.asarray(got.B_odd_qmunu), np.asarray(ref.B_odd_qmunu), rtol=1e-13, atol=1e-13
            )

        # Verify XLA memory_analysis aliases full Wprobe local buffer in place!
        args_cmp = (
            wc0_ref,
            wci_ref,
            jnp.asarray(z_probe, dtype=jnp.complex128),
            jnp.asarray(1.0, dtype=jnp.float64),
            active,
            jnp.ones((nq,), dtype=jnp.int64),
        )
        prog_nodon = cached_compile(
            MS._gn_ppm_fit_blocks, *args_cmp,
            q_block=1, n_log=mu - 2, ordered=ordered, xy_mesh=mesh,
        )
        prog_don = cached_compile(
            MS._gn_ppm_fit_blocks_donate, *args_cmp,
            q_block=1, n_log=mu - 2, ordered=ordered, xy_mesh=mesh,
        )
        wci_local_bytes = wci_src.nbytes // 4
        one_q_local_bytes = wci_local_bytes // nq
        mem_don = prog_don.memory_analysis()
        assert int(mem_don.alias_size_in_bytes) >= wci_local_bytes, (
            f"ordered={ordered}: expected alias >= {wci_local_bytes}, got {mem_don.alias_size_in_bytes}"
        )
        new_nodon = compiled_new_bytes(prog_nodon)
        new_don = compiled_new_bytes(prog_don)
        # Donating Wprobe aliases the full (Q, mu, nu) buffer while holding only
        # 1-q wp_slice behind the barrier, saving (Q - 1)/Q of Wprobe.
        expected_min_saving = (nq - 1) * one_q_local_bytes - 256
        assert new_nodon - new_don >= expected_min_saving, (
            f"ordered={ordered}: expected donation to save >= {expected_min_saving} B, "
            f"got nodon={new_nodon} vs don={new_don}"
        )


# ---------------------------------------------------------------------------
# Task 5: In-memory W0_lr decoupled from tmp/zeta_q.h5 (sys_dim=2 and 3)
# ---------------------------------------------------------------------------


def _write_synthetic_zeta_h5(path: Path, *, zeta_np, gvec_np, ngk_np, q_frac, bvec, cell_volume, kgrid, fft_grid):
    """Write a committed G-flat zeta_q.h5 file readable by ZetaLoader."""
    from file_io.commit_state import set_commit_state
    from file_io.isdf_header import IsdfHeader, write_isdf_header

    nq, n_rmu, ng = zeta_np.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = {
        "versionnumber": 1, "flavor": 2,
        "kpoints/nspin": 1, "kpoints/nspinor": 1, "kpoints/nrk": nq,
        "kpoints/mnband": 2, "kpoints/ngkmax": ng, "kpoints/ecutwfc": 20.0,
        "kpoints/kgrid": list(kgrid), "kpoints/shift": np.zeros(3),
        "kpoints/ngk": ngk_np, "kpoints/ifmin": np.ones((1, nq), int),
        "kpoints/ifmax": np.ones((1, nq), int), "kpoints/w": np.ones(nq) / nq,
        "kpoints/rk": q_frac,
        "kpoints/el": np.zeros((1, nq, 2)), "kpoints/occ": np.zeros((1, nq, 2)),
        "gspace/ng": ng, "gspace/ecutrho": 80.0, "gspace/FFTgrid": list(fft_grid),
        "symmetry/ntran": 1, "symmetry/cell_symmetry": 0,
        "symmetry/mtrx": np.eye(3, dtype=int)[None], "symmetry/tnp": np.zeros((1, 3)),
        "crystal/celvol": float(cell_volume), "crystal/recvol": float(abs(np.linalg.det(bvec))),
        "crystal/alat": 1.0, "crystal/blat": 1.0, "crystal/nat": 1,
        "crystal/avec": np.linalg.inv(bvec).T * (2.0 * np.pi),
        "crystal/bvec": np.asarray(bvec, dtype=np.float64),
        "crystal/adot": np.eye(3), "crystal/bdot": bvec @ bvec.T,
        "crystal/atyp": [1], "crystal/apos": np.zeros((1, 3)),
    }
    with h5py.File(path, "w") as f:
        for name, val in fields.items():
            f.create_dataset("mf_header/" + name, data=val)
        f.create_dataset("zeta_q_G", data=zeta_np)
    rmu = np.array(np.unravel_index(np.arange(n_rmu), fft_grid)).T
    write_isdf_header(
        path,
        IsdfHeader(
            density="scalar",
            vertex_mu_L=0,
            r_mu_fft_idx=rmu,
            r_mu_crystal=rmu / np.asarray(fft_grid, dtype=np.float64),
            zeta_layout="G_flat",
            gvec_components=gvec_np,
            ngk_per_q=ngk_np,
            zeta_cutoff_ry=20.0,
        ),
    )
    with h5py.File(path, "a") as f:
        set_commit_state(f, True)


class _SyntheticZetaG:
    """In-memory ZetaG duck-type exercising compute_all_V_q_g_flat's keep/shell capture path."""

    zeta_layout = "G_flat"

    def __init__(self, zeta_np, gvec_np, ngk_np, mesh_xy):
        self._zeta_np = np.asarray(zeta_np, dtype=np.complex128)
        self.gvec_components = np.asarray(gvec_np, dtype=np.int32)
        self.ngk_per_q = np.asarray(ngk_np, dtype=np.int32)
        self.n_rmu = int(zeta_np.shape[1])
        self.mesh = mesh_xy
        self.shell = None
        self.shell_slots = None
        self.recorded_keep = None

    def contract_v(self, v_table, *, keep, consume_fit_factor=False, return_host_spill: bool = False):
        from common.collectives import device_put_process_local, spill_to_q_host
        from runtime.padding import padded_mu_extent

        del consume_fit_factor
        keep_arr = np.asarray(keep, dtype=np.int32)
        self.recorded_keep = keep_arr.copy()
        nq, n_rmu, _ = self._zeta_np.shape
        carrier = int(padded_mu_extent(n_rmu, self.mesh))
        zeta_pad = np.pad(self._zeta_np, ((0, 0), (0, carrier - n_rmu), (0, 0)))
        v_arr = np.asarray(v_table, dtype=np.complex128)
        V_np = np.einsum("qmg,qg,qng->qmn", np.conj(zeta_pad), v_arr, zeta_pad)
        n_keep = int(keep_arr.shape[1])
        shell_np = np.empty((nq, carrier, n_keep), dtype=np.complex128)
        for qi in range(nq):
            shell_np[qi] = zeta_pad[qi, :, keep_arr[qi]].T
        self.shell = device_put_process_local(
            shell_np, NamedSharding(self.mesh, P(None, ("x", "y"), None))
        )
        self.shell_slots = keep_arr
        V_dev = device_put_process_local(V_np, NamedSharding(self.mesh, P(None, "x", "y")))
        return spill_to_q_host(V_dev, delete=True) if return_host_spill else V_dev

    def head_columns(self, sel):
        from isdf.zeta_mubatch import shell_positions
        return shell_positions(self.shell_slots, sel)


@pytest.mark.parametrize("sys_dim,mc_avg", [(2, False), (3, False), (3, True)])
def test_task5_in_memory_w0_lr_parity_and_cleanup_p4(tmp_path, monkeypatch, sys_dim, mc_avg):
    from common import collectives
    from common.collectives import device_put_process_local
    from gw import lr_channels as LC
    from gw import restart_q_storage as RQS
    from gw.v_q_g_flat import compute_all_V_q_g_flat
    from lxkit import memory
    from runtime.padding import padded_mu_extent

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)

    rng = np.random.default_rng(23050 + 10 * sys_dim + int(mc_avg))
    kgrid = (2, 2, 1) if sys_dim == 2 else (2, 1, 1)
    fft_grid = (8, 8, 16)
    nq = int(np.prod(kgrid))
    q_frac = np.stack(np.unravel_index(np.arange(nq), kgrid), 1) / np.asarray(kgrid, dtype=np.float64)

    # Realistic reciprocal lattice (tall z vacuum for 2D slab so slab_shells >= 2)
    bvec = (
        np.diag([0.5, 0.5, 0.25]) if sys_dim == 2
        else np.diag([0.6, 0.6, 0.6])
    )
    cell_volume = float((2.0 * np.pi) ** 3 / abs(np.linalg.det(bvec)))
    n_rmu = 13  # non-multiple of P=4 so carrier padding (16) is tested!
    carrier = int(padded_mu_extent(n_rmu, mesh))

    # Build per-q G sphere containing G=(0,0,0) at slot 0 plus all required LR G_z/G_xyz shells
    g_list = [(0, 0, 0)]
    for gx in range(-2, 3):
        for gy in range(-2, 3):
            for gz in range(-6, 7):
                if (gx, gy, gz) != (0, 0, 0):
                    g_list.append((gx, gy, gz))
    ng = len(g_list)
    gvec_one = np.asarray(g_list, dtype=np.int32).T  # (3, ng)
    gvec_np = np.broadcast_to(gvec_one[None], (nq, 3, ng)).copy()
    ngk_np = np.full((nq,), ng, dtype=np.int32)
    zeta_np = (rng.normal(size=(nq, n_rmu, ng)) + 1j * rng.normal(size=(nq, n_rmu, ng))) * 0.1

    # Write disk zeta_q.h5 in dir_disk ONLY; dir_no_zeta has NO zeta_q.h5 (write_zeta_file=false!)
    dir_disk = tmp_path / "with_zeta"
    dir_no_zeta = tmp_path / "without_zeta"
    dir_no_zeta.mkdir(parents=True, exist_ok=True)
    _write_synthetic_zeta_h5(
        dir_disk / "tmp" / "zeta_q.h5",
        zeta_np=zeta_np, gvec_np=gvec_np, ngk_np=ngk_np,
        q_frac=q_frac, bvec=bvec, cell_volume=cell_volume,
        kgrid=kgrid, fft_grid=fft_grid,
    )

    # Synthetic negative-definite static chi0_q and corresponding Dyson W_q = (I - V chi0)^-1 V
    # so lr_channels.finish passes GATE lr_channels_negative_P cleanly!
    zeta_g = _SyntheticZetaG(zeta_np, gvec_np, ngk_np, mesh)
    with RQS.capture_scope():
        V_dev, _ = compute_all_V_q_g_flat(
            zeta_g,
            kgrid=kgrid,
            fft_grid=fft_grid,
            bvec=bvec,
            cell_volume=cell_volume,
            mesh_xy=mesh,
            sys_dim=sys_dim,
            mc_average_vcoul_body=mc_avg,
            verbose=False,
        )
        # Verify bare LR channels were captured as a host spill (0 B GPU HBM!)
        bare = RQS.peek_bare_lr_channels()
        assert bare is not None, "bare LR channels must be captured during ZetaG V(q)"
        assert isinstance(bare["F_spill"], collectives.HostSpill)
        assert bare["sys_dim"] == sys_dim and bare["n_rmu"] == n_rmu

        # Verify every LR channel slot was included in ZetaG.contract_v keep
        lr_slots_ref, _, _ = LC.lr_channel_slots(
            q_frac, gvec_np, bvec=bvec, sys_dim=sys_dim, ngk_per_q=ngk_np, strict=True,
        )
        for qi in range(nq):
            assert set(int(s) for s in lr_slots_ref[qi]).issubset(
                set(int(s) for s in zeta_g.recorded_keep[qi])
            )

        # Build physical negative-definite chi0 and exact Dyson W = (I - V chi0)^-1 V on logical block
        V_np = np.asarray(V_dev)
        chi0_np = np.zeros((nq, carrier, carrier), dtype=np.complex128)
        W_np = np.zeros((nq, carrier, carrier), dtype=np.complex128)
        eye_log = np.eye(n_rmu, dtype=np.complex128)
        for qi in range(nq):
            A = rng.normal(size=(n_rmu, n_rmu)) + 1j * rng.normal(size=(n_rmu, n_rmu))
            chi_log = -0.01 * (A @ A.conj().T + 0.1 * eye_log)
            chi0_np[qi, :n_rmu, :n_rmu] = chi_log
            v_log = V_np[qi, :n_rmu, :n_rmu]
            W_np[qi, :n_rmu, :n_rmu] = np.linalg.solve(eye_log - v_log @ chi_log, v_log)

        face = NamedSharding(mesh, P(None, "x", "y"))
        chi0_dev = device_put_process_local(chi0_np, face)
        W_dev = device_put_process_local(W_np, face)

        meta = NS(
            sys_dim=sys_dim,
            kgrid=kgrid,
            fft_grid=fft_grid,
            n_rmu=n_rmu,
            nspin=1,
            nspinor=1,
            nk_tot=nq,
            cell_volume=cell_volume,
            mu_basis=None,
        )
        # Patch _w_solve_pref_scalar -> 1.0 to match our exact Dyson W = (I - V chi0)^-1 V
        from gw import w_isdf as WI
        monkeypatch.setattr(WI, "_w_solve_pref_scalar", lambda _m: 1.0)
        wedge_arg = ({"q_irr_frac": q_frac}, None)

        # A. In-memory path: tmp/zeta_q.h5 DOES NOT EXIST!
        cfg_no_zeta = NS(
            input_dir=str(dir_no_zeta),
            head=NS(mc_average_vcoul_body=mc_avg),
        )
        assert not (dir_no_zeta / "tmp" / "zeta_q.h5").exists()
        st_mem = LC.begin(
            chi0_dev, config=cfg_no_zeta, meta=meta, sym=None,
            centroid_indices=None, wedge=wedge_arg, mesh_xy=mesh,
        )
        assert st_mem is not None, "lr_channels.begin must succeed from in-memory bare capture without zeta_q.h5"
        LC.finish(st_mem, W_dev)
        got_mem = RQS.take_lr_channels()
        assert got_mem is not None, "W0_lr must be deposited without zeta_q.h5"

        # Multi-iteration SC reuse: calling begin a second time still hits the host spill!
        st_mem2 = LC.begin(
            chi0_dev, config=cfg_no_zeta, meta=meta, sym=None,
            centroid_indices=None, wedge=wedge_arg, mesh_xy=mesh,
        )
        assert st_mem2 is not None
        LC.finish(st_mem2, W_dev)
        got_mem2 = RQS.take_lr_channels()
        assert got_mem2 is not None

        # B. Clear bare capture (tests cleanup + forces disk zeta_q.h5 fallback!)
        RQS.clear_bare_lr_channels()
        assert RQS.peek_bare_lr_channels() is None

        # Without bare capture and without zeta_q.h5 -> cleanly returns None
        assert LC.begin(
            chi0_dev, config=cfg_no_zeta, meta=meta, sym=None,
            centroid_indices=None, wedge=wedge_arg, mesh_xy=mesh,
        ) is None

        # Disk fallback with zeta_q.h5 present
        cfg_disk = NS(
            input_dir=str(dir_disk),
            head=NS(mc_average_vcoul_body=mc_avg),
        )
        st_disk = LC.begin(
            chi0_dev, config=cfg_disk, meta=meta, sym=None,
            centroid_indices=None, wedge=wedge_arg, mesh_xy=mesh,
        )
        assert st_disk is not None
        LC.finish(st_disk, W_dev)
        got_disk = RQS.take_lr_channels()
        assert got_disk is not None

        # Exact < 1e-13 parity between in-memory W0_lr and disk zeta_q.h5 W0_lr!
        np.testing.assert_allclose(np.asarray(got_mem["Ft"]), np.asarray(got_disk["Ft"]), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(got_mem["P"], got_disk["P"], rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(got_mem["gvec"], got_disk["gvec"])
        np.testing.assert_allclose(got_mem["v"], got_disk["v"], rtol=1e-13, atol=1e-13)
        assert got_mem["n_z"] == got_disk["n_z"]
        assert got_mem["head_kernel"] == got_disk["head_kernel"]
        assert got_mem["sys_dim"] == got_disk["sys_dim"]
        np.testing.assert_allclose(np.asarray(got_mem2["Ft"]), np.asarray(got_disk["Ft"]), rtol=1e-13, atol=1e-13)


def test_static_sigma_diag_to_host_k_sharded_p4():
    """k-sharded (nk, nb, nb) operators (e.g. odd nb when nk % P == 0) must return
    all nk diagonals, not just rank 0's local k shard."""
    from gw.qsgw_utils import static_sigma_diag_to_host

    mesh = _mesh4((2, 2))
    rng = np.random.default_rng(23099)
    raw = rng.standard_normal((12, 7, 7)) + 1j * rng.standard_normal((12, 7, 7))
    ref = np.diagonal(raw, axis1=1, axis2=2)
    for spec in [(("x", "y"), None, None), ("x", None, None), (None, None, None)]:
        arr = jax.device_put(jnp.asarray(raw), NamedSharding(mesh, P(*spec)))
        got = static_sigma_diag_to_host(arr, mesh)
        assert got.shape == (12, 7), f"spec={spec}: got {got.shape}"
        np.testing.assert_allclose(got, ref, atol=1e-14, rtol=0)

    raw_even = rng.standard_normal((12, 8, 8)) + 1j * rng.standard_normal((12, 8, 8))
    arr_xy = jax.device_put(jnp.asarray(raw_even), NamedSharding(mesh, P(None, "x", "y")))
    np.testing.assert_allclose(
        static_sigma_diag_to_host(arr_xy, mesh),
        np.diagonal(raw_even, axis1=1, axis2=2),
        atol=1e-14,
        rtol=0,
    )

