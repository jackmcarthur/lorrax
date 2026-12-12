"""W21 Workstream B CPU P=4 tests: row-streamed W(tau), Stage 3 memory hygiene,
and semicore coarse patching for GN/HL-PPM."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace as NS

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest


def _mesh4():
    if len(jax.devices("cpu")) < 4:
        pytest.skip("requires four virtual CPU devices")
    return Mesh(np.array(jax.devices("cpu")[:4]).reshape(2, 2), ("x", "y"))


def _make_sigma_fixture(mesh, *, kgrid=(3, 1, 1), mu=16, nb=8, nb_sig=4, ns=1,
                        use_trs_wedge=True, seed=2101):
    """Build a synthetic 4-device parent-k wavefunction + q-wedge fixture."""
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from common.wfn_layout import PSI_MUN_SPEC, PSI_NMU_SPEC
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.ppm_tau_kernel import sigma_kconv_tables
    from symmetry_maps import QirrOperator, SymMaps

    rng = np.random.default_rng(seed)
    nk = int(np.prod(kgrid))
    kpts = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1) / np.asarray(kgrid, float)
    # When use_trs_wedge=True on (N, 1, 1), store the TRS-reduced half-BZ (0..N//2)
    # so SymMaps synthesizes genuine antiunitary TRS partner rows (sym_idx = 1).
    kpts_stored = kpts[: (nk // 2 + 1)] if use_trs_wedge else kpts
    eye = np.eye(3, dtype=np.int32)[None]
    zero_t = np.zeros((1, 3), dtype=np.float64)

    class _WfnStub:
        kgrid_ = kgrid
        nspinor = ns
        def __init__(self):
            self.kgrid = np.asarray(kgrid, dtype=np.int32)
            self.nkpts = int(kpts_stored.shape[0])
            self.kpts = kpts_stored
            self.kpoints = kpts_stored
            self.ntran = 1
            self.mtrx = eye
            self.sym_matrices = eye
            self.tnp = zero_t
            self.translations = zero_t
            self.shift = np.zeros(3, dtype=np.float64)
            self.cell_symmetry = 0
            self.nspin = 1
            self.fft_grid = (mu, 1, 1)
            self.a = np.eye(3, dtype=np.float64)
            self.b = np.eye(3, dtype=np.float64)
            self.avec = np.eye(3, dtype=np.float64)
            self.bvec = np.eye(3, dtype=np.float64)
            self.trs_holds = bool(use_trs_wedge)
        def kvecs(self, k=None):
            return self.kpts

    sym = SymMaps(_WfnStub())
    fft_grid = (mu, 1, 1)
    cidx = np.stack(np.unravel_index(np.arange(mu), fft_grid), axis=1).astype(np.int32)
    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh, identity=True)
    kplan = build_centroid_k_unfold_plan(
        sym, cidx, fft_grid, mesh, nspinor=ns,
        parent_k_frac=kpts[sym.kirr_fullids], layout=basis.layout)
    n_par = int(kplan.n_parent)

    c = lambda sh: (rng.normal(size=sh) + 1j * rng.normal(size=sh)) / np.sqrt(max(sh[-1], 1))
    psi_par = c((n_par, nb, ns, mu))
    put = lambda x, sp: device_put_process_local(np.ascontiguousarray(x), NamedSharding(mesh, sp))
    psi_nmu = put(psi_par, PSI_NMU_SPEC)
    psi_mun = put(psi_par.transpose(0, 2, 3, 1), PSI_MUN_SPEC)
    proj_nmu = put(psi_par[:, :nb_sig], PSI_NMU_SPEC)
    proj_mun = put(psi_par[:, :nb_sig].transpose(0, 2, 3, 1), PSI_MUN_SPEC)

    # Build q-wedge operator matching sym's q reduction (TRS partner k <-> -k when use_trs_wedge).
    n_sym_spatial = int(len(sym.sym_matrices))
    n_sym_all = int(len(sym.sym_mats_k))
    sym_perm = np.broadcast_to(np.arange(mu, dtype=np.int32)[None, :], (n_sym_all, mu)).copy()
    L_table = np.zeros((n_sym_all, mu, 3), dtype=np.int32)
    full_rows = np.asarray(sym.kirr_fullids, dtype=np.int32)
    q_wedge_base = QirrOperator(
        values=None,
        irr_idx=np.asarray(sym.irr_idx_k, dtype=np.int32),
        sym_idx=np.asarray(sym.sym_idx_k, dtype=np.int32),
        sym_perm=sym_perm,
        L_table=L_table,
        q_irr_frac=kpts[full_rows],
        n_sym_spatial=n_sym_spatial,
        full_rows=full_rows,
        trs_rule="pair_transpose",
    )
    q_wedge_loaded = q_wedge_base.with_load(mesh)
    n_q_irr = int(full_rows.size)
    g_load = sigma_kconv_tables(mesh, kplan)
    return dict(
        kgrid=kgrid, nk=nk, nb=nb, nb_sig=nb_sig, mu=mu, ns=ns, n_par=n_par,
        n_q_irr=n_q_irr, sym=sym, kplan=kplan, basis=basis,
        faces=(psi_mun, psi_nmu, proj_nmu, proj_mun),
        q_wedge=q_wedge_loaded, g_load=g_load, rng=rng,
    )


def _reference_full_face_tau(
    *, mesh, kgrid, brackets, face_shape, face_band_extent, k_unfold_plan,
    q_wedge, sum_layout, defer_finish=False,
):
    """Pre-B1 full-face W_t + conj(B_poles) + W_pt reference wrapper over _get_sigma_kij_kernel."""
    import dataclasses
    from gw.ppm_tau_kernel import _get_sigma_kij_kernel, _wedge_residues, build_shared_w_tau

    sigma_kij = _get_sigma_kij_kernel(
        mesh_xy=mesh, kgrid=kgrid, brackets=brackets, layout="face",
        face_shape=face_shape, face_band_extent=face_band_extent,
        k_unfold_plan=k_unfold_plan, q_wedge=q_wedge, sum_layout=sum_layout,
        defer_finish=defer_finish,
    )
    q_mu_sharding = NamedSharding(mesh, P(None, "x", "y"))
    pair = dataclasses.replace(q_wedge, values=None, load=None, trs_rule="pair_transpose")
    partner_needed = bool(np.any(np.asarray(pair.load_tables(mesh).trs)))

    @jax.jit
    def _ref_tau(
        psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
        E_A, mask_A, B_poles, Omega_poles, pole_indices, bounds,
        phase_real, E_ref_A, E_ref_B, g_load, t_node, active_count=None,
    ):
        B_vals, load = _wedge_residues(B_poles)
        W_t = jax.lax.with_sharding_constraint(
            build_shared_w_tau(
                B_vals, Omega_poles, pole_indices, bounds,
                phase_real, E_ref_B, t_node, active_count),
            q_mu_sharding)
        W_pt = (
            jax.lax.with_sharding_constraint(
                build_shared_w_tau(
                    jnp.conj(B_vals), Omega_poles, pole_indices, bounds,
                    phase_real, E_ref_B, t_node, active_count),
                q_mu_sharding)
            if partner_needed else None
        )
        return sigma_kij(
            psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
            E_A, mask_A, E_ref_A, t_node, W_t, W_pt, load, g_load)

    return _ref_tau, partner_needed


@pytest.mark.parametrize("use_trs", [True, False])
@pytest.mark.parametrize("multi_pass", [True, False])
@pytest.mark.parametrize("real_omega", [True, False])
def test_b1_row_streamed_w_tau_parity_p4(monkeypatch, use_trs, multi_pass, real_omega):
    """Row-streamed W_t/W_pt inside scan_passes matches full-face reference to < 1e-13."""
    import dataclasses
    from ffi import fft as F
    from gw import ppm_tau_kernel as K
    from gw.subtile_stream import green_operand_program
    import runtime.tiles as tiles

    mesh = _mesh4()
    # kgrid=(3, 1, 1) has k=1 and k=2 as TRS partners (antiunitary rows active when use_trs=True).
    fx = _make_sigma_fixture(mesh, kgrid=(3, 1, 1), mu=16, nb=8, nb_sig=4, ns=1,
                             use_trs_wedge=use_trs, seed=2101 + int(use_trs) * 10 + int(real_omega))
    rng = fx["rng"]
    n_p = 1 if real_omega else 3
    nq, mu = fx["n_q_irr"], fx["mu"]
    B_host = rng.normal(size=(n_p, nq, mu, mu)) + 1j * rng.normal(size=(n_p, nq, mu, mu))
    B_host = 0.5 * (B_host + B_host.conj().transpose(0, 1, 3, 2))
    if real_omega:
        Om_host = rng.uniform(0.3, 2.5, size=(n_p, nq, mu, mu)).astype(np.float64)
        p_idx = np.array([0], dtype=np.int32)
        bnds = np.array([[0.0, 2.0, -np.inf, -np.inf, np.inf, np.inf]], dtype=np.float64)
        p_real = np.array([False], dtype=bool)
        active = np.int32(1)
    else:
        Om_host = (rng.uniform(0.3, 2.5, size=(n_p, nq, mu, mu))
                   - 1j * rng.uniform(0.01, 0.4, size=(n_p, nq, mu, mu))).astype(np.complex128)
        p_idx = np.array([0, 2, 1], dtype=np.int32)
        bnds = np.array([
            [0.0, 2.0, 0.0, -np.inf, 0.35, np.inf],
            [0.5, 3.0, -np.inf, 0.0, 0.5, np.inf],
            [np.inf, -np.inf, np.inf, np.inf, -np.inf, -np.inf],
        ], dtype=np.float64)
        p_real = np.array([True, False, False], dtype=bool)
        active = np.int32(2)

    pole_sh = NamedSharding(mesh, P(None, None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    B_dev = jax.device_put(B_host, pole_sh)
    Om_dev = jax.device_put(Om_host, pole_sh)
    B_op = dataclasses.replace(fx["q_wedge"], values=B_dev)

    E_A = jax.device_put(rng.uniform(0.1, 1.5, (fx["n_par"], fx["nb"])), rep_sh)
    mask_A = jax.device_put(rng.uniform(0.0, 1.0, (fx["n_par"], fx["nb"])) > 0.3, rep_sh)
    p_idx_d = jax.device_put(p_idx, rep_sh)
    bnds_d = jax.device_put(bnds, rep_sh)
    p_real_d = jax.device_put(p_real, rep_sh)
    e_ref_a = jax.device_put(np.float64(0.11), rep_sh)
    e_ref_b = jax.device_put(np.float64(0.27), rep_sh)
    t_node = jax.device_put(np.complex128(0.41 + 0.07j), rep_sh)
    act_d = jax.device_put(active, rep_sh)

    monkeypatch.setattr(tiles, "TILE_BYTES", 4096 if multi_pass else (1 << 30))
    monkeypatch.setattr(K, "_sigma_kij_kernel_cache", {})
    monkeypatch.setattr(K, "_sigma_shared_tau_kernel_cache", {})

    prepared = green_operand_program(mesh, "axis")(*fx["faces"])
    face_shape = (fx["n_par"], fx["nb"], mu, fx["ns"])
    brackets = ((0, 4), (4, fx["nb"]))

    with F.xla_reference():
        tau_new = K.get_shared_sigma_tau_kernel(
            mesh_xy=mesh, kgrid=fx["kgrid"], brackets=brackets,
            layout="face", face_shape=face_shape, face_band_extent=fx["nb_sig"],
            k_unfold_plan=fx["kplan"], q_wedge=fx["q_wedge"], sum_layout="axis",
        )
        tau_ref, partner_needed = _reference_full_face_tau(
            mesh=mesh, kgrid=fx["kgrid"], brackets=brackets,
            face_shape=face_shape, face_band_extent=fx["nb_sig"],
            k_unfold_plan=fx["kplan"], q_wedge=fx["q_wedge"], sum_layout="axis",
        )
        assert partner_needed is use_trs
        price = K.sigma_pass_price(tau_new)
        if multi_pass:
            assert price["passes"] > 1
        else:
            assert price["passes"] == 1

        args = (*prepared, E_A, mask_A, B_op, Om_dev, p_idx_d, bnds_d, p_real_d,
                e_ref_a, e_ref_b, fx["g_load"], t_node, act_d)
        got = np.asarray(tau_new(*args))
        want = np.asarray(tau_ref(*args))
        np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("use_trs", [True, False])
@pytest.mark.parametrize("multi_pass", [True, False])
def test_green_operand_adds_to_band_green_p4(monkeypatch, use_trs, multi_pass):
    """``green_operand`` (the T3 Σ tail's precomputed parent Green): G = G_bands + G_H.

    A real Laplace node t = -iτ.  The band set is split in two: the kernel run
    with the first half in its band mask and the second half handed over as a
    precomputed parent tile G_H = Σ_n ψ_n(μ) e^{-τ(E_n - E_ref)} conj(ψ_n(ν))
    must equal the plain kernel over every band, to roundoff, with antiunitary
    rows (the partner conj(G_H)) and with row passes (the tile cut per pass).
    What would make it fail: G_H rows not cut to the pass's window, the partner
    of G_H taken as G_H (not its conjugate), or G_H replacing the band Green
    instead of adding to it — the last two are asserted to miss below.
    """
    import dataclasses
    from ffi import fft as F
    from gw import ppm_tau_kernel as K
    from gw.subtile_stream import green_operand_program
    import runtime.tiles as tiles

    mesh = _mesh4()
    fx = _make_sigma_fixture(mesh, kgrid=(3, 1, 1), mu=16, nb=8, nb_sig=4, ns=2,
                             use_trs_wedge=use_trs, seed=2301 + int(use_trs))
    rng = fx["rng"]
    nq, mu, nb, ns, n_par = fx["n_q_irr"], fx["mu"], fx["nb"], fx["ns"], fx["n_par"]
    tau, e_ref = 0.7, 0.4
    B = rng.normal(size=(nq, mu, mu)) + 1j * rng.normal(size=(nq, mu, mu))
    B = 0.5 * (B + B.conj().transpose(0, 2, 1))
    Om = rng.uniform(0.3, 2.5, size=(nq, mu, mu))
    Om = 0.5 * (Om + Om.transpose(0, 2, 1))
    W_host = B * np.exp(-tau * Om)
    w_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    W_t = jax.device_put(W_host, w_sh)
    W_pt = jax.device_put(np.conj(W_host), w_sh) if use_trs else None
    E = rng.uniform(0.1, 1.5, (n_par, nb))
    half = np.zeros((n_par, nb), bool)
    half[:, : nb // 2] = True
    psi = np.asarray(fx["faces"][1])                               # (n_par, nb, ns, mu)
    w = np.where(~half, np.exp(-tau * (E - e_ref)), 0.0)
    G_H = np.einsum("pnsm,pn,pnto->pmsot", psi, w, psi.conj())     # (n_par, mu, s, mu, s')
    gh_sh = NamedSharding(mesh, K.GREEN_OPERAND_SPEC)
    E_A = jax.device_put(E, rep_sh)
    t_node = jax.device_put(np.complex128(-1j * tau), rep_sh)
    e_ref_d = jax.device_put(np.float64(e_ref), rep_sh)
    load = dataclasses.replace(fx["q_wedge"], values=None, load=None,
                               trs_rule="pair_transpose").with_load(mesh).load

    monkeypatch.setattr(tiles, "TILE_BYTES", 4096 if multi_pass else (1 << 30))
    monkeypatch.setattr(K, "_sigma_kij_kernel_cache", {})
    prepared = green_operand_program(mesh, "axis")(*fx["faces"])
    kw = dict(mesh_xy=mesh, kgrid=fx["kgrid"], brackets=None, layout="face",
              face_shape=(n_par, nb, mu, ns), face_band_extent=fx["nb_sig"],
              k_unfold_plan=fx["kplan"], q_wedge=fx["q_wedge"], sum_layout="axis")
    with F.xla_reference():
        plain = K._get_sigma_kij_kernel(**kw)
        added = K._get_sigma_kij_kernel(**kw, green_operand=True)
        assert (K.sigma_pass_price(added)["passes"] > 1) is multi_pass

        def run_plain(mask):
            return np.asarray(plain(*prepared, E_A, jax.device_put(mask, rep_sh), e_ref_d,
                                    t_node, W_t + 0, None if W_pt is None else W_pt + 0, load,
                                    fx["g_load"]))

        def run_added(mask, gh):
            return np.asarray(added(*prepared, E_A, jax.device_put(mask, rep_sh), e_ref_d,
                                    t_node, W_t + 0, None if W_pt is None else W_pt + 0, load,
                                    fx["g_load"], jax.device_put(gh, gh_sh)))
        want = run_plain(np.ones((n_par, nb), bool))
        got = run_added(half, G_H)
        scale = np.max(np.abs(want))
        assert scale > 1e-3
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * scale)
        # Falsification: G_H alone (no band half) misses; with antiunitary rows, a
        # partner rule that reads G_H itself instead of conj(G_H) misses.
        assert np.max(np.abs(run_added(np.zeros_like(half), G_H) - want)) > 1e-3 * scale
        if use_trs:
            from gw.greens_function_kernel import ParentGreen

            def wrong(G, gh):
                pt = G.partner()
                return ParentGreen(G.G + gh, pt + gh, False)
            monkeypatch.setattr(K, "_add_green_operand", wrong)
            monkeypatch.setattr(K, "_sigma_kij_kernel_cache", {})
            added = K._get_sigma_kij_kernel(**kw, green_operand=True)
            assert np.max(np.abs(run_added(half, G_H) - want)) > 1e-3 * scale


def test_b1_aot_memory_eliminates_full_face_w_temps_p4(monkeypatch):
    """AOT compiled.memory_analysis() proves full-face 3*QM temp is eliminated in multi-pass."""
    import dataclasses
    from ffi import fft as F
    from gw import ppm_tau_kernel as K
    from gw.subtile_stream import green_operand_program
    import runtime.tiles as tiles

    mesh = _mesh4()
    # Choose (nq=8, mu=128) on P=4 -> local face (8, 64, 64) c128 = 512 KiB; 3*QM = 1.5 MiB/rank.
    # Multi-pass R=4 cuts W pass buffer to 1/16th (32 KiB each).
    fx = _make_sigma_fixture(mesh, kgrid=(15, 1, 1), mu=128, nb=8, nb_sig=4, ns=1,
                             use_trs_wedge=True, seed=2199)
    nq, mu = fx["n_q_irr"], fx["mu"]
    assert nq == 8
    qm_bytes = nq * (mu // 2) * (mu // 2) * 16  # 512 KiB per rank

    pole_sh = NamedSharding(mesh, P(None, None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    B_dev = jax.device_put(np.zeros((1, nq, mu, mu), np.complex128), pole_sh)
    Om_dev = jax.device_put(np.ones((1, nq, mu, mu), np.float64), pole_sh)
    B_op = dataclasses.replace(fx["q_wedge"], values=B_dev)
    E_A = jax.device_put(np.ones((fx["n_par"], fx["nb"]), np.float64), rep_sh)
    mask_A = jax.device_put(np.ones((fx["n_par"], fx["nb"]), bool), rep_sh)
    p_idx_d = jax.device_put(np.array([0], np.int32), rep_sh)
    bnds_d = jax.device_put(np.array([[0.0, 2.0, -np.inf, -np.inf, np.inf, np.inf]]), rep_sh)
    p_real_d = jax.device_put(np.array([False]), rep_sh)
    e_ref = jax.device_put(np.float64(0.1), rep_sh)
    t_node = jax.device_put(np.complex128(0.3), rep_sh)
    act_d = jax.device_put(np.int32(1), rep_sh)

    # Small tile target to force multi-pass (R << mu_loc = 64).
    monkeypatch.setattr(tiles, "TILE_BYTES", 256 * 1024)
    monkeypatch.setattr(K, "_sigma_kij_kernel_cache", {})
    monkeypatch.setattr(K, "_sigma_shared_tau_kernel_cache", {})

    prepared = green_operand_program(mesh, "axis")(*fx["faces"])
    face_shape = (fx["n_par"], fx["nb"], mu, fx["ns"])
    args = (*prepared, E_A, mask_A, B_op, Om_dev, p_idx_d, bnds_d, p_real_d,
            e_ref, e_ref, fx["g_load"], t_node, act_d)

    with F.xla_reference():
        tau_new = K.get_shared_sigma_tau_kernel(
            mesh_xy=mesh, kgrid=fx["kgrid"], brackets=None,
            layout="face", face_shape=face_shape, face_band_extent=fx["nb_sig"],
            k_unfold_plan=fx["kplan"], q_wedge=fx["q_wedge"], sum_layout="axis",
        )
        tau_ref, partner_needed = _reference_full_face_tau(
            mesh=mesh, kgrid=fx["kgrid"], brackets=None,
            face_shape=face_shape, face_band_extent=fx["nb_sig"],
            k_unfold_plan=fx["kplan"], q_wedge=fx["q_wedge"], sum_layout="axis",
        )
        assert partner_needed is True
        assert K.sigma_pass_price(tau_new)["passes"] > 1
        c_new = tau_new.lower(*args).compile()
        c_ref = tau_ref.lower(*args).compile()
        temp_new = int(c_new.memory_analysis().temp_size_in_bytes)
        temp_ref = int(c_ref.memory_analysis().temp_size_in_bytes)

    saved = temp_ref - temp_new
    # Pre-B1 materialized W_t + conj(B) + W_pt = 3*QM; streaming removes > 2.5*QM.
    assert saved >= int(2.5 * qm_bytes), (
        f"expected >= {int(2.5 * qm_bytes)} B temp reduction (QM={qm_bytes}), "
        f"got ref={temp_ref}, new={temp_new}, saved={saved}")


def test_b2_donations_float64_omega_and_shared_green_cache_p4(monkeypatch):
    """Verify B2.1/B2.2/B2.3/B2.4: donations, float64 Omega, screened_minus_bare,
    1x prepare_green_operands across invalid-static SX+3-bracket COH, and already_packed."""
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import build_square_grouped_shard_layout
    from ffi import fft as F
    from gw import cohsex_sigma as C
    from gw import ppm_sigma as S
    from gw import subtile_stream as ST
    from gw.mpa import sigma as M
    from runtime.padding import padded_mu_extent

    mesh = _mesh4()
    rep = NamedSharding(mesh, P())
    face = NamedSharding(mesh, P(None, "x", "y"))

    # 1. B2.1: _sigma_state_program(True) donates B_q (arg 2) as well as Omega_q & valid_mask_q.
    enk = jax.device_put(np.array([[-1.0, 1.0], [-0.9, 1.1]]), rep)
    occ = jax.device_put(np.array([[1.0, 0.0], [1.0, 0.0]]), rep)
    B_q = jax.device_put(np.ones((4, 16, 16), np.complex128), face)
    Om_q = jax.device_put(np.full((4, 16, 16), 1.5, np.float64), face)
    valid = jax.device_put(np.ones((4, 16, 16), bool), face)
    keep_inv = jax.device_put(np.asarray(False), rep)

    c_borrow = S._sigma_state_program(False).lower(enk, occ, B_q, Om_q, valid, keep_inv).compile()
    c_consume = S._sigma_state_program(True).lower(enk, occ, B_q, Om_q, valid, keep_inv).compile()
    ma_b, ma_c = c_borrow.memory_analysis(), c_consume.memory_analysis()
    b_shard_bytes = 4 * 8 * 8 * 16
    om_shard_bytes = 4 * 8 * 8 * 8
    assert ma_c.alias_size_in_bytes >= b_shard_bytes + om_shard_bytes
    assert ma_c.alias_size_in_bytes > ma_b.alias_size_in_bytes
    st = c_consume(enk, occ, B_q, Om_q, valid, keep_inv)
    st.B_corr.block_until_ready()
    assert B_q.is_deleted() and Om_q.is_deleted() and valid.is_deleted()

    # 2. B2.3: _ppm_store_fields_program(True) keeps Omega float64 and donates arg 0/1/3.
    B_odd = jax.device_put(np.full((4, 16, 16), 0.1j, np.complex128), face)
    c_fields = S._ppm_store_fields_program(True).lower(
        st.Omega_abs, st.B_corr, st.B_mask, B_odd).compile()
    ma_f = c_fields.memory_analysis()
    # All 3 output payloads (float64 Omega + complex128 B + complex128 D) aliased in-place
    # (output_size_in_bytes on CPU adds 24B for the 3-element output tuple header).
    assert ma_f.alias_size_in_bytes == om_shard_bytes + 2 * b_shard_bytes
    Om_p, B_p, D_p = c_fields(st.Omega_abs, st.B_corr, st.B_mask, B_odd)
    Om_p.block_until_ready()
    assert Om_p.dtype == jnp.float64
    assert st.Omega_abs.is_deleted() and st.B_corr.is_deleted() and B_odd.is_deleted()

    # 3. B2.2a: _mask_invalid_wc0_program(True) donates Wc0_q in-place.
    Wc0 = jax.device_put(np.full((4, 16, 16), -0.2 + 0.0j, np.complex128), face)
    inv_mask = jax.device_put(np.ones((4, 16, 16), bool), face)
    c_mask = S._mask_invalid_wc0_program(True).lower(Wc0, inv_mask).compile()
    ma_m = c_mask.memory_analysis()
    assert ma_m.alias_size_in_bytes == ma_m.output_size_in_bytes
    W_masked = c_mask(Wc0, inv_mask)
    W_masked.block_until_ready()
    assert Wc0.is_deleted()

    # 4. B2.2c: screened_minus_bare(..., consume_w=True) donates W_q in-place, keeps V_q intact.
    W_in = jax.device_put(np.full((2, 8, 8), 3.0 + 0.5j, np.complex128), face)
    V_in = jax.device_put(np.full((2, 8, 8), 1.0 + 0.0j, np.complex128), face)
    W_keep = jax.device_put(np.full((2, 8, 8), 3.0 + 0.5j, np.complex128), face)
    diff_b = C.screened_minus_bare(W_keep, V_in, consume_w=False)
    assert not W_keep.is_deleted()
    diff_c = C.screened_minus_bare(W_in, V_in, consume_w=True)
    diff_c.values.block_until_ready()
    assert W_in.is_deleted() and not V_in.is_deleted()
    np.testing.assert_array_equal(np.asarray(diff_c.values), np.asarray(diff_b.values))
    # Aliased W_q is V_q must NOT donate V_q.
    diff_same = C.screened_minus_bare(V_in, V_in, consume_w=True)
    assert not V_in.is_deleted()
    np.testing.assert_array_equal(np.asarray(diff_same.values), 0.0)

    # 5. B2.2b: Shared green_cache invokes prepare_green_operands ONCE across SX + 3-bracket COH.
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    fx = _make_sigma_fixture(mesh, kgrid=(2, 1, 1), mu=8, nb=8, nb_sig=4, ns=1,
                             use_trs_wedge=False, seed=2203)
    rng = fx["rng"]
    psi_mun, psi_nmu, _, _ = fx["faces"]
    enk_h = np.tile(np.array([-2.0, -1.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]), (fx["nk"], 1))
    occ_h = np.tile(np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), (fx["nk"], 1))
    enk_d = jax.device_put(enk_h, rep)
    occ_d = jax.device_put(occ_h, rep)
    parent = ParentGreenCarrier(psi_nmu, psi_mun, enk_d, occ_d, fx["kplan"])
    slices = BandSlices.from_band_edges(0, 0, 2, 4, 8, b4_logical=8)
    wfns = Wavefunctions(enk_d, occ_d, slices, green_parent=parent)
    meta = NS(kgrid=fx["kgrid"], nk_tot=fx["nk"], nelec=2, nb_sigma=4, nspin=1, nspinor=1)
    wc_arr = rng.normal(size=(fx["n_q_irr"], 8, 8)) + 1j * rng.normal(size=(fx["n_q_irr"], 8, 8))
    wc_arr = 0.5 * (wc_arr + wc_arr.conj().transpose(0, 2, 1))
    wc_dev = jax.device_put(wc_arr, face)
    inv_dev = jax.device_put(rng.uniform(size=(fx["n_q_irr"], 8, 8)) > 0.4, face)
    inv_dev = inv_dev | inv_dev.transpose(0, 2, 1)
    brackets = ((0, 4), (4, 6), (6, 8))

    prep_calls = []
    real_prep = ST.prepare_green_operands
    def spy_prep(*a, **kw):
        prep_calls.append(1)
        return real_prep(*a, **kw)
    monkeypatch.setattr(ST, "prepare_green_operands", spy_prep)

    with F.xla_reference():
        w_masked = S._mask_invalid_wc0_program(False)(wc_dev, inv_dev)
        cache = {}
        sx_shared = S._compute_invalid_static_sigma(
            wfns, w_masked, inv_dev, meta, mesh, q_wedge=fx["q_wedge"],
            coulomb_hole=False, already_masked=True, green_cache=cache)
        diags_shared, coh_shared = S._invalid_static_coh_by_bracket(
            wfns, w_masked, inv_dev, meta, mesh, brackets, q_wedge=fx["q_wedge"],
            return_total=True, already_masked=True, green_cache=cache)
        cache.clear()
        assert len(prep_calls) == 1, f"expected 1 prepare_green_operands call, got {len(prep_calls)}"

        # Verify numerical parity against uncached calls.
        sx_ref = S._compute_invalid_static_sigma(
            wfns, wc_dev, inv_dev, meta, mesh, q_wedge=fx["q_wedge"], coulomb_hole=False)
        diags_ref, coh_ref = S._invalid_static_coh_by_bracket(
            wfns, wc_dev, inv_dev, meta, mesh, brackets, q_wedge=fx["q_wedge"], return_total=True)
        np.testing.assert_allclose(np.asarray(sx_shared), np.asarray(sx_ref), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(coh_shared), np.asarray(coh_ref), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(diags_shared, diags_ref, rtol=1e-13, atol=1e-13)

    # 6. B2.4: already_packed=True skips _pack_pole_fields and preserves exact physics.
    logical = 19
    canonical = padded_mu_extent(logical, mesh)
    layout = build_square_grouped_shard_layout(np.arange(logical) % 5, (2, 2))
    basis = PackedCentroidBasis(mesh, layout, np.zeros((logical, 3), np.int32), canonical, (1, 1, 1))
    pole_sh = NamedSharding(mesh, P(None, None, "x", "y"))
    can_om = np.zeros((1, 2, canonical, canonical), np.float64)
    can_b = np.zeros((1, 2, canonical, canonical), np.complex128)
    can_om[:, :, :logical, :logical] = 0.7 + np.arange(logical)[None, None, :, None] * 0.03
    can_b[:, :, :logical, :logical] = -0.1 + 0.02j
    om_can_d = jax.device_put(can_om, pole_sh)
    b_can_d = jax.device_put(can_b, pole_sh)
    om_pak_d = basis.pack_operator(om_can_d)
    b_pak_d = basis.pack_operator(b_can_d)

    src_can = M.MemoryPoleSource(
        om_can_d.astype(jnp.complex128), b_can_d, n_mu_logical=logical,
        mesh_xy=mesh, provenance={})
    src_pak = M.MemoryPoleSource(
        om_pak_d, b_pak_d, n_mu_logical=logical, mesh_xy=mesh, provenance={},
        already_packed=True, active_mask=basis.active_mask)
    assert src_pak.already_packed is True
    assert src_pak.Omega.dtype == jnp.float64
    # Census on packed float64 must match canonical complex128 bit-for-bit.
    from gw.mpa.sigma_windows import summarize_sigma_poles
    from gw.ppm_windows import branches_for_omega_grid
    br = branches_for_omega_grid(
        np.array([-0.3, 0.3]), E_cond=np.array([[0.5]]), H_val=np.array([[0.5]]),
        cond_mask=np.array([[True]]), val_mask=np.array([[True]]))
    s_can = summarize_sigma_poles(src_can.Omega, src_can.B, br,
                                  regularization_width_ry=0.05, edge_factor=1.5)
    s_pak = summarize_sigma_poles(src_pak.Omega, src_pak.B, br,
                                  regularization_width_ry=0.05, edge_factor=1.5)
    assert s_pak == s_can
    # Release frees resident buffers cleanly.
    src_pak.release()
    assert src_pak.Omega is None and src_pak.B is None


def test_b2_qsgw_keep_static_and_oneshot_v_release_p4(monkeypatch):
    """Verify B2.5 & B2.6: consume_screening='keep_static' preserves W0 for SCOutputs while
    consuming Wprobe + ppm; release_v_after_fit drops V_q before Sigma tau sweep."""
    from gw import ppm_pipeline as PP
    from gw.ppm_sigma import SigmaOmegaResult, _require_owned_ppm_supports, fit_ppm

    mesh = _mesh4()
    face = NamedSharding(mesh, P(None, "x", "y"))
    mu = 16
    r = np.arange(mu)
    wc = -0.02 / (1 + (r[:, None] - r[None, :]) ** 2)
    om = 0.6 + (r[:, None] + r[None, :]) / 20.0
    wi = wc * om ** 2 / (om ** 2 + 4.0)
    v = 0.2 * np.eye(mu)
    put = lambda a: jax.device_put(np.broadcast_to(a, (2, mu, mu)).astype(complex).copy(), face)

    # 1. fit_ppm(..., consume_supports='probe') deletes Wp only; W0 and V stay intact.
    V, W0, Wp = put(v), put(v + wc), put(v + wi)
    W0_before = np.asarray(W0).copy()
    V_before = np.asarray(V).copy()
    ref = fit_ppm(W0, Wp, V, 2j, mesh, n_mu_logical=mu, coarsen_extreme_tails=False,
                  consume_supports=False)
    got = fit_ppm(W0, Wp, V, 2j, mesh, n_mu_logical=mu, coarsen_extreme_tails=False,
                  consume_supports="probe")
    assert Wp.is_deleted() and not W0.is_deleted() and not V.is_deleted()
    np.testing.assert_array_equal(np.asarray(W0), W0_before)
    np.testing.assert_array_equal(np.asarray(V), V_before)
    np.testing.assert_array_equal(np.asarray(got.Omega_q), np.asarray(ref.Omega_q))
    np.testing.assert_array_equal(np.asarray(got.B_q), np.asarray(ref.B_q))

    # Aliasing guard under consume_w0=False, consume_wp=True still refuses Wp == W0 or Wp == V.
    V2, W02 = put(v), put(v + wc)
    for bad_wp in (W02, V2):
        with pytest.raises(ValueError, match="ppm_support_ownership"):
            _require_owned_ppm_supports(W02, bad_wp, V2, consume_w0=False, consume_wp=True)

    # 2. compute_ppm_sigma_pipeline(..., consume_screening='keep_static') + release_v_after_fit.
    plan = NS(enabled=False, n_brackets=1, bounds=((0, 4),), counts=(4,))
    monkeypatch.setattr(PP, "plan_sigma_band_brackets", lambda *a, **k: plan)
    monkeypatch.setattr(PP, "band_count_point", lambda a, i: a[i])
    monkeypatch.setattr(PP, "_fit_head_correction", lambda *a, **k: None)
    monkeypatch.setattr(PP, "_compute_analytic_head_diag", lambda *a, **k: None)

    events = []
    def fake_exec(wfns, ppm, meta, mesh, **kwargs):
        events.append((kwargs["consume_ppm"], kwargs.get("coarse_windows_ev")))
        return SigmaOmegaResult(np.zeros((1, 1, 1, 1)), band_axis=None, efermi_ry=0.0)
    monkeypatch.setattr(PP, "compute_sigma_c_ppm_omega_grid", fake_exec)

    meta = NS(kgrid=(2, 1, 1), n_rmu=mu, mu_solve_extent=mu, mu_active_mask=np.ones(mu, bool))
    cw = ((-16.0, -12.0, 5.0, False),)
    cfg = NS(
        do_screened=True, compute_mode=NS(ppm_model="gn", value="gn_ppm"),
        ppm=NS(omega_p=2.0, fallback_omega=2.0),
        debug=NS(sigma_omega_grid_debug=True, sigma_freq_debug_output=False),
        omega_grid_ry=np.array([0.2]), sigma=None, mpa=None,
        screening=NS(diagrams="w_rpa"), sc_coarse_windows_ev=cw,
    )

    # Case A: QSGW keep_static keeps W0 and V alive, deletes Wp, sets consume_ppm=True, wires cw.
    V_a, W0_a, Wp_a = put(v), put(v + wc), put(v + wi)
    PP.compute_ppm_sigma_pipeline(
        wfns=NS(), V_q=V_a, W_static_q=W0_a, W_probe_q=Wp_a,
        quad=NS(node_count=3), config=cfg, meta=meta, mesh_xy=mesh,
        head_resolver=None, band_slices=None, wfn=NS(num_electrons=2),
        sym=NS(trs_allowed=True), consume_screening="keep_static",
        print_fn=lambda *a: None,
    )
    assert events[-1] == (True, cw)
    assert Wp_a.is_deleted() and not W0_a.is_deleted() and not V_a.is_deleted()

    # Case B: One-shot release_v_after_fit deletes V_q right after fit_pole_model (before exec!).
    V_b, W0_b, Wp_b = put(v), put(v + wc), put(v + wi)
    v_deleted_at_exec = []
    def check_v_exec(wfns, ppm, meta, mesh, **kwargs):
        v_deleted_at_exec.append(V_b.is_deleted())
        return SigmaOmegaResult(np.zeros((1, 1, 1, 1)), band_axis=None, efermi_ry=0.0)
    monkeypatch.setattr(PP, "compute_sigma_c_ppm_omega_grid", check_v_exec)

    with PP.release_v_after_fit(lambda: V_b.delete() if not V_b.is_deleted() else None):
        PP.compute_ppm_sigma_pipeline(
            wfns=NS(), V_q=V_b, W_static_q=W0_b, W_probe_q=Wp_b,
            quad=NS(node_count=3), config=cfg, meta=meta, mesh_xy=mesh,
            head_resolver=None, band_slices=None, wfn=NS(num_electrons=2),
            sym=NS(trs_allowed=True), consume_screening=True,
            print_fn=lambda *a: None,
        )
    assert v_deleted_at_exec == [True]
    assert V_b.is_deleted() and W0_b.is_deleted() and Wp_b.is_deleted()

    # Case C: Observer open blocks V release.
    V_c, W0_c, Wp_c = put(v), put(v + wc), put(v + wi)
    with PP.observe_window_sigma_source(screening=True) as obs:
        with PP.release_v_after_fit(lambda: V_c.delete() if not V_c.is_deleted() else None):
            PP.compute_ppm_sigma_pipeline(
                wfns=NS(), V_q=V_c, W_static_q=W0_c, W_probe_q=Wp_c,
                quad=NS(node_count=3), config=cfg, meta=meta, mesh_xy=mesh,
                head_resolver=None, band_slices=None, wfn=NS(num_electrons=2),
                sym=NS(trs_allowed=True), consume_screening=True,
                print_fn=lambda *a: None,
            )
    assert not V_c.is_deleted() and not obs["poles"].B_q.is_deleted()

    # CPU cuSOLVERMp workspace release is a clean no-op.
    PP.release_cusolvermp_workspace(mesh)


def test_b3_semicore_coarse_patching_gn_hl_ppm_and_node_reduction():
    """Verify B3: semicore_patch_route enabled for GN/HL-PPM, active_depth_ev no longer
    pulls semicore bands back onto the near grid, and val:resonant tau nodes drop sharply."""
    from common.units import RYD_TO_EV
    from gw import gw_jax
    gw_jax._load_deps()
    from gw.band_partition import SEMICORE_GAP_EV, WINDOW_CLIP_EV, semicore_floor
    from gw.gw_config import ComputeMode
    from gw.gw_jax import _oneshot_sampled_support
    from gw.mpa.sigma_windows import summarize_sigma_poles
    from gw.ppm_windows import branches_for_omega_grid
    from gw.qp_support import semicore_patch_route, window_labels
    from gw.sigma_box_plan import crossing_pole_edges, plan_sigma_windows
    from gw.mpa.sigma import _augment_mpa_pole_summaries

    # 1. semicore_patch_route covers all dynamic modes (including GN/HL-PPM) and excludes static.
    for m in (ComputeMode.GN_PPM, ComputeMode.HL_PPM, ComputeMode.MPA, ComputeMode.TANGENTIAL):
        assert semicore_patch_route(m) is True
    for m in (ComputeMode.X_ONLY, ComputeMode.COHSEX):
        assert semicore_patch_route(m) is False

    # 2. MoS2-like spectrum: Mo 4p (-35 eV), S 3s (-14 eV, inside active_depth_ev=15 eV,
    #    separated by 7.5 eV >= 4 eV semicore gap), valence [-6.5, -0.8], cond [+0.8, +14.0].
    e_ev = np.array([
        [-35.2, -34.8, -14.2, -13.8, -6.5, -5.0, -3.2, -1.8, -0.8,
         +0.8, +2.0, +4.0, +6.5, +9.0, +11.5, +14.0],
    ], dtype=np.float64)
    n_occ = 9
    mu_ev = 0.0
    enk_ry = e_ev / RYD_TO_EV
    wfn = NS(efermi=0.0)

    # Case A: number_bands_protected covers valence + conduction; S 3s (-14 eV) is below 7.5 eV gap.
    coarse_prot = semicore_floor(
        e_ev, n_below_k=np.array([n_occ]), nval=5, mu_ev=mu_ev,
        clip_ev=WINDOW_CLIP_EV, n_protected=16, semicore_gap_ev=SEMICORE_GAP_EV)
    assert coarse_prot.n_coarse == 4  # Mo 4p (2) + S 3s (2)

    deck_grid = np.arange(-2.0, 2.01, 0.25)
    for mode in (ComputeMode.GN_PPM, ComputeMode.HL_PPM):
        cfg = NS(
            compute_mode=mode,
            omega_grid_ev=deck_grid,
            sc_omega_grid_ev=None,
            sc_coarse_windows_ev=None,
            sigma=NS(out_of_grid="cover", omega_step_ev=0.25, coarse_windows_ev=lambda: ()),
            sc=NS(frozen_core_bands=0),
        )
        # Need dataclass-compatible config for dataclasses.replace in _oneshot_sampled_support.
        import dataclasses
        @dataclasses.dataclass(frozen=True)
        class _Cfg:
            compute_mode: ComputeMode
            omega_grid_ev: np.ndarray
            sigma: object
            sc: object
            sc_omega_grid_ev: tuple | None = None
            sc_coarse_windows_ev: tuple | None = None

        c_in = _Cfg(mode, deck_grid, cfg.sigma, cfg.sc)
        c_out = _oneshot_sampled_support(
            c_in, enk_ry, wfn, NS(coarse_class=coarse_prot), None, "insulator")
        # Deep semicore (Mo 4p at -35 eV, outside active_depth_ev=15 eV) gets a
        # coarse window; shallow bands inside active_depth_ev stay on the fine near grid.
        assert c_out.sc_coarse_windows_ev is not None and len(c_out.sc_coarse_windows_ev) == 1
        top_coarse = max(w[1] for w in c_out.sc_coarse_windows_ev)
        assert top_coarse < -25.0, f"coarse window crept into shallow states: {c_out.sc_coarse_windows_ev}"
        near_samples = np.asarray(c_out.sc_omega_grid_ev)[
            np.asarray(c_out.sc_omega_grid_ev) > top_coarse]
        assert float(near_samples[0]) > -20.0, f"near grid stretched into Mo 4p: {near_samples[0]}"

    # Case B: User explicitly requests all occupied bands (nval = n_occ, n_protected=None):
    #         ZERO states coarsened!
    coarse_all_req = semicore_floor(
        e_ev, n_below_k=np.array([n_occ]), nval=n_occ, mu_ev=mu_ev,
        clip_ev=WINDOW_CLIP_EV, n_protected=None, semicore_gap_ev=SEMICORE_GAP_EV)
    assert coarse_all_req.n_coarse == 0

    # 3. Quantitative GN-PPM node-count check on MoS2-like spectrum:
    #    real float64 Omega poles spanning [0.2, 25] Ry, eta = 0.25 eV, eps = 1e-4.
    eta_ev, eps = 0.25, 1e-4
    eta_ry = eta_ev / RYD_TO_EV
    occ = enk_ry < 0.0
    omega_ev = np.unique(e_ev.ravel())
    omega_ry = omega_ev / RYD_TO_EV
    branches = branches_for_omega_grid(
        omega_ry, E_cond=np.maximum(enk_ry, 0.0), H_val=np.maximum(-enk_ry, 0.0),
        cond_mask=~occ, val_mask=occ)

    poles_ry = np.geomspace(0.25, 18.0, 64).reshape(1, 1, 8, 8).astype(np.float64)
    res_ry = np.full((1, 1, 8, 8), -0.05 + 0.0j, dtype=np.complex128)
    Om_d, B_d = jnp.asarray(poles_ry), jnp.asarray(res_ry)

    # Without coarse patching (pre-B3 GN-PPM: all states at deck eta = 0.25 eV)
    base_sum = summarize_sigma_poles(Om_d, B_d, branches,
                                     regularization_width_ry=eta_ry, edge_factor=1.5)
    _, geom_old = plan_sigma_windows(
        base_sum, branches, omega_ry, eta_ry, eps=eps, scope=None,
        print_fn=lambda *_: None)

    # With B3 coarse patching on MoS2 semicore windows
    cw = c_out.sc_coarse_windows_ev
    eta_grid_ev, grp = window_labels(omega_ev, cw, eta_ev)
    extra = crossing_pole_edges(branches, omega_ry, eta_ry, edge_factor=1.5, omega_group=grp)
    aug_sum = _augment_mpa_pole_summaries(base_sum, Om_d, B_d, extra)
    _, geom_new = plan_sigma_windows(
        aug_sum, branches, omega_ry, eta_ry, eps=eps, scope=None,
        print_fn=lambda *_: None,
        omega_eta_ry=eta_grid_ev / RYD_TO_EV, omega_group=grp,
        group_fixed=tuple(bool(w[3]) for w in cw))

    pairs_old = int(geom_old["window_tau_pairs"])
    pairs_new = int(geom_new["window_tau_pairs"])
    assert pairs_new < 0.75 * pairs_old, (
        f"expected >=25% tau-pair reduction with B3 semicore patching, "
        f"got old={pairs_old}, new={pairs_new}")


def test_face_sigma_panel_matmul_4d_conj_b_parity_and_no_full_face_temp():
    """Verify face-layout panel_matmul(b=4D, conj_b=True) matches explicit
    merge_spin_centroid(conj(psi_nmu)) to 1e-12 for ns=1/2 and partner=False/True,
    and eliminates full-band transposed/conjugated copies from XLA temp."""
    from jax import shard_map
    from jax.experimental.layout import Layout, with_layout_constraint
    from common.contract_bands import merge_spin_centroid
    from distrib_la import panel_matmul

    devs = jax.devices("cpu")
    if len(devs) < 4:
        pytest.skip("requires 4 host CPU devices")
    mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    rng = np.random.default_rng(19)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4_r = NamedSharding(mesh, P(None, "x", None, "y"))
    sh4_l = NamedSharding(mesh, P(None, None, "x", "y"))

    for ns in (1, 2):
        q, nb, mu = 3, 24, 12
        psi_l = rng.standard_normal((q, ns, mu, nb)) + 1j * rng.standard_normal((q, ns, mu, nb))
        psi_r = rng.standard_normal((q, nb, ns, mu)) + 1j * rng.standard_normal((q, nb, ns, mu))
        w = rng.standard_normal((q, nb)) + 1j * rng.standard_normal((q, nb))
        bounds = np.array([[2, 18], [0, 20], [4, 14]], dtype=np.int32)

        A_np = np.swapaxes(psi_l, 1, 2).reshape(q, mu * ns, nb)
        B_np = np.swapaxes(np.conj(psi_r), 2, 3).reshape(q, nb, mu * ns)
        w_eff = w.copy()
        for i in range(q):
            w_eff[i, :bounds[i, 0]] = 0
            w_eff[i, bounds[i, 1]:] = 0
        ref_main = np.einsum("qmk,qk,qkn->qmn", A_np, w_eff, B_np)
        ref_part = np.einsum("qmk,qk,qkn->qmn", np.conj(A_np), w_eff, np.conj(B_np))

        A = jax.device_put(jnp.asarray(A_np), sh3)
        B4 = jax.device_put(jnp.asarray(psi_r), sh4_r)
        W = jnp.asarray(w_eff)
        Bnd = jnp.asarray(bounds)

        g1 = panel_matmul(A, B4, mesh=mesh, panel_bytes=16384, bounds=Bnd, weights=W,
                          partner=False, conj_b=True)
        g2, p2 = panel_matmul(A, B4, mesh=mesh, panel_bytes=16384, bounds=Bnd, weights=W,
                              partner=True, conj_b=True)
        g3, p3 = panel_matmul(A, B4, mesh=mesh, panel_bytes=16384, bounds=None, weights=W,
                              partner=True, conj_b=True)
        assert float(np.max(np.abs(np.asarray(g1) - ref_main))) < 1e-12
        assert float(np.max(np.abs(np.asarray(g2) - ref_main))) < 1e-12
        assert float(np.max(np.abs(np.asarray(p2) - ref_part))) < 1e-12
        assert float(np.max(np.abs(np.asarray(g3) - ref_main))) < 1e-12
        assert float(np.max(np.abs(np.asarray(p3) - ref_part))) < 1e-12

    # AOT temp check: scanning row windows with pinned 4-D faces must NOT copy
    # the full face into XLA temp (temp must remain O(R/mu) in nb, < 0.85*F_one
    # at nb=1024; Wave 24M's double-buffered active while_loop + tail adds 2*G_tile
    # constant O(R*mu) CPU temp while keeping psi_r zero-copied).
    q, nb, ns, mu, R = 4, 1024, 2, 128, 16
    F_one = (q * nb * ns * mu * 16) // 4
    L_s = jax.ShapeDtypeStruct((q, ns, mu, nb), jnp.complex128, sharding=sh4_l)
    R_s = jax.ShapeDtypeStruct((q, nb, ns, mu), jnp.complex128, sharding=sh4_r)
    W_s = jax.ShapeDtypeStruct((q, nb), jnp.complex128, sharding=NamedSharding(mesh, P()))
    Bnd_s = jax.ShapeDtypeStruct((q, 2), jnp.int32, sharding=NamedSharding(mesh, P()))

    def _win(x, s):
        return shard_map(
            lambda a, idx: jax.lax.dynamic_slice_in_dim(
                with_layout_constraint(a, Layout(major_to_minor=(0, 1, 2, 3))),
                idx, R, axis=2),
            mesh=mesh, in_specs=(P(None, None, "x", "y"), P()),
            out_specs=P(None, None, "x", "y"), check_vma=False,
        )(x, s)

    @jax.jit
    def _scan_face(psi_l, psi_r, bnd, w):
        def body(acc, s):
            A = merge_spin_centroid(_win(psi_l, s), 1, 2)
            G = panel_matmul(A, psi_r, mesh=mesh, panel_bytes=65536, bounds=bnd,
                             weights=w, conj_b=True)
            return acc + jnp.sum(G), None
        out, _ = jax.lax.scan(
            body, jnp.zeros((), jnp.complex128),
            jnp.arange(0, mu // 2, R, dtype=jnp.int32), unroll=1)
        return out

    comp = _scan_face.lower(L_s, R_s, Bnd_s, W_s).compile()
    temp_b = int(comp.memory_analysis().temp_size_in_bytes)
    # Without 4-D conj_b + layout pinning, XLA materializes 3 * F_one (~6.3 MB)
    # of hoisted transposes/conjugates; with the fix, temp stays well below 1 * F_one.
    assert temp_b < 0.85 * F_one, f"Full-face transpose/conj hoisted: temp={temp_b} vs F_one={F_one}"

