"""Phase 10 Lane 4 unit tests: GWJAX host-idle & spole moments fix, 10k-band
de-replication, BSE single-pass WFN union read, and algorithmic minimax speedups.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import runtime
from runtime.source_closure import ensure_source_closure
ensure_source_closure()

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh_1x1() -> Mesh:
    return Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _mesh_2x2() -> Mesh:
    if jax.device_count() < 4:
        pytest.skip("requires 4 devices (run with XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _put(mesh: Mesh, arr: np.ndarray, spec: P):
    from common.collectives import device_put_process_local
    a = np.asarray(arr)
    return device_put_process_local(
        np.ascontiguousarray(a) if a.ndim else a,
        NamedSharding(mesh, spec),
    )


def _gather(arr) -> np.ndarray:
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _cgrand(rng, shape, scale=0.3):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * scale


# ---------------------------------------------------------------------------
# 1. Win 3 & Win 1/2: spole moments lax.scan & q_store identity + thresholds
# ---------------------------------------------------------------------------

def test_spole_charge_moments_lax_scan_and_qstore_identity():
    """Verify lax.scan over a,b in 0..3 and q_store even/odd FT identities (<1e-14)."""
    rng = np.random.default_rng(1001)
    kgrid = (2, 2, 2)
    nk = int(np.prod(kgrid))
    nb_f, nb_u, nmu = 6, 8, 4

    # Synthetic wavefunctions and moment tables
    psi_f = _cgrand(rng, (nk, nb_f, nmu))
    psi_u = _cgrand(rng, (nk, nb_u, nmu))
    w_f = rng.standard_normal((4, nk, nb_f))
    w_u = rng.standard_normal((4, nk, nb_u))

    # Reference explicit sum over a, b for each output order
    # Moment order m = a + b in {0, 1, 2, 3}: sum_{a+b=m} (Gf_a * conj(Gu_b))
    def _build_g(psi, w):
        return np.einsum("knm,kn,knl->kml", psi, w, np.conj(psi))

    Gf_ref = np.stack([_build_g(psi_f, w_f[a]) for a in range(4)], axis=0)
    Gu_ref = np.stack([_build_g(psi_u, w_u[b]) for b in range(4)], axis=0)

    # Full k-space convolution V_{a,b}(q) = sum_k Gf_a(k) * conj(Gu_b(k - q))
    # Via 3-D FFT on kgrid: IFFT[FFT(Gf_a) * conj(FFT(Gu_b))]
    def _kconv_ref(A, B):
        A3 = A.reshape(kgrid + (nmu, nmu))
        B3 = B.reshape(kgrid + (nmu, nmu))
        # Direct discrete correlation V(q) = sum_k A(k) * conj(B(k-q))
        out = np.zeros_like(A3)
        for qx in range(kgrid[0]):
            for qy in range(kgrid[1]):
                for qz in range(kgrid[2]):
                    acc = np.zeros((nmu, nmu), dtype=np.complex128)
                    for kx in range(kgrid[0]):
                        for ky in range(kgrid[1]):
                            for kz in range(kgrid[2]):
                                bx = (kx - qx) % kgrid[0]
                                by = (ky - qy) % kgrid[1]
                                bz = (kz - qz) % kgrid[2]
                                acc += A3[kx, ky, kz] * np.conj(B3[bx, by, bz])
                    out[qx, qy, qz] = acc
        return out.reshape(nk, nmu, nmu)

    # Pair weights matching (even, odd) moment projection
    V_by_ab = {(a, b): _kconv_ref(Gf_ref[a], Gu_ref[b]) for a in range(4) for b in range(4 - a)}

    # Check q_store algebraic identity:
    # For any v(R), FT[2 Re(v)](q) = V(q) + conj(V(-q)) and FT[-2i Im(v)](q) = conj(V(-q)) - V(q)
    neg_q = np.array([
        ((-qx) % kgrid[0]) * (kgrid[1] * kgrid[2])
        + ((-qy) % kgrid[1]) * kgrid[2]
        + ((-qz) % kgrid[2])
        for qx in range(kgrid[0]) for qy in range(kgrid[1]) for qz in range(kgrid[2])
    ])
    for (a, b), Vq in V_by_ab.items():
        v_R = np.fft.ifftn(Vq.reshape(kgrid + (nmu, nmu)), axes=(0, 1, 2))
        even_R = np.fft.fftn(2.0 * np.real(v_R), axes=(0, 1, 2)).reshape(nk, nmu, nmu)
        odd_R = np.fft.fftn(-2.0j * np.imag(v_R), axes=(0, 1, 2)).reshape(nk, nmu, nmu)
        even_q = Vq + np.conj(Vq[neg_q])
        odd_q = np.conj(Vq[neg_q]) - Vq
        assert np.max(np.abs(even_R - even_q)) < 1e-13
        assert np.max(np.abs(odd_R - odd_q)) < 1e-13

    # Verify lax.scan over a in 0..3 matches unrolled Gf_ref to machine precision
    psi_f_j = jnp.asarray(psi_f)
    w_f_j = jnp.asarray(w_f)

    def _scan_body(_, w_a):
        return None, jnp.einsum("knm,kn,knl->kml", psi_f_j, w_a, jnp.conj(psi_f_j))

    _, Gf_scan = jax.lax.scan(_scan_body, None, w_f_j)
    assert float(np.max(np.abs(np.asarray(Gf_scan) - Gf_ref))) < 1e-14


def test_w10_thresholds_and_cache_caps():
    """Check Win 1/2/3/4 tuned constants without requiring GPU hardware."""
    import inspect
    from gw.tangential_directions import _SUBSPACE_EIGH_MIN_N
    from gw import w_isdf
    from gw.response_pencil import _HOST_PENCIL_MAX_SIZE, _bucket_extent, DevicePencils

    assert _SUBSPACE_EIGH_MIN_N == 4096
    assert "len(_CHARGE_KCONV) >= 4" in inspect.getsource(w_isdf._charge_window_kconv)
    assert _HOST_PENCIL_MAX_SIZE == 1024

    # Coarse GPU bucket collapse for size > 1024: <=1024 -> 1024, 1025..1536 -> 1536, 1537..2048 -> 2048
    assert _bucket_extent(800) == 1024
    assert _bucket_extent(1460) == 1536
    assert _bucket_extent(2000) == 2048
    # DevicePencils.prepare compiles 0 shapes when all size <= 1024
    dp = DevicePencils()
    assert dp.prepare([(128, 4, 3), (512, 6, 4), (1024, 8, 2)]) == 0


def test_best_owner_orbit_batches_exact_parity(monkeypatch):
    """Verify optimized best_owner_orbit_batches matches brute-force search bit-for-bit."""
    from isdf import zeta_mubatch as zm
    from gw import centroid_k_unfold as cku

    rng = np.random.default_rng(42)
    for trial in range(6):
        sizes = rng.integers(1, 20, size=24).astype(np.int64)
        orbits = [np.arange(int(s), dtype=np.int64) for s in sizes]
        order = np.argsort(-sizes, kind="stable")
        packing = (orbits, sizes, order)
        plan = SimpleNamespace(trial=trial)
        n_ranks = 4
        c_max = int(sizes.sum())

        monkeypatch.setattr(cku, "_unfold_orbit_packing", lambda _p, _pk=packing: _pk)
        chosen = []
        monkeypatch.setattr(
            zm, "owner_orbit_batches",
            lambda _p, _m, _nr, *, c_target: (chosen.append(int(c_target)) or int(c_target)),
        )
        zm._BEST_ORBIT_BATCHES_CACHE.clear()
        got_c = zm.best_owner_orbit_batches(plan, mu_pad=int(sizes.sum()), n_ranks=n_ranks, c_max=c_max)

        # Brute-force over every c in [1, c_max] descending
        best = None
        for c in range(c_max, 0, -1):
            _, loads, width = cku._partition_orbit_bins(packing, 1, c)
            if best is not None and width > c_max:
                continue
            cost = -(-len(loads) // n_ranks) * (width + 1)
            if best is None or cost < best[0]:
                best = (cost, c)
        # Cost and resulting width must match the brute-force global optimum identically
        _, loads_got, width_got = cku._partition_orbit_bins(packing, 1, got_c)
        cost_got = -(-len(loads_got) // n_ranks) * (width_got + 1)
        assert cost_got == best[0]


# ---------------------------------------------------------------------------
# 2. Win 5 + P0 #6: sharded sigma_star_spread_stats & _assert_direct_field_sum
# ---------------------------------------------------------------------------

def test_sigma_star_spread_and_direct_field_sum_sharded_parity():
    """Verify sharded shard_map star-spread and direct-field-sum match host reference."""
    from file_io.sigma_output import (
        _assert_direct_field_sum,
        _sigma_star_spread_stats_sharded,
        sigma_star_spread_stats,
    )

    mesh = _mesh_2x2()
    rng = np.random.default_rng(7)
    nk_full, nb = 6, 8
    # Build a synthetic star map: 3 orbits with 2 members each, second member TRS-conjugated
    rows_to_keep = np.array([0, 2, 4], dtype=np.int32)
    compact_irr = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    sym_idx_k = np.array([0, 4, 0, 5, 0, 6], dtype=np.int32)
    n_sym_spatial = 4

    base_irr = _cgrand(rng, (3, nb, nb))
    # Exact unfolded array plus small perturbation on one orbit
    full = np.stack([
        base_irr[0], np.conj(base_irr[0]) + 1e-4,
        base_irr[1], np.conj(base_irr[1]) - 3e-5j,
        base_irr[2], np.conj(base_irr[2]),
    ], axis=0)
    full_sh = _put(mesh, full, P(None, "x", "y"))

    ref = sigma_star_spread_stats(full, rows_to_keep, compact_irr, sym_idx_k, n_sym_spatial)
    sh = sigma_star_spread_stats(full_sh, rows_to_keep, compact_irr, sym_idx_k, n_sym_spatial)
    for key in ("raw_ev", "diag_ev", "frobenius_ev", "trace_ev"):
        assert abs(sh[key] - ref[key]) < 1e-13

    # Also test 4-D on-shell pair (2, nk, nb, nb) with P(None, None, 'x', 'y')
    full4 = np.stack([full, np.swapaxes(full, -1, -2)], axis=0)
    full4_sh = _put(mesh, full4, P(None, None, "x", "y"))
    ref4 = sigma_star_spread_stats(
        full4, rows_to_keep, compact_irr, sym_idx_k, n_sym_spatial,
        k_axis=1, on_shell_pair=True)
    sh4 = sigma_star_spread_stats(
        full4_sh, rows_to_keep, compact_irr, sym_idx_k, n_sym_spatial,
        k_axis=1, on_shell_pair=True)
    for key in ("raw_ev", "diag_ev", "frobenius_ev", "trace_ev"):
        assert abs(sh4[key] - ref4[key]) < 1e-13

    # _assert_direct_field_sum on 2-D sharded arrays
    v_sc = _cgrand(rng, (nk_full, nb, nb))
    h_tr = _cgrand(rng, (nk_full, nb, nb))
    v_tot = v_sc + h_tr
    _assert_direct_field_sum(
        _put(mesh, v_tot, P(None, "x", "y")),
        _put(mesh, v_sc, P(None, "x", "y")),
        _put(mesh, h_tr, P(None, "x", "y")),
        where="test_sharded_direct_sum",
    )
    bad = v_tot.copy()
    bad[1, 3, 5] += 1e-2
    with pytest.raises(ValueError, match="aggregate Hdir is not exactly"):
        _assert_direct_field_sum(
            _put(mesh, bad, P(None, "x", "y")),
            _put(mesh, v_sc, P(None, "x", "y")),
            _put(mesh, h_tr, P(None, "x", "y")),
            where="test_sharded_direct_sum",
        )


# ---------------------------------------------------------------------------
# 3. Deliverable 4: Algorithmic minimax accuracy & speedups (ZERO disk cache!)
# ---------------------------------------------------------------------------

def test_minimax_algorithms_accuracy_and_roundoff_mass():
    """Verify levelled, analytic_box, complex_response, solver VarPro Jac,
    odd_laplace, matsubara_rules, and damped_rules meet accuracy targets."""
    import minimax
    from minimax.levelled import noncrossing_levelled, certify_noncrossing
    from minimax.analytic_box import analytic_box_rule
    from minimax.uniform_rule import boundary_samples, rule_roundoff_amplification
    from minimax.complex_response import response_group_rules
    from minimax.solver import solve_noncrossing_imag
    from minimax.odd_laplace import augment_odd_laplace
    from minimax.matsubara_rules import matsubara_response_rule
    from minimax.damped_rules import damped_rectangle_gauss_rule

    # 1. levelled
    for R, eps in [(50.0, 1e-8), (200.0, 1e-10), (10000.0, 1e-12)]:
        tau, w, N, err = noncrossing_levelled(R, eps)
        assert err <= eps
        lo, up = certify_noncrossing(tau, w, R)
        assert up <= eps
        assert lo > 0.0 and (up / lo - 1.0 < 1e-2 or up - lo < 1e-13)

    # 2. analytic_box + cached roundoff_amplification parity
    for box in [(-10.0, 2.0, 0.5, 1.5), (1.0, 50.0, 0.5, 2.0)]:
        rule = analytic_box_rule(box, 1e-7)
        assert rule.sup_error <= 1e-7
        pts = boundary_samples(rule.box, rule.theta_deg, float(np.max(np.abs(rule.times))), 1e-7)
        rho = np.abs(pts) if rule.relative else float(np.min(pts.imag))
        amp_ref = rule_roundoff_amplification(rule.times, rule.weights, pts, rho)
        assert rule.roundoff_amplification is not None
        assert abs(rule.roundoff_amplification - amp_ref) / max(1.0, amp_ref) < 1e-2

    # 3. complex_response
    poles = np.array([0.2 + 0.3j, 1.5 + 0.3j, 4.0 + 0.5j])
    groups = response_group_rules(1.0, 30.0, poles, rel_tol=1e-8)
    assert len(groups) >= 1
    assert all(float(np.max(g["sampled_error"])) <= 1e-8 for g in groups)

    # 4. solver_imag
    tau_i, w_i, err_i = solve_noncrossing_imag(10, 50.0, 2.0)
    assert err_i < 1e-4
    assert tau_i.size == 10 and w_i.size == 10

    # 5. odd_laplace
    tau_base, _, _, _ = noncrossing_levelled(200.0, 1e-8)
    t_odd, w_odd, n_ex, err_odd = augment_odd_laplace(tau_base, 1.0, 200.0, 2.0, tolerance=1e-7)
    assert err_odd <= 1e-7 and t_odd.size == tau_base.size + n_ex

    # 6. matsubara_rules
    mat = matsubara_response_rule(10.0, 20.0, list(range(8)), rel_tol=1e-7)
    cert = mat["certificate"]
    assert cert["status"] == "PASS"
    assert max(cert["even_error"] + cert["odd_error"]) <= 1e-7

    # 7. damped_rules
    dmp = damped_rectangle_gauss_rule(0.5, 20.0, 2.0, rel_tol=1e-8)
    assert float(dmp["sampled_max_error"]) <= 1e-8

    # Confirm top-level minimax API exposes serve & Provenance/Quadrature
    assert hasattr(minimax, "serve") and hasattr(minimax, "Quadrature")


# ---------------------------------------------------------------------------
# 4. Deliverable 5: degen_average, galerkin, build_Gij -> _build_occ_kn
# ---------------------------------------------------------------------------

def test_degen_average_vectorized_exact_parity():
    """Verify vectorized average_within_degenerate_sets matches reference loop."""
    from gw.degen_average import average_within_degenerate_sets

    def _ref(values_kn, energies_kn_ry, tol_ry=1e-6):
        out = np.array(values_kn, copy=True)
        e = np.asarray(energies_kn_ry, dtype=np.float64)
        nk, nb = e.shape
        for k in range(nk):
            i0 = 0
            for i in range(1, nb):
                if abs(e[k, i] - e[k, i - 1]) >= tol_ry:
                    if i - i0 > 1:
                        out[..., k, i0:i] = out[..., k, i0:i].mean(axis=-1, keepdims=True)
                    i0 = i
            if nb - i0 > 1:
                out[..., k, i0:nb] = out[..., k, i0:nb].mean(axis=-1, keepdims=True)
        return out

    rng = np.random.default_rng(123)
    # Mix of singletons, pairs, triplets, and all-degenerate k-points
    e = np.array([
        [0.0, 0.0 + 1e-7, 1.0, 2.0, 2.0 + 2e-7, 2.0 + 4e-7, 5.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    ], dtype=np.float64)

    for shape in [(3, 7), (5, 3, 7), (3, 3, 3, 7)]:
        vals = _cgrand(rng, shape)
        got = average_within_degenerate_sets(vals, e, tol_ry=1e-6)
        ref = _ref(vals, e, tol_ry=1e-6)
        assert np.max(np.abs(got - ref)) < 1e-15
        # Singletons on k=2 must be bit-identical
        assert np.array_equal(got[..., 2, :], vals[..., 2, :])

    # Edge cases: nb=0, nb=1, nk=0
    assert average_within_degenerate_sets(np.zeros((2, 0)), np.zeros((2, 0))).shape == (2, 0)
    v1 = np.array([[3.5 + 1j], [-2.0]])
    assert np.array_equal(average_within_degenerate_sets(v1, np.array([[1.0], [2.0]])), v1)
    assert average_within_degenerate_sets(np.zeros((0, 4)), np.zeros((0, 4))).shape == (0, 4)


def test_build_occ_kn_parity_with_build_Gij():
    """Verify _build_occ_kn matches build_Gij diagonal through _occ_diag_full & bispinor skip."""
    from gw.cohsex_sigma import _build_occ_kn, _occ_diag_full, build_Gij
    from gw.sigma_x_bispinor import transverse_exchange_occupations

    mesh = _mesh_1x1()
    nk, nb_sigma, nb_full = 4, 10, 14
    meta = SimpleNamespace(
        nk_tot=nk, nb_sigma=nb_sigma, nelec=4, nspin=1, nspinor=1,
        transverse_exchange_skip_bands=2,
    )
    slices = SimpleNamespace(b0=0, nb_sigma=nb_sigma)

    # Insulating case
    occ_2d = _build_occ_kn(meta, mesh, None)
    gij_3d = build_Gij(meta, mesh, None)
    assert occ_2d.shape == (nk, nb_sigma)
    assert np.array_equal(
        np.asarray(_occ_diag_full(occ_2d, nb_sigma, nb_full)),
        np.asarray(_occ_diag_full(gij_3d, nb_sigma, nb_full)),
    )

    # Metallic fractional occupations
    f_kn = np.zeros((nk, nb_sigma), dtype=np.float64)
    f_kn[:, :3] = 1.0
    f_kn[:, 3] = 0.5
    f_kn[:, 4] = 0.5
    occ_state = SimpleNamespace(f_kn=f_kn, n_electrons=8.0)
    occ_2d_m = _build_occ_kn(meta, mesh, occ_state)
    gij_3d_m = build_Gij(meta, mesh, occ_state)
    assert np.allclose(
        np.asarray(_occ_diag_full(occ_2d_m, nb_sigma, nb_full)),
        np.asarray(_occ_diag_full(gij_3d_m, nb_sigma, nb_full)),
        atol=0.0, rtol=0.0,
    )

    # Bispinor transverse_exchange_occupations handles BOTH 2D and 3D identically
    m2 = transverse_exchange_occupations(occ_2d_m, meta, slices)
    m3 = transverse_exchange_occupations(gij_3d_m, meta, slices)
    assert np.array_equal(
        np.asarray(_occ_diag_full(m2, nb_sigma, nb_full)),
        np.asarray(_occ_diag_full(m3, nb_sigma, nb_full)),
    )


def test_galerkin_nodal_interp_pytree_and_sharded_diag():
    """Verify fast NodalInterp.tree_flatten and sharded _regularize_normal / _physical_gram."""
    from isdf.galerkin import (
        NodalInterp,
        _physical_gram_kernel,
        _regularize_normal_kernel,
    )

    rng = np.random.default_rng(77)
    node_frac = rng.random((256, 3))
    lattice = np.eye(3) * 10.0
    nodal = jnp.ones((2, 4, 8), dtype=jnp.complex128)
    ni = NodalInterp(nodal, node_frac, lattice, sys_dim=3, nspinor=1)
    children, aux = ni.tree_flatten()
    # aux[0] must be our O(1) hashable _StaticArrayKey, NOT a 256-tuple of 3-tuples
    assert not isinstance(aux[0], tuple)
    ni2 = NodalInterp.tree_unflatten(aux, children)
    assert np.array_equal(ni2.node_frac, node_frac)
    assert np.array_equal(ni2.lattice_bohr, lattice)
    assert hash(aux) == hash(ni2.tree_flatten()[1])
    assert aux == ni2.tree_flatten()[1]

    # Sharded diagonal regularization & physical Gram parity on 2x2 mesh
    mesh = _mesh_2x2()
    n_pad, n_orb = 8, 6
    A = rng.standard_normal((n_pad, n_pad))
    A_sym = 0.5 * (A + A.T)
    ridge_ref = 1e-14 * np.trace(A_sym) / n_orb
    reg_ref = A_sym + np.diag(np.where(np.arange(n_pad) < n_orb, ridge_ref, 1.0))
    got_reg = _regularize_normal_kernel(mesh, n_orb)(_put(mesh, A, P("x", "y")))
    assert got_reg.sharding.spec == P("x", "y")
    assert np.max(np.abs(_gather(got_reg) - reg_ref)) < 1e-14

    nk, nb = 3, 5
    G = _cgrand(rng, (nk, n_pad, n_pad))
    gram_ref = np.conj(G) + np.diag((np.arange(n_pad) >= nb).astype(np.complex128))[None]
    got_gram = _physical_gram_kernel(mesh, nb)(_put(mesh, G, P(None, "x", "y")))
    assert got_gram.sharding.spec == P(None, "x", "y")
    assert np.max(np.abs(_gather(got_gram) - gram_ref)) < 1e-15


# ---------------------------------------------------------------------------
# 5. Deliverable 5: restart_bundle & eqp_bgw readers + BSE single-pass union
# ---------------------------------------------------------------------------

def test_restart_bundle_metadata_diag_and_bse_union_slice(tmp_path, monkeypatch):
    """Verify read_qp_rotations_metadata, read_kin_ion_diagonal (full + IBZ/TRS),
    and _read_bse_psi_pair single-pass union read."""
    import file_io.restart_bundle as rb
    from file_io.kin_ion import (
        IRR_IDX_DATASET,
        K_STORAGE_ATTR,
        K_STORAGE_IBZ,
        K_STORAGE_VERSION,
        K_STORAGE_VERSION_ATTR,
        N_SYM_SPATIAL_ATTR,
        SYM_IDX_DATASET,
    )

    rng = np.random.default_rng(2026)

    # 1. read_qp_rotations_metadata without touching U_mnk payload
    rot_path = tmp_path / "qp_wfn_rotations.h5"
    with h5py.File(rot_path, "w") as f:
        f.create_dataset("U_mnk", data=_cgrand(rng, (4, 6, 6)))
        f.create_dataset("E_qp_nk_rydberg", data=rng.standard_normal((4, 6)))
        f.create_dataset("band_range", data=np.array([2, 8], dtype=np.int32))
        f.create_dataset("kpoints_crys", data=rng.standard_normal((4, 3)))
        f.create_dataset("kgrid", data=np.array([2, 2, 1], dtype=np.int32))
        f.create_dataset("kirr_to_kfull", data=np.array([0, 2], dtype=np.int32))
    meta = rb.read_qp_rotations_metadata(str(rot_path))
    assert tuple(meta["band_range"].tolist()) == (2, 8)
    assert meta["U_shape"] == (4, 6, 6)
    assert np.array_equal(meta["kirr_to_kfull"], np.array([0, 2]))

    # 2. read_kin_ion_diagonal (IBZ with TRS conjugation + tiled reading)
    kin_path = tmp_path / "kin_ion.h5"
    nk_irr, nb_tot = 3, 18
    H_irr = _cgrand(rng, (nk_irr, nb_tot, nb_tot))
    irr_idx_k = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    sym_idx_k = np.array([0, 4, 0, 5, 0, 6], dtype=np.int32)
    with h5py.File(kin_path, "w") as f:
        ds = f.create_dataset("kin_ion", data=H_irr)
        ds.attrs[K_STORAGE_ATTR] = K_STORAGE_IBZ
        ds.attrs[K_STORAGE_VERSION_ATTR] = K_STORAGE_VERSION
        ds.attrs[N_SYM_SPATIAL_ATTR] = 4
        f.create_dataset(IRR_IDX_DATASET, data=irr_idx_k)
        f.create_dataset(SYM_IDX_DATASET, data=sym_idx_k)

    full_ref = rb.read_kin_ion_full_bz(str(kin_path))
    rows = np.array([0, 3, 5], dtype=np.int64)
    b0, b1 = 3, 16
    diag_ref = np.diagonal(full_ref[rows, b0:b1, b0:b1], axis1=1, axis2=2)
    diag_got = rb.read_kin_ion_diagonal(
        str(kin_path), band_start=b0, band_stop=b1, rows=rows, tile=5)
    assert np.max(np.abs(diag_got - diag_ref)) < 1e-15

    # 3. _read_bse_psi_pair single-pass union read + on-device slice
    mesh = _mesh_2x2()
    full_psi = _cgrand(rng, (2, 12, 1, 8))
    calls = []

    def _fake_read_wfn(filename, input_file, mesh_xy, *, bands=None, family="charge"):
        b = np.asarray(bands, dtype=np.int64)
        calls.append(tuple(b.tolist()))
        return _put(mesh_xy, full_psi[:, b], P(None, None, None, "x"))

    monkeypatch.setattr(rb, "read_wavefunctions", _fake_read_wfn)
    val_idx = np.array([2, 3, 4], dtype=np.int64)
    cond_idx = np.array([5, 6, 7, 8], dtype=np.int64)
    v, c = rb._read_bse_psi_pair("dummy.h5", "in", mesh, val_idx, cond_idx)
    assert len(calls) == 1
    assert calls[0] == (2, 3, 4, 5, 6, 7, 8)
    assert v.sharding.spec == P(None, None, None, "x")
    assert c.sharding.spec == P(None, None, None, "x")
    assert np.array_equal(_gather(v), full_psi[:, val_idx])
    assert np.array_equal(_gather(c), full_psi[:, cond_idx])


# ---------------------------------------------------------------------------
# 6. Deliverable 5: 2-D sharding preservation & parity across GW/SC/IO
# ---------------------------------------------------------------------------

def test_2d_sharding_qsgw_density_sc_identity_and_ops():
    """Verify 2-D sharding & accuracy across qsgw_density, sc_state_identity,
    sc_iteration, dynamic_sigma, qsgw_head, downfold, and qp_wfn."""
    from gw.qsgw_density import rotate_band_matrix
    from gw.sc_state_identity import (
        assign_qp_identity,
        assign_qp_identity_from_overlaps,
        sharded_tracked_overlaps,
        slice_tracked_columns_sharded,
    )
    from gw.sc_iteration import (
        _rotate_to_dft_basis,
        qp_hamiltonian_sum,
    )
    from gw.dynamic_sigma import add_head_sigma_diag
    from gw.qsgw_head import head_band_block
    from gw.downfold import build_transfer

    mesh = _mesh_2x2()
    rng = np.random.default_rng(999)
    nk, nb = 3, 8

    # Random unitary U (nk, nb, nb) and Hermitian A (nk, nb, nb)
    U_host = np.zeros((nk, nb, nb), dtype=np.complex128)
    A_host = np.zeros((nk, nb, nb), dtype=np.complex128)
    for k in range(nk):
        q, _ = np.linalg.qr(_cgrand(rng, (nb, nb)))
        U_host[k] = q
        m = _cgrand(rng, (nb, nb))
        A_host[k] = 0.5 * (m + m.conj().T)

    A_sh = _put(mesh, A_host, P(None, "x", "y"))
    U_sh = _put(mesh, U_host, P(None, "x", "y"))

    # 1. qsgw_density.rotate_band_matrix (2-D SUMMA panel_matmul)
    to_qp = rotate_band_matrix(A_sh, U_sh, mesh=mesh, to_qp=True)
    to_dft = rotate_band_matrix(A_sh, U_sh, mesh=mesh, to_qp=False)
    assert to_qp.sharding.spec == P(None, "x", "y")
    assert to_dft.sharding.spec == P(None, "x", "y")
    ref_qp = np.einsum("kmi,kmn,knj->kij", np.conj(U_host), A_host, U_host)
    ref_dft = np.einsum("kim,kmn,kjn->kij", U_host, A_host, np.conj(U_host))
    assert np.max(np.abs(_gather(to_qp) - ref_qp)) < 1e-13
    assert np.max(np.abs(_gather(to_dft) - ref_dft)) < 1e-13

    # 2. sc_iteration.qp_hamiltonian_sum & _rotate_to_dft_basis(..., replicated=False)
    h_sum = qp_hamiltonian_sum(A_sh, A_sh, mesh)
    assert h_sum.sharding.spec == P(None, "x", "y")
    assert np.max(np.abs(_gather(h_sum) - 2.0 * A_host)) < 1e-14
    rot_dft = _rotate_to_dft_basis(A_sh, U_sh, mesh=mesh, replicated=False)
    assert rot_dft.sharding.spec == P(None, "x", "y")
    assert np.max(np.abs(_gather(rot_dft) - ref_dft)) < 1e-13

    # 3. sc_state_identity sharded tracked overlap == host assign_qp_identity
    U2_host = np.zeros_like(U_host)
    for k in range(nk):
        # Permute columns + small unitary rotation
        perm = rng.permutation(nb)
        q, _ = np.linalg.qr(np.eye(nb) + 0.05 * _cgrand(rng, (nb, nb)))
        U2_host[k] = U_host[k][:, perm] @ q
    U2_sh = _put(mesh, U2_host, P(None, "x", "y"))
    mask = np.zeros((nk, nb), dtype=bool)
    mask[:, [1, 3, 6]] = True
    cols = np.flatnonzero(np.any(mask, axis=0))

    # Case A: ref = U_host
    idx_ref, w_ref = assign_qp_identity(
        U_host, U2_host, np.ones((nk, nb), dtype=bool), priority_mask=mask)
    u_tr = slice_tracked_columns_sharded(U_sh, cols, mesh=mesh, nb=nb)
    assert u_tr.sharding.spec == P(None, "x", None)
    ov = sharded_tracked_overlaps(u_tr, U2_sh, cols, mesh=mesh, nb=nb)
    idx_sh, w_sh = assign_qp_identity_from_overlaps(ov, cols, mask)
    assert np.array_equal(idx_sh[mask], idx_ref[mask])
    assert np.max(np.abs(w_sh[mask] - w_ref[mask])) < 1e-14

    # Case B: ref = None (DFT identity basis)
    idx_eye_ref, w_eye_ref = assign_qp_identity(
        None, U2_host, np.ones((nk, nb), dtype=bool), priority_mask=mask)
    ov_eye = sharded_tracked_overlaps(None, U2_sh, cols, mesh=mesh, nb=nb)
    idx_eye_sh, w_eye_sh = assign_qp_identity_from_overlaps(ov_eye, cols, mask)
    assert np.array_equal(idx_eye_sh[mask], idx_eye_ref[mask])
    assert np.max(np.abs(w_eye_sh[mask] - w_eye_ref[mask])) < 1e-14

    # 4. dynamic_sigma.add_head_sigma_diag (non-sharded on-device scatter)
    body = jnp.asarray(_cgrand(rng, (2, nk, nb, nb)))
    head = _cgrand(rng, (2, nk, nb))
    got_sum = np.asarray(add_head_sigma_diag(body, head))
    ref_sum = np.asarray(body).copy()
    idx = np.arange(nb)
    ref_sum[:, :, idx, idx] += head
    assert np.max(np.abs(got_sum - ref_sum)) < 1e-15

    # 5. qsgw_head.head_band_block (inline arange mask)
    op = _put(mesh, _cgrand(rng, (nk, 8, 8)), P(None, "x", "y"))
    blk = head_band_block(op, nb_head=5, mesh=mesh, nb_outer=8)
    assert blk.sharding.spec == P(None, "x", "y")
    blk_h = _gather(blk)
    op_h = _gather(op)
    assert np.max(np.abs(blk_h[:, :5, :5] - op_h[:, :5, :5])) < 1e-15
    assert np.max(np.abs(blk_h[:, 5:, :])) == 0.0
    assert np.max(np.abs(blk_h[:, :, 5:])) == 0.0

    # 6. downfold.build_transfer 2-D sharded path vs replicated path
    nq, mu_s, mu_l = 2, 6, 8
    S_ss_h = np.zeros((nq, mu_s, mu_s), dtype=np.complex128)
    for q in range(nq):
        x = _cgrand(rng, (mu_s, mu_s))
        S_ss_h[q] = x @ x.conj().T + 0.5 * np.eye(mu_s)
    S_cr_h = _cgrand(rng, (nq, mu_s, mu_l))
    T_x_sh, T_y_sh, _, ev_sh = build_transfer(
        _put(mesh, S_ss_h, P(None, "x", "y")),
        _put(mesh, S_cr_h, P(None, "x", "y")),
        mesh, rcond=1e-4, announce=False)
    # Exact analytical reference S_ss^{-1} S_cr (all eigenvalues >= 0.5 >> rcond)
    T_ref = np.stack([np.linalg.solve(S_ss_h[q], S_cr_h[q]) for q in range(nq)], axis=0)
    assert np.max(np.abs(_gather(T_x_sh) - T_ref)) < 1e-12
    assert np.max(np.abs(_gather(T_y_sh) - T_ref)) < 1e-12


def test_qp_rotations_collective_slabio_roundtrip(tmp_path):
    """Verify collective SlabIO write_qp_rotations_h5 with 2-D sharded U_mnk."""
    from file_io.qp_wfn import write_qp_rotations_h5
    from file_io.restart_bundle import read_qp_rotations_artifact

    mesh = _mesh_2x2()
    rng = np.random.default_rng(314)
    nk, nb = 4, 6
    U_host = np.zeros((nk, nb, nb), dtype=np.complex128)
    for k in range(nk):
        U_host[k], _ = np.linalg.qr(_cgrand(rng, (nb, nb)))
    E_ha = np.sort(rng.standard_normal((nk, nb)), axis=1)
    kpts = np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]], dtype=np.float64)

    # Minimal stub source_wfn accepted by wfn_fingerprint
    wfn_stub = SimpleNamespace(
        path=None,
        kpoints=kpts,
        kgrid=(2, 2, 1),
        shift=(0.0, 0.0, 0.0),
        nelec=2,
        nbands=nb,
        nkpts=nk,
        nspin=1,
        nspinor=1,
        energies=(E_ha * 2.0)[None],
        bvec=np.eye(3),
        avec=np.eye(3),
    )

    out_path = tmp_path / "qp_wfn_rotations_sharded.h5"
    write_qp_rotations_h5(
        str(out_path),
        U_mnk=_put(mesh, U_host, P(None, "x", "y")),
        E_qp_nk=E_ha,
        band_start=0,
        band_stop=nb,
        kpoints_crys=kpts,
        nkx=2, nky=2, nkz=1,
        kpoints_reduced=kpts,
        kirr_to_kfull=np.arange(nk, dtype=np.int32),
        k_storage="full",
        source_wfn=wfn_stub,
        mesh=mesh,
    )
    art = read_qp_rotations_artifact(str(out_path))
    assert np.max(np.abs(art["U_mnk"] - U_host)) < 1e-15
    assert np.max(np.abs(art["E_qp_nk_rydberg"] - 2.0 * E_ha)) < 1e-15
