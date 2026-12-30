"""Unit tests for Wave 7A physics P0/P1 hardening and refusal gates.

Covers all 8 hardened components:
1. ``vcoul.minibz.minibz_cell_nodes``: 3D LLL reduction for sheared lattices, 2D exact Wigner-Seitz
   polygon Duffy-Gauss cubature (central symmetry half-edges, order=16, angular=16), ``Slab2D.q0_average``
   parity on ``wc0`` and ``dWc/dA`` at ``alpha_2D = 50, 200``, and 2D validation refusals.
2. ``gw.forces.head.Cell``: ``GATE forces_sys_dim``, 2D in-plane ``(0, 1)`` norm/mean pooling immune to
   out-of-plane vacuum ``z`` noise, and unified ``active_far`` mask eliminating ``O(1e+14)`` tiny-norm
   explosions and ``mean <= 0`` forward/backward finite-difference mismatches.
3. ``gw.forces.planewaves``: ``_energy_diff_program`` ``"mixing"`` / ``"weighted"`` preserving
   ``O(10^4..10^5)`` weakly split unequal-weight orbital mixing down to ``TOL_DEGENERACY_RY = 1e-6 Ry``
   and ``_multiplet_groups`` strict ``< TOL_DEGENERACY_RY`` alignment.
4. ``gw.forces.quadrature.carrier_rule``: ``GATE forces_quadrature`` guards for ``edge <= lowest``
   and ``any(deep) and eta <= 0``.
5. ``gw.forces.driver``: ``without_small(..., n_occ=...)`` valence/conduction separation, kernel-coupled
   ``read_weights`` / ``_refuse_split_kernel_degeneracy`` (``GATE exciton_weights_degeneracy``),
   split-band ``min(b_id_3, n_stored)`` carrier gate, ``check_net_force`` large-supercell normalization,
   and ``rpa_forces.dat`` cancelling finite-Gamma column note.
6. ``gw.gw_config.refuse_unsupported_forces``: ``GATE forces_sys_dim`` and ``GATE forces_head_policy``.
7. ``bse.bse_gradient``: ``q0_head == 'diagonal'``, ``nspin == 1``, ``trs_holds``, integer occupations,
   hard ``GATE exciton_weights_degeneracy``, last-solved-state warning, and ``GATE exciton_gradient_complex_w``.
8. ``symmetry_maps.orbit_syms``: antiunitary ``qe_operation_antiunitary`` and ``trs_allowed=False``
   refusals in ``can_symmetrize_band_tail_k``, ``symmetrize_band_tail_theta_g``,
   ``symmetrize_band_tail_pull_g``, and ``build_wyckoff_atom_orbits``.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _cpu_xla_reference_when_host_ffi_absent():
    if jax.default_backend() == "cpu" and not _host_ffi_available():
        from ffi.fft import xla_reference
        with xla_reference():
            yield
    else:
        yield


# ---------------------------------------------------------------------------
# 1. vcoul.minibz.minibz_cell_nodes (P0-E + P0-F + P1-2)
# ---------------------------------------------------------------------------

def test_minibz_cell_nodes_3d_sheared_lattice_invariance():
    """Unimodularly sheared 3D lattices match reduced lattices to < 1e-10 (P0-E)."""
    from gw.forces.head import cell_slope
    from vcoul.minibz import minibz_cell_nodes

    a = 10.26
    avec = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64)
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T
    vol = float(abs(np.linalg.det(avec)))
    kgrid = (2, 2, 2)

    # Strongly sheared unimodular basis (det == 1) that previously gave ~73% error without LLL.
    u_shear = np.array([[1, 3, -2], [0, 1, 4], [0, 0, 1]], dtype=np.float64)
    assert round(float(np.linalg.det(u_shear))) == 1
    bvec_sheared = u_shear @ bvec

    w0, vw0, dy0 = minibz_cell_nodes(bvec, kgrid, slab=False, volume=vol)
    w1, vw1, dy1 = minibz_cell_nodes(bvec_sheared, kgrid, slab=False, volume=vol)

    assert w0.sum() == pytest.approx(1.0, abs=1e-13)
    assert w1.sum() == pytest.approx(1.0, abs=1e-13)
    assert vw1.sum() == pytest.approx(vw0.sum(), rel=1e-11, abs=1e-13)

    a_mat = np.array([[0.42, 0.05, -0.02], [0.05, 0.58, 0.03], [-0.02, 0.03, 0.35]], dtype=np.float64)
    for is_log, wt0, wt1 in ((True, w0, w1), (False, vw0, vw1)):
        v0, g0 = cell_slope(a_mat, wt0, dy0, logarithm=is_log)
        v1, g1 = cell_slope(a_mat, wt1, dy1, logarithm=is_log)
        assert v1 == pytest.approx(v0, rel=1e-10, abs=1e-12)
        np.testing.assert_allclose(g1, g0, rtol=1e-10, atol=1e-12)


def test_minibz_cell_nodes_2d_slab_sheared_and_slab2d_parity():
    """2D slab cubature uses 5,376 half-edge nodes, is shear-invariant < 1e-10, and matches Slab2D < 1e-9."""
    from gw.forces.head import cell_slope
    from vcoul import CoulombGeometry, Slab2D
    from vcoul.minibz import minibz_cell_nodes

    a, c = 6.0, 28.0
    avec_hex = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]], dtype=np.float64)
    bvec_hex = 2.0 * np.pi * np.linalg.inv(avec_hex).T
    vol_hex = float(abs(np.linalg.det(avec_hex)))
    kgrid = (3, 3, 1)

    w, vw, dy = minibz_cell_nodes(bvec_hex, kgrid, slab=True, volume=vol_hex)
    assert len(w) == 3 * 7 * 16 * 16 == 5376
    assert w.sum() == pytest.approx(1.0, abs=1e-14)
    assert not dy[:, 2, :].any() and not dy[:, :, 2].any()

    # Square cell (4-gon -> 2 half-edges -> 3,584 nodes)
    bvec_sq = np.diag([2.0 * np.pi / a, 2.0 * np.pi / a, 2.0 * np.pi / c])
    w_sq, _, _ = minibz_cell_nodes(bvec_sq, (4, 4, 1), slab=True, volume=a * a * c)
    assert len(w_sq) == 2 * 7 * 16 * 16 == 3584

    # In-plane unimodular shear (det == 1) matches reduced lattice to < 1e-10
    u_2d = np.array([[1.0, 3.0, 0.0], [1.0, 4.0, 0.0], [0.0, 0.0, 1.0]])
    bvec_shear = u_2d @ bvec_hex
    ws, vws, dys = minibz_cell_nodes(bvec_shear, kgrid, slab=True, volume=vol_hex)
    assert vws.sum() == pytest.approx(vw.sum(), rel=1e-12, abs=1e-14)

    # Exact parity against Slab2D.q0_average on wc0 AND dWc/dA at alpha_2D = 50, 200
    geom = CoulombGeometry(bvec=bvec_hex, cell_volume=vol_hex)
    slab = Slab2D()
    for alpha_2d in (50.0, 200.0):
        # In 2D Ry atomic units, v(q) q^T A q ~ 8 pi z_c * q * A_2d; set A ~ alpha_2D / (4 pi c) * aniso
        a_base = (alpha_2d / (4.0 * np.pi * c)) * np.array(
            [[1.15, 0.12, 0.0], [0.12, 0.85, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64,
        )
        s_cart = -a_base
        vc0_ref, wc0_ref = slab.q0_average(geom, kgrid, S_cart=s_cart)
        # Bare <v>
        assert vw.sum() * vol_hex == pytest.approx(float(np.real(vc0_ref)), rel=1e-10)
        # Screened <v / (1 + v q^T A q)> = <v> + <v (1/eps - 1)>
        val_diff, grad_a = cell_slope(a_base, vw, dy, logarithm=False)
        wc0_got = (vw.sum() + val_diff) * vol_hex
        assert wc0_got == pytest.approx(float(np.real(wc0_ref)), rel=1e-9)

        # Sheared lattice parity on screened wc0 and derivative
        val_s, grad_s = cell_slope(a_base, vws, dys, logarithm=False)
        assert (vws.sum() + val_s) * vol_hex == pytest.approx(wc0_got, rel=1e-11)
        np.testing.assert_allclose(grad_s, grad_a, rtol=1e-10, atol=1e-12)

        # Force derivative dWc/dA against central finite difference of Slab2D.q0_average
        h = 1.0e-6 * float(np.max(np.abs(a_base)))
        for ia, ib in ((0, 0), (1, 1), (0, 1)):
            d_a = np.zeros((3, 3), dtype=np.float64)
            d_a[ia, ib] = d_a[ib, ia] = 1.0
            _, wp = slab.q0_average(geom, kgrid, S_cart=-(a_base + h * d_a))
            _, wm = slab.q0_average(geom, kgrid, S_cart=-(a_base - h * d_a))
            fd = float(np.real(wp - wm)) / (2.0 * h) / vol_hex
            analytic = float(np.sum(grad_a * d_a))
            assert analytic == pytest.approx(fd, rel=1e-9, abs=1e-12)

    # Validation refusals: Nkz != 1 and non-orthogonal slab bvec
    with pytest.raises(ValueError, match="Nkz=1"):
        minibz_cell_nodes(bvec_hex, (3, 3, 2), slab=True, volume=vol_hex)
    bvec_tilted = bvec_hex.copy()
    bvec_tilted[0, 2] = 0.05
    with pytest.raises(ValueError, match="xy plane"):
        minibz_cell_nodes(bvec_tilted, kgrid, slab=True, volume=vol_hex)
    bvec_neg_z = bvec_hex.copy()
    bvec_neg_z[2, 2] = -bvec_neg_z[2, 2]
    with pytest.raises(ValueError, match="along Cartesian \\+z"):
        minibz_cell_nodes(bvec_neg_z, kgrid, slab=True, volume=vol_hex)


# ---------------------------------------------------------------------------
# 2. gw.forces.head.Cell (P0-I + P1-1 + P1-2)
# ---------------------------------------------------------------------------

def _real_gamma_basis(g_vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(partner, W)`` where ``W`` maps ``R^{n_g}`` unitarily onto real-Gamma ``c(-G) = conj(c(G))``."""
    g_map = {tuple(int(x) for x in row): idx for idx, row in enumerate(g_vecs)}
    n_g = len(g_vecs)
    partner = np.array([g_map[(-int(r[0]), -int(r[1]), -int(r[2]))] for r in g_vecs], dtype=np.int32)
    w_mat = np.zeros((n_g, n_g), dtype=np.complex128)
    col = 0
    inv_rt2 = 1.0 / np.sqrt(2.0)
    for idx in range(n_g):
        p = int(partner[idx])
        if idx == p:
            w_mat[idx, col] = 1.0
            col += 1
        elif idx < p:
            w_mat[idx, col] = inv_rt2
            w_mat[p, col] = inv_rt2
            col += 1
            w_mat[idx, col] = 1.0j * inv_rt2
            w_mat[p, col] = -1.0j * inv_rt2
            col += 1
    assert col == n_g
    return partner, w_mat


def _make_toy_cell_inputs(
    mesh, *, sys_dim: int, seed: int = 71, tiny_far: bool = False,
    neg_mean_band: int | None = None, real_gamma: bool = False,
):
    """Build a self-contained synthetic Work for ``Cell`` with analytic ``shifted`` & ``velocity``."""
    from gw.forces import head, planewaves as pw

    rng = np.random.default_rng(seed)
    grid = (6, 6, 6)
    g_list = [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    g = np.array([g_list], dtype=np.int64)
    n_g = g.shape[1]
    live = np.ones((1, n_g), dtype=bool)
    k_crys = np.zeros((1, 3), dtype=np.float64)
    partner_1d, w_rg = _real_gamma_basis(g[0]) if real_gamma else (None, None)
    spheres = pw.Spheres(
        grid, (1, 1, 1), k_crys, np.array([0]), g, live,
        partner_1d[None] if partner_1d is not None else None, spins=1,
    )

    n_b, n_occ, n_mu = 8, 4, 8
    if real_gamma:
        q_r, _ = np.linalg.qr(rng.standard_normal((n_g, n_g)))
        q_full = w_rg @ q_r
    else:
        raw = rng.standard_normal((n_g, n_g)) + 1j * rng.standard_normal((n_g, n_g))
        q_full, _ = np.linalg.qr(raw)
    c_bands = q_full[:, :n_b].T[None].copy()
    energy = np.array([[-1.2, -0.8, -0.4, -0.1, 0.5, 0.9, 1.4, 2.0]], dtype=np.float64)

    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                    [2, 1, 0], [1, 2, 0], [0, 2, 1], [3, 1, 2]], dtype=np.int32)
    bvec = np.diag([0.8, 0.9, 0.25 if sys_dim == 2 else 1.0])
    vol = float((2.0 * np.pi) ** 3 / abs(np.linalg.det(bvec)))

    # Hermitian H_i in eigenbasis q_full so H_i |m> = e_m |m> for all stored bands m < n_b.
    # For neg_mean_band, lower only the omitted-subspace eigenvalues below e_i so mean < 0 while preserving orthogonality.
    e_omit = np.linspace(2.5, 6.5, n_g - n_b)
    h_mats = np.empty((n_occ, n_g, n_g), dtype=np.complex128)
    for occ_i in range(n_occ):
        if neg_mean_band is not None and occ_i == neg_mean_band:
            e_full_i = np.concatenate([energy[0], np.full(n_g - n_b, energy[0, occ_i] - 1.5)])
        else:
            e_full_i = np.concatenate([energy[0], e_omit])
        h_mats[occ_i] = (q_full * e_full_i[None, :]) @ q_full.conj().T

    # Fixed Hermitian velocity matrices V_a (3, n_g, n_g) for exact finite-difference tests
    v_mats = []
    for a in range(3):
        if real_gamma:
            # Purely imaginary antisymmetric in real-space basis -> Hermitian and maps real ket to purely imaginary ket
            m = rng.standard_normal((n_g, n_g))
            s_r = 0.15 * (m - m.T)
            v_mats.append(w_rg @ (1.0j * s_r) @ w_rg.conj().T)
        else:
            m = rng.standard_normal((n_g, n_g)) + 1j * rng.standard_normal((n_g, n_g))
            v_mats.append(0.15 * (m + m.conj().T))
    if tiny_far:
        # Project V_a into span(c_bands) + 1e-16 leakage outside span(c_bands)
        # Rows of c_bands[0] are columns of q_full[:, :n_b], so P_bands = c_bands[0].T @ c_bands[0].conj()
        p_span = c_bands[0].T @ c_bands[0].conj()
        for a in range(3):
            v_in = p_span @ v_mats[a] @ p_span
            v_out = (np.eye(n_g) - p_span) @ v_mats[a] @ p_span
            v_mats[a] = v_in + 1.0e-16 * (v_out + v_out.conj().T)

    return dict(
        spheres=spheres, c_bands=c_bands, energy=energy, n_b=n_b, n_occ=n_occ, n_mu=n_mu,
        pts=pts, grid=grid, bvec=bvec, vol=vol, h_mats=h_mats, v_mats=v_mats,
        sys_dim=sys_dim, real_gamma=real_gamma, w_rg=w_rg, head_mod=head, pw_mod=pw,
    )


def test_head_cell_sys_dim_gate_and_2d_inplane_pooling(cpu_mesh_2x2):
    """Cell gates sys_dim in (2, 3) and in 2D pools norm/mean strictly over in-plane axes (0, 1)."""
    from gw.forces import head, planewaves as pw

    mesh = cpu_mesh_2x2
    put = lambda a: pw.everywhere(a, mesh)

    def _run_with(sys_dim: int, z_scale: float = 1.0):
        inp = _make_toy_cell_inputs(mesh, sys_dim=sys_dim, seed=701)
        spheres, c_bands, energy = inp["spheres"], inp["c_bands"], inp["energy"]
        n_b, n_occ, n_mu = inp["n_b"], inp["n_occ"], inp["n_mu"]
        v_mats = [m.copy() for m in inp["v_mats"]]
        v_mats[2] = v_mats[2] * z_scale
        v_devs = [put(m) for m in v_mats]

        rows_b = jax.device_put(jnp.asarray(c_bands), NamedSharding(mesh, pw.ROWS))
        rows_o = jax.device_put(jnp.asarray(c_bands[:, :n_occ]), NamedSharding(mesh, pw.ROWS))
        meta = NS(sys_dim=sys_dim, mu_basis=NS(packed_indices=inp["pts"], lattice=inp["grid"], active_mask=np.ones(n_mu)))
        orb_b = pw.Orbitals(rows_b, pw.at_points(rows_b, spheres, meta, mesh), energy, 0, n_b)
        orb_o = pw.Orbitals(rows_o, pw.at_points(rows_o, spheres, meta, mesh), energy[:, :n_occ], 0, n_occ)
        h_dev = put(inp["h_mats"])
        field = NS(
            put=put, g=put(spheres.g.astype(np.int32)), k_crys=put(spheres.k_crys),
            live=put(spheres.live), vnl_pack=NS(total_R=0),
            shifted=lambda x, orb: jnp.einsum("ngh,knh->kng", h_dev, x) - x * put(orb.energy[..., None]),
        )
        wfn = NS(blat=1.0, bvec=inp["bvec"], cell_volume=inp["vol"])
        prep = NS(
            qids=np.array([0]), energy=energy, n_occ=n_occ, n_mu=n_mu, g_s=2.0,
            q_weight=np.array([1.0]), real=np.array([False]), mesh=mesh, wfn=wfn, meta=meta,
        )
        work = NS(prep=prep, stored=NS(spheres=spheres, bands=orb_b, occupied=orb_o), field=field)

        class _CellTest(head.Cell):
            def velocity(self, rows, *, axis=None):
                if axis is None:
                    return tuple(jnp.einsum("gh,knh->kng", v_devs[a], rows) for a in range(3))
                return jnp.einsum("gh,knh->kng", v_devs[int(axis)], rows)

        return _CellTest(work, [0.2, 0.9], [0.4, 0.6])

    # 1. sys_dim not in (2, 3) refused with GATE forces_sys_dim
    for bad_dim in (0, 1, 4):
        with pytest.raises(ValueError, match="GATE forces_sys_dim"):
            _run_with(bad_dim)

    # 2. 2D slab: massive out-of-plane vacuum z velocity contamination has ZERO effect on norm, mean, direct[:2,:2], wing[:,:,:2]
    c_clean = _run_with(2, z_scale=1.0)
    c_noisy = _run_with(2, z_scale=1.0e4)
    assert c_clean.slab is True and c_clean._far_axes == (0, 1)
    np.testing.assert_allclose(c_noisy.norm, c_clean.norm, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(c_noisy.mean, c_clean.mean, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(c_noisy.direct[:, :2, :2], c_clean.direct[:, :2, :2], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(c_noisy.wing[:, :, :2], c_clean.wing[:, :, :2], rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("mode", ["tiny_far", "neg_mean_band", "slab_2d", "real_gamma"])
def test_head_cell_active_far_and_2d_finite_difference_parity(cpu_mesh_2x2, monkeypatch, mode):
    """Unified active_far mask, 2D (0, 1) pooling, and real-Gamma follow keep Cell exact FD matches."""
    from gw.forces import head, planewaves as pw

    mesh = cpu_mesh_2x2
    sys_dim = 2 if mode == "slab_2d" else 3
    use_rg = (mode == "real_gamma")
    inp = _make_toy_cell_inputs(
        mesh, sys_dim=sys_dim, seed=710 + hash(mode) % 100,
        tiny_far=(mode == "tiny_far"),
        neg_mean_band=(1 if mode == "neg_mean_band" else None),
        real_gamma=use_rg,
    )
    spheres, energy = inp["spheres"], inp["energy"]
    n_b, n_occ, n_mu, n_g = inp["n_b"], inp["n_occ"], inp["n_mu"], inp["spheres"].g.shape[1]
    put = lambda a: pw.everywhere(a, mesh)
    v_devs = [put(m) for m in inp["v_mats"]]
    rng = np.random.default_rng(777)

    # Zero out VNL projector gradient (v_mats are constant, independent of atomic positions)
    monkeypatch.setattr(
        head, "vnl_projector_gradient_streamed_program",
        lambda *_a, **_kw: (lambda *_x: jnp.zeros((1, 3), dtype=jnp.float64)),
    )

    nu = np.array([0.25, 1.1])
    share = np.array([0.45, 0.55])
    # In 2D, cell_slope has zero z-row/z-col; enforce that on synthetic slopes for slab_2d
    slopes = np.array([0.5 * (m + m.T) for m in rng.normal(size=(len(nu), 3, 3))])
    if sys_dim == 2:
        slopes[:, 2, :] = 0.0
        slopes[:, :, 2] = 0.0
    if use_rg:
        # Under time-reversal at Gamma, wing potentials are purely imaginary (triggers real_follow=True).
        pots = {i: 1.0j * rng.normal(size=(n_mu, 3)) for i in range(len(nu))}
    else:
        pots = {i: rng.normal(size=(n_mu, 3)) + 1j * rng.normal(size=(n_mu, 3)) for i in range(len(nu))}
    if sys_dim == 2:
        for i in pots:
            pots[i][:, 2] = 0.0

    # Random smooth perturbation of bands (skew-Hermitian rotation) & energies & H.
    # For tiny_far, keep the band rotation inside span(c_bands) so ||r_i||^2 stays < norm_tol across [-eps, +eps]
    # (rotating out of span(c_bands) by 1e-6 would jump ||r_i||^2 from 1e-32 to 1e-12, crossing the active_far gate).
    if use_rg:
        w_rg = inp["w_rg"]
        a_r = rng.standard_normal((n_g, n_g))
        a_skew = w_rg @ (0.5 * (a_r - a_r.T)) @ w_rg.conj().T
        dh_r = rng.standard_normal((n_occ, n_g, n_g))
        dh_sym = 0.1 * (dh_r + np.swapaxes(dh_r, -1, -2))
        dh_mats = np.einsum("ga,nab,hb->ngh", w_rg, dh_sym, w_rg.conj())
    else:
        a_skew = rng.standard_normal((n_g, n_g)) + 1j * rng.standard_normal((n_g, n_g))
        a_skew = 0.5 * (a_skew - a_skew.conj().T)
        if mode == "tiny_far":
            p_span = inp["c_bands"][0].T @ inp["c_bands"][0].conj()
            a_skew = p_span @ a_skew @ p_span
        dh_raw = rng.standard_normal((n_occ, n_g, n_g)) + 1j * rng.standard_normal((n_occ, n_g, n_g))
        dh_mats = 0.1 * (dh_raw + np.conj(np.swapaxes(dh_raw, -1, -2)))
    de = rng.normal(size=energy.shape) * 0.2

    def _build_cell(eps: float):
        # Unitary perturbation U(eps) = exp(eps * a_skew) on bands, linear eps on energy & H
        evals_u, evecs_u = np.linalg.eigh(-1j * a_skew)
        u_rot = evecs_u @ np.diag(np.exp(1j * eps * evals_u)) @ evecs_u.conj().T
        c_eps = (inp["c_bands"][0] @ u_rot.T)[None]
        e_eps = energy + eps * de
        h_eps = inp["h_mats"] + eps * dh_mats

        rows_b = jax.device_put(jnp.asarray(c_eps), NamedSharding(mesh, pw.ROWS))
        rows_o = jax.device_put(jnp.asarray(c_eps[:, :n_occ]), NamedSharding(mesh, pw.ROWS))
        meta = NS(sys_dim=sys_dim, mu_basis=NS(packed_indices=inp["pts"], lattice=inp["grid"], active_mask=np.ones(n_mu)))
        orb_b = pw.Orbitals(rows_b, pw.at_points(rows_b, spheres, meta, mesh, real_gamma=use_rg), e_eps, 0, n_b, real_gamma=use_rg)
        orb_o = pw.Orbitals(rows_o, pw.at_points(rows_o, spheres, meta, mesh, real_gamma=use_rg), e_eps[:, :n_occ], 0, n_occ, real_gamma=use_rg)
        h_dev = put(h_eps)
        field = NS(
            put=put, g=put(spheres.g.astype(np.int32)), k_crys=put(spheres.k_crys),
            live=put(spheres.live), vnl_pack=NS(total_R=0),
            shifted=lambda x, orb: jnp.einsum("ngh,knh->kng", h_dev, x) - x * put(orb.energy[..., None]),
        )
        wfn = NS(blat=1.0, bvec=inp["bvec"], cell_volume=inp["vol"])
        prep = NS(
            qids=np.array([0]), energy=e_eps, n_occ=n_occ, n_mu=n_mu, g_s=2.0,
            q_weight=np.array([1.0]), real=np.array([use_rg]), mesh=mesh, wfn=wfn, meta=meta,
        )
        work = NS(prep=prep, stored=NS(spheres=spheres, bands=orb_b, occupied=orb_o), field=field)

        class _CellFD(head.Cell):
            def velocity(self, rows, *, axis=None):
                if axis is None:
                    return tuple(jnp.einsum("gh,knh->kng", v_devs[a], rows) for a in range(3))
                return jnp.einsum("gh,knh->kng", v_devs[int(axis)], rows)

        cell = _CellFD(work, nu, share)
        cell.potential = dict(pots)
        cell.slope = slopes.copy()
        return cell, c_eps

    def _objective(eps: float) -> float:
        cell, _ = _build_cell(eps)
        val = 0.0
        for i in range(len(nu)):
            # Fixed-t Lagrangian: share[i] * Tr[slope[i] * (direct[i] - 2 Re(wing[i]^H potential[i]))]
            fold_lin = np.einsum("ma,mb->ab", np.conj(cell.wing[i]), pots[i])
            a_lin = cell.direct[i] - (fold_lin + fold_lin.conj().T).real
            val += float(share[i] * np.sum(slopes[i] * a_lin))
        return val

    cell0, c0 = _build_cell(0.0)
    if mode == "tiny_far":
        assert not bool(cell0.active_far.any())
    elif mode == "neg_mean_band":
        assert cell0.active_far[0, 1] == False  # noqa: E712
        assert bool(cell0.active_far[0, [0, 2, 3]].all())
    elif mode == "real_gamma":
        assert cell0._real_gamma is True

    back = NS(
        open=pw.zeros((1, n_b, n_g), pw.ROWS, mesh),
        final=pw.zeros((1, n_occ, n_g), pw.ROWS, mesh),
        mixing=pw.zeros((1, n_b, n_b), pw.FACE, mesh),
    )
    slope = NS(pairs=[], projector=np.zeros((1, 3)))
    cell0.follow(back, slope)

    # Check zero O(1e+14) explosion on tiny_far
    assert np.isfinite(np.asarray(back.open)).all()
    assert np.isfinite(np.asarray(back.final)).all()
    assert float(np.max(np.abs(np.asarray(back.final)))) < 1.0e4

    # Exact directional derivative from Cell.follow outputs vs central finite difference!
    # d|n> = a_skew |n>  (since c_eps = c0 @ exp(eps * a_skew).T => dc = c0 @ a_skew.T)
    dc = (c0[0] @ a_skew.T)[None]
    # Note: Cell.follow puts opened on back.open (all bands), of_occupied on back.final (occ bands),
    # and the own-energy derivative on diagonal of back.mixing!
    opened_np = np.asarray(back.open)
    final_np = np.asarray(back.final)
    mix_np = np.asarray(back.mixing)
    d_orb = 2.0 * float(np.vdot(dc, opened_np).real + np.vdot(dc[:, :n_occ], final_np).real)
    d_e = float(np.sum(np.einsum("knn->kn", mix_np).real * de))
    d_h = sum(
        2.0 * float(np.vdot(np.einsum("ngh,knh->kng", dh_mats, np.asarray(orb_p.rows)), np.asarray(chi_p)).real)
        for orb_p, chi_p in slope.pairs
    )
    analytic = d_orb + d_e + d_h

    eps_fd = 1.0e-6
    fd = (_objective(eps_fd) - _objective(-eps_fd)) / (2.0 * eps_fd)
    assert analytic == pytest.approx(fd, rel=1e-6, abs=1e-8)


# ---------------------------------------------------------------------------
# 3. gw.forces.planewaves (P0-H + multiplet tolerance alignment)
# ---------------------------------------------------------------------------

def test_planewaves_energy_diff_weakly_split_mixing_and_multiplet_boundary(cpu_mesh_2x2):
    """P0-H: weakly split (1e-6..1e-4 Ry) unequal-weight bands preserve O(10^4..10^5) mixing; _multiplet_groups uses <."""
    from gw.degen_average import TOL_DEGENERACY_RY
    from gw.forces import planewaves as pw

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(703)
    # Pair (0, 1): degenerate (5e-7 < 1e-6)
    # Pair (0, 2): weakly split (1e-5 in [1e-6, 1e-4)) with UNEQUAL weights
    # Pair (2, 3): weakly split (4e-5 in [1e-6, 1e-4)) with EQUAL weights
    e = np.array([[0.0, 5.0e-7, 1.0e-5, 5.0e-5]])
    r = rng.normal(size=(1, 4, 4)) + 1j * rng.normal(size=(1, 4, 4))
    r_adj = np.conj(np.swapaxes(r, -1, -2))
    s = rng.normal(size=(1, 4, 4)) + 1j * rng.normal(size=(1, 4, 4))
    w = np.array([[0.0, 0.0, 1.0, 1.0]])
    slope = np.array([[0.3, 0.3, -0.4, -0.4]])

    face = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.FACE))
    got_mix = np.asarray(pw._energy_diff_program(mesh, "mixing")(
        face(r), face(r_adj), face(s), pw.everywhere(e, mesh), pw.everywhere(w, mesh),
    ))
    # Unequal weights at |d| = 1e-5 Ry MUST divide cleanly -> O(1e5), NOT fallback to s!
    assert abs(got_mix[0, 0, 2]) > 1.0e4
    assert got_mix[0, 0, 2] == pytest.approx((r[0, 0, 2] - r_adj[0, 0, 2]) / 1.0e-5, rel=1e-12)
    # Equal weights at |d| = 4e-5 Ry use exact Taylor slope s
    assert got_mix[0, 2, 3] == pytest.approx(s[0, 2, 3], rel=1e-14)
    # Degenerate |d| = 5e-7 < 1e-6 uses s
    assert got_mix[0, 0, 1] == pytest.approx(s[0, 0, 1], rel=1e-14)

    # Mode "weighted": exact 2-state finite-difference verification at Delta E = 1e-5 Ry!
    op = rng.normal(size=(1, 4, 4)) + 1j * rng.normal(size=(1, 4, 4))
    op = 0.5 * (op + np.conj(np.swapaxes(op, -1, -2)))
    got_w = np.asarray(pw._energy_diff_program(mesh, "weighted")(
        face(np.zeros_like(op)), face(op), pw.everywhere(e, mesh),
        pw.everywhere(w, mesh), pw.everywhere(slope, mesh),
    ))
    # (0, 2): unequal weights (dw = 1.0, d = 1e-5) -> coeff = +1e5!
    assert got_w[0, 0, 2] == pytest.approx(op[0, 0, 2] * (1.0 / 1.0e-5), rel=1e-12)
    # (2, 3): equal weights (dw = 0, |d| = 4e-5 < 1e-4) -> fallback to mean slope -0.4!
    assert got_w[0, 2, 3] == pytest.approx(op[0, 2, 3] * (-0.4), rel=1e-14)
    # (0, 1): degenerate (|d| = 5e-7 < 1e-6) -> fallback to mean slope 0.3!
    assert got_w[0, 0, 1] == pytest.approx(op[0, 0, 1] * 0.3, rel=1e-14)

    # _multiplet_groups strict `< TOL_DEGENERACY_RY` boundary alignment
    e_bound = np.array([0.0, TOL_DEGENERACY_RY, TOL_DEGENERACY_RY + 0.5 * TOL_DEGENERACY_RY, 1.0])
    assert pw._multiplet_groups(e_bound, 4) == [(0, 1), (1, 3), (3, 4)]


# ---------------------------------------------------------------------------
# 4. gw.forces.quadrature (P1 NaN / ZeroDivisionError guards)
# ---------------------------------------------------------------------------

def test_quadrature_carrier_rule_edge_and_eta_guards():
    """carrier_rule refuses edge <= lowest and any(deep) with eta <= 0 via GATE forces_quadrature."""
    from gw.forces import quadrature

    gap = 0.1
    rule = quadrature.response_rule(gap, 4.0)
    # edge <= lowest -> GATE forces_quadrature (no NaN)
    for bad_edge in (-0.5, 0.0, 0.5 * gap, gap, np.nan):
        with pytest.raises(ValueError, match="GATE forces_quadrature"):
            quadrature.carrier_rule(rule, depth=(0.02, 0.02), lowest=gap, far=(3.9, 1.0), edge=bad_edge, eta=0.02)
    # deep carrier (depth > 0.75 * gap) with eta <= 0 -> GATE forces_quadrature (no ZeroDivisionError)
    for bad_eta in (0.0, -0.01, np.nan):
        with pytest.raises(ValueError, match="GATE forces_quadrature"):
            quadrature.carrier_rule(rule, depth=(0.2, 0.0), lowest=gap, far=(3.9, 1.0), edge=3.0, eta=bad_eta)
    # Shallow carrier with eta == 0.0 still succeeds cleanly
    ok = quadrature.carrier_rule(rule, depth=(0.02, 0.02), lowest=gap, far=(3.9, 1.0), edge=3.0, eta=0.0)
    assert len(ok.points) == 0 and np.isfinite(ok.error)


# ---------------------------------------------------------------------------
# 5. gw.forces.driver (P0-J, P0-K, P1-3, P2-1, P2-3)
# ---------------------------------------------------------------------------

def test_driver_without_small_conserves_val_cond_and_kernel_gates(tmp_path, caplog, monkeypatch):
    """without_small(n_occ), kernel degeneracy gates, split-band carrier gate, check_net_force, and rpa header."""
    from gw.forces import driver, energies, preparation as forces_prep
    from gw.forces.kernel import Kernel

    # 1. without_small with n_occ separates valence & conduction (conserving signed n_e and n_h independently)
    p_signed = np.array([
        [0.0005, 0.4995, -0.0004, -0.9996, 0.0003, 0.9997, -0.0002, -0.4998],
    ])
    out = driver.without_small(p_signed, share=2.0e-3, n_occ=4)
    # Tiny entries pruned in both halves, but valence (+ and -) and conduction (+ and -) sums stay exact!
    assert out[0, 0] == 0.0 and out[0, 2] == 0.0 and out[0, 4] == 0.0 and out[0, 6] == 0.0
    assert np.sum(out[:, :4]) == pytest.approx(np.sum(p_signed[:, :4]), abs=1e-14)
    assert np.sum(out[:, 4:]) == pytest.approx(np.sum(p_signed[:, 4:]), abs=1e-14)
    assert np.sum(np.maximum(out[:, :4], 0.0)) == pytest.approx(0.5, abs=1e-14)
    assert np.sum(np.maximum(-out[:, :4], 0.0)) == pytest.approx(1.0, abs=1e-14)
    assert np.sum(np.maximum(out[:, 4:], 0.0)) == pytest.approx(1.0, abs=1e-14)
    assert np.sum(np.maximum(-out[:, 4:], 0.0)) == pytest.approx(0.5, abs=1e-14)

    # 2. read_weights on kernel file refuses split degenerate multiplet (never silently averages p!)
    k_crys = np.array([[0.0, 0.0, 0.0]])
    e_deg = np.array([[-1.0, -1.0, 1.0, 1.0]])
    eg_bad = tmp_path / "eg_bad.h5"
    with h5py.File(eg_bad, "w") as f:
        f["density"] = np.array([[-1.0, 0.0, 1.0, 0.0]])
        f["pair_distribution"] = np.zeros((1, 2, 2))
    with pytest.raises(ValueError, match="GATE exciton_weights_degeneracy"):
        driver.read_weights(str(eg_bad), 1, n_occ=2, k_crys=k_crys, energy=e_deg, mesh=None)

    # Uniform degenerate weights in kernel file pass without modifying p
    eg_ok = tmp_path / "eg_ok.h5"
    p_unif = np.array([[-0.5, -0.5, 0.5, 0.5]])
    with h5py.File(eg_ok, "w") as f:
        f["density"] = p_unif
        f["pair_distribution"] = np.zeros((1, 2, 2))
    got_p, _ = driver.read_weights(str(eg_ok), 1, n_occ=2, k_crys=k_crys, energy=e_deg, mesh=None)
    np.testing.assert_array_equal(got_p, p_unif)

    # 3. _refuse_split_kernel_degeneracy refuses both unequal diagonal AND off-diagonal inside degenerate multiplet
    dm_diag_split = np.diag([-1.0, 0.0, 0.5, 0.5])[None].astype(np.complex128)
    k_diag = Kernel("eg.h5", 0, 0.5, 0.4, 0.05, 0.05, (1, 1, 1), dm_diag_split, None, np.zeros((1, 4)))
    with pytest.raises(ValueError, match="GATE exciton_weights_degeneracy"):
        driver._refuse_split_kernel_degeneracy(k_diag, e_deg)

    dm_off = np.diag([-0.5, -0.5, 0.5, 0.5])[None].astype(np.complex128)
    dm_off[0, 0, 1] = dm_off[0, 1, 0] = 0.25
    k_off = Kernel("eg.h5", 0, 0.5, 0.4, 0.05, 0.05, (1, 1, 1), dm_off, None, np.zeros((1, 4)))
    with pytest.raises(ValueError, match="GATE exciton_weights_degeneracy"):
        driver._refuse_split_kernel_degeneracy(k_off, e_deg)

    # 4. Split-band deck (meta.b_id_3 = 10 > n_stored = 6) refuses weights above band 6 via GATE gw_density_window
    e_6 = np.array([[-1.0, -0.5, 0.0, 1.0, 1.5, 2.0, 2.5, 3.0]])
    f_6 = np.array([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    p_7 = np.array([[0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
    wfn_stub = NS(ntran=1, kvecs=lambda k="full_bz": np.zeros((1, 3)))
    sym_stub = NS(nk_tot=1, q_irr_full_idx=np.array([0]))
    meta_split = NS(b_id_3=10, b_id_4_chi_user=6)
    cfg = NS(input_dir=str(tmp_path), forces=NS(rpa=False, density_file="x.h5", density_state=1, frequencies=0),
             sigma=NS(regularization_ev=0.1))
    with monkeypatch.context() as mp:
        mp.setattr("gw._bank_quadrature.response_weights", lambda *_a, **_kw: (e_6, f_6, None, None, {"band_stop": 6}))
        mp.setattr(driver, "read_weights", lambda *_a, **_kw: (p_7.copy(), "weights"))
        mp.setattr("gw.forces.kernel.read_kernel", lambda *_a, **_kw: None)
        with pytest.raises(ValueError, match="GATE gw_density_window: got: weights up to band 7; want: none above band 6"):
            driver.run_forces(None, wfn_stub, meta_split, cfg, sym=sym_stub, V_q=None, zeta_source=None, mesh_xy=None)

    # 5. check_net_force normalizes cleanly for 1000-atom supercell (no false warn at 0.01 meV/bohr/atom)
    caplog.set_level("INFO")
    f_1000 = np.zeros((1000, 3), dtype=np.float64)
    f_1000[::2, 0] = 10.01
    f_1000[1::2, 0] = -9.99                                         # per-atom drift = 0.01 meV/bohr/atom, |sum F| = 10
    caplog.clear()
    driver.check_net_force("RPA force", f_1000)
    assert not any(r.levelname == "WARNING" for r in caplog.records)
    assert any("meV/bohr/atom" in r.message for r in caplog.records)

    f_1000_bad = np.zeros((1000, 3), dtype=np.float64)
    f_1000_bad[::2, 0] = 11.0
    f_1000_bad[1::2, 0] = -9.0                                      # per-atom drift = 1.0 meV/bohr/atom (10% of RMS!)
    caplog.clear()
    driver.check_net_force("RPA force", f_1000_bad)
    assert any(r.levelname == "WARNING" for r in caplog.records)

    # 6. rpa_forces.dat header clarifies cancelling finite-Gamma exchange/trace term on columns 2 & 3
    class _StubPrep:
        def __init__(self, *_a, **_kw):
            self.levels = NS(n_stored=4)
            self.n_mu = 4
            self.energy = np.array([[-0.5, 4.0]])
            self.receipt = {"seconds": {}, "cell_energy_ev": -0.1}
        def lap(self, *_a, **_kw): pass
        def release(self): pass

    class _StubWork:
        rule = NS(nu=[1.0], tau=[1.0])
        field = NS(force=lambda *_a, **_kw: np.array([[0.01, 0.0, 0.0], [-0.01, 0.0, 0.0]]))
        @classmethod
        def of(cls, *_a, **_kw): return cls()
        def release(self): pass

    cfg_rpa = NS(input_dir=str(tmp_path), forces=NS(rpa=True, density_file="", density_state=1, frequencies=4),
                 sigma=NS(regularization_ev=0.1))
    wfn_rpa = NS(ntran=1, atom_types=np.array([14, 14]))
    with monkeypatch.context() as mp:
        mp.setattr(forces_prep, "Preparation", _StubPrep)
        mp.setattr(energies, "Workspace", _StubWork)
        mp.setattr(energies, "rpa_correlation", lambda _w: (0.1, "s_c"))
        mp.setattr(energies, "exchange_minus_xc", lambda _w: (0.05, "s_x"))
        driver.run_forces(None, wfn_rpa, None, cfg_rpa, sym=None, V_q=None, zeta_source=None, mesh_xy=None)
    header_text = (tmp_path / "rpa_forces.dat").read_text(encoding="utf-8")
    assert "columns 2" in header_text and "finite-Gamma" in header_text


# ---------------------------------------------------------------------------
# 6. gw.gw_config.refuse_unsupported_forces (P1-3)
# ---------------------------------------------------------------------------

def test_gw_config_refuse_unsupported_forces_dim_and_head_overrides(tmp_path):
    """refuse_unsupported_forces gates sys_dim in (2, 3) and incompatible q->0 head overrides."""
    from gw.gw_config import LorraxConfig, refuse_unsupported_forces

    def _parse(extra: str, *, sys_dim: int = 3):
        deck = tmp_path / "gw.in"
        deck.write_text(
            f"[cohsex]\nsys_dim = {sys_dim}\nwfn_file = WFN.h5\nnumber_bands = 30\nnval = 4\nncond = 4\n"
            f"compute_mode = tangential\nw_band_tail = true\nrpa_forces = true\n{extra}"
        )
        return LorraxConfig.from_input_file(
            str(deck), resolve_hardware=False, runtime_platform="cpu", print_fn=lambda *_: None,
        )

    # Valid 3D and 2D force decks succeed
    assert _parse("", sys_dim=3).sys_dim == 3
    assert _parse("", sys_dim=2).sys_dim == 2

    # Unsupported sys_dim refused directly in refuse_unsupported_forces
    for bad_dim in (0, 1):
        cfg_stub = NS(
            sys_dim=bad_dim,
            forces=NS(rpa=True, density_file="", only=False, density_state=1, frequencies=0),
            screening=NS(w_band_tail=True),
            head=None,
        )
        with pytest.raises(ValueError, match="GATE forces_sys_dim"):
            refuse_unsupported_forces(cfg_stub)

    # Incompatible q->0 head overrides refused with GATE forces_head_policy
    for override in (
        "head_dense_file = dipole_dense.h5\n",
        "vhead = 1.25\n",
        "whead_0freq = 0.5\n",
        "whead_imfreq = 0.3\n",
        "wcoul0_source = epshead\n",
        "head_minibz_average = true\n",
    ):
        with pytest.raises(ValueError, match="GATE forces_head_policy"):
            _parse(override)


# ---------------------------------------------------------------------------
# 7. bse.bse_gradient gates (P1-2, P1-3, P2-2)
# ---------------------------------------------------------------------------

def test_bse_gradient_physics_gates_and_last_state_warning(cpu_mesh_2x2, caplog):
    """bse_gradient enforces q0_head, nspin, trs_holds, occupations, split degeneracy, complex W_R, and warns on last state."""
    from bse import bse_gradient
    from tests.unit.test_unit_bse_gradient import N_C, N_V, _data, _model, _solve

    mesh = cpu_mesh_2x2
    m = _model(np.random.default_rng(707))
    evals, evecs = _solve(m)
    x_pad = np.pad(evecs[:4], ((0, 0), (0, N_C % 2), (0, N_V % 2), (0, 0)))[:, None]
    x_dev = jax.device_put(jnp.asarray(x_pad), NamedSharding(mesh, P(None, None, "x", "y", None)))
    data = _data(m, mesh)

    # 1. q0_head != "diagonal" -> GATE exciton_gradient_q0_head
    for bad_q0 in ({}, {"q0_head": "rank1"}, {"q0_head": None}):
        d_bad = {k: v for k, v in data.items() if k != "q0_head"} | bad_q0
        with pytest.raises(ValueError, match="GATE exciton_gradient_q0_head"):
            bse_gradient.exciton_gradient(d_bad, mesh, x_dev, evals[:4], (1.0,))

    # 2. nspin != 1 -> GATE exciton_gradient_spin
    with pytest.raises(ValueError, match="GATE exciton_gradient_spin"):
        bse_gradient.exciton_gradient(data | {"nspin": 2}, mesh, x_dev, evals[:4], (1.0,))

    # 3. trs_holds is False -> GATE exciton_gradient_trs
    for trs_override in ({"trs_holds": False}, {"wfn": NS(trs_holds=False)}, {"sym": NS(trs_allowed=False)}):
        with pytest.raises(ValueError, match="GATE exciton_gradient_trs"):
            bse_gradient.exciton_gradient(data | trs_override, mesh, x_dev, evals[:4], (1.0,))

    # 4. Fractional occupations -> GATE exciton_gradient_occupations
    with pytest.raises(ValueError, match="GATE exciton_gradient_occupations"):
        bse_gradient.exciton_gradient(data | {"f_v": np.full((6, N_V), 0.85)}, mesh, x_dev, evals[:4], (1.0,))
    with pytest.raises(ValueError, match="GATE exciton_gradient_occupations"):
        bse_gradient.exciton_gradient(data | {"f_c": np.full((6, N_C), 0.15)}, mesh, x_dev, evals[:4], (1.0,))
    with pytest.raises(ValueError, match="GATE exciton_gradient_occupations"):
        occ_bad = np.concatenate([np.ones((6, N_V)), np.full((6, N_C), 0.05)], axis=1)
        bse_gradient.exciton_gradient(data | {"occ": occ_bad}, mesh, x_dev, evals[:4], (1.0,))

    # 5. Split degenerate exciton level -> hard GATE exciton_weights_degeneracy; equal weights pass!
    evals_deg = evals[:4].copy()
    evals_deg[1] = evals_deg[0] + 1.0e-5
    with pytest.raises(ValueError, match="GATE exciton_weights_degeneracy"):
        bse_gradient.exciton_gradient(data, mesh, x_dev, evals_deg, (1.0, 0.0))

    # 6. Highest weighted exciton == last solved state -> logs warning (P2-2)
    caplog.set_level("WARNING")
    caplog.clear()
    bse_gradient.exciton_gradient(data, mesh, x_dev, evals[:2], (0.5, 0.5))
    assert any("last solved state" in r.message for r in caplog.records)

    # Not the last solved state -> no last-state warning
    caplog.clear()
    bse_gradient.exciton_gradient(data, mesh, x_dev, evals[:4], (1.0,))
    assert not any("last solved state" in r.message for r in caplog.records)

    # 7. Complex W_R (max|Im(W_R)| > 1e-8 * max|W_R|) -> GATE exciton_gradient_complex_w
    w_cplx = np.asarray(data["W_R"]) + 1.0e-4j * np.ones_like(np.asarray(data["W_R"]))
    data_cplx = data | {"W_R": jax.device_put(jnp.asarray(w_cplx), data["W_R"].sharding)}
    with pytest.raises(ValueError, match="GATE exciton_gradient_complex_w"):
        bse_gradient.exciton_gradient(data_cplx, mesh, x_dev, evals[:4], (1.0,))


# ---------------------------------------------------------------------------
# 8. symmetry_maps.orbit_syms SOC antiunitary & TRS gates (P1-3)
# ---------------------------------------------------------------------------

def test_orbit_syms_refuses_antiunitary_and_disabled_trs(cpu_mesh_2x2):
    """can_symmetrize_band_tail_k, theta_g, pull_g, and build_wyckoff_atom_orbits refuse antiunitary / trs_allowed=False."""
    from symmetry_maps import (
        build_wyckoff_atom_orbits,
        can_symmetrize_band_tail_k,
        symmetrize_band_tail_pull_g,
        symmetrize_band_tail_theta_g,
    )
    from tests.unit.test_unit_band_tail_sym_g import _make_crystal_sym, _si_diamond_geometry

    avec, atom_crys, atom_z = _si_diamond_geometry()
    sym_ok, _ = _make_crystal_sym(avec, atom_crys, atom_z, exact_r_cart=True)
    fft_grid = (8, 8, 8)
    n_sp = int(sym_ok.sym_matrices.shape[0])

    # Sanity: valid non-magnetic sym with trs_allowed=True and all-unitary ops passes
    ok, reason = can_symmetrize_band_tail_k(sym_ok, fft_grid)
    assert ok and reason == ""
    assert build_wyckoff_atom_orbits(sym_ok, atom_crys, atom_z, fft_grid).n_spatial == n_sp

    # Mock without trs_allowed / qe_operation_antiunitary attributes continues to work cleanly
    sym_minimal = NS(sym_matrices=sym_ok.sym_matrices, translations=sym_ok.translations)
    assert build_wyckoff_atom_orbits(sym_minimal, atom_crys, atom_z, fft_grid).n_spatial == n_sp

    sh = NamedSharding(cpu_mesh_2x2, P(("x", "y"), None, None))
    arr = jax.device_put(np.zeros((16, 1, 42), dtype=np.float64), sh)
    g_int = np.zeros((16, 3), dtype=np.int32)
    partner = np.tile(np.arange(4, dtype=np.int32), 4)

    # Case A: antiunitary magnetic symmetry operation present
    anti_flags = np.zeros(n_sp, dtype=bool)
    anti_flags[1] = True
    sym_anti = NS(**vars(sym_ok))
    sym_anti.qe_operation_antiunitary = anti_flags

    ok_a, reason_a = can_symmetrize_band_tail_k(sym_anti, fft_grid)
    assert not ok_a and "antiunitary" in reason_a
    with pytest.raises(ValueError, match="GATE symmetrize_band_tail_theta_g_antiunitary"):
        symmetrize_band_tail_theta_g(arr, sym_anti, fft_grid, g_int, partner, mesh=cpu_mesh_2x2)
    with pytest.raises(ValueError, match="GATE symmetrize_band_tail_pull_g_antiunitary"):
        symmetrize_band_tail_pull_g(arr, sym_anti, fft_grid, g_int, partner, mesh=cpu_mesh_2x2)
    with pytest.raises(ValueError, match="GATE build_wyckoff_atom_orbits_antiunitary"):
        build_wyckoff_atom_orbits(sym_anti, atom_crys, atom_z, fft_grid)

    # Case B: trs_allowed explicitly False
    sym_notrs = NS(**vars(sym_ok))
    sym_notrs.trs_allowed = False

    ok_t, reason_t = can_symmetrize_band_tail_k(sym_notrs, fft_grid)
    assert not ok_t and "trs_allowed" in reason_t
    with pytest.raises(ValueError, match="GATE symmetrize_band_tail_theta_g_trs"):
        symmetrize_band_tail_theta_g(arr, sym_notrs, fft_grid, g_int, partner, mesh=cpu_mesh_2x2)
    with pytest.raises(ValueError, match="GATE symmetrize_band_tail_pull_g_trs"):
        symmetrize_band_tail_pull_g(arr, sym_notrs, fft_grid, g_int, partner, mesh=cpu_mesh_2x2)
    with pytest.raises(ValueError, match="GATE build_wyckoff_atom_orbits_trs"):
        build_wyckoff_atom_orbits(sym_notrs, atom_crys, atom_z, fft_grid)


# ---------------------------------------------------------------------------
# 9. kernel.rotation x Wave 7A gates & StoredBands real_gamma preservation
# ---------------------------------------------------------------------------

def test_kernel_rotation_with_wave7a_gates_and_real_gamma_stored_bands(cpu_mesh_2x2, tmp_path):
    """Rotated exciton_gradient.h5 skips DFT-basis multiplet checks while still guarding the rotation
    window edges and keeping StoredBands real-Gamma speedup on occupied/stored bands."""
    import h5py
    from gw.forces import bands as bands_mod, driver

    mesh = cpu_mesh_2x2
    k_crys = np.array([[0.0, 0.0, 0.0]])
    # Bands 1 & 2 are degenerate, bands 4 & 5 are degenerate.
    energy = np.array([[-1.0, -0.5, -0.5, 0.3, 0.8, 0.8, 1.5]])

    # 1. read_weights: without "rotation", uneven weights across degenerate bands 1 & 2 refuse;
    #    with "rotation" present, DFT-basis multiplet refusal is bypassed.
    p_split = np.array([[0.0, -1.0, 0.0, 1.0, 0.0, 0.0]])
    f_norot = str(tmp_path / "grad_norot.h5")
    f_rot = str(tmp_path / "grad_rot.h5")
    for path, with_rot in ((f_norot, False), (f_rot, True)):
        with h5py.File(path, "w") as f:
            f["density"] = p_split
            f["kpts"] = k_crys
            f["pair_distribution"] = np.zeros((1, 2, 2))
            if with_rot:
                f["rotation"] = np.eye(4, dtype=np.complex128)[None]
    with pytest.raises(ValueError, match="GATE exciton_weights_degeneracy"):
        driver.read_weights(f_norot, 1, n_occ=3, k_crys=k_crys, energy=energy, mesh=mesh)
    got_p, _ = driver.read_weights(f_rot, 1, n_occ=3, k_crys=k_crys, energy=energy, mesh=mesh)
    np.testing.assert_allclose(got_p, p_split)

    # 2. _refuse_split_kernel_window with explicit rotation window [first, stop):
    #    [1, 5) splits the (4, 5) multiplet at stop=5 -> MUST refuse; [1, 6) is multiplet-closed -> passes!
    k_stub = NS(path=f_rot, first=1, stop=4)
    with pytest.raises(ValueError, match="GATE exciton_gradient_orbitals"):
        driver._refuse_split_kernel_window(k_stub, energy, first=1, stop=5)
    driver._refuse_split_kernel_window(k_stub, energy, first=1, stop=6)

    # 3. StoredBands keeps real-Gamma gauge on occupied/stored bands when prep.states is set (kernel.rotation).
    #    Verify _real_gamma_gauge_compatible accepts carriers=None, kernel=None even if kernel has off-diag dm.
    e_g = np.array([[-1.0, -0.5, -0.5, 0.8]])
    assert bands_mod._real_gamma_gauge_compatible(
        e_g, 4, 3, carriers=None, kernel=None,
    ) is True
    dm_cplx = np.array([[[0.0, 0.2j], [-0.2j, 0.0]]])
    assert bands_mod._real_gamma_gauge_compatible(
        e_g, 4, 3, carriers=None, kernel=NS(first=1, stop=3, density_matrix=dm_cplx),
    ) is False
