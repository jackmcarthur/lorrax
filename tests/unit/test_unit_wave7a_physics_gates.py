"""Unit tests for Wave 7A physics P0/P1 hardening and refusal gates (Lane R-C owned modules + cross-lane guards).

Covers:
1. ``gw.forces.head.Cell``: ``GATE forces_sys_dim``, 2D in-plane ``(0, 1)`` norm/mean pooling immune to
   out-of-plane vacuum ``z`` noise, and unified ``active_far`` mask eliminating ``O(1e+14)`` tiny-norm
   explosions and ``mean <= 0`` forward/backward finite-difference mismatches.
2. ``gw.forces.planewaves``: ``_energy_diff_program`` ``"mixing"`` / ``"weighted"`` preserving
   ``O(10^4..10^5)`` weakly split unequal-weight orbital mixing down to ``TOL_DEGENERACY_RY = 1e-6 Ry``
   and ``_multiplet_groups`` strict ``< TOL_DEGENERACY_RY`` alignment.
3. ``gw.forces.quadrature.carrier_rule``: ``GATE forces_quadrature`` guards for ``edge <= lowest``
   and ``any(deep) and eta <= 0``.
4. ``gw.forces.bands._real_gamma_gauge_compatible`` & ``gw.forces.kernel.Kernel.exciton_weights``:
   real-Gamma preservation with ``kernel.rotation``, off-diagonal density-matrix refusal, and
   ``exciton_weights`` survival across ``Kernel.rotated``.
5. ``gw.forces.preparation``: ``uneven_in_time`` multiplet spread, ``n_w-1``/``n_w`` truncation split,
   ``nspinor=2`` Kramers guard, ``Preparation`` spin/spinor/TRS/kgrid/carriers/multiplet gates, and
   ``Preparation.update_carriers`` ``GATE forces_carrier_reuse`` + local-only / nonlocal moment update.
6. ``vcoul.minibz.minibz_cell_nodes`` (auto-activates when Lane R-B merges).
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding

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
# 1. vcoul.minibz.minibz_cell_nodes (Lane R-B; auto-activates post-merge)
# ---------------------------------------------------------------------------

def _has_wave7a_minibz() -> bool:
    try:
        from vcoul.minibz import minibz_cell_nodes
        src = inspect.getsource(minibz_cell_nodes)
        return "Nkz=1" in src or "along Cartesian +z" in src
    except Exception:
        return False


@pytest.mark.skipif(not _has_wave7a_minibz(), reason="requires Lane R-B vcoul.minibz Wave 7A LLL/2D cubature")
def test_minibz_cell_nodes_3d_sheared_lattice_invariance():
    """Unimodularly sheared 3D lattices match reduced lattices to < 1e-10 (P0-E)."""
    from gw.forces.head import cell_slope
    from vcoul.minibz import minibz_cell_nodes

    a = 10.26
    avec = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64)
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T
    vol = float(abs(np.linalg.det(avec)))
    kgrid = (2, 2, 2)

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

    e_omit = np.linspace(2.5, 6.5, n_g - n_b)
    h_mats = np.empty((n_occ, n_g, n_g), dtype=np.complex128)
    for occ_i in range(n_occ):
        if neg_mean_band is not None and occ_i == neg_mean_band:
            e_full_i = np.concatenate([energy[0], np.full(n_g - n_b, energy[0, occ_i] - 1.5)])
        else:
            e_full_i = np.concatenate([energy[0], e_omit])
        h_mats[occ_i] = (q_full * e_full_i[None, :]) @ q_full.conj().T

    v_mats = []
    for a in range(3):
        if real_gamma:
            m = rng.standard_normal((n_g, n_g))
            s_r = 0.15 * (m - m.T)
            v_mats.append(w_rg @ (1.0j * s_r) @ w_rg.conj().T)
        else:
            m = rng.standard_normal((n_g, n_g)) + 1j * rng.standard_normal((n_g, n_g))
            v_mats.append(0.15 * (m + m.conj().T))
    if tiny_far:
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

    for bad_dim in (0, 1, 4):
        with pytest.raises(ValueError, match="GATE forces_sys_dim"):
            _run_with(bad_dim)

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

    monkeypatch.setattr(
        head, "vnl_projector_gradient_streamed_program",
        lambda *_a, **_kw: (lambda *_x: jnp.zeros((1, 3), dtype=jnp.float64)),
    )

    nu = np.array([0.25, 1.1])
    share = np.array([0.45, 0.55])
    slopes = np.array([0.5 * (m + m.T) for m in rng.normal(size=(len(nu), 3, 3))])
    if sys_dim == 2:
        slopes[:, 2, :] = 0.0
        slopes[:, :, 2] = 0.0
    if use_rg:
        pots = {i: 1.0j * rng.normal(size=(n_mu, 3)) for i in range(len(nu))}
    else:
        pots = {i: rng.normal(size=(n_mu, 3)) + 1j * rng.normal(size=(n_mu, 3)) for i in range(len(nu))}
    if sys_dim == 2:
        for i in pots:
            pots[i][:, 2] = 0.0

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

    assert np.isfinite(np.asarray(back.open)).all()
    assert np.isfinite(np.asarray(back.final)).all()
    assert float(np.max(np.abs(np.asarray(back.final)))) < 1.0e4

    dc = (c0[0] @ a_skew.T)[None]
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
    assert abs(got_mix[0, 0, 2]) > 1.0e4
    assert got_mix[0, 0, 2] == pytest.approx((r[0, 0, 2] - r_adj[0, 0, 2]) / 1.0e-5, rel=1e-12)
    assert got_mix[0, 2, 3] == pytest.approx(s[0, 2, 3], rel=1e-14)
    assert got_mix[0, 0, 1] == pytest.approx(s[0, 0, 1], rel=1e-14)

    op = rng.normal(size=(1, 4, 4)) + 1j * rng.normal(size=(1, 4, 4))
    op = 0.5 * (op + np.conj(np.swapaxes(op, -1, -2)))
    got_w = np.asarray(pw._energy_diff_program(mesh, "weighted")(
        face(np.zeros_like(op)), face(op), pw.everywhere(e, mesh),
        pw.everywhere(w, mesh), pw.everywhere(slope, mesh),
    ))
    assert got_w[0, 0, 2] == pytest.approx(op[0, 0, 2] * (1.0 / 1.0e-5), rel=1e-12)
    assert got_w[0, 2, 3] == pytest.approx(op[0, 2, 3] * (-0.4), rel=1e-14)
    assert got_w[0, 0, 1] == pytest.approx(op[0, 0, 1] * 0.3, rel=1e-14)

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
    for bad_edge in (-0.5, 0.0, 0.5 * gap, gap, np.nan):
        with pytest.raises(ValueError, match="GATE forces_quadrature"):
            quadrature.carrier_rule(rule, depth=(0.02, 0.02), lowest=gap, far=(3.9, 1.0), edge=bad_edge, eta=0.02)
    for bad_eta in (0.0, -0.01, np.nan):
        with pytest.raises(ValueError, match="GATE forces_quadrature"):
            quadrature.carrier_rule(rule, depth=(0.2, 0.0), lowest=gap, far=(3.9, 1.0), edge=3.0, eta=bad_eta)
    ok = quadrature.carrier_rule(rule, depth=(0.02, 0.02), lowest=gap, far=(3.9, 1.0), edge=3.0, eta=0.0)
    assert len(ok.points) == 0 and np.isfinite(ok.error)


# ---------------------------------------------------------------------------
# 5. bands._real_gamma_gauge_compatible, Kernel.exciton_weights, & Preparation gates
# ---------------------------------------------------------------------------

def test_real_gamma_gauge_compatible_and_kernel_exciton_weights():
    """_real_gamma_gauge_compatible gates complex/off-diag kernel dm, and Kernel.rotated preserves exciton_weights."""
    from gw.forces import bands as bands_mod
    from gw.forces.kernel import Kernel

    e_g = np.array([[-1.0, -0.5, -0.5, 0.8]])
    assert bands_mod._real_gamma_gauge_compatible(
        e_g, 4, 3, carriers=None, kernel=None,
    ) is True
    dm_cplx = np.array([[[0.0, 0.2j], [-0.2j, 0.0]]])
    assert bands_mod._real_gamma_gauge_compatible(
        e_g, 4, 3, carriers=None, kernel=NS(first=1, stop=3, density_matrix=dm_cplx),
    ) is False

    ew = np.array([0.7, 0.3], dtype=np.float64)
    kern = Kernel(
        "eg.h5", 0, 0.5, 0.4, 0.05, 0.05, (1, 1, 1),
        np.eye(2, dtype=np.complex128)[None], np.zeros((1, 2)), np.zeros((1, 1, 1, 1)), np.ones(1), 0.0,
        exciton_weights=ew,
    )
    gauge_stub = NS(is_closed=lambda lo, hi: True, submatrix=lambda lo, hi: np.eye(hi - lo, dtype=np.complex128))
    rot_k = kern.rotated(gauge_stub)
    np.testing.assert_array_equal(rot_k.exciton_weights, ew)


def test_preparation_uneven_in_time_and_carrier_reuse_gate():
    """uneven_in_time catches multiplet splits, truncation boundary splits, and nspinor=2 Kramers;
    update_carriers enforces GATE forces_carrier_reuse without ForceGroundCache."""
    from gw.forces.preparation import Preparation, uneven_in_time

    wfn_k1 = NS(kvecs=lambda k="full_bz": np.array([[0.0, 0.0, 0.0]]), nspinor=1)
    # Truncation boundary split: band 1 (weight 1.0) degenerate with omitted band 2 (weight 0.0)
    e_trunc = np.array([[-1.0, 0.5, 0.5 + 1.0e-8, 2.0]])
    w_trunc = np.array([[-1.0, 1.0]])
    assert uneven_in_time(wfn_k1, w_trunc, energy=e_trunc) == pytest.approx(1.0)

    # Clean gap at n_w=2 -> 0.0
    e_clean = np.array([[-1.0, 0.5, 1.5, 2.0]])
    assert uneven_in_time(wfn_k1, w_trunc, energy=e_clean) == pytest.approx(0.0)

    # nspinor=2 without energies at TRIM fails closed when band weights vary
    wfn_soc = NS(kvecs=lambda k="full_bz": np.array([[0.0, 0.0, 0.0]]), nspinor=2)
    assert uneven_in_time(wfn_soc, np.array([[0.0, 1.0]]), energy=None) == 1.0
    assert uneven_in_time(wfn_soc, np.array([[0.5, 0.5]]), energy=None) == 0.0

    # GATE forces_carrier_reuse when nonlocal atoms present and keep_carrier_reuse=False
    prep = object.__new__(Preparation)
    prep.levels = NS(n_stored=4)
    prep.crystal = NS(atoms=object())
    prep._keep_carrier_reuse = False
    prep._carrier_reuse = None
    with pytest.raises(ValueError, match="GATE forces_carrier_reuse"):
        prep.update_carriers(np.zeros((1, 4)))
