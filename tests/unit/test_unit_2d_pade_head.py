"""Unit tests for the 2D slab first-shell q1-anchored Padé-turnover q -> 0 head."""
from __future__ import annotations

import numpy as np
import pytest


def _mos2_geometry(L_z_ang: float = 15.0):
    """Monolayer MoS2 hexagonal slab CoulombGeometry (bohr units)."""
    from vcoul import CoulombGeometry
    ANG_TO_BOHR = 1.0 / 0.529177210903
    a_ang = 3.16429194
    avec = np.array([
        [a_ang, 0.0, 0.0],
        [-0.5 * a_ang, 0.5 * np.sqrt(3.0) * a_ang, 0.0],
        [0.0, 0.0, L_z_ang],
    ], dtype=np.float64) * ANG_TO_BOHR
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T
    celvol = float(abs(np.linalg.det(avec)))
    return CoulombGeometry(bvec=bvec, cell_volume=celvol)


def test_slab2d_pade_default_bit_identical():
    """Leaving pade_lambda/pade_model unset preserves bit-identical v1.0.7 Slab2D results."""
    from vcoul import Slab2D
    geom = _mos2_geometry(15.0)
    kgrid = (6, 6, 1)
    L_z = 2.0 * Slab2D.truncation_half_height(geom)
    alpha_2d = 12.52
    S0 = np.diag([-alpha_2d / (2.0 * L_z), -alpha_2d / (2.0 * L_z), -0.01]).astype(np.complex128)
    S_dyn = S0 * (1.0 / (1.0 - (0.3 + 0.2j) ** 2 / 0.5 ** 2))

    kern = Slab2D()
    vc_a, wc_a = kern.q0_average(geom, kgrid, S_cart=S0)
    vc_b, wc_b = kern.q0_average(geom, kgrid, S_cart=S0, pade_lambda=0.0, pade_model="pade_chi")
    assert complex(vc_a) == complex(vc_b)
    assert np.isclose(complex(wc_a), complex(wc_b), rtol=1e-14, atol=1e-14)

    vc_s1, wc_s1 = kern.q0_average_screened(geom, kgrid, S_carts=[S0, S_dyn])
    vc_s2, wc_s2 = kern.q0_average_screened(
        geom, kgrid, S_carts=[S0, S_dyn], pade_lambda=0.0, pade_model="pade_chi"
    )
    assert complex(vc_s1) == complex(vc_s2)
    for w1, w2 in zip(wc_s1, wc_s2):
        assert np.isclose(complex(w1), complex(w2), rtol=1e-14, atol=1e-14)


def test_slab2d_pade_chi_and_sheet_2d_physics_and_passivity():
    """Both pade_chi and sheet_2d are Herglotz-passive, match q0_average == q0_average_screened, and reduce |W^c|."""
    from vcoul import Slab2D
    geom = _mos2_geometry(15.0)
    kgrid = (6, 6, 1)
    L_z = 2.0 * Slab2D.truncation_half_height(geom)
    alpha_2d = 12.52
    # Causal single-pole model for S(z) = -S_0 * w0^2 / (w0^2 - z^2)
    # In LORRAX sign convention for UHP z = w + i*eta (w, eta > 0):
    #   S(z) = S0 / (1 - z^2/w0^2) has Im S(z) < 0 when S0 < 0 (Wait: 1 - (w+i*eta)^2/w0^2
    #   has negative imag part, so 1/(...) has positive imag part, times S0 < 0 => Im S(z) < 0!)
    # Check: chi_00 = q^T S q has Im chi < 0 in UHP => W^c = v^2 chi/(1 - v chi) has Im W^c < 0!
    S_stat = np.diag([-alpha_2d / (2.0 * L_z), -alpha_2d / (2.0 * L_z), -0.01]).astype(np.complex128)
    w0 = 0.6  # Ry
    z_grid = [0.0 + 0.0j, 0.2 + 0.15j, 0.6 + 0.2j, 1.5 + 0.5j, 0.0 + 0.8j]
    S_list = [S_stat / (1.0 - (z * z) / (w0 * w0)) for z in z_grid]

    kern = Slab2D()
    vc_ref, wc_ref = kern.q0_average_screened(geom, kgrid, S_carts=S_list)

    for mode, lam in (("pade_chi", 12.0), ("sheet_2d", 6.0)):
        vc_v, wc_v = kern.q0_average_screened(
            geom, kgrid, S_carts=S_list, pade_lambda=lam, pade_model=mode
        )
        assert np.isclose(complex(vc_v), complex(vc_ref), rtol=1e-14)
        # Single-row parity with vectorized screened call
        for z, S_z, w_vec in zip(z_grid, S_list, wc_v):
            vc_1, wc_1 = kern.q0_average(
                geom, kgrid, S_cart=S_z, pade_lambda=lam, pade_model=mode
            )
            assert np.isclose(complex(wc_1), complex(w_vec), rtol=1e-13, atol=1e-13)
            wc_corr = complex(w_vec) - complex(vc_v)
            if z.real > 0.0 and z.imag > 0.0:
                # Strict Herglotz passivity in first quadrant (Im W^c < 0)
                assert wc_corr.imag < 0.0, f"{mode} violated passivity at z={z}: W^c={wc_corr}"
            if z == 0.0:
                # Static turnover weakens screening => |W^c(0)| < |W^c_lin(0)|, W_00(0) > W_lin(0)
                assert wc_corr.real < 0.0
                assert abs(wc_corr.real) < abs((complex(wc_ref[0]) - complex(vc_ref)).real)


def test_slab2d_sheet_2d_vacuum_independence():
    """At fixed physical alpha_2D and lambda_2D, sheet_2d converges to a vacuum-independent W^c / L_z."""
    from vcoul import Slab2D
    kern = Slab2D()
    alpha_2d = 12.52
    lam_2d = 8.0
    vals = []
    for L_z_ang in (15.0, 22.0, 30.0):
        geom = _mos2_geometry(L_z_ang)
        L_z = 2.0 * Slab2D.truncation_half_height(geom)
        S0 = np.diag([-alpha_2d / (2.0 * L_z), -alpha_2d / (2.0 * L_z), 0.0]).astype(np.complex128)
        vc, wc = kern.q0_average(geom, (12, 12, 1), S_cart=S0, pade_lambda=lam_2d, pade_model="sheet_2d")
        # Physical 2D sheet correlation head: (wc - vc) / L_z in Ry*bohr^2
        # Note: W^c_00(q)/L_z has the supercell G_z=0 weight f_slab(q L_z/2)^2,
        # which stays bounded and smooth as L_z increases; check convergence as kgrid grows.
        vals.append(float((complex(wc) - complex(vc)).real / L_z))
    assert all(v < 0.0 and np.isfinite(v) for v in vals)
    # On dense 240x240 grid (q_max * L_z << 1), f_slab(q L_z/2) -> 1 so W^c / L_z
    # approaches the exact L_z-independent 2D sheet limit (< 2% across L_z = 15 vs 25 A).
    dense_vals = []
    for L_z_ang in (15.0, 25.0):
        geom = _mos2_geometry(L_z_ang)
        L_z = 2.0 * Slab2D.truncation_half_height(geom)
        S0 = np.diag([-alpha_2d / (2.0 * L_z), -alpha_2d / (2.0 * L_z), 0.0]).astype(np.complex128)
        vc, wc = kern.q0_average(geom, (240, 240, 1), S_cart=S0, pade_lambda=lam_2d, pade_model="sheet_2d")
        dense_vals.append(float((complex(wc) - complex(vc)).real / L_z))
    assert abs(dense_vals[0] - dense_vals[1]) / abs(dense_vals[0]) < 0.02


def test_face_pcg_and_tangential_q1_stabilizer_parity_p4():
    """On a 2x2 (P=4) mesh, _face_pcg_solve_program and _tangential_q1_chi00_program match dense exact refs."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.slab_q1_head import _face_pcg_solve_program, _tangential_q1_chi00_program

    rng = np.random.default_rng(7)
    n_g, n_mu, n_k = 24, 16, 10
    F = (rng.normal(size=(n_g, n_mu)) + 1j * rng.normal(size=(n_g, n_mu))) / np.sqrt(n_g)
    v_g = np.concatenate([[90.0], np.linspace(15.0, 0.5, n_g - 1)])
    V = F.conj().T @ (v_g[:, None] * F)

    devs = np.array(jax.devices()[:4]).reshape(2, 2)
    mesh = Mesh(devs, ("x", "y"))
    v_dev = jax.device_put(jnp.asarray(V, dtype=jnp.complex128), NamedSharding(mesh, P("x", "y")))
    rhs_dev = jax.device_put(jnp.asarray(F[0].conj(), dtype=jnp.complex128), NamedSharding(mesh, P()))
    act_dev = jax.device_put(jnp.ones((n_mu,), dtype=bool), NamedSharding(mesh, P()))
    u0_dev, rel_res_dev = _face_pcg_solve_program(mesh, n_mu)(v_dev, rhs_dev, act_dev)
    assert float(rel_res_dev) < 1e-9
    u0 = np.asarray(u0_dev)
    u0_ref = np.linalg.solve(V + 1e-8 * np.max(np.abs(np.diag(V))) * np.eye(n_mu), F[0].conj())
    assert np.allclose(u0, u0_ref, rtol=1e-7, atol=1e-9)

    # Test _tangential_q1_chi00_program with non-trivial unitary + antiunitary ops & Bloch phases
    b_raw = rng.normal(size=(1, n_mu, n_k)) + 1j * rng.normal(size=(1, n_mu, n_k))
    poles_raw = np.linspace(0.3, 3.0, n_k)[None, :]
    counts_raw = np.array([n_k - 2], dtype=np.int32)
    p0 = np.arange(n_mu, dtype=np.int32)
    p1 = np.roll(p0, 3)  # non-trivial source permutation
    p2 = p0[::-1].copy()
    perms = np.stack([p0, p1, p2], axis=0)
    q1 = np.array([1.0 / 6.0, 0.0, 0.0])
    L_tab = rng.integers(-1, 2, size=(3, n_mu, 3))
    L_tab[0] = 0
    phases = np.exp(1j * 2.0 * np.pi * np.einsum("gmi,i->gm", L_tab, q1))
    anti = np.array([False, False, True], dtype=bool)

    # Exact dense reference W^c(0) = Pi_G[-b diag(1/poles) b^H]
    act_k = np.arange(n_k) < counts_raw[0]
    w_k = np.where(act_k, -1.0 / poles_raw[0], 0.0)
    wc_raw = (b_raw[0] * w_k[None, :]) @ b_raw[0].conj().T
    wc_proj = np.zeros_like(wc_raw)
    for g in range(3):
        pg = perms[g]
        ph = phases[g]
        if not anti[g]:
            # W_out[r, c] = ph[r] * W_in[pg[r], pg[c]] * conj(ph[c])
            term = ph[:, None] * wc_raw[np.ix_(pg, pg)] * ph.conj()[None, :]
        else:
            # W_out[r, c] = conj(ph[r]) * W_in.T[pg[r], pg[c]] * ph[c]
            term = ph.conj()[:, None] * wc_raw.T[np.ix_(pg, pg)] * ph[None, :]
        wc_proj += term / 3.0
    ref_val = float(np.real(u0.conj() @ wc_proj @ u0))

    b_dev = jax.device_put(jnp.asarray(b_raw, dtype=jnp.complex128), NamedSharding(mesh, P(None, "x", "y")))
    poles_dev = jax.device_put(jnp.asarray(poles_raw, dtype=jnp.float64), NamedSharding(mesh, P()))
    counts_dev = jax.device_put(jnp.asarray(counts_raw, dtype=jnp.int32), NamedSharding(mesh, P()))
    perms_dev = jax.device_put(jnp.asarray(perms, dtype=jnp.int32), NamedSharding(mesh, P()))
    phases_dev = jax.device_put(jnp.asarray(phases, dtype=jnp.complex128), NamedSharding(mesh, P()))
    anti_dev = jax.device_put(jnp.asarray(anti, dtype=bool), NamedSharding(mesh, P()))

    got = float(np.asarray(_tangential_q1_chi00_program(mesh, False)(
        b_dev, poles_dev, counts_dev, u0_dev, perms_dev, phases_dev, anti_dev
    )))
    assert np.isclose(got, ref_val, rtol=1e-13, atol=1e-13)


def test_fit_slab_pade_turnover_exact_q1_inversion():
    """fit_slab_pade_turnover recovers exact lambda for both pade_chi and sheet_2d models."""
    from gw.slab_q1_head import find_first_shell_q1, fit_slab_pade_turnover, slab_v2d_bare
    from vcoul import Slab2D

    geom = _mos2_geometry(15.0)
    zc = Slab2D.truncation_half_height(geom)
    L_z = 2.0 * zc
    q_irr = np.array([[0.0, 0.0, 0.0], [1.0 / 6.0, 0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0, 0.0]])
    idx, q1_cart, q1_par = find_first_shell_q1(q_irr, geom.bvec)
    assert idx == 1
    v2d = slab_v2d_bare(q1_par, zc)
    alpha_2d = 12.52
    S0 = np.diag([-alpha_2d / (2.0 * L_z), -alpha_2d / (2.0 * L_z), 0.0])

    # 1. Exact pade_chi recovery
    lam_true = 14.5
    chi_eff_true = float(q1_cart @ S0 @ q1_cart) / (1.0 + lam_true * q1_par ** 2)
    chi_red_true = chi_eff_true / (1.0 - v2d * chi_eff_true)
    anc = fit_slab_pade_turnover(
        q_irr[1], q1_cart, v2d_q1=v2d, L_z_bohr=L_z, S_eff_0=S0,
        chi00_red_q1_0=chi_red_true, r_check=1.0, mode="pade_chi",
    )
    assert not anc.used_fallback
    assert np.isclose(anc.lambda_bohr2, lam_true, rtol=1e-12)
    assert np.isclose(anc.d_eff_bohr, np.sqrt(lam_true), rtol=1e-12)

    # 2. Exact sheet_2d recovery
    lam_2d_true = 9.25
    chi_2d_true = L_z * float(q1_cart @ S0 @ q1_cart) / (1.0 + lam_2d_true * q1_par ** 2)
    chi_red_2d = (chi_2d_true / (1.0 - (4.0 * np.pi / q1_par) * chi_2d_true)) / L_z
    anc2 = fit_slab_pade_turnover(
        q_irr[1], q1_cart, v2d_q1=v2d, L_z_bohr=L_z, S_eff_0=S0,
        chi00_red_q1_0=chi_red_2d, r_check=1.0, mode="sheet_2d",
    )
    assert not anc2.used_fallback
    assert np.isclose(anc2.lambda_bohr2, lam_2d_true, rtol=1e-12)


def test_face_pcg_and_isdf_dyson_exact_chi00_extraction():
    """Matrix-free face PCG u0 = V^+ F_0^H recovers exact G=G'=0 chi_00^red from ISDF W^c."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.slab_q1_head import _face_pcg_solve_program

    rng = np.random.default_rng(42)
    n_g, n_mu = 20, 12
    # Random full-column-rank ISDF basis F (n_g, n_mu), with G=0 at row 0
    F = (rng.normal(size=(n_g, n_mu)) + 1j * rng.normal(size=(n_g, n_mu))) / np.sqrt(n_g)
    # Bare Coulomb diag: largest at G=0 (slab 2D head)
    v_g = np.concatenate([[85.0], np.linspace(12.0, 0.4, n_g - 1)])
    # V_ISDF = F^H diag(v_g) F
    V = F.conj().T @ (v_g[:, None] * F)
    # Random NSD polarizability chi0_ISDF = -A A^H
    A = (rng.normal(size=(n_mu, 6)) + 1j * rng.normal(size=(n_mu, 6))) * 0.05
    chi0 = -(A @ A.conj().T)
    # Exact ISDF Dyson: W = (I - V chi0)^-1 V, W^c = W - V = V chi_red V
    W = np.linalg.solve(np.eye(n_mu) - V @ chi0, V)
    Wc = W - V
    chi_red_exact = np.linalg.solve(np.eye(n_mu) - chi0 @ V, chi0)
    chi00_red_exact = float(np.real(F[0] @ chi_red_exact @ F[0].conj()))

    # Solve u0 = (V + reg*I)^-1 F_0^H via _face_pcg_solve_program on 1x1 mesh
    devs = np.array(jax.devices()[:1]).reshape(1, 1)
    mesh = Mesh(devs, ("x", "y"))
    v_dev = jax.device_put(jnp.asarray(V, dtype=jnp.complex128), NamedSharding(mesh, P("x", "y")))
    rhs_dev = jax.device_put(jnp.asarray(F[0].conj(), dtype=jnp.complex128), NamedSharding(mesh, P()))
    act_dev = jax.device_put(jnp.ones((n_mu,), dtype=bool), NamedSharding(mesh, P()))

    u0_dev, rel_res_dev = _face_pcg_solve_program(mesh, n_mu)(v_dev, rhs_dev, act_dev)
    u0 = np.asarray(u0_dev)
    assert float(rel_res_dev) < 1e-9

    chi00_red_rec = float(np.real(u0.conj() @ Wc @ u0))
    assert np.isclose(chi00_red_rec, chi00_red_exact, rtol=1e-6)


def test_slab2d_negative_pade_lambda_refused():
    """Negative pade_lambda is refused to guarantee UHP passivity."""
    from vcoul import Slab2D
    geom = _mos2_geometry(15.0)
    S0 = np.diag([-0.2, -0.2, 0.0]).astype(np.complex128)
    with pytest.raises(ValueError, match="GATE slab_q0_pade_lambda_nonnegative"):
        Slab2D().q0_average(geom, (6, 6, 1), S_cart=S0, pade_lambda=-1.0)


def test_extract_bare_f0_handles_3d_vcoul_lr_channels_gvec():
    """_extract_bare_f0_for_q handles canonical (n_q, n_L, 3) gvec from vcoul.lr_channels."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.collectives import spill_to_host
    from gw.slab_q1_head import _extract_bare_f0_for_q
    from vcoul import lr_channels

    geom = _mos2_geometry(15.0)
    q_frac = np.array([[0.0, 0.0, 0.0], [1.0 / 6.0, 0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0, 0.0]])
    ch = lr_channels(q_frac, bvec=geom.bvec, sys_dim=2, n_z=3)
    assert ch.gvec.shape == (3, 7, 3)

    n_mu = 8
    rng = np.random.default_rng(123)
    F_raw = rng.normal(size=(3, 7, n_mu)) + 1j * rng.normal(size=(3, 7, n_mu))
    devs = np.array(jax.devices()[:1]).reshape(1, 1)
    mesh = Mesh(devs, ("x", "y"))
    F_dev = jax.device_put(jnp.asarray(F_raw, dtype=jnp.complex128), NamedSharding(mesh, P(None, None, ("x", "y"))))
    payload = {
        "F_spill": spill_to_host(F_dev),
        "q_frac": q_frac,
        "gvec": ch.gvec,
    }
    class _DummyMeta:
        mu_basis = None
    f0 = _extract_bare_f0_for_q(payload, q_frac[1], _DummyMeta(), mesh)
    assert f0 is not None
    assert np.allclose(f0, F_raw[1, 3, :], rtol=1e-14, atol=1e-14)
