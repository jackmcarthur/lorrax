"""Empty-band-free GN-PPM screening (``screening_high_band``): deck gates.

What would make these fail: a new key missing from ``_DEFAULTS`` (the deck
refuses it as unknown), a cross-key refusal that does not fire (the finite-band
W would be served under the completion's name), or a default that is not
``off`` (every existing deck would change).
"""
from __future__ import annotations

import pytest

from gw.gw_config import LorraxConfig


def _config(tmp_path, extra="", *, mode="gn_ppm"):
    path = tmp_path / "gw.in"
    path.write_text(f"[cohsex]\nsys_dim = 3\ncompute_mode = {mode}\n"
                    "number_bands = 30\nnval = 4\nncond = 4\n" + extra)
    return LorraxConfig.from_input_file(str(path), resolve_hardware=False,
                                       runtime_platform="cpu", print_fn=lambda *_a: None)


_SAVE = "high_band_qe_save = si.save\n"


def test_high_band_keys_parse_default_off_and_refuse_by_name(tmp_path):
    base = _config(tmp_path)
    assert base.screening.high_band == "off" and base.sigma.high_band == "off"
    on = _config(tmp_path, _SAVE + "screening_high_band = Chebyshev\nhigh_band_tol = 1e-9\n"
                 "high_band_field_block = 16\nhigh_band_outer_max_iter = 7\n")
    assert on.screening.high_band == "chebyshev"
    assert on.screening.high_band_tol == 1e-9
    assert on.screening.high_band_field_block == 16
    assert on.screening.high_band_outer_max_iter == 7
    tail = _config(tmp_path, _SAVE + "screening_high_band = sternheimer\nsigma_high_band = zeta\n"
                   "use_band_extrapolation = false\n")
    assert tail.sigma.high_band == "zeta" and tail.screening.high_band == "sternheimer"

    refusals = {
        _SAVE + "screening_high_band = lanczos\n": "GATE screening_high_band_value",
        _SAVE + "screening_high_band = chebyshev\nsigma_high_band = gauss\n": "GATE sigma_high_band_value",
        _SAVE + "screening_high_band = chebyshev\nhigh_band_tol = 2\n": "GATE high_band_tol_range",
        _SAVE + "screening_high_band = chebyshev\nhigh_band_max_degree = 5001\n":
            "GATE high_band_max_degree_range",
        _SAVE + "screening_high_band = chebyshev\nhigh_band_max_degree = 0\n":
            "GATE high_band_max_degree_range",
        "sigma_high_band = zeta\nuse_band_extrapolation = false\n":
            "GATE high_band_sigma_needs_screening",
        "screening_high_band = chebyshev\n": "GATE high_band_qe_save",
        # The band-extrapolation default is ON for PPM: the tail must be turned
        # off explicitly, not silently double counted.
        _SAVE + "screening_high_band = chebyshev\nsigma_high_band = planewave\n":
            "GATE high_band_sigma_band_extrapolation",
        _SAVE + "screening_high_band = chebyshev\nscreening_diagrams = w_rpa_resolvent\n":
            "GATE high_band_diagrams",
        _SAVE + "screening_high_band = chebyshev\nqp_solver = self_consistent\n": "GATE high_band_sc",
        _SAVE + "screening_high_band = chebyshev\nocc_smearing_width_ry = 0.01\n": "GATE high_band_metal",
        _SAVE + "screening_high_band = chebyshev\nmc_average_placement = bgw\n":
            "GATE high_band_mc_average_placement",
    }
    for extra, gate in refusals.items():
        with pytest.raises(ValueError, match=gate):
            _config(tmp_path, extra)
    # COHSEX takes the completed static W (orchestrator scope change 2026-12-11);
    # its Coulomb hole is a band sum over number_bands_sigma, completed by the
    # Sigma tail's COH complement (orchestrator ruling, agent X), so it parses;
    # a mode with no tail (mpa) still refuses.
    assert _config(tmp_path, _SAVE + "screening_high_band = chebyshev\n",
                   mode="cohsex").screening.high_band == "chebyshev"
    assert _config(tmp_path, _SAVE + "screening_high_band = chebyshev\nsigma_high_band = zeta\n"
                   "use_band_extrapolation = false\n", mode="cohsex").sigma.high_band == "zeta"
    with pytest.raises(ValueError, match="GATE high_band_sigma_mode"):
        _config(tmp_path, _SAVE + "screening_high_band = chebyshev\nsigma_high_band = zeta\n"
                "use_band_extrapolation = false\n", mode="mpa")
    with pytest.raises(ValueError, match="GATE high_band_mode"):
        _config(tmp_path, _SAVE + "screening_high_band = chebyshev\n", mode="mpa")


# ---------------------------------------------------------------------------
# V2 (algebra): the production B_H operand + the production Dyson closure
# against a dense G-space reference, on a synthetic TRS-paired response.
# ---------------------------------------------------------------------------

import numpy as np  # noqa: E402
from types import SimpleNamespace as NS  # noqa: E402


def _paired_chi(rho, gaps, u):
    """TRS-paired response -sum_t rho_t rho_t^H 2 Delta_t / (Delta_t^2 + u^2) (D x D)."""
    w = 2.0 * gaps / (gaps ** 2 + u ** 2)
    return -(rho * w[None, :]) @ rho.conj().T


def _toy(seed=7, n_q=3, D=48, m_log=10, m_pad=12, n_high=60, n_low=14):
    rng = np.random.default_rng(seed)
    qs = []
    for iq in range(n_q):
        Z = np.zeros((D, m_pad), complex)
        Z[:, :m_log] = (rng.normal(size=(D, m_log)) + 1j * rng.normal(size=(D, m_log))) / np.sqrt(D)
        v = rng.uniform(0.3, 3.0, size=D)
        if iq == 0:
            v[0] = 0.0          # the q = 0 body: v(q+G=0) = 0 passes through
        rho_h = (rng.normal(size=(D, n_high)) + 1j * rng.normal(size=(D, n_high))) / np.sqrt(D)
        gap_h = rng.uniform(1.5, 12.0, size=n_high)
        c_l = np.zeros((m_pad, n_low), complex)
        c_l[:m_log] = (rng.normal(size=(m_log, n_low)) + 1j * rng.normal(size=(m_log, n_low)))
        gap_l = rng.uniform(0.4, 1.5, size=n_low)
        qs.append(dict(Z=Z, v=v, rho_h=rho_h, gap_h=gap_h, c_l=c_l, gap_l=gap_l, m_log=m_log))
    return qs


def _closure_case(mesh, qs, *, u, chi_h_scale=1.0, chi_l_scale=1.0, tol=1e-11,
                  stub_scale=1.0):
    """Returns (W_new, W_ref, B_H, V, W_finite) as numpy (n_q, m, m)."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local
    from gw import screening_sternheimer as ss
    from gw.w_isdf import _w_solve_pref_scalar, solve_w

    n_q = len(qs)
    meta = NS(n_rmu=qs[0]["m_log"], nk_tot=n_q, kgrid=(n_q, 1, 1), nspin=1, nspinor=1,
              nspinor_wfnfile=1)
    pref = _w_solve_pref_scalar(meta)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    V = np.stack([(q["Z"].conj().T * q["v"]) @ q["Z"] for q in qs])
    chi_h = [chi_h_scale * _paired_chi(q["rho_h"], q["gap_h"], u) for q in qs]
    # C_L = pref * chi0_raw, both orientations paired (Hermitian at both z).
    C_L = np.stack([chi_l_scale * _paired_chi(q["c_l"], q["gap_l"], u) for q in qs])
    chi0_raw = C_L / pref
    fields = [dict(sqrt_v=np.sqrt(q["v"]),
                   F=device_put_process_local(np.sqrt(q["v"])[:, None] * q["Z"], rep))
              for q in qs]
    hb = dict(fields=fields, policy=NS(project_fixed_q=lambda x, idx: (x, None)),
              apply_chi=lambda iq, z, phi: jax.numpy.asarray(stub_scale * chi_h[iq]) @ phi,
              tol=tol, outer_max_iter=200, stats=[])
    V_dev = device_put_process_local(V, face)
    B_H = ss.bare_operand(V_dev, hb, omega_ry=1j * u, q_full_idx=np.arange(n_q), role="t")
    W_new = solve_w(B_H, device_put_process_local(chi0_raw, face), meta, mesh, dyson_solver="local")
    W_fin = solve_w(V_dev, device_put_process_local(chi0_raw, face), meta, mesh, dyson_solver="local")
    W_ref = []
    for iq, q in enumerate(qs):
        chi = chi_h[iq] + q["Z"] @ C_L[iq] @ q["Z"].conj().T          # (S1)
        D = q["v"].size
        W_ref.append(q["Z"].conj().T @ np.linalg.solve(
            np.eye(D) - q["v"][:, None] * chi, q["v"][:, None] * q["Z"]))
    return (np.asarray(W_new), np.stack(W_ref), np.asarray(B_H), V, np.asarray(W_fin), hb)


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_high_band_operand_closes_to_dense_reference(cpu_mesh_2x2):
    """B(0), B(i w_p) from (S3)-(S5) vs Z^dag [(1 - v chi_full)^-1 v] Z, chi_full = chi_H + Z C_L Z^dag.

    What would make this fail: a wrong sign or a missing v^1/2 in C_H, an
    unscaled block-CG column, the closure fed V instead of B_H, the pref
    applied twice or not at all, a v = 0 slot not passing through, a padded
    centroid column leaking -- each moves W by O(1) relative.  The negative
    control below (chi_H scaled by 1 + 1e-3 in the new path only) proves the
    comparison resolves a 1e-4-level discrepancy.
    """
    mesh = cpu_mesh_2x2
    # m < D: the Krylov space grows (>= 2 blocks); m > D (rank(F) = #(v > 0)):
    # range(Q) is invariant, one block, exact.
    for qs, one_block in ((_toy(), False),
                          (_toy(D=10, m_log=12, m_pad=12, n_high=30), True)):
        for u in (0.0, 0.73):           # z = 0 and z = i omega_p (Ry)
            W_new, W_ref, B_H, V, _, hb = _closure_case(mesh, qs, u=u)
            err = _rel(W_new, W_ref)
            assert err < 1e-8, (u, one_block, err)
            blocks = {s["iterations"] for s in hb["stats"]}
            assert blocks == {1} if one_block else min(blocks) >= 2, blocks
            # the re-applied residual certifies the closure (entry error bound)
            assert max(s["form_bound"] for s in hb["stats"]) < 1e-10
            # The completion is not a no-op in this fixture.
            assert _rel(B_H, V) > 1e-2
    # Negative control: the same comparison FAILS when chi_H is off by 1e-3.
    W_bad, W_ref, *_ = _closure_case(mesh, qs, u=0.73, stub_scale=1.0 + 1e-3)
    assert _rel(W_bad, W_ref) > 1e-5


def test_high_band_operand_limits_are_exact(cpu_mesh_2x2):
    """chi_H = 0: B_H == V and W == the finite-band W bit for bit; C_L = 0: W == B_H.

    What would make this fail: any arithmetic on V when the correction is
    zero (a rescale, a Hermitize of V, a re-stack in another precision), or a
    closure that does not reduce to the identity at C_L = 0.
    """
    mesh = cpu_mesh_2x2
    qs = _toy(seed=11)
    W_new, _, B_H, V, W_fin, hb = _closure_case(mesh, qs, u=0.5, chi_h_scale=0.0)
    assert np.array_equal(B_H, V)
    assert np.array_equal(W_new, W_fin)
    assert all(s["form_bound"] == 0.0 and s["iterations"] == 1 for s in hb["stats"])
    W_new, W_ref, B_H, *_ = _closure_case(mesh, qs, u=0.5, chi_l_scale=0.0)
    np.testing.assert_allclose(W_new, B_H, rtol=0, atol=1e-13 * np.abs(B_H).max())
    assert _rel(W_new, W_ref) < 1e-8


def test_galerkin_closure_rank_deficient_fields_invariant_space_and_cap(cpu_mesh_2x2):
    """F with a duplicated and a zero column; a full-space basis; the block cap.

    F^dag dY from the range basis + Galerkin equals the dense
    F^dag (-(I + C)^-1 C F); a Q spanning the whole space closes in one block;
    the cap refuses instead of returning an unconverged closure.  Fails if:
    the range compression keeps the dependent/zero columns as directions
    (singular Galerkin Gram, NaN), the reconstruction F^dag dY = (S Vh)^dag
    Q^dag Y (S Vh) is wrong, the invariant case keeps adding blocks, or the
    cap is ignored.
    """
    import jax.numpy as jnp
    from gw.screening_sternheimer import _range_basis, galerkin_correction
    rng = np.random.default_rng(3)
    D = 30
    a = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
    C = a @ a.conj().T / D
    act = lambda y: jnp.asarray(C) @ y                                   # noqa: E731
    F = rng.normal(size=(D, 6)) + 0j
    F[:, 3] = F[:, 0]               # duplicated column
    F[:, 5] = 0.0                   # zero column
    Q, SVh = _range_basis(jnp.asarray(F))
    assert Q.shape[1] == 4
    Y, CQ, st = galerkin_correction(act, Q, tol=1e-12, max_blocks=100)
    X = np.asarray(jnp.conj(SVh).T @ ((jnp.conj(Q).T @ Y) @ SVh))
    ref = F.conj().T @ np.linalg.solve(np.eye(D) + C, -C @ F)
    assert np.all(np.isfinite(X)) and _rel(X, ref) < 1e-10
    assert np.array_equal(X[:, 5], np.zeros(6)) and st["iterations"] >= 2
    Qf, _ = np.linalg.qr(rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D)))
    Y, _, st = galerkin_correction(act, jnp.asarray(Qf), tol=1e-12, max_blocks=100)
    assert st["iterations"] == 1
    assert _rel(np.asarray(Y), np.linalg.solve(np.eye(D) + C, -C @ Qf)) < 1e-12
    with pytest.raises(ValueError, match="GATE high_band_outer_cap"):
        galerkin_correction(act, Q, tol=1e-30, max_blocks=2)


def test_chi_action_maps_spheres_and_refuses_unconverged_inner_and_degree():
    """The backend seam: Miller-index sphere map, inner convergence, degree cap.

    A fake backend (2 x identity on its own sphere, rows in REVERSED order of
    the zeta sphere, one pad row) reports per-column inner status.  Fails if:
    the sphere map is the identity instead of by Miller index (the output
    comes back permuted), the inner ``converged`` flags are not read (the
    unconverged case passes silently), or ``high_band_max_degree`` is not
    passed to the Chebyshev planner (the degree case passes).
    """
    from gw import screening_sternheimer as ss
    G = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    ctx = {"arr": {"rho_G": [G.T]}, "ngk_q": [3], "D": 4}
    fields = [dict(gvecs=G[::-1].copy())]

    class FakeBackend:
        conv = True

        def plan_chi_chebyshev(self, ctx, iq, z, *, rtol, degree_limit):
            if degree_limit < 120:
                raise ValueError(f"resolvent degree 120 exceeds degree_limit={degree_limit}")

        def apply_chi_high(self, ctx, iq, z, phi, *, backend, tol, maxiter, field_block,
                           return_info):
            assert phi.shape[0] == ctx["D"] and np.all(np.asarray(phi[3]) == 0)
            info = dict(backend=backend, z=z)
            if backend != "chebyshev":
                info["solver"] = [dict(
                    relative_residual=np.array([1e-12, 1e-12 if self.conv else 3e-6]),
                    iterations=np.array([5, maxiter]),
                    converged=np.array([True, self.conv]))]
            return 2.0 * phi * np.arange(1, 5)[:, None], info

    fake = FakeBackend()
    phi = np.array([[1.0 + 1j], [2.0], [3.0]])
    act = ss.chi_action_on_spheres(fake, ctx, fields, backend="cg", tol=1e-8,
                                   maxiter=7, field_block=None)
    # zeta row j is backend row 2 - j; the fake scales backend row i by 2 (i + 1)
    np.testing.assert_array_equal(np.asarray(act(0, 0.0, phi)),
                                  2.0 * phi * np.array([[3], [2], [1]]))
    fake.conv = False
    with pytest.raises(ValueError, match=r"GATE high_band_inner_unconverged.*3\.000e-06.*7"):
        act(0, 2j, phi)
    cheb = ss.chi_action_on_spheres(fake, ctx, fields, backend="chebyshev", tol=1e-8,
                                    maxiter=7, field_block=None, max_degree=50)
    with pytest.raises(ValueError, match="GATE high_band_max_degree"):
        cheb(0, 0.0, phi)
    ok = ss.chi_action_on_spheres(fake, ctx, fields, backend="chebyshev", tol=1e-8,
                                  maxiter=7, field_block=None, max_degree=5000)
    assert np.asarray(ok(0, 0.0, phi)).shape == (3, 1)


# ---------------------------------------------------------------------------
# V2 (Si, real H): B(0), B(i w_p) through the production operand with agent K's
# chi_H action vs the explicit all-band sum on the same H.  Needs
# gw.high_band_response (sgw/K) and jax_xc; skips otherwise.
# ---------------------------------------------------------------------------

try:
    from tests.unit.test_unit_high_band_response import si  # noqa: F401  (K's fixture)
    import tests.unit.test_unit_high_band_response as _k1
except (Exception, pytest.skip.Exception):   # noqa: BLE001  (module / jax_xc absent:
    _k1 = None                              # its importorskip must not skip this module)


@pytest.mark.skipif(_k1 is None, reason="gw.high_band_response / its V1 fixture not in this tree")
def test_si_v2_completed_screening_vs_all_band_sum(si, monkeypatch):
    """Si V2: W = (I - B_H C_L)^-1 B_H vs Z^dag [(1 - v chi_full)^-1 v] Z, chi_full = chi_H + Z C_L Z^dag.

    The H is LORRAX's (12 Ry, 3x3x3 Gamma-centred, 27 k), the complete basis
    a dense diagonalisation (K's V1 fixture); chi_H_exact is the explicit
    ORDERED sum over every excluded band, chi_L the explicit sum over the
    retained conduction bands, and the retained part enters through
    C_L = Z^+ chi_L Z^+dag, the model's own low coefficient, on a Z of m = 8
    non-orthogonal columns.  Backend: the production one
    (screening_high_band = sternheimer -> K's "cg", inner tol 1e-10).  q = 0 (body: v(G=0) = 0 passes through),
    q = (1/3,0,0) and a wrapping q.  The production Galerkin closure, bare_operand
    and solve_w run on K's action with the zeta-sphere rows in a SHUFFLED
    order (the Miller-index map is exercised).

    What would make this fail: any convention mismatch between K's chi_H
    and the G-space chi of Z C_L Z^dag (factor n_deg/N_k, Omega, sign, the
    conj side of M), the sphere map, a missing v^1/2, the TRS pairing at
    i w_p, an unconverged closure, or a Dyson solve that ignores B_H.  The
    finite-band W (B_H replaced by V) differs from the reference by O(1e-1)
    here, so the comparison resolves the completion.
    """
    import jax.numpy as jnp
    from gw import screening_sternheimer as ss
    from gw.w_isdf import _w_solve_pref_scalar, solve_w
    from common.collectives import device_put_process_local
    from jax.sharding import NamedSharding, PartitionSpec as P
    from tests.conftest import get_session_mesh

    backend, tol, gate = "cg", 1e-10, 1e-6
    mesh = get_session_mesh(1, 1)
    hbr, cr = si["hbr"], si["cr"]
    nL, n_occ = si["nL"], _k1.N_OCC
    qv = np.vstack([np.zeros(3), _k1.QVECS])
    ctx = hbr.assemble_high_band_context(
        si["H_list"], si["kv"], np.stack([C[:nL] for C in si["C"]]),
        np.stack([E[:nL] for E in si["E"]]), n_occ=n_occ, crystal=cr, qvecs=qv,
        e_next=np.array([E[nL] for E in si["E"]]), vnl_setup=si["vnl"])
    monkeypatch.setattr(_k1, "QVECS", qv)
    s_h = dict(si, ctx=ctx, chi={})
    s_all = dict(si, ctx=ctx, chi={}, nL=n_occ)
    rng = np.random.default_rng(5)
    nq = len(qv)
    meta = NS(n_rmu=8, nk_tot=len(si["kv"]), kgrid=(3, 3, 3), nspin=1, nspinor=int(cr.nspinor),
              nspinor_wfnfile=int(cr.nspinor))
    pref = _w_solve_pref_scalar(meta)
    m = 8
    for u in (0.0, _k1.WP):
        z = 1j * u
        fields, Zs, vs, chis, C_L = [], [], [], [], []
        for iq in range(nq):
            chi_h, Gq = _k1._oracle_chi(s_h, iq, z)
            chi_full, _ = _k1._oracle_chi(s_all, iq, z)
            chi_l = chi_full - chi_h
            perm = rng.permutation(len(Gq))                    # zeta order != K order
            chi_h, chi_l, Gq = chi_h[np.ix_(perm, perm)], chi_l[np.ix_(perm, perm)], Gq[perm]
            qG = Gq + qv[iq]
            g2 = np.einsum("gi,ij,gj->g", qG, cr.bdot, qG)
            v = np.where(g2 > 1e-12, 8 * np.pi / np.where(g2 > 1e-12, g2, 1.0) / cr.cell_volume, 0.0)
            chi_l0, _ = _k1._oracle_chi(s_all, iq, 0.0)
            chi_l0 = chi_l0[np.ix_(perm, perm)] - _k1._oracle_chi(s_h, iq, 0.0)[0][np.ix_(perm, perm)]
            w_, U = np.linalg.eigh(-chi_l0)
            Z = U[:, -m:] @ (np.eye(m) + 0.3 * rng.normal(size=(m, m)))
            Zp = np.linalg.pinv(Z)
            C_L.append(Zp @ chi_l @ Zp.conj().T)
            fields.append(dict(gvecs=Gq, sqrt_v=np.sqrt(v), F=jnp.asarray(np.sqrt(v)[:, None] * Z)))
            Zs.append(Z), vs.append(v), chis.append((chi_h, chi_l, chi_full))
        apply_chi = ss.chi_action_on_spheres(hbr, ctx, fields, backend=backend, tol=tol,
                                             maxiter=2000, field_block=None)
        hb = dict(fields=fields, policy=NS(project_fixed_q=lambda x, idx: (x, None)),
                  apply_chi=apply_chi, tol=1e-11, outer_max_iter=200, stats=[])
        face = NamedSharding(mesh, P(None, "x", "y"))
        V = np.stack([(Z.conj().T * v) @ Z for Z, v in zip(Zs, vs)])
        V_dev = device_put_process_local(V, face)
        B_H = ss.bare_operand(V_dev, hb, omega_ry=z, q_full_idx=np.arange(nq), role="si")
        chi0 = device_put_process_local(np.stack(C_L) / pref, face)
        W_new = np.asarray(solve_w(B_H, chi0, meta, mesh, dyson_solver="local"))
        W_fin = np.asarray(solve_w(V_dev, device_put_process_local(np.stack(C_L) / pref, face),
                                   meta, mesh, dyson_solver="local"))
        for iq in range(nq):
            Z, v = Zs[iq], vs[iq]
            chi_h, chi_l, chi_full = chis[iq]
            D = v.size
            chi_model = chi_h + Z @ C_L[iq] @ Z.conj().T
            W_ref = Z.conj().T @ np.linalg.solve(np.eye(D) - v[:, None] * chi_model, v[:, None] * Z)
            W_all = Z.conj().T @ np.linalg.solve(np.eye(D) - v[:, None] * chi_full, v[:, None] * Z)
            err, fin, allb = _rel(W_new[iq], W_ref), _rel(W_fin[iq], W_ref), _rel(W_all, W_ref)
            st = hb["stats"][iq]
            print(f"V2 Si {backend} q={qv[iq]} z={z}: |W-W_ref|/|W_ref| = {err:.2e}; finite-band "
                  f"{fin:.2e}; all-band SOS vs model {allb:.2e}; Galerkin {st['iterations']} blocks, "
                  f"true res {st['true_rel_res']:.1e}, {st['seconds']:.1f} s")
            assert err < gate, (iq, z, err)
            assert fin > 1e-3
