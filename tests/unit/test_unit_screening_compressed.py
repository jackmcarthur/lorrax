"""Cubic screening backend (``gw.screening_compressed``, route (d)) against K's exact chi_H.

Fixture: K's V1 deck (``test_unit_high_band_response.si``: LORRAX H of Si at
12 Ry, Gamma-centred 3x3x3, dense eigh at every k, n_occ 4).  The reference is
``gw.high_band_response.apply_chi_high`` (Chebyshev backend, certified to
1e-12), i.e. the action the current ``screening_high_band = chebyshev|sternheimer``
backends close with; it shares nothing with the compressed path but the
context (H, retained set, intervals).

What is checked (WSL CPU, jax 0.12):
  * with N_xi above the product rank (ISDF exact) the point-space forms
    Q_F^dag K Q_F (B6), the back-projected K Q_F (B7) and the two-block
    Galerkin B_H - V equal their exact counterparts to the kernel tolerance;
  * with N_xi below the product rank they do NOT (the compression is real);
  * the separable kernel + Chebyshev rows reproduce R_u on every interval.
What would make it fail: a dropped Bloch/umklapp phase (G~ or eta~), the
k-correlation direction (k+q vs k-q), conj on the wrong side of a source,
a missing n_deg/N_k, sqrt(N) normalisations, a frequency/term mix-up.
"""
import numpy as np
import pytest

from tests.unit.test_unit_high_band_response import si, QVECS, WP  # noqa: F401  (K's fixture)

import jax.numpy as jnp  # noqa: E402

FREQS = (0.0, WP)


def _fields(si, m=6, seed=3):
    """F = v^1/2 Z on each q's density sphere (ctx rows), Z random."""
    ctx, cr = si["ctx"], si["cr"]
    rng = np.random.default_rng(seed)
    out = []
    for iq, q in enumerate(QVECS):
        nq = int(ctx["ngk_q"][iq])
        G = np.asarray(ctx["arr"]["rho_G"][iq]).T[:nq]
        qG = G + q
        g2 = np.einsum("gi,ij,gj->g", qG, cr.bdot, qG)
        v = np.where(g2 > 1e-12, 8 * np.pi / (cr.cell_volume * np.maximum(g2, 1e-300)), 0.0)
        Z = rng.standard_normal((nq, m)) + 1j * rng.standard_normal((nq, m))
        s = np.sqrt(v)
        out.append(dict(q_frac=q, gvecs=G.astype(np.int32), sqrt_v=s, F=jnp.asarray(s[:, None] * Z)))
    return out


def _K(si, iq, u, X, s):
    """Exact K X = -v^1/2 chi_H(iu) v^1/2 X on the q sphere rows."""
    ctx, hbr = si["ctx"], si["hbr"]
    nq = X.shape[0]
    phi = np.zeros((ctx["D"], X.shape[1]), complex)
    phi[:nq] = s[:, None] * np.asarray(X)
    rho = np.asarray(hbr.apply_chi_high(ctx, iq, 1j * u, phi, backend="chebyshev", tol=1e-12))
    return -s[:, None] * rho[:nq]


def _rel(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b)))


def test_separable_kernel_rows_reproduce_the_paired_resolvent(si):
    import gw.screening_compressed as sc
    ctx = si["ctx"]
    a, b = np.asarray(ctx["arr"]["a"]), np.asarray(ctx["arr"]["b"])
    e_occ = np.asarray(ctx["arr"]["e_occ"])
    kern = sc.separable_kernel(e_occ, a, b, FREQS, rtol=1e-9)
    worst = 0.0
    for k in (0, 5, 13):
        lam = np.linspace(a[k], b[k], 301)
        x = (lam - 0.5 * (a[k] + b[k])) / (0.5 * (b[k] - a[k]))
        T = np.cos(np.outer(np.arange(kern["coef"].shape[-1]), np.arccos(np.clip(x, -1, 1))))
        A = kern["coef"][:, k] @ T                                   # (N_s, n_lam)
        for iu, u in enumerate(FREQS):
            sel = kern["freq"] == iu
            approx = np.einsum("sl,sv->lv", A[sel], kern["B"][sel, k])
            d = lam[:, None] - e_occ[k][None, :]
            exact = 2 * d / (d * d + u * u)
            worst = max(worst, float(np.abs(approx - exact).max() / np.abs(exact).max()))
    assert worst < 1e-8, worst
    assert all(2 <= n <= 12 for n in kern["n_terms"]), kern["n_terms"]


@pytest.mark.parametrize("n_xi,exact", [(160, True), (24, False)])
def test_compressed_closure_matches_exact_chi_high(si, n_xi, exact):
    import gw.screening_compressed as sc
    from gw.screening_sternheimer import _range_basis
    ctx = si["ctx"]
    # 2 q x 6 fields: products per k' = 2 x 4 x 6 = 48 in pass 1 and 2 x 4 x 18 = 144 in pass 2
    # ([F, P_perp K F(0), P_perp K F(i w_p)]), so N_xi = 160 interpolates both exactly.
    from ffi.fft import xla_reference
    fields = _fields(si)
    rep = {}
    with xla_reference():
        corr, st = sc.compressed_closure(ctx, fields, FREQS, n_xi=n_xi, kernel_rtol=1e-10,
                                         report=rep, block=8)
    err = {}
    for iq, f in enumerate(fields):
        s = np.asarray(f["sqrt_v"])
        Q, SVh = (np.asarray(x) for x in _range_basis(f["F"]))
        r = Q.shape[1]
        for iu, u in enumerate(FREQS):
            KQ = _K(si, iq, u, Q, s)
            err[("K11", iq, iu)] = _rel(st["forms_j1"][iu][iq], Q.conj().T @ KQ)
            err[("KQ", iq, iu)] = _rel(st["KQ"][iu][iq], KQ)
            # exact two-block Galerkin on [Q, orth(P_perp K Q)]
            P = KQ - Q @ (Q.conj().T @ KQ)
            Uo, so, _ = np.linalg.svd(P, full_matrices=False)
            Wm = np.concatenate([Q, Uo[:, so > 1e-10 * np.linalg.norm(KQ, axis=0).max()]], 1)
            KW = Wm.conj().T @ _K(si, iq, u, Wm, s)
            Ainv = np.linalg.inv(np.eye(Wm.shape[1]) + 0.5 * (KW + KW.conj().T))[:r, :r]
            ref = SVh.conj().T @ (Ainv - np.eye(r)) @ SVh
            err[("BH", iq, iu)] = _rel(corr[float(u)][iq], ref)
    worst = max(err.values())
    print(f"N_xi {n_xi}: source rank {st['source_rank1']}, terms {st['n_terms']}, "
          f"degree {st['degree']}, block-2 dims {st.get('block2_dims')}; "
          + ", ".join(f"{k}: {v:.1e}" for k, v in sorted(err.items())))
    if exact:
        assert worst < 1e-7, err
    else:
        assert max(v for k, v in err.items() if k[0] == "K11") > 1e-4, err


def test_moment_pass_equals_vector_pass_on_the_whole_q_space(si, cpu_mesh_2x2):
    """When U spans Q_k' the Gram-moment pass (p/2 applies, mesh API) gives the same M_s
    as the vector pass (also with the k' rows sharded over an emulated 2x2 CPU mesh),
    and Q A_s Q U = U M_s (the back-projection's invariant form).
    U = the excluded eigenvectors of the dense H at every k (pad columns zero)."""
    import gw.screening_compressed as sc
    ctx = si["ctx"]
    nL = si["nL"]
    dims = [C.shape[0] - nL for C in si["C"]]
    r = max(dims)
    U = np.zeros((len(si["C"]), r) + si["C"][0].shape[1:], complex)
    for k, C in enumerate(si["C"]):
        U[k, :dims[k]] = C[nL:]
    U = jnp.asarray(U)
    assert sc.spans_q_space(ctx, np.asarray(dims))
    assert not sc.spans_q_space(ctx, np.asarray(dims) - 1)
    kern = sc.separable_kernel(np.asarray(ctx["arr"]["e_occ"]), np.asarray(ctx["arr"]["a"]),
                               np.asarray(ctx["arr"]["b"]), FREQS, rtol=1e-10)
    eta, Mv = sc.propagator_vectors(ctx, U, kern["coef"])
    Mm = sc.propagator_moments(ctx, U, kern["coef"])
    assert _rel(Mm, Mv) < 1e-10, _rel(Mm, Mv)
    Mmesh = sc.propagator_moments(ctx, U, kern["coef"], mesh=cpu_mesh_2x2)   # k' rows on 4 devices
    assert _rel(Mmesh, Mm) < 1e-12, _rel(Mmesh, Mm)
    UM = jnp.einsum("kasg,ckab->ckbsg", U, Mv)
    assert _rel(UM, eta) < 1e-10, _rel(UM, eta)


def _per_pair_least_squares(A_list, B_list, pts, rcond=1e-12):
    """The literal least-squares interpolating vectors from separable products
    (test-owned reference): F P^dag = sum_p (A_p A_p[pts]^dag) o (B_p B_p[pts]^dag),
    P P^dag the same on the point rows, Xi = (F P^dag)(P P^dag)^+ (eigen-range cut)."""
    FP = sum((A @ A[pts].conj().T) * (B @ B[pts].conj().T) for A, B in zip(A_list, B_list))
    PP = sum((A[pts] @ A[pts].conj().T) * (B[pts] @ B[pts].conj().T)
             for A, B in zip(A_list, B_list))
    w, V = np.linalg.eigh(0.5 * (PP + PP.conj().T))
    keep = w > rcond * w.max()
    return FP @ ((V[:, keep] / w[keep]) @ V[:, keep].conj().T)


def test_xi_fit_equals_the_per_pair_least_squares(si, cpu_mesh_2x2):
    """(B3) the second fit (``isdf.xi_fit``: k-grid-convolution Grams, sphere DFT slab by
    slab, C^+ from ``isdf.cplus``) gives the sources of the literal per-(k', wedge q)
    least-squares fit (umklapp phases built explicitly here, one pair per (k, q)), and
    the same xi with nu columns / k' rows owned across an emulated 2x2 CPU mesh (N_xi 41
    and 27 k': both padded to the 4 owners), and star blocks (pull-back gathers, conjugated
    images) equal to the same images passed as explicit cells.
    What would make it fail: the k-convolution direction (k+q vs k-q), a dropped Bloch
    or umklapp phase, conj(C^+) vs C^+, the 1/sqrt(N_r) sphere convention; on the mesh,
    pad columns entering C (they would take weight from the real points) or a k' owner
    reading another owner's C."""
    import math
    from ffi.fft import xla_reference
    import gw.complement_green as cg
    import gw.screening_compressed as sc
    ctx = si["ctx"]
    grid = ctx["grid"]
    fields = _fields(si)
    cells = [sc.field_cells(jnp.asarray(f["sqrt_v"])[:, None] * f["F"],
                            sc._flat_unique(f["gvecs"], grid), grid) for f in fields]
    with xla_reference():
        pts = sc.select_points(ctx, cells, 40)
        U, R, _ = sc.build_sources(ctx, cells, pts, slab_bytes=2e6)    # several slabs
    S_new = jnp.einsum("kasg,kax->kxsg", U, R)
    uc = np.asarray(sc._occ_cells(ctx))
    flat, mask = sc._sphere_flat(ctx)
    kmq, G0t = np.asarray(ctx["arr"]["kmq"]), np.asarray(ctx["arr"]["G0t"])
    worst = 0.0
    for kp in (0, 7, 20):
        A = [np.asarray(cg.umklapp_phase(G0t[iq, kp], grid)).reshape(-1)[:, None]
             * uc[int(kmq[iq, kp])] for iq in range(len(cells))]
        Xi = _per_pair_least_squares(A, [np.asarray(c).T for c in cells], np.asarray(pts))
        xg = math.sqrt(int(np.prod(grid))) * cg.gather_from_box(
            jnp.asarray(Xi.T).reshape((-1,) + tuple(grid)), flat[kp], grid, mask[kp])
        S_old = cg._q_sources(xg, ctx["arr"]["psi_L"][kp], ns=int(ctx["ns"]))
        worst = max(worst, _rel(S_new[kp], S_old))
    assert worst < 1e-10, worst
    import isdf.xi_fit as xf
    arr = ctx["arr"]
    G = np.stack([np.asarray(arr["Gx"]), np.asarray(arr["Gy"]), np.asarray(arr["Gz"])], -1)
    left, right = sc._family(ctx, cells)
    pts41 = np.sort(np.concatenate([np.asarray(pts), [int(np.setdiff1d(np.arange(50), pts)[0])]]))
    with xla_reference():
        one = xf.fit_xi(left, right, pts41, kvecs=ctx["kvecs"], grid=grid, sphere_G=G,
                        sphere_mask=arr["mask"], slab_bytes=2e6)
        four = xf.fit_xi(left, right, pts41, kvecs=ctx["kvecs"], grid=grid, sphere_G=G,
                         sphere_mask=arr["mask"], slab_bytes=2e6, mesh=cpu_mesh_2x2)
    from common.collectives import gather_to_host
    assert _rel(gather_to_host(four["xi"]), one["xi"]) < 1e-12
    assert np.array_equal(four["n_keep"], one["n_keep"])
    # star blocks (images read through a pull-back gather, conjugated on antiunitary
    # images) == the same images handed over as explicit cell arrays
    n_r = int(np.prod(grid))
    rng = np.random.default_rng(2)
    perm = np.stack([np.arange(n_r), np.arange(n_r), rng.permutation(n_r), rng.permutation(n_r)])
    conj = np.array([False, False, True, False])
    par = np.array([0, 1, 0, 1])
    m = np.stack([right[0][0], right[1][0], -np.asarray(right[0][0]), np.asarray(right[1][0])])
    explicit = [(m[b], (jnp.conj if conj[b] else (lambda z: z))(right[par[b]][1][:, perm[b]]))
                for b in range(4)]
    with xla_reference():
        a = xf.fit_xi(left, explicit, pts41, kvecs=ctx["kvecs"], grid=grid, sphere_G=G,
                      sphere_mask=arr["mask"], slab_bytes=2e6)
        b = xf.fit_xi(left, right, pts41, kvecs=ctx["kvecs"], grid=grid, sphere_G=G,
                      sphere_mask=arr["mask"], slab_bytes=2e6,
                      star=dict(parent=par, perm=perm, conj=conj, m=m))
    assert _rel(b["xi"], a["xi"]) < 1e-12
