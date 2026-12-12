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
    fields = _fields(si)
    rep = {}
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


def test_kgrid_convolution_fit_equals_the_per_pair_fit(si):
    """(B3') the k-grid-convolution Grams give the same sources as the (k', wedge q) pair
    loop of complement_green.fit_interpolating_vectors (G0 phases built explicitly there)."""
    import math
    import gw.complement_green as cg
    import gw.screening_compressed as sc
    ctx = si["ctx"]
    grid = ctx["grid"]
    fields = _fields(si)
    fset = sc.field_set([jnp.asarray(f["sqrt_v"])[:, None] * f["F"] for f in fields], fields, grid)
    cells = [sc.field_cells(f["Y"], f["flat"], grid) for f in fset]
    pts = sc.select_points(ctx, fset, 40)
    U, R, _ = sc.build_sources(ctx, fset, pts, slab_bytes=2e6)        # several slabs
    S_new = jnp.einsum("kasg,kax->kxsg", U, R)
    uc = sc._occ_cells(ctx)
    flat, mask = sc._sphere_flat(ctx)
    kmq, G0t = np.asarray(ctx["arr"]["kmq"]), np.asarray(ctx["arr"]["G0t"])
    worst = 0.0
    for kp in (0, 7, 20):
        A = [jnp.asarray(cg.umklapp_phase(G0t[iq, kp], grid)).reshape(-1)[:, None]
             * uc[int(kmq[iq, kp])] for iq in range(len(cells))]
        Xi = cg.fit_interpolating_vectors(A, [c.T for c in cells], jnp.asarray(pts))
        xg = math.sqrt(int(np.prod(grid))) * cg.gather_from_box(
            Xi.T.reshape((-1,) + tuple(grid)), flat[kp], grid, mask[kp])
        S_old = sc._sources_q_svd(xg, ctx["arr"]["psi_L"][kp], ns=int(ctx["ns"]))
        worst = max(worst, _rel(S_new[kp], S_old))
    assert worst < 1e-10, worst


def test_kprime_blocks_reduce_to_the_whole(si):
    """Lane L3 layout: every process reduces its own k' rows (``owned_kprimes``: equal blocks,
    a short block padded with its last row at weight 0) into the point-space forms (B6) and
    the back-projection (B7); the blocks of 4 emulated processes add up to the one-process
    result (one all-reduce in a run), also when groups of 2 or 3 processes share each k'
    row by panels of its source basis (vector pass per panel).  Odd tile/block sizes
    exercise the point padding.
    Fails if: a k' - q table entry is wrong (k' + q), the pad row is not weighted to 0, the
    forms/back-projection mix rows of different k', a padded point leaks into a sum."""
    import gw.screening_compressed as sc
    from gw.screening_sternheimer import _range_basis
    ctx = si["ctx"]
    grid = ctx["grid"]
    nk = int(ctx["nk"])
    fields = _fields(si)
    kern = sc.separable_kernel(np.asarray(ctx["arr"]["e_occ"]), np.asarray(ctx["arr"]["a"]),
                               np.asarray(ctx["arr"]["b"]), FREQS, rtol=1e-10)
    flat_q = [sc._flat_unique(f["gvecs"], grid) for f in fields]
    Q = [_range_basis(f["F"])[0] for f in fields]
    y = [jnp.asarray(f["sqrt_v"])[:, None] * q for f, q in zip(fields, Q)]
    fset = sc.field_set(y, fields, grid)
    pts = sc.select_points(ctx, fset, 40)
    fp = [sc.field_points(yy, fl, grid, ctx["qvecs"][iq], pts) for iq, (yy, fl) in
          enumerate(zip(y, flat_q))]
    U, R, rk = sc.build_sources(ctx, fset, pts)
    spans = sc.spans_q_space(ctx, rk)
    kw = dict(n_u=2, tile=7, chunk=5, spans=spans)

    def run(rows, w, member=0, group=1):
        idx = jnp.asarray(rows)
        f, b, _, _ = sc.kprime_pass(ctx, kern, U[idx], R[idx], rows, w, pts, [fp, fp],
                                    back=dict(Y=fp, flat_q=flat_q, block=6),
                                    panel=(member, group), **kw)
        return np.asarray(f), [np.asarray(x) for x in b]
    f_all, b_all = run(np.arange(nk), np.ones(nk))
    for world, group, n_pad in ((4, 1, 1), (4, 2, 1), (3, 3, 0)):
        f_sum, b_sum = 0.0, [0.0] * len(b_all)
        pads = 0
        for rank in range(world):
            rows, w, member, g = sc.owned_kprimes(nk, world=world, rank=rank, group=group)
            assert g == group
            pads += int(np.sum(w == 0)) if member == 0 else 0
            f, b = run(rows, w, member, g)
            f_sum = f_sum + f
            b_sum = [x + y_ for x, y_ in zip(b_sum, b)]
        assert pads == n_pad                      # 27 rows on 4 blocks of 7; 2 x 14; 1 x 27
        assert _rel(f_sum, f_all) < 1e-12, (world, group, _rel(f_sum, f_all))
        assert max(_rel(x, y_) for x, y_ in zip(b_sum, b_all)) < 1e-12, (world, group)
    assert np.linalg.norm(f_all) > 0 and min(np.linalg.norm(x) for x in b_all) > 0
    kmq = sc.k_minus_q_rows(ctx)
    kgrid, gidx, _, _ = sc.kgrid_tables(ctx["kvecs"])
    qg = sc.q_grid_index(ctx["qvecs"], kgrid)
    lhs = np.stack(np.unravel_index(gidx[kmq], kgrid), -1)
    rhs = np.mod(np.stack(np.unravel_index(gidx, kgrid), -1)[:, None]
                 - np.stack(np.unravel_index(qg, kgrid), -1)[None], kgrid)
    assert np.array_equal(lhs, rhs)


def test_pivot_points_match_product_points_and_split_over_blocks(cpu_mesh_2x2):
    """Lane L3 point selection (one jitted orbit-aware pivoted Gram-Schmidt) gives
    ``complement_green.product_points``'s pivots, plain and orbit-closed, on one block and
    with the box points split over the 4 devices of a 2x2 mesh (per pivot: one all-gather
    of each block's best (norm, index) and of the pivot column).  Fails if: the global
    argmax tie-break or the owner column is wrong, a retired point is re-picked, an orbit
    is cut, or a pad column (N_r not a multiple of the blocks) is ever chosen."""
    import gw.complement_green as cg
    import gw.screening_compressed as sc
    rng = np.random.default_rng(5)
    n_s, n_r, n_xi = 48, 301, 30
    Y = rng.standard_normal((n_s, n_r)) + 1j * rng.standard_normal((n_s, n_r))
    Y = Y * np.exp(-np.arange(n_r) / 120.0)[None, :]             # graded column norms
    orbit = rng.permutation(np.repeat(np.arange(n_r // 3 + 1), 3)[:n_r])
    ref = cg.product_points(Y, n_xi)
    ref_o = cg.product_points(Y, n_xi, orbit=orbit)
    assert np.array_equal(sc._pivot_points(jnp.asarray(Y), n_xi, None, n_r, n_r, None), ref)
    got_o = sc._pivot_points(jnp.asarray(Y), n_xi, None, n_r, n_r, orbit)
    assert np.array_equal(got_o, ref_o) and len(got_o) >= n_xi
    nc = -(-n_r // 4)
    for orb, want in ((None, ref), (orbit, ref_o)):
        got = sc._pivot_points(jnp.asarray(Y), n_xi, cpu_mesh_2x2, n_r, nc, orb, whole=True)
        assert np.array_equal(got, want), (orb is None, got, want)


def test_points_are_gauge_invariant():
    """(C1) the sketch samples the product space through rho_k(r, r_j) and the field kernel
    sum_b c_b(r) conj(c_b(r'_j)): a unitary mixing of the occupied orbitals at a k (the
    roundoff-determined gauge of degenerate multiplets) or of the field columns leaves the
    points unchanged.  Fails if the sketch weights orbitals or fields individually (a
    Gaussian combination of u_vk picks another point set after the rotation)."""
    import gw.screening_compressed as sc
    rng = np.random.default_rng(7)
    grid, nk, nocc, ns, nq = (4, 4, 4), 2, 3, 2, 2
    n_r = int(np.prod(grid))

    def crand(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    u = crand(nk, nocc, ns, n_r)
    ctx = dict(grid=grid, arr=dict(u_occ_r=jnp.asarray(u)), G0=np.zeros((nq, nk, 3), int))
    G = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3)[:20]
    flat = sc._flat_unique(G, grid)
    Ys = [crand(20, 5) for _ in range(nq)]
    fset = [dict(Y=jnp.asarray(Y), flat=flat) for Y in Ys]
    pts = sc.select_points(ctx, fset, 15)
    # mix the occupied orbitals (both spinor components) at k = 1 and the fields of q = 0
    Uo = np.linalg.qr(crand(nocc, nocc))[0]
    u2 = u.copy()
    u2[1] = np.einsum("ab,bsr->asr", Uo, u[1])
    Uf = np.linalg.qr(crand(5, 5))[0]
    fset2 = [dict(Y=jnp.asarray(Ys[0] @ Uf), flat=flat), fset[1]]
    ctx2 = dict(ctx, arr=dict(u_occ_r=jnp.asarray(u2)))
    pts2 = sc.select_points(ctx2, fset2, 15)
    assert len(pts) == 15 and np.array_equal(pts, pts2), (pts, pts2)
