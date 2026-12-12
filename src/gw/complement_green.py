"""gw/complement_green.py — the complement Green function between smooth interpolating vectors.

Shared by the empty-band-free Σ_c tail (``gw.sigma_high_band``, THEORY_ADDENDUM §7
"T3") and the cubic screening backend (agent C, ``oracle/SCREENING_SCALING.md``
route (d)).  Owner: agent X; consumers import, never copy.

The idea (§7): never sample excluded states at points; interpolate the LOW-energy
products that feed them and take the excluded-space propagator between the
interpolating vectors:

    (C1) points r_ν and (C2) the interpolating vectors ξ_{ν,k'} of the products:
         the second ISDF fit, ``isdf.xi_fit`` (one fit for both product families;
         the orbit labels of an orbit-closed point set: :func:`box_point_orbits`)
    (C3) G^l_{k'}(νσ, ν'σ') = ⟨ξ_ν e_σ| Q e^{−τ_l(H − E₀)} Q |ξ_ν' e_σ'⟩
         (Chebyshev moments of the lifted H, ``solvers.high_band_resolvent``),
         phased G̃ = e^{ik'·(r_ν − r_ν')} G so the q sum is a k-grid convolution
    (C4) Σ_q X_{k−q} ∘ Y_q as one FFT cyclic convolution on the grid

Box conventions (one owner, so sources and densities are the same sums):
    φ(r)  = Σ_G u(G) e^{iG·r}            (inverse transform, norm='forward')
    f̃(G) = (1/N) Σ_r f(r) e^{−iG·r}     (forward transform, norm='forward')
so ρ̃_ah(G) = f̃[φ_a φ*_h e^{iG₀·r}](G) is the dimensionless pair convolution of
unit-normalised coefficient vectors that V = Z†vZ with v = 8π/(Ω|q+G|²) expects.
"""
from __future__ import annotations

import functools

import numpy as np
import jax
import jax.numpy as jnp


def _plan(grid, sign):
    from common.fourier_plan import LocalFourierPlan
    return LocalFourierPlan(tuple(int(n) for n in grid), (-3, -2, -1), sign=sign,
                            norm="forward")


def scatter_to_box(coef, flat_idx, grid):
    """``(…, nG)`` sphere coefficients -> ``(…, *grid)`` box function φ(r).

    ``flat_idx (nG,)`` int: each sphere G's flat box index (G mod N, C order);
    pad slots must carry zero coefficients (``.add`` keeps them harmless).
    """
    n = int(np.prod(grid))
    lead = coef.shape[:-1]
    box = jnp.zeros(lead + (n,), dtype=jnp.complex128).at[..., flat_idx].add(coef)
    return _plan(grid, +1)(box.reshape(lead + tuple(grid)))


def gather_from_box(f_box, flat_idx, grid, mask=None):
    """``(…, *grid)`` f(r) -> ``(…, nG)`` f̃(G) at the sphere's flat indices."""
    lead = f_box.shape[:-3]
    ft = _plan(grid, -1)(f_box.astype(jnp.complex128)).reshape(lead + (-1,))
    out = ft[..., flat_idx]
    return out if mask is None else out * mask


def umklapp_phase(G0, grid):
    """``e^{iG₀·r}`` on the box, ``G0 (3,)`` int Miller (crystal) components."""
    axes = [np.arange(int(n)) / float(n) for n in grid]
    rr = np.meshgrid(*axes, indexing="ij")
    arg = 2.0 * np.pi * sum(float(G0[i]) * rr[i] for i in range(3))
    return jnp.asarray(np.exp(1j * arg))


def herm_pinv_power(M, power, rcond):
    """``M^power`` on the eigen-range of Hermitian PSD ``M`` (relative cutoff ``rcond``)."""
    from distrib_la import eigh_local
    M = 0.5 * (M + jnp.conj(M).T)
    w, U = eigh_local(M)
    keep = w > rcond * jnp.max(w)
    wp = jnp.where(keep, jnp.where(keep, w, 1.0) ** power, 0.0)
    return (U * wp[None, :]) @ jnp.conj(U).T




def tail_laplace_rule(x_min, x_max, *, rel_tol=1e-9, max_nodes=64):
    """(X4) ``1/x ≈ Σ_j α_j e^{−τ_j x}`` on ``[x_min, x_max]`` Ry, x_min > 0.

    Owner: ``minimax_screening.solve_laplace_minimax_interval`` (the χ0 rule's
    planner).  Its target is absolute on 1/x; ``rel_tol`` is relative to
    1/x_min, the largest value of the kernel on the interval.

    Returns ``(tau, alpha, max_abs_err)``, float64 ``(n_tau,)``.
    """
    if not (x_max > x_min > 0.0):
        raise ValueError(
            f"GATE sigma_high_band_noncrossing: got x in [{x_min:.6g}, {x_max:.6g}] Ry; "
            "want 0 < x_min < x_max (every excluded band above every evaluation "
            "energy); fix: raise the retained band count or lower the evaluation window")
    from .minimax_screening import solve_laplace_minimax_interval
    rule = solve_laplace_minimax_interval(
        float(x_min), float(x_max), target_error=float(rel_tol) / float(x_min),
        max_nodes=int(max_nodes))
    return (np.asarray(rule.tau, np.float64), np.asarray(rule.alpha, np.float64),
            float(rule.max_error))




def node_coefficients(a, b, tau, alpha, e_ref, omega_min, x_min, *, rel_tol=1e-10):
    """Chebyshev rows of ``e^{−τ_j(λ − e_ref)}`` on ``[a, b]``, each to its OWN tolerance.

    Node j enters Σ^H weighted by α_j e^{−τ_j Ω} ≤ α_j e^{−τ_j Ω_min}; asking every
    row for the same relative accuracy wastes degree on the long-τ nodes
    (oracle §7 C4).  Row j is cut at the absolute tail
    ``rel_tol / (x_min α_j e^{−τ_j Ω_min})``, i.e. ``rel_tol`` relative to the
    kernel's largest value 1/x_min.  Returns ``(n_tau, p+1)`` zero-padded.
    """
    from solvers.high_band_resolvent import exponential_chebyshev_coefficients
    rows = []
    for t, al in zip(np.asarray(tau), np.asarray(alpha)):
        atol = float(rel_tol) / (float(x_min) * abs(float(al)) * np.exp(-t * float(omega_min)))
        rows.append(exponential_chebyshev_coefficients(float(a), float(b), float(t), e_ref,
                                                       atol=atol)[0])
    p1 = max(len(r) for r in rows)
    return np.stack([np.pad(r, (0, p1 - len(r))) for r in rows])




def k_minus_q_tables(kvecs, q, *, tol=1e-8):
    """``kvecs[k] − q = kvecs[kp[k]] + G0[k]``: ``kp (nk,)`` int, ``G0 (nk, 3)`` int.

    ``kvecs (nk, 3)`` crystal (the loader's representatives), ``q (3,)`` crystal.
    Refuses a k − q that is not on the list (``GATE sigma_high_band_kq``).
    """
    kv = np.asarray(kvecs, np.float64)
    d = kv - np.asarray(q, np.float64)[None]
    diff = d[:, None, :] - kv[None, :, :]
    hit = np.all(np.abs(diff - np.rint(diff)) < tol, axis=-1)
    if not np.all(hit.sum(axis=1) == 1):
        raise ValueError("GATE sigma_high_band_kq: k − q is not a unique grid point "
                         f"for q = {np.asarray(q).tolist()}")
    kp = np.argmax(hit, axis=1)
    return kp, np.rint(d - kv[kp]).astype(np.int64)




def flat_box_index(miller, grid):
    """``(…, 3)`` signed Miller rows -> flat C-order index of ``G mod N`` on ``grid``."""
    m = np.mod(np.asarray(miller, np.int64), np.asarray(grid, np.int64))
    return np.ravel_multi_index(tuple(np.moveaxis(m, -1, 0)), tuple(int(n) for n in grid))




def box_point_orbits(sym, grid):
    """Orbit labels of every box point under the run's group, in the CENTROID convention.

    ``symmetry_maps.centroid_source_map_and_wrap`` on all ``prod(grid)`` points
    (BGW r-action, TRS-extended exactly as ``PackedCentroidBasis.build`` uses it)
    and ``permutation_orbit_labels``: a union of these orbits is a point set the
    centroid packing / k-unfold / q-wedge machinery accepts.  Returns ``(n_r,)``.
    """
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import centroid_source_map_and_wrap, permutation_orbit_labels
    grid = tuple(int(v) for v in np.asarray(grid).reshape(3))
    idx = np.stack(np.unravel_index(np.arange(int(np.prod(grid))), grid), -1).astype(np.int32)
    n_spatial = int(np.asarray(sym.sym_matrices).shape[0])
    perm, _ = centroid_source_map_and_wrap(
        idx, np.asarray(sym.sym_matrices)[:n_spatial], np.asarray(sym.translations)[:n_spatial],
        np.asarray(grid, dtype=np.int32), extend_trs=True, validate=False)
    return np.asarray(permutation_orbit_labels(perm))


def kgrid_convolution(X, Y, kgrid):
    """(C4) ``Σ_q X[k − q] · Y[q]`` on the k grid: ``X, Y (nk, …)`` (C order over ``kgrid``).

    One FFT cyclic convolution over the three grid axes, elementwise in the
    trailing axes (the Hadamard product of §7).  Returns ``(nk, …)``.
    """
    kg = tuple(int(n) for n in kgrid)
    nk = int(np.prod(kg))
    tail = X.shape[1:]
    Xf = jnp.fft.fftn(jnp.reshape(X, kg + tail), axes=(0, 1, 2))
    Yf = jnp.fft.fftn(jnp.reshape(Y, kg + tuple(Y.shape[1:])), axes=(0, 1, 2))
    return jnp.reshape(jnp.fft.ifftn(Xf * Yf, axes=(0, 1, 2)), (nk,) + tuple(jnp.broadcast_shapes(tail, tuple(Y.shape[1:]))))


def complement_green_nodes(ctx, sources, coef):
    """(C3) ``G^l_{k'} = Σ_ℓ coef[l, k', ℓ] (QS)† T_ℓ(Ĥ_{k'}) (QS)`` for every k' of K's context.

    ``sources (nk, n_src, ns, ngkmax)`` in each k's H order (ξ_ν e_σ on the
    orbital sphere); ``coef (n_tau, nk, p+1)`` the per-node exponential rows on
    each k's [a_k, b_k] (:func:`node_coefficients`).  Returns ``(n_tau, nk, n_src,
    n_src)``.  ``gw.high_band_response.chebyshev_moments_high`` (Q, lifted H, doubling).
    """
    from . import high_band_response as hbr
    return hbr.chebyshev_moments_high(ctx, sources, coef=coef, gram=True)


def xi_file_io(config, wfn):
    """Where and whether the second fit's ξ files go (``isdf.xi_fit.fit_or_read_xi``).

    Beside ``zeta_q.h5`` in the run's ``tmp/``; written under
    ``write_restart_tensors`` and read back under ``restart`` when their
    provenance matches; neither without the WFN path (its ``mf_header`` heads
    the file).  Returns the keyword dict of ``fit_or_read_xi`` minus ``path``,
    plus ``tmp``.
    """
    import os
    wfn_path = getattr(wfn, "path", None)
    on = wfn_path is not None and config is not None
    return dict(tmp=os.path.join(getattr(config, "input_dir", "") or ".", "tmp"),
                restart=on and bool(getattr(config, "restart", False)),
                write=on and bool(getattr(config, "write_restart_tensors", False)),
                wfn_path=wfn_path, cutoff_ry=float(getattr(wfn, "ecutwfc", 0.0) or 0.0))


@functools.partial(jax.jit, static_argnames=("ns",))
def _q_sources(xi, psi_L_k, *, ns):
    """``(N, ngk)`` sphere vectors ξ̃_ν -> Q (ξ̃_ν e_σ), ``(N ns, ns, ngk)`` (row ν ns + σ)."""
    nxi, ngk = xi.shape
    S = jnp.zeros((nxi, ns, ns, ngk), jnp.complex128)
    for s in range(ns):
        S = S.at[:, s, s, :].set(xi)
    S = S.reshape(nxi * ns, ns, ngk)
    ov = jnp.einsum("bsg,jsg->jb", jnp.conj(psi_L_k), S)
    return S - jnp.einsum("jb,bsg->jsg", ov, psi_L_k)


@functools.partial(jax.jit, static_argnames=("ns",))
def _weighted_svd(S, w, chalf, *, ns):
    """SVD of W S (C^{1/2} ⊗ 1_σ): ``S (N ns, ns, ngk)`` -> ``(U (ns ngk, N ns), s)``."""
    Sm = S.reshape(S.shape[0], -1).T                                   # (ns ngk, N ns)
    n = chalf.shape[0]
    A = jnp.einsum("gvs,vw->gws", (w[:, None] * Sm).reshape(-1, n, ns), chalf).reshape(Sm.shape)
    U, s, _ = jnp.linalg.svd(A, full_matrices=False)
    return U, s


@functools.partial(jax.jit, static_argnames=("ns", "r"))
def _truncated_basis(S, U, w, *, ns, r):
    """Orthonormal basis of span W^{-1} U_r and the coefficients of the W-weighted rank-r
    approximant S_r = W^{-1} U_r U_r^H W S in it: ``(B (r, ns, ngk), R (r, N ns))``."""
    Sm = S.reshape(S.shape[0], -1).T
    Ur = U[:, :r]
    B, T = jnp.linalg.qr(Ur / w[:, None])
    R = T @ (jnp.conj(Ur).T @ (w[:, None] * Sm))
    return B.T.reshape(r, ns, -1), R


def source_basis(xi, psi_L, *, ns, weight, chalf=None, rank_cap=None, rtol=1e-12):
    """The propagated basis of every k''s sources (``oracle/SCREENING_SCALING.md`` §4 (d)).

    The sources S_{k'} = Q (ξ̃_{k'ν} e_σ) are represented by the W-weighted rank-r
    approximant S_r = W^{-1} U_r U_r^H W S, U_r the top-r left singular vectors of
    W S (C^{1/2} ⊗ 1_σ): W = ``weight`` (T_G + Δ)^{-1/2} diagonal on the sphere, C^{1/2}
    the fit's point Gram factor (``isdf.xi_fit``: sources weighted by how strongly the
    products load on them).  r = min(``rank_cap``, #(s > rtol s_max)); without a cap
    S_r = S (the range compression), with the oversampled points of the fit the cap
    L ns keeps the H-applications at L per k' (§4 (d): the ceiling within one step).

    Parameters
    ----------
    xi : (nk, N, ngk) — the fit's ξ̃ (unitary sphere convention).
    psi_L : (nk, n_L, ns, ngk) — the retained orbitals (Q = 1 − Ψ_L Ψ_L†).
    weight : (nk, ngk) float > 0 — W on each sphere (pad slots: any positive value).
    chalf : (nk, N, N) or None — C^{1/2} factor (None: identity).
    rank_cap : int or None — at most this many basis vectors per k'.

    Returns ``B (nk, r_max, ns, ngk)`` (orthonormal rows, zero pad rows), ``R (nk, r_max,
    N ns)`` (S_r = B^T R per k'), ``ranks (nk,)``.
    """
    nk, nxi = int(xi.shape[0]), int(xi.shape[1])
    eye = jnp.eye(nxi, dtype=jnp.complex128)
    Bs, Rs, ranks = [], [], []
    for kp in range(nk):
        S = _q_sources(xi[kp], psi_L[kp], ns=ns)
        w = jnp.tile(jnp.asarray(weight[kp], jnp.float64), ns)             # (ns ngk,)
        U, s = _weighted_svd(S, w, eye if chalf is None else chalf[kp], ns=ns)
        s_h = np.asarray(s)
        r = int(np.sum(s_h > rtol * s_h[0]))
        if rank_cap is not None:
            r = min(r, int(rank_cap))
        B, R = _truncated_basis(S, U, w, ns=ns, r=r)
        Bs.append(B)
        Rs.append(R)
        ranks.append(r)
    rmax = max(ranks)
    B = jnp.stack([jnp.pad(b, ((0, rmax - b.shape[0]), (0, 0), (0, 0))) for b in Bs])
    R = jnp.stack([jnp.pad(x, ((0, rmax - x.shape[0]), (0, 0))) for x in Rs])
    return B, R, np.asarray(ranks)


def field_star(sym, tables, grid):
    """Every full-zone q of a wedge as an image of its wedge row, for box functions.

    ``tables`` : the wedge tables of ``gw.v_q_g_flat.q_wedge`` (``irr_idx``, ``sym_idx``
    (augmented operation rows: antiunitary ones at ``>= n_sym_spatial``), ``q_irr_frac``).
    A Bloch function of wedge row p transforms under the row's operation {S|τ} as
    ψ_{Sq}(r) = ψ_q(S^{-1}(r − τ)) (conjugated on antiunitary rows), so its cell part at the
    image is the parent's cell part pulled back on the box, up to a constant phase, at the
    EXACT momentum m = S q_p (``SymMaps.operation_rows``' reciprocal action; the fit
    carries the umklapp of m against the k list).  Returns ``dict(parent (n_q,), m (n_q, 3),
    perm (n_q, N_r) int32 (``SymMaps.fft_grid_pullback``: c_q(r) = c_p(r[perm])), conj (n_q,))``,
    the ``star`` argument of ``isdf.xi_fit.fit_xi``.  :func:`check_field_star` gates it.
    """
    rows = np.asarray(tables["sym_idx"], np.int32)
    idx = np.asarray(tables["irr_idx"], np.int64)
    qp = np.asarray(tables["q_irr_frac"], np.float64)
    S_k, _, trs = sym.operation_rows(rows)
    m = np.einsum("fij,fj->fi", np.asarray(S_k, np.float64), qp[idx])
    perm = np.asarray(sym.fft_grid_pullback(rows, tuple(int(n) for n in grid)), np.int32)
    return dict(parent=idx, m=m, perm=perm, conj=np.asarray(trs, bool), q_parent=qp)


def check_field_star(star, kvecs, u_cells, grid, *, n_pairs=48, tol=1e-8, seed=7):
    """GATE xi_star_convention: the star's gathers transport the occupied projector.

    For every image q_f of parent q_p (both are k-points of ``kvecs``, the context's
    full list), D_{q_f}(r, r') = e^{iG₀·(r − r')} D_{q_p}(r[perm], r'[perm]) (conjugated on
    antiunitary rows), D_k(r, r') = Σ_v u_vk(r) conj u_vk(r') the spin-summed occupied
    projector (gauge, degeneracy and spinor-rotation invariant), G₀ = m − q_f.  The same
    gathers then transport the fields, which are scalar Bloch functions.  ``u_cells``
    ``(nk, N_r, n_o)``.  Returns the largest relative miss; refuses above ``tol``.
    """
    kv = np.asarray(kvecs, np.float64)
    rng = np.random.default_rng(seed)
    n_r = int(np.prod(grid))
    a, b = rng.integers(0, n_r, n_pairs), rng.integers(0, n_r, n_pairs)
    x = np.stack(np.unravel_index(np.arange(n_r), tuple(grid)), -1) / np.asarray(grid, float)

    def k_index(v):
        d = kv - np.asarray(v)[None]
        hit = np.flatnonzero(np.all(np.abs(d - np.rint(d)) < 1e-8, axis=1))
        if hit.size != 1:
            raise ValueError("GATE xi_star_convention: a star momentum is not on the k list")
        return int(hit[0])

    worst = 0.0
    for f in range(len(star["parent"])):
        kf = k_index(star["m"][f])
        G0 = np.rint(np.asarray(star["m"][f]) - kv[kf])
        p = int(star["parent"][f])
        q_p = np.asarray(star["q_parent"][p], np.float64)
        kp = k_index(q_p)
        G_p = np.rint(q_p - kv[kp])                      # the parent's cells ride q_p, not kv[kp]
        u_f = np.asarray(u_cells[kf])
        u_p = np.asarray(u_cells[kp])
        D_f = np.einsum("io,io->i", u_f[a], np.conj(u_f[b]))
        pa, pb = np.asarray(star["perm"][f])[a], np.asarray(star["perm"][f])[b]
        D_p = np.einsum("io,io->i", u_p[pa], np.conj(u_p[pb])) * np.exp(
            -2j * np.pi * (x[pa] - x[pb]) @ G_p)                 # D at the momentum q_p
        if star["conj"][f]:
            D_p = np.conj(D_p)
        pred = np.exp(2j * np.pi * (x[a] - x[b]) @ G0) * D_p
        worst = max(worst, float(np.abs(D_f - pred).max() / max(np.abs(D_f).max(), 1e-300)))
    if worst > tol:
        raise ValueError(
            f"GATE xi_star_convention: the star's pull-back gathers miss the occupied "
            f"projector by {worst:.2e} (want <= {tol:g}); the field images would not be the "
            "symmetry images of the wedge fields (operation / pull-back convention)")
    return worst
