"""gw/complement_green.py — the complement Green function between smooth interpolating vectors.

Shared by the empty-band-free Σ_c tail (``gw.sigma_high_band``, THEORY_ADDENDUM §7
"T3") and the cubic screening backend (agent C, ``oracle/SCREENING_SCALING.md``
route (d)).  Owner: agent X; consumers import, never copy.

The idea (§7): never sample excluded states at points; interpolate the LOW-energy
products that feed them and take the excluded-space propagator between the
interpolating vectors:

    (C1) points r_ν: pivoted QR of a sketch of the products f(r) (shared by every k')
    (C2) f(r) ≈ Σ_ν ξ_{ν,k'}(r) f(r_ν),  Ξ = (F P†)(P P†)⁺  with separable products
         f = A·B (Hadamard Gram identities, as in ISDF)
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




def product_points(sketch, n_xi, *, orbit=None, mesh=None):
    """(C1) points: column-pivoted QR of a sketch of the products, on the device.

    ``sketch (n_s, n_r)`` (rows: random combinations of the products, columns:
    box points) -> sorted flat box indices.  Businger–Golub pivoting by modified
    Gram–Schmidt with downdated column norms (re-orthogonalised once): at step
    t the column of largest residual norm is taken, normalised against the
    chosen ones and removed from every residual norm.  Cost ``n_xi · n_s · n_r``;
    same pivots as LAPACK ``geqp3`` in exact arithmetic (tested).

    ``mesh`` (more than one device): ``sketch`` is a global array whose COLUMNS
    are block-distributed over every mesh device (``P(None, mesh axes)``,
    ``n_r`` a multiple of the device count).  Each device downdates the norms of
    its own columns (cost ``n_xi · n_s · n_r / P``); a step adds two all-gathers
    of one scalar per device (the largest norm, then the lowest near-max index)
    and one psum of the pivot column (``n_s``).  The chosen basis ``Q (n_s,
    n_xi)`` is replicated.  Pivot rule (both forms): the lowest index within
    ``PIVOT_TIE_RTOL`` of the largest residual norm (deterministic under
    roundoff for symmetry-tied columns; geqp3 takes the first maximum).

    ``orbit (n_r,)`` int, optional: symmetry-orbit label of every box point
    (:func:`grid_orbits`).  Then whole orbits are taken — the orbit holding the
    largest residual norm, all its members in turn — until at least ``n_xi``
    points are chosen, so the set is closed under the group and the executor's
    unfold tables exist for it (the Laplace-window executor needs orbit-closed
    centroids).  Returns ``(n,)`` with ``n >= n_xi``.
    """
    multi = mesh is not None and int(mesh.devices.size) > 1
    if multi and orbit is None:
        from common.collectives import gather_to_host
        n = min(int(n_xi), int(sketch.shape[1]))
        return np.sort(gather_to_host(_pgs_mesh_fn(mesh, n)(sketch)))
    Y = sketch if multi else jnp.asarray(sketch, jnp.complex128)
    if orbit is None:
        n = min(int(n_xi), int(Y.shape[1]))
        return np.sort(np.asarray(_pivoted_gram_schmidt(Y, n)))
    orbit = np.asarray(orbit)
    members = {}
    for i, o in enumerate(orbit):
        members.setdefault(int(o), []).append(i)
    n_cap = int(n_xi) + max(len(m) for m in members.values())
    init, pick, step = _orbit_fns(mesh if multi else None, int(Y.shape[0]), n_cap)
    Q, norms = init(Y)
    chosen, t = [], 0
    while len(chosen) < int(n_xi):
        p = int(np.asarray(_scalar(pick(norms))))
        for i in members[int(orbit[p])]:
            Q, norms = step(Y, Q, norms, np.int32(i), np.int32(t))
            chosen.append(i)
            t += 1
    return np.sort(np.asarray(chosen))


def grid_orbits(pullback):
    """Orbit labels of the box points under a group: ``pullback (n_ops, n_r)`` int
    (``SymMaps.fft_grid_pullback``: the point each operation sends r to) -> ``(n_r,)``.
    Union–find over every operation's point map."""
    pb = np.asarray(pullback)
    parent = np.arange(pb.shape[1])

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for row in pb:
        for i, j in enumerate(row):
            a, b = find(i), find(int(j))
            if a != b:
                parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(pb.shape[1])])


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


def _scalar(x):
    from common.collectives import gather_to_host
    return gather_to_host(x)


def _orbit_pick_core(norms, axes=None):
    """Global pivot index under the tie rule (lowest index within PIVOT_TIE_RTOL of the max)."""
    m = jnp.max(norms)
    if axes:
        m = jnp.max(jax.lax.all_gather(m, axes))
    near = norms >= m - PIVOT_TIE_RTOL * jnp.abs(m)
    pl = jnp.argmax(near)
    if not axes:
        return pl.astype(jnp.int32)
    cand = jnp.where(near[pl], (pl + jax.lax.axis_index(axes) * norms.shape[0]).astype(jnp.int32),
                     jnp.iinfo(jnp.int32).max)
    return jnp.min(jax.lax.all_gather(cand, axes))


def _orbit_step_core(Y, Q, norms, p, t, axes=None):
    """One pivot: orthonormalise column ``p`` (global index) of Y against Q[:, :t] (twice),
    store it at t, downdate every residual norm (this device's columns) and retire p."""
    n_loc = Y.shape[1]
    if axes:
        me = jax.lax.axis_index(axes)
        own, pl = (p // n_loc) == me, p % n_loc
        y = jax.lax.psum(jnp.where(own, Y[:, pl], jnp.zeros_like(Y[:, pl])), axes)
    else:
        pl, y = p, Y[:, p]
    for _ in range(2):
        y = y - Q @ (jnp.conj(Q).T @ y)
    y = y / jnp.maximum(jnp.linalg.norm(y), 1e-300)
    Q = Q.at[:, t].set(y)
    norms = norms - jnp.abs(jnp.conj(y) @ Y) ** 2
    if axes:
        return Q, norms.at[pl].set(jnp.where(own, -jnp.inf, norms[pl]))
    return Q, norms.at[pl].set(-jnp.inf)


@functools.lru_cache(maxsize=None)
def _orbit_fns(mesh, n_s, n_cap):
    """``(init, pick, step)`` of the orbit-closed pivoted Gram-Schmidt: one device, or the
    sketch columns block-distributed over ``mesh`` (norms with them, Q replicated)."""
    def init_core(Y, axes=None):
        return jnp.zeros((n_s, n_cap), Y.dtype), jnp.sum(jnp.abs(Y) ** 2, axis=0)
    if mesh is None:
        return jax.jit(init_core), jax.jit(_orbit_pick_core), jax.jit(_orbit_step_core)
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    ax = tuple(mesh.axis_names)
    C, R, K = P(None, ax), P(), P(ax)
    sm = lambda f, i, o: jax.jit(shard_map(functools.partial(f, axes=ax), mesh=mesh,
                                           in_specs=i, out_specs=o, check_vma=False))
    return (sm(init_core, (C,), (R, K)), sm(_orbit_pick_core, (K,), R),
            sm(_orbit_step_core, (C, R, K, R, R), (R, K)))


#: Near-tie window of the pivot choice (relative to the largest residual norm): among the
#: columns within it the LOWEST index is taken.  Symmetry-equivalent box points have equal
#: residual norms in exact arithmetic, so a plain argmax picks among them by roundoff, and a
#: roundoff-level change upstream (another device count, block size or reduction order)
#: then selects a different point set (Si8, 1 vs 4 devices: QPs 0.07 meV apart at
#: N_xi = 2 N_mu).  The window makes the choice a function of the norms to 1e-9.
PIVOT_TIE_RTOL = 1e-9


def _pgs_core(Y, n_xi, axes=None):
    """Pivots of the column-pivoted Gram-Schmidt on ``Y (n_s, n_loc)``: the whole
    sketch (``axes`` None) or this device's column block inside ``shard_map``.  Pivot:
    the lowest index whose residual norm is within ``PIVOT_TIE_RTOL`` of the largest."""
    n_s, n_loc = Y.shape
    norms = jnp.sum(jnp.abs(Y) ** 2, axis=0)
    Q = jnp.zeros((n_s, n_xi), Y.dtype)
    piv = jnp.zeros(n_xi, jnp.int32)
    me = jax.lax.axis_index(axes) if axes else 0

    def step(t, st):
        Q, norms, piv = st
        m = jnp.max(norms)
        if axes:
            m = jnp.max(jax.lax.all_gather(m, axes))                    # global max
        near = norms >= m - PIVOT_TIE_RTOL * jnp.abs(m)
        pl = jnp.argmax(near)                                            # lowest local index
        if axes:
            big = jnp.iinfo(jnp.int32).max
            cand = jnp.where(near[pl], (pl + me * n_loc).astype(jnp.int32), big)
            p = jnp.min(jax.lax.all_gather(cand, axes))                  # lowest global index
            own = (p // n_loc) == me
            y = jax.lax.psum(jnp.where(own, Y[:, pl], jnp.zeros_like(Y[:, pl])), axes)
        else:
            p, y = pl.astype(jnp.int32), Y[:, pl]
        for _ in range(2):                                  # re-orthogonalise once
            y = y - Q @ (jnp.conj(Q).T @ y)
        y = y / jnp.maximum(jnp.linalg.norm(y), 1e-300)
        Q = Q.at[:, t].set(y)
        norms = norms - jnp.abs(jnp.conj(y) @ Y) ** 2
        norms = norms.at[pl].set(jnp.where(own, -jnp.inf, norms[pl]) if axes else -jnp.inf)
        return Q, norms, piv.at[t].set(p)

    _, _, piv = jax.lax.fori_loop(0, n_xi, step, (Q, norms, piv))
    return piv


_pivoted_gram_schmidt = jax.jit(_pgs_core, static_argnames=("n_xi", "axes"))


@functools.lru_cache(maxsize=None)
def _pgs_mesh_fn(mesh, n_xi):
    """The column-distributed pivoted Gram-Schmidt (``product_points(mesh=)``)."""
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    axes = tuple(mesh.axis_names)
    return jax.jit(shard_map(functools.partial(_pgs_core, n_xi=int(n_xi), axes=axes),
                             mesh=mesh, in_specs=P(None, axes), out_specs=P(),
                             check_vma=False))


def fit_interpolating_vectors(A_list, B_list, pts, *, rcond=1e-12):
    """(C2) least-squares interpolating vectors at one k' from separable products.

    The products are ``A_p(r, j) B_p(r, b)`` over pairs ``p``: ``A_p (n_r, m_A)``,
    ``B_p (n_r, m_B)`` (e.g. e^{iG₀·r} ĝ*_j and û_aσ).  With the Hadamard Gram
    identities (ISDF): F P† = Σ_p (A_p A_p[pts]†) ∘ (B_p B_p[pts]†),
    P P† = Σ_p (A_p[pts] A_p[pts]†) ∘ (B_p[pts] B_p[pts]†);  Ξ = (F P†)(P P†)⁺.
    Returns ``Ξ (n_r, n_xi)``.
    """
    FP, PP = None, None
    for A, B in zip(A_list, B_list):
        A, B = jnp.asarray(A), jnp.asarray(B)
        Ap, Bp = A[pts], B[pts]
        fp = (A @ jnp.conj(Ap).T) * (B @ jnp.conj(Bp).T)
        pp = (Ap @ jnp.conj(Ap).T) * (Bp @ jnp.conj(Bp).T)
        FP = fp if FP is None else FP + fp
        PP = pp if PP is None else PP + pp
    return FP @ herm_pinv_power(PP, -1.0, rcond)


def point_phase(kfrac, pts, grid):
    """``e^{ik·r_ν}`` at the points, ``kfrac (…, 3)`` crystal -> ``(…, n_xi)``."""
    r = np.stack(np.unravel_index(np.asarray(pts), tuple(grid)), -1) / np.asarray(grid, float)
    return np.exp(2j * np.pi * np.asarray(kfrac) @ r.T)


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
