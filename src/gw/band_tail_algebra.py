"""Dense algebra of the band tail for a group of q: moments to kernels, kernels to residues.

Three stages, written once in terms of :class:`solvers.moment_tail.DenseOps`:

* :func:`frame_stage`, a frame ``h`` with ``V = h h^+``, in which the fields are orthonormal;
* :func:`static_stage`, before the W model: closure moments and stored bands to the static
  response of the tail, its change on the imaginary axis, ``V~`` and the trial functions;
* :func:`pole_stage`, after it: residues of the common poles and the matrices that
  evaluate the internal electrons.

:func:`run_stage` runs them on ``P(None, 'x', 'y')`` faces, every product distributed (few q,
large matrices), or as one program per device on whole matrices (many q).
"""
from __future__ import annotations

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from solvers.moment_tail import (
    COMMON_NODES, COMMON_POLES, TRIAL_NODES, DenseOps, cap_psd, common_pole_residues,
    confine_zeroth, consistent_third, dynamic_value_and_vectors, local_ops, positive_part,
    ritz_value_and_vectors, ritz_vectors, stationary_moments)

_FACE = P(None, "x", "y")
#: What :func:`omitted_moments` tries in turn, for each q the first that works: ``(share of
#: the remainder kept, regular part in the weight that was subtracted, isotropic regular part in
#: the Rayleigh spectral scale of that weight)``.  Fields in a vacuum hardly couple to the
#: electrons at all, and the error of the subtraction, 1e-5 to 1e-4 of the largest weight, may
#: exceed what is left.  Above nearly complete stored bands the remainder is all error; the
#: last entry leaves it out, a tail of zero.
_REGULAR_CHOICES = ((1.0, 0.01, 0.0), (1.0, 0.01, 1.0e-4), (1.0, 0.01, 1.0e-3),
                    (1.0, 0.1, 1.0e-2), (0.0, 0.01, 1.0e-4))
#: The static response of a tail is positive.  Below this negative value it is refused
#: (small noisy negative modes in ``(-0.1, 0)`` are projected cleanly to 0 by
#: :func:`solvers.moment_tail.positive_part` instead of discarding the entire q-point's tail).
_LEAST_RESPONSE = -0.1
#: Energies (over the edge) and shares of the regular part.
_REGULAR = ((1.0, 0.85), (7.0, 0.15))
_REG_INV_SUM = sum(c / x for x, c in _REGULAR)
_REG_S0 = sum(c for _, c in _REGULAR)
_REG_S1 = sum(c * x for x, c in _REGULAR)
#: Quantized SUMMA panel budget floor for ``face_ops.mm`` (ceiling uses canonical ``distrib_la.ANALYTIC_TILE_BYTES``).
_FACE_PANEL_FLOOR = 64 << 20
#: Eigenvalues of V below this fraction of its Rayleigh spectral scale are no potentials.
_COULOMB_FLOOR = 2.0e-9
#: Matrices one q occupies at most in a stage: compiled as one program per device, which sets
#: the width of a group, and on faces.
MATRICES_PER_Q = 80
FACES_PER_Q = 30


# ---------------------------------------------------------------------------
# The operations on mesh faces
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _lin_program(mesh, count: int, with_one: bool):
    def local(*args):
        weights = args[:count]
        if with_one:
            one, tiles = args[count], args[count + 1:]
        else:
            one, tiles = None, args[count:]
        out = sum(w[:, None, None] * t for w, t in zip(weights, tiles))
        return out + one[:, None, None] * _on_diagonal(out) if with_one else out
    n_rep = count + (1 if with_one else 0)
    in_specs = (*([P()] * n_rep), *([_FACE] * count))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=in_specs,
                             out_specs=_FACE, check_vma=False),
                   out_shardings=NamedSharding(mesh, _FACE))


def _on_diagonal(tile):
    rows, cols = (lax.axis_index(s) * n + jnp.arange(n)
                  for s, n in zip(("x", "y"), tile.shape[1:]))
    return rows[:, None] == cols[None, :]


def _rayleigh_from_sums(tr, tr2):
    frob = jnp.sqrt(jnp.maximum(tr2, 0.0))
    use_rayleigh = tr > frob
    return jnp.where(use_rayleigh, tr2 / jnp.where(use_rayleigh, tr, 1.0), frob)


def _top(tile):
    """Unitarily- and pad-invariant Rayleigh spectral scale ``Tr(A^2)/Tr(A)`` (capped at ``||A||_F``)."""
    from lxkit import ordered_psum
    if int(tile.shape[1]) == 0 or int(tile.shape[2]) == 0:
        return jnp.zeros(tile.shape[0], dtype=jnp.float64)
    tr_loc = jnp.sum(jnp.where(_on_diagonal(tile), tile.real, 0.0), axis=(1, 2))
    tr2_loc = jnp.sum(jnp.real(tile * jnp.conj(tile)), axis=(1, 2))
    sums = ordered_psum(jnp.stack([tr_loc, tr2_loc], axis=0), ("x", "y"))
    return _rayleigh_from_sums(sums[0], sums[1])


@lru_cache(maxsize=4)
def _top_program(mesh):
    return jax.jit(shard_map(_top, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False),
                   out_shardings=NamedSharding(mesh, P()))


@lru_cache(maxsize=4)
def weakest_scale_program(mesh):
    """Per-q unitarily- and pad-invariant screening diagnostic ``1 - s(I - C)`` on ``_FACE``.

    Uses the Rayleigh spectral scale ``s(D) = Tr(D^2) / Tr(D)`` (capped at ``||D||_F``) of
    ``D = I - C >= 0``, which vanishes on null/pad slots (where ``C = I``) and is invariant
    under any unitary frame rotation ``C -> Q^H C Q`` or identity padding ``C (+) I_k``.
    """
    def local(tile):
        return 1.0 - _top(_on_diagonal(tile).astype(tile.dtype) - tile)

    return jax.jit(shard_map(local, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False),
                   out_shardings=NamedSharding(mesh, P()))


@lru_cache(maxsize=4)
def _col_scale_program(mesh):
    def local(a, vec):
        col_start = lax.axis_index("y") * a.shape[2]
        v_slice = lax.dynamic_slice_in_dim(vec, col_start, a.shape[2], axis=1)
        return a * v_slice[:, None, :]
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_FACE, P()), out_specs=_FACE,
                             check_vma=False),
                   out_shardings=NamedSharding(mesh, _FACE))


@lru_cache(maxsize=4)
def _conj_mul_add_program(mesh):
    def local(a0, b0, a1, b1):
        return jnp.conj(a0) * b0 + jnp.conj(a1) * b1
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_FACE,) * 4, out_specs=_FACE,
                             check_vma=False),
                   out_shardings=NamedSharding(mesh, _FACE))


@lru_cache(maxsize=4)
def _lift_program(mesh):
    def local(a, x):
        return a + x * _top(a)[:, None, None] * _on_diagonal(a)
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_FACE, P()), out_specs=_FACE,
                             check_vma=False),
                   out_shardings=NamedSharding(mesh, _FACE))


@lru_cache(maxsize=16)
def _sound_program(mesh, count: int, with_like: bool = True):
    """Which matrices of a stack are finite and not too large, the same answer on every rank."""
    from lxkit import ordered_psum

    if not with_like:
        def local_fin(*tiles):
            finite = jnp.all(
                jnp.stack([jnp.all(jnp.isfinite(a), axis=(1, 2)) for a in tiles]), axis=0)
            return lax.pmin(finite.astype(jnp.int32), ("x", "y"))
        return jax.jit(shard_map(local_fin, mesh=mesh, in_specs=(_FACE,) * count,
                                 out_specs=P(), check_vma=False),
                       out_shardings=NamedSharding(mesh, P()))

    def local(like, x, *tiles):
        finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(a), axis=(1, 2)) for a in tiles]), axis=0)
        ok_fin = lax.pmin(finite.astype(jnp.int32), ("x", "y"))
        if int(tiles[0].shape[1]) == 0 or int(tiles[0].shape[2]) == 0:
            return ok_fin
        diag0 = _on_diagonal(tiles[0])
        diag_l = _on_diagonal(like)
        t0_tr = jnp.sum(jnp.where(diag0, tiles[0].real, 0.0), axis=(1, 2))
        t0_tr2 = jnp.sum(jnp.real(tiles[0] * jnp.conj(tiles[0])), axis=(1, 2))
        lk_tr = jnp.sum(jnp.where(diag_l, like.real, 0.0), axis=(1, 2))
        lk_tr2 = jnp.sum(jnp.real(like * jnp.conj(like)), axis=(1, 2))
        sums = ordered_psum(jnp.stack([t0_tr, t0_tr2, lk_tr, lk_tr2], axis=0), ("x", "y"))
        return ok_fin * (_rayleigh_from_sums(sums[0], sums[1]) <= x * _rayleigh_from_sums(sums[2], sums[3]))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_FACE, P(), *([_FACE] * count)),
                             out_specs=P(), check_vma=False),
                   out_shardings=NamedSharding(mesh, P()))


@lru_cache(maxsize=2)
def _pick_program(mesh):
    def local(done, old, new):
        return jnp.where(done[:, None, None], old, new)
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(P(), _FACE, _FACE), out_specs=_FACE,
                             check_vma=False),
                   out_shardings=NamedSharding(mesh, _FACE))


@lru_cache(maxsize=4)
def face_ops(mesh) -> DenseOps:
    """:class:`DenseOps` on faces; no operation replicates a matrix."""
    import distrib_la
    from common.collectives import (
        device_put_process_local, device_put_process_local_cached, warm_mesh_cliques)
    from lxkit import memory, ordered_norm
    rep = NamedSharding(mesh, P())
    face = NamedSharding(mesh, _FACE)

    def mm(a, b, *, ta="N", tb="N", c=None, alpha=1.0):
        if not (isinstance(a, jax.core.Tracer) or isinstance(b, jax.core.Tracer)):
            warm_mesh_cliques(mesh)
        a = distrib_la.ensure_sharding(a, face)
        b = distrib_la.ensure_sharding(b, face)
        c = None if c is None else distrib_la.ensure_sharding(c, face)
        return distrib_la.panel_matmul(
            a, b, mesh=mesh,
            panel_bytes=memory.panel_budget_bytes(
                0.10, floor=_FACE_PANEL_FLOOR, ceil=distrib_la.ANALYTIC_TILE_BYTES),
            transa=ta, transb=tb, c=c, alpha=alpha, beta=0.0 if c is None else 1.0,
        )

    def lin(*terms, one=0.0):
        nb = int(terms[0][1].shape[0])

        def _host_vec(v):
            a = np.asarray(v, dtype=np.float64)
            return np.ascontiguousarray(np.broadcast_to(a, (nb,)))

        def _dev_vec(v):
            if isinstance(v, jax.Array):
                arr = (v if isinstance(getattr(v, "sharding", None), NamedSharding)
                       else device_put_process_local(v, rep))
                if arr.dtype != jnp.float64:
                    arr = arr.astype(jnp.float64)
                return arr if arr.shape == (nb,) else jnp.broadcast_to(arr, (nb,))
            return device_put_process_local_cached(_host_vec(v), rep)

        w_vecs = tuple(_dev_vec(x) for x, _ in terms)
        tiles = tuple(a for _, a in terms)
        if isinstance(one, jax.Array):
            return _lin_program(mesh, len(terms), True)(*w_vecs, _dev_vec(one), *tiles)
        o_host = _host_vec(one)
        if bool(np.any(o_host != 0.0)):
            return _lin_program(mesh, len(terms), True)(
                *w_vecs, device_put_process_local_cached(o_host, rep), *tiles)
        return _lin_program(mesh, len(terms), False)(*w_vecs, *tiles)

    def lift(a, x):
        return _lift_program(mesh)(a, device_put_process_local_cached(np.float64(x), rep))

    def first_sound(f, values, like=None, x=1.0):
        limit = None if like is None else device_put_process_local_cached(np.float64(x), rep)
        kept, done = None, False
        for value in values:
            out = f(value)
            leaves = jax.tree.leaves(out)
            if like is None:
                sound = np.asarray(_sound_program(mesh, len(leaves), False)(*leaves)).astype(bool)
            else:
                sound = np.asarray(_sound_program(mesh, len(leaves), True)(
                    like, limit, *leaves)).astype(bool)
            if kept is not None and np.any(done):
                mask = device_put_process_local(done, rep)
                out = jax.tree.map(lambda new, old: _pick_program(mesh)(mask, old, new), out, kept)
            kept, done = out, done | sound
            if np.all(done):
                break
        return kept
    return DenseOps(mm=mm, inv=partial(distrib_la.block_inverse, mesh=mesh),
                    cholesky=partial(distrib_la.block_cholesky, mesh=mesh), lin=lin, lift=lift,
                    herm=partial(distrib_la.hermitian_part, mesh=mesh), first_sound=first_sound,
                    top=_top_program(mesh),
                    norm_bound=partial(ordered_norm, axis=(1, 2), mesh=mesh, spec=_FACE),
                    col_scale=_col_scale_program(mesh), conj_mul_add=_conj_mul_add_program(mesh),
                    all_finite=_sound_program(mesh, 1, False),
                    cho_factor=partial(distrib_la.block_cholesky_factor, mesh=mesh),
                    tri_solve=partial(distrib_la.block_tri_solve, mesh=mesh),
                    cho_solve=partial(distrib_la.block_cho_solve, mesh=mesh),
                    cho_solve_fwd=partial(distrib_la.block_cho_solve_fwd, mesh=mesh),
                    hpd_check=partial(distrib_la.block_hpd_check, mesh=mesh),
                    adj=partial(distrib_la.adjoint_face, mesh=mesh))


def _cho_solve_fwd(ops: DenseOps, a, b, *, return_factor: bool = False):
    if ops.cho_solve_fwd is not None:
        return ops.cho_solve_fwd(a, b, return_factor=return_factor)
    low = ops.cho_factor(a)
    y = ops.tri_solve(low, b, trans="N")
    return (low, y) if return_factor else y


# ---------------------------------------------------------------------------
# Before the W model
# ---------------------------------------------------------------------------

def frame_stage(ops: DenseOps, operands) -> dict:
    """``h`` with ``h h^+ = V``, ``h_inv``, and ``h_sub = V h_inv^+`` for exact subtraction.

    A triangular factor serves as well as the root of ``V`` and needs no eigenproblem.
    Padding and centroids in excess of the plane waves of the potential leave ``V`` singular:
    ``V`` lifted to ``l l^+`` is factorized, ``h = V l^-+`` vanishes where ``V`` does, and
    the sharpened projector ``q(P) = P^2 (3 I - 2 P)`` on ``P = Herm(l^-1 h)`` suppresses
    nullspace leakage to ``O(eps * floor^-1)`` while keeping ``h_inv = q(P) l^-1`` and
    ``h_sub = h q(P) = V h_inv^+`` power-matched for stored-band subtraction.
    """
    v, = operands
    if ((ops.cho_solve_fwd is not None or ops.cho_factor is not None)
            and ops.tri_solve is not None and ops.adj is not None):
        l_fac, h_dag = _cho_solve_fwd(ops, ops.lift(v, _COULOMB_FLOOR), v, return_factor=True)
        h = ops.adj(h_dag)
        del h_dag
        p = ops.herm(ops.tri_solve(l_fac, h, trans="N"))
        p2 = ops.herm(ops.mm(p, p))
        p_proj = ops.herm(ops.mm(p2, ops.lin((-2.0, p), one=3.0)))
        del p, p2
        h_inv_dag = ops.tri_solve(l_fac, p_proj, trans="C")
        del l_fac
        h_inv = ops.adj(h_inv_dag)
        del h_inv_dag
        h_sub = ops.mm(h, p_proj)
        return dict(h=h, h_inv=h_inv, h_sub=h_sub)
    _, l_inv = ops.cholesky(ops.lift(v, _COULOMB_FLOOR))
    h = ops.mm(v, l_inv, tb="C")
    p = ops.herm(ops.mm(l_inv, h))
    p2 = ops.herm(ops.mm(p, p))
    p_proj = ops.herm(ops.mm(p2, ops.lin((-2.0, p), one=3.0)))
    del p, p2
    h_inv = ops.mm(p_proj, l_inv)
    h_sub = ops.mm(h, p_proj)
    return dict(h=h, h_inv=h_inv, h_sub=h_sub)


def _regular_functional(ops: DenseOps, regular, trial, *, nu: float = 0.0, delta0=None):
    """Regular-part Rayleigh-Ritz functional ``J_reg(T; i nu)`` at the total trial ``T``."""
    t0, t1 = trial
    nu2 = float(nu) ** 2
    a0 = sum(c * (x + nu2 / x) for x, c in _REGULAR)
    a1 = sum(c * x * (x + nu2 / x) for x, c in _REGULAR)
    a2 = sum(c * (x ** 2) * (x + nu2 / x) for x, c in _REGULAR)
    rt0 = ops.mm(regular, t0)
    rt1 = ops.mm(regular, t1)
    lin_term = ops.lin((2.0 * _REG_S0, rt0), (2.0 * _REG_S1, rt1))
    if nu2 != 0.0 and delta0 is not None:
        dt0 = ops.mm(delta0, t0)
        q0_rhs = ops.lin((-a0, rt0), (-2.0 * a1, rt1), (nu2, dt0))
        del dt0
    else:
        q0_rhs = ops.lin((-a0, rt0), (-2.0 * a1, rt1))
    del rt0
    out = ops.mm(t0, q0_rhs, ta="C", c=lin_term)
    del q0_rhs
    out = ops.mm(t1, rt1, ta="C", alpha=-a2, c=out)
    del rt1
    return ops.herm(out)


def omitted_moments(ops: DenseOps, closure, stored, h, unit: float, *, factor=None,
                    return_static: bool = False) -> tuple:
    """Moments of the omitted bands, energies over ``unit``, ready to be inverted.

    ``closure[kappa]`` counts all bands, between orthonormal fields; ``stored[kappa]`` the
    stored ones, between centroids; both lists are emptied.  Where the omitted bands carry
    almost no weight (long waves) the difference is mostly error, and a resolvent built from
    it alone is arbitrary.  A small part of what was subtracted, spread over energies like the
    tail of a long wave, makes every direction definite (:data:`_REGULAR_CHOICES`).  Then
    ``M_3`` is made consistent with ``M_1`` and ``M_2``, and ``M_0``, which carries the error of the
    pairs with zero energy, is confined to the interval these allow.

    Evaluates ``A_tot(0) - J_reg(T_0; 0)`` (subtracting the regular part's Rayleigh-Ritz
    functional at the total trial ``T_0``) so the residual is strictly variational for the
    omitted tail without negative bias.  ``factor`` turns ``int dmu / x`` into the response;
    without it the moments only serve as a trial and none is returned.
    """
    bare, removed = [], None
    for kappa in range(4):
        low = ops.herm(ops.mm(h, ops.mm(stored.pop(0), h), ta="C"))
        removed = low if removed is None else removed
        scale = 1.0 / unit**kappa
        bare.append(ops.herm(ops.lin((scale, closure.pop(0)), (-scale, low))))

    def safe(choice):
        kept, weight, isotropic = (choice[i] for i in range(3))
        regular = ops.lin((weight, ops.lift(removed, isotropic / weight)))
        m = [ops.lin((kept, a), (sum(c * x**kappa for x, c in _REGULAR), regular))
             for kappa, a in enumerate(bare)]
        m[3] = consistent_third(ops, m)
        m[0] = confine_zeroth(ops, m)
        if factor is None:
            return (*m, regular)
        if ops.all_finite is not None and not isinstance(m[0], jax.core.Tracer):
            f3, f0 = ops.all_finite(m[3]), ops.all_finite(m[0])
            ok_m = np.asarray(f3).astype(bool) & np.asarray(f0).astype(bool)
            if not bool(np.any(ok_m)):
                if ops.hpd_check is not None:
                    return (*m, regular, m[3], m[0])
                return (*m, regular, m[3], m[0], m[3])
        a0_tot, t0 = ritz_value_and_vectors(ops, m, 0.0)
        j0 = _regular_functional(ops, regular, t0)
        response = ops.lin((factor, a0_tot), (-factor, j0))
        if ops.hpd_check is not None:
            # NaN-mask rows whose response falls below _LEAST_RESPONSE without explicit inversion.
            ok_resp = ops.hpd_check(ops.lin((1.0, response), one=-_LEAST_RESPONSE))
            mask = jnp.where(ok_resp, 1.0, jnp.nan)
            response = ops.lin((mask, response))
            return (*m, regular, response, a0_tot)
        guard = ops.inv(ops.lin((1.0, response), one=-_LEAST_RESPONSE))
        return (*m, regular, response, a0_tot, guard)
    out = ops.first_sound(safe, _REGULAR_CHOICES)
    if return_static:
        return list(out[:4]), out[4], None if factor is None else out[5], None if factor is None else out[6]
    return list(out[:4]), out[4], None if factor is None else out[5]


def tail_kernels(ops: DenseOps, moments, regular, k0, factor: float, *,
                 static_total=None) -> tuple:
    """``C = [1 + K_t(0)]^-1`` and ``K_t(i nu_s) - K_t(0)`` from :func:`omitted_moments`.

    ``moments[kappa]`` is ``M_kappa / edge**kappa`` between orthonormal fields and
    ``K_t(z) = factor int dmu x / (x^2 - z^2)``, ``factor = 2 g_s / edge``; ``k0`` its static
    value.  Enforces matrix passivity and imaginary-axis monotonicity
    ``0 <= K_t(i nu_2) <= K_t(i nu_1) <= K_t(0)`` so ``0 < C <= I`` and ``dK <= 0``.
    """
    if static_total is None:
        a0_tot, t0 = ritz_value_and_vectors(ops, moments, 0.0)
        j0 = _regular_functional(ops, regular, t0)
    else:
        a0_tot = static_total
        j0 = ops.lin((1.0, a0_tot), (-1.0 / factor, k0))
    delta0 = ops.lin((_REG_INV_SUM, regular), (-1.0, j0))
    k_raw = []
    for nu in COMMON_NODES[1:]:
        a_nu, t_nu = dynamic_value_and_vectors(ops, moments, a0_tot, nu)
        j_nu = _regular_functional(ops, regular, t_nu, nu=nu, delta0=delta0)
        k_raw.append(ops.lin((factor, a_nu), (-factor, j_nu)))
    del a0_tot, j0, delta0
    k_0 = positive_part(ops, k0)
    k_1 = cap_psd(ops, k_0, k_raw[0])
    k_2 = cap_psd(ops, k_1, k_raw[1])
    change = [ops.lin((1.0, k_1), (-1.0, k_0)),
              ops.lin((1.0, k_2), (-1.0, k_0))]
    return ops.herm(ops.inv(ops.lin((1.0, k_0), one=1.0))), change


def static_stage(ops: DenseOps, operands, *, n_sets: int, g_s: float, edge: float,
                 first: float) -> dict:
    """``operands`` = closure moments, stored moments (set by set), ``h_sub`` (and optional ``v``).

    The second set, if there is one, is the average external state; its lowest excitation is
    ``first`` times the edge.  When ``v`` is supplied as a trailing operand, computes
    ``V~ = V - h_sub (I - C) h_sub^+`` (guaranteed PSD for ``0 <= C <= I`` and exact ``V``
    when ``K_t = 0``).
    """
    has_v = len(operands) == 8 * n_sets + 2
    h_sub = operands[8 * n_sets]
    v = operands[8 * n_sets + 1] if has_v else None
    factor = 2.0 * g_s / edge
    closure, stored = ([operands[4 * (n + i):4 * (n + i + 1)] for i in range(n_sets)]
                       for n in (0, n_sets))
    operands.clear()                                                # each is used once
    moments, regular, k0, a0_tot = omitted_moments(
        ops, closure[0], stored[0], h_sub, edge, factor=factor, return_static=True)
    weak, change = tail_kernels(ops, moments, regular, k0, factor, static_total=a0_tot)
    del moments, regular, k0, a0_tot
    if has_v:
        v_screen = ops.herm(ops.mm(
            ops.mm(h_sub, ops.lin((-1.0, weak), one=1.0)), h_sub, tb="C",
            alpha=-1.0, c=ops.lin((1.0, v))))
        del v
    else:
        v_screen = ops.herm(ops.mm(ops.mm(h_sub, weak), h_sub, tb="C"))
    out = dict(weak=weak, change=change, v_screen=v_screen, trials=[], check=[])
    if n_sets == 2:
        window, _, _ = omitted_moments(ops, closure[1], stored[1], h_sub, first * edge)
        window = [ops.lin((first**kappa, m)) for kappa, m in enumerate(window)]
        out["trials"] = [ritz_vectors(ops, window, g) for g in TRIAL_NODES]
        # Index 1 corresponds to COMMON_POLES[0] (matching _check_trial(..., first + COMMON_POLES[0])).
        t0, t1 = out["trials"][1]
        # The columns of the first add up to the diagonal of M_0 T_0 + M_1 T_1.
        cma = ops.conj_mul_add
        prod = (jnp.conj(window[0]) * t0 + jnp.conj(window[1]) * t1
                if cma is None else cma(window[0], t0, window[1], t1))
        out["check"] = [prod, window[0]]
    return out


# ---------------------------------------------------------------------------
# After the W model
# ---------------------------------------------------------------------------

def _local_frob_norm(a):
    if int(a.shape[-1]) == 0 or int(a.shape[-2]) == 0:
        return jnp.zeros(a.shape[0], dtype=jnp.float64)
    return jnp.sqrt(jnp.maximum(jnp.sum(jnp.real(a * jnp.conj(a)), axis=(-2, -1)), 0.0))


def common_pole_samples(ops: DenseOps, weak, kernel_change, stored) -> list:
    """``T(i nu_s) = (V - V~) - (W - W_A)(i nu_s)`` at the common sample points, in the frame.

    ``stored[s-1]`` is ``C - W_A(i nu_s)``, the pole sum of the W model at ``nu_s``, s = 1, 2.
    Writes ``D = -dK >= 0 = R R^H`` (via Cholesky of ``D + delta I`` with ``R = D L^-H``)
    and evaluates the Woodbury HPD form

        W - W_A = W_A R (I - R^H W_A R)^-1 R^H W_A,

    whose inner matrix ``I - R^H W_A R`` is strictly Hermitian positive definite even when
    ``I + W_A dK`` has indefinite Hermitian part or vanishing leading blocks, with zero
    cancellation as ``dK -> 0``.
    """
    samples = [ops.lin((-1.0, weak), one=1.0)]
    norm_fn = ops.norm_bound if ops.norm_bound is not None else _local_frob_norm
    parent_scale = norm_fn(samples[0])
    for change, s_a in zip(kernel_change, stored):
        w_a = ops.herm(ops.lin((1.0, weak), (-1.0, s_a)))
        d = ops.lin((-1.0, change))
        alpha = norm_fn(d)
        live = alpha > 1.0e-30
        delta = jnp.where(live, jnp.maximum(1.0e-11 * alpha, 1.0e-11 * parent_scale), 1.0)
        if ops.cho_solve_fwd is not None or (ops.cho_factor is not None and ops.tri_solve is not None):
            r_dag = _cho_solve_fwd(ops, ops.lin((1.0, d), one=delta), d, return_factor=False)
            del d
            b_mat_dag = ops.mm(r_dag, w_a)
            del w_a
            inner = ops.herm(ops.mm(b_mat_dag, r_dag, tb="C", alpha=-1.0))
            del r_dag
            z = _cho_solve_fwd(ops, ops.lin((1.0, inner), one=1.0), b_mat_dag, return_factor=False)
            del inner, b_mat_dag
            dw = ops.herm(ops.mm(z, z, ta="C"))
            del z
        else:
            _, l_inv = ops.cholesky(ops.lin((1.0, d), one=delta))
            r = ops.mm(d, l_inv, tb="C")
            del d, l_inv
            b_mat = ops.mm(w_a, r)
            del w_a
            inner = ops.herm(ops.mm(r, b_mat, ta="C", alpha=-1.0))
            inv_m = ops.inv(ops.lin((1.0, inner), one=1.0), hermitian=True)
            del r, inner
            dw = ops.herm(ops.mm(ops.mm(b_mat, inv_m), b_mat, tb="C"))
            del b_mat, inv_m
        dw = ops.lin((jnp.where(live, 1.0, 0.0), dw))
        samples.append(ops.lin((-1.0, weak), (-1.0, dw), one=1.0))
    return samples


def pole_stage(ops: DenseOps, operands, poles2, *, edge: float) -> dict:
    """``operands`` = ``h_sub, h_inv, weak, change (2), b`` and the ``trials`` (8, 6, or none).

    ``b`` ``(q, n, m)`` with ``poles2`` ``(q, m)`` (Ry^2) is the W model.  ``residues[k]`` belongs
    to ``W ~ 2 B g / (z^2 - g^2)``, ``pull[l]`` to the closure moments between orthonormal
    fields and ``low[l]`` to the stored bands between centroids.
    """
    h, h_inv, weak, change, b, trials = (*operands[:3], operands[3:5], operands[5], operands[6:])
    v = ops.mm(h_inv, b)
    scale_col = ops.col_scale if ops.col_scale is not None else (lambda a, vec: a * vec[:, None, :])
    stored = [ops.mm(scale_col(v, 1.0 / (poles2 + (nu * edge) ** 2)), v, tb="C")
              for nu in COMMON_NODES[1:]]
    parts = common_pole_residues(ops, common_pole_samples(ops, weak, change, stored))

    def between_centroids(d, scale):
        res = ops.herm(ops.mm(ops.mm(h, d), h, tb="C"))
        return res if isinstance(scale, float) and scale == 1.0 else ops.lin((scale, res))
    out = dict(residues=[between_centroids(d, 0.5 * g * edge) for d, g in zip(parts, COMMON_POLES)],
               pull=[], low=[])
    if trials:
        pairs = list(zip(trials[0::2], trials[1::2]))
        trial_nodes = TRIAL_NODES if len(pairs) == len(TRIAL_NODES) else COMMON_POLES
        s = stationary_moments(
            ops, pairs, trial_nodes, vectors=ops.lin((1.0 / edge, v)),
            energies=jnp.sqrt(jnp.maximum(poles2, 0.0)) / edge,
            residues=parts, residue_nodes=COMMON_POLES)
        out["pull"] = [x if power == 0 else ops.lin((edge**-power, x))
                       for power, x in enumerate(s)]
        out["low"] = [between_centroids(x, 1.0) for x in out["pull"]]
    return out


# ---------------------------------------------------------------------------
# Where a stage runs
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _local_program(stage, mesh, count: int, n_tables: int, static_key: tuple, float_keys: tuple):
    from distrib_la import local_batch

    resident = tuple(range(count, count + n_tables + (1 if float_keys else 0)))

    def kernel(*args):
        kw = dict(static_key)
        if float_keys:
            scalars = args[count + n_tables]
            for i, name in enumerate(float_keys):
                kw[name] = scalars[0, i]
        return stage(local_ops(), list(args[:count]), *args[count : count + n_tables], **kw)
    return local_batch(kernel, mesh, resident=resident)


def run_stage(stage, mesh, operands, *tables, whole: bool, **static):
    """``stage`` on faces ``(q, n, m)``; ``whole`` runs each q on one device.

    ``tables`` are replicated ``(q, m)`` arrays.  Continuous float keyword parameters
    (``edge``, ``first``, ``g_s``) are passed as traced scalars so cache keys never
    specialize on float values.
    """
    if not whole:
        return stage(face_ops(mesh), operands, *tables, **static)
    from common.collectives import device_put_process_local
    from distrib_la import batch_layout
    float_items = sorted((k, float(v)) for k, v in static.items()
                         if isinstance(v, (float, np.floating)))
    static_items = tuple(sorted((k, v) for k, v in static.items()
                                if not isinstance(v, (float, np.floating))))
    float_keys = tuple(k for k, _ in float_items)
    program = _local_program(stage, mesh, len(operands), len(tables), static_items, float_keys)
    extra = [batch_layout(t, mesh) for t in tables]
    if float_keys:
        nb = int(operands[0].shape[0])
        vals = np.broadcast_to(
            np.asarray([v for _, v in float_items], dtype=np.float64)[None, :],
            (nb, len(float_keys)),
        )
        extra.append(batch_layout(
            device_put_process_local(np.ascontiguousarray(vals), NamedSharding(mesh, P())),
            mesh,
        ))
    return program(*operands, *extra)


def group_width(n_q: int, n: int, mesh, available_bytes: float | None = None, *,
                dtype=np.complex128) -> int:
    """How many q a group takes: a multiple of the ranks (whole matrices), or one (faces)."""
    from common.gpu_utils import device_budget_bytes
    from common.stage_plan import choose_q_batch_width
    from lxkit import memory
    if memory.force_distributed_la():
        return 1
    # From the budget of the run, not from what happens to be free: the two routes differ in the
    # last bits, and a restart must find the same Coulomb matrix.
    room = (0.8 * float(device_budget_bytes())
            if available_bytes is None else float(available_bytes))
    return choose_q_batch_width(n_q, n, mesh, room, matrices_per_q=MATRICES_PER_Q, dtype=dtype)


# ---------------------------------------------------------------------------
# Small programs on faces
# ---------------------------------------------------------------------------

def _col_sum_local(a):
    from lxkit import ordered_psum
    col = ordered_psum(jnp.sum(jnp.real(a), axis=1), "x")
    gathered = lax.all_gather(jnp.swapaxes(col, 0, 1), "y", axis=0, tiled=True)
    return jnp.swapaxes(gathered, 0, 1)


@lru_cache(maxsize=4)
def _diagonal_program(mesh):
    from .ppm_sigma import band_diagonal_slots
    slots = band_diagonal_slots(mesh, 3)
    return jax.jit(lambda a: jnp.sum(jnp.real(slots(a)), axis=-1),
                   out_shardings=NamedSharding(mesh, P()))


@lru_cache(maxsize=4)
def trial_stats_program(mesh):
    """Fused ``(column_sums(products), diagonal(zeroth))`` on device (1 sync instead of 2)."""
    from .ppm_sigma import band_diagonal_slots
    slots = band_diagonal_slots(mesh, 3)
    col_sum = shard_map(_col_sum_local, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False)
    rep = NamedSharding(mesh, P())
    return jax.jit(
        lambda products, zeroth: (col_sum(products), jnp.sum(jnp.real(slots(zeroth)), axis=-1)),
        out_shardings=(rep, rep),
    )


def all_finite_dev(arrays, mesh):
    """Single-collective device finiteness flags for ``arrays`` on ``_FACE``, or host ``bool``."""
    leaves = list(arrays)
    if not leaves:
        return True
    if (
        all(
            isinstance(t, jax.Array)
            and int(t.ndim) == 3
            and getattr(getattr(t, "sharding", None), "spec", None) == _FACE
            for t in leaves
        )
        and len({int(t.shape[0]) for t in leaves}) == 1
    ):
        return _sound_program(mesh, len(leaves), False)(*leaves)
    check = _sound_program(mesh, 1, False)
    return all(bool(np.all(np.asarray(check(t)))) for t in leaves)


def all_finite(arrays, mesh) -> bool:
    res = all_finite_dev(arrays, mesh)
    return bool(np.all(np.asarray(res))) if isinstance(res, jax.Array) else bool(res)


@lru_cache(maxsize=2)
def _column_sum_program(mesh):
    return jax.jit(shard_map(_col_sum_local, mesh=mesh, in_specs=_FACE, out_specs=P(),
                             check_vma=False),
                   out_shardings=NamedSharding(mesh, P()))


def column_sums(a, mesh) -> np.ndarray:
    """Real parts of the column sums ``(q, n)`` of faces, on the host of every rank."""
    return np.asarray(_column_sum_program(mesh)(a))


def diagonal(a, mesh) -> np.ndarray:
    """Real diagonals ``(q, n)`` of faces, on the host of every rank."""
    return np.asarray(_diagonal_program(mesh)(a))


@lru_cache(maxsize=8)
def _by_moment_program(mesh, count: int, real: bool):
    def regroup(*parts):
        parts = [jnp.real(x) if real else x + 0j for x in parts]
        return [jnp.stack([x[k] for x in parts]) for k in range(count)]
    return jax.jit(regroup, out_shardings=NamedSharding(mesh, _FACE))


def by_moment(parts, mesh, *, real: bool) -> list:
    """``[(count, n, n) per q]`` to ``count`` stacks ``(q, n, n)``."""
    return _by_moment_program(mesh, int(parts[0].shape[0]), real)(*parts)


@lru_cache(maxsize=4)
def _in_field_program(mesh, real: bool):
    return jax.jit(jnp.real if real else lambda a: a + 0j, out_shardings=NamedSharding(mesh, _FACE))


def in_field(a, mesh, *, real: bool):
    """Faces as f64 (their real part) or as c128."""
    return a if real != jnp.iscomplexobj(a) else _in_field_program(mesh, real)(a)


@lru_cache(maxsize=2)
def _imaginary_program(mesh):
    def local(a):
        if int(a.shape[1]) == 0 or int(a.shape[2]) == 0:
            return jnp.zeros((2, a.shape[0]), dtype=jnp.float64)
        return lax.pmax(jnp.stack([jnp.max(jnp.abs(x), axis=(1, 2)) for x in (a.imag, a)]),
                        ("x", "y"))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False),
                   out_shardings=NamedSharding(mesh, P()))


def real_matrices(a, mesh, tol: float) -> np.ndarray:
    """Which matrices of a stack have imaginary parts below ``tol`` times the largest element."""
    if not jnp.iscomplexobj(a) or int(a.shape[1]) == 0 or int(a.shape[2]) == 0:
        return np.ones(a.shape[0], bool)
    imaginary, largest = np.asarray(_imaginary_program(mesh)(a))
    return imaginary <= tol * largest


@lru_cache(maxsize=2)
def _real_columns_program(mesh):
    def local(b):
        return jnp.concatenate([b.real, b.imag], axis=2)
    return jax.jit(shard_map(local, mesh=mesh, in_specs=_FACE, out_specs=_FACE, check_vma=False),
                   out_shardings=NamedSharding(mesh, _FACE))


def real_columns(b, poles2, mesh, *, tol: float = 1.0e-12):
    """Real vectors with ``sum_p Re(b_p b_p^+)`` of the complex ones, and their ``poles2``.

    Real and imaginary part of a column become two columns with the same pole, unless the
    vectors are real already.
    """
    if int(b.shape[2]) == 0 or real_matrices(b, mesh, tol).all():
        return in_field(b, mesh, real=True), poles2
    p = int(mesh.shape["y"])
    table = np.asarray(poles2).reshape(poles2.shape[0], p, -1)
    twice = np.concatenate([table, table], axis=2).reshape(poles2.shape[0], -1)
    from common.collectives import device_put_process_local
    return (_real_columns_program(mesh)(b),
            device_put_process_local(twice, NamedSharding(mesh, P())))
