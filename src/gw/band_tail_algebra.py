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
    COMMON_NODES, FLOOR, COMMON_POLES, TRIAL_NODES, WIDE_NODES, WIDE_POLES, DenseOps, cap_psd, cho_solve_fwd,
    common_pole_residues, confine_zeroth, consistent_third, dynamic_value_and_vectors,
    local_ops, norm_bound, positive_part, ritz_value_and_vectors, ritz_vectors,
    stationary_moments, _ops_col_scale, _schur_cholesky)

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
_REG_S3 = sum(c * x**3 for x, c in _REGULAR)
_REG_S4 = sum(c * x**4 for x, c in _REGULAR)
#: Quantized SUMMA panel budget floor for ``face_ops.mm`` (ceiling uses canonical ``distrib_la.ANALYTIC_TILE_BYTES``).
_FACE_PANEL_FLOOR = 64 << 20
#: Eigenvalues of V below this fraction of its Rayleigh spectral scale are no potentials.
_COULOMB_FLOOR = 2.0e-9
#: Matrices one q occupies at most in a stage: compiled as one program per device, which sets
#: the width of a group, and on faces.
MATRICES_PER_Q = 80
FACES_PER_Q = 18


# ---------------------------------------------------------------------------
# The operations on mesh faces
# ---------------------------------------------------------------------------

@lru_cache(maxsize=32)
def _lin_program(mesh, count: int, with_one: bool, donate_first: bool = False):
    from distrib_la import face_diagonal_mask

    def local(*args):
        weights = args[:count]
        if with_one:
            one, tiles = args[count], args[count + 1:]
        else:
            one, tiles = None, args[count:]
        out = sum(w[:, None, None] * t for w, t in zip(weights, tiles))
        return out + one[:, None, None] * face_diagonal_mask(out.shape[1], out.shape[2]) if with_one else out
    n_rep = count + (1 if with_one else 0)
    in_specs = (*([P()] * n_rep), *([_FACE] * count))
    fn = shard_map(local, mesh=mesh, in_specs=in_specs, out_specs=_FACE, check_vma=False)
    out_sh = NamedSharding(mesh, _FACE)
    if donate_first:
        from distrib_la import cuda_lhs_jit
        return cuda_lhs_jit(mesh, fn, donate_argnums=(n_rep,), out_shardings=out_sh)
    return jax.jit(fn, out_shardings=out_sh)


def _rayleigh_from_sums(tr, tr2):
    frob = jnp.sqrt(jnp.maximum(tr2, 0.0))
    use_rayleigh = tr > frob
    return jnp.where(use_rayleigh, tr2 / jnp.where(use_rayleigh, tr, 1.0), frob)


def _top(tile):
    """Unitarily- and pad-invariant Rayleigh spectral scale ``Tr(A^2)/Tr(A)`` (capped at ``||A||_F``)."""
    from distrib_la import face_diagonal_mask
    from lxkit import ordered_psum
    if int(tile.shape[1]) == 0 or int(tile.shape[2]) == 0:
        return jnp.zeros(tile.shape[0], dtype=jnp.float64)
    diag = face_diagonal_mask(tile.shape[1], tile.shape[2])
    tr_loc = jnp.sum(jnp.where(diag, tile.real, 0.0), axis=(1, 2))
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
    from distrib_la import face_diagonal_mask

    def local(tile):
        return 1.0 - _top(face_diagonal_mask(tile.shape[1], tile.shape[2]).astype(tile.dtype) - tile)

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
    from distrib_la import face_diagonal_mask

    def local(a, x):
        return a + x * _top(a)[:, None, None] * face_diagonal_mask(a.shape[1], a.shape[2])
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_FACE, P()), out_specs=_FACE,
                             check_vma=False),
                   out_shardings=NamedSharding(mesh, _FACE))


@lru_cache(maxsize=16)
def _sound_program(mesh, count: int, with_like: bool = True):
    """Which matrices of a stack are finite and not too large, the same answer on every rank."""
    from distrib_la import face_diagonal_mask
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
        diag0 = face_diagonal_mask(tiles[0].shape[1], tiles[0].shape[2])
        diag_l = face_diagonal_mask(like.shape[1], like.shape[2])
        t0_tr = jnp.sum(jnp.where(diag0, tiles[0].real, 0.0), axis=(1, 2))
        t0_tr2 = jnp.sum(jnp.real(tiles[0] * jnp.conj(tiles[0])), axis=(1, 2))
        lk_tr = jnp.sum(jnp.where(diag_l, like.real, 0.0), axis=(1, 2))
        lk_tr2 = jnp.sum(jnp.real(like * jnp.conj(like)), axis=(1, 2))
        sums = ordered_psum(jnp.stack([t0_tr, t0_tr2, lk_tr, lk_tr2], axis=0), ("x", "y"))
        return ok_fin * (_rayleigh_from_sums(sums[0], sums[1]) <= x * _rayleigh_from_sums(sums[2], sums[3]))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_FACE, P(), *([_FACE] * count)),
                             out_specs=P(), check_vma=False),
                   out_shardings=NamedSharding(mesh, P()))


@lru_cache(maxsize=4)
def _pick_program(mesh, donate_old: bool = False):
    def local(done, old, new):
        return jnp.where(done[:, None, None], old, new)
    fn = shard_map(local, mesh=mesh, in_specs=(P(), _FACE, _FACE), out_specs=_FACE,
                   check_vma=False)
    out_sh = NamedSharding(mesh, _FACE)
    if donate_old:
        from distrib_la import cuda_lhs_jit
        return cuda_lhs_jit(mesh, fn, donate_argnums=(1,), out_shardings=out_sh)
    return jax.jit(fn, out_shardings=out_sh)


@lru_cache(maxsize=4)
def face_ops(mesh) -> DenseOps:
    """:class:`DenseOps` on faces; no operation replicates a matrix."""
    import distrib_la
    from common.collectives import (
        device_put_process_local, device_put_process_local_cached, warm_mesh_cliques)
    from lxkit import ordered_norm
    rep = NamedSharding(mesh, P())
    face = NamedSharding(mesh, _FACE)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])

    def mm(a, b, *, ta="N", tb="N", c=None, alpha=1.0):
        if not (isinstance(a, jax.core.Tracer) or isinstance(b, jax.core.Tracer)):
            warm_mesh_cliques(mesh)
        a = distrib_la.ensure_sharding(a, face)
        b = distrib_la.ensure_sharding(b, face)
        c = None if c is None else distrib_la.ensure_sharding(c, face)
        m = int(a.shape[2] if ta == "C" else a.shape[1])
        n = int(b.shape[1] if tb == "C" else b.shape[2])
        p_bytes = distrib_la.summa_panel_bytes(
            int(a.dtype.itemsize), int(a.shape[0]), a.shape, b.shape, m, n, px, py,
            floor=_FACE_PANEL_FLOOR, ceil=distrib_la.ANALYTIC_TILE_BYTES,
        )
        return distrib_la.panel_matmul(
            a, b, mesh=mesh, panel_bytes=p_bytes,
            transa=ta, transb=tb, c=c, alpha=alpha, beta=0.0 if c is None else 1.0,
        )

    def lin(*terms, one=0.0, donate_first: bool = False):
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
        can_donate = (
            bool(donate_first)
            and len(tiles) >= 1
            and isinstance(tiles[0], jax.Array)
            and not any(isinstance(t, jax.core.Tracer) for t in tiles)
            and not tiles[0].is_deleted()
            and not any(t is tiles[0] for t in tiles[1:])
            and tiles[0].dtype in (jnp.float64, jnp.complex128)
            and all(t.dtype == tiles[0].dtype for t in tiles[1:])
            and getattr(getattr(tiles[0], "sharding", None), "spec", None) == _FACE
        )
        if isinstance(one, jax.Array):
            return _lin_program(mesh, len(terms), True, can_donate)(*w_vecs, _dev_vec(one), *tiles)
        o_host = _host_vec(one)
        if bool(np.any(o_host != 0.0)):
            return _lin_program(mesh, len(terms), True, can_donate)(
                *w_vecs, device_put_process_local_cached(o_host, rep), *tiles)
        return _lin_program(mesh, len(terms), False, can_donate)(*w_vecs, *tiles)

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
                old_leaves = jax.tree.leaves(kept)
                new_ids = {id(a) for a in leaves}
                old_counts: dict[int, int] = {}
                for a in old_leaves:
                    old_counts[id(a)] = old_counts.get(id(a), 0) + 1
                del old_leaves

                def _pick(new, old):
                    can_donate = (
                        old is not new
                        and id(old) not in new_ids
                        and old_counts.get(id(old), 0) == 1
                        and isinstance(old, jax.Array)
                        and not isinstance(old, jax.core.Tracer)
                        and not isinstance(new, jax.core.Tracer)
                        and not old.is_deleted()
                        and old.shape == new.shape
                        and old.dtype == new.dtype
                        and getattr(getattr(old, "sharding", None), "spec", None) == _FACE
                    )
                    return _pick_program(mesh, can_donate)(mask, old, new)

                out = jax.tree.map(_pick, out, kept)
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
        v_lifted = ops.lift(v, _COULOMB_FLOOR)
        l_fac, h_dag = cho_solve_fwd(ops, v_lifted, v, return_factor=True)
        del v_lifted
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
        del p_proj
        return dict(h=h, h_inv=h_inv, h_sub=h_sub)
    _, l_inv = ops.cholesky(ops.lift(v, _COULOMB_FLOOR))
    h = ops.mm(v, l_inv, tb="C")
    p = ops.herm(ops.mm(l_inv, h))
    p2 = ops.herm(ops.mm(p, p))
    p_proj = ops.herm(ops.mm(p2, ops.lin((-2.0, p), one=3.0)))
    del p, p2
    h_inv = ops.mm(p_proj, l_inv)
    del l_inv
    h_sub = ops.mm(h, p_proj)
    del p_proj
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
                    return_static: bool = False, h_dag=None) -> tuple:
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
    if h_dag is None and ops.adj is not None:
        h_dag = ops.adj(h)
    for kappa in range(4):
        s_k = stored.pop(0)
        hs = ops.mm(s_k, h)
        del s_k
        low = ops.herm(ops.mm(h_dag, hs) if h_dag is not None else ops.mm(h, hs, ta="C"))
        del hs
        removed = low if removed is None else removed
        scale = 1.0 / unit**kappa
        c_k = closure.pop(0)
        bare.append(ops.herm(ops.lin((scale, c_k), (-scale, low))))
        del c_k
        if kappa > 0:
            del low
    h_dag = None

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
        del t0
        response = ops.lin((factor, a0_tot), (-factor, j0))
        del j0
        if ops.hpd_check is not None:
            # NaN-mask rows whose response falls below _LEAST_RESPONSE without explicit inversion.
            resp_shifted = ops.lin((1.0, response), one=-_LEAST_RESPONSE)
            ok_resp = ops.hpd_check(resp_shifted)
            del resp_shifted
            mask = jnp.where(ok_resp, 1.0, jnp.nan)
            response = ops.lin((mask, response))
            return (*m, regular, response, a0_tot)
        resp_shifted = ops.lin((1.0, response), one=-_LEAST_RESPONSE)
        guard = ops.inv(resp_shifted)
        del resp_shifted
        return (*m, regular, response, a0_tot, guard)
    out = ops.first_sound(safe, _REGULAR_CHOICES)
    bare.clear()
    removed = None
    if return_static:
        return list(out[:4]), out[4], None if factor is None else out[5], None if factor is None else out[6]
    return list(out[:4]), out[4], None if factor is None else out[5]


def tail_kernels(ops: DenseOps, moments, regular, k0, factor: float, *,
                 static_total=None, values=None) -> tuple:
    """``C = [1 + K_t(0)]^-1`` and ``K_t(i nu_s) - K_t(0)`` from :func:`omitted_moments`.

    ``moments[kappa]`` is ``M_kappa / edge**kappa`` between orthonormal fields and
    ``K_t(z) = factor int dmu x / (x^2 - z^2)``, ``factor = 2 g_s / edge``; ``k0`` its static
    value.  Enforces matrix passivity and imaginary-axis monotonicity
    ``0 <= K_t(i nu_2) <= K_t(i nu_1) <= K_t(0)`` so ``0 < C <= I`` and ``dK <= 0``.  ``values``: ``K_t / factor`` at
    the nodes (:func:`response_mean`), taken in place of the four-moment ones.
    """
    if values is not None:
        k0, *k_raw = (ops.lin((factor, x)) for x in values)
    else:
        if static_total is None:
            a0_tot, t0 = ritz_value_and_vectors(ops, moments, 0.0)
            j0 = _regular_functional(ops, regular, t0)
            del t0
        else:
            a0_tot = static_total
            j0 = ops.lin((1.0, a0_tot), (-1.0 / factor, k0))
        delta0 = ops.lin((_REG_INV_SUM, regular), (-1.0, j0))
        del j0
        k_raw = []
        for nu in COMMON_NODES[1:]:
            a_nu, t_nu = dynamic_value_and_vectors(ops, moments, a0_tot, nu)
            j_nu = _regular_functional(ops, regular, t_nu, nu=nu, delta0=delta0)
            del t_nu
            k_raw.append(ops.lin((factor, a_nu), (-factor, j_nu)))
            del a_nu, j_nu
        if isinstance(moments, list):
            moments.clear()
        del a0_tot, delta0, regular
    k_0 = positive_part(ops, k0)
    del k0
    change, below = [], k_0
    while k_raw:
        below = cap_psd(ops, below, k_raw.pop(0))
        change.append(ops.lin((1.0, below), (-1.0, k_0)))
    del below
    k0_plus_1 = ops.lin((1.0, k_0), one=1.0)
    del k_0
    weak = ops.herm(ops.inv(k0_plus_1))
    del k0_plus_1
    return weak, change


def trial_stage(ops: DenseOps, closure1, stored1, h_sub, *, edge: float, first: float,
                return_trials: bool = True, fourth: tuple | None = None) -> dict:
    """Confined external-state moment window ``M_0..M_3``, optional trial pairs, and trial check.

    Consumes ``closure1`` and ``stored1`` when supplied as lists.  When ``return_trials=False``,
    evaluates only the check trial at ``TRIAL_NODES[1]`` (``COMMON_POLES[0]``) and returns the
    4 Hermitian ``window`` matrices so callers can park 4 matrices instead of 8 and synthesize
    ``trials`` inside :func:`pole_stage`.  Note: ``check[1]`` aliases ``window[0]``.  ``fourth``: ``M_4`` of
    the closure and of the stored bands; then ``window`` has five.
    """
    c1 = closure1 if isinstance(closure1, list) else list(closure1)
    s1 = stored1 if isinstance(stored1, list) else list(stored1)
    window, regular1, _ = omitted_moments(ops, c1, s1, h_sub, first * edge)
    last = None
    if fourth is not None:
        last = ops.lin((first**4, fourth_moment(ops, window, regular1, h_sub, *fourth, first * edge)))
    del regular1
    for kappa in range(1, 4):
        window[kappa] = ops.lin((first**kappa, window[kappa]))
    if return_trials:
        trials = [ritz_vectors(ops, window, g) for g in TRIAL_NODES]
        # Index 1 corresponds to COMMON_POLES[0] (matching _check_trial(..., first + COMMON_POLES[0])).
        t0, t1 = trials[1]
    else:
        trials = []
        t0, t1 = ritz_vectors(ops, window, TRIAL_NODES[1])
    # The columns of the first add up to the diagonal of M_0 T_0 + M_1 T_1.
    cma = ops.conj_mul_add
    prod = (jnp.conj(window[0]) * t0 + jnp.conj(window[1]) * t1
            if cma is None else cma(window[0], t0, window[1], t1))
    if not return_trials:
        del t0, t1
    return dict(window=window + ([] if last is None else [last]), trials=trials, check=[prod, window[0]])


def static_stage(ops: DenseOps, operands, *, n_sets: int = 1, g_s: float, edge: float,
                 first: float, return_trials: bool = True) -> dict:
    """``operands`` = closure moments, stored moments (set by set), ``h_sub`` (and optional ``v``).

    The second set, if there is one, is the average external state; its lowest excitation is
    ``first`` times the edge.  Behind ``v`` the fifth moments may follow, of the closure and of the stored
    bands, set by set: then both ends of the calculation use two bounds, and ``change`` has the three
    matrices of :data:`WIDE_NODES`.  When ``v`` is supplied as a trailing operand, computes
    ``V~ = V - h_sub (I - C) h_sub^+`` (guaranteed PSD for ``0 <= C <= I`` and exact ``V``
    when ``K_t = 0``).  Always includes ``window`` (4 Hermitian matrices when ``n_sets == 2``);
    set ``return_trials=False`` to skip materializing the 8 trial matrices until :func:`pole_stage`.
    """
    more = list(operands[8 * n_sets + 2:])
    fourth = None if not more else [tuple(more[i::n_sets]) for i in range(n_sets)]
    has_v = len(operands) >= 8 * n_sets + 2
    h_sub = operands[8 * n_sets]
    v = operands[8 * n_sets + 1] if has_v else None
    factor = 2.0 * g_s / edge
    closure, stored = ([operands[4 * (n + i):4 * (n + i + 1)] for i in range(n_sets)]
                       for n in (0, n_sets))
    operands.clear()                                                # each is used once
    moments, regular, k0, a0_tot = omitted_moments(
        ops, closure[0], stored[0], h_sub, edge, factor=factor, return_static=True)
    values = None if fourth is None else response_mean(
        ops, [*moments, fourth_moment(ops, moments, regular, h_sub, *fourth[0], edge)], regular)
    weak, change = tail_kernels(ops, moments, regular, k0, factor, static_total=a0_tot, values=values)
    del moments, regular, k0, a0_tot
    if has_v:
        one_minus_w = ops.lin((-1.0, weak), one=1.0)
        hw = ops.mm(h_sub, one_minus_w)
        del one_minus_w
        v_screen = ops.herm(ops.mm(hw, h_sub, tb="C", alpha=-1.0, c=ops.lin((1.0, v))))
        del hw, v
    else:
        hw = ops.mm(h_sub, weak)
        v_screen = ops.herm(ops.mm(hw, h_sub, tb="C"))
        del hw
    out = dict(weak=weak, change=change, v_screen=v_screen, window=[], trials=[], check=[])
    if n_sets == 2:
        tr = trial_stage(ops, closure[1], stored[1], h_sub,
                         edge=edge, first=first, return_trials=return_trials,
                         fourth=None if fourth is None else fourth[1])
        out["window"] = tr["window"]
        out["trials"] = tr["trials"]
        out["check"] = tr["check"]
    return out


# ---------------------------------------------------------------------------
# The upper bound from a fifth moment
# ---------------------------------------------------------------------------

#: Lower end of the support over the lowest omitted energy: a little below, where part of the
#: regular measure sits.  The second value is for averages that no measure above the first has.
_LOWEST = ((0.98,), (0.5,))
#: Lifts of ``M_0`` (of its top) tried in turn where the least fourth moment needs ``[M_0 M_1; M_1 M_2]`` positive:
#: fields in a vacuum hardly couple, and what is left of them violates that by the error of the subtraction.
_LIFTS = ((0.0,), (1.0e-5,), (1.0e-3,), (1.0e-1,))
#: Lower end and lift of ``M_0`` tried in turn for the response.  Its lower bound at a large shift needs the same matrix.
_RESPONSE_TRIES = ((0.98, 0.0), (0.98, 1.0e-5), (0.98, 1.0e-3), (0.5, 0.0), (0.5, 1.0e-3))


def moments_above(ops: DenseOps, m, a) -> list:
    """Four moments ``M_(l+1) - a M_l`` of ``(x - a) dM`` from the five of ``dM``, made those of a positive measure.

    ``M_4`` is raised to the bound that ``M_0 .. M_3`` set, the fourth moment of their two-point quadrature.
    What the fitted products of the stored bands leave behind sits at low energies and spoils the low
    moments, so these are raised to the bound ``M'_(l+1) M'_(l+2)^-1 M'_(l+1)`` that the high ones set.
    """
    least = ops.first_sound(lambda x: (_schur_cholesky(
        ops, ops.lift(m[0], x[0]), m[1], m[2], m[2], m[3], need_value=True, need_vectors=False)[0],), _LIFTS)[0]
    last = ops.lin((1.0, least), (1.0, positive_part(ops, ops.lin((1.0, m[4]), (-1.0, least)))))
    m = [*m[:4], ops.herm(last)]
    del least, last
    out = [ops.lin((1.0, m[l + 1]), (-a, m[l])) for l in range(4)]
    for l in (1, 0):
        y = cho_solve_fwd(ops, ops.lift(out[l + 2], FLOOR), out[l + 1], return_factor=False)
        bound = ops.herm(ops.mm(y, y, ta="C"))
        out[l] = ops.lin((1.0, bound), (1.0, positive_part(ops, ops.lin((1.0, out[l]), (-1.0, bound)))))
    return out


#: Upper end of the support, number of real shifts and place of the last one in :func:`_axis_table`.
_SPAN, _N_SHIFT, _NEAREST = 100.0, 6, 0.25


def _axis_table(a: float) -> tuple:
    """Shifts ``z_i >= 0``, ``g_si`` and ``p_sl`` with ``Re f(i nu_s) = sum_i g_si f(z_i) + sum_l p_sl M_l``.

    ``f(z) = int dmu / (x + z)`` with ``mu`` on ``[a, b]`` and its moments ``M_0 .. M_3``.  With
    ``r = (sqrt(z + a) - sqrt(z + b)) / (sqrt(z + a) + sqrt(z + b))``, ``eta = ((z + a)(z + b))^-1/2`` and
    ``y = (2 x - a - b) / (b - a)``

        1 / (x + z) = eta [1 + 2 sum_k r^k T_k(y)] .

    The moments give the terms up to ``r^3``; the rest, ``eta r^4`` times a power series in r, is
    interpolated between the shifts.
    """
    from numpy.polynomial import chebyshev, polynomial
    b = _SPAN

    def disk(z):
        u, w = np.sqrt(z + a + 0j), np.sqrt(z + b + 0j)
        return (u - w) / (u + w), 1.0 / (u * w)
    line = np.array([-(a + b), 2.0]) / (b - a)
    power = [np.array([1.0]), line, polynomial.polymul(line, line)]
    power.append(polynomial.polymul(power[2], line))
    cheb = np.stack([np.pad(sum(c * np.pad(power[i], (0, 3 - i)) for i, c in enumerate(
        chebyshev.cheb2poly(np.eye(4)[k])[: k + 1])), (0, 0)) for k in range(4)])

    def head(z):
        r, eta = disk(z)
        return eta * (np.array([1.0, 2.0 * r, 2.0 * r**2, 2.0 * r**3]) @ cheb)
    top = np.arctanh(-disk(0.0)[0].real)
    at = _NEAREST + (1.0 - _NEAREST) * 0.5 * (1.0 + np.cos(np.pi * np.arange(_N_SHIFT) / (_N_SHIFT - 1)))
    r = -np.tanh(top * at)
    z = 0.5 * ((b - a) * (-0.5 * (r + 1.0 / r)) - (a + b))
    z[0] = 0.0
    table, rest = [], []
    for nu in WIDE_NODES:
        x, eta = disk(1j * float(nu))
        row = []
        for i, y in enumerate(r):
            others = np.delete(r, i)
            fit = np.prod(1.0 - r * y) / np.prod(1.0 - r * x) * np.prod((x - others) / (y - others))
            row.append(float((eta * (x / y) ** 4 * fit / disk(z[i])[1]).real))
        table.append(row)
        rest.append([float(c) for c in head(1j * float(nu)).real - sum(w * head(s).real for w, s in zip(row, z))])
    return tuple(float(y) for y in z), table, rest


def _regular_at(ops: DenseOps, regular, trial, parts, z):
    """The stationary functional of the measure ``sum_x c_x R`` at the trial ``T_0 + x T_1`` and a real shift."""
    out = None
    for x, c in parts:
        t = ops.lin((1.0, trial[0]), (x, trial[1]))
        rt = ops.mm(regular, t)
        out = ops.mm(t, rt, ta="C", alpha=-c * (x + z), c=ops.lin((2.0 * c, rt)) if out is None else ops.lin(
            (1.0, out), (2.0 * c, rt)))
    return ops.herm(out)


def response_mean(ops: DenseOps, m, regular) -> list:
    """Mean of the two bounds of ``int dmu x / (x^2 + nu^2)`` at :data:`WIDE_NODES`, omitted bands only.

    ``m``: ``M_0 .. M_4`` with the regular part in them, energies over the lowest one.  Lower bound: the
    two-point quadrature; upper bound: as in :func:`upper_moments`.  Both are formed at real shifts, first
    order in the regular part, and the mean is carried to the imaginary axis (:func:`_axis_table`).
    """
    shifts, table, rest = _axis_table(_LOWEST[0][0])

    given = m

    def mean(choice):
        a, m = choice[0], [ops.lift(given[0], choice[1]), *given[1:]]
        shifted, parts = moments_above(ops, m, a), [(x, c * (x - a)) for x, c in _REGULAR]
        # The omitted bands alone: the moments without the regular part.
        out = [ops.lin(*((c, y) for c, y in zip(row, m)),
                       (-sum(share * c * x**p for p, c in enumerate(row) for x, share in _REGULAR), regular))
               for row in rest]
        for i, z in enumerate(shifts):
            low, t = ritz_value_and_vectors(ops, m[:4], z)
            low = ops.lin((1.0, low), (-1.0, _regular_at(ops, regular, t, _REGULAR, z)))
            high, t = ritz_value_and_vectors(ops, shifted, z)
            high = ops.lin((1.0, high), (-1.0, _regular_at(ops, regular, t, parts, z)))
            w = 0.5 / (a + z)
            half = ops.lin((w, m[0]), (-w * _REG_S0, regular), (-w, high), (0.5, low))
            out = [ops.lin((1.0, x), (row[i], half)) for x, row in zip(out, table)]
            del low, high, t, half
        return tuple(ops.herm(x) for x in out)
    return list(ops.first_sound(mean, _RESPONSE_TRIES))


def fourth_moment(ops: DenseOps, moments, regular, h_sub, closure4, stored4, unit: float):
    """``M_4`` beside ``M_0 .. M_3`` of :func:`omitted_moments`, energies over ``unit``.

    Where that kept only the regular part, so does this."""
    low = ops.herm(ops.mm(h_sub, ops.mm(stored4, h_sub), ta="C"))
    left = norm_bound(ops, ops.lin((1.0, moments[3]), (-_REG_S3, regular)))
    kept = jnp.where(left > 1.0e-9 * norm_bound(ops, moments[3]), unit**-4, 0.0)
    return ops.herm(ops.lin((kept, closure4), (-kept, low), (_REG_S4, regular)))


def upper_moments(ops: DenseOps, window, v, energies, residues, *, first) -> list:
    """Five matrices ``S_l`` of an upper bound, from the moments ``M_0 .. M_4`` of a representative measure.

    :func:`stationary_moments` is a lower bound of ``int Tr[dnu(x) B(x)]`` for every measure ``dnu``.  With
    the lower end ``a`` of the support

        1 / (x + w) = 1 / (a + w) - (x - a) / ((a + w)(x + w)),

    and the lower bound for the positive measure ``(x - a) dnu``, whose moments are ``M_(l+1) - a M_l``,
    gives an upper one.  The two errors nearly cancel, for the average and for single states.
    """
    live = energies > 0.0
    w = jnp.where(live, energies, 1.0)

    def bound(choice):
        a = choice[0] * first
        shifted = moments_above(ops, window, a)
        pairs = [ritz_vectors(ops, shifted, g) for g in (0.0, *WIDE_POLES)]
        del shifted
        vectors = _ops_col_scale(ops, v, jnp.where(live, 1.0 / jnp.sqrt(a + w), 0.0))
        parts = [ops.lin((1.0 / (a + g), d)) for g, d in zip(WIDE_POLES, residues)]
        s = stationary_moments(ops, pairs, (0.0, *WIDE_POLES), vectors=vectors, energies=energies, residues=parts,
                               residue_nodes=WIDE_POLES)
        del pairs
        static = ops.herm(ops.mm(_ops_col_scale(ops, vectors, jnp.where(live, 0.5 / w, 0.0)), vectors, tb="C"))
        static = ops.lin((1.0, static), *((0.5 * g, d) for g, d in zip(WIDE_POLES, parts)))
        return (ops.lin((1.0, static), (a, s[0])), *(ops.lin((-1.0, s[l - 1]), (a, s[l])) for l in (1, 2, 3)),
                ops.lin((-1.0, s[3])))
    return list(ops.first_sound(bound, _LOWEST))


# ---------------------------------------------------------------------------
# After the W model
# ---------------------------------------------------------------------------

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
    parent_scale = norm_bound(ops, samples[0])
    for change, s_a in zip(kernel_change, stored):
        w_a = ops.herm(ops.lin((1.0, weak), (-1.0, s_a)))
        d = ops.lin((-1.0, change))
        alpha = norm_bound(ops, d)
        live = alpha > 1.0e-30
        delta = jnp.where(live, jnp.maximum(1.0e-11 * alpha, 1.0e-11 * parent_scale), 1.0)
        if ops.cho_solve_fwd is not None or (ops.cho_factor is not None and ops.tri_solve is not None):
            d_shifted = ops.lin((1.0, d), one=delta)
            r_dag = cho_solve_fwd(ops, d_shifted, d, return_factor=False)
            del d_shifted, d
            b_mat_dag = ops.mm(r_dag, w_a)
            del w_a
            inner = ops.herm(ops.mm(b_mat_dag, r_dag, tb="C", alpha=-1.0))
            del r_dag
            inner_p1 = ops.lin((1.0, inner), one=1.0)
            del inner
            z = cho_solve_fwd(ops, inner_p1, b_mat_dag, return_factor=False)
            del inner_p1, b_mat_dag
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
            bi = ops.mm(b_mat, inv_m)
            del inv_m
            dw = ops.herm(ops.mm(bi, b_mat, tb="C"))
            del b_mat, bi
        dw = ops.lin((jnp.where(live, 1.0, 0.0), dw))
        samples.append(ops.lin((-1.0, weak), (-1.0, dw), one=1.0))
        del dw
    return samples


def pole_stage(ops: DenseOps, operands, poles2, *, edge: float, first: float | None = None,
               reach: tuple | None = None) -> dict:
    """``operands`` = ``h_sub, h_inv, weak, change (2), b`` and optional ``window`` (4) or ``trials`` (8, 6).

    With ``first``, the lowest energy of the omitted electrons over the edge, ``change`` has 3 matrices, the
    window 5, and the electrons get the mean of the lower and the upper bound (:func:`upper_moments`);
    ``residues`` then belong to :data:`WIDE_POLES`, and ``pull`` and ``low`` have five matrices.  With ``reach`` the
    interactions of :mod:`gw.band_tail_exact` follow, ``dressed`` and ``between``.

    ``b`` ``(q, n, m)`` with ``poles2`` ``(q, m)`` (Ry^2) is the W model.  ``residues[k]`` belongs
    to ``W ~ 2 B g / (z^2 - g^2)``, ``pull[l]`` to the closure moments between orthonormal
    fields and ``low[l]`` to the stored bands between centroids.  When 4 trailing ``window``
    matrices are supplied, synthesizes ``[ritz_vectors(ops, window, g) for g in TRIAL_NODES]``
    on demand after releasing ``weak, change, stored`` to cut parked and peak face count.
    """
    poles, nodes = (COMMON_POLES, COMMON_NODES) if first is None else (WIDE_POLES, WIDE_NODES)
    trial_nodes = (0.0, *poles)
    h = operands[0]
    h_inv = operands[1]
    weak = operands[2]
    change = list(operands[3:2 + len(nodes)])
    b = operands[2 + len(nodes)]
    tail_ops = list(operands[3 + len(nodes):])
    if isinstance(operands, list):
        operands.clear()
    v = ops.mm(h_inv, b)
    del h_inv, b
    scale_col = ops.col_scale if ops.col_scale is not None else (lambda a, vec: a * vec[:, None, :])
    stored = []
    for nu in nodes[1:]:
        v_sc = scale_col(v, 1.0 / (poles2 + (nu * edge) ** 2))
        stored.append(ops.mm(v_sc, v, tb="C"))
        del v_sc
    samples = common_pole_samples(ops, weak, change, stored)
    del weak, change, stored
    parts = common_pole_residues(ops, samples, poles=poles, nodes=nodes)
    del samples

    def between_centroids(d, scale):
        hd = ops.mm(h, d)
        res = ops.herm(ops.mm(hd, h, tb="C"))
        del hd
        return res if isinstance(scale, float) and scale == 1.0 else ops.lin((scale, res))

    pull, low = [], []
    window = list(tail_ops) if first is not None and len(tail_ops) == 5 else None
    tail_ops = tail_ops[:4] if window is not None else tail_ops
    if tail_ops:
        if len(tail_ops) == 4:
            pairs = [ritz_vectors(ops, tail_ops, g) for g in trial_nodes]
            tail_ops.clear()
        elif len(tail_ops) in (6, 8):
            pairs = list(zip(tail_ops[0::2], tail_ops[1::2]))
            tail_ops.clear()
            trial_nodes = trial_nodes if len(pairs) == len(trial_nodes) else poles
        else:
            raise ValueError(
                f"pole_stage: expected 0, 4 (window), 6, or 8 (trials) trailing operands, "
                f"got {len(tail_ops)}")
        v_scaled = ops.lin((1.0 / edge, v))
        del v
        s = stationary_moments(
            ops, pairs, trial_nodes, vectors=v_scaled,
            energies=jnp.sqrt(jnp.maximum(poles2, 0.0)) / edge,
            residues=parts, residue_nodes=poles)
        if window is not None:
            upper = upper_moments(ops, window, v_scaled, jnp.sqrt(jnp.maximum(poles2, 0.0)) / edge, parts, first=first)
            s = [ops.lin((0.5, x), (0.5, y)) for x, y in zip(s, upper)] + [ops.lin((0.5, upper[4]))]
            del upper, window
        del pairs
        kept = (v_scaled, list(parts)) if reach is not None else None
        del v_scaled
    else:
        del v
        s = []

    residues = []
    for idx, g in enumerate(poles):
        d = parts[idx]
        parts[idx] = None
        residues.append(between_centroids(d, 0.5 * g * edge))
        del d
    del parts
    if s:
        for power in range(len(s)):
            x = s[power]
            s[power] = None
            pull.append(x if power == 0 else ops.lin((edge**-power, x)))
        del s
        low = [between_centroids(x, 1.0) for x in pull]
    out = dict(residues=residues, pull=pull, low=low)
    if reach is not None:
        from .band_tail_exact import interactions
        out["dressed"], out["between"] = interactions(
            ops, h, kept[0], jnp.sqrt(jnp.maximum(poles2, 0.0)) / edge, kept[1], poles, pull,
            edge=edge, filled=reach[0], empty=reach[1])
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
