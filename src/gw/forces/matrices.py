"""The matrices of one q: response, screening, and what their derivatives multiply.

With ``K(i nu)`` the response between Coulomb-orthonormal fields (positive) and ``S = 1 - (1 + K)^-1``,

    E_c = (1/N_q) sum_q int dnu/2pi {ln det[1 + K] - Tr K},      dE_c = -(1/N_q) sum_q int dnu/2pi Tr[S dK],
    J_c = (1/N_q) sum_q sum_s Tr[S_s L_s],                       dJ_c = Tr[(1+K)^-1 L (1+K)^-1 dK] + Tr[S dL],

``L`` being the internal Green's function contracted with the weights of the carriers.  ``K`` and ``L`` are
sums over the stored bands plus the tail of the omitted ones.  The attraction of electron and hole is
``-Tr[(1+K)^-1 L]`` at ``nu = 0``, with their pair distribution for ``L``: the same derivative in ``K``.

**Tail.**  Its value is a functional of four moments ``m_k = int x^k dmu(x)`` (energies over the edge),
stationary in the trial vectors ``t``,

    F[m; t] = int dmu x / (x^2 + nu^2)  =  t^+ (2 g - B t),   g = (m0, m1),   B = x + nu^2 / x  in {1, x},

:func:`functional`.  ``B`` needs ``int dmu / x``: the same functional at ``nu = 0``.  At fixed ``t`` both are
linear in the moments, so the derivative is four matrices, :func:`pull`.  For carriers the trial vectors are
those of the occupied states and the carriers together: for each of the two the energy misses a term of second
order in the difference and the slope one of first order.  RPA has its own ones.

One stage handles one frequency.  All of them run on whole matrices or on faces
(:func:`gw.band_tail_algebra.run_stage`), whose energies are arguments, so each is compiled once.
"""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from solvers import moment_tail as _mt
from solvers.moment_tail import (
    DenseOps, _free_device, cho_solve_fwd, dynamic_value_and_vectors, functional, pull, pull_low_rank,
    pull_trial, residual, ritz_vectors, schur_cholesky_factor, schur_cholesky_solve)

from ..band_tail_algebra import _REGULAR, omitted_moments
from .head import cell_slope
from .planewaves import FACE, REP

_PACK_MM_DUAL_MIN_MATRICES = getattr(_mt, "_PACK_MM_DUAL_MIN_MATRICES", 14.0)
_can_pack_mm = getattr(_mt, "_can_pack_mm", lambda *_a, **_kw: False)
_free_if_distinct = getattr(_mt, "_free_if_distinct", lambda out, *arrs: _free_device(*(a for a in arrs if a is not out)))
pull_dual = getattr(_mt, "pull_dual", None)
_HAS_MT_PACK = pull_dual is not None
_REGULAR_SPREAD = tuple(sum(c * x**k for x, c in _REGULAR) for k in range(4))

_ROW_X = P(None, "x", None)

#: Whether the slope also follows the trial vectors of the omitted bands and the regular part they are made with (RF 11a),
#: one more solve per frequency.  ``consistent_third`` and ``confine_zeroth`` are held fixed either way.  Against exact forces
#: the two are equally good (docs/theory/rpa-forces.md, accuracy), so the trial vectors are held fixed as well.
FOLLOW_TRIAL = False


@lru_cache(maxsize=4)
def _trace_face_program(mesh):
    """Per-q real trace ``Tr(A)`` on ``FACE`` -> replicated ``(b,)`` float64."""
    from distrib_la import face_diagonal_mask
    from lxkit import ordered_psum

    def _trace_face_local(tile):
        if int(tile.shape[1]) == 0 or int(tile.shape[2]) == 0:
            return jnp.zeros(tile.shape[0], dtype=jnp.float64)
        diag = face_diagonal_mask(tile.shape[1], tile.shape[2])
        tr_loc = jnp.sum(jnp.where(diag, tile.real, 0.0), axis=(1, 2))
        return ordered_psum(tr_loc, ("x", "y"))

    return jax.jit(
        shard_map(_trace_face_local, mesh=mesh, in_specs=FACE, out_specs=REP, check_vma=False),
        out_shardings=NamedSharding(mesh, REP),
    )


def _trace_vec(a):
    """Per-q real trace ``Tr(a)`` on ``FACE`` or local/traced ``(b, n, n)`` stacks."""
    sh = None if isinstance(a, jax.core.Tracer) else getattr(a, "sharding", None)
    if isinstance(sh, NamedSharding) and sh.spec == FACE:
        return _trace_face_program(sh.mesh)(a)
    if int(a.shape[-1]) == 0 or int(a.shape[-2]) == 0:
        return jnp.zeros(a.shape[0], dtype=jnp.float64)
    return jnp.sum(jnp.real(jnp.diagonal(a, axis1=-2, axis2=-1)), axis=-1)


def _framed(ops: DenseOps, h, x, *, h_dag=None):
    """A matrix between interpolation points as one between fields."""
    left = ops.mm(h_dag, x) if h_dag is not None else ops.mm(h, x, ta="C")
    prod = ops.mm(left, h)
    _free_device(left)
    out = ops.herm(prod)
    _free_if_distinct(out, prod)
    return out


@lru_cache(maxsize=8)
def _cell_head_factors_program(mesh, logarithm: bool):
    """Evaluate Gamma-cell ``(head_k_bar, s_3, slope)`` on ``FACE`` in ``O(3 N_mu^2 / P)`` (rank-3 Hermitian)."""
    from lxkit import ordered_psum, to_transpose_partner
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    square = px == py

    def _cell_head_factors_local(fold, screened, direct, nodes, dyads, share):
        q, f_m_loc, f_n_loc = fold.shape
        m_loc, s_c_loc = int(screened.shape[1]), int(screened.shape[2])
        n_col_loc = (m_loc * px) // py
        j3 = jnp.arange(3, dtype=jnp.int32)
        f_r_idx = lax.axis_index("x") * f_m_loc + jnp.arange(f_m_loc, dtype=jnp.int32)
        f_c_idx = lax.axis_index("y") * f_n_loc + jnp.arange(f_n_loc, dtype=jnp.int32)
        # Gather only the (q, 3, 3) leading block (72 B) and symmetrize locally (zero ops.herm collective).
        f_masked = jnp.where((f_r_idx < 3)[None, :, None] & (f_c_idx < 3)[None, None, :], fold.real, 0.0)
        r_sel = (f_r_idx[:, None] == j3[None, :]).astype(fold.real.dtype)
        c_sel = (f_c_idx[:, None] == j3[None, :]).astype(fold.real.dtype)
        f33 = ordered_psum(jnp.matmul(jnp.matmul(r_sel.T, f_masked), c_sel), ("x", "y"))
        fold_33 = 0.5 * (f33 + jnp.swapaxes(f33, 1, 2))
        a = direct.reshape(q, 3, 3) - fold_33
        slope_raw = cell_slope(a, nodes, dyads.reshape(q, -1, 3, 3), logarithm, jnp)[1]
        slope = 0.5 * (slope_raw + jnp.swapaxes(slope_raw, 1, 2))
        # Gather only the 3 leading columns of screened along "y" -> s_3 of shape (q, m_loc, 3) on P(None, 'x', None).
        s_c_idx = lax.axis_index("y") * s_c_loc + jnp.arange(s_c_loc, dtype=jnp.int32)
        s_masked = jnp.where((s_c_idx < 3)[None, None, :], screened, jnp.zeros((), dtype=screened.dtype))
        s_sel = (s_c_idx[:, None] == j3[None, :]).astype(screened.dtype)
        s_3 = ordered_psum(jnp.matmul(s_masked, s_sel), "y")
        # Real symmetric slope => rank-3 head_k_bar = (s_3 @ (share * slope)) @ s_3^H is exact Hermitian.
        if square:
            s_3_col = to_transpose_partner(s_3, px)
        else:
            s_3_full = jnp.moveaxis(lax.all_gather(jnp.moveaxis(s_3, 1, 0), "x", axis=0, tiled=True), 0, 1)
            s_3_col = lax.dynamic_slice_in_dim(s_3_full, lax.axis_index("y") * n_col_loc, n_col_loc, axis=1)
        y_3 = jnp.matmul(s_3, (share * slope).astype(screened.dtype))
        head_k_bar = jnp.matmul(y_3, jnp.conj(jnp.swapaxes(s_3_col, 1, 2)))
        return head_k_bar, s_3, slope

    return jax.jit(
        shard_map(
            _cell_head_factors_local, mesh=mesh,
            in_specs=(FACE, FACE, REP, REP, REP, REP),
            out_specs=(FACE, _ROW_X, REP),
            check_vma=False,
        ),
        out_shardings=(NamedSharding(mesh, FACE), NamedSharding(mesh, _ROW_X), NamedSharding(mesh, REP)),
    )


def _cell_head_factors(fold, screened, direct, nodes, dyads, share, *, logarithm: bool):
    """Compute Gamma-cell ``(head_k_bar, s_3, slope)`` in ``O(3 N_mu^2)`` on ``FACE`` or local arrays."""
    sh = None if isinstance(screened, jax.core.Tracer) else getattr(screened, "sharding", None)
    if isinstance(sh, NamedSharding) and sh.spec == FACE:
        from lxkit import device_put_process_local, device_put_process_local_cached
        rep = NamedSharding(sh.mesh, REP)
        if isinstance(share, jax.Array):
            s_sh = getattr(share, "sharding", None)
            share_dev = share if isinstance(s_sh, NamedSharding) and s_sh.mesh == sh.mesh else device_put_process_local(share, rep)
            if share_dev.dtype != jnp.float64:
                share_dev = share_dev.astype(jnp.float64)
        else:
            share_dev = device_put_process_local_cached(np.asarray(share, dtype=np.float64), rep)
        return _cell_head_factors_program(sh.mesh, bool(logarithm))(fold, screened, direct, nodes, dyads, share_dev)
    q = direct.shape[0]
    f33 = fold.real[:, :3, :3]
    a = direct.reshape(q, 3, 3) - 0.5 * (f33 + jnp.swapaxes(f33, 1, 2))
    slope_raw = cell_slope(a, nodes, dyads.reshape(q, -1, 3, 3), logarithm, jnp)[1]
    slope = 0.5 * (slope_raw + jnp.swapaxes(slope_raw, 1, 2))
    s_3 = screened[:, :, :3]
    y_3 = jnp.matmul(s_3, (share * slope).astype(screened.dtype))
    head_k_bar = jnp.matmul(y_3, jnp.conj(jnp.swapaxes(s_3, 1, 2)))
    return head_k_bar, s_3, slope


def _cell_head_cotangent(ops: DenseOps, h, h_dag, s, wings, cell, *, share, logarithm: bool):
    """``(head_k_bar, fold, potential, s_3, slope)`` for the Gamma cell in ``O(3 N_mu^2)``."""
    direct, nodes, dyads = cell
    w = ops.mm(h_dag, wings) if h_dag is not None else ops.mm(h, wings, ta="C")
    sw = ops.mm(s, w)
    screened = ops.lin((1.0, w), (-1.0, sw))
    _free_device(sw)
    fold = ops.mm(w, screened, ta="C")
    _free_device(w)
    head_k_bar, s_3, slope = _cell_head_factors(
        fold, screened, direct, nodes, dyads, share, logarithm=logarithm)
    potential = ops.mm(h, screened)
    _free_device(screened)
    return head_k_bar, fold, potential, s_3, slope


def tail_stage(ops: DenseOps, operands, *, edge, factor, with_h_dag: bool = False) -> dict:
    """What the omitted bands of one q need at every frequency.

    ``operands``: closure and stored moments (4 + 4) of the occupied states, ``h`` (and ``h^H`` if
    ``with_h_dag``); emptied.  ``trial``: moments fit to be inverted and their static value; ``t``:
    the vectors at ``nu = 0`` (reused directly from :func:`omitted_moments`); ``occupied``: the bare
    moments and their static value (identically zeroed where ``kept == 0``, immune to GPU FMA
    residual); ``kept``: ``(n_q,)`` float64 mask; ``choice``: ``(kept, weight, isotropic)`` per q.
    """
    closure, stored = operands[:4], operands[4:8]
    h, h_dag = (operands[8], operands[9]) if with_h_dag else (operands[8], None)
    operands.clear()                                                # each is used once
    choice = None
    try:
        trial, regular, _, static, choice, t = omitted_moments(
            ops, closure, stored, h, edge, factor=factor, return_static=True, h_dag=h_dag,
            return_choice=True, return_t0=True)
        kept, has_kept = choice[0], True
    except TypeError:
        try:
            trial, regular, _, static, kept = omitted_moments(
                ops, closure, stored, h, edge, factor=factor, return_static=True, h_dag=h_dag, return_kept=True)
            has_kept = True
        except TypeError:
            trial, regular, _, static = omitted_moments(
                ops, closure, stored, h, edge, factor=factor, return_static=True, h_dag=h_dag)
            kept, has_kept = np.ones(int(trial[0].shape[0]), dtype=np.float64), False
        t = ritz_vectors(ops, trial, 0.0, assume_hermitian=True) if _HAS_MT_PACK else ritz_vectors(ops, trial, 0.0)
    kept_w = kept if isinstance(kept, jax.core.Tracer) else np.asarray(kept, dtype=np.float64)
    # Mask both weights by kept so dropped q-points compute 0*a + 0*r == 0 identically (zero FMA residual).
    m = [ops.lin((kept_w, a), (-_REGULAR_SPREAD[k] * kept_w, regular))
         for k, a in enumerate(trial)]
    del regular
    occ_static = functional(ops, m, t)
    if isinstance(kept_w, jax.core.Tracer) or not bool(np.all(kept_w > 0.0)):
        occ_static_m = ops.lin((kept_w, occ_static))
        _free_if_distinct(occ_static_m, occ_static)
        occ_static = occ_static_m
    out = dict(trial=[*trial, static], t=list(t), occupied=[*m, occ_static])
    if has_kept:
        out["kept"] = kept
    if choice is not None:
        out["choice"] = choice
    return out


def carrier_stage(ops: DenseOps, operands, *, edge, with_h_dag: bool = False) -> list:
    """The bare moments of the carriers and their static value; ``operands``: moments (4 + 4), ``h``, (``h^H``), ``t``."""
    closure, stored = operands[:4], operands[4:8]
    if with_h_dag:
        h, h_dag, *t = operands[8:]
        own_h_dag = False
    else:
        h, *t = operands[8:]
        h_dag = ops.adj(h)
        own_h_dag = True
    operands.clear()
    m = [ops.herm(ops.lin((edge**-k, closure.pop(0)), (-(edge**-k), _framed(ops, h, stored.pop(0), h_dag=h_dag))))
         for k in range(4)]
    if own_h_dag:
        _free_device(h_dag)
    return [*m, functional(ops, m, t)]


def _regular_r0_cotangent(ops: DenseOps, reg_bar_h, weight_c, iso_c, r0=None):
    """Exact Hermitian cotangent ``R_0_bar`` of ``regular = weight * R_0 + iso * top(R_0) * I``."""
    traced_iso = isinstance(iso_c, jax.core.Tracer)
    if r0 is None or (not traced_iso and not bool(np.any(np.asarray(iso_c) > 0.0))):
        return ops.lin((weight_c, reg_bar_h))
    tr_reg = _trace_vec(reg_bar_h)
    tr_r0 = _trace_vec(r0)
    frob_r0 = ops.norm_bound(r0)
    tr2_r0 = frob_r0 * frob_r0
    use_rayleigh = tr_r0 > frob_r0
    pos_frob = frob_r0 > 0.0
    iso_tr = iso_c * tr_reg
    safe_tr = jnp.where(use_rayleigh, tr_r0, 1.0)
    safe_frob = jnp.where(pos_frob, frob_r0, 1.0)
    alpha_r = jnp.where(
        use_rayleigh,
        iso_tr * (2.0 / safe_tr),
        jnp.where(pos_frob, iso_tr / safe_frob, 0.0),
    )
    beta_i = jnp.where(use_rayleigh, -iso_tr * (tr2_r0 / (safe_tr * safe_tr)), 0.0)
    return ops.lin((weight_c, reg_bar_h), (alpha_r, r0), one=beta_i)


def closing_stage(ops: DenseOps, operands, *tables, carriers: bool = False, share: float = 0.0,
                  with_r0: bool = False) -> list | dict:
    """Fold static (``nu = 0``) pullbacks, exact static ``dt``, and ``d(regular)`` into moment pulls.

    Supports two calling conventions:
    * Legacy 7-operand form ``closing_stage(ops, [*p, static, t0, t1]) -> list[4]`` (fixed ``t0``).
    * Exact-``dt`` form ``closing_stage(ops, operands, choice_table, carriers=..., share=..., with_r0=...)``:
      ``operands`` = ``[*p_occ(4), p_m1_occ, p_m1_trial, reg_bar, *trial(4), *occupied(4), t0, t1]``
      plus ``[*p_car(4), p_m1_car, *mine(4)]`` when ``carriers=True`` and trailing ``r0`` when ``with_r0=True``;
      ``choice_table`` is ``(n_q, 3)`` = ``[kept, weight, isotropic]``.  Returns
      ``dict(occupied=[4], r0_bar=..., [carriers=[4]])``.
    """
    if not tables and len(operands) == 7:
        *p, static, t0, t1 = operands
        b_dag = ops.adj(t1)
        static_h = ops.herm(static)
        dp = (
            pull(ops, static_h, (t0, t1), t_dag=(None, b_dag), symmetrize=False)
            if _HAS_MT_PACK
            else pull(ops, static_h, (t0, t1), t_dag=(None, b_dag))
        )
        _free_device(b_dag)
        _free_if_distinct(static, static_h)
        return [ops.herm(ops.lin((1.0, x), (1.0, y))) for x, y in zip(p, dp)]

    (choice_table,) = tables
    kept_c, weight_c, iso_c = choice_table[:, 0], choice_table[:, 1], choice_table[:, 2]
    ops_list = list(operands)
    r0 = ops_list.pop() if with_r0 else None
    p_occ = ops_list[0:4]
    p_m1_occ = ops_list[4]
    p_m1_trial = ops_list[5]
    reg_bar = ops_list[6]
    trial = ops_list[7:11]
    occupied = ops_list[11:15]
    t0 = (ops_list[15], ops_list[16])
    if carriers:
        p_car = ops_list[17:21]
        p_m1_car = ops_list[21]
        mine = ops_list[22:26]
    else:
        p_car = p_m1_car = mine = None
    del ops_list

    t0_dag, t1_dag = ops.adj(t0[0]), ops.adj(t0[1])
    t_dag = (t0_dag, t1_dag)

    # 1. Direct static pullbacks of occupied[4], trial[4] (stationary in t0), and optional mine[4].
    p_m1_occ_h = ops.herm(p_m1_occ)
    dp_occ = pull(ops, p_m1_occ_h, t0, 0.0, t_dag=t_dag, symmetrize=False)
    _free_device(dp_occ.pop())
    p_m1_trial_h = ops.herm(p_m1_trial)
    dp_trial_st = pull(ops, p_m1_trial_h, t0, 0.0, t_dag=t_dag, symmetrize=False)
    _free_device(dp_trial_st.pop())
    _free_if_distinct(p_m1_trial, p_m1_trial_h)
    if carriers:
        p_m1_car_h = ops.herm(p_m1_car)
        dp_car = pull(ops, p_m1_car_h, t0, 0.0, t_dag=t_dag, symmetrize=False)
        _free_device(dp_car.pop())
    else:
        p_m1_car_h = dp_car = None

    # 2. Static (nu = 0) non-stationary t0 pullback via ONE schur_cholesky_solve per q-group.
    r0_occ, r1_occ = residual(ops, occupied, t0, 0.0)
    t0_bar_0 = ops.mm(r0_occ, p_m1_occ_h)
    t1_bar_0 = ops.mm(r1_occ, p_m1_occ_h)
    _free_device(r0_occ, r1_occ)
    _free_if_distinct(p_m1_occ, p_m1_occ_h)
    if carriers:
        r0_car, r1_car = residual(ops, mine, t0, 0.0)
        t0_old, t1_old = t0_bar_0, t1_bar_0
        t0_bar_0 = ops.mm(r0_car, p_m1_car_h, c=t0_old)
        t1_bar_0 = ops.mm(r1_car, p_m1_car_h, c=t1_old)
        _free_if_distinct(t0_bar_0, t0_old)
        _free_if_distinct(t1_bar_0, t1_old)
        _free_device(r0_car, r1_car)
        _free_if_distinct(p_m1_car, p_m1_car_h)

    factors_0 = schur_cholesky_factor(ops, [trial[1], trial[2], trial[3]], assume_hermitian=True)
    g_bar_0 = schur_cholesky_solve(ops, factors_0, t0_bar_0, t1_bar_0)
    _free_device(*factors_0, t0_bar_0, t1_bar_0)
    dp_trial_t0 = pull_trial(ops, g_bar_0, t0, 0.0, t_dag=t_dag, symmetrize=False)
    _free_device(g_bar_0[0], g_bar_0[1], dp_trial_t0.pop(), t0_dag, t1_dag)

    # 3. Combine static trial pullbacks onto m_tilde[0..3] and fold into occupied, carriers, and regular.
    dp_trial = []
    for k in range(4):
        s_k = ops.lin((1.0, dp_trial_st[k]), (1.0, dp_trial_t0[k]))
        _free_device(dp_trial_st[k], dp_trial_t0[k])
        dp_trial.append(s_k)
    del dp_trial_st, dp_trial_t0

    closed_occ = []
    for k in range(4):
        raw_k = ops.lin((1.0, p_occ[k]), (1.0, dp_occ[k]), (kept_c, dp_trial[k]))
        _free_device(dp_occ[k])
        h_k = ops.herm(raw_k)
        _free_if_distinct(h_k, raw_k)
        closed_occ.append(h_k)
    del dp_occ

    closed_car = None
    if carriers:
        closed_car = []
        has_share = isinstance(share, jax.core.Tracer) or share != 0.0
        share_kept = share * kept_c if has_share else None
        for k in range(4):
            raw_k = (
                ops.lin((1.0, p_car[k]), (1.0, dp_car[k]), (share_kept, dp_trial[k]))
                if has_share
                else ops.lin((1.0, p_car[k]), (1.0, dp_car[k]))
            )
            _free_device(dp_car[k])
            h_k = ops.herm(raw_k)
            _free_if_distinct(h_k, raw_k)
            closed_car.append(h_k)
        del dp_car

    reg_tot = ops.lin(
        (1.0, reg_bar),
        (_REGULAR_SPREAD[0], dp_trial[0]),
        (_REGULAR_SPREAD[1], dp_trial[1]),
        (_REGULAR_SPREAD[2], dp_trial[2]),
        (_REGULAR_SPREAD[3], dp_trial[3]),
    )
    _free_device(*dp_trial)
    reg_bar_h = ops.herm(reg_tot)
    _free_if_distinct(reg_bar_h, reg_tot)
    r0_bar_raw = _regular_r0_cotangent(ops, reg_bar_h, weight_c, iso_c, r0=r0)
    _free_if_distinct(r0_bar_raw, reg_bar_h)
    r0_bar = ops.herm(r0_bar_raw)
    _free_if_distinct(r0_bar, r0_bar_raw)

    out = dict(occupied=closed_occ, r0_bar=r0_bar)
    if carriers:
        out["carriers"] = closed_car
    return out


def frequency_stage(ops: DenseOps, operands, *cell, nu, weight, edge, factor, g_s, share=0.0,
                    logarithm: bool = True, with_h_dag: bool = False, symmetrize_pull: bool = True,
                    hermitian_moments: bool = False, pack_mm: bool | None = None,
                    pull_sink=None, value_sink=None, follow_trial: bool | None = None) -> dict:
    """One imaginary frequency (Ry).

    ``operands``: the stored bands' ``X`` between points, ``K = 2 g_s X + tail``; ``h`` (and ``h^H`` if
    ``with_h_dag``); ``trial`` (5) and the occupied set (5) of :func:`tail_stage`; for carriers the stored part
    of ``L`` and their set (5); for the attraction of electron and hole, which has no internal bands, ``L`` alone.

    ``value``: its diagonal sums to the integrand of ``E_c``, all its elements to ``Tr[S L]``, or to the attraction
    ``-Tr[(1 + K)^-1 L]``, then with ``inverse``, ``(1 + K)^-1``; ``k_bar``: ``dE = Tr[k_bar dK]``; ``pull``: :func:`pull` for the occupied set; ``s`` and
    ``carrier_pull``; with ``follow_trial`` (default :data:`FOLLOW_TRIAL`) also ``trial_pull``, for the moments behind the trial vectors.

    ``cell``: the tables of :class:`gw.forces.head.Cell`, whose wings are then the last operand and whose energy has
    the weight ``share``.  ``fold`` is ``w^+ (1 + K)^-1 w``, ``potential`` ``h (1 + K)^-1 w``.
    """
    follow_trial = FOLLOW_TRIAL if follow_trial is None else follow_trial
    if with_h_dag:
        x, h, h_dag, *rest = operands
        own_h_dag = False
    else:
        x, h, *rest = operands
        h_dag = ops.adj(h) if ops.adj is not None else None
        own_h_dag = h_dag is not None
    operands.clear()                                                # on faces every matrix goes after its last use
    wings = rest.pop() if cell else None
    trial, occupied, rest = rest[:5], rest[5:10], rest[10:]
    n = nu / edge
    herm_kw = {"assume_hermitian": hermitian_moments} if _HAS_MT_PACK else {}
    pack_kw = {"pack_mm": pack_mm} if _HAS_MT_PACK else {}
    _, t, *factors = dynamic_value_and_vectors(
        ops, trial[:4], trial[4], n, need_value=False, return_factors=follow_trial, **herm_kw)
    del trial
    t_dag = (ops.adj(t[0]), ops.adj(t[1])) if ops.adj is not None else None
    x_f = _framed(ops, h, x, h_dag=h_dag)
    del x
    occ_f = functional(ops, occupied, t, n * n, occupied[4], t_dag=t_dag, return_residual=follow_trial, **pack_kw)
    if follow_trial:
        occ_f, (r0_occ, r1_occ) = occ_f
    del occupied
    k = ops.lin((2.0 * g_s, x_f), (factor, occ_f))
    _free_device(x_f, occ_f)
    # S = (1 + K)^-1 K, without the cancellation of 1 - (1 + K)^-1.
    one_plus_k = ops.lin((1.0, k), one=1.0)
    out, mine, has_rest = {}, [], bool(rest)
    if not has_rest:
        try:
            if ops.cho_solve is None:
                raise TypeError("no cho_solve")
            s_raw, logdet = ops.cho_solve(one_plus_k, k, assume_hermitian=True, return_logdet=True)
        except TypeError:
            low, y = (
                cho_solve_fwd(ops, one_plus_k, k, return_factor=True, assume_hermitian=True)
                if _HAS_MT_PACK
                else cho_solve_fwd(ops, one_plus_k, k, return_factor=True)
            )
            _free_device(one_plus_k)
            s_raw = ops.tri_solve(low, y, trans="C")
            _free_device(y)
            s = ops.herm(s_raw)
            _free_if_distinct(s, s_raw)
            logs = 2.0 * jnp.log(jnp.where(low != 0.0, jnp.abs(low), 1.0))   # NaN if 1 + K is not positive
            val = weight * (logs - k)
            _free_device(k, low, logs)
        else:
            _free_device(one_plus_k)
            s = ops.herm(s_raw)
            _free_if_distinct(s, s_raw)
            n_dim = int(k.shape[-1])
            if n_dim > 0:
                ok_w = jnp.where(jnp.isfinite(logdet), -weight, jnp.asarray(jnp.nan, logdet.dtype))
                one_ld = weight * (logdet / float(n_dim))
                try:
                    val = ops.lin((ok_w, k), one=one_ld, donate_first=True)
                except TypeError:
                    val = ops.lin((ok_w, k), one=one_ld)
            else:
                val = ops.lin((-weight, k))
            _free_if_distinct(val, k)
            del k, logdet
        k_bar = ops.lin((-weight, s))
    else:
        if ops.cho_solve is not None:
            try:
                s_raw = ops.cho_solve(one_plus_k, k, assume_hermitian=True)
            except TypeError:
                s_raw = ops.cho_solve(one_plus_k, k)
            _free_device(one_plus_k, k)
        else:
            low, y = (
                cho_solve_fwd(ops, one_plus_k, k, return_factor=True, assume_hermitian=True)
                if _HAS_MT_PACK
                else cho_solve_fwd(ops, one_plus_k, k, return_factor=True)
            )
            _free_device(one_plus_k, k)
            s_raw = ops.tri_solve(low, y, trans="C")
            _free_device(low, y)
        s = ops.herm(s_raw)
        _free_if_distinct(s, s_raw)
    pull_handled = False
    pending_head_k_bar = None
    if cell:
        head_k_bar, fold, potential, s_3, slope = _cell_head_cotangent(
            ops, h, h_dag, s, wings, cell, share=share, logarithm=logarithm)
        out.update(fold=fold, potential=potential)
        if not has_rest and not isinstance(weight, jax.core.Tracer) and weight == 0.0:
            _free_device(k_bar)
            k_bar = head_k_bar
            head_pull = pull_low_rank(ops, s_3, slope, t, n * n, alpha=factor * share)
            if pull_sink is not None:
                pull_sink("pull", head_pull)
                del head_pull
            else:
                out["pull"] = head_pull
            pull_handled = True
        elif not has_rest:
            k_bar_new = ops.lin((1.0, k_bar), (1.0, head_k_bar))
            _free_device(k_bar, head_k_bar)
            k_bar = k_bar_new
        else:
            pending_head_k_bar = head_k_bar
        _free_device(s_3, slope)
    r0_car = r1_car = None
    if has_rest:
        line, *mine = rest
        del rest
        line_f = _framed(ops, h, line, h_dag=h_dag)
        del line
        if own_h_dag:
            _free_device(h_dag)
            own_h_dag = False
        inverse = ops.lin((-1.0, s), one=1.0)
        if mine:
            mine_f = functional(ops, mine, t, n * n, mine[4], t_dag=t_dag, return_residual=follow_trial, **pack_kw)
            if follow_trial:
                mine_f, (r0_car, r1_car) = mine_f
            del mine
            line_sum = ops.lin((1.0, line_f), (-2.0 * weight / edge, mine_f))
            _free_device(line_f, mine_f)
            line_f = ops.herm(line_sum)
            _free_if_distinct(line_f, line_sum)
            val = jnp.conj(s) * line_f
            has_mine = True
        else:
            val = -jnp.conj(inverse) * line_f
            has_mine = False
        li = ops.mm(line_f, inverse)
        _free_device(line_f)
        k_bar_raw = ops.mm(inverse, li)
        _free_device(li)
        if has_mine:
            _free_device(inverse)
        else:
            out["inverse"] = inverse
        k_bar = ops.herm(k_bar_raw)
        _free_if_distinct(k_bar, k_bar_raw)
        if pending_head_k_bar is not None:
            k_bar_new = ops.lin((1.0, k_bar), (1.0, pending_head_k_bar))
            _free_device(k_bar, pending_head_k_bar)
            k_bar = k_bar_new
    else:
        has_mine = False
        if own_h_dag:
            _free_device(h_dag)
            own_h_dag = False
    if value_sink is not None:
        value_sink(val)
        _free_device(val)
    else:
        out["value"] = val
    out["k_bar"] = k_bar
    if not has_mine:
        _free_device(s)
    w_kb = ops.lin((factor, k_bar))
    w_s = ops.lin((-2.0 * weight / edge, s)) if has_mine else None
    if follow_trial:
        # dt = K_hat^-1 (dg_tilde - dK_tilde t) first, so that factors and residuals are free before pull / pull_dual.
        t0_bar = ops.mm(r0_occ, w_kb)
        t1_bar = ops.mm(r1_occ, w_kb)
        _free_device(r0_occ, r1_occ)
        if has_mine:
            t0_old, t1_old = t0_bar, t1_bar
            t0_bar = ops.mm(r0_car, w_s, c=t0_old)
            t1_bar = ops.mm(r1_car, w_s, c=t1_old)
            _free_if_distinct(t0_bar, t0_old)
            _free_if_distinct(t1_bar, t1_old)
            _free_device(r0_car, r1_car)
        g0_bar, g1_bar = schur_cholesky_solve(ops, factors[0], t0_bar, t1_bar)
        _free_device(*factors[0], t0_bar, t1_bar)
        del factors
        tp = pull_trial(ops, (g0_bar, g1_bar), t, n * n, t_dag=t_dag, symmetrize=symmetrize_pull, pack_mm=pack_mm)
        _free_device(g0_bar, g1_bar)
        if pull_sink is not None:
            pull_sink("trial_pull", tp)
            del tp
        else:
            out["trial_pull"] = tp

    if has_mine and not pull_handled and _HAS_MT_PACK and _can_pack_mm(
        ops, k_bar, pack_mm=pack_mm, need_vcat=True, need_hcat=True,
        min_matrices=_PACK_MM_DUAL_MIN_MATRICES,
    ):
        p_occ, p_own = pull_dual(
            ops, w_kb, w_s, t, n * n, t_dag=t_dag, symmetrize=symmetrize_pull, pack_mm=True)
        _free_if_distinct(k_bar, w_kb)
        _free_if_distinct(s, w_s)
        out["s"] = s
        if pull_sink is not None:
            pull_sink("pull", p_occ)
            del p_occ
            pull_sink("carrier_pull", p_own)
            del p_own
        else:
            out["pull"] = p_occ
            out["carrier_pull"] = p_own
    else:
        if not pull_handled:
            p_occ = (
                pull(ops, w_kb, t, n * n, t_dag=t_dag, symmetrize=symmetrize_pull, pack_mm=pack_mm)
                if _HAS_MT_PACK
                else pull(ops, w_kb, t, n * n, t_dag=t_dag)
            )
            if pull_sink is not None:
                pull_sink("pull", p_occ)
                del p_occ
            else:
                out["pull"] = p_occ
        _free_if_distinct(k_bar, w_kb)
        if has_mine:
            p_own = (
                pull(ops, w_s, t, n * n, t_dag=t_dag, symmetrize=symmetrize_pull, pack_mm=pack_mm)
                if _HAS_MT_PACK
                else pull(ops, w_s, t, n * n, t_dag=t_dag)
            )
            _free_if_distinct(s, w_s)
            out["s"] = s
            if pull_sink is not None:
                pull_sink("carrier_pull", p_own)
                del p_own
            else:
                out["carrier_pull"] = p_own
    _free_device(t[0], t[1])
    if t_dag is not None:
        _free_device(t_dag[0], t_dag[1])
    del t_dag
    return out


def near_axis_stage(ops: DenseOps, operands, *, angle, factor, g_s, with_h_dag: bool = False) -> dict:
    """One point ``z`` next to the real axis, where ``K = K_R + i K_I`` with both parts Hermitian.

    ``operands``: stored ``X_R, X_I``, ``h`` (and ``h^H`` if ``with_h_dag``), the static value of the
    occupied set, stored ``L_R, L_I``.  The omitted bands lie far above ``|z|`` and answer as at zero
    frequency.  The numbers ``2x/(x^2 - z^2)`` have phases between 0 and ``2 angle < pi``, so
    ``exp(-i angle) (1 + K) = p + i q`` with ``p = l l^+`` positive, and with ``u = l^-1 q l^-+`` the
    inverse is ``l^-+ (1 - i u) (1 + u^2)^-1 l^-1``.
    """
    if with_h_dag:
        x_re, x_im, h, h_dag, static, l_re, l_im = operands
        own_h_dag = False
    else:
        x_re, x_im, h, static, l_re, l_im = operands
        h_dag = ops.adj(h)
        own_h_dag = True
    operands.clear()
    k_re = ops.lin((2.0 * g_s, _framed(ops, h, x_re, h_dag=h_dag)), (factor, static))
    k_im = ops.lin((2.0 * g_s, _framed(ops, h, x_im, h_dag=h_dag)))
    del x_re, x_im
    c, s = jnp.cos(angle), jnp.sin(angle)
    p_mat = ops.lin((c, k_re), (s, k_im), one=c)
    try:
        _, low_inv = ops.cholesky(p_mat, assume_hermitian=True)
    except TypeError:
        _, low_inv = ops.cholesky(p_mat)
    _free_device(p_mat)
    low_inv_dag = ops.adj(low_inv)
    q_mat = ops.lin((c, k_im), (-s, k_re), one=-s)
    _free_device(k_re, k_im)
    lq = ops.mm(low_inv, q_mat)
    _free_device(q_mat)
    u = ops.herm(ops.mm(lq, low_inv_dag))
    _free_device(lq)
    one_plus_u2 = ops.mm(u, u, c=ops.lin((0.0, u), one=1.0))
    low_sq, y_sq = cho_solve_fwd(ops, one_plus_u2, low_inv, return_factor=True)
    _free_device(one_plus_u2, low_inv)
    right = ops.tri_solve(low_sq, y_sq, trans="C")  # (1 + u^2)^-1 l^-1
    _free_device(low_sq, y_sq)
    a = ops.herm(ops.mm(low_inv_dag, right))
    ur = ops.mm(u, right)
    _free_device(u, right)
    b = ops.herm(ops.mm(low_inv_dag, ur, alpha=-1.0))
    _free_device(low_inv_dag, ur)
    v_re, v_im = ops.lin((c, a), (s, b)), ops.lin((c, b), (-s, a))
    _free_device(a, b)
    l_re, l_im = _framed(ops, h, l_re, h_dag=h_dag), _framed(ops, h, l_im, h_dag=h_dag)
    if own_h_dag:
        _free_device(h_dag)
    s_re, s_im = ops.lin((-1.0, v_re), one=1.0), ops.lin((-1.0, v_im))
    # (1+K)^-1 (L_R - i L_I) (1+K)^-1 = y_re + i y_im, both Hermitian.
    p_re = ops.mm(v_im, l_im, c=ops.mm(v_re, l_re))
    p_im = ops.mm(v_re, l_im, c=ops.mm(v_im, l_re), alpha=-1.0)
    y_re = ops.herm(ops.mm(p_im, v_im, c=ops.mm(p_re, v_re), alpha=-1.0))
    y_im = ops.herm(ops.mm(p_im, v_re, c=ops.mm(p_re, v_im)))
    _free_device(v_re, v_im, p_re, p_im)
    return dict(value=jnp.conj(s_re) * l_re + jnp.conj(s_im) * l_im, s=[s_re, s_im],
                k_bar=[y_re, ops.lin((-1.0, y_im))], static_pull=ops.lin((factor, y_re)))
