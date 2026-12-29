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
linear in the moments, so the derivative is four matrices, :func:`pull`.  The carriers use the trial vectors
of the occupied states: the error is of second order in the difference.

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

from solvers.moment_tail import (
    DenseOps, cho_solve_fwd, dynamic_value_and_vectors, functional, pull, pull_low_rank, ritz_vectors)

from ..band_tail_algebra import _REGULAR, omitted_moments
from .head import cell_slope
from .planewaves import FACE, REP

_ROW_X = P(None, "x", None)


def _adj(ops: DenseOps, a):
    """Conjugate transpose via ``ops.adj`` when available."""
    return ops.adj(a) if ops.adj is not None else None


def _framed(ops: DenseOps, h, x, *, h_dag=None):
    """A matrix between interpolation points as one between fields."""
    left = ops.mm(h_dag, x) if h_dag is not None else ops.mm(h, x, ta="C")
    return ops.herm(ops.mm(left, h))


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
    screened = ops.lin((1.0, w), (-1.0, ops.mm(s, w)))
    fold = ops.mm(w, screened, ta="C")
    head_k_bar, s_3, slope = _cell_head_factors(
        fold, screened, direct, nodes, dyads, share, logarithm=logarithm)
    potential = ops.mm(h, screened)
    del w, screened
    return head_k_bar, fold, potential, s_3, slope


def tail_stage(ops: DenseOps, operands, *, edge, factor, with_h_dag: bool = False) -> dict:
    """What the omitted bands of one q need at every frequency.

    ``operands``: closure and stored moments (4 + 4) of the occupied states, ``h`` (and ``h^H`` if
    ``with_h_dag``); emptied.  ``trial``: moments fit to be inverted and their static value; ``t``:
    the vectors at ``nu = 0``; ``occupied``: the bare moments and their static value.
    """
    closure, stored = operands[:4], operands[4:8]
    h, h_dag = (operands[8], operands[9]) if with_h_dag else (operands[8], None)
    operands.clear()                                                # each is used once
    trial, regular, _, static = omitted_moments(
        ops, closure, stored, h, edge, factor=factor, return_static=True, h_dag=h_dag)
    t = ritz_vectors(ops, trial, 0.0, assume_hermitian=True)
    m = [ops.lin((1.0, a), (-sum(c * x**k for x, c in _REGULAR), regular)) for k, a in enumerate(trial)]
    return dict(trial=[*trial, static], t=list(t), occupied=[*m, functional(ops, m, t)])


def carrier_stage(ops: DenseOps, operands, *, edge, with_h_dag: bool = False) -> list:
    """The bare moments of the carriers and their static value; ``operands``: moments (4 + 4), ``h``, (``h^H``), ``t``."""
    closure, stored = operands[:4], operands[4:8]
    if with_h_dag:
        h, h_dag, *t = operands[8:]
    else:
        h, *t = operands[8:]
        h_dag = _adj(ops, h)
    operands.clear()
    m = [ops.herm(ops.lin((edge**-k, closure.pop(0)), (-(edge**-k), _framed(ops, h, stored.pop(0), h_dag=h_dag))))
         for k in range(4)]
    return [*m, functional(ops, m, t)]


def closing_stage(ops: DenseOps, operands) -> list:
    """The four matrices for the moments, that of the static value (``operands[4]``) worked in."""
    *p, static, t0, t1 = operands
    b_dag = _adj(ops, t1)
    static_h = ops.herm(static)
    dp = pull(ops, static_h, (t0, t1), t_dag=(None, b_dag), symmetrize=False)
    del static_h
    return [ops.herm(ops.lin((1.0, x), (1.0, y))) for x, y in zip(p, dp)]


def _frequency_stage(ops: DenseOps, operands, *cell, nu, weight, edge, factor, g_s, share=0.0,
                     logarithm: bool = True, with_h_dag: bool = False, both: bool = False,
                     symmetrize_pull: bool = True, hermitian_moments: bool = False) -> dict:
    """Shared frequency stage for RPA-only, carrier/attraction-only, or combined (``both=True``) screening."""
    if with_h_dag:
        x, h, h_dag, *rest = operands
    else:
        x, h, *rest = operands
        h_dag = _adj(ops, h)
    operands.clear()                                                # on faces every matrix goes after its last use
    wings = rest.pop() if cell else None
    trial, occupied, rest = rest[:5], rest[5:10], rest[10:]
    n = nu / edge
    _, t = dynamic_value_and_vectors(
        ops, trial[:4], trial[4], n, need_value=False, assume_hermitian=hermitian_moments)
    t_dag = (_adj(ops, t[0]), _adj(ops, t[1])) if ops.adj is not None else None
    k = ops.lin((2.0 * g_s, _framed(ops, h, x, h_dag=h_dag)),
                (factor, functional(ops, occupied, t, n * n, occupied[4], t_dag=t_dag)))
    del x
    # S = (1 + K)^-1 K, without the cancellation of 1 - (1 + K)^-1.
    one_plus_k = ops.lin((1.0, k), one=1.0)
    out, mine, has_rest = {}, [], bool(rest)
    want_rpa = both or not has_rest
    if want_rpa:
        if ops.cho_solve is not None:
            s_raw, logdet = ops.cho_solve(one_plus_k, k, assume_hermitian=True, return_logdet=True)
            del one_plus_k
            s = ops.herm(s_raw)
            del s_raw
            n_dim = int(k.shape[-1])
            if n_dim > 0:
                ok_w = jnp.where(jnp.isfinite(logdet), -weight, jnp.asarray(jnp.nan, logdet.dtype))
                one_ld = weight * (logdet / float(n_dim))
                try:
                    rpa_value = ops.lin((ok_w, k), one=one_ld, donate_first=True)
                except TypeError:
                    rpa_value = ops.lin((ok_w, k), one=one_ld)
            else:
                rpa_value = ops.lin((-weight, k))
            del k, logdet
        else:
            low, y = cho_solve_fwd(ops, one_plus_k, k, return_factor=True, assume_hermitian=True)
            del one_plus_k
            s = ops.herm(ops.tri_solve(low, y, trans="C"))
            del y
            logs = 2.0 * jnp.log(jnp.where(low != 0.0, jnp.abs(low), 1.0))   # NaN if 1 + K is not positive
            rpa_value = weight * (logs - k)
            del k, low, logs
        k_bar_rpa = ops.lin((-weight, s))
    else:
        if ops.cho_solve is not None:
            try:
                s_raw = ops.cho_solve(one_plus_k, k, assume_hermitian=True)
            except TypeError:
                s_raw = ops.cho_solve(one_plus_k, k)
            s = ops.herm(s_raw)
            del s_raw
        else:
            low, y = cho_solve_fwd(ops, one_plus_k, k, return_factor=True, assume_hermitian=True)
            s = ops.herm(ops.tri_solve(low, y, trans="C"))
            del low, y
        del one_plus_k, k
    if cell:
        head_k_bar, fold, potential, s_3, slope = _cell_head_cotangent(
            ops, h, h_dag, s, wings, cell, share=share, logarithm=logarithm)
        out.update(fold=fold, potential=potential)
        if both:
            k_bar_rpa = ops.lin((1.0, k_bar_rpa), (1.0, head_k_bar))
            del head_k_bar
            out["head_pull"] = pull_low_rank(ops, s_3, slope, t, n * n, alpha=factor * share)
        elif not has_rest and not isinstance(weight, jax.core.Tracer) and weight == 0.0:
            k_bar_rpa = head_k_bar
            out["pull"] = pull_low_rank(ops, s_3, slope, t, n * n, alpha=factor * share)
        elif not has_rest:
            k_bar_rpa = ops.lin((1.0, k_bar_rpa), (1.0, head_k_bar))
            del head_k_bar
        else:
            pending_head_k_bar = head_k_bar
        del s_3, slope
    if has_rest:
        line, *mine = rest
        del rest
        line_f, inverse = _framed(ops, h, line, h_dag=h_dag), ops.lin((-1.0, s), one=1.0)
        del line
        if mine:
            line_f = ops.herm(ops.lin(
                (1.0, line_f), (-2.0 * weight / edge, functional(ops, mine, t, n * n, mine[4], t_dag=t_dag))))
        car_value = jnp.conj(s) * line_f if mine else -jnp.conj(inverse) * line_f
        k_bar_car = ops.herm(ops.mm(inverse, ops.mm(line_f, inverse)))
        del line_f, inverse
        if cell and not both:
            k_bar_car = ops.lin((1.0, k_bar_car), (1.0, pending_head_k_bar))
            del pending_head_k_bar
    if both:
        out.update(
            rpa_value=rpa_value,
            car_value=car_value,
            k_bar_rpa=k_bar_rpa,
            k_bar_car=k_bar_car,
            pull_car=pull(ops, ops.lin((factor, k_bar_car)), t, n * n, t_dag=t_dag, symmetrize=symmetrize_pull),
            s=s,
            carrier_pull=pull(
                ops, ops.lin((-2.0 * weight / edge, s)), t, n * n, t_dag=t_dag, symmetrize=symmetrize_pull),
        )
    else:
        k_bar = k_bar_car if has_rest else k_bar_rpa
        out.update(value=car_value if has_rest else rpa_value, k_bar=k_bar)
        if "pull" not in out:
            out["pull"] = pull(ops, ops.lin((factor, k_bar)), t, n * n, t_dag=t_dag, symmetrize=symmetrize_pull)
        if mine:
            out.update(s=s, carrier_pull=pull(
                ops, ops.lin((-2.0 * weight / edge, s)), t, n * n, t_dag=t_dag, symmetrize=symmetrize_pull))
    del t_dag
    return out


def frequency_stage(ops: DenseOps, operands, *cell, nu, weight, edge, factor, g_s, share=0.0,
                    logarithm: bool = True, with_h_dag: bool = False, symmetrize_pull: bool = True,
                    hermitian_moments: bool = False) -> dict:
    """One imaginary frequency (Ry).

    ``operands``: the stored bands' ``X`` between points, ``K = 2 g_s X + tail``; ``h`` (and ``h^H`` if
    ``with_h_dag``); ``trial`` (5) and the occupied set (5) of :func:`tail_stage`; for carriers the stored part
    of ``L`` and their set (5); for the attraction of electron and hole, which has no internal bands, ``L`` alone.

    ``value``: its diagonal sums to the integrand of ``E_c``, all its elements to ``Tr[S L]``, or to the attraction
    ``-Tr[(1 + K)^-1 L]``; ``k_bar``: ``dE = Tr[k_bar dK]``; ``pull``: :func:`pull` for the occupied set; ``s`` and
    ``carrier_pull``.

    ``cell``: the tables of :class:`gw.forces.head.Cell`, whose wings are then the last operand and whose energy has
    the weight ``share``.  ``fold`` is ``w^+ (1 + K)^-1 w``, ``potential`` ``h (1 + K)^-1 w``.
    """
    return _frequency_stage(ops, operands, *cell, nu=nu, weight=weight, edge=edge, factor=factor,
                            g_s=g_s, share=share, logarithm=logarithm, with_h_dag=with_h_dag, both=False,
                            symmetrize_pull=symmetrize_pull, hermitian_moments=hermitian_moments)


def frequency_stage_both(ops: DenseOps, operands, *cell, nu, weight, edge, factor, g_s, share=0.0,
                         logarithm: bool = True, with_h_dag: bool = False,
                         symmetrize_pull: bool = True, hermitian_moments: bool = False) -> dict:
    """One imaginary frequency (Ry) for RPA correlation and carriers together, sharing ``t``, ``K``, ``L``, ``S``.

    ``operands``: ``[x, h, (h_dag if with_h_dag), *trial (5), *occupied (5), line, *mine (5), (wings if cell)]``;
    emptied.  ``cell`` (when present) belongs to RPA (``head_correction = full`` at Gamma) and adds its cotangent
    only to ``k_bar_rpa`` and ``head_pull`` (never to ``k_bar_car``).  Off-Gamma (no ``cell``), RPA's occupied-state
    tail pull equals ``g_s * carrier_pull`` by exact linearity of :func:`pull`, saving all 5 ``N_mu^3`` GEMMs.
    """
    return _frequency_stage(ops, operands, *cell, nu=nu, weight=weight, edge=edge, factor=factor,
                            g_s=g_s, share=share, logarithm=logarithm, with_h_dag=with_h_dag, both=True,
                            symmetrize_pull=symmetrize_pull, hermitian_moments=hermitian_moments)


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
    else:
        x_re, x_im, h, static, l_re, l_im = operands
        h_dag = _adj(ops, h)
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
    del p_mat
    low_inv_dag = _adj(ops, low_inv)
    q_mat = ops.lin((c, k_im), (-s, k_re), one=-s)
    del k_re, k_im
    lq = ops.mm(low_inv, q_mat)
    del q_mat
    u = ops.herm(ops.mm(lq, low_inv_dag) if low_inv_dag is not None else ops.mm(lq, low_inv, tb="C"))
    del lq
    one_plus_u2 = ops.mm(u, u, c=ops.lin((0.0, u), one=1.0))
    if ops.tri_solve is not None and (ops.cho_solve_fwd is not None or ops.cho_factor is not None):
        low_sq, y_sq = cho_solve_fwd(ops, one_plus_u2, low_inv, return_factor=True)
        del one_plus_u2
        right = ops.tri_solve(low_sq, y_sq, trans="C")  # (1 + u^2)^-1 l^-1
        del low_sq, y_sq
    else:
        _, square_inv = ops.cholesky(one_plus_u2)
        del one_plus_u2
        right = ops.mm(square_inv, ops.mm(square_inv, low_inv), ta="C")  # (1 + u^2)^-1 l^-1
        del square_inv
    if low_inv_dag is not None:
        del low_inv
        a = ops.herm(ops.mm(low_inv_dag, right))
        b = ops.herm(ops.mm(low_inv_dag, ops.mm(u, right), alpha=-1.0))
        del low_inv_dag
    else:
        a = ops.herm(ops.mm(low_inv, right, ta="C"))
        b = ops.herm(ops.mm(low_inv, ops.mm(u, right), ta="C", alpha=-1.0))
        del low_inv
    del u, right
    v_re, v_im = ops.lin((c, a), (s, b)), ops.lin((c, b), (-s, a))
    del a, b
    l_re, l_im = _framed(ops, h, l_re, h_dag=h_dag), _framed(ops, h, l_im, h_dag=h_dag)
    s_re, s_im = ops.lin((-1.0, v_re), one=1.0), ops.lin((-1.0, v_im))
    # (1+K)^-1 (L_R - i L_I) (1+K)^-1 = y_re + i y_im, both Hermitian.
    p_re = ops.mm(v_im, l_im, c=ops.mm(v_re, l_re))
    p_im = ops.mm(v_re, l_im, c=ops.mm(v_im, l_re), alpha=-1.0)
    y_re = ops.herm(ops.mm(p_im, v_im, c=ops.mm(p_re, v_re), alpha=-1.0))
    y_im = ops.herm(ops.mm(p_im, v_re, c=ops.mm(p_re, v_im)))
    return dict(value=jnp.conj(s_re) * l_re + jnp.conj(s_im) * l_im, s=[s_re, s_im],
                k_bar=[y_re, ops.lin((-1.0, y_im))], static_pull=ops.lin((factor, y_re)))
