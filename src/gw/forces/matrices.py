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
from jax import lax, shard_map
from jax.sharding import NamedSharding

from solvers.moment_tail import (
    DenseOps, cho_solve_fwd, dynamic_value_and_vectors, functional, pull, ritz_vectors)

from ..band_tail_algebra import _REGULAR, omitted_moments
from .head import cell_slope
from .planewaves import FACE, REP


def _adj(ops: DenseOps, a):
    """Conjugate transpose via ``ops.adj`` when available."""
    return ops.adj(a) if ops.adj is not None else None


def _framed(ops: DenseOps, h, x, *, h_dag=None):
    """A matrix between interpolation points as one between fields."""
    left = ops.mm(h_dag, x) if h_dag is not None else ops.mm(h, x, ta="C")
    return ops.herm(ops.mm(left, h))


@lru_cache(maxsize=8)
def _cell_turn_program(mesh, logarithm: bool):
    """Evaluate Gamma-cell ``screened @ pad(cell_slope(direct - Re Herm(fold)))`` in O(N_mu/px * 3) memory."""
    from lxkit import ordered_psum

    def local(fold_herm, screened, direct, nodes, dyads):
        q, m_loc, n_loc = fold_herm.shape
        s_m_loc = int(screened.shape[1])
        r_idx = lax.axis_index("x") * m_loc + jnp.arange(m_loc, dtype=jnp.int32)
        c_idx = lax.axis_index("y") * n_loc + jnp.arange(n_loc, dtype=jnp.int32)
        r_valid = r_idx < 3
        c_valid = c_idx < 3
        r_slot = jnp.where(r_valid, r_idx, 3)
        c_slot = jnp.where(c_valid, c_idx, 3)
        # Gather only the (q, 3, 3) leading block (72 B) instead of replicating (q, N_mu, N_mu).
        f_buf = jnp.zeros((q, 4, 4), dtype=fold_herm.real.dtype).at[
            :, r_slot[:, None], c_slot[None, :]
        ].add(jnp.where(r_valid[None, :, None] & c_valid[None, None, :], fold_herm.real, 0.0))
        fold_33 = ordered_psum(f_buf[:, :3, :3], ("x", "y"))
        a = direct.reshape(q, 3, 3) - fold_33
        slope = cell_slope(a, nodes, dyads.reshape(q, -1, 3, 3), logarithm, jnp)[1].astype(screened.dtype)
        # Gather only the 3 leading columns of screened along "y": (q, s_m_loc, 3).
        s_buf = jnp.zeros((q, s_m_loc, 4), dtype=screened.dtype).at[:, :, c_slot].add(
            jnp.where(c_valid[None, None, :], screened, 0.0)
        )
        s_3 = ordered_psum(s_buf[:, :, :3], "y")
        y_3 = jnp.matmul(s_3, slope)
        c_safe = jnp.minimum(c_idx, 2)
        return jnp.where(c_valid[None, None, :], y_3[:, :, c_safe], jnp.zeros((), dtype=screened.dtype))

    return jax.jit(
        shard_map(
            local, mesh=mesh,
            in_specs=(FACE, FACE, REP, REP, REP),
            out_specs=FACE,
            check_vma=False,
        ),
        out_shardings=NamedSharding(mesh, FACE),
    )


def _turn_cell_wings(ops: DenseOps, fold_herm, screened, direct, nodes, dyads, *, logarithm: bool):
    """Compute ``screened @ pad(cell_slope(...))`` without Shardy silent replication on 2D ``FACE`` arrays."""
    sh = None if isinstance(screened, jax.core.Tracer) else getattr(screened, "sharding", None)
    if isinstance(sh, NamedSharding) and sh.spec == FACE:
        return _cell_turn_program(sh.mesh, bool(logarithm))(fold_herm, screened, direct, nodes, dyads)
    q = direct.shape[0]
    a = direct.reshape(q, 3, 3) - fold_herm.real[:, :3, :3]
    slope = cell_slope(a, nodes, dyads.reshape(q, -1, 3, 3), logarithm, jnp)[1]
    padded = jnp.pad(slope, ((0, 0), *[(0, screened.shape[2] - 3)] * 2)).astype(screened.dtype)
    return ops.mm(screened, padded)


def _cell_head_cotangent(ops: DenseOps, h, h_dag, s, wings, cell, *, share, logarithm: bool):
    """``(share * herm(turned @ screened^H), fold, potential)`` for the Gamma cell."""
    direct, nodes, dyads = cell
    w = ops.mm(h_dag, wings) if h_dag is not None else ops.mm(h, wings, ta="C")
    screened = ops.lin((1.0, w), (-1.0, ops.mm(s, w)))
    fold = ops.mm(w, screened, ta="C")
    fold_herm = ops.herm(fold)
    turned = _turn_cell_wings(ops, fold_herm, screened, direct, nodes, dyads, logarithm=logarithm)
    del fold_herm
    head_k_bar = ops.lin((share, ops.herm(ops.mm(turned, screened, tb="C"))))
    potential = ops.mm(h, screened)
    del w, screened, turned
    return head_k_bar, fold, potential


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
    t = ritz_vectors(ops, trial, 0.0)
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
    return [ops.lin((1.0, x), (1.0, y)) for x, y in zip(p, pull(ops, static, (t0, t1)))]


def frequency_stage(ops: DenseOps, operands, *cell, nu, weight, edge, factor, g_s, share=0.0,
                    logarithm: bool = True, with_h_dag: bool = False) -> dict:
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
    if with_h_dag:
        x, h, h_dag, *rest = operands
    else:
        x, h, *rest = operands
        h_dag = _adj(ops, h)
    operands.clear()                                                # on faces every matrix goes after its last use
    wings = rest.pop() if cell else None
    trial, occupied, rest = rest[:5], rest[5:10], rest[10:]
    n = nu / edge
    _, t = dynamic_value_and_vectors(ops, trial[:4], trial[4], n, need_value=False)
    k = ops.lin((2.0 * g_s, _framed(ops, h, x, h_dag=h_dag)),
                (factor, functional(ops, occupied, t, n * n, occupied[4])))
    del x
    # S = (1 + K)^-1 K, without the cancellation of 1 - (1 + K)^-1.
    one_plus_k = ops.lin((1.0, k), one=1.0)
    out, mine = {}, []
    if rest:
        if ops.cho_solve is not None:
            s = ops.herm(ops.cho_solve(one_plus_k, k))
        else:
            low, y = cho_solve_fwd(ops, one_plus_k, k, return_factor=True)
            s = ops.herm(ops.tri_solve(low, y, trans="C"))
            del low, y
        del one_plus_k, k
        line, *mine = rest
        del rest
        line, inverse = _framed(ops, h, line, h_dag=h_dag), ops.lin((-1.0, s), one=1.0)
        if mine:
            line = ops.herm(ops.lin((1.0, line), (-2.0 * weight / edge, functional(ops, mine, t, n * n, mine[4]))))
        value = jnp.conj(s) * line if mine else -jnp.conj(inverse) * line
        k_bar = ops.herm(ops.mm(inverse, ops.mm(line, inverse)))
        del line, inverse
    else:
        low, y = cho_solve_fwd(ops, one_plus_k, k, return_factor=True)
        del one_plus_k
        s = ops.herm(ops.tri_solve(low, y, trans="C"))
        del y
        logs = 2.0 * jnp.log(jnp.where(low != 0.0, jnp.abs(low), 1.0))   # NaN if 1 + K is not positive
        value = weight * (logs - k)
        del k, low, logs
        k_bar = ops.lin((-weight, s))
    if cell:
        head_k_bar, fold, potential = _cell_head_cotangent(
            ops, h, h_dag, s, wings, cell, share=share, logarithm=logarithm)
        k_bar = ops.lin((1.0, k_bar), (1.0, head_k_bar))
        del head_k_bar
        out.update(fold=fold, potential=potential)
    out.update(value=value, k_bar=k_bar, pull=pull(ops, ops.lin((factor, k_bar)), t, n * n))
    if mine:
        out.update(s=s, carrier_pull=pull(ops, ops.lin((-2.0 * weight / edge, s)), t, n * n))
    return out


def frequency_stage_both(ops: DenseOps, operands, *cell, nu, weight, edge, factor, g_s, share=0.0,
                         logarithm: bool = True, with_h_dag: bool = False) -> dict:
    """One imaginary frequency (Ry) for RPA correlation and carriers together, sharing ``t``, ``K``, ``L``, ``S``.

    ``operands``: ``[x, h, (h_dag if with_h_dag), *trial (5), *occupied (5), line, *mine (5), (wings if cell)]``;
    emptied.  ``cell`` (when present) belongs to RPA (``head_correction = full`` at Gamma) and adds its cotangent
    only to ``k_bar_rpa`` and ``head_pull`` (never to ``k_bar_car``).  Off-Gamma (no ``cell``), RPA's occupied-state
    tail pull equals ``g_s * carrier_pull`` by exact linearity of :func:`pull`, saving all 5 ``N_mu^3`` GEMMs.
    """
    if with_h_dag:
        x, h, h_dag, *rest = operands
    else:
        x, h, *rest = operands
        h_dag = _adj(ops, h)
    operands.clear()
    wings = rest.pop() if cell else None
    trial, occupied, line, mine = rest[:5], rest[5:10], rest[10], rest[11:16]
    del rest
    n = nu / edge
    _, t = dynamic_value_and_vectors(ops, trial[:4], trial[4], n, need_value=False)
    k = ops.lin((2.0 * g_s, _framed(ops, h, x, h_dag=h_dag)),
                (factor, functional(ops, occupied, t, n * n, occupied[4])))
    del x
    # S = (1 + K)^-1 K, without the cancellation of 1 - (1 + K)^-1.
    low, y = cho_solve_fwd(ops, ops.lin((1.0, k), one=1.0), k, return_factor=True)
    s = ops.herm(ops.tri_solve(low, y, trans="C"))
    del y
    logs = 2.0 * jnp.log(jnp.where(low != 0.0, jnp.abs(low), 1.0))   # NaN if 1 + K is not positive
    rpa_value = weight * (logs - k)
    del k, low, logs
    k_bar_rpa = ops.lin((-weight, s))
    out = {}
    if cell:
        head_k_bar, fold, potential = _cell_head_cotangent(
            ops, h, h_dag, s, wings, cell, share=share, logarithm=logarithm)
        k_bar_rpa = ops.lin((1.0, k_bar_rpa), (1.0, head_k_bar))
        out.update(fold=fold, potential=potential,
                   head_pull=pull(ops, ops.lin((factor, head_k_bar)), t, n * n))
        del head_k_bar
    line_f, inverse = _framed(ops, h, line, h_dag=h_dag), ops.lin((-1.0, s), one=1.0)
    del line
    line_f = ops.herm(ops.lin((1.0, line_f), (-2.0 * weight / edge, functional(ops, mine, t, n * n, mine[4]))))
    car_value = jnp.conj(s) * line_f
    k_bar_car = ops.herm(ops.mm(inverse, ops.mm(line_f, inverse)))
    del line_f, inverse
    out.update(
        rpa_value=rpa_value,
        car_value=car_value,
        k_bar_rpa=k_bar_rpa,
        k_bar_car=k_bar_car,
        pull_car=pull(ops, ops.lin((factor, k_bar_car)), t, n * n),
        s=s,
        carrier_pull=pull(ops, ops.lin((-2.0 * weight / edge, s)), t, n * n),
    )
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
    else:
        x_re, x_im, h, static, l_re, l_im = operands
        h_dag = _adj(ops, h)
    operands.clear()
    k_re = ops.lin((2.0 * g_s, _framed(ops, h, x_re, h_dag=h_dag)), (factor, static))
    k_im = ops.lin((2.0 * g_s, _framed(ops, h, x_im, h_dag=h_dag)))
    del x_re, x_im
    c, s = jnp.cos(angle), jnp.sin(angle)
    _, low_inv = ops.cholesky(ops.lin((c, k_re), (s, k_im), one=c))
    low_inv_dag = _adj(ops, low_inv)
    q_mat = ops.lin((c, k_im), (-s, k_re), one=-s)
    del k_re, k_im
    lq = ops.mm(low_inv, q_mat)
    del q_mat
    u = ops.herm(ops.mm(lq, low_inv_dag) if low_inv_dag is not None else ops.mm(lq, low_inv, tb="C"))
    del lq
    _, square_inv = ops.cholesky(ops.mm(u, u, c=ops.lin((0.0, u), one=1.0)))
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
