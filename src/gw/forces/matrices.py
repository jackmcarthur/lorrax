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

import jax.numpy as jnp

from solvers.moment_tail import DenseOps, dynamic_value_and_vectors, ritz_vectors

from ..band_tail_algebra import _REGULAR, _cho_solve_fwd, omitted_moments
from .head import cell_slope


def functional(ops: DenseOps, m, t, nu2=0.0, static=None):
    """``F[m; t]`` at ``nu^2`` (over the edge squared); ``static`` is ``F[m; t_0]`` at ``nu = 0``."""
    (m0, m1, m2, m3), (a, b) = m[:4], t
    b00 = m1 if static is None else ops.lin((1.0, m1), (nu2, static))
    b01 = m2 if static is None else ops.lin((1.0, m2), (nu2, m0))
    b11 = m3 if static is None else ops.lin((1.0, m3), (nu2, m1))
    r0 = ops.mm(b01, b, c=ops.mm(b00, a))
    r1 = ops.mm(b11, b, c=ops.mm(b01, a))
    half = ops.mm(a, ops.lin((2.0, m0), (-1.0, r0)), ta="C")
    return ops.herm(ops.mm(b, ops.lin((2.0, m1), (-1.0, r1)), ta="C", c=half))


def pull(ops: DenseOps, w, t, nu2=0.0) -> list:
    """``[p0, p1, p2, p3, p_static]`` with ``Tr[w dF] = sum_k Tr[p_k dm_k] + Tr[p_static dstatic]``."""
    a, b = t
    aw, bw = ops.mm(a, w), ops.mm(b, w)
    aa, bb = ops.herm(ops.mm(aw, a, tb="C")), ops.herm(ops.mm(bw, b, tb="C"))
    ba = ops.herm(ops.mm(bw, a, tb="C"))
    return [ops.lin((2.0, ops.herm(aw)), (-2.0 * nu2, ba)),
            ops.lin((2.0, ops.herm(bw)), (-1.0, aa), (-nu2, bb)),
            ops.lin((-2.0, ba)), ops.lin((-1.0, bb)), ops.lin((-nu2, aa))]


def _framed(ops: DenseOps, h, x):
    """A matrix between interpolation points as one between fields."""
    return ops.herm(ops.mm(ops.mm(h, x, ta="C"), h))


def tail_stage(ops: DenseOps, operands, *, edge, factor) -> dict:
    """What the omitted bands of one q need at every frequency.

    ``operands``: closure and stored moments (4 + 4) of the occupied states, then of the carriers if there
    are any, and ``h``.  ``trial``: moments fit to be inverted and their static value; ``t``: the vectors at
    ``nu = 0``; ``sets``: per set of states the bare moments and their static value.
    """
    *lists, h = operands
    del operands
    trial, regular, _, static = omitted_moments(
        ops, lists[0:4], lists[4:8], h, edge, factor=factor, return_static=True)
    t = ritz_vectors(ops, trial, 0.0)
    sets = [[ops.lin((1.0, m), (-sum(c * x**k for x, c in _REGULAR), regular))
             for k, m in enumerate(trial)]]
    if len(lists) > 8:
        sets.append([ops.herm(ops.lin((edge**-k, lists[8 + k]), (-(edge**-k), _framed(ops, h, lists[12 + k]))))
                     for k in range(4)])
    return dict(trial=[*trial, static], t=list(t), sets=[[*m, functional(ops, m, t)] for m in sets])


def closing_stage(ops: DenseOps, operands) -> list:
    """The four matrices for the moments, that of the static value (``operands[4]``) worked in."""
    *p, static, t0, t1 = operands
    return [ops.lin((1.0, x), (1.0, y)) for x, y in zip(p, pull(ops, static, (t0, t1)))]


def frequency_stage(ops: DenseOps, operands, *cell, nu, weight, edge, factor, g_s, share=0.0,
                    logarithm: bool = True) -> dict:
    """One imaginary frequency (Ry).

    ``operands``: the stored bands' ``X`` between points, ``K = 2 g_s X + tail``; ``h``; ``trial`` (5) and the
    occupied set (5) of :func:`tail_stage`; for carriers the stored part of ``L`` and their set (5); for the
    attraction of electron and hole, which has no internal bands, ``L`` alone.

    ``value``: its diagonal sums to the integrand of ``E_c``, all its elements to ``Tr[S L]``, or to the attraction
    ``-Tr[(1 + K)^-1 L]``; ``k_bar``: ``dE = Tr[k_bar dK]``; ``pull``: :func:`pull` for the occupied set; ``s`` and
    ``carrier_pull``.

    ``cell``: the tables of :class:`gw.forces.head.Cell`, whose wings are then the last operand and whose energy has
    the weight ``share``.  ``fold`` is ``w^+ (1 + K)^-1 w``, ``potential`` ``h (1 + K)^-1 w``.
    """
    x, h, *rest = operands
    wings = rest.pop() if cell else None
    trial, occupied, rest = rest[:5], rest[5:10], rest[10:]
    n = nu / edge
    _, t = dynamic_value_and_vectors(ops, trial[:4], trial[4], n)
    k = ops.lin((2.0 * g_s, _framed(ops, h, x)),
                (factor, functional(ops, occupied, t, n * n, occupied[4])))
    # S = (1 + K)^-1 K, without the cancellation of 1 - (1 + K)^-1.
    low, y = _cho_solve_fwd(ops, ops.lin((1.0, k), one=1.0), k, return_factor=True)
    s = ops.herm(ops.tri_solve(low, y, trans="C"))
    out = {}
    if rest:
        l_stored, *mine = rest
        line, inverse = _framed(ops, h, l_stored), ops.lin((-1.0, s), one=1.0)
        value = -jnp.conj(inverse) * line
        if mine:
            line = ops.herm(ops.lin((1.0, line), (-2.0 * weight / edge, functional(ops, mine, t, n * n, mine[4]))))
            value = jnp.conj(s) * line
            out.update(s=s, carrier_pull=pull(ops, ops.lin((-2.0 * weight / edge, s)), t, n * n))
        k_bar = ops.herm(ops.mm(inverse, ops.mm(line, inverse)))
    else:
        logs = 2.0 * jnp.log(jnp.where(low != 0.0, jnp.abs(low), 1.0))   # NaN if 1 + K is not positive
        value = weight * (logs - k)
        k_bar = ops.lin((-weight, s))
    if cell:
        direct, nodes, dyads = cell
        w = ops.mm(h, wings, ta="C")
        screened = ops.lin((1.0, w), (-1.0, ops.mm(s, w)))
        fold, q = ops.mm(w, screened, ta="C"), direct.shape[0]
        a = direct.reshape(q, 3, 3) - 0.5 * (fold + jnp.conj(jnp.swapaxes(fold, 1, 2))).real[:, :3, :3]
        slope = cell_slope(a, nodes, dyads.reshape(q, -1, 3, 3), logarithm, jnp)[1]
        turned = jnp.einsum("qna,qab->qnb", screened, jnp.pad(slope, ((0, 0), *[(0, w.shape[2] - 3)] * 2)))
        k_bar = ops.lin((1.0, k_bar), (share, ops.herm(ops.mm(turned.astype(w.dtype), screened, tb="C"))))
        out.update(fold=fold, potential=ops.mm(h, screened))
    return dict(value=value, k_bar=k_bar, pull=pull(ops, ops.lin((factor, k_bar)), t, n * n), **out)


def near_axis_stage(ops: DenseOps, operands, *, angle, factor, g_s) -> dict:
    """One point ``z`` next to the real axis, where ``K = K_R + i K_I`` with both parts Hermitian.

    ``operands``: stored ``X_R, X_I``, ``h``, the static value of the occupied set, stored ``L_R, L_I``.  The
    omitted bands lie far above ``|z|`` and answer as at zero frequency.  The numbers ``2x/(x^2 - z^2)`` have
    phases between 0 and ``2 angle < pi``, so ``exp(-i angle) (1 + K) = p + i q`` with ``p = l l^+`` positive, and
    with ``u = l^-1 q l^-+`` the inverse is ``l^-+ (1 - i u) (1 + u^2)^-1 l^-1``.
    """
    x_re, x_im, h, static, l_re, l_im = operands
    k_re = ops.lin((2.0 * g_s, _framed(ops, h, x_re)), (factor, static))
    k_im = ops.lin((2.0 * g_s, _framed(ops, h, x_im)))
    l_re, l_im = _framed(ops, h, l_re), _framed(ops, h, l_im)
    c, s = jnp.cos(angle), jnp.sin(angle)
    _, low_inv = ops.cholesky(ops.lin((c, k_re), (s, k_im), one=c))
    u = ops.herm(ops.mm(ops.mm(low_inv, ops.lin((c, k_im), (-s, k_re), one=-s)), low_inv, tb="C"))
    _, square_inv = ops.cholesky(ops.mm(u, u, c=ops.lin((0.0, u), one=1.0)))
    even = ops.mm(square_inv, square_inv, ta="C")
    a = ops.herm(ops.mm(low_inv, ops.mm(even, low_inv), ta="C"))
    b = ops.herm(ops.mm(low_inv, ops.mm(ops.mm(u, even), low_inv), ta="C", alpha=-1.0))
    v_re, v_im = ops.lin((c, a), (s, b)), ops.lin((c, b), (-s, a))
    s_re, s_im = ops.lin((-1.0, v_re), one=1.0), ops.lin((-1.0, v_im))
    # (1+K)^-1 (L_R - i L_I) (1+K)^-1 = y_re + i y_im, both Hermitian.
    p_re = ops.mm(v_im, l_im, c=ops.mm(v_re, l_re))
    p_im = ops.mm(v_re, l_im, c=ops.mm(v_im, l_re), alpha=-1.0)
    y_re = ops.herm(ops.mm(p_im, v_im, c=ops.mm(p_re, v_re), alpha=-1.0))
    y_im = ops.herm(ops.mm(p_im, v_re, c=ops.mm(p_re, v_im)))
    return dict(value=jnp.conj(s_re) * l_re + jnp.conj(s_im) * l_im, s=[s_re, s_im],
                k_bar=[y_re, ops.lin((-1.0, y_im))], static_pull=ops.lin((factor, y_re)))
