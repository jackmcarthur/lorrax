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
    w_a = ops.mm(a, w)
    aa, ba = ops.herm(ops.mm(w_a, a, tb="C")), ops.herm(ops.mm(w_a, b, tb="C"))
    p0 = ops.lin((2.0, ops.herm(w_a)), (-2.0 * nu2, ba))
    del w_a
    w_b = ops.mm(b, w)
    bb = ops.herm(ops.mm(w_b, b, tb="C"))
    p1 = ops.lin((2.0, ops.herm(w_b)), (-1.0, aa), (-nu2, bb))
    del w_b
    return [p0, p1, ops.lin((-2.0, ba)), ops.lin((-1.0, bb)), ops.lin((-nu2, aa))]


def _framed(ops: DenseOps, h, x):
    """A matrix between interpolation points as one between fields."""
    return ops.herm(ops.mm(ops.mm(h, x, ta="C"), h))


def tail_stage(ops: DenseOps, operands, *, edge, factor) -> dict:
    """What the omitted bands of one q need at every frequency.

    ``operands``: closure and stored moments (4 + 4) of the occupied states and ``h``; emptied.  ``trial``: moments
    fit to be inverted and their static value; ``t``: the vectors at ``nu = 0``; ``occupied``: the bare moments and
    their static value.
    """
    closure, stored, h = operands[:4], operands[4:8], operands[8]
    operands.clear()                                                # each is used once
    trial, regular, _, static = omitted_moments(ops, closure, stored, h, edge, factor=factor, return_static=True)
    t = ritz_vectors(ops, trial, 0.0)
    m = [ops.lin((1.0, a), (-sum(c * x**k for x, c in _REGULAR), regular)) for k, a in enumerate(trial)]
    return dict(trial=[*trial, static], t=list(t), occupied=[*m, functional(ops, m, t)])


def carrier_stage(ops: DenseOps, operands, *, edge) -> list:
    """The bare moments of the carriers and their static value; ``operands``: moments (4 + 4), ``h`` and ``t``."""
    closure, stored, (h, *t) = operands[:4], operands[4:8], operands[8:]
    operands.clear()
    m = [ops.herm(ops.lin((edge**-k, closure.pop(0)), (-(edge**-k), _framed(ops, h, stored.pop(0)))))
         for k in range(4)]
    return [*m, functional(ops, m, t)]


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
    operands.clear()                                                # on faces every matrix goes after its last use
    wings = rest.pop() if cell else None
    trial, occupied, rest = rest[:5], rest[5:10], rest[10:]
    n = nu / edge
    _, t = dynamic_value_and_vectors(ops, trial[:4], trial[4], n, need_value=False)
    k = ops.lin((2.0 * g_s, _framed(ops, h, x)),
                (factor, functional(ops, occupied, t, n * n, occupied[4])))
    del x
    # S = (1 + K)^-1 K, without the cancellation of 1 - (1 + K)^-1.
    low, y = _cho_solve_fwd(ops, ops.lin((1.0, k), one=1.0), k, return_factor=True)
    s = ops.herm(ops.tri_solve(low, y, trans="C"))
    del y
    out, mine = {}, []
    if rest:
        del k, low
        line, *mine = rest
        del rest
        line, inverse = _framed(ops, h, line), ops.lin((-1.0, s), one=1.0)
        if mine:
            line = ops.herm(ops.lin((1.0, line), (-2.0 * weight / edge, functional(ops, mine, t, n * n, mine[4]))))
        value = jnp.conj(s) * line if mine else -jnp.conj(inverse) * line
        k_bar = ops.herm(ops.mm(inverse, ops.mm(line, inverse)))
        del line, inverse
    else:
        logs = 2.0 * jnp.log(jnp.where(low != 0.0, jnp.abs(low), 1.0))   # NaN if 1 + K is not positive
        value = weight * (logs - k)
        del k, low, logs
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
    out.update(value=value, k_bar=k_bar, pull=pull(ops, ops.lin((factor, k_bar)), t, n * n))
    if mine:
        out.update(s=s, carrier_pull=pull(ops, ops.lin((-2.0 * weight / edge, s)), t, n * n))
    return out


def near_axis_stage(ops: DenseOps, operands, *, angle, factor, g_s) -> dict:
    """One point ``z`` next to the real axis, where ``K = K_R + i K_I`` with both parts Hermitian.

    ``operands``: stored ``X_R, X_I``, ``h``, the static value of the occupied set, stored ``L_R, L_I``.  The
    omitted bands lie far above ``|z|`` and answer as at zero frequency.  The numbers ``2x/(x^2 - z^2)`` have
    phases between 0 and ``2 angle < pi``, so ``exp(-i angle) (1 + K) = p + i q`` with ``p = l l^+`` positive, and
    with ``u = l^-1 q l^-+`` the inverse is ``l^-+ (1 - i u) (1 + u^2)^-1 l^-1``.
    """
    x_re, x_im, h, static, l_re, l_im = operands
    operands.clear()
    k_re = ops.lin((2.0 * g_s, _framed(ops, h, x_re)), (factor, static))
    k_im = ops.lin((2.0 * g_s, _framed(ops, h, x_im)))
    del x_re, x_im
    c, s = jnp.cos(angle), jnp.sin(angle)
    _, low_inv = ops.cholesky(ops.lin((c, k_re), (s, k_im), one=c))
    u = ops.herm(ops.mm(ops.mm(low_inv, ops.lin((c, k_im), (-s, k_re), one=-s)), low_inv, tb="C"))
    del k_re, k_im
    _, square_inv = ops.cholesky(ops.mm(u, u, c=ops.lin((0.0, u), one=1.0)))
    right = ops.mm(square_inv, ops.mm(square_inv, low_inv), ta="C")  # (1 + u^2)^-1 l^-1
    del square_inv
    a = ops.herm(ops.mm(low_inv, right, ta="C"))
    b = ops.herm(ops.mm(low_inv, ops.mm(u, right), ta="C", alpha=-1.0))
    del u, right, low_inv
    v_re, v_im = ops.lin((c, a), (s, b)), ops.lin((c, b), (-s, a))
    del a, b
    l_re, l_im = _framed(ops, h, l_re), _framed(ops, h, l_im)
    s_re, s_im = ops.lin((-1.0, v_re), one=1.0), ops.lin((-1.0, v_im))
    # (1+K)^-1 (L_R - i L_I) (1+K)^-1 = y_re + i y_im, both Hermitian.
    p_re = ops.mm(v_im, l_im, c=ops.mm(v_re, l_re))
    p_im = ops.mm(v_re, l_im, c=ops.mm(v_im, l_re), alpha=-1.0)
    y_re = ops.herm(ops.mm(p_im, v_im, c=ops.mm(p_re, v_re), alpha=-1.0))
    y_im = ops.herm(ops.mm(p_im, v_re, c=ops.mm(p_re, v_im)))
    return dict(value=jnp.conj(s_re) * l_re + jnp.conj(s_im) * l_im, s=[s_re, s_im],
                k_bar=[y_re, ops.lin((-1.0, y_im))], static_pull=ops.lin((factor, y_re)))
