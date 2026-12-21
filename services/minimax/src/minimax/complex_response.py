"""Response-bank exponential sums shared by groups of samples.

Scalar construction only: a stacked Hankel shift pencil chooses complex
Laplace times shared by every forward (z) and reverse (-conj z) pole of a
sample group; linear projection fits 1/(d-p) and 1/(d-p)^2 on those nodes.
No continuum certificate is claimed. Energies are Ry, times Ry^-1, slopes are
d/d(z^2).
"""
import math

import numpy as np
from scipy import linalg as la
from scipy.special import stdtrit

from .targets import (RESPONSE_MAX_KAPPA, RESPONSE_NODE_CAPACITY,
                      RESPONSE_RULE_CAPACITY)
from .uniform_rule import _cexp, _map_rows, _pinned_blas_threads

_RESPONSE_MAX_KAPPA = RESPONSE_MAX_KAPPA
# A group's pencil geometry is abandoned after this many more exponentials
# without a decade of accuracy; the next geometry, then a smaller group, is
# tried. A single sample keeps the full scan, so it never refuses earlier.
_STAGNATION_NODES = 24
_PROBE_COUNT = 2501
_RESONANCE_OFFSETS = np.linspace(-5., 5., 500)


def _cheb_rows(span, n=1400):
    return span/2*(1-np.cos(np.pi*(np.arange(n)+.5)/n))


def _eval_basis_d(d, times, origin, decay_rate):
    """Evaluate ``(exp(damp - (d-origin)*times), exp(damp))`` via row-blocked SIMD ``_cexp``."""
    damp = np.minimum(decay_rate * d, 0.)
    a = np.empty((d.size, times.size), np.complex128)

    def fill(i, j):
        a[i:j] = _cexp(damp[i:j, None] - (d[i:j, None] - origin) * times)

    _map_rows(fill, d.size, times.size)
    return a, np.exp(damp)


def _qr_apply_qh(a, rhs):
    """Compute ``(R, Q^H @ rhs)`` of economic QR via LAPACK ``geqrf`` + ``unmqr``/``ormqr``.

    Avoids explicitly forming ``Q`` (``zungqr``/``dorgqr``), matching
    ``q, r = la.qr(a, mode='economic'); q.conj().T @ rhs`` to ~1e-16 while
    eliminating ~half the FLOPs for tall-skinny matrices with a few RHS columns.
    Handles ``complex128``, ``float64``, ``m < n``, ``n == 0``, and 1D/2D ``rhs``.
    """
    m, n = a.shape
    k = min(m, n)
    rhs_1d = rhs.ndim == 1
    b_2d = rhs[:, None] if rhs_1d else rhs
    if k == 0:
        dt = np.result_type(a, b_2d)
        r_empty = np.empty((0, n), dtype=a.dtype)
        qtr_empty = np.empty((0, b_2d.shape[1]), dtype=dt)
        return r_empty, (qtr_empty[:, 0] if rhs_1d else qtr_empty)
    if np.iscomplexobj(a) or np.iscomplexobj(b_2d):
        a_in = np.asarray(a, dtype=np.complex128)
        b_in = np.asarray(b_2d, dtype=np.complex128)
        qr_f, tau, _w1, info = la.lapack.zgeqrf(a_in, overwrite_a=False)
        if info != 0:
            q, r_fb = la.qr(a_in, mode="economic", check_finite=False)
            qtr = q.conj().T @ b_in
            return r_fb, (qtr[:, 0] if rhs_1d else qtr)
        r = np.triu(qr_f[:k, :n])
        if b_in.shape[1] == 0:
            qtr = np.empty((k, 0), dtype=np.complex128)
            return r, (qtr[:, 0] if rhs_1d else qtr)
        _, w_q, info_q = la.lapack.zunmqr(
            "L", "C", qr_f[:, :k], tau, b_in, lwork=-1, overwrite_c=False
        )
        if info_q != 0:
            q, r_fb = la.qr(a_in, mode="economic", check_finite=False)
            qtr = q.conj().T @ b_in
            return r_fb, (qtr[:, 0] if rhs_1d else qtr)
        lwork = max(1, int(w_q[0].real))
        qty, _w2, info2 = la.lapack.zunmqr(
            "L", "C", qr_f[:, :k], tau, b_in, lwork=lwork, overwrite_c=False
        )
        if info2 != 0:
            q, r_fb = la.qr(a_in, mode="economic", check_finite=False)
            qtr = q.conj().T @ b_in
            return r_fb, (qtr[:, 0] if rhs_1d else qtr)
        qtr = qty[:k, :]
        return r, (qtr[:, 0] if rhs_1d else qtr)
    a_in = np.asarray(a, dtype=np.float64)
    b_in = np.asarray(b_2d, dtype=np.float64)
    qr_f, tau, _w1, info = la.lapack.dgeqrf(a_in, overwrite_a=False)
    if info != 0:
        q, r_fb = la.qr(a_in, mode="economic", check_finite=False)
        qtr = q.T @ b_in
        return r_fb, (qtr[:, 0] if rhs_1d else qtr)
    r = np.triu(qr_f[:k, :n])
    if b_in.shape[1] == 0:
        qtr = np.empty((k, 0), dtype=np.float64)
        return r, (qtr[:, 0] if rhs_1d else qtr)
    _, w_q, info_q = la.lapack.dormqr(
        "L", "T", qr_f[:, :k], tau, b_in, lwork=-1, overwrite_c=False
    )
    if info_q != 0:
        q, r_fb = la.qr(a_in, mode="economic", check_finite=False)
        qtr = q.T @ b_in
        return r_fb, (qtr[:, 0] if rhs_1d else qtr)
    lwork = max(1, int(w_q[0]))
    qty, _w2, info2 = la.lapack.dormqr(
        "L", "T", qr_f[:, :k], tau, b_in, lwork=lwork, overwrite_c=False
    )
    if info2 != 0:
        q, r_fb = la.qr(a_in, mode="economic", check_finite=False)
        qtr = q.T @ b_in
        return r_fb, (qtr[:, 0] if rhs_1d else qtr)
    qtr = qty[:k, :]
    return r, (qtr[:, 0] if rhs_1d else qtr)


def _project(lo, hi, pole, times, decay_rate=0., *, shared=None, tol=None, max_kappa=None):
    # Pin BLAS to 1 thread inside _project: tall-skinny 1900 x n QR and tiny
    # triangular solves regress 1.5-3.8x with OpenBLAS thread wakeups under
    # OPENBLAS_THREAD_TIMEOUT=1, and 1 thread makes summation order invariant.
    with _pinned_blas_threads(1):
        eta = abs(pole.imag)
        zp = (pole-lo)/eta
        origin = 0. if decay_rate else lo
        # Fit rows: 1400 Chebyshev points, or two per node above 700 nodes.  A
        # closed-form set of ~1640 nodes (ZnO crossing window) is nearly square on
        # 1400 + 500 rows and oscillates between them; n <= 700 is unchanged, bitwise.
        ncheb = max(1400, 2*np.size(times))

        # Precompute the pole-independent Chebyshev grid and its exponential basis
        # ONCE per candidate ``times`` across all poles of the group.
        if shared is not None and "cheb" in shared:
            d_cheb, a_cheb, w_cheb = shared["cheb"]
        else:
            d_cheb = np.unique(np.r_[lo, hi, lo + _cheb_rows(hi - lo, ncheb)])
            a_cheb, w_cheb = _eval_basis_d(d_cheb, times, origin, decay_rate)
            if shared is not None:
                shared["cheb"] = (d_cheb, a_cheb, w_cheb)

        d_loc = pole.real + eta * _RESONANCE_OFFSETS
        d_loc = d_loc[(d_loc >= lo) & (d_loc <= hi)]
        if d_loc.size:
            a_loc, w_loc = _eval_basis_d(d_loc, times, origin, decay_rate)
            d_all = np.concatenate((d_cheb, d_loc))
            _, keep = np.unique(d_all, return_index=True)
            d_x = d_all[keep]
            a_raw = np.vstack((a_cheb, a_loc))[keep]
            weight = np.concatenate((w_cheb, w_loc))[keep]
        else:
            d_x, a_raw, weight = d_cheb, a_cheb, w_cheb

        x = (d_x - lo) / eta
        f = 1.0 / (x - zp)
        inv_abs_f = 1.0 / np.abs(f)
        a = a_raw * inv_abs_f[:, None]
        scale = la.norm(a, axis=0)
        if np.any(scale == 0) or not np.isfinite(scale).all():
            return None
        a_scaled = a / scale
        rhs = (weight * inv_abs_f)[:, None] * np.column_stack((f, f * f))
        # Factor tall basis via Householder QR (zgeqrf) and apply Q^H directly to
        # the 2-column rhs (zunmqr) without materializing Q. Estimate the true
        # 1-norm reciprocal condition number of square R via O(n^2) LAPACK ztrcon
        # (unlike diag(R) ratio, this catches ill-conditioned triangular matrices
        # like Kahan forms). For rcond > 1e-9 every singular value lies far above
        # gelsd's 1e-14 cutoff, so solve_triangular and gelsd agree smoothly with
        # no cliff; otherwise solve the compact triangular system with gelsd SVD.
        r, qtr = _qr_apply_qh(a_scaled, rhs)
        if r.shape[0] == r.shape[1] and r.shape[0] > 0:
            rcond, info = la.lapack.ztrcon(r, norm="1", uplo="U")
        else:
            rcond, info = 0.0, -1
        if info == 0 and rcond > 1.0e-9:
            coeff = la.solve_triangular(r, qtr, check_finite=False) / scale[:, None]
        else:
            coeff = la.lstsq(r, qtr, cond=1e-14, lapack_driver='gelsd',
                             check_finite=False)[0] / scale[:, None]

        mass = np.sum(np.abs(coeff), axis=0)
        # Check x-grid residual first: x is a subset of probe, so error_probe >= err_x.
        # Skipping the _PROBE_COUNT probe on rejected candidates saves ~70% of exp() work.
        err_x = np.max(np.abs(a_raw @ coeff - weight[:, None] * np.column_stack((f, f * f))), axis=0)
        if tol is not None:
            s_err_x = float(np.max(err_x * [1.0, pole.imag / (2.0 * abs(pole))]))
            if not (s_err_x <= tol) or not np.isfinite(mass).all() or (
                    max_kappa is not None and mass[0] > max_kappa):
                return coeff / np.array([eta, eta * eta]), err_x, mass

        # Precompute the pole-independent uniform probe basis ONCE per candidate ``times``.
        if shared is not None and "unif" in shared:
            d_unif, a_unif, w_unif = shared["unif"]
        else:
            d_unif = np.linspace(lo, hi, _PROBE_COUNT)
            a_unif, w_unif = _eval_basis_d(d_unif, times, origin, decay_rate)
            if shared is not None:
                shared["unif"] = (d_unif, a_unif, w_unif)

        error = err_x.copy()
        start = 0
        for dd in np.array_split(d_unif, 16):
            stop = start + dd.size
            exact = 1.0 / ((dd - lo) / eta - zp)
            error = np.maximum(
                error,
                np.max(np.abs(a_unif[start:stop] @ coeff
                              - w_unif[start:stop, None] * np.column_stack((exact, exact * exact))),
                       axis=0))
            start = stop
        return coeff / np.array([eta, eta*eta]), error, mass


def _poles(z):
    """Forward poles z and reverse poles -conj(z), all in the upper half plane.

    One Green-pair evaluation A(t) serves both orientations: the reverse
    product at time conj(t) is conj(A(t)). An imaginary-axis sample is its own
    reverse pole, so it contributes one pole, not two.
    """
    poles = []
    for p in np.asarray(z, dtype=np.complex128):
        for q in (p, -p.conjugate()):
            if not any(abs(q - r) <= 1e-12*abs(q) for r in poles):
                poles.append(q)
    return np.asarray(poles)


def _fits(lo, hi, poles, times, tol, decay_rate, order=None, max_kappa=_RESPONSE_MAX_KAPPA):
    """Project every pole on shared times; stop at the first rejected pole.

    ``order`` is a caller-owned list of pole indices; a rejected pole moves to
    its front, so the next candidate is tested on the hardest pole first.
    """
    return _fits_mass(lo, hi, poles, times, tol, decay_rate, order, max_kappa)[:3]


def _fits_mass(lo, hi, poles, times, tol, decay_rate, order=None, max_kappa=_RESPONSE_MAX_KAPPA):
    """:func:`_fits` and the coefficient mass of the rejected pole (nan when accepted or unfitted).

    ``max_kappa`` is the coefficient-mass gate (default the bank's ``_RESPONSE_MAX_KAPPA``).
    """
    order = list(range(len(poles))) if order is None else order
    fits = [None]*len(poles)
    worst = 0.
    shared = {}
    for position, index in enumerate(list(order)):
        pole = poles[index]
        fit = _project(lo, hi, pole, times, decay_rate,
                       shared=shared, tol=tol, max_kappa=max_kappa)
        error = np.inf if fit is None else float(np.max(fit[1]*[1., pole.imag/(2*abs(pole))]))
        mass_rejected = fit is not None and error <= tol and fit[2][0] > max_kappa
        if fit is None or not error <= tol or not np.isfinite(fit[2]).all() or mass_rejected:
            order.insert(0, order.pop(position))
            return None, error, bool(mass_rejected), (np.nan if fit is None else float(fit[2][0]))
        worst = max(worst, error)
        fits[index] = fit
    return fits, worst, False, np.nan


def _pencil(lo, hi, poles, tol, decay_rate):
    """(eta, scaled poles, window, sample count) of a group's shift pencil.

    The window is in units of the narrowest pole height and reaches 8x the
    farthest pole, so one narrow and one far pole set the size together.
    """
    eta = float(poles.imag.min())
    origin = 0. if decay_rate else lo
    span = max(abs(lo), abs(hi))/eta if decay_rate else (hi-lo)/eta
    zps = (poles-origin)/eta
    geometry = max(span, 8*max(float(zps.real.max()), 0.))
    # Resolve the reciprocal and its square before taking the shift pencil:
    # principal-log modes stop at pi/step; their tails decay as t*exp(-t).
    horizon = -np.log(tol) + np.log(-np.log(tol)) + 6.
    size = max(800, int(np.ceil((geometry + 16.)*horizon/(2*np.pi))))
    return eta, zps, geometry, size


def _shared_times(lo, hi, poles, tol, previous=None, decay_rate=0., patience=None, pencil=None,
                  capacity=RESPONSE_RULE_CAPACITY, max_kappa=_RESPONSE_MAX_KAPPA, joint=False):
    """Complex times shared by every pole, or None.

    A stacked (multi-channel) Hankel shift pencil: each pole contributes the
    Hankel matrix of 1/(x - z_p) sampled at the group's finest scale; their
    common row space holds the shared exponentials. Coefficients are then the
    per-pole linear projection of the single-pole construction, with the same
    sampled-error and coefficient-mass acceptance.  ``capacity`` is the host
    pencil's rank (the largest node count scanned) and ``max_kappa`` the mass
    gate; the defaults are the bank's.
    """
    order = list(range(len(poles)))
    if previous is not None and len(previous):
        fits, _, _ = _fits(lo, hi, poles, previous, tol, decay_rate, order, max_kappa)
        if fits is not None:
            return previous, fits
    scan_options = dict(max_kappa=max_kappa)
    joint = joint and len(poles) >= 8
    if joint:
        from .response_projection import project, trim
        scan_options['project'] = project
    eta, zps, geometry, size = _pencil(lo, hi, poles, tol, decay_rate)
    columns = _pencil_columns(size, len(zps))
    steps = [(padding, (geometry+padding)/(2*size)) for padding, _ in _GEOMETRIES]
    # Each geometry's pencil depends on its padding only, never on a decision,
    # so a source may build the next one while this one is scanned.
    source = (host_pencils(zps, size, columns, steps, rank=capacity) if pencil is None
              else pencil(zps, size, columns, steps))
    try:
        for g, ((_, flatten), (_, step), (s, shift)) in enumerate(zip(_GEOMETRIES, steps, source)):
            start = list(order)
            got = _scan(lo, hi, poles, tol, decay_rate, patience, order, eta, step, flatten, s, shift,
                        **scan_options)
            if got is not None and pencil is not None and not _resolved(pencil, s, got[2], size=size):
                # The source cannot resolve the accepted count's smallest
                # singular value: the geometry is decided on the reference
                # pencil, rebuilt and scanned again from the same pole order.
                # The accepted node set is then the reference's own (bitwise,
                # when the source's earlier decisions match); a rejection
                # there is the reference's, and the scan goes on.
                order[:] = start
                s, shift = next(host_pencils(zps, size, columns, steps[g:g+1], rank=capacity))
                got = _scan(lo, hi, poles, tol, decay_rate, patience, order, eta, step, flatten, s, shift,
                            **scan_options)
            if got is not None:
                if joint:
                    return trim(lo, hi, poles, *got[:2], tol, decay_rate, max_kappa)
                return got[:2]
    finally:
        source.close()
    return None


#: Relative singular-value threshold for skipping host pencil finalization.
#: Set to ``0.0`` so any nonzero-error source (including GPU ``DevicePencils``
#: with ``sigma_error = 8 eps``) always finalizes accepted geometries on
#: deterministic CPU :func:`host_pencils` under pinned BLAS threads. That
#: eliminates 1e-15 -> 1e-5 GPU perturbation amplification when ``s[n-1]/s[0]``
#: sits near ``1e-12`` and guarantees bit-identical ``coefficient_mass``.
_SOURCE_SIGMA_RTOL = 0.0


def _resolved(pencil, s, n, size=None):
    """True only when ``pencil`` declares zero singular-value error (exact reference).

    When ``size`` is supplied and ``pencil`` exposes ``sigma_error_for_size(size)``
    (e.g. ``DevicePencils`` returning ``0.0`` when ``size`` already ran on exact
    host SciPy LAPACK), that size-specific error floor is used so host-computed
    pencils are not rebuilt a second time.
    """
    err_for_size = getattr(pencil, "sigma_error_for_size", None)
    if size is not None and callable(err_for_size):
        error = err_for_size(size)
    else:
        error = getattr(pencil, "sigma_error", None)
    return error is not None and error == 0.0 and error * s[0] <= _SOURCE_SIGMA_RTOL * s[n - 1]


#: (padding, flattening) of the proposal geometries, scanned in order.
# A short interval ending near the resonance gives growing modes. Extend
# only the proposal geometry; fit/check the physical interval.
_GEOMETRIES = ((0., 1.), (2., .9), (4., .9), (8., 1.), (10., 1.), (16., .9))


def _pencil_columns(size, npoles):
    """Column subset of each pole's Hankel block.

    The shared exponentials live in the ROW space (index i). A column subset
    dense near j=0, where 1/(x-z_p) varies fastest, and geometric beyond spans
    it; the stack stays ~2*size wide for any group.
    """
    ids = np.arange(size)
    width = max(32, 2*size//npoles)
    return np.unique(np.r_[ids[:16], np.round(np.geomspace(16, size-1, width)).astype(int)])


def host_pencils(zps, size, columns, steps, rank=RESPONSE_RULE_CAPACITY):
    """The reference shift pencils, one ``(s, shift)`` per ``(padding, step)``, lazily.

    Pole p's block is ``B_p[i, c] = 1/(-padding + (i + columns[c])*step - zp)``
    over ``i < size``, scaled to unit Frobenius norm, and its shifted block is
    the same scale over ``base + step``. The stack ``H = [B_1 .. B_P]`` is
    factored through its tall adjoint, ``H = R^H Q^H``, and the SVD of the
    small ``R^H = U S W^H`` gives H's singular triplets at QR cost. ``s`` holds
    the singular values in descending order (at least ``rank``) and ``shift``
    is the ``rank x rank`` projection ``U_r^H [shifted] Q W_r``, ``rank =
    min(rank, len(s))`` (``rank`` defaults to ``RESPONSE_RULE_CAPACITY``).

    This is the contract of the ``pencil`` argument of
    :class:`ResponseGroupTree`: a source with the same signature (a generator
    of the same pairs) may compute them anywhere; :func:`_shared_times` reads
    nothing else of a geometry. Host scipy at the pinned BLAS thread count.
    """
    ids = np.arange(size, dtype=np.float64)
    cols = np.asarray(columns, dtype=np.float64)
    # Keep multi-threaded BLAS only for genuinely large host pencils (size >= 512),
    # and ALWAYS exit the multi-thread context before yielding so the caller's
    # _scan / _project runs at 1 BLAS thread (zero OpenBLAS futex_wait thrashing).
    blas_threads = 1 if int(size) < 512 else None
    for padding, step in steps:
        with _pinned_blas_threads(blas_threads):
            base = -padding + (ids[:, None] + cols[None, :]) * step
            blocks, shifted = [], []
            for zp in zps:
                block = 1 / (base - zp)
                scale = 1 / la.norm(block)
                blocks.append(scale * block)
                shifted.append(scale / (base + step - zp))
            # The stack is size x (poles*columns). Factor its tall adjoint once,
            # H = R^H Q^H, and take the SVD of the small R^H: the same singular
            # triplets as a direct SVD of the wide stack, at QR cost.
            q, r = la.qr(np.hstack(blocks).conj().T, mode="economic", check_finite=False)
            u, s, wh = la.svd(r.conj().T, check_finite=False)
            rk = min(int(rank), len(s))
            out = (s, u[:, :rk].conj().T @ (np.hstack(shifted) @ q) @ wh[:rk].conj().T)
        yield out


#: The abandon test of a geometry's scan (:func:`_abandoned`). log10(sampled
#: error / tol) is near-linear in the candidate index, so a least-squares line
#: through the last ``_ABANDON_WINDOW`` candidates forecasts the scan's own end;
#: the geometry is abandoned when the one-sided Student-t prediction bound of
#: that line at the pencil's last candidate stays above the tolerance, at
#: confidence 1 - ``_ABANDON_ALPHA``/(candidates) per test (Bonferroni over the
#: tests one scan can make: a 1 % chance per geometry that the forecast
#: abandons a scan whose line would reach the tolerance). The interval comes
#: from the line's own residuals and widens with few points, so no minimum
#: candidate count is set: a short or scattered history never abandons.
#: The coefficient mass is not forecast: it rises ~1 decade per candidate and
#: drops near convergence, so its line overshoots the mass gate by up to 2.8
#: decades on geometries that accept (hsuite bisp_sc, sp_export traces).
#: Validated by exact replay of every tried node of five trees (Fe V2 88 nodes,
#: hsuite sp_export, bisp_sc, Na SC iterations 0 and 1, 43 nodes each): no
#: accepting geometry abandoned, closest bound 2.06 decades above it (Fe).
_ABANDON_WINDOW, _ABANDON_ALPHA = 8, 0.01
#: Stagnation threshold of the forecast line, in units of its rounding: each
#: log error e_i is known to eps*|e_i|, which moves the least-squares slope by at
#: most eps*max|e|*sum|k_i - kbar|/Sxx; a slope within this many such units of
#: zero is no descent. 16 covers the fit's own rounding (a few eps) with margin.
#: Fe V2 and hsuite trace replay (6298 tests): smallest |slope| 3.4e-6 decades
#: per candidate, ~8 orders above it; decisions and abandon ledger unchanged.
_ABANDON_SLOPE_ROUNDING = 16


def _abandoned(history, last):
    """True when the forecast of ``history`` [(k, log10 err/tol)] cannot reach the tolerance by ``last``.

    ``last`` is the index of the geometry's last candidate. The line is the
    least-squares fit in closed form, in correctly rounded arithmetic
    (:func:`math.fsum` and IEEE basic operations), so its bits do not depend
    on the BLAS/LAPACK build. A slope that does not clear the rounding of its
    own inputs (:data:`_ABANDON_SLOPE_ROUNDING`) is no descent: stagnation,
    the patience rule's call, whatever sign rounding gave it.
    """
    points = [(float(k), float(e)) for k, e in history[-_ABANDON_WINDOW:] if math.isfinite(e)]
    n = len(points)
    if n < 3 or points[-1][0] >= last:
        return False
    kbar = math.fsum(k for k, _ in points)/n
    ebar = math.fsum(e for _, e in points)/n
    dk = [k - kbar for k, _ in points]
    sxx = math.fsum(d*d for d in dk)
    slope = math.fsum(d*(e - ebar) for d, (_, e) in zip(dk, points))/sxx
    resolution = (_ABANDON_SLOPE_ROUNDING*np.finfo(np.float64).eps*max(abs(e) for _, e in points)
                  *math.fsum(abs(d) for d in dk)/sxx)
    if slope >= -resolution:
        return False                      # stagnation: the patience rule's call
    spread = math.sqrt(math.fsum((e - ebar - slope*d)**2 for d, (_, e) in zip(dk, points))/(n - 2))
    t = float(stdtrit(n - 2, 1 - _ABANDON_ALPHA/(last + 1)))
    width = t*spread*math.sqrt(1 + 1/n + (last - kbar)**2/sxx)
    return ebar + slope*(last - kbar) - width > 0


def _scan(lo, hi, poles, tol, decay_rate, patience, order, eta, step, flatten, s, shift, abandon=True,
          max_kappa=_RESPONSE_MAX_KAPPA, project=None):
    """Node counts n = 8, 12, ... of one geometry's pencil: ``(times, fits, n)`` or None.

    ``abandon``: apply :func:`_abandoned` after each rejected candidate.
    """
    best, best_n = np.inf, 0
    counts = range(8, len(shift) + 1, 4)
    history = []
    fit = _fits_mass if project is None else project
    # Pin BLAS to 1 thread across small eigvals(n x n) and _project(1900 x n):
    # avoids 1.5-3.8x OpenBLAS futex_wait thrashing under OPENBLAS_THREAD_TIMEOUT=1
    # and keeps floating-point summation deterministic across thread counts.
    with _pinned_blas_threads(1):
        for n in counts:
            roots = la.eigvals(shift[:n, :n]/np.sqrt(s[:n, None]*s[None, :n]),
                              check_finite=False)
            with np.errstate(divide='ignore', invalid='ignore'):
                t = -np.log(roots)/step
            if not np.isfinite(t).all() or np.any(t.real < 0):
                continue
            times = (flatten*t.real+1j*t.imag)/eta
            if decay_rate:
                times = times[times.real <= decay_rate]
            if not len(times):
                continue
            fits, error, mass_rejected, mass = fit(lo, hi, poles, times, tol, decay_rate, order, max_kappa)
            if fits is not None:
                return times, fits, n
            if mass_rejected:
                return None  # Try the next padding/flattening geometry, not more cancelling terms.
            if error < best/10:
                best, best_n = error, n
            elif patience is not None and n - best_n >= patience:
                return None  # No decade of accuracy in this many more exponentials.
            with np.errstate(divide='ignore', invalid='ignore'):
                history.append((len(history), np.log10(error/tol)))
            if abandon and _abandoned(history, len(counts) - 1):
                return None  # Forecast: the tolerance lies past the pencil's last count.
    return None


def _imaginary_times(lo, hi, poles, tol, decay_rate, capacity, max_kappa=_RESPONSE_MAX_KAPPA):
    """Closed-form times on the imaginary axis shared by every pole, or None.

    The pencil's decaying nodes (Re t > 0) must carry a pole at Re z with
    coefficients ~exp(Re t * (Re z - reference)): far up the interval the
    coefficient-mass gate refuses every geometry (Si 4^3, 44.8 + 2.6i eV in a
    0.69-52.5 eV interval: 5.2e3 at best). For Im z > 0,
    1/(x - z) = i int_0^inf exp(-i (x - z) s) ds, so nodes t = i s (Re t = 0:
    no decay, no growth, inside every decay_rate bound) carry coefficients
    bounded by the quadrature weights, mass O(1) wherever Re z lies. The
    integral is cut at S = horizon (in 1/eta, tail exp(-S) < tol), and n
    Gauss-Legendre nodes resolve the phase across the interval width W = (hi -
    lo)/eta: n = W*S/4. The coefficients come from the same projection and
    acceptance as the pencil's. None when n exceeds ``capacity``.
    """
    eta = float(poles.imag.min())
    horizon = -np.log(tol) + np.log(-np.log(tol)) + 6.
    n = int(np.ceil((hi-lo)/eta*horizon/4))
    if n > capacity:
        return None
    u, _ = np.polynomial.legendre.leggauss(n)
    times = 1j*horizon*(u+1)/(2*eta)
    fits, _, _ = _fits(lo, hi, poles, times, tol, decay_rate, max_kappa=max_kappa)
    return None if fits is None else (times, fits)


#: At most this many closed-form panels (:func:`_imaginary_panels`) for one sample.
RESPONSE_PANEL_LIMIT = 16


def _sampled(lo, hi, pole, times, coeff, decay_rate):
    """Sampled error and mass of given coefficients of 1/(d-p) and 1/(d-p)^2.

    :func:`_project`'s probe, basis and units (errors of eta/(d-p) and
    eta^2/(d-p)^2, mass of the eta-scaled coefficients), for coefficients that
    are not a projection.
    """
    eta = abs(pole.imag)
    span, zp = (hi-lo)/eta, (pole-lo)/eta
    x = np.unique(np.r_[0., span, _cheb_rows(span), zp.real+_RESONANCE_OFFSETS])
    x = x[(x >= 0) & (x <= span)]
    probe = np.unique(np.r_[x, np.linspace(0, span, _PROBE_COUNT)])
    origin = 0. if decay_rate else lo
    scaled = coeff*np.array([eta, eta*eta])
    error = np.zeros(2)
    for xx in np.array_split(probe, 16):
        d = lo + eta*xx
        damp = np.minimum(decay_rate*d, 0.)
        a = np.exp(damp[:, None] - (d[:, None]-origin)*times)
        exact = 1/(xx-zp)
        error = np.maximum(error, np.max(abs(a@scaled - np.exp(damp)[:, None]
                                             * np.column_stack((exact, exact*exact))), axis=0))
    return error, np.sum(abs(scaled), axis=0)


def _imaginary_panels(lo, hi, poles, tol, decay_rate, capacity, limit=RESPONSE_PANEL_LIMIT):
    """The closed-form imaginary-axis set of :func:`_imaginary_times` in panels, or None.

    For Im p > 0, 1/(d-p) = i int_0^inf exp(i(p-o)s) exp(-i(d-o)s) ds (o the
    rule's origin), cut at S = horizon/eta.  Composite Gauss-Legendre on k
    equal panels of [0, S] with n = W*S/4 nodes in all (W = (hi-lo)/eta, the
    count of :func:`_imaginary_times`), each panel at most ``capacity`` nodes.
    The coefficients are the quadrature's own, i w_j exp(i(p-o)s_j) for
    1/(d-p) and -w_j s_j exp(i(p-o)s_j) for 1/(d-p)^2, not a projection: each
    panel is one rule on its own nodes and the panels' contributions add.
    Accepted as a projection is (sampled error, coefficient mass).  Returns
    ``(times per panel, fits per pole on all nodes)`` or None (more than
    ``limit`` panels, or not accepted).
    """
    eta = float(poles.imag.min())
    horizon = -np.log(tol) + np.log(-np.log(tol)) + 6.
    n = int(np.ceil((hi-lo)/eta*horizon/4))
    k = -(-n // int(capacity))
    if k > limit:
        return None
    m = -(-n // k)
    u, w = np.polynomial.legendre.leggauss(m)
    length = horizon/eta/k
    s = np.concatenate([length*(j + (u+1)/2) for j in range(k)])
    ws = np.tile(w*length/2, k)
    times = 1j*s
    origin = 0. if decay_rate else lo
    fits = []
    for pole in poles:
        phase = np.exp(1j*(pole-origin)*s)
        coeff = np.column_stack((1j*ws*phase, -ws*s*phase))
        error, mass = _sampled(lo, hi, pole, times, coeff, decay_rate)
        if (not np.isfinite(error).all() or float(np.max(error*[1., pole.imag/(2*abs(pole))])) > tol
                or not mass[0] <= _RESPONSE_MAX_KAPPA):
            return None
        fits.append((coeff, error, mass))
    return [times[j*m:(j+1)*m] for j in range(k)], fits


def response_imaginary_rule(lo_ry, hi_ry, z_ry, *, rel_tol=1e-8, node_capacity=RESPONSE_NODE_CAPACITY,
                            max_kappa=_RESPONSE_MAX_KAPPA):
    """The closed-form imaginary-time rule of every pole of ``z_ry`` on one shared node set, or None.

    :func:`_imaginary_times` on the forward and reverse poles of ``z_ry`` (:func:`_poles`) over the
    transition interval [lo_ry, hi_ry] (Ry): t = i s, Gauss-Legendre in s on [0, horizon/eta],
    n = ceil((hi - lo)/eta * horizon/4) nodes; the coefficients are the projection and acceptance of the
    pencil groups (sampled error at rel_tol/2 per pole, coefficient-mass gate ``max_kappa``).  Returned
    as :func:`_rule` rows (``t`` padded to ``node_capacity``, forward/reverse value and d/d(z^2) rows,
    ``sampled_error``, ``coefficient_mass``) with ``reference_ry = lo_ry``, the projections' origin.
    None when n exceeds ``node_capacity`` or a pole fails the acceptance.  The rule of a group whose
    poles sit inside its interval, where the shift pencils' decaying nodes cannot carry them
    (``ResponseGroupTree._attempt`` uses the same set as its fallback).
    """
    lo, hi = float(lo_ry), float(hi_ry)
    z = np.asarray(z_ry, dtype=np.complex128).reshape(-1)
    if (not z.size or not np.isfinite([lo, hi, rel_tol]).all() or not np.isfinite(z).all() or hi <= lo
            or np.any(z.imag <= 0) or not 1e-13 <= rel_tol < .1 or int(node_capacity) < 8):
        raise ValueError('invalid response frequency/domain/tolerance/capacity')
    poles = _poles(z)
    got = _imaginary_times(lo, hi, poles, rel_tol/2, 0., int(node_capacity), max_kappa)
    if got is None:
        return None
    return dict(_rule(z, [(got[0], poles, got[1])], int(node_capacity)), reference_ry=lo)


def _rule(z, sets, node_capacity=RESPONSE_NODE_CAPACITY):
    """Scatter pole fits on node sets into forward and reverse sample rows.

    ``sets`` is a list of (times, poles, fits). A node t is one Green pair
    A(t): forward rows fit 1/(d-z) on t; reverse rows, evaluated at conj(t)
    from conj(A(t)), fit 1/(d+z) as the conjugate of the -conj(z) fit on t.
    A set without a sample's pole contributes zero weight to that row.
    """
    times = np.concatenate([t for t, _, _ in sets])
    count = len(times)
    t = np.zeros(node_capacity, complex)
    t[:count] = times
    shape = (len(z), 2, node_capacity)
    value, derivative = np.zeros(shape, complex), np.zeros(shape, complex)
    errors, mass = np.zeros((len(z), 2, 2)), np.zeros((len(z), 2, 2))
    for j, point in enumerate(z):
        start = 0
        for set_times, poles, fits in sets:
            stop = start + len(set_times)
            for side, pole in enumerate((point, -point.conjugate())):
                match = np.flatnonzero(abs(poles - pole) <= 1e-12*abs(pole))
                if not match.size:
                    continue
                coefficient, fit_error = fits[int(match[0])][:2]
                if side:
                    coefficient = np.conj(coefficient)
                value[j, side, start:stop] = coefficient[:, 0]
                derivative[j, side, start:stop] = (1 if side == 0 else -1)*coefficient[:, 1]/(2*point)
                errors[j, side] = [fit_error[0], fit_error[1]*abs(point.imag/(2*point))]
            start = stop
        for side in (0, 1):
            mass[j, side] = [point.imag*np.sum(abs(value[j, side])),
                             point.imag**3*np.sum(abs(derivative[j, side]))]
    return dict(t=t, value=value, derivative=derivative, count=count,
                sampled_error=errors, coefficient_mass=mass)


def response_group_rules(lo_ry, hi_ry, z_ry, *, rel_tol=1e-8, previous=None,
                         decay_rate=0., pencil=None, panels=False, capacity=None,
                         max_kappa=None):
    """Shared complex-time rules for a group of response samples.

    Built at the Sigma rule builder's pinned BLAS thread count: the Hankel
    QR/SVD, eigvals and least squares sum in a thread-count dependent order,
    and a different order picks different node times (Fe 4^3 map-1 group:
    one node count, three time digests at 8, 16 and 32 threads, P2-S
    2026-09-25). The tangential W poles inherit these rules.

    Every node t is ONE Green-pair evaluation A(t): forward rows use the
    exponential exp[-(d-reference_ry)*t] and fit 1/(d-z); reverse rows use
    conj(A(t)), i.e. the exponential at conj(t), and fit 1/(d+z). A group
    whose pencil fit fails takes the closed-form imaginary-axis set
    (``_imaginary_times``) when that fits the pencil's capacity, else is split
    in halves, down to single samples; a group whose pencil is wider than both
    halves' is split without a try.
    A successful shared rule can use more nodes than one member would need
    alone; its Green-pair evaluations serve all members of the group.

    Returns a list of rules. Each has ``members`` (indices into ``z_ry``),
    ``t[RESPONSE_NODE_CAPACITY]``, ``value``/``derivative`` of shape
    ``[members, 2 (forward, reverse), RESPONSE_NODE_CAPACITY]`` (value and
    d/d(z^2)), ``count``, ``sampled_error`` and ``coefficient_mass``
    ``[members, 2, 2]``, and ``reference_ry``. ``previous`` is a list of
    earlier rules; one with the same member set (any order) is tried first. A positive
    decay_rate bounds occupation products by min(1,exp(decay_rate*d)); errors
    then use that envelope and 0<=Re(t)<=decay_rate. Bounds are sampled, not
    proven.

    The serial walk of :class:`ResponseGroupTree`; a caller with idle
    processes evaluates the tree's attempts there and passes them to
    :meth:`ResponseGroupTree.rules` for the same bytes.

    ``pencil`` is the source of each geometry's shift pencil (the contract of
    :func:`host_pencils`, the default). Only the pencil's arithmetic moves
    with it: every acceptance decision, tolerance and group stays here, on
    the host. A geometry that accepts on another source is rebuilt on
    :func:`host_pencils` and scanned again, so an accepted node set is the
    reference's own; only rejections are decided on the source's rounding.

    ``panels`` (off by default; the TD refit's chi0 blocks): a single sample
    whose pencil and closed-form set both fail takes the closed-form set in
    panels of at most ``RESPONSE_NODE_CAPACITY`` nodes (:func:`_imaginary_panels`):
    several rules with the same member, whose contributions the caller adds.

    ``capacity`` (default ``RESPONSE_RULE_CAPACITY``) is the largest node count
    of one shared set (the host pencil's rank; ``t`` and the rows are padded to
    ``2 * capacity``) and ``max_kappa`` (default ``_RESPONSE_MAX_KAPPA``) the
    coefficient-mass gate. Every other acceptance test is unchanged; a
    non-default capacity needs the host pencils (``pencil=None``).
    """
    return ResponseGroupTree(lo_ry, hi_ry, z_ry, rel_tol=rel_tol, previous=previous,
                             decay_rate=decay_rate, pencil=pencil, panels=panels,
                             capacity=capacity, max_kappa=max_kappa).rules()


class ResponseGroupTree:
    """The halving tree of :func:`response_group_rules`, one node per member set.

    A node is a tuple of indices into ``z_ry``; its children are its two
    halves. ``attempt(node)`` is the node's whole-group construction (shared
    pencil, else the imaginary-axis set; for one sample also the separate
    forward/reverse sets) and is a pure function of the node on one machine
    class at the pinned BLAS thread count, so it may run on any process. The
    serial walk builds a node whole when its attempt succeeds and its halves
    otherwise; ``rules(attempts)`` takes attempts evaluated elsewhere, keyed by
    node, and computes any it is not given. A one-sample attempt never returns
    None: it returns its rule or raises the refusal. ``pencil`` is the shift
    pencils' source (:func:`response_group_rules`); with a device source an
    attempt is a pure function of its node on one device class instead.
    """

    def __init__(self, lo_ry, hi_ry, z_ry, *, rel_tol=1e-8, previous=None, decay_rate=0.,
                 pencil=None, panels=False, capacity=None, max_kappa=None, causal_packets=False,
                 share_line=False):
        lo, hi = float(lo_ry), float(hi_ry)
        z = np.asarray(z_ry, dtype=np.complex128).reshape(-1)
        if (not z.size or not np.isfinite([lo, hi, rel_tol, decay_rate]).all()
                or not np.isfinite(z).all() or decay_rate < 0 or hi <= lo
                or np.any(z.imag <= 0) or not 1e-13 <= rel_tol < .1):
            raise ValueError('invalid response frequency/domain/tolerance')
        self.lo, self.hi, self.z, self.rel_tol, self.decay_rate = lo, hi, z, rel_tol, decay_rate
        self.pencil, self.panels = pencil, bool(panels)
        # The bank's capacity and mass gate unless a caller sets its own
        # (response_group_rules); the device pencils serve the bank's rank only.
        self.capacity = RESPONSE_RULE_CAPACITY if capacity is None else int(capacity)
        self.max_kappa = _RESPONSE_MAX_KAPPA if max_kappa is None else float(max_kappa)
        if self.capacity < 8 or not np.isfinite(self.max_kappa) or self.max_kappa <= 0:
            raise ValueError('invalid response rule capacity/mass gate')
        if pencil is not None and self.capacity != RESPONSE_RULE_CAPACITY:
            raise ValueError('a device pencil source serves RESPONSE_RULE_CAPACITY only; '
                             'a custom capacity builds on the host pencils')
        # The bank's defaults keep the bank's calls exactly (no extra arguments).
        self._tuned = ((self.capacity, self.max_kappa) != (RESPONSE_RULE_CAPACITY, _RESPONSE_MAX_KAPPA))
        if self.panels and self._tuned:
            raise ValueError('closed-form panels serve the bank capacity and mass gate only')
        self.reference = 0. if decay_rate else lo
        self.root = tuple(range(len(z)))
        self._anchor_width = 0 if causal_packets and not (self._tuned or self.panels) else None
        self._line_rule = None
        if share_line and self._anchor_width == 0 and lo > 0 and not decay_rate:
            from .response_projection import share_line_times
            with _pinned_blas_threads(1):
                self._line_rule = share_line_times(z, lo, hi, rel_tol, self.capacity, self.max_kappa)
        self._packet_rules = {}
        self._split_fallback = {}
        self._old = {frozenset(rule["members"]): rule["t"][:rule["count"]]
                     for rule in (previous or ())}

    def size(self, members):
        """Shift-pencil sample count of a node (its attempt costs ~size^3 per geometry)."""
        return _pencil(self.lo, self.hi, _poles(self.z[list(members)]), self.rel_tol/2,
                       self.decay_rate)[3]

    def pencil_shapes(self, members):
        """``(size, poles, columns)`` of every shift pencil an attempt on the node may build.

        The group's stacked pencil and, for one sample, each pole's own (its
        separate-sets fallback). A device pencil source compiles these ahead.
        """
        poles = _poles(self.z[list(members)])
        out = []
        for ps in [poles] + ([poles[i:i+1] for i in range(len(poles))] if len(members) == 1 else []):
            size = _pencil(self.lo, self.hi, ps, self.rel_tol/2, self.decay_rate)[3]
            out.append((size, len(ps), len(_pencil_columns(size, len(ps)))))
        return out

    def warm(self, members):
        """True when an earlier rule on the node's member set is tried first (``previous``)."""
        return frozenset(members) in self._old

    def children(self, members):
        """The two halves of a node; () for one sample."""
        half = len(members)//2
        return () if len(members) == 1 else (tuple(members[:half]), tuple(members[half:]))

    def _packet(self, node):
        """A bounded analytic fallback, inside the first successful native group's width."""
        if not self._anchor_width or not 2 <= len(node) <= self._anchor_width:
            return None
        if node in self._split_fallback:
            return [self._split_fallback[node]]
        if node not in self._packet_rules:
            from .causal_packets import causal_packet_rules
            packet = causal_packet_rules(
                self.z, node, self.lo, self.hi, self.rel_tol, self.decay_rate)
            if packet and len(packet) == 2 and len(node) >= 4:
                # Distinct time scales justify a native fit on each half.
                # Keep its certified bound if that fit fails or costs more.
                self._split_fallback.update(zip(self.children(node), packet))
                packet = None
            self._packet_rules[node] = packet
        return self._packet_rules[node]

    def speculative_children(self, node):
        """Skip descendants when either a native fit or a certified packet will accept."""
        if self._anchor_width == 0:
            return self.children(node)[:1]
        return () if self._packet(node) is not None else self.children(node)

    def tried(self, members):
        """False when the node's pencil is wider than both halves': built as halves untried."""
        # The narrowest height (one half) and the farthest reach (the
        # other) widen the whole pencil past both halves': it costs size^3
        # per geometry, and every such group measured failed its shared
        # fit after all six geometries (Si 40 and Fe 27 samples; Si 22
        # samples reaching 22-42 eV; CHIRULE 2026-10-06), so the halves
        # are built directly, exactly as they were after that failure.
        halves = self.children(members)
        return not halves or self.size(members) <= max(self.size(h) for h in halves)

    def attempt(self, members):
        """``[rule]`` built whole on the node, or None (build its halves)."""
        with _pinned_blas_threads(1):
            return self._attempt(list(members))

    def _attempt(self, members):
        lo, hi, z, tol, decay_rate = self.lo, self.hi, self.z, self.rel_tol/2, self.decay_rate
        poles = _poles(z[members])
        tuned = dict(capacity=self.capacity, max_kappa=self.max_kappa) if self._tuned else {}
        if self._anchor_width is not None:
            tuned['joint'] = True
        # A single sample keeps the full scan (its refusal is final) unless panels
        # follow a failed pencil: then it stops at the group's stagnation patience too.
        got = _shared_times(lo, hi, poles, tol, self._old.get(frozenset(members)), decay_rate,
                            patience=(None if len(members) == 1 and not self.panels
                                      else _STAGNATION_NODES),
                            pencil=self.pencil, **tuned)
        if got is None:
            # Where the pencil fails, the closed-form imaginary-axis set serves
            # every pole when it fits the pencil's capacity (two pencils' for
            # one sample, whose poles could otherwise take two sets).
            got = _imaginary_times(lo, hi, poles, tol, decay_rate, 2*self.capacity
                                   if len(members) == 1 else self.capacity,
                                   *((self.max_kappa,) if self._tuned else ()))
        if got is not None:
            rule = _rule(z[members], [(*got[:1], poles, got[1])], *((2*self.capacity,) if self._tuned else ()))
            return [dict(rule, members=list(members), reference_ry=self.reference)]
        if len(members) > 1:
            return None
        if self.panels:
            # The closed-form set in panels: one rule per panel, same member;
            # the caller adds their contributions (gw.response_bank chi0 blocks).
            got = _imaginary_panels(lo, hi, poles, tol, decay_rate, RESPONSE_NODE_CAPACITY)
            if got is not None:
                times, fits = got
                out, start = [], 0
                for j, t in enumerate(times):
                    part = [(c[start:start+len(t)], e, m) for c, e, m in fits]
                    out.append(dict(_rule(z[members], [(t, poles, part)]), members=list(members),
                                    reference_ry=self.reference, panel=[j, len(times)]))
                    start += len(t)
                return out
        # Forward and reverse poles on separate node sets: each node then
        # serves one orientation, exactly as separate per-pole rules do.
        sets = []
        for pole in poles:
            one = np.asarray([pole])
            got = _shared_times(lo, hi, one, tol, None, decay_rate, pencil=self.pencil, **tuned)
            if got is None:
                # Which acceptance refused it, measured on the refusal path only:
                # the same scan with the coefficient-mass gate lifted.
                lifted = _shared_times(lo, hi, one, tol, None, decay_rate,
                                       capacity=self.capacity, max_kappa=np.inf)
                gate = (f'coefficient-mass gate (kappa <= {self.max_kappa:g}): a fit exists past it'
                        if lifted is not None else
                        f'no node set within capacity {self.capacity} reaches the tolerance')
                raise ValueError(f'response exponential fit failed: interval={lo, hi}, '
                                 f'sample={z[members[0]]}, pole={pole}, tolerance={self.rel_tol}; '
                                 f'refused by: {gate}')
            sets.append((got[0], one, got[1]))
        rule = _rule(z[members], sets, *((2*self.capacity,) if self._tuned else ()))
        return [dict(rule, members=list(members), reference_ry=self.reference)]

    def pending(self, attempts):
        """Tried nodes of the serial walk whose attempts are not in ``attempts``, in walk order."""
        if self._line_rule is not None:
            return []
        out = []
        if self._anchor_width == 0:
            # Follow the native walk containing the first site. Any group it
            # accepts would already have been allocated. The serial left path
            # defines that width even when other MPI ranks finish attempts first.
            node = self.root
            while True:
                if self.tried(node):
                    if node not in attempts:
                        return [node]
                    if attempts[node] is not None:
                        if isinstance(attempts[node], list):
                            self._anchor_width = len(node)
                        else:
                            return []  # recorded attempt exception; the gather owner reports it
                        break
                node = self.children(node)[0]

        def walk(node):
            if self.tried(node):
                if node not in attempts:
                    out.append(node)
                    return
                if attempts[node] is not None:
                    return
            if self._packet(node) is not None:
                return
            for half in self.children(node):
                walk(half)
        walk(self.root)
        return out

    def rules(self, attempts=None):
        """The serial walk's rules; attempts missing from ``attempts`` are computed here."""
        if self._line_rule is not None:
            return [self._line_rule]
        attempts = {} if attempts is None else attempts

        def build(node):
            if self.tried(node):
                got = attempts[node] if node in attempts else self._attempt(list(node))
                if got is not None:
                    if self._anchor_width == 0:
                        self._anchor_width = len(node)
                    fallback = self._split_fallback.get(node)
                    if fallback is not None and fallback['count'] < got[0]['count']:
                        return [fallback]
                    return got
            packet = self._packet(node)
            if packet is not None:
                return packet
            return [rule for half in self.children(node) for rule in build(half)]

        with _pinned_blas_threads(1):
            from .response_projection import trim_causal
            groups = build(self.root)
            return [trim_causal(g, self.z[g['members']], self.lo, self.hi, self.rel_tol,
                                self.decay_rate, self.max_kappa)
                    if 'causal_orders' in g and g['count'] >= 48 else g
                    for g in groups]
