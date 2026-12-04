"""Shared scalar projections on the compact response packet's fixed times."""
import numpy as np
from scipy import linalg as la

from .complex_response import _PROBE_COUNT, _RESONANCE_OFFSETS, _cheb_rows, _fits_mass, _poles, _rule


def _basis(energies, times, lo, decay):
    origin = 0. if decay else lo
    return np.exp(np.minimum(decay*energies, 0.)[:, None] - (energies[:, None]-origin)*times)


def _errors(energies, times, poles, scaled_coef, lo, decay):
    f = poles.imag / (energies[:, None]-poles)
    exact = np.stack((f, f**2), axis=2)*np.exp(np.minimum(decay*energies, 0.))[:, None, None]
    pred = _basis(energies, times, lo, decay) @ scaled_coef.reshape(len(times), -1)
    return np.max(abs(pred.reshape(exact.shape)-exact), axis=0)


def _joint_fit(lo, hi, poles, times, tol, decay, max_kappa):
    """One least-squares factorization for every value and squared denominator."""
    width_in_linewidths = (hi-lo)/poles.imag.min()
    if 8*width_in_linewidths > _PROBE_COUNT:
        return None
    n = max(256, 4*len(times), int(np.ceil(8*width_in_linewidths)))
    near = (poles.real[:, None] + poles.imag[:, None]*np.array([-3.,-1.,0.,1.,3.])).ravel()
    energies = np.unique(np.r_[lo, hi, lo+_cheb_rows(hi-lo, n), near[(near >= lo) & (near <= hi)]])
    basis = _basis(energies, times, lo, decay)
    scales = la.norm(basis, axis=0)
    if not np.all((scales > 0) & np.isfinite(scales)):
        return None
    values = 1/(energies[:, None]-poles)
    target = np.stack((values, values**2), axis=2).reshape(len(energies), -1)
    target *= np.exp(np.minimum(decay*energies, 0.))[:, None]
    try:
        coef = la.lstsq(basis/scales, target, cond=1e-14, lapack_driver='gelsd', check_finite=False)[0]
    except la.LinAlgError:
        return None
    coef = (coef/scales[:, None]).reshape(len(times), len(poles), 2)
    # The Chebyshev and uniform check energies are shared across poles. Only
    # the local stencil measured in linewidths needs its own basis evaluation.
    eta = poles.imag
    scaled = coef*np.stack((eta, eta**2), axis=1)
    mass = np.sum(abs(scaled), axis=0)
    if not np.isfinite(mass).all() or mass[:, 0].max() > max_kappa:
        return None
    common = np.unique(np.r_[np.linspace(lo, hi, _PROBE_COUNT), lo+_cheb_rows(hi-lo)])
    error = np.zeros_like(mass)
    for i in range(0, len(common), 512):
        error = np.maximum(error, _errors(common[i:i+512], times, poles, scaled, lo, decay))
    for j, p in enumerate(poles):
        local = p.real + p.imag*_RESONANCE_OFFSETS
        local = local[(local >= lo) & (local <= hi)]
        if len(local):
            error[j] = np.maximum(error[j], _errors(local, times, poles[j:j+1], scaled[:, j:j+1],
                                                      lo, decay)[0])
    # Leave a roundoff margin for the individual pole's scaled energy rows.
    slope_units = np.stack((np.ones_like(eta), eta/(2*abs(poles))), axis=1)
    if not np.max((error+16*np.finfo(float).eps*mass)*slope_units) <= tol:
        return None
    return list(zip(coef.transpose(1, 0, 2), error, mass)), np.max(error*slope_units)


def project(lo, hi, poles, times, tol, decay, order, max_kappa):
    """Reject weak candidate bases on the first native pole, share the successful fits."""
    first = order[0]
    single = _fits_mass(lo, hi, poles[first:first+1], times, tol, decay, max_kappa=max_kappa)
    if single[0] is None:
        return single
    result = _joint_fit(lo, hi, poles, times, tol, decay, max_kappa)
    if result is not None:
        return result[0], result[1], False, np.nan
    return _fits_mass(lo, hi, poles, times, tol, decay, order, max_kappa)


def trim(lo, hi, poles, times, fits, tol, decay, max_kappa):
    """Keep the shortest proposed prefix of times that passes the native tests."""
    if len(times) < 24:
        return times, fits
    eta = poles.imag
    slope_scale = eta**3/(2*abs(poles))
    # Weight each time column by its largest contribution to a value or slope.
    strength = np.max([np.maximum(abs(c[:, 0])*a, abs(c[:, 1])*b)
                       for (c, _, _), a, b in zip(fits, eta, slope_scale)], axis=0)
    return _trim(lo, hi, poles, times, strength, tol, decay, max_kappa) or (times, fits)


def trim_causal(group, sites, lo, hi, tol, decay, max_kappa):
    """Use the Gaussian nodes as candidates for a shorter fit at the same frequencies."""
    n = group['count']
    eta = sites.imag[:, None, None]
    strength = np.maximum(eta*abs(group['value'][..., :n]),
                          eta**3*abs(group['derivative'][..., :n])).max(axis=(0, 1))
    poles = _poles(sites)
    result = _trim(lo, hi, poles, group['t'][:n], strength, tol, decay, max_kappa)
    if result is None:
        return group
    times, fits = result
    # Replaced weights carry measured errors; the Gaussian order bound covered the old ones.
    return dict(_rule(sites, [(times, poles, fits)], len(group['t'])),
                members=group['members'], reference_ry=group['reference_ry'])


def share_line_times(z, lo, hi, tol, capacity, max_kappa):
    """Fit imaginary samples on the complete off-axis rule of a gapped, undamped bank."""
    from .causal_packets import _common_rule

    line = np.flatnonzero(z.real > 0)
    imag = np.flatnonzero(z.real == 0)
    if not len(imag) or len(line) <= len(imag) or len(line)+len(imag) != len(z):
        return None
    rule = _common_rule(z, line, lo, hi, tol, 0.)
    if rule is None:
        return None
    rule = trim_causal(rule, z[line], lo, hi, tol, 0., max_kappa)
    n = rule['count']
    if n+2 > capacity:
        return None
    # For p=iη, t=(1+i)u makes the slowest decay rate lo+η. The off-axis
    # times already cover short u. Add the long half of a four-node Laguerre rule.
    nodes = np.polynomial.laguerre.laggauss(4)[0][2:]
    times = np.r_[rule['t'][:n], (1+1j)*nodes/(lo+z[imag].imag.min())]
    poles = _poles(z[imag])
    fit = _joint_fit(lo, hi, poles, times, tol/2, 0., max_kappa)
    if fit is None:
        return None
    result = _rule(z, [(times, poles, fit[0])], len(rule['t']))
    for key in ('value', 'derivative', 'sampled_error', 'coefficient_mass'):
        result[key][line] = rule[key]
    return dict(result, members=list(range(len(z))), reference_ry=lo, shared_line_times=True)


def _trim(lo, hi, poles, times, strength, tol, decay, max_kappa):
    if 8*(hi-lo)/poles.imag.min() > _PROBE_COUNT:
        return None  # the independent energy grid cannot resolve these linewidths
    energies = lo + _cheb_rows(hi-lo, max(256, 4*len(times)))
    try:
        q, _, piv = la.qr(_basis(energies, times, lo, decay)*strength,
                          mode='economic', pivoting=True, check_finite=False)
    except la.LinAlgError:
        return None
    eta = poles.imag
    slope_scale = eta**3/(2*abs(poles))
    values = 1/(energies[:, None]-poles)
    residual = np.c_[eta*values, slope_scale*values**2] * np.exp(np.minimum(decay*energies, 0.))[:, None]
    projected = q.conj().T @ residual
    for r in range(1, len(times)-1):
        residual -= q[:, r-1, None]*projected[r-1]
        if np.max(abs(residual)) <= .8*tol:
            # A training residual proposes the rank. Independent native rows
            # test it, and the originally accepted packet supplies the fallback.
            for count in range(r, len(times)-1, 2):
                shorter = times[np.sort(piv[:count])]
                result = _joint_fit(lo, hi, poles, shorter, tol, decay, max_kappa)
                if result is not None:
                    return shorter, result[0]
            break
    return None
