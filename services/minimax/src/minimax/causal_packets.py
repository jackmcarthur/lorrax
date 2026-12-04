"""Shared Gaussian times for upper-half-plane response values and slopes.

The two branches approximate 1/(d-z) and 1/(d+z) on a real energy
interval. Both may integrate along t=i*u. A strictly decaying reverse
branch may instead integrate along real t=u. Units are Ry and inverse Ry.
"""
import numpy as np

from .complex_response import RESPONSE_MAX_KAPPA, RESPONSE_NODE_CAPACITY, _poles, _rule
from .response_rules import _legendre


def _gauss_geometry(poles, lo, hi, tol, ray, max_time):
    """Order, horizon and per-pole bounds for exp[-(d-p)*ray*u], u >= 0.

    On [0,T] write t=T*(1+x)/2. The maximum of the exponential on the
    Bernstein ellipse of parameter exp(v) is
    exp[T/2*(hypot(Re(lambda), |lambda|*sinh(v))-Re(lambda))],
    lambda=(d-p)*ray. Its logarithm is convex in d, so its largest value
    occurs at a band endpoint. Positive n-point Gauss integrates polynomials
    through degree 2n-1 exactly. Summing the remaining Chebyshev coefficient
    bounds gives at most 4*T*max|f|*exp(-2*n*v)/(1-exp(-v)). Multiplying
    the maximum by T*(1+cosh(v))/2 bounds the derivative integrand t*f.
    Every v supplies a continuum bound; choosing the smallest costs no fit.
    """
    lam = (np.array([lo, hi]) - poles[:, None]) * ray
    rate = lam.real.min(axis=1)
    if np.any(rate <= 0.):
        return None
    height = poles.imag
    scale = height / (2 * abs(poles))  # slope in s=z², relative to the squared-pole currency
    distance = abs(np.clip(poles.real, lo, hi) - poles)

    def tail(t):
        # Exact integrals from T to infinity of exp(-lambda*t) and t*exp(-lambda*t).
        value = np.exp(-rate*t) * (height / distance)
        return np.stack((value, value * (height*t + height/distance)), axis=1)

    def cut(t):
        err = tail(t)
        return max(err[:, 0].max(), (err[:, 1]*scale).max()) <= .6*tol

    low, high = 0., -np.log(tol)/rate.min()
    while not cut(high):
        high *= 2.
        if not np.isfinite(high):
            return None
    for _ in range(36):
        mid = (low+high)/2
        if cut(mid):
            high = mid
        else:
            low = mid
    t = high
    if t > max_time:
        return None
    v = np.linspace(.08, 5., 80)
    log_max = (t/2) * (np.hypot(lam.real[:, :, None], abs(lam)[:, :, None]*np.sinh(v))
                       - lam.real[:, :, None]).max(axis=1)
    log_value = np.log(4*t*height[:, None]/(-np.expm1(-v))) + log_max
    log_derivative = log_value + np.log(height[:, None]*(t/2)*(1+np.cosh(v)))
    remainder = tail(t)
    need_value = log_value - np.log(tol - remainder[:, 0, None])
    need_slope = log_derivative - np.log(tol/scale[:, None] - remainder[:, 1, None])
    nodes = np.max(np.min(np.maximum(need_value, need_slope)/(2*v), axis=1))
    if not np.isfinite(nodes) or nodes >= RESPONSE_NODE_CAPACITY:
        return None
    n = max(2, int(np.ceil(nodes)))
    errors = remainder + np.exp(np.stack(((log_value-2*n*v).min(axis=1),
                                          (log_derivative-2*n*v).min(axis=1)), axis=1))
    return n, t, ray, poles, errors


def _common_rule(z, members, lo, hi, tol, decay_rate):
    """A common real-time, imaginary-time or two-contour rule inside the native allocation."""
    sites = z[list(members)]
    poles = _poles(sites)
    reference = 0. if decay_rate else lo
    max_time = decay_rate or np.inf

    def geometry(points, ray):
        g = _gauss_geometry(points, lo, hi, tol, ray, np.inf if ray == 1j else max_time)
        if g is not None and ray == 1.:
            # Refs are held at mu for an occupation envelope. Avoid a growing
            # projected coefficient times a tiny Green correlation on that leg.
            t = g[1]
            log_mass = np.log(points.imag*t) + np.maximum(0., points.real-reference)*t
            if np.any(log_mass > np.log(RESPONSE_MAX_KAPPA)):
                return None
        return g

    choices = [[geometry(poles, 1j)]]
    if np.max(poles.real) < lo:
        choices.append([geometry(poles, 1.)])
    # A nearly imaginary pole is its own partner under _rule's equality tolerance.
    if np.all(sites.real > 1e-12*abs(sites)):
        choices.append([geometry(sites, 1j), geometry(-sites.conj(), 1.)])
    best, limit = None, RESPONSE_NODE_CAPACITY
    for parts in choices:
        if all(part is not None for part in parts):
            count = sum(part[0] for part in parts)
            if count <= limit:
                best, limit = parts, count-1
    if best is None:
        return None
    sets = []
    for n, horizon, ray, points, errors in best:
        x, w = _legendre(n)
        times = ray*(horizon/2)*(x+1)
        values = (ray*horizon/2)*w*np.exp((points[:, None]-reference)*times)
        fits = [(np.column_stack((v, v*times)), e) for v, e in zip(values, errors)]
        sets.append((times, points, fits))
    rule = _rule(sites, sets, RESPONSE_NODE_CAPACITY)
    mass = rule["coefficient_mass"]
    if not np.isfinite(mass).all() or mass[..., 0].max() > RESPONSE_MAX_KAPPA:
        return None
    return dict(rule, reference_ry=reference, members=list(members),
                causal_orders=[p[0] for p in best])


def causal_packet_rules(z, members, lo, hi, tol, decay_rate):
    """Use a certified common packet or its two cheaper certified halves.

    ResponseGroupTree supplies validated frequencies and an admissible width.
    The one split compares explicit Gaussian rules before spending any Green
    evaluations. It prices, for example, a remote imaginary-time group next
    to a resonance that requires a longer real-time integral.
    """
    if tol < 32*np.finfo(float).eps*RESPONSE_NODE_CAPACITY:
        return None
    parent = _common_rule(z, members, lo, hi, tol, decay_rate)
    if parent is None:
        return None
    mid = len(members)//2
    left = _common_rule(z, members[:mid], lo, hi, tol, decay_rate)
    if left is not None and left['count'] < parent['count']:
        right = _common_rule(z, members[mid:], lo, hi, tol, decay_rate)
        if right is not None and left['count']+right['count'] < parent['count']:
            return [left,right]
    return [parent]
