"""Scalar response-bank quadratures; Ry frequencies and d/ds, s=z**2.

Compact noncrossing exponential sums and complex response group rules certify
current-frequency values and analytic ds targets separately. No GW implementation is imported.
"""
from functools import lru_cache
import hashlib
import math

import numpy as np
from numpy.polynomial.legendre import leggauss

_COMPLEX_RESPONSE_NAMES = frozenset({
    "RESPONSE_MAX_KAPPA", "RESPONSE_NODE_CAPACITY", "RESPONSE_RULE_CAPACITY",
    "ResponseGroupTree", "response_imaginary_rule", "response_group_rules",
})


def __getattr__(name: str):
    """Keep complex_response (SciPy) lazy so response_laplace_rule stays SciPy-free."""
    if name in _COMPLEX_RESPONSE_NAMES:
        from . import complex_response as _cr
        return getattr(_cr, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@lru_cache(maxsize=256)
def _legendre(n):
    return leggauss(n)


def _inputs(z_ry, rel_tol):
    z = np.asarray(z_ry, dtype=np.complex128)
    if (z.ndim != 1 or not z.size or not np.all(np.isfinite(z))
            or np.any(z.imag <= 0)):
        raise ValueError('response rule needs a nonempty upper-half-plane z vector')
    if not np.isfinite(rel_tol) or not 1e-13 <= rel_tol < .1:
        raise ValueError('response rule tolerance must lie in [1e-13, .1)')
    return z


def _node_digest(rule):
    """Identify the integration arrays independently of current projections."""
    digest = hashlib.sha256()
    for key in ("t", "h"):
        if key in rule:
            array = np.ascontiguousarray(rule[key], dtype="<c16" if np.iscomplexobj(rule[key]) else "<f8")
            digest.update(key.encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def response_laplace_rule(delta_lo_ry, delta_hi_ry, z_ry, *, rel_tol=1e-8,
                          previous=None, domain_pad_ry=0.0, ordered=False,
                          reference_ry=None):
    """Compact noncrossing response rule on positive real time nodes.

    Elliptic decay scales and a time-moment Ritz solve prescribe the nodes;
    linear projection fits exact value and ds targets on those same nodes.
    A continuum residual certificate covers the rounded returned arrays.
    Projections include exp(-reference_ry*t); the consumer supplies the
    remaining exp(-(delta-reference_ry)*t). See docs/theory/response-laplace.md.
    """
    from .laplace_ritz import place_times, project_response

    z = _inputs(z_ry, rel_tol)
    lo, hi = float(delta_lo_ry), float(delta_hi_ry)
    if not np.isfinite(lo+hi) or not 0 < lo <= hi:
        raise ValueError('remote Laplace interval must be finite and positive')
    if not np.isfinite(domain_pad_ry) or domain_pad_ry < 0:
        raise ValueError('domain_pad_ry must be finite and nonnegative')
    reach = float(np.abs(z.real).max())
    if lo <= reach:
        raise ValueError('remote Laplace integral does not converge; repartition in bank owner')
    ref = lo if reference_ry is None else float(reference_ry)
    if not np.isfinite(ref) or not reach < ref <= lo:
        raise ValueError('remote reference must lie above |Re(z)| and at or below delta_lo')
    reason = "initial rule"
    if previous is not None:
        if _node_digest(previous) != previous.get("node_digest"):
            raise ValueError("response rule node digest mismatch")
        low, high = previous['certificate']['delta_ry']
        reason = "transition interval escaped"
        if reach < low <= lo <= hi <= high:
            result = project_response(previous['t'], low, high, z, ref, rel_tol, ordered)
            reason = "current frequency certificate failed"
            if result['certificate']['status'] == 'PASS':
                return dict(result, node_digest=_node_digest(result), reuse_status='hit',
                            reuse_reason="current domain and frequency certificates pass")
    padded_lo = max(lo-domain_pad_ry, lo/2)
    if padded_lo > reach:
        lo = padded_lo
    hi += domain_pad_ry
    # Work-saving starting degree only; acceptance always uses the certificate.
    ratio = (hi+reach)/(lo-reach)
    first = min(64, max(4, math.ceil(math.log(16*ratio)*math.log(1/rel_tol)/math.pi**2)))
    best = math.inf
    for degree in range(first, 65):
        t = place_times(lo, hi, reach, degree)
        result = project_response(t, lo, hi, z, ref, rel_tol, ordered)
        cert = result['certificate']
        best = min(best, cert['maximum_bound'])
        if cert['status'] == 'PASS':
            return dict(result, node_digest=_node_digest(result),
                        reuse_status='build' if previous is None else 'rebuild', reuse_reason=reason)
    raise RuntimeError(f'remote Ritz certificate failed through 64 nodes: '
                       f'best bound {best:.3e}, tolerance {rel_tol:.3e}')
