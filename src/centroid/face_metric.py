"""Host-side inverse scaling for the reduced FACE L-BFGS variables."""

import numpy as np


def fit_diagonal(S, Y, rho, m, head, active):
    """Return an inverse metric on the free coordinates or None to keep scalar L-BFGS.

    Read the last m secants before the next write slot head. For each movable orbit,
    u = sum rho ||s||² and v = sum rho ||y||² over its free axes. By Cauchy–Schwarz,
    P = sqrt(u/v) minimizes (sum u/P)(sum v P) among positive orbit scalings. Fit on
    alternating steps and check the log of this product on the opposite steps before
    using the metric. The L-BFGS secant scaling supplies the overall magnitude.
    """
    if m < 3:
        return None
    active = np.asarray(active, dtype=bool)
    movable = active[active.any(axis=1)]
    if len(movable) < 8:
        return None
    orbit = np.nonzero(movable)[0]
    order = np.arange(head - m, head) % len(S)
    r = np.asarray(rho)[order]
    if not np.all(np.isfinite(r) & (r > 0)):
        return None

    def moments(X, start):
        rows = X[order[start::2]]
        per_axis = np.einsum("a,ai,ai->i", r[start::2], rows, rows)
        return np.bincount(orbit, weights=per_axis)

    a, b = moments(S, 0), moments(Y, 0)
    c, d = moments(S, 1), moments(Y, 1)
    totals = np.array([v.sum() for v in (a, b, c, d)])
    if not np.all(np.isfinite(totals) & (totals > np.finfo(float).tiny)):
        return None

    def model(u, v):
        # A weak isotropic prior regularizes sites with little recorded motion.
        return 0.5 * (np.log(u + 0.05 * u.mean()) - np.log(v + 0.05 * v.mean()))

    def score(z, u, v):
        # Negative slope and curvature at t=0 for P(t) = exp(t z).
        u, v = u / u.sum(), v / v.sum()
        uz, vz = np.sum(u * z), np.sum(v * z)
        return np.array([uz - vz, np.sum(u * (z - uz) ** 2 + v * (z - vz) ** 2)])

    slope, curvature = 0.5 * (score(model(a, b), c, d) + score(model(c, d), a, b))
    if slope <= 0.2:                         # noisy or inconsistent folds
        return None
    power = min(1.0, (slope - 0.2) / max(curvature, 1e-14))
    z = model(a + c, b + d)
    diagonal = np.exp(np.clip(power * (z - z.mean()), -np.log(10.0), np.log(10.0)))[orbit]
    return lambda v: diagonal * v
