"""Finite passive-RPA spectral support from the first two bare FFT moments."""

from functools import lru_cache

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np


POLICY = "passive-bare-two-moment-norms-v1"
RELATIVE_MARGIN = 1.0e-8


def transition_span(energies, occupations):
    """Global transfer bound from physical [k,band] energies in Ry. Equal-energy occupations may differ."""
    e, f = np.asarray(energies), np.asarray(occupations)
    if (e.ndim != 2 or f.shape != e.shape or not e.size or not np.isfinite(e).all()
            or not np.isfinite(f).all() or np.any((f < 0) | (f > 1))):
        raise ValueError("ordered_optical support requires finite physical energies, Pauli occupations")
    order = np.argsort(e, axis=None)
    sorted_e, sorted_f = e.ravel()[order], f.ravel()[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(sorted_e))]
    min_occ = np.minimum.reduceat(sorted_f, starts)
    max_occ = np.maximum.reduceat(sorted_f, starts)
    if np.any(max_occ[1:] > np.minimum.accumulate(min_occ)[:-1]):
        raise ValueError("ordered_optical spectral support requires occupations nonincreasing across distinct energies")
    return float(np.max(e) - np.min(e))


@lru_cache(maxsize=8)
def norm_program(mesh):
    """Two face-distributed reductions; both inputs already exist in the Dyson recurrence."""
    def upper(m):
        # For Hermitian inputs both Frobenius and maximum absolute row sum
        # bound the spectral norm. No eigenvalue approximation enters the cutoff.
        magnitude = jnp.abs(m)
        fro = jnp.sqrt(jnp.sum(magnitude**2, axis=(-2, -1)))
        max_row = jnp.max(jnp.sum(magnitude, axis=-1), axis=-1)
        return jnp.minimum(fro, max_row)
    return jax.jit(lambda x0, x1: jnp.stack((upper(x0), upper(x1)), axis=-1),
                   out_shardings=NamedSharding(mesh, P()))


def bounds(gap, norms):
    """Solve a/x+b/[x(x−D)] < 1 using the raw V-whitened O0 and A0, in Ry."""
    values = np.asarray(norms, dtype=float)
    if (values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all()
            or not np.isfinite(gap) or np.any(values < 0) or gap < 0):
        raise ValueError("ordered_optical received invalid transition spans or bare moment norms")
    a, b = values.T
    return (gap + a + np.hypot(gap - a, 2 * np.sqrt(b))) / 2


def supported_count(poles2, count, upper):
    """Retain the sorted prefix of positive poles within the physical support plus roundoff."""
    p = np.asarray(poles2)[:count]
    if (p.ndim != 1 or not 0 < count <= len(p) or not np.isfinite(p).all()
            or np.any(p <= 0) or np.any(np.diff(p) < 0) or not np.isfinite(upper) or upper <= 0):
        raise ValueError("ordered_optical requires a positive finite support and sorted active squared frequencies")
    return int(np.searchsorted(p, (upper * (1 + RELATIVE_MARGIN)) ** 2, side="right"))


@lru_cache(maxsize=8)
def mask_tail(mesh):
    face, rep = NamedSharding(mesh, P(None, "x", "y")), NamedSharding(mesh, P())
    def apply(b, poles, active, keep):
        on = active & (jnp.arange(active.shape[-1])[None, :] < keep)
        return jnp.where(on[:, None, :], b, 0), jnp.where(on, poles, 1.), on
    return jax.jit(apply, out_shardings=(face, rep, rep))
