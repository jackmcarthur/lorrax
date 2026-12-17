"""Short-range erfc-screened Coulomb interaction for range-separated hybrids (HSE06).

In Rydberg atomic units (``e^2 = 2``, matching :class:`~vcoul.bulk_3d.Bulk3D`'s
``8 pi / q^2`` bare Coulomb), the Fourier transform of the short-range
range-separated interaction ``erfc(mu * r) / r`` (with screening parameter
``mu`` in ``bohr^-1``, e.g. ``mu = 0.106`` bohr^-1 for HSE06) is

    v^SR(q; mu) = (8 pi / q^2) * (1 - exp(-q^2 / (4 mu^2)))
                = (2 pi / mu^2) * (-expm1(-x) / x),    x = q^2 / (4 mu^2).

Properties (all in Rydberg atomic units, ``Ry * bohr^3`` before dividing by
``cell_volume``):

* **Finite ``q -> 0`` limit (no singularity):**
  ``lim_{q -> 0} v^SR(q; mu) = 2 pi / mu^2``.
  Evaluated via a Taylor series ``1 - x/2 + x^2/6 - x^3/24`` for ``x <= 1e-12``
  to preserve full IEEE-754 float64 accuracy down to ``q = 0``.
* **Large-``q`` limit (``q >> mu``):**
  ``v^SR(q; mu) -> 8 pi / q^2`` (bare Coulomb).
* **Global-hybrid limit (``mu = 0``):**
  Recovers the bare Coulomb kernel ``8 pi / q^2`` (with ``0`` at ``q^2 <= 1e-12``),
  identical to :class:`~vcoul.bulk_3d.Bulk3D`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from vcoul.geometry import CoulombGeometry

__all__ = [
    "ShortRangeHSE",
    "hse_sr_coulomb_ry",
    "hse_sr_q0_value_ry",
]

_Q2_ZERO_TOL = 1.0e-12
_TAYLOR_X_TOL = 1.0e-12


def _validate_mu(screening_parameter: float) -> float:
    mu = float(screening_parameter)
    if not math.isfinite(mu) or mu < 0.0:
        raise ValueError(
            f"screening_parameter must be finite and >= 0 (bohr^-1); got {screening_parameter!r}"
        )
    return mu


def hse_sr_q0_value_ry(screening_parameter: float) -> float:
    """Exact ``q -> 0`` limit ``v^SR(0; mu) = 2 pi / mu^2`` in ``Ry * bohr^3``.

    Parameters
    ----------
    screening_parameter : float
        Range-separation inverse length ``mu > 0`` in ``bohr^-1``.

    Returns
    -------
    float
        ``2 pi / mu^2`` in ``Ry * bohr^3`` (before dividing by ``cell_volume``).
    """
    mu = _validate_mu(screening_parameter)
    if mu <= 0.0:
        raise ValueError(
            "hse_sr_q0_value_ry requires screening_parameter > 0 "
            f"(mu = 0 is the singular bare Coulomb); got {screening_parameter!r}"
        )
    return float(2.0 * np.pi / (mu * mu))


def hse_sr_coulomb_ry(q2, screening_parameter: float) -> np.ndarray:
    """Evaluate ``v^SR(q; mu)`` in Rydberg atomic units (``Ry * bohr^3``).

    Parameters
    ----------
    q2 : array_like of float
        Squared wavevector magnitudes ``|q + G|^2`` in ``bohr^-2`` (non-negative).
    screening_parameter : float
        HSE range-separation parameter ``mu`` in ``bohr^-1``.  When ``mu == 0``,
        returns the bare 3D Coulomb ``8 pi / q^2`` with ``0.0`` at ``q^2 <= 1e-12``.

    Returns
    -------
    np.ndarray
        Float64 array of the same shape as ``q2``, in ``Ry * bohr^3`` (unscaled by
        ``1 / cell_volume``).
    """
    mu = _validate_mu(screening_parameter)
    q2_arr = np.asarray(q2, dtype=np.float64)
    if np.any(q2_arr < -1.0e-12):
        raise ValueError(
            f"hse_sr_coulomb_ry: q2 must be non-negative; got min={float(np.min(q2_arr)):.3e}"
        )
    q2_pos = np.maximum(q2_arr, 0.0)

    if mu == 0.0:
        nz = q2_pos > _Q2_ZERO_TOL
        safe_q2 = np.where(nz, q2_pos, 1.0)
        return np.where(nz, (8.0 * np.pi) / safe_q2, 0.0)

    mu2 = mu * mu
    v0 = 2.0 * np.pi / mu2
    x = q2_pos / (4.0 * mu2)
    small = x <= _TAYLOR_X_TOL
    safe_x = np.where(small, 1.0, x)
    # Use -expm1(-x) / x for x > 1e-12 and 4-term Taylor for x <= 1e-12:
    # avoids catastrophic cancellation in 1 - exp(-x) for small q^2/(4 mu^2).
    taylor = 1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0
    exact = -np.expm1(-safe_x) / safe_x
    return np.asarray(v0 * np.where(small, taylor, exact), dtype=np.float64)


@dataclass(frozen=True)
class ShortRangeHSE:
    """Short-range erfc-screened Coulomb kernel compatible with :func:`vcoul.v_qG_table`.

    Parameters
    ----------
    screening_parameter : float
        HSE range-separation inverse length ``mu >= 0`` in ``bohr^-1``.
    zero_q0 : bool, optional
        When ``True`` (default, for ISDF ``V_q`` construction), zeroes the
        ``|q + G|^2 < 1e-12`` slot so the exact band-diagonal ``q = 0, G = 0``
        head ``-(2 pi / (mu^2 * N_k * Omega)) * f_{nk}`` can be added analytically
        with zero ISDF fitting error.  Set ``False`` to retain ``2 pi / (mu^2 * Omega)``
        directly in the ``q = 0, G = 0`` slot.
    """

    screening_parameter: float
    zero_q0: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "screening_parameter", _validate_mu(self.screening_parameter))

    def _v_bare_per_q(
        self,
        qf: np.ndarray,
        gvec_q: np.ndarray,
        *,
        bvec_f: np.ndarray,
        fact: float,
        bdot=None,
        fft_grid=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``v^SR(q+G; mu) / Omega_cell`` on one q-point's G-sphere.

        Matches :meth:`vcoul.bulk_3d.Bulk3D._v_bare_per_q`'s exact signature and
        ``v_reg * fact`` multiplication order so ``mu == 0`` recovers ``Bulk3D``
        bit-for-bit.
        """
        del bdot, fft_grid
        qG_frac = qf[:, None] + gvec_q                        # (3, nG)
        qG_cart = bvec_f.T @ qG_frac                          # (3, nG)
        denom = np.sum(qG_cart * qG_cart, axis=0)             # (nG,)
        v_reg = hse_sr_coulomb_ry(denom, self.screening_parameter)
        v = v_reg * fact
        if self.zero_q0:
            v = np.where(denom < _Q2_ZERO_TOL, 0.0, v)
        return np.asarray(v, dtype=np.float64), denom

    def v_qG(self, geometry: CoulombGeometry, qvec_wrapped, comps_qG):
        from vcoul.base import v_qG_single
        return v_qG_single(self, geometry, qvec_wrapped, comps_qG)
