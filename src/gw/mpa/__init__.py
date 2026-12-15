"""Shared dynamic self-energy Sigma_c(omega) executors for tangential and PPM routes.

Contains the time-domain pole-sum Sigma executor (``sigma``), tangential W(tau)
synthesis (``sigma_tangential``, ``sigma_synthesis_tau``), 4-current bispinor
sector Sigma (``sector_sigma``), pole sources (``poles``, ``sigma_pole_source``),
and shared denominator-box windows (``sigma_windows``).

No eager submodule imports live at package scope so importing a leaf module
does not pull JAX at startup.
"""

__all__: list[str] = []
