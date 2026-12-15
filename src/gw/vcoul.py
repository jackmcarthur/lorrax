"""Thin ``(wfn, meta)`` adapter over the ``vcoul`` service for q=0 head averages."""
from __future__ import annotations

from ffi import _services  # noqa: F401

_services.ensure_on_path()

import jax.numpy as jnp                                       # noqa: E402
import vcoul                                                  # noqa: E402
from vcoul import CoulombGeometry, wrap_points_to_voronoi     # noqa: E402,F401

from common import Meta                                       # noqa: E402

__all__ = ["wrap_points_to_voronoi", "compute_q0_averages",
           "compute_q0_averages_screened"]


def compute_q0_averages(
    wfn, epshead, meta: Meta, S_cart: jnp.ndarray | None = None,
    static_kappa2: jnp.ndarray | None = None, nsamples: int = 2**18,
    method: str = "auto", qmc_reps: int = 10, analytic_sphere: bool = False,
    certificate_fn=None, extra_chi=None,
):
    """Compute q=0 averages ``(vc0_mean, wcoul0)`` for ``meta.sys_dim``."""
    kernel = vcoul.get_kernel(getattr(meta, "sys_dim", None))
    sys_dim = int(kernel.sys_dim)
    kwargs = {"certificate_fn": certificate_fn} if sys_dim == 2 else {}
    if extra_chi is not None:
        if sys_dim != 3:
            raise NotImplementedError(
                "extra_chi (the metallic finite-q intraband response) is "
                "defined for the 3D bulk head only")
        kwargs["extra_chi"] = extra_chi
    kgrid = None if sys_dim == 0 else (meta.nkx, meta.nky, meta.nkz)
    return kernel.q0_average(
        CoulombGeometry.from_wfn(wfn), kgrid, S_cart=S_cart, epshead=epshead,
        static_kappa2=static_kappa2, nsamples=nsamples, method=method,
        qmc_reps=qmc_reps, analytic_sphere=analytic_sphere, **kwargs)


def compute_q0_averages_screened(
    wfn, meta: Meta, S_carts, *, extra_chi_rows=None, nsamples: int = 2**18,
    method: str = "auto", qmc_reps: int = 10, analytic_sphere: bool = False,
):
    """``compute_q0_averages(S_cart=S_i, extra_chi=chi_i)`` for every row on one draw."""
    S_carts = list(S_carts)
    kernel = vcoul.get_kernel(getattr(meta, "sys_dim", None))
    sys_dim = int(kernel.sys_dim)
    if sys_dim == 3:
        return kernel.q0_average_screened(
            CoulombGeometry.from_wfn(wfn), (meta.nkx, meta.nky, meta.nkz),
            S_carts=S_carts, extra_chi_rows=extra_chi_rows, nsamples=nsamples,
            method=method, qmc_reps=qmc_reps, analytic_sphere=analytic_sphere)
    if extra_chi_rows is not None:
        raise NotImplementedError(
            "extra_chi (the metallic finite-q intraband response) is "
            "defined for the 3D bulk head only")
    if sys_dim == 2:
        if not S_carts:
            return None, []
        return kernel.q0_average_screened(
            CoulombGeometry.from_wfn(wfn), (meta.nkx, meta.nky, meta.nkz),
            S_carts=S_carts, nsamples=nsamples, method=method,
            qmc_reps=qmc_reps, analytic_sphere=analytic_sphere)
    rows = [compute_q0_averages(
        wfn, jnp.asarray(0.0, dtype=jnp.float64), meta, S_cart=S,
        nsamples=nsamples, method=method, qmc_reps=qmc_reps,
        analytic_sphere=analytic_sphere) for S in S_carts]
    return (rows[0][0] if rows else None), [w for _, w in rows]
