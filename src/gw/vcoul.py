"""COMPAT SHIM — Coulomb q=0 mini-BZ averaging + Voronoi-cell point wrapping.

Both names moved to the ``vcoul`` service (2026-08-07):

  * :func:`wrap_points_to_voronoi` → :func:`vcoul.wrap_points_to_voronoi`,
    re-exported here verbatim (same jitted function object) because
    :mod:`bse.vq_interp` and :mod:`gw.compute_vcoul` still import it from
    this path.
  * :func:`compute_q0_averages` → the ``q0_average`` method on any
    :func:`vcoul.get_kernel` kernel.  What stays here is the DECK-FACING
    translation: ``wfn`` + ``common.Meta`` in, ``(vc0, wcoul0)`` out.
    ``gw.head_correction``'s HeadResolver is the caller, in both the
    epshead and the anisotropic-S(ω) flavour.
"""

from ffi import _services      # noqa: F401  (path bootstrap; dies with the
                               # owner's workspace fix -- see _services.py)

_services.ensure_on_path()

import jax.numpy as jnp                                     # noqa: E402

from common import Meta                                     # noqa: E402
from vcoul import wrap_points_to_voronoi                    # noqa: E402,F401

__all__ = ["wrap_points_to_voronoi", "compute_q0_averages",
           "compute_q0_averages_screened"]


def compute_q0_averages(
	wfn,
	epshead,
	meta: Meta,
	S_cart: jnp.ndarray | None = None,
	static_kappa2: jnp.ndarray | None = None,
	nsamples: int = 2**18,
	method: str = "auto",
	qmc_reps: int = 10,
	analytic_sphere: bool = False,
	certificate_fn=None,
	extra_chi=None,
):
	"""Compute q=0 averages (vc0_mean, wcoul0) for the system's dimensionality.

	Thin compatibility wrapper around the dimension-aware ``CoulombKernel``
	in :mod:`gw.coulomb`, which adapts :mod:`vcoul`'s.  ``analytic_sphere``
	(``head_minibz_average``) adds the Baldereschi-Tosatti analytic sphere
	term (3D) / widens the Voronoi fold (both dims) to the q→0 head; default
	False keeps the historical pure-Sobol average bit-identical.

	THE SLAB IGNORES THE SAMPLER DIALS BY DESIGN (2026-09-01).  On a
	``sys_dim = 2`` deck ``q0_average`` runs the exact Wigner--Seitz
	polygon cubature — the single q→0 cell-average owner, shared with the
	packed bispinor Γ completion — which takes no sample count, no
	sequence and no replicate count; ``nsamples``/``method``/``qmc_reps``
	below configure that kernel's named ``sobol_debug`` rule, which this
	wrapper never selects.  ``analytic_sphere`` is REFUSED there rather
	than ignored, because it is a deck key (``head_minibz_average``).
	Everything in the paragraphs below is therefore about the 3D bulk and
	its Baldereschi--Tosatti sphere, whose rule is unchanged.

	``method`` DEFAULTS TO ``"auto"`` since the extraction (it was
	``"sobol"``).  With scipy present — which is every production machine,
	and the ``sobol`` extra declares it — ``auto`` resolves to exactly the
	same scrambled-Sobol draw, so every number here is unchanged.  What
	changes is the machine WITHOUT scipy: it used to fall back to a uniform
	draw with ``nsamples`` silently raised to 2.5e6, and now it does the
	same thing while SAYING so once (``vcoul.minibz``'s announce-or-refuse
	gate).  A caller that wants the old silence back should not have it; a
	caller that wants a refusal instead passes ``method="sobol"``.

	For a 3D metal at exactly zero frequency, ``static_kappa2`` selects the
	Thomas-Fermi order of limits, ``<8*pi/(q^2+kappa_TF^2)>``.  It is mutually
	exclusive with the finite-frequency ``S_cart`` representation.
	"""
	from .coulomb import get_kernel
	kernel = get_kernel(getattr(meta, 'sys_dim', None))
	kwargs = {}
	if int(getattr(meta, 'sys_dim', 3)) == 2:
		kwargs["certificate_fn"] = certificate_fn
	if extra_chi is not None:
		if int(getattr(meta, 'sys_dim', 3)) != 3:
			raise NotImplementedError(
				"extra_chi (the metallic finite-q intraband response) is "
				"defined for the 3D bulk head only")
		kwargs["extra_chi"] = extra_chi
	return kernel.q0_average(
		wfn, meta,
		S_cart=S_cart, epshead=epshead, static_kappa2=static_kappa2,
		nsamples=nsamples, method=method, qmc_reps=qmc_reps,
		analytic_sphere=analytic_sphere,
		**kwargs,
	)


def compute_q0_averages_screened(
	wfn,
	meta: Meta,
	S_carts,
	*,
	extra_chi_rows=None,
	nsamples: int = 2**18,
	method: str = "auto",
	qmc_reps: int = 10,
	analytic_sphere: bool = False,
):
	"""``compute_q0_averages(S_cart=S_i, extra_chi=chi_i)`` for every row on one draw.

	Returns ``(vc0_mean, [wcoul0_i])``.  ``extra_chi_rows(q)`` gives every
	row's ``chi_extra`` [Z, n] on one draw batch ``q`` [n, 3] (3D bulk only).
	The 3D bulk evaluates all rows in one program per draw batch
	(``vcoul.Bulk3D.q0_average_screened``), and the 2D slab evaluates all
	rows in one vectorized pass on its cached polygon cubature receipt
	(``vcoul.Slab2D.q0_average_screened``); each row equals its own
	:func:`compute_q0_averages` call up to round-off.  Other dimensions keep
	one call per row.
	"""
	S_carts = list(S_carts)
	sys_dim = int(getattr(meta, 'sys_dim', 3))
	if sys_dim == 3:
		from .coulomb import get_kernel
		return get_kernel(3).q0_average_screened(
			wfn, meta, S_carts=S_carts, extra_chi_rows=extra_chi_rows,
			nsamples=nsamples, method=method, qmc_reps=qmc_reps,
			analytic_sphere=analytic_sphere)
	if extra_chi_rows is not None:
		raise NotImplementedError(
			"extra_chi (the metallic finite-q intraband response) is "
			"defined for the 3D bulk head only")
	if sys_dim == 2:
		if not S_carts:
			return None, []
		from .coulomb import get_kernel
		from vcoul import CoulombGeometry, Slab2D as _ServiceSlab2D
		kernel = get_kernel(2)
		if type(kernel).q0_average_screened is _ServiceSlab2D.q0_average_screened:
			return _ServiceSlab2D.q0_average_screened(
				kernel,
				CoulombGeometry.from_wfn(wfn),
				(meta.nkx, meta.nky, meta.nkz),
				S_carts=S_carts,
				nsamples=nsamples, method=method, qmc_reps=qmc_reps,
				analytic_sphere=analytic_sphere)
		return kernel.q0_average_screened(
			wfn, meta, S_carts=S_carts,
			nsamples=nsamples, method=method, qmc_reps=qmc_reps,
			analytic_sphere=analytic_sphere)
	rows = [compute_q0_averages(
		wfn, jnp.asarray(0.0, dtype=jnp.float64), meta, S_cart=S,
		nsamples=nsamples, method=method, qmc_reps=qmc_reps,
		analytic_sphere=analytic_sphere)
		for S in S_carts]
	return (rows[0][0] if rows else None), [w for _, w in rows]
