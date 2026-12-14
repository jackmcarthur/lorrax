"""3D bulk Coulomb: v(q+G) = 8π/|q+G|², no truncation.  This is the default."""
from __future__ import annotations

import collections
import functools

import jax
import jax.numpy as jnp
import numpy as np

from vcoul.base import SysDim, v_qG_single
from vcoul.geometry import CoulombGeometry
from vcoul.minibz import (_analytic_sphere_bare_head,
                          _sample_q0_minibz_qpoints, minibz_average,
                          minibz_inscribed_sphere_r2,
                          minibz_transverse_head_avg)

__all__ = ["Bulk3D"]

#: Bounded LRU cache of bare ``<v(q)>_mBZ`` scalars keyed by draw geometry and
#: quadrature parameters so repeated ``preflight`` / ``coulomb_table`` / GW head
#: calls reuse the exact scalar in O(1).
_VC0_MEAN_CACHE: "collections.OrderedDict" = collections.OrderedDict()
_VC0_MEAN_CACHE_ENTRIES = 8


def _isotropic_vq_np(qcart):
    """Host NumPy ``v(q) = 8 pi/|q|^2`` at every row of ``qcart (n,3)``."""
    q = np.asarray(qcart, dtype=np.float64)
    return 8.0 * np.pi / np.einsum("ij,ij->i", q, q)


def _isotropic_vq(qcart):
    """Bare ``v(q) = 8 pi/|q|^2`` at every row of ``qcart (n,3)``."""
    denom = jnp.einsum("ij,ij->i", qcart, qcart)
    return 8.0 * jnp.pi / denom


@functools.lru_cache(maxsize=4)
def _unit_sphere_quadrature(n_mu: int = 48, n_phi: int = 64):
    """Normalized Gauss-Legendre x trapezoidal quadrature ``(qhat, w)`` on S^2 (``sum(w) = 1``)."""
    mu, w_mu = np.polynomial.legendre.leggauss(int(n_mu))
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    phi = (2.0 * np.pi / int(n_phi)) * (np.arange(int(n_phi), dtype=np.float64) + 0.5)
    qx = (sin_t[:, None] * np.cos(phi)[None, :]).ravel()
    qy = (sin_t[:, None] * np.sin(phi)[None, :]).ravel()
    qz = np.broadcast_to(mu[:, None], (int(n_mu), int(n_phi))).ravel()
    qhat = np.ascontiguousarray(np.column_stack((qx, qy, qz)), dtype=np.float64)
    w = np.ascontiguousarray(
        np.broadcast_to(
            (w_mu[:, None] * 0.5) / float(n_phi), (int(n_mu), int(n_phi))
        ).ravel(),
        dtype=np.float64,
    )
    return qhat, w


def _analytic_sphere_screened_head(
    S_np: np.ndarray,
    *,
    q0sph2: float,
    celvol: float,
    n_kpts: int,
    extra_chi_rows=None,
) -> np.ndarray:
    """Analytic radial + S^2 quadrature of ``<v / (1 - v (q.S.q + chi_extra))>`` inside ``|q| <= R_sph``."""
    bare_head = _analytic_sphere_bare_head(q0sph2, celvol, n_kpts)
    if extra_chi_rows is None:
        qhat, w_ang = _unit_sphere_quadrature(48, 64)
        qSq_hat = np.einsum("qi,zij,qj->zq", qhat, S_np, qhat)
        return np.asarray(
            bare_head * np.sum(w_ang[None, :] / (1.0 - 8.0 * np.pi * qSq_hat), axis=-1),
            dtype=np.complex128,
        )
    # With q-dependent extra_chi_rows(rq), r^2 dr cancels 8*pi/r^2 identically:
    # bare_head * (1/R_sph) int_0^{R_sph} dr <1 / (1 - 8*pi qhat.S.qhat - (8*pi/r^2) chi_extra)>_{S^2}.
    r_sph = float(np.sqrt(q0sph2))
    u_r, w_r = np.polynomial.legendre.leggauss(16)
    r_nodes = 0.5 * r_sph * (u_r + 1.0)
    w_r_norm = 0.5 * w_r
    qhat, w_ang = _unit_sphere_quadrature(16, 32)
    qSq_hat = np.einsum("qi,zij,qj->zq", qhat, S_np, qhat)
    rq = (r_nodes[:, None, None] * qhat[None, :, :]).reshape(-1, 3)
    extra = np.asarray(extra_chi_rows(rq), dtype=np.complex128).reshape(
        S_np.shape[0], r_nodes.size, qhat.shape[0]
    )
    inv_r2 = (8.0 * np.pi) / (r_nodes * r_nodes)
    denom = 1.0 - 8.0 * np.pi * qSq_hat[:, None, :] - inv_r2[None, :, None] * extra
    w_tot = w_r_norm[:, None] * w_ang[None, :]
    return np.asarray(
        bare_head * np.einsum("ra,zra->z", w_tot, 1.0 / denom),
        dtype=np.complex128,
    )


def _screened_terms(rq, S, extra, q0sph2=0.0):
    """``v / (1 - v (q.S_z.q + chi_z(q)))`` at every point of ``rq`` outside ``q0sph2``: [Z, n].

    ``S`` [Z,3,3]; ``extra`` [Z,n] (the rows' ``chi_extra`` at these points) or None.
    """
    q2 = jnp.einsum("ij,ij->i", rq, rq)
    vq = (8.0 * jnp.pi / q2).astype(jnp.complex128)[None]
    qSq = jnp.einsum("qi,zij,qj->zq", rq, S, rq)
    if extra is not None:
        qSq = qSq + extra
    terms = vq / (1.0 - vq * qSq)
    return jnp.where(q2[None, :] > q0sph2, terms, 0.0)


@jax.jit
def _screened_rows(rq, S, extra, q0sph2):
    """The rows' mean over one draw batch (points outside ``q0sph2``): [Z]."""
    return jnp.mean(_screened_terms(rq, S, extra, q0sph2), axis=-1)


@jax.jit
def _screened_sums(rq, S, extra, live, q0sph2):
    """The rows' sum over one process's share of a draw batch, ``live`` points outside ``q0sph2``: [Z]."""
    return jnp.sum(jnp.where(live, _screened_terms(rq, S, extra, q0sph2), 0.0), axis=-1)


class Bulk3D:
    """Untruncated 3D Coulomb kernel, ``sys_dim = 3`` (the default).

    ``v(q+G) = 8π / |q+G|² / Ω`` in Ry, zero at ``q+G = 0`` (the head is a
    separate term).  ``K = q+G`` is Cartesian in 1/bohr, built as
    ``bvec.T @ (q + G)`` from crystal components and the
    :class:`~vcoul.geometry.CoulombGeometry` rows.

    Methods
    -------
    v_qG(geometry, qvec_wrapped, comps_qG)
        One q through :func:`~vcoul.base.v_qG_table`; complex128 ``(nG,)``.
    q0_average(geometry, kgrid, *, S_cart=None, epshead=None,
               static_kappa2=None, nsamples=2**18, method='sobol',
               qmc_reps=10, analytic_sphere=False, extra_chi=None)
        ``(⟨v⟩, ⟨v/(1 − v qᵀSq)⟩)`` over the Γ mini-BZ Voronoi cell, both
        complex128 scalars in BARE units (Ry·bohr³, no 1/Ω).  The screened
        average uses exactly one of ``S_cart`` ``(3,3)`` (Cartesian
        long-wavelength polarizability, optionally plus ``extra_chi(q)``),
        ``static_kappa2`` (Thomas–Fermi ``⟨8π/(q²+κ²)⟩``), or the legacy
        isotropic ``epshead`` model.  Scrambled-Sobol draw; ``analytic_sphere``
        adds the Baldereschi–Tosatti sphere and widens the Voronoi fold.
    q0_average_screened(geometry, kgrid, *, S_carts, extra_chi_rows=None, ...)
        The screened average for a stack of ``S`` rows on one shared draw.
    q0_average_transverse_tensor(geometry, kgrid, ...)
        The bare transverse (Coulomb-gauge) head tensor at Γ.
    """

    sys_dim = SysDim.BULK_3D

    def _v_bare_per_q(self, qf, gvec_q, *, bvec_f, fact,
                      bdot=None, fft_grid=None):
        """``8π/|q+G|² / Ω_cell``, no truncation.  See the base Protocol.

        Arithmetic order is the shipped production order (``v_reg * fact``,
        NOT ``v / cell_volume``) — the two differ in the last ulp and this
        path is bit-compared against the pre-port table.
        """
        del bdot, fft_grid
        qG_frac = qf[:, None] + gvec_q                        # (3, nG)
        qG_cart = bvec_f.T @ qG_frac                          # (3, nG)
        denom = np.sum(qG_cart * qG_cart, axis=0)             # (nG,)
        denom_zero = denom < 1e-12
        denom_safe = np.where(denom_zero, 1.0, denom)
        v_reg = 8.0 * np.pi / denom_safe
        v = np.where(denom_zero, 0.0, v_reg * fact)
        return v, denom

    def v_qG(self, geometry: CoulombGeometry, qvec_wrapped,
             comps_qG) -> jax.Array:
        return v_qG_single(self, geometry, qvec_wrapped, comps_qG)

    def _vq_isotropic(self, qcart):
        if isinstance(qcart, (jax.Array, jax.core.Tracer)):
            return _isotropic_vq(qcart)
        return _isotropic_vq_np(qcart)

    def q0_average(
        self, geometry: CoulombGeometry, kgrid, *,
        S_cart=None,
        epshead=None,
        static_kappa2=None,
        nsamples: int = 2**18,
        method: str = "sobol",
        qmc_reps: int = 10,
        analytic_sphere: bool = False,
        extra_chi=None,
    ):
        # ``analytic_sphere`` (head_minibz_average): add the analytic
        # Baldereschi-Tosatti sphere term to the q→0 head so vc0_mean is
        # seed-independent (the pure-Sobol mean has a few tiny δq → 8π/|δq|²
        # blow-ups that make it drift between seeds).  nmax 1→3 widens the
        # Voronoi fold (BGW ncell=3) for skewed cells.  Default False keeps
        # the historical pure-Sobol average bit-identical.
        nkx, nky, nkz = (int(s) for s in kgrid)
        kg = (nkx, nky, nkz)
        batches = _sample_q0_minibz_qpoints(
            geometry, kg, nsamples=nsamples, method=method,
            qmc_reps=qmc_reps, analytic_sphere=analytic_sphere, is_2d=False,
        )
        vc0_mean = self._vc0_mean_cached(
            geometry, kg, batches,
            nsamples=nsamples, method=method, qmc_reps=qmc_reps,
            analytic_sphere=analytic_sphere,
        )

        if extra_chi is not None and S_cart is None:
            raise ValueError("q0_average: extra_chi adds to q.S.q; pass S_cart")
        if static_kappa2 is not None:
            if S_cart is not None:
                raise ValueError(
                    "q0_average accepts either static_kappa2 or S_cart, not both")
            kappa2 = np.asarray(static_kappa2, dtype=np.complex128)
            if kappa2.ndim != 0 or float(np.real(kappa2)) <= 0.0:
                raise ValueError("static_kappa2 must be one positive scalar")
            k2 = complex(kappa2)
            if analytic_sphere:
                bvec = np.asarray(geometry.bvec, dtype=np.float64)
                q0sph2 = minibz_inscribed_sphere_r2(bvec, kg, is_2d=False)
                r_sph = float(np.sqrt(q0sph2))
                kappa = np.sqrt(k2)
                analytic = (
                    4.0 * float(geometry.cell_volume) * float(nkx * nky * nkz) / np.pi
                ) * (r_sph - kappa * np.arctan(r_sph / kappa))
            else:
                q0sph2 = 0.0
                analytic = 0.0
            wmeans = []
            for rq in batches:
                rq_np = np.asarray(rq, dtype=np.float64)
                q2 = np.einsum("qi,qi->q", rq_np, rq_np)
                vals = 8.0 * np.pi / (q2 + k2)
                if analytic_sphere:
                    vals = np.where(q2 > q0sph2, vals, 0.0)
                wmeans.append(np.mean(vals) + analytic)
            wcoul0 = np.complex128(np.mean(wmeans))
            return (jnp.asarray(np.complex128(vc0_mean)),
                    jnp.asarray(wcoul0))

        if S_cart is not None:
            rows = None if extra_chi is None else (lambda rq: extra_chi(rq)[None])
            q0sph2 = (
                minibz_inscribed_sphere_r2(
                    np.asarray(geometry.bvec, dtype=np.float64), kg, is_2d=False)
                if analytic_sphere else 0.0
            )
            wcoul0 = np.complex128(self._screened_means(
                batches, [S_cart], rows,
                q0sph2=q0sph2,
                celvol=float(geometry.cell_volume),
                n_kpts=int(nkx * nky * nkz),
            )[0])
            return (jnp.asarray(np.complex128(vc0_mean)),
                    jnp.asarray(wcoul0))

        # Isotropic Ismail-Beigi gamma fallback (epshead-driven).  Kept for
        # back-compat with older runs that don't compute the dipole tensor.
        if epshead is None:
            raise ValueError(
                "GATE bulk_q0_head_source: Bulk3D.q0_average requires one of "
                "S_cart, static_kappa2, or epshead; all three are None")
        bvec = np.asarray(geometry.bvec, dtype=np.float64)
        q0_cart = np.array((0.001, 0.0, 0.0), dtype=np.float64) @ bvec
        q0sq = float(np.dot(q0_cart, q0_cart))
        vc_q0 = 8.0 * np.pi / q0sq
        eps_real = float(np.real(np.asarray(epshead)))
        gamma = (1.0 / eps_real - 1.0) / (q0sq * vc_q0)
        if analytic_sphere:
            wcoul0 = np.complex128(vc0_mean / (1.0 + 8.0 * np.pi * gamma))
        else:
            wmeans = []
            for rq in batches:
                rq_np = np.asarray(rq, dtype=np.float64)
                qsq = np.einsum("ij,ij->i", rq_np, rq_np)
                vq = 8.0 * np.pi / qsq
                wmeans.append(np.mean(vq / (1.0 + vq * qsq * gamma)))
            wcoul0 = np.complex128(np.mean(wmeans))
        return (jnp.asarray(np.complex128(vc0_mean)),
                jnp.asarray(wcoul0))

    def _vc0_mean_cached(self, geometry, kgrid, batches, *,
                         nsamples, method, qmc_reps, analytic_sphere):
        """Cached wrapper over :meth:`_vc0_mean` keyed by exact draw parameters."""
        bvec_bytes = np.ascontiguousarray(geometry.bvec, dtype=np.float64).tobytes()
        key = (
            bvec_bytes, float(geometry.cell_volume), tuple(int(s) for s in kgrid),
            int(nsamples), str(method).lower(), int(qmc_reps), bool(analytic_sphere),
        )
        hit = _VC0_MEAN_CACHE.get(key)
        if hit is not None:
            _VC0_MEAN_CACHE.move_to_end(key)
            return hit
        val = self._vc0_mean(geometry, kgrid, batches, analytic_sphere)
        _VC0_MEAN_CACHE[key] = val
        while len(_VC0_MEAN_CACHE) > _VC0_MEAN_CACHE_ENTRIES:
            _VC0_MEAN_CACHE.popitem(last=False)
        return val

    def _vc0_mean(self, geometry, kgrid, batches, analytic_sphere):
        """``<v(q)>_mBZ`` on one draw (Baldereschi sphere split when asked), host NumPy."""
        if analytic_sphere:
            nkx, nky, nkz = kgrid
            bvec = np.asarray(geometry.bvec, dtype=np.float64)
            q0sph2 = minibz_inscribed_sphere_r2(
                bvec, (nkx, nky, nkz), is_2d=False)
            n_kpts = int(nkx * nky * nkz)
            return np.float64(minibz_average(
                np.zeros(3), [np.asarray(b, dtype=np.float64) for b in batches],
                kind="bulk_3d", celvol=float(geometry.cell_volume),
                n_kpts=n_kpts,
                q0sph2=q0sph2, analytic_sphere=True))
        # vc0_mean: average v(q) across all sampled q-points, mean over reps.
        means = [np.mean(_isotropic_vq_np(rq)) for rq in batches]
        return np.float64(np.mean(means))

    def _screened_means(
        self, batches, S_carts, extra_chi_rows, *,
        shared=False, q0sph2: float = 0.0, celvol: float | None = None,
        n_kpts: int | None = None,
    ):
        """Anisotropic screened ``w0 = <v / (1 - v (q.S.q + chi_extra(q)))>`` of every row, mean of batch means: [Z].

        When ``q0sph2 > 0`` (``analytic_sphere=True``), integrates the inscribed
        sphere ``|q| <= sqrt(q0sph2)`` analytically in radius + S^2 quadrature
        (zero ``1/q^2`` singularity) and averages the Sobol draw strictly outside
        ``q0sph2``, matching :meth:`_vc0_mean` for exact correlated-sample
        cancellation in ``W^c(0) = wcoul0 - vc0``.
        """
        if len(S_carts) == 0:
            return np.empty((0,), dtype=np.complex128)
        S_np = np.ascontiguousarray(
            np.stack([np.asarray(s, dtype=np.complex128) for s in S_carts]))
        q0sph2_f = float(q0sph2)
        if q0sph2_f > 0.0:
            sphere_term = _analytic_sphere_screened_head(
                S_np, q0sph2=q0sph2_f, celvol=float(celvol), n_kpts=int(n_kpts),
                extra_chi_rows=extra_chi_rows,
            )
        else:
            sphere_term = 0.0
        if not shared or jax.process_count() == 1:
            means = []
            for rq in batches:
                extra = None if extra_chi_rows is None else extra_chi_rows(rq)
                means.append(np.asarray(_screened_rows(rq, S_np, extra, q0sph2_f),
                                        dtype=np.complex128))
            return np.mean(np.stack(means, axis=0), axis=0) + sphere_term
        from jax.experimental import multihost_utils
        rank, ranks = jax.process_index(), jax.process_count()
        sums, counts = [], []
        for rq in batches:
            # One share length on every rank (the programs must agree): the
            # last share is padded with a repeated point that the sum masks.
            rq_np = np.asarray(rq, dtype=np.float64)
            n = int(rq_np.shape[0])
            m = -(-n // ranks)
            idx = rank * m + np.arange(m)
            share_np = np.ascontiguousarray(rq_np[np.minimum(idx, n - 1)])
            live_np = idx < n
            extra = None if extra_chi_rows is None else extra_chi_rows(share_np)
            sums.append(np.asarray(
                _screened_sums(share_np, S_np, extra, live_np, q0sph2_f),
                dtype=np.complex128))
            counts.append(n)
        total = np.asarray(multihost_utils.process_allgather(
            np.stack(sums, axis=0), tiled=False), dtype=np.complex128).sum(axis=0)
        return np.mean(total / np.asarray(counts, dtype=np.float64)[:, None], axis=0) + sphere_term

    def q0_average_screened(
        self, geometry: CoulombGeometry, kgrid, *,
        S_carts,
        extra_chi_rows=None,
        nsamples: int = 2**18,
        method: str = "sobol",
        qmc_reps: int = 10,
        analytic_sphere: bool = False,
    ):
        """``q0_average`` at many screened tensors on one draw: ``(vc0_mean, [wcoul0])``.

        ``extra_chi_rows(rq)`` returns every row's ``chi_extra`` [Z, n] on one
        draw batch (None: no extra term). Each draw batch is one program for
        all rows (a metal head has ~20 rows per SC map), so row ``i`` equals
        ``q0_average(S_cart=S_carts[i], extra_chi=...)`` up to round-off (the
        same draw and terms, regrouped sums). The device copy of the draw
        (``qmc_reps x nsamples x 3`` float64, 63 MB at the defaults) and one
        batch's [Z, n] complex rows live only for this call.
        """
        nkx, nky, nkz = (int(s) for s in kgrid)
        kg = (nkx, nky, nkz)
        batches = _sample_q0_minibz_qpoints(
            geometry, kg, nsamples=nsamples, method=method,
            qmc_reps=qmc_reps, analytic_sphere=analytic_sphere, is_2d=False,
        )
        vc0_mean = jnp.asarray(np.complex128(self._vc0_mean_cached(
            geometry, kg, batches,
            nsamples=nsamples, method=method, qmc_reps=qmc_reps,
            analytic_sphere=analytic_sphere,
        )))
        q0sph2 = (
            minibz_inscribed_sphere_r2(
                np.asarray(geometry.bvec, dtype=np.float64), kg, is_2d=False)
            if analytic_sphere else 0.0
        )
        wcoul0 = self._screened_means(
            batches, list(S_carts), extra_chi_rows, shared=True,
            q0sph2=q0sph2,
            celvol=float(geometry.cell_volume),
            n_kpts=int(nkx * nky * nkz),
        )
        return vc0_mean, list(np.asarray(wcoul0, dtype=np.complex128))

    def q0_average_transverse_tensor(
        self, geometry: CoulombGeometry, kgrid, *,
        nsamples: int = 2**18,
        method: str = "sobol",
        qmc_reps: int = 10,
        analytic_sphere: bool = False,
    ) -> np.ndarray:
        """``T_ab = ⟨v(q) t_ab(q̂)⟩_mBZ`` at q=Γ — the bare transverse-
        projector head (bispinor TT), bare units.  See
        :meth:`Slab2D.q0_average_transverse_tensor` for the physics.

        ``analytic_sphere=False`` (the default, matching :meth:`q0_average`)
        is a pure-Sobol mean of a ``1/q²``-singular integrand and inherits
        the SAME infinite-variance estimator problem the scalar 3D head has
        (measured tail index ``alpha≈1.5 < 2``, so ``sigma/sqrt(N)`` is not
        a valid error bar).  Pass ``True`` for a 3D bulk production head — it adds the
        isotropic Baldereschi-Tosatti sphere term exactly as
        :meth:`q0_average` does for the scalar case.  The 2D slab sibling
        is unaffected (marginal ``alpha=2``); this caveat is 3D-only.
        """
        nkx, nky, nkz = (int(s) for s in kgrid)
        bvec = np.asarray(geometry.bvec, dtype=np.float64)
        batches = _sample_q0_minibz_qpoints(
            geometry, (nkx, nky, nkz), nsamples=nsamples, method=method,
            qmc_reps=qmc_reps, analytic_sphere=analytic_sphere, is_2d=False)
        q0sph2 = minibz_inscribed_sphere_r2(bvec, (nkx, nky, nkz), is_2d=False)
        return minibz_transverse_head_avg(
            np.zeros(3), [np.asarray(b) for b in batches], kind="bulk_3d",
            celvol=float(geometry.cell_volume), n_kpts=int(nkx * nky * nkz),
            q0sph2=q0sph2, analytic_sphere=analytic_sphere, adaptive=True)
