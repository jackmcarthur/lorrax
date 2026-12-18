"""2D slab (Ismail-Beigi) Coulomb truncation along the c axis.

  v_2D(q+G) = (8π/|q+G|²) · (1 − exp(−zc·|q‖+G‖|) cos((qz+Gz)·zc)),  zc = π/b_z

``⟨v⟩`` and ``⟨v/(1 − v qᵀSq)⟩`` at Γ are evaluated on the exact Wigner--Seitz
Duffy--Gauss ladder issued by :func:`~vcoul.minibz.slab_minibz_photon_cubature`
— the same receipt, nodes, and weights consumed by the packed bispinor Γ
completion (``gw.head_correction.complete_static_slab_photon_q0``).
"""
from __future__ import annotations

from dataclasses import dataclass
import logging

import jax
import jax.numpy as jnp
import numpy as np

from vcoul.base import SysDim, v_qG_single
from vcoul.geometry import CoulombGeometry
from vcoul.minibz import (minibz_average, minibz_inscribed_sphere_r2,
                          minibz_voronoi_batches, slab_minibz_photon_cubature)

__all__ = ["Slab2D", "SlabQ0Certificate", "Q0_RULE_EXACT"]

#: The production q→0 cell-average rule: exact mini-lattice Wigner--Seitz
#: polygon, Γ-to-edge Duffy triangulation, graded radial 16/24/32 Gauss ladder.
Q0_RULE_EXACT = "wigner_seitz_polygon"

# Same mixed absolute+relative budget the packed completion applies to its
# own polygon ladder (``gw.head_correction``
# ``_STATIC_PHOTON_POLYGON_CONVERGENCE_{ATOL,RTOL}``); the two consumers
# assert convergence of the same provider ladder, so the budget is one
# number written twice rather than two policies.
_Q0_LADDER_RTOL = 1.0e-8
_Q0_LADDER_ATOL = 1.0e-12

_Q0_RULE_ANNOUNCED: set[object] = set()

#: A service is independently installable and imports no ``common.log``: it logs on the
#: ``lorrax.`` namespace directly (the handlers in ``common.log`` sit on that root).
_LOG = logging.getLogger("lorrax.vcoul")


@dataclass(frozen=True)
class SlabQ0Certificate:
    """Public certificate for one exact slab q=0 cell average."""

    orders: tuple[int, ...]
    physical_counts: tuple[int, ...]
    polygon_edges: int
    final_error_ratio: float


def _announce_q0_rule(line: str, *, key=None) -> None:
    """Name the q→0 rule that answered, once per process per geometry/rule key."""
    dedup_key = line if key is None else key
    if dedup_key in _Q0_RULE_ANNOUNCED:
        return
    _Q0_RULE_ANNOUNCED.add(dedup_key)
    _LOG.debug(line)


class Slab2D:
    """Ismail-Beigi slab-truncated Coulomb kernel, ``sys_dim = 2``.

    ``v(q+G) = 8π/|K|² · [1 − e^{−z_c|K_∥|} cos(K_z z_c)] / Ω`` in Ry with
    ``K = q+G`` Cartesian (1/bohr) and ``z_c = π / b3_z``
    (:meth:`truncation_half_height`); zero at ``K = 0``.  Requires ``b1, b2``
    in the Cartesian xy plane and ``b3`` along +z; anything else refuses.

    Methods
    -------
    v_qG(geometry, qvec_wrapped, comps_qG)
        One q through :func:`~vcoul.base.v_qG_table`; complex128 ``(nG,)``.
    q0_average(geometry, kgrid, *, S_cart=None, epshead=None,
               rule=Q0_RULE_EXACT, certificate_fn=None, ...)
        ``(⟨v⟩, ⟨v/(1 − v qᵀSq)⟩)`` over the Γ mini-BZ cell in BARE units
        (Ry·bohr³), evaluated on the exact Wigner–Seitz polygon cubature
        (:func:`~vcoul.minibz.slab_minibz_photon_cubature`).  ``rule`` must be
        ``Q0_RULE_EXACT``; ``certificate_fn`` receives the :class:`SlabQ0Certificate`.
        ``analytic_sphere=True`` and ``static_kappa2`` refuse.
    q0_average_transverse_tensor(geometry, kgrid)
        The bare transverse head tensor on the same receipt.
    v_head_minibz_avg(geometry, kgrid, shift_frac, ...)
        Mini-BZ average of the (optionally Gaussian-filtered) slab kernel
        around a finite shift.
    """

    sys_dim = SysDim.SLAB_2D

    @staticmethod
    def _truncation_half_height_from_bvec(bvec) -> float:
        """Return the incumbent ``zc = pi / b3z`` slab convention.

        The Ismail--Beigi kernel in this class is defined only for the
        repository's Cartesian orientation: ``b1,b2`` lie in ``xy`` and
        ``b3`` points along ``+z``.  A negative ``b3z`` is not another
        spelling of the same supported geometry; taking ``abs(b3z)`` would
        silently invent an orientation convention outside this owner.
        """
        bvec = np.asarray(bvec, dtype=np.float64)
        if bvec.shape != (3, 3) or not np.all(np.isfinite(bvec)):
            raise ValueError(
                "Slab2D requires finite (3,3) Cartesian reciprocal rows")
        in_plane_scale = max(
            float(np.linalg.norm(bvec[0, :2])),
            float(np.linalg.norm(bvec[1, :2])), 1.0)
        if max(abs(float(bvec[0, 2])), abs(float(bvec[1, 2]))) > (
                1.0e-12 * in_plane_scale):
            raise ValueError(
                "Slab2D requires b1 and b2 in the Cartesian xy plane")
        b3_scale = max(in_plane_scale, abs(float(bvec[2, 2])), 1.0)
        if (float(bvec[2, 2])
                <= 128.0 * np.finfo(np.float64).eps * b3_scale
                or np.linalg.norm(bvec[2, :2]) > 1.0e-12 * b3_scale):
            raise ValueError(
                "Slab2D requires a finite nonzero b3 directed along "
                "Cartesian +z; reversed or tilted slab orientation is "
                "unsupported")
        return float(np.pi / float(bvec[2, 2]))

    @classmethod
    def truncation_half_height(cls, geometry: CoulombGeometry) -> float:
        """Return the supported slab's Ismail--Beigi half-height."""
        return cls._truncation_half_height_from_bvec(geometry.bvec)

    def _v_bare_per_q(self, qf, gvec_q, *, bvec_f, fact,
                      bdot=None, fft_grid=None):
        """Ismail-Beigi slab truncation.  See the base Protocol.

        Arithmetic order is the shipped production order — ``v_reg * fact``
        rather than ``v / cell_volume``, and ``sqrt(x² + y²)`` rather than
        ``linalg.norm``; both differ from the old class spelling in the
        last ulp, and this path is bit-compared against the pre-port table.
        """
        del bdot, fft_grid
        zc = self._truncation_half_height_from_bvec(bvec_f)
        qG_frac = qf[:, None] + gvec_q                        # (3, nG)
        qG_cart = bvec_f.T @ qG_frac                          # (3, nG)
        denom = np.sum(qG_cart * qG_cart, axis=0)             # (nG,)
        denom_zero = denom < 1e-12
        denom_safe = np.where(denom_zero, 1.0, denom)
        kxy = np.sqrt(qG_cart[0]**2 + qG_cart[1]**2)
        kz = qG_cart[2]
        f2d = 1.0 - np.exp(-zc * kxy) * np.cos(kz * zc)
        v_reg = (8.0 * np.pi / denom_safe) * f2d
        v = np.where(denom_zero, 0.0, v_reg * fact)
        return v, denom

    def v_qG(self, geometry: CoulombGeometry, qvec_wrapped,
             comps_qG) -> jax.Array:
        return v_qG_single(self, geometry, qvec_wrapped, comps_qG)

    def v_head_minibz_avg(
        self, geometry: CoulombGeometry, kgrid, shift_frac, *,
        alpha: float | None = None,
        kind: str = "slab",
        nsamples: int = 2**18,
        method: str = "sobol",
        qmc_reps: int = 10,
        n_coarse: int = 250_000,
    ) -> float:
        """Mini-BZ CELL AVERAGE of the slab Coulomb head at a FINITE shift.

        ``shift_frac`` — fractional ``Q + G*`` (the smallest-|Q+G|
        umklapp).  Returns ``<v_slab(Q+G*)>_mBZ`` in **bare** units (no
        ``1/celvol``).  In-plane pure adaptive MC — the 2D head is a ``|Q|``
        cusp, not a ``1/q²`` pole, so no inscribed-sphere split (BGW
        ``minibzaverage_2d``, ``minibzaverage.f90:97-186``).  ``kind`` picks
        the bare ``slab`` or the Gaussian ``slab_lr`` (b26p SR/LR) channel.

        This is the finite-q cell-average path §16.4 flagged missing for the
        2D slab (the stored ``V_qmunu`` body uses a POINT value); it shares
        the single-source :func:`~vcoul.minibz.minibz_average` with the 3D
        head and the BSE per-Q ``eval_vq`` head.

        UNWIRED: zero callers as of the extraction.  It is the only route
        from the GW side to ``_minibz_kernel_bare(kind="slab"/"slab_lr")``
        — a capability awaiting a caller, not a duplicate.
        """
        nkx, nky, nkz = (int(s) for s in kgrid)
        bvec = np.asarray(geometry.bvec, dtype=np.float64)
        zc = self.truncation_half_height(geometry)
        shift_cart = np.asarray(shift_frac, dtype=np.float64) @ bvec
        dq = minibz_voronoi_batches(
            bvec, (nkx, nky, nkz), nsamples=nsamples, method=method,
            qmc_reps=qmc_reps, nmax=3, is_2d=True)
        q0sph2 = minibz_inscribed_sphere_r2(bvec, (nkx, nky, nkz), is_2d=True)
        return minibz_average(
            shift_cart, dq, kind=kind, celvol=float(geometry.cell_volume),
            n_kpts=int(nkx * nky * nkz), q0sph2=q0sph2,
            alpha=alpha, zc=zc,
            analytic_sphere=False, adaptive=True, n_coarse=n_coarse)

    def q0_average(
        self, geometry: CoulombGeometry, kgrid, *,
        S_cart=None,
        epshead=None,
        static_kappa2=None,
        rule: str = Q0_RULE_EXACT,
        nsamples: int = 2**18,
        method: str = "sobol",
        qmc_reps: int = 10,
        analytic_sphere: bool = False,
        extra_chi=None,
        pade_lambda=None,
        pade_model: str | None = None,
        certificate_fn=None,
    ):
        """``(⟨v⟩, ⟨v/(1 − v qᵀSq)⟩)`` over the Γ mini-BZ cell, bare units.

        Evaluated on the exact mini-lattice Wigner--Seitz polygon cubature
        issued by :func:`~vcoul.minibz.slab_minibz_photon_cubature`
        (``rule=Q0_RULE_EXACT``).  ``nsamples``/``method``/``qmc_reps`` are
        accepted for API parity with :class:`Bulk3D` and ignored.
        ``analytic_sphere=True`` refuses (2D has no Baldereschi sphere).
        ``epshead`` (no ``S_cart``) keeps the Ismail--Beigi gamma model on the
        same exact nodes.

        Optional 2D finite-q screening turnover models (both preserve exact
        ``q->0`` slope ``S_cart`` and Herglotz passivity in the UHP):

        * ``pade_model in (None, "pade_chi")`` with ``pade_lambda >= 0`` (bohr²):
          ``chi_00(q) = (qᵀ S q) / (1 + pade_lambda * q_par²)``.
        * ``pade_model == "sheet_2d"`` with ``pade_lambda >= 0`` (bohr², default 0):
          exact ``G_z != 0`` slab-depolarized 2D sheet response
          ``chi_2D(q) = L_z (qᵀ S q) / (1 + pade_lambda * q_par²)``,
          ``W_00(q) = v(q) + (v(q)² / L_z) * chi_2D(q) / (1 - (4π/q_par) chi_2D(q))``.
        """
        del nsamples, method, qmc_reps
        if extra_chi is not None:
            raise ValueError(
                "GATE slab_q0_metallic_unsupported: extra_chi (the metallic "
                "finite-q intraband response) is defined for the 3D bulk head "
                "only; the 2D metallic q->0 head is unsupported.  Fix: run a "
                "2D slab only on gapped systems (or use sys_dim=3 for bulk "
                "metals).  doc: docs/services/vcoul.md.")
        if static_kappa2 is not None:
            raise ValueError(
                "GATE slab_q0_metallic_unsupported: static_kappa2 is the 3D "
                "Thomas-Fermi model; the 2D metallic q->0 head requires its "
                "separate |q| kernel.  Fix: run a 2D slab only on gapped "
                "systems (or use sys_dim=3 for bulk metals).  "
                "doc: docs/services/vcoul.md.")
        if rule != Q0_RULE_EXACT:
            raise ValueError(
                "GATE slab_q0_rule_unknown: the slab q->0 cell average has "
                f"one rule; got rule={rule!r}, want {Q0_RULE_EXACT!r}.  "
                f"Fix: drop the argument to take {Q0_RULE_EXACT!r}.  "
                "doc: docs/services/vcoul.md.")
        if analytic_sphere:
            raise ValueError(
                "GATE slab_q0_analytic_sphere_unavailable: "
                "head_minibz_average/analytic_sphere is unsupported for slabs; "
                f"got analytic_sphere=True, want False.  The rule {Q0_RULE_EXACT!r} "
                "integrates the exact Wigner-Seitz cell, and there is no "
                "Baldereschi-Tosatti sphere in 2D (the slab head is a |q| "
                "cusp, not a 1/q^2 pole).  Fix: unset head_minibz_average on "
                "a sys_dim=2 deck.  doc: docs/services/vcoul.md.")
        return self._q0_average_wigner_seitz(
            geometry, kgrid, S_cart=S_cart, epshead=epshead,
            pade_lambda=pade_lambda, pade_model=pade_model,
            certificate_fn=certificate_fn)

    @staticmethod
    def _normalize_pade_args(n_rows: int, pade_lambda, pade_model: str | None):
        """Validate optional 2D turnover parameters; return ``(mode, lam_vec)``."""
        mode = None if pade_model is None else str(pade_model).strip().lower()
        if mode in ("", "off", "none"):
            mode = None
        if mode is not None and mode not in ("pade_chi", "sheet_2d"):
            raise ValueError(
                "GATE slab_q0_pade_model_unknown: unsupported 2D turnover model "
                f"{pade_model!r}; expected None, 'pade_chi', or 'sheet_2d'.")
        if pade_lambda is None:
            if mode is None:
                return None, None
            lam_vec = np.zeros(max(n_rows, 1), dtype=np.float64)
        else:
            lam_arr = np.asarray(pade_lambda, dtype=np.float64)
            if lam_arr.ndim == 0:
                lam_vec = np.full(max(n_rows, 1), float(lam_arr), dtype=np.float64)
            elif lam_arr.ndim == 1 and int(lam_arr.shape[0]) == int(n_rows):
                lam_vec = np.ascontiguousarray(lam_arr, dtype=np.float64)
            else:
                raise ValueError(
                    f"GATE slab_q0_pade_lambda_shape: got shape {lam_arr.shape}, "
                    f"expected scalar or ({n_rows},).")
            if not np.all(np.isfinite(lam_vec)) or np.any(lam_vec < 0.0):
                raise ValueError(
                    "GATE slab_q0_pade_lambda_nonnegative: 2D Padé turnover "
                    f"lambda must be finite and >= 0 bohr^2; got {lam_vec!r}.")
            if mode is None:
                mode = "pade_chi"
        return mode, lam_vec

    def q0_average_screened(
        self, geometry: CoulombGeometry, kgrid, *,
        S_carts,
        extra_chi_rows=None,
        pade_lambda=None,
        pade_model: str | None = None,
        rule: str = Q0_RULE_EXACT,
        nsamples: int = 2**18,
        method: str = "sobol",
        qmc_reps: int = 10,
        analytic_sphere: bool = False,
        certificate_fn=None,
    ):
        """Vectorized ``q0_average`` over many ``S_cart`` tensors on one cached receipt.

        Returns ``(vc0_mean, [wcoul0_0, ...])`` matching
        :meth:`~vcoul.bulk_3d.Bulk3D.q0_average_screened`.
        """
        del nsamples, method, qmc_reps
        if extra_chi_rows is not None:
            raise ValueError(
                "GATE slab_q0_metallic_unsupported: extra_chi_rows (the "
                "metallic finite-q intraband response) is defined for the 3D "
                "bulk head only; the 2D metallic q->0 head is unsupported.  "
                "Fix: run a 2D slab only on gapped systems (or use sys_dim=3 "
                "for bulk metals).  doc: docs/services/vcoul.md.")
        if rule != Q0_RULE_EXACT:
            raise ValueError(
                "GATE slab_q0_rule_unknown: the slab q->0 cell average has "
                f"one rule; got rule={rule!r}, want {Q0_RULE_EXACT!r}.  "
                f"Fix: drop the argument to take {Q0_RULE_EXACT!r}.  "
                "doc: docs/services/vcoul.md.")
        if analytic_sphere:
            raise ValueError(
                "GATE slab_q0_analytic_sphere_unavailable: "
                "head_minibz_average/analytic_sphere is unsupported for slabs; "
                f"got analytic_sphere=True, want False.  The rule {Q0_RULE_EXACT!r} "
                "integrates the exact Wigner-Seitz cell, and there is no "
                "Baldereschi-Tosatti sphere in 2D (the slab head is a |q| "
                "cusp, not a 1/q^2 pole).  Fix: unset head_minibz_average on "
                "a sys_dim=2 deck.  doc: docs/services/vcoul.md.")
        base_kernel = self if type(self) is Slab2D else Slab2D()
        receipt = slab_minibz_photon_cubature(
            base_kernel, geometry, tuple(int(s) for s in kgrid))
        S_list = [np.asarray(s, dtype=np.complex128) for s in S_carts]
        n_rows = len(S_list)
        mode, lam_vec = self._normalize_pade_args(n_rows, pade_lambda, pade_model)
        L_z = 2.0 * float(receipt.slab_zc)
        if n_rows > 0:
            S_arr = np.stack(S_list, axis=0)  # (Z, 3, 3)
            # Pack the symmetric quadratic form q^T S q into 6 monomials so
            # all Z rows evaluate via two small real BLAS GEMMs per chunk.
            S6 = np.stack((
                S_arr[:, 0, 0],
                S_arr[:, 1, 1],
                S_arr[:, 2, 2],
                S_arr[:, 0, 1] + S_arr[:, 1, 0],
                S_arr[:, 0, 2] + S_arr[:, 2, 0],
                S_arr[:, 1, 2] + S_arr[:, 2, 1],
            ), axis=0)  # (6, Z)
            S6_re = np.ascontiguousarray(S6.real, dtype=np.float64)
            S6_im = np.ascontiguousarray(S6.imag, dtype=np.float64)
        else:
            S6_re = S6_im = None

        ladder = []
        for chunk in receipt.chunks:
            n_valid = int(chunk.physical_count)
            weight = np.asarray(
                chunk.sample_weight[:n_valid], dtype=np.float64)
            q_cart = np.asarray(chunk.q_cart[:n_valid], dtype=np.float64)
            v = np.asarray(chunk.D_raw[:n_valid, 0, 0], dtype=np.float64)
            measure = float(np.sum(weight))
            if not np.isfinite(measure) or measure <= 0.0:
                raise ValueError(
                    "GATE slab_q0_polygon_measure: cubature_measure got: "
                    f"{measure!r} at order={chunk.order}; want: finite and "
                    "> 0; why: the slab q->0 cell average requires a "
                    "positive normalized polygon measure.")
            wv = weight * v
            vc0 = complex(float(np.sum(wv)) / measure)
            if n_rows == 0:
                wcoul0_vec = None
            else:
                wcoul0_vec = np.zeros(n_rows, dtype=np.complex128)
                wv_norm = wv / measure
                w_norm = weight / measure
                q_blk = max(512, min(8192, 65536 // max(n_rows, 1)))
                for s in range(0, n_valid, q_blk):
                    e = min(s + q_blk, n_valid)
                    qb = q_cart[s:e]
                    qx, qy, qz = qb[:, 0], qb[:, 1], qb[:, 2]
                    Q6 = np.stack(
                        (qx * qx, qy * qy, qz * qz, qx * qy, qx * qz, qy * qz),
                        axis=1,
                    )
                    qSq = (Q6 @ S6_re) + 1j * (Q6 @ S6_im)
                    if mode is None:
                        qSq *= -v[s:e, None]
                        qSq += 1.0
                        np.reciprocal(qSq, out=qSq)
                        wcoul0_vec += wv_norm[s:e] @ qSq
                    elif mode == "pade_chi":
                        qpar2 = qx * qx + qy * qy
                        chi = qSq / (1.0 + qpar2[:, None] * lam_vec[None, :])
                        chi *= -v[s:e, None]
                        chi += 1.0
                        np.reciprocal(chi, out=chi)
                        wcoul0_vec += wv_norm[s:e] @ chi
                    else:  # "sheet_2d"
                        qpar2 = qx * qx + qy * qy
                        qpar = np.sqrt(np.maximum(qpar2, 1.0e-300))
                        chi2d = (L_z * qSq) / (1.0 + qpar2[:, None] * lam_vec[None, :])
                        denom = 1.0 - (4.0 * np.pi / qpar[:, None]) * chi2d
                        vb = v[s:e]
                        wc_blk = ((vb * vb / L_z)[:, None]) * (chi2d / denom)
                        wcoul0_vec += wv_norm[s:e].sum() + (w_norm[s:e] @ wc_blk)
            ladder.append((int(chunk.order), vc0, wcoul0_vec))

        vc0_mean = ladder[-1][1]
        wcoul0_final = ladder[-1][2]
        certificate = self._require_q0_ladder_converged(receipt, ladder)
        if certificate_fn is not None:
            certificate_fn(certificate)
        if not np.isfinite(vc0_mean) or (
                wcoul0_final is not None and not np.all(np.isfinite(wcoul0_final))):
            raise ValueError(
                "GATE slab_q0_polygon_nonfinite: q0_cell_average got: "
                f"<v>={vc0_mean!r}; want: all finite; "
                "why: non-finite Coulomb heads cannot enter screening.")
        out_list = (
            [] if wcoul0_final is None
            else list(np.asarray(wcoul0_final, dtype=np.complex128))
        )
        return jnp.asarray(vc0_mean, dtype=jnp.complex128), out_list

    def _q0_average_wigner_seitz(
        self, geometry: CoulombGeometry, kgrid, *, S_cart, epshead,
        pade_lambda=None, pade_model: str | None = None,
        certificate_fn=None,
    ):
        """The production rule: the provider's exact WS/Duffy ladder.

        Nothing is re-derived here.  The nodes ``q``, the normalized
        weights ``w`` and the kernel value ``v = D_raw[:, 0, 0]`` are read
        straight off the authenticated receipt the packed completion
        consumes, so ``⟨v⟩`` here and ``bare_D_mean[0, 0]`` there are the
        same reduction of the same numbers.
        """
        # ``slab_minibz_photon_cubature`` authenticates the EXACT service
        # kernel type (a lorrax (wfn, meta)-facing subclass is not it), so
        # the canonical kernel is constructed when ``self`` is a subclass.
        # ``_v_bare_per_q`` is inherited, so this is the same arithmetic.
        base_kernel = self if type(self) is Slab2D else Slab2D()
        receipt = slab_minibz_photon_cubature(
            base_kernel, geometry, tuple(int(s) for s in kgrid))
        S2 = None if S_cart is None else np.asarray(
            S_cart, dtype=np.complex128)
        mode, lam_vec = self._normalize_pade_args(1, pade_lambda, pade_model)
        lam0 = 0.0 if lam_vec is None else float(lam_vec[0])
        L_z = 2.0 * float(receipt.slab_zc)
        ladder = []
        for chunk in receipt.chunks:
            n_valid = int(chunk.physical_count)
            weight = np.asarray(
                chunk.sample_weight[:n_valid], dtype=np.float64)
            q_cart = np.asarray(chunk.q_cart[:n_valid], dtype=np.float64)
            v = np.asarray(chunk.D_raw[:n_valid, 0, 0], dtype=np.float64)
            measure = float(np.sum(weight))
            if not np.isfinite(measure) or measure <= 0.0:
                raise ValueError(
                    "GATE slab_q0_polygon_measure: cubature_measure got: "
                    f"{measure!r} at order={chunk.order}; want: finite and "
                    "> 0; why: the slab q->0 cell average requires a "
                    "positive normalized polygon measure.")
            vc0 = complex(np.sum(weight * v) / measure)
            if S2 is None:
                wcoul0 = None
            else:
                qSq = np.einsum(
                    "qi,ij,qj->q", q_cart, S2, q_cart, optimize=True)
                if mode is None:
                    integrand = v / (1.0 - v * qSq)
                elif mode == "pade_chi":
                    qpar2 = q_cart[:, 0] ** 2 + q_cart[:, 1] ** 2
                    chi = qSq / (1.0 + lam0 * qpar2)
                    integrand = v / (1.0 - v * chi)
                else:  # "sheet_2d"
                    qpar2 = q_cart[:, 0] ** 2 + q_cart[:, 1] ** 2
                    qpar = np.sqrt(np.maximum(qpar2, 1.0e-300))
                    chi2d = (L_z * qSq) / (1.0 + lam0 * qpar2)
                    integrand = v + (v * v / L_z) * (chi2d / (1.0 - (4.0 * np.pi / qpar) * chi2d))
                wcoul0 = complex(np.sum(weight * integrand) / measure)
            ladder.append((int(chunk.order), vc0, wcoul0))
        vc0_mean = ladder[-1][1]
        wcoul0 = ladder[-1][2]
        certificate = self._require_q0_ladder_converged(receipt, ladder)
        if certificate_fn is not None:
            certificate_fn(certificate)
        if wcoul0 is None:
            wcoul0 = self._q0_epshead_gamma_average(
                geometry, receipt, epshead)
        if not (np.isfinite(vc0_mean) and np.isfinite(wcoul0)):
            raise ValueError(
                "GATE slab_q0_polygon_nonfinite: q0_cell_average got: "
                f"<v>={vc0_mean!r}, <W>={wcoul0!r}; want: both finite; "
                "why: non-finite Coulomb heads cannot enter screening.")
        return (jnp.asarray(vc0_mean, dtype=jnp.complex128),
                jnp.asarray(wcoul0, dtype=jnp.complex128))

    @staticmethod
    def _require_q0_ladder_converged(receipt, ladder) -> SlabQ0Certificate:
        """Refuse an unconverged ladder; announce the certificate once."""
        ratios = []
        for index in range(1, len(ladder)):
            component_ratios = []
            for slot in (1, 2):
                previous, current = ladder[index - 1][slot], ladder[index][slot]
                if previous is None or current is None:
                    continue
                prev_arr = np.asarray(previous)
                curr_arr = np.asarray(current)
                delta = np.abs(curr_arr - prev_arr)
                scale = np.maximum(np.abs(prev_arr), np.abs(curr_arr))
                curr_abs = np.abs(curr_arr)
                if not (np.all(np.isfinite(delta))
                        and np.all(np.isfinite(scale))
                        and np.all(np.isfinite(curr_abs))):
                    raise ValueError(
                        "GATE slab_q0_polygon_nonfinite: ladder_diagnostics "
                        f"got: delta={delta!r}, scale={scale!r}, "
                        f"current_abs={curr_abs!r}; want: all finite; "
                        "why: the fixed cubature ladder needs a valid "
                        "convergence certificate.")
                component_ratios.append(
                    float(np.max(delta / (_Q0_LADDER_ATOL + _Q0_LADDER_RTOL * scale))))
            if component_ratios:
                ratios.append(max(component_ratios))
        if not ratios:
            raise ValueError(
                "GATE slab_q0_polygon_nonfinite: comparable_ladder_pairs "
                f"got: 0 from orders={receipt.orders!r}; want: at least one; "
                "why: the slab q->0 average needs a convergence comparison.")
        if ratios[-1] > 1.0:
            raise ValueError(
                "GATE slab_q0_polygon_not_converged: the final polygon "
                "Duffy--Gauss order pair "
                f"{receipt.orders[-2]}->{receipt.orders[-1]} did not converge "
                "the slab q->0 cell average under the mixed absolute+relative "
                f"budget: error_ratio={ratios[-1]:.3e} > 1 "
                f"(atol={_Q0_LADDER_ATOL:.1e}, rtol={_Q0_LADDER_RTOL:.1e}).  "
                "The provider ladder is fixed; refusing the head rather than "
                "accepting a caller dial.")
        # Dedup key excludes per-frequency ``error_ratio`` so multi-frequency
        # / multi-tensor slab runs announce the cubature rule once per process.
        announce_key = (
            Q0_RULE_EXACT,
            len(receipt.polygon_vertices),
            tuple(int(v) for v in receipt.orders),
            tuple(int(v) for v in receipt.physical_counts),
        )
        _announce_q0_rule(
            f"[vcoul] q0_average rule = {Q0_RULE_EXACT} (production): exact "
            f"Wigner-Seitz polygon, {len(receipt.polygon_vertices)} edges, "
            f"orders {receipt.orders}, nodes {receipt.physical_counts}; "
            f"<v>={ladder[-1][1].real:.9g} a.u.; ladder error_ratio="
            f"{ratios[-1]:.3e} (<= 1 required).  Same receipt the packed "
            "Gamma completion consumes.",
            key=announce_key)
        return SlabQ0Certificate(
            orders=tuple(int(v) for v in receipt.orders),
            physical_counts=tuple(int(v) for v in receipt.physical_counts),
            polygon_edges=len(receipt.polygon_vertices),
            final_error_ratio=float(ratios[-1]),
        )

    @staticmethod
    def _q0_epshead_gamma_average(geometry, receipt, epshead):
        """Historical Ismail-Beigi gamma model, on the exact nodes."""
        if epshead is None:
            raise ValueError(
                "GATE slab_q0_head_source: the slab q->0 screened head needs "
                "either S_cart (the anisotropic q^2 tensor) or epshead (the "
                "Ismail-Beigi gamma model); both are None")
        bvec = np.asarray(geometry.bvec, dtype=np.float64)
        zc = float(receipt.slab_zc)
        q0_cart = np.asarray((0.001, 0.0, 0.0), dtype=np.float64) @ bvec
        q0len = float(np.linalg.norm(q0_cart))
        vc_q0 = (1.0 - np.exp(-q0len * zc)) / (q0len * q0len)
        eps_real = float(np.real(np.asarray(epshead)))
        gamma = (1.0 / eps_real - 1.0) / ((q0len * q0len) * vc_q0)
        chunk = receipt.chunks[-1]
        n_valid = int(chunk.physical_count)
        weight = np.asarray(chunk.sample_weight[:n_valid], dtype=np.float64)
        kxy = np.linalg.norm(
            np.asarray(chunk.q_cart[:n_valid, :2], dtype=np.float64), axis=1)
        vc_q = (1.0 - np.exp(-kxy * zc)) / (kxy * kxy)
        wq = vc_q / (1.0 + vc_q * (kxy * kxy) * gamma)
        return complex(
            8.0 * np.pi * float(np.sum(weight * wq) / np.sum(weight)))

    def q0_average_transverse_tensor(
        self, geometry: CoulombGeometry, kgrid, *,
        analytic_sphere: bool = False,
    ) -> np.ndarray:
        """``T_ab = ⟨v_slab(q) t_ab(q̂)⟩_mBZ`` at q=Γ — the bare Coulomb-
        gauge transverse-projector head (bispinor TT), bare units (no
        ``1/celvol``), on the exact rule :meth:`q0_average` uses.

        The nodes, weights and ``D_TT = COULOMB_GAUGE_TT_SIGN · v · P_T``
        are read off the receipt of
        :func:`~vcoul.minibz.slab_minibz_photon_cubature`, the same one the
        charge head and the direct four-current Γ head
        (``gw.photon_direct_head``) average on, so the bare TT tile in V
        and the head that subtracts it are one reduction of one set of
        numbers. The graded ladder's last pair must converge under the
        charge head's budget or the call refuses.  ``analytic_sphere`` is
        refused as in :meth:`q0_average`: a slab has no Baldereschi sphere.
        """
        from vcoul.minibz import COULOMB_GAUGE_TT_SIGN
        if analytic_sphere:
            raise ValueError(
                "GATE slab_q0_analytic_sphere_unavailable: the slab TT "
                "q->0 head integrates the exact Wigner-Seitz polygon; there "
                "is no Baldereschi-Tosatti sphere in 2D.  Fix: pass "
                "analytic_sphere=False.  doc: docs/services/vcoul.md.")
        receipt = slab_minibz_photon_cubature(
            Slab2D(), geometry, tuple(int(s) for s in kgrid))
        ladder = []
        for chunk in receipt.chunks:
            n_valid = int(chunk.physical_count)
            weight = np.asarray(chunk.sample_weight[:n_valid], np.float64)
            tt = np.asarray(chunk.D_raw[:n_valid, 1:, 1:], np.float64)
            ladder.append(np.einsum("q,qab->ab", weight, tt)
                          / (float(np.sum(weight)) * COULOMB_GAUGE_TT_SIGN))
        delta = float(np.max(np.abs(ladder[-1] - ladder[-2])))
        scale = float(np.max(np.abs(ladder[-1])))
        ratio = delta / (_Q0_LADDER_ATOL + _Q0_LADDER_RTOL * scale)
        if not np.all(np.isfinite(ladder[-1])) or not ratio <= 1.0:
            raise ValueError(
                "GATE slab_q0_polygon_not_converged: the TT q->0 head's "
                f"Duffy--Gauss orders {receipt.orders[-2]}->"
                f"{receipt.orders[-1]} differ by {delta:.3e} (error_ratio "
                f"{ratio:.3e} > 1); the provider ladder is fixed.")
        return ladder[-1]
