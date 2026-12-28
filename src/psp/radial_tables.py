"""psp/radial_tables.py — Build all radial Hankel tables from species data.

Single pass: SpeciesData → q-grid tables for V_loc_sr, ρ_core, and β projectors.
All transforms go through one weighted Hankel kernel with different l.
Tables ship to GPU as JAX arrays via jnp.asarray.

THIS MODULE OWNS THE QE RADIAL QUADRATURE CONVENTIONS (QE 7.4, verified):

* ``_qe_simpsn_weights`` — upflib/simpsn.f90 composite-Simpson weights,
  including the even-n branch.
* ``qe_vloc_radial_scheme`` — local-potential / core-charge integrals run
  over ``msh`` points: the mesh truncated at r > 10 bohr and FORCED ODD
  (Modules/read_pseudo.f90:175-186), with simpsn weights.  Used by QE for
  V_loc (upflib/vloc_mod.f90 init_tab_vloc, both the q>0 tables and the
  q=0 alpha-Z branch) AND for the NLCC core charge (upflib/rhoc_mod.f90
  init_tab_rhc).
* ``qe_beta_radial_scheme`` — β-projector integrals run over EXACTLY
  ``upf%kkbeta`` points (upflib/beta_mod.f90 init_tab_beta), simpsn
  weights — kkbeta is often even, which is why the even-n branch exists.

``psp.radial.build_projectors_qe`` imports these; do not re-implement the
weights anywhere else.  Full-mesh generic-Simpson (or bare-rab rectangle)
integration is the defect class behind the 2026-08-28 KIH diagonal
offsets (-0.08 meV rectangle constant, +0.068 meV FR full-mesh tail,
+0.004 meV β cutoff mismatch) — see tests/test_scalar_psp.py red twins.
"""
from __future__ import annotations

import functools
import math
import numpy as np

from psp.species import SpeciesData

_BESSEL_SMALL_THRESH_NP = (0.2, 0.4, 0.8, 1.3, 1.8, 2.3)
_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)


def erf_np(x) -> np.ndarray:
    """Fast pure-Python/NumPy ``erf`` via ``map(math.erf, ...)`` (no SciPy or JAX import)."""
    arr = np.asarray(x, dtype=np.float64)
    flat = np.fromiter(
        map(math.erf, arr.ravel().tolist()), dtype=np.float64, count=arr.size)
    return flat.reshape(arr.shape)


def _l0_vloc_hankel_impl(
    r_pad,
    vloc_r_pad,
    rho_c_pad,
    w0_pad,
    z_e2,
    q_grid,
    *,
    compute_core: bool,
):
    """Unwrapped batched l=0 Hankel transform for ``vloc`` (+ optional ``nlcc``).

    Shared by :func:`build_all_tables`, :func:`psp.ionic_gspace._ionic_gspace_jit`,
    and :func:`psp.scf_potential._build_v_scf_and_v_loc_jit`.

    Returns ``(tables_vloc, tables_nlcc)`` where ``tables_vloc`` has shape
    ``(n_sp, n_q)`` and ``tables_nlcc`` is ``(n_sp, n_q)`` when
    ``compute_core=True`` else ``None``.
    """
    import jax
    import jax.numpy as jnp
    from psp.radial.radial_jax import spherical_jn_jax

    n_sp = int(r_pad.shape[0])

    def _one_l0(r0, vlr, rcr, w0, ze2):
        safe_r = jnp.where(r0 > 0.0, r0, 1.0)
        erf_over_r = jnp.where(r0 > 0.0, jax.lax.erf(r0) / safe_r, _TWO_OVER_SQRT_PI)
        v_sr = vlr + ze2 * erf_over_r
        rows = jnp.stack([v_sr, rcr], axis=0) if compute_core else v_sr[None, :]
        qr = q_grid[:, None] * r0[None, :]
        j0 = spherical_jn_jax(0, qr)
        return (rows * (r0 * r0 * w0)[None, :]) @ j0.T

    rc_arg = vloc_r_pad if rho_c_pad is None else rho_c_pad
    if n_sp == 1:
        l0 = _one_l0(r_pad[0], vloc_r_pad[0], rc_arg[0], w0_pad[0], z_e2[0])[None]
    else:
        l0 = jax.vmap(_one_l0)(r_pad, vloc_r_pad, rc_arg, w0_pad, z_e2)
    tables_vloc = l0[:, 0, :]
    tables_nlcc = l0[:, 1, :] if compute_core else None
    return tables_vloc, tables_nlcc


def _species_has_vloc(sp: SpeciesData) -> bool:
    """True when ``sp`` provides a local pseudopotential array."""
    if not bool(getattr(sp, "has_vloc", True)):
        return False
    vloc_r = getattr(sp, "vloc_r", None)
    return vloc_r is not None and np.asarray(vloc_r).size > 0


def _pack_l0_vloc_radial_arrays(
    species_list: list[SpeciesData],
    *,
    include_nlcc: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack per-species truncated radial grids for batched l=0 Hankel transforms.

    Returns ``(r_pad, vloc_r_pad, rho_c_pad, w0_pad, z_e2, has_vloc, has_nlcc)``.
    """
    n_sp = len(species_list)
    if n_sp == 0:
        empty2 = np.zeros((0, 0), dtype=np.float64)
        empty1 = np.zeros((0,), dtype=np.float64)
        empty_b = np.zeros((0,), dtype=bool)
        return empty2, empty2, empty2, empty2, empty1, empty_b, empty_b

    schemes = [qe_vloc_radial_scheme(sp.r, sp.rab) for sp in species_list]
    max_msh = max(m for m, _ in schemes)
    r_pad = np.zeros((n_sp, max_msh), dtype=np.float64)
    vloc_r_pad = np.zeros((n_sp, max_msh), dtype=np.float64)
    rho_c_pad = np.zeros((n_sp, max_msh), dtype=np.float64)
    w0_pad = np.zeros((n_sp, max_msh), dtype=np.float64)
    z_e2 = np.zeros((n_sp,), dtype=np.float64)
    has_vloc = np.zeros((n_sp,), dtype=bool)
    has_nlcc = np.zeros((n_sp,), dtype=bool)
    for i, (sp, (msh, w0_np)) in enumerate(zip(species_list, schemes)):
        r_pad[i, :msh] = sp.r[:msh]
        w0_pad[i, :msh] = w0_np
        if _species_has_vloc(sp):
            vloc_r_pad[i, :msh] = sp.vloc_r[:msh]
            z_e2[i] = float(sp.z_valence) * 2.0
            has_vloc[i] = True
        if include_nlcc and bool(getattr(sp, "has_nlcc", False)):
            rho_c_pad[i, :msh] = sp.rho_core_r[:msh]
            has_nlcc[i] = True
    return r_pad, vloc_r_pad, rho_c_pad, w0_pad, z_e2, has_vloc, has_nlcc


@functools.lru_cache(maxsize=1)
def _get_l0_vloc_hankel_jit():
    """Return a fused GPU batched l=0 Hankel kernel computing ``erf(r)/r`` on device."""
    import jax

    @functools.partial(jax.jit, static_argnames=("compute_core",))
    def _l0_vloc_hankel(
        r_pad, vloc_r_pad, rho_c_pad, w0_pad, z_e2, q_grid, *, compute_core: bool,
    ):
        return _l0_vloc_hankel_impl(
            r_pad, vloc_r_pad, rho_c_pad, w0_pad, z_e2, q_grid,
            compute_core=compute_core,
        )

    return _l0_vloc_hankel


def _spherical_jn_taylor_np(l: int, x: np.ndarray, x2: np.ndarray, n_terms: int = 12) -> np.ndarray:
    """Small-x Horner Taylor series for spherical Bessel j_l(x) on NumPy arrays."""
    double_fact = 1.0
    for k in range(1, 2 * l + 2, 2):
        double_fact *= float(k)
    acc = np.ones_like(x, dtype=np.float64)
    for k in range(n_terms, 0, -1):
        denom = float(2 * k * (2 * l + 2 * k + 1))
        acc = 1.0 - acc * (x2 / denom)
    if l == 0:
        xl = np.ones_like(x, dtype=np.float64)
    elif l == 1:
        xl = x
    elif l == 2:
        xl = x2
    elif l == 3:
        xl = x * x2
    elif l == 4:
        xl = x2 * x2
    elif l == 5:
        xl = x * (x2 * x2)
    else:
        xl = x ** l
    return (xl / double_fact) * acc


def spherical_jn_np(l: int, x) -> np.ndarray:
    """Pure-NumPy spherical Bessel j_l(x), matching ``scipy.special.spherical_jn`` to <= 4e-15."""
    x_arr = np.asarray(x, dtype=np.float64)
    x2 = x_arr * x_arr
    if 0 <= l <= 5:
        thresh = _BESSEL_SMALL_THRESH_NP[l]
        small = np.abs(x_arr) < thresh
        sx = np.where(np.abs(x_arr) < _BESSEL_SMALL_THRESH_NP[0], 1.0, x_arr)
        inv = 1.0 / sx
        inv2 = inv * inv
        sinx = np.sin(sx)
        cosx = np.cos(sx)
        if l == 0:
            large, n_terms = sinx * inv, 6
        elif l == 1:
            large, n_terms = (sinx * inv - cosx) * inv, 7
        elif l == 2:
            large, n_terms = ((3.0 * inv2 - 1.0) * sinx - 3.0 * inv * cosx) * inv, 9
        elif l == 3:
            large, n_terms = ((15.0 * inv2 - 6.0) * inv * sinx - (15.0 * inv2 - 1.0) * cosx) * inv, 10
        elif l == 4:
            inv4 = inv2 * inv2
            large = ((105.0 * inv4 - 45.0 * inv2 + 1.0) * sinx - (105.0 * inv2 - 10.0) * inv * cosx) * inv
            n_terms = 11
        else:
            inv4 = inv2 * inv2
            large = ((945.0 * inv4 - 420.0 * inv2 + 15.0) * inv * sinx - (945.0 * inv4 - 105.0 * inv2 + 1.0) * cosx) * inv
            n_terms = 12
        jl_small = _spherical_jn_taylor_np(l, x_arr, x2, n_terms=n_terms)
        return np.where(small, jl_small, large)

    # For l >= 6: Taylor for |x| < 0.1, upward recurrence for |x| > l,
    # and renormalized Miller backward recurrence for 0.1 <= |x| <= l.
    ax = np.abs(x_arr)
    small = ax < 0.1
    up = ax > float(l)
    out = np.empty_like(x_arr, dtype=np.float64)
    if np.any(small):
        xs = x_arr[small]
        out[small] = _spherical_jn_taylor_np(l, xs, xs * xs, n_terms=12)
    if np.any(up):
        xu = x_arr[up]
        j_prev = np.sin(xu) / xu
        j_curr = (j_prev - np.cos(xu)) / xu
        for n in range(1, l):
            j_next = (2 * n + 1) / xu * j_curr - j_prev
            j_prev, j_curr = j_curr, j_next
        out[up] = j_curr
    mid = (~small) & (~up)
    if np.any(mid):
        xm = x_arr[mid]
        j0_exact = np.sin(xm) / xm
        l_start = max(int(l) + 40, int(np.ceil(np.max(np.abs(xm)))) + 40)
        jn_lo = np.ones_like(xm)
        jn_hi = np.zeros_like(xm)
        jl_unnorm = np.zeros_like(xm)
        for n in range(l_start, 0, -1):
            jn_prev = (2 * n + 1) / xm * jn_lo - jn_hi
            if n - 1 == l:
                jl_unnorm = jn_prev.copy()
            jn_hi, jn_lo = jn_lo, jn_prev
            peak = np.max(np.abs(jn_lo))
            if peak > 1e100:
                scale_down = 1.0 / peak
                jn_lo *= scale_down
                jn_hi *= scale_down
                jl_unnorm *= scale_down
        out[mid] = jl_unnorm * (j0_exact / jn_lo)
    return out


# ---------------------------------------------------------------------------
# Table builders — QE-convention twins of the batched build_all_tables rows
# ---------------------------------------------------------------------------

def projector_table(sp: SpeciesData, ip: int, q: np.ndarray) -> np.ndarray:
    """Beta projector form factor: ∫ (β(r)/r) j_l(qr) r² dr.

    QE convention: simpsn over exactly kkbeta points
    (upflib/beta_mod.f90 init_tab_beta).
    """
    from psp.radial.radial_jax import _spherical_hankel_table_np

    kkb, w = qe_beta_radial_scheme(sp.r, sp.rab, sp.kkbeta)
    return _spherical_hankel_table_np(
        int(sp.proj_l[ip]), sp.r[:kkb], sp.beta_r[ip][:kkb], q, w)


def _odd_double_factorial(n: int) -> float:
    """Return ``n!!`` for positive odd ``n`` (and ``(-1)!! = 1``)."""
    value = 1
    for factor in range(n, 0, -2):
        value *= factor
    return float(value)


def projector_reduced_origin(sp: SpeciesData, ip: int) -> float:
    r"""Exact regular value ``lim_(q->0) F_l(q)/q^l`` as a radial moment.

    Uses QE's ``qe_beta_radial_scheme`` (exact ``kkbeta`` composite-Simpson
    mesh) so ``G_l(0)`` is strictly consistent with ``F_l(q)/q^l`` for ``q > 0``
    under 4-point cubic interpolation near the origin.
    """
    l = int(sp.proj_l[ip])
    kkb, weights = qe_beta_radial_scheme(
        sp.r, sp.rab, int(getattr(sp, "kkbeta", 0)))
    moment = np.sum(
        np.asarray(sp.beta_r[ip], dtype=np.float64)[:kkb]
        * sp.r[:kkb] ** (l + 2) * weights)
    return float(moment / _odd_double_factorial(2 * l + 1))


def _reduced_projector_second_derivative(
    q: np.ndarray,
    l: int,
    H_lp1: np.ndarray,
    J_lp2: np.ndarray,
    origin_moment: float,
) -> np.ndarray:
    r"""Canonical Bessel-recurrence algebra for ``d2(F_l/q^l)/dq2``.

    ``H_lp1 = int beta(r) j_(l+1)(qr) r^2 dr`` and
    ``J_lp2 = int r beta(r) j_(l+2)(qr) r^2 dr``.  For ``q > 0``,

    ``G_l'' = J_(l+2)/q^l - H_(l+1)/q^(l+1)``.

    The two terms have a finite analytic limit at the origin.  Evaluating
    that limit as the radial moment, instead of subtracting singular terms,
    is essential for the exact Gamma-point Hessian.
    """
    q = np.asarray(q, dtype=np.float64)
    out = np.empty_like(H_lp1, dtype=np.float64)
    nonzero = q > 0.0
    out[nonzero] = (
        J_lp2[nonzero] / q[nonzero] ** l
        - H_lp1[nonzero] / q[nonzero] ** (l + 1)
    )
    out[~nonzero] = -origin_moment / _odd_double_factorial(2 * l + 3)
    return out


def alpha_z(sp: SpeciesData, vol: float) -> float:
    """G=0 local potential: (4π/Ω) ∫ r·[r·V_loc(r) + Z·e²] dr.

    QE convention (upflib/vloc_mod.f90 init_tab_vloc, q=0 branch): simpsn
    over msh points — the r ≤ 10 truncated, forced-odd mesh.  Integrating
    the FULL mesh instead picks up the r > 10 tail where the tabulated
    vloc deviates from -Z·e²/r in the last digits — a pseudo-DEPENDENT
    constant on every KIH diagonal (+0.068 meV for the FR Si pseudo,
    -0.0008 meV for the SR one; measured 2026-08-28).
    """
    e2 = 2.0
    msh, w = qe_vloc_radial_scheme(sp.r, sp.rab)
    integrand = sp.r[:msh] * (sp.r[:msh] * sp.vloc_r[:msh] + sp.z_valence * e2)
    return float(4.0 * np.pi * np.sum(integrand * w) / vol)


# ---------------------------------------------------------------------------
# Build all tables for all species in one pass
# ---------------------------------------------------------------------------

def _simpson_weights(n_r: int) -> np.ndarray:
    """Simpson 1/3 quadrature weights for a uniform n_r-point grid."""
    sw = np.ones(n_r, dtype=np.float64)
    sw[1:-1:2] = 4.0 / 3.0
    sw[2:-1:2] = 2.0 / 3.0
    sw[0] = sw[-1] = 1.0 / 3.0
    return sw


def _qe_simpsn_weights(n: int) -> np.ndarray:
    """QE's composite-Simpson weights, upflib/simpsn.f90 EXACTLY.

    Odd n: the standard 1/3, 4/3, 2/3, ..., 4/3, 1/3.  Even n: QE's
    even-mesh branch — the last point gets weight 0 and the one before it
    net 1/3 (interior 2/3 minus the closing 1/3), i.e. the standard odd
    rule on the first n-1 points.  β integrals in QE run over exactly
    ``upf%kkbeta`` points (often even — 196 for the PseudoDojo Si UPFs),
    so matching QE's V_NL requires this branch, not a parity fix-up.
    """
    w = np.zeros(n, dtype=np.float64)
    i = np.arange(2, n)                      # 1-based interior 2..n-1
    w[1:n - 1] = np.abs((i % 2) - 2) * 2.0   # even i -> 4, odd i -> 2
    if n % 2 == 1:
        w[0] += 1.0
        w[n - 1] += 1.0
    else:
        w[0] += 1.0
        w[n - 2] -= 1.0
    return w / 3.0


def qe_vloc_radial_scheme(
    r: np.ndarray,
    rab: np.ndarray | None,
) -> tuple[int, np.ndarray]:
    """QE's radial quadrature for local-potential/core-charge integrals.

    Returns ``(msh, weights)``; integrate ``f[:msh] · weights``.

    Matches QE exactly (verified against QE 7.4 sources):
    - Modules/read_pseudo.f90:175-186 — the integration mesh is truncated at
      ``rcut = 10`` bohr (msh = 1-based index of the first r > 10, or the full
      mesh) and then FORCED ODD: ``msh = 2*((msh+1)/2) - 1``.
    - upflib/simpsn.f90 — composite-Simpson weights on the (odd) truncated
      mesh, times ``rab``.

    Consumed by upflib/vloc_mod.f90 init_tab_vloc (q>0 tables AND the q=0
    alpha-Z branch) and upflib/rhoc_mod.f90 init_tab_rhc (NLCC).

    A bare ``rab`` (rectangle-rule) weighting is NOT equivalent: by
    Euler–Maclaurin its error against Simpson is ~ -(h²/12)·f'(0), and the
    alpha-Z integrand r·(r·V_loc + Z·e²) has f'(0) = Z·e² exactly — a
    pseudo-independent, band-independent constant that showed up as a
    -0.08 meV offset on every KIH diagonal (Si, h = 0.01).  The full-mesh
    tail (r > 10, where tabulated vloc deviates from -Z·e²/r in the last
    digits) added a further pseudo-DEPENDENT constant (+0.068 meV for the
    FR Si pseudo).  Both vanish with QE's scheme.
    """
    r = np.asarray(r, dtype=float)
    n = len(r)
    above = np.nonzero(r > 10.0)[0]
    msh = int(above[0]) + 1 if above.size else n     # 1-based, as in QE
    msh = 2 * ((msh + 1) // 2) - 1                   # forced odd
    w = _qe_simpsn_weights(msh)
    if rab is not None:
        w = w * np.asarray(rab, dtype=float)[:msh]
    else:
        w = w * (float(r[1] - r[0]) if n > 1 else 1.0)
    return msh, w


def qe_beta_radial_scheme(
    r: np.ndarray,
    rab: np.ndarray | None,
    kkbeta: int,
) -> tuple[int, np.ndarray]:
    """QE's radial quadrature for β-projector integrals.

    Returns ``(kkb, weights)``; integrate ``f[:kkb] · weights``.

    upflib/beta_mod.f90 init_tab_beta: ``simpson(upf%kkbeta, aux, rab)``
    — EXACTLY kkbeta points (max cutoff_radius_index over the betas; often
    EVEN, 196 for the PseudoDojo Si UPFs, hence the even-n simpsn branch),
    NOT the full mesh.  ONCVPSP l=2 betas end on ~1e-4 nonzero values at
    the cutoff index, where full-mesh generic weights disagree with QE —
    measured as a +0.004 meV constant on every V_NL diagonal.

    ``kkbeta <= 0`` falls back to the full mesh (UPF without cutoff index).
    """
    r = np.asarray(r, dtype=float)
    n = len(r)
    kkb = int(kkbeta) if kkbeta else n
    kkb = min(max(kkb, 1), n)
    w = _qe_simpsn_weights(kkb)
    if rab is not None:
        w = w * np.asarray(rab, dtype=float)[:kkb]
    else:
        w = w * (float(r[1] - r[0]) if n > 1 else 1.0)
    return kkb, w


def build_all_tables(
    species_list: list[SpeciesData],
    q_max: float,
    n_q: int = 4000,
    *,
    projectors: bool = True,
    include_vloc: bool = True,
    include_nlcc: bool = True,
    derivatives: bool = True,
    second_derivatives: bool = False,
    return_device: bool = False,
) -> dict:
    """Build Hankel tables for all species on a uniform q-grid.

    Parameters
    ----------
    projectors : bool
        When ``False``, builds only the l=0 rows (vloc + nlcc) and sets
        ``proj_tables`` / ``deriv_tables`` to ``None``.
    include_vloc : bool
        When ``False``, skips ``vloc`` and ``nlcc`` (unused by
        ``build_vnl_setup`` and ``hubbard_ops.build_atwfc_setup``).
    include_nlcc : bool
        When ``False``, skips the NLCC core-charge Hankel transform row even
        for species carrying NLCC (zero rows returned to preserve shape).
    derivatives : bool
        When ``False`` (and ``second_derivatives=False``), skips the
        ``H_{l+1}`` derivative Hankel pass (unused by ``kin_ion``, ``run_nscf``,
        ``kpm_dos``) and sets ``deriv_tables`` to ``None``.
    second_derivatives : bool
        Opt in to the ``l+2`` pass for analytic ``G''_l(q)`` (uniform contact).
    return_device : bool
        When ``True``, keeps ``vloc``, ``nlcc``, projector, and derivative
        tables on device as ``jax.Array`` (avoiding GPU→CPU→GPU round-trips)
        and includes ``q_device`` in the returned dict.
    """
    import jax.numpy as jnp
    from psp.radial.radial_jax import spherical_hankel_table_multi_l_jax

    q = np.linspace(0.0, max(q_max, 1e-8), n_q)
    n_sp = len(species_list)
    q_j = jnp.asarray(q, dtype=jnp.float64)

    need_derivs = bool(derivatives) or bool(second_derivatives)

    if include_vloc:
        if n_sp == 0:
            vloc = (jnp.zeros((0, n_q), dtype=jnp.float64)
                    if return_device else np.zeros((0, n_q), dtype=np.float64))
            nlcc = (jnp.zeros((0, n_q), dtype=jnp.float64)
                    if return_device else np.zeros((0, n_q), dtype=np.float64))
            has_vloc = np.zeros((0,), dtype=bool)
            has_nlcc = np.zeros((0,), dtype=bool)
        else:
            # ── vloc + core (batched l=0 fused on GPU with jax.lax.erf) ──
            # QE convention for BOTH: simpsn over the r <= 10 truncated odd
            # mesh (msh) — upflib/vloc_mod.f90 init_tab_vloc and
            # upflib/rhoc_mod.f90 init_tab_rhc integrate ``DO ir = 1, msh``.
            (r_pad, vloc_r_pad, rho_c_pad, w0_pad,
             z_e2, has_vloc, has_nlcc) = _pack_l0_vloc_radial_arrays(
                species_list, include_nlcc=bool(include_nlcc))
            compute_core = bool(include_nlcc and np.any(has_nlcc))
            l0_vloc_hankel = _get_l0_vloc_hankel_jit()
            vloc_dev, nlcc_dev = l0_vloc_hankel(
                jnp.asarray(r_pad, dtype=jnp.float64),
                jnp.asarray(vloc_r_pad, dtype=jnp.float64),
                jnp.asarray(rho_c_pad, dtype=jnp.float64) if compute_core else None,
                jnp.asarray(w0_pad, dtype=jnp.float64),
                jnp.asarray(z_e2, dtype=jnp.float64),
                q_j,
                compute_core=compute_core,
            )
            if return_device:
                vloc = vloc_dev
                nlcc = (nlcc_dev if compute_core
                        else jnp.zeros((n_sp, n_q), dtype=jnp.float64))
            else:
                vloc = np.asarray(vloc_dev)
                nlcc = (np.asarray(nlcc_dev) if compute_core
                        else np.zeros((n_sp, n_q), dtype=np.float64))
    else:
        vloc = None
        nlcc = None
        has_vloc = None
        has_nlcc = None

    proj_tables = []
    reduced_origins = []
    deriv_tables = [] if need_derivs else None
    second_deriv_tables = [] if second_derivatives else None

    for i, sp in enumerate(species_list):
        if not projectors:
            continue

        # ── Projector forward [+ deriv [+ second_deriv]] tables ──
        # β integrals use QE's convention (upflib/beta_mod.f90 init_tab_beta):
        # simpsn weights over EXACTLY kkbeta points, NOT the full mesh.
        kkb, wb_np = qe_beta_radial_scheme(
            sp.r, sp.rab, int(getattr(sp, "kkbeta", 0)))
        n_proj = int(sp.n_proj)
        if n_proj == 0:
            empty = (jnp.zeros((0, n_q), dtype=jnp.float64)
                     if return_device else np.zeros((0, n_q), dtype=np.float64))
            proj_tables.append(empty)
            reduced_origins.append(np.zeros((0,), dtype=np.float64))
            if need_derivs:
                deriv_tables.append(empty)
            if second_derivatives:
                second_deriv_tables.append(empty)
            continue

        rb_j = jnp.asarray(sp.r[:kkb], dtype=jnp.float64)
        wb_j = jnp.asarray(wb_np, dtype=jnp.float64)
        ls = np.asarray(sp.proj_l, dtype=int)

        # Forward F_l: integrand is (β/r), Bessel order l_p
        beta_over_r = np.asarray(sp.beta_r, dtype=np.float64)[:, :kkb]  # (n_proj, kkb)
        families = [beta_over_r]
        if need_derivs:
            # Deriv raw H_{l+1}: integrand is β(r) = (β/r)·r, Bessel order l_p+1
            beta_full = beta_over_r * sp.r[None, :kkb]                  # (n_proj, kkb)
            families.append(beta_full)
        if second_derivatives:
            families.append(beta_full * sp.r[None, :kkb])

        # Group all requested (family, projector) rows by Bessel order and run
        # ONE multi-order GPU Hankel transform sharing one qr/sin/cos grid.
        orders_tuple = tuple(int(v) for v in np.unique(
            np.concatenate([ls + order for order in range(len(families))])))
        grouped_requests = []
        f_groups = []
        for l_val in orders_tuple:
            reqs = [(order, np.flatnonzero(ls + order == l_val))
                    for order in range(len(families))]
            reqs = [(order, idx) for order, idx in reqs if len(idx)]
            grouped_requests.append(reqs)
            radial_rows = np.concatenate(
                [families[order][idx] for order, idx in reqs], axis=0)
            f_groups.append(jnp.asarray(radial_rows, dtype=jnp.float64))

        transformed_groups = spherical_hankel_table_multi_l_jax(
            orders_tuple, rb_j, tuple(f_groups), q_j, wb_j)

        if return_device:
            family_pieces: list[list[jnp.ndarray]] = [[] for _ in range(len(families))]
            family_idx: list[list[np.ndarray]] = [[] for _ in range(len(families))]
            for reqs, block in zip(grouped_requests, transformed_groups):
                offset = 0
                total_rows = int(block.shape[0])
                for order, idx in reqs:
                    n_rows = len(idx)
                    piece = (block if (offset == 0 and n_rows == total_rows)
                             else block[offset:offset + n_rows])
                    family_pieces[order].append(piece)
                    family_idx[order].append(idx)
                    offset += n_rows
            identity_perm = np.arange(n_proj, dtype=np.int32)
            family_dev: list[jnp.ndarray] = []
            for order in range(len(families)):
                pieces = family_pieces[order]
                cat = pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces, axis=0)
                inv_perm = np.argsort(np.concatenate(family_idx[order])).astype(np.int32)
                if not np.array_equal(inv_perm, identity_perm):
                    cat = jnp.take(cat, jnp.asarray(inv_perm, dtype=jnp.int32), axis=0)
                family_dev.append(cat)
            F_dev = family_dev[0]
            H_dev = family_dev[1] if need_derivs else None
            if second_derivatives:
                J_dev = family_dev[2]
                q_pos = q_j > 0.0
                q_safe = jnp.where(q_pos, q_j, 1.0)
                gpp_rows = []
                for ip, l_val in enumerate(ls):
                    lv = int(l_val)
                    origin_moment = float(np.sum(
                        beta_full[ip] * sp.r[:kkb] ** (lv + 3) * wb_np))
                    origin_val = -origin_moment / _odd_double_factorial(2 * lv + 3)
                    gpp_row = jnp.where(
                        q_pos,
                        J_dev[ip] / (q_safe ** lv) - H_dev[ip] / (q_safe ** (lv + 1)),
                        origin_val,
                    )
                    gpp_rows.append(gpp_row)
                Gpp_dev = jnp.stack(gpp_rows, axis=0)
            else:
                Gpp_dev = None
            proj_tables.append(F_dev)
            reduced_origins.append(np.asarray([
                projector_reduced_origin(sp, ip) for ip in range(n_proj)
            ], dtype=np.float64))
            if need_derivs:
                deriv_tables.append(H_dev)
            if second_derivatives:
                second_deriv_tables.append(Gpp_dev)
        else:
            family_tables = [np.zeros((n_proj, n_q), dtype=np.float64)
                             for _ in range(len(families))]
            for reqs, block in zip(grouped_requests, transformed_groups):
                block_np = np.asarray(block)
                offset = 0
                for order, idx in reqs:
                    family_tables[order][idx] = block_np[offset:offset + len(idx)]
                    offset += len(idx)
            F_table = family_tables[0]
            H_table = family_tables[1] if need_derivs else None
            if second_derivatives:
                J_table = family_tables[2]
                Gpp_table = np.empty_like(F_table)
                for ip, l_val in enumerate(ls):
                    origin_moment = float(np.sum(
                        beta_full[ip] * sp.r[:kkb] ** (int(l_val) + 3) * wb_np))
                    Gpp_table[ip] = _reduced_projector_second_derivative(
                        q, int(l_val), H_table[ip], J_table[ip], origin_moment)
            proj_tables.append(F_table)
            reduced_origins.append(np.asarray([
                projector_reduced_origin(sp, ip) for ip in range(n_proj)
            ], dtype=np.float64))
            if need_derivs:
                deriv_tables.append(H_table)
            if second_derivatives:
                second_deriv_tables.append(Gpp_table)

    return dict(
        q=q,
        q_device=q_j if return_device else None,
        dq=float(q[1] - q[0]) if n_q > 1 else 1.0,
        vloc=vloc,
        nlcc=nlcc,
        has_vloc=has_vloc,
        has_nlcc=has_nlcc,
        proj_tables=proj_tables if projectors else None,
        reduced_origins=reduced_origins if projectors else None,
        deriv_tables=deriv_tables if (projectors and need_derivs) else None,
        second_deriv_tables=(
            second_deriv_tables if (projectors and second_derivatives) else None),
    )
