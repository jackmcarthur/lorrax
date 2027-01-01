"""
psp/dft_operators.py — Plane-wave DFT Hamiltonian: build, apply, differentiate.

Canonical module for all DFT Hamiltonian operations.  Other modules
(kin_ion_io, get_dipole_mtxels, davidson) should call these
functions rather than reimplementing operator construction.

Public API (Hamiltonian construction + application):
  HamiltonianK         — per-k data: T_diag, V_scf, G-indices, VNL Z/E, h_diag, mask
  setup_H_k_from_kvec  — build HamiltonianK from k-vector (standalone/Davidson)
  apply_H_k            — fused JIT H|ψ⟩, psi_box donated; 2 ms on A100 for Si
  build_matrix_k       — full ⟨m|H|n⟩ matrix
  dense_matrix_k       — H_k(sG, s'G') on the whole G-sphere (complete basis)

Public API (G-vector layout):
  padded_gvectors       — the loader's FIXED-shape (nk, ngkmax, 3) table
                          + pad mask, as a PaddedGVectors.  THE ROUTE
                          every operator in this package takes.
  generate_gvectors_k   — one k's RAGGED (ngk[ik], 3) G-list.  Retained
                          as the D10 comparison reference (and for
                          misc/ scripts); no production consumer left.

Public API (per-component builders):
  build_T_diag_from_kvec — |k+G|² + G-indices from an explicit k-vector + ecutwfc
  build_V_scf           — combine V_loc + V_H + V_xc (+ B_xc·σ) into one array
  compute_V_H_and_V_xc_noncollinear — V_H, v_xc, B_xc from ρ and m (magnetic runs)
  local_potential       — V ψ on the grid, scalar or 2x2 spin-matrix V_scf
  compute_V_H_and_V_xc  — @jax.jit: V_H (Poisson) + V_xc (PBE GGA) in 1.2 ms cached
  build_h_diag          — preconditioner diagonal: T + V_loc(G=0) + V_NL_diag

Public API (uniform kinetic gauge actions):
  apply_kinetic_velocity_to_ket — dT/dK applied to a ket block
  apply_kinetic_contact_to_ket  — d2T/dK2 applied to a ket block

V_scf = V_loc + V_H + V_xc is a single (nx,ny,nz) real-space potential.
The caller builds it from charge_density.py (V_xc, V_H) and
build_projectors_qe.py (V_loc), then passes it to setup_H_k_from_kvec.

Normalization: ⟨m|O|n⟩ = Σ_{s,G} conj(ψ_m[s,G]) · (O ψ)_n[s,G].
No volume prefactors.  Ortho-FFT convention for local potentials:
(V ψ)_G = FFT_ortho(V(r) · IFFT_ortho(ψ_box))_G.

ngkmax padding: setup_H_k_from_kvec accepts ngkmax to pad all arrays
to uniform size. Explicit Hamiltonian operands let the planned Davidson
solve reuse compilation across k-points. The mask field on
HamiltonianK zeros padding in apply_H_k and build_matrix_k.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
import jax
import jax.numpy as jnp

from common.fft_helpers import (  # 3-D fields: all three axes
    SphereBoxPlan,
    active_sphere_plan,
)
from ffi import _services
_services.ensure_on_path()
from vcoul import fft_box_g2, fft_box_g_cart, slab_2d_truncation_factor
from psp.gvec_utils import compute_ngkmax as _compute_ngkmax
compute_ngkmax = _compute_ngkmax


# ═══════════════════════════════════════════════════════════════════════
#  Data structures
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class HamiltonianK:
    """Everything needed to apply H at one k-point.

    Built by ``setup_H_k_from_kvec``, consumed by ``apply_H_k`` and ``build_matrix_k``.
    """
    # Kinetic: T|ψ⟩_G = T_diag[G] · ψ_G
    T_diag: jax.Array               # (nG,) float64 — |k+G|² in Ry

    # Local self-consistent potential: V_scf = V_loc + V_H + V_xc; a magnetic
    # run carries the spin matrix (2, 2, nx, ny, nz) complex128 (build_V_scf)
    V_scf: jax.Array                # (nx, ny, nz) float64 — Ry

    # G-vector map: FFT-box indices for the valid G-vectors at this k
    Gx: jax.Array                   # (nG,) int32
    Gy: jax.Array                   # (nG,) int32
    Gz: jax.Array                   # (nG,) int32

    # Nonlocal: Kleinman–Bylander projectors (dense, all channels concatenated)
    vnl_Z: jax.Array                # (total_R, nG) complex128
    vnl_E: object                   # dense array or CompactVNLCoupling pytree

    # Preconditioner diagonal (for Davidson): h_diag = T + v_of_0 + V_NL_diag
    h_diag: jax.Array               # (nG_padded,) float64 — QE's g_psi convention

    # G-vector mask: True for valid, False for padding
    mask: jax.Array                  # (nG_padded,) bool

    nG: int                          # actual (unpadded) count
    fft_grid: tuple[int, int, int]


# ═══════════════════════════════════════════════════════════════════════
#  Poisson solver
# ═══════════════════════════════════════════════════════════════════════

def _poisson_reciprocal_geometry(
    fft_grid: tuple[int, int, int],
    bdot: jnp.ndarray,
    bvec: jnp.ndarray | None,
    blat: float | jnp.ndarray | None,
    truncation_2d: bool,
    *,
    need_g_cart: bool = False,
):
    """One reciprocal-grid/G2 source for scalar and transverse Poisson."""
    nx2, ny2, nz2 = (int(s) for s in fft_grid)
    G2 = fft_box_g2((nx2, ny2, nz2), bdot=bdot, device=True)
    zero_mask = ((jnp.arange(nx2)[:, None, None] == 0)
                 & (jnp.arange(ny2)[None, :, None] == 0)
                 & (jnp.arange(nz2)[None, None, :] == 0))
    G2_safe = jnp.where(zero_mask, 1.0, G2)

    G_cart = None
    f2d = None
    if (truncation_2d or need_g_cart) and bvec is not None and blat is not None:
        B = jnp.asarray(bvec, dtype=jnp.float64) * jnp.asarray(blat, dtype=jnp.float64)
        G_cart = fft_box_g_cart((nx2, ny2, nz2), B, device=True, layout="channels_first")
        if truncation_2d:
            zc = jnp.pi / B[2, 2]
            kxy = jnp.sqrt(G_cart[0] ** 2 + G_cart[1] ** 2)
            f2d = slab_2d_truncation_factor(kxy, G_cart[2], zc)
    return G2_safe, zero_mask, G_cart, f2d


def poisson_potential_from_rhoG(
    rho_G: jnp.ndarray,
    bdot: jnp.ndarray,
    bvec: jnp.ndarray | None = None,
    blat: float | jnp.ndarray | None = None,
    truncation_2d: bool = True,
    *,
    _geometry=None,
) -> jnp.ndarray:
    """Solve Poisson equation: V(G) = 8π ρ(G) / |G|² (G≠0), V(G=0) = 0.

    If truncation_2d=True, applies Ismail-Beigi 2D slab truncation:
        v_2D(G) = v_3D(G) × (1 − e^{−|G_xy|·L_z/2} · cos(G_z·L_z/2))
    """
    rho_G = jnp.asarray(rho_G)
    if rho_G.ndim < 3:
        raise ValueError(
            "rho_G must have at least three FFT axes; "
            f"got shape {tuple(int(s) for s in rho_G.shape)}")
    fft_grid = tuple(int(s) for s in rho_G.shape[-3:])
    geometry = (_poisson_reciprocal_geometry(
        fft_grid, bdot, bvec, blat, truncation_2d)
        if _geometry is None else _geometry)
    G2_safe, zero_mask, _G_cart, f2d = geometry

    V_G = 8.0 * jnp.pi * rho_G / G2_safe

    if f2d is not None:
        V_G = V_G * jnp.where(zero_mask, 0.0, f2d)
    else:
        V_G = jnp.where(zero_mask, 0.0, V_G)

    full = SphereBoxPlan.full(fft_grid)
    return jnp.real(full.compact_to_rbox(V_G.astype(jnp.complex128), norm='ortho'))


def transverse_potential_from_current(
    current_r: jnp.ndarray,
    bdot: jnp.ndarray,
    bvec: jnp.ndarray,
    blat: float,
    truncation_2d: bool,
    *,
    tt_metric_sign: float,
    transverse_hartree: bool,
) -> jnp.ndarray:
    """The transverse direct field (:func:`_transverse_potential_from_current`).

    The one producer of ``A[J]`` for the one-shot (``gw.hartree``) and the SC
    rebuild (``gw.sc_iteration``), so the deck key
    ``bispinor_transverse_hartree`` acts here and nowhere else: True returns
    the compiled function's result; False returns an exact zero field of the
    same shape ``(3, nx, ny, nz)``, dtype and placement without solving, so
    ``<m|alpha.A|n>`` is zero in every consumer.
    """
    if not bool(transverse_hartree):
        return jnp.zeros(jnp.shape(current_r), dtype=jnp.float64)
    if not np.isfinite(float(tt_metric_sign)):
        raise ValueError(
            f"tt_metric_sign must be finite; got {tt_metric_sign!r}")
    return _transverse_potential_from_current(
        current_r, bdot, bvec, jnp.asarray(blat, dtype=jnp.float64), truncation_2d,
        tt_metric_sign=jnp.asarray(float(tt_metric_sign), dtype=jnp.float64))


@functools.partial(jax.jit, static_argnames=("truncation_2d",))
def _transverse_potential_from_current(
    current_r: jnp.ndarray,
    bdot: jnp.ndarray,
    bvec: jnp.ndarray,
    blat: float | jnp.ndarray,
    truncation_2d: bool,
    *,
    tt_metric_sign: float | jnp.ndarray,
) -> jnp.ndarray:
    r"""Periodic Coulomb-gauge direct field from ``J = j/c``.

    ``current_r`` has shape ``(3, nx, ny, nz)`` and contains the signed
    occupied Dirac-current vertices ``Psi^dagger alpha_i Psi``.  The result
    is the three real-space fields

    ``A_i(G) = s_TT v(G) (delta_ij - G_i G_j/G^2) J_j(G)``.

    The scalar :func:`poisson_potential_from_rhoG` remains the sole owner of
    ``v(G)``, including the Ry ``8*pi/G^2`` prefactor, the 2-D slab factor,
    FFT normalisation, and the periodic ``G=0`` zero.  The geometric
    projector comes from the public matrix-free
    ``vcoul.apply_transverse_projector`` SSOT; its tensor API serves finite-q
    photon tiles through that same formula.  ``tt_metric_sign`` is required
    rather than respelled here; the caller passes
    ``vcoul.COULOMB_GAUGE_TT_SIGN``.
    Consequently an exchange mini-BZ/head value can never enter this direct
    periodic solve.
    """
    J_r = jnp.asarray(current_r, dtype=jnp.float64)
    if J_r.ndim != 4 or int(J_r.shape[0]) != 3:
        raise ValueError(
            "current_r must have shape (3,nx,ny,nz); "
            f"got {tuple(int(s) for s in J_r.shape)}")

    fft_grid = tuple(int(s) for s in J_r.shape[-3:])
    geometry = _poisson_reciprocal_geometry(
        fft_grid, bdot, bvec, blat, truncation_2d, need_g_cart=True)
    G2_safe, zero_mask, G_cart, _f2d = geometry
    if G_cart is None:
        raise ValueError(
            "transverse current requires bvec and blat for its Cartesian "
            "projector")

    from ffi import _services
    _services.ensure_on_path()
    from vcoul import apply_transverse_projector
    full = SphereBoxPlan.full(fft_grid)
    J_G = full.rbox_to_compact(J_r.astype(jnp.complex128), norm='ortho')
    J_transverse_G = jnp.moveaxis(apply_transverse_projector(
        jnp.moveaxis(G_cart, 0, -1), jnp.moveaxis(J_G, 0, -1),
        jnp.where(zero_mask, 0.0, G2_safe)), -1, 0)
    J_transverse_G = jnp.where(
        (~zero_mask)[None, ...], J_transverse_G,
        jnp.zeros_like(J_transverse_G))

    sign = jnp.asarray(tt_metric_sign, dtype=jnp.float64)
    return poisson_potential_from_rhoG(
        sign * J_transverse_G, bdot, bvec, blat, truncation_2d,
        _geometry=geometry)


def _as_loader(wfn):
    """The ``WfnLoader`` behind ``wfn`` — never a second file handle if
    one can be avoided.

    Re-opening the file costs a fresh ``(ngktot, 3)`` G-table on the
    host (hundreds of MB at CrI3-class ``ngktot``), so the legacy
    ``WFNReader`` fallback exists only for tests that still hold the old
    reader object.
    """
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader as _WFNLoader
    if isinstance(wfn, _WFNLoader):
        return wfn
    return _WFNLoader(wfn._filename)


@dataclass(frozen=True)
class PaddedGVectors:
    """Every k's paired representative/G-list at one fixed G shape.

    This is the *native* layout of ``WfnLoader.gvecs()``: the loader
    stores the G table padded to the file's ``ngkmax`` and reports the
    logical extent separately through ``ngk_valid()``.  ``kvecs`` is read
    from the same loader transaction and is the coordinate half explicitly
    paired with those G labels; physical ``k+G`` consumers must not replace
    it with an independently fetched symmetry representative.
    :func:`generate_gvectors_k` throws that away by slicing back to
    ``ngk[ik]``; this class hands it over intact, plus the 1/0 mask that
    makes the pad columns inert.

    Why the fixed shape is worth carrying a mask for
    ------------------------------------------------
    ``ngk`` differs between k, so a ragged G-list gives every per-k
    kernel a different operand shape.  That costs one JIT lowering per
    DISTINCT ``ngk`` (bounded by the IBZ k-count), it forces one device
    dispatch — and therefore one blocking readback — per k, and it makes
    ``lax.scan`` over the k loop illegal outright, since scan requires
    the carried shapes to be uniform.

    Pad-column contract
    -------------------
    Pad rows hold the FFT-box **pad sentinel**
    (:func:`common.gvec_fft_box.fft_box_pad_sentinel` — the Nyquist
    corner cell ``(nx//2, ny//2, nz//2)``, whose Miller index is
    ``(-nx/2, -ny/2, -nz/2)`` on the even grids BGW writes), which is
    still a *valid* FFT-box
    index: a consumer that forgets the mask does not crash, it silently
    adds ``ngkmax − ngk`` extra copies of ψ at that corner cell.  Every
    consumer must therefore multiply one factor of each contraction over
    G by :attr:`mask`.  The kernels that take a ``g_mask`` argument
    (``psp.get_DFT_mtxels.compute_kinetic_k`` /
    ``compute_local_V_k``, ``dft_operators.gather_psi_G``) already do
    exactly that.

    What the sentinel buys over the pre-2026-08 zero pad: zero rows are
    Miller ``(0,0,0)``, a component every physical G-sphere contains, so
    a forgotten mask was *indistinguishable* from a ragged list.  The
    sentinel cell is one no physical G occupies — enforced, not assumed,
    by :func:`common.gvec_fft_box.pad_gvecs_to_sentinel` — so
    ``gw.kin_ion_io`` can refuse the unmasked call outright.  It also
    makes the error LOUDER if it ever slips through: the corner carries
    the largest ``|k+G|²`` in the box, so a leaked pad row perturbs T by
    the maximum the grid allows instead of by ``|k|²``.

    On the arithmetic: appending exact zeros does not change a sum
    (``x + 0.0 == x`` in IEEE-754).  What a shape change does move is
    XLA's choice of reduction BLOCKING, so the ragged route already had a
    per-``ngk``-dependent association and this one makes the association
    UNIFORM across k.  Neither is "the" reference; agreement between them
    is what is checked (owner decision D10, gate 1e-12).
    """

    gvecs: np.ndarray        # (n_k, ngkmax, 3) int32, sentinel-padded
    mask: np.ndarray         # (n_k, ngkmax) float64, 1 valid / 0 pad
    ngk: np.ndarray          # (n_k,) int32 — logical extent per k
    kvecs: np.ndarray        # (n_k, 3) float64 — loader-paired representative

    @property
    def ngkmax(self) -> int:
        return int(self.gvecs.shape[1])

    @property
    def n_k(self) -> int:
        return int(self.gvecs.shape[0])

    def at(self, ik: int) -> tuple[np.ndarray, np.ndarray]:
        """``(G_pad, mask)`` for one k — host arrays, no device traffic."""
        j = int(ik)
        return self.gvecs[j], self.mask[j]


def padded_gvectors(wfn, *, k="full_bz") -> PaddedGVectors:
    """The loader's fixed-shape ``(n_k, ngkmax, 3)`` G table + pad mask.

    Costs nothing beyond what the ψ loader already builds: ``gvecs()``
    and ``ngk_valid()`` are memoised on the loader, and
    ``WfnLoader.box_index`` (which every FFT-box load calls) has already
    materialised the same table.  The only new array is the ``(n_k,
    ngkmax)`` f64 mask — 0.25 MB at MoS₂ 4×4, 23 MB at a 144-k /
    20000-G deck.

    ``k`` is any ``WfnLoader`` k-spec (``"full_bz"``, ``"ibz"``, or an
    explicit index list), so a rank can build the table for exactly the
    k it owns.  The returned carrier includes ``loader.kvecs(k=k)`` from
    the same row selection; no second wrapping or symmetry lookup occurs.
    """
    from common.gvec_fft_box import pad_mask as _pad_mask
    loader = _as_loader(wfn)
    gvecs = np.asarray(loader.gvecs(k=k), dtype=np.int32)
    ngk = np.asarray(loader.ngk_valid(k=k), dtype=np.int32)
    kvecs = np.asarray(loader.kvecs(k=k), dtype=np.float64)
    if gvecs.ndim != 3 or int(gvecs.shape[-1]) != 3:
        raise ValueError(
            "padded_gvectors: WfnLoader.gvecs must have shape "
            f"(n_k, ngkmax, 3); got {gvecs.shape}.")
    if ngk.shape != (int(gvecs.shape[0]),):
        raise ValueError(
            "padded_gvectors: WfnLoader.ngk_valid must have one logical "
            f"extent per G row; got {ngk.shape} for gvecs {gvecs.shape}.")
    if np.any(ngk < 0) or np.any(ngk > int(gvecs.shape[1])):
        raise ValueError(
            "padded_gvectors: WfnLoader.ngk_valid rows must lie in "
            f"[0,{int(gvecs.shape[1])}]; got {ngk.tolist()}.")
    if kvecs.shape != (int(gvecs.shape[0]), 3):
        raise ValueError(
            "padded_gvectors: WfnLoader.kvecs must carry the coordinate "
            f"half of the G table with shape ({int(gvecs.shape[0])}, 3); "
            f"got {kvecs.shape} for gvecs {gvecs.shape}.")
    # ``pad_mask`` is the same "which slots are real" expression the
    # loader's box_index and the ζ writer use — one definition.
    mask = _pad_mask(ngk, int(gvecs.shape[1])).astype(np.float64)
    return PaddedGVectors(gvecs=gvecs, mask=mask, ngk=ngk, kvecs=kvecs)


# ═══════════════════════════════════════════════════════════════════════
#  G-vector utilities
# ═══════════════════════════════════════════════════════════════════════

def build_G_cart(nx: int, ny: int, nz: int, B: np.ndarray) -> jax.Array:
    """Cartesian G-vector grid from FFT frequencies and lattice matrix B.

    B = blat * bvec (rows = reciprocal lattice vectors in bohr⁻¹).
    Returns (nx, ny, nz, 3) float64 on device (zero CPU meshgrid).
    """
    return fft_box_g_cart((int(nx), int(ny), int(nz)), B, device=True, layout="channels_last")


# ═══════════════════════════════════════════════════════════════════════
#  Per-component builders
# ═══════════════════════════════════════════════════════════════════════
#
# Each function constructs one piece of the Hamiltonian.
# They are called by setup_H_k_from_kvec and also available individually.


def build_T_diag_from_kvec(
    kvec: np.ndarray,
    crystal,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Kinetic diagonal |k+G|² and G-vector indices (standalone, no SymMaps).

    Generates the PW sphere {G : |k+G|² ≤ ecutwfc} from the cutoff and
    reciprocal metric.  Use this for self-consistent DFT (Davidson) where
    SymMaps / WFN.h5 are not available.

    Parameters
    ----------
    kvec : (3,) — k-point in crystal coordinates
    crystal : CrystalData or WFNReader — needs bdot, ecutwfc, fft_grid
    """
    kvec = np.asarray(kvec, dtype=float)
    bdot = np.asarray(crystal.bdot, dtype=float)
    nx, ny, nz = crystal.fft_grid

    gx = np.fft.fftfreq(nx, d=1.0 / nx).astype(int)
    gy = np.fft.fftfreq(ny, d=1.0 / ny).astype(int)
    gz = np.fft.fftfreq(nz, d=1.0 / nz).astype(int)
    Gx, Gy, Gz = np.meshgrid(gx, gy, gz, indexing="ij")
    G_all = np.stack([Gx.ravel(), Gy.ravel(), Gz.ravel()], axis=-1)

    KG = G_all.astype(float) + kvec[None, :]
    KG_sq = np.einsum("gi,ij,gj->g", KG, bdot, KG)
    mask = KG_sq <= crystal.ecutwfc
    Gk = G_all[mask]

    # Sort by |k+G|² (matches QE's convention at Gamma; convenient for
    # any k-point even though QE's ordering isn't strictly sorted for k≠0)
    order = np.argsort(KG_sq[mask])
    Gk = Gk[order]

    return _T_diag_from_G(Gk, kvec, bdot)


def _T_diag_from_G(
    Gk_int: np.ndarray,
    kvec: np.ndarray,
    bdot: np.ndarray,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Common core: G-vectors + k-vector + metric → (T_diag, Gx, Gy, Gz)."""
    Gx = jnp.asarray(Gk_int[:, 0], dtype=jnp.int32)
    Gy = jnp.asarray(Gk_int[:, 1], dtype=jnp.int32)
    Gz = jnp.asarray(Gk_int[:, 2], dtype=jnp.int32)

    bdot = np.asarray(bdot, dtype=float)
    K_crys = np.asarray(Gk_int, dtype=float) + np.asarray(kvec, dtype=float)[None, :]
    T_diag = jnp.asarray(
        np.einsum("gi,ij,gj->g", K_crys, bdot, K_crys),
        dtype=jnp.float64,
    )
    return T_diag, Gx, Gy, Gz


def _prepare_vh_and_total_density(
    rho_val: jax.Array,
    rho_core: jax.Array | None,
    rhog_core: jax.Array | None,
    G_cart: jax.Array | None,
    bdot: jax.Array,
    bvec: jax.Array,
    blat: float | jax.Array,
    *,
    truncation_2d: bool = False,
    _geometry=None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Shared Hartree Poisson solve + valence/NLCC total-density preparation."""
    fft_grid = tuple(int(s) for s in rho_val.shape)
    full = SphereBoxPlan.full(fft_grid)
    n_tot = float(fft_grid[0] * fft_grid[1] * fft_grid[2])

    if G_cart is None:
        B = jnp.asarray(bvec, dtype=jnp.float64) * jnp.asarray(blat, dtype=jnp.float64)
        G_cart = fft_box_g_cart(fft_grid, B, device=True, layout="channels_last")

    # ── V_H via Poisson ──
    rho_G_ortho = full.rbox_to_compact(rho_val.astype(jnp.complex128), norm='ortho')
    V_H_r = jnp.real(poisson_potential_from_rhoG(
        rho_G_ortho, bdot, bvec, blat, truncation_2d=truncation_2d, _geometry=_geometry))

    # ── Total density (valence + optional analytic NLCC) ──
    if rho_core is None or rhog_core is None:
        rho_total = rho_val
        rho_G_total = rho_G_ortho * jnp.sqrt(jnp.asarray(n_tot, dtype=jnp.float64))
    else:
        rho_total = rho_val + rho_core
        rho_core_gridded = jnp.real(
            full.compact_to_rbox(rhog_core.astype(jnp.complex128), norm='backward'))
        rho_G_total = full.rbox_to_compact(
            (rho_total - rho_core_gridded).astype(jnp.complex128), norm='backward') + rhog_core

    return V_H_r, rho_total, rho_G_total, G_cart


def _compute_V_H_and_V_xc_core(
    rho_val: jax.Array,
    rho_core: jax.Array | None,
    rhog_core: jax.Array | None,
    G_cart: jax.Array | None,
    bdot: jax.Array,
    bvec: jax.Array,
    blat: float | jax.Array,
    *,
    truncation_2d: bool = False,
    mag: jax.Array | None = None,
    ecutrho: float | jax.Array | None = None,
    _geometry=None,
):
    """Shared unwrapped ``V_H + V_xc`` core for scalar and noncollinear magnetic paths."""
    V_H_r, rho_total, rho_G_total, G_cart = _prepare_vh_and_total_density(
        rho_val, rho_core, rhog_core, G_cart, bdot, bvec, blat,
        truncation_2d=truncation_2d, _geometry=_geometry)
    if mag is None:
        from psp.xc import compute_V_xc, pbe_functional
        xc_fn, level = pbe_functional()
        V_xc_r = compute_V_xc(rho_total, rho_G_total, G_cart, xc_fn, level)
        return V_H_r, V_xc_r
    from psp.xc import compute_V_xc_noncollinear, pbe_functional_polarized
    v_xc, B_xc = compute_V_xc_noncollinear(
        rho_total, rho_G_total, mag, G_cart, pbe_functional_polarized(), ecutrho)
    return V_H_r, v_xc, B_xc


def _compute_V_H_and_V_xc_impl(
    rho_val: jax.Array,
    rho_core: jax.Array | None,
    rhog_core: jax.Array | None,
    G_cart: jax.Array | None,
    bdot: jax.Array,
    bvec: jax.Array,
    blat: float | jax.Array,
    *,
    truncation_2d: bool = False,
    _geometry=None,
) -> tuple[jax.Array, jax.Array]:
    """Unwrapped implementation shared by ``compute_V_H_and_V_xc`` and fused ``V_scf``."""
    return _compute_V_H_and_V_xc_core(
        rho_val, rho_core, rhog_core, G_cart, bdot, bvec, blat,
        truncation_2d=truncation_2d, _geometry=_geometry)


@functools.partial(jax.jit, static_argnames=("truncation_2d",))
def compute_V_H_and_V_xc(
    rho_val: jax.Array,
    rho_core: jax.Array | None,
    rhog_core: jax.Array | None,
    G_cart: jax.Array,
    bdot: jax.Array,
    bvec: jax.Array,
    blat: float | jax.Array,
    *,
    truncation_2d: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Compute V_H and V_xc.  Returns (V_H_r, V_xc_r) both (nx, ny, nz) in Ry.

    Uses PBE by default.  For a different functional, call compute_V_xc
    from psp.xc directly.  When ``rho_core`` or ``rhog_core`` is ``None``
    (no NLCC), skips the two core FFTs and reuses ``rho_G_ortho * sqrt(N)``.
    """
    return _compute_V_H_and_V_xc_core(
        rho_val, rho_core, rhog_core, G_cart, bdot, bvec, blat,
        truncation_2d=truncation_2d)


@functools.partial(jax.jit, static_argnames=("truncation_2d",))
def compute_E_xc(
    rho_val: jax.Array,
    rho_core: jax.Array | None,
    rhog_core: jax.Array | None,
    G_cart: jax.Array,
    bdot: jax.Array,
    bvec: jax.Array,
    blat: float | jax.Array,
    *,
    truncation_2d: bool = False,
) -> jax.Array:
    """The PBE energy (Ry, times the volume of a grid point) whose slope is ``V_xc`` of :func:`compute_V_H_and_V_xc`."""
    from psp.xc import compute_E_xc as energy, pbe_functional
    _, rho, rho_G, G_cart = _prepare_vh_and_total_density(
        rho_val, rho_core, rhog_core, G_cart, bdot, bvec, blat, truncation_2d=truncation_2d)
    return energy(rho, rho_G, G_cart, pbe_functional()[0])


@functools.partial(jax.jit, static_argnames=("truncation_2d",))
def compute_V_H_and_V_xc_jvp(
    delta_rho: jax.Array,
    rho_val: jax.Array,
    rho_core: jax.Array | None,
    rhog_core: jax.Array | None,
    G_cart: jax.Array,
    bdot: jax.Array,
    bvec: jax.Array,
    blat: float | jax.Array,
    *,
    truncation_2d: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """First-order ``(dV_H, dV_xc)`` (Ry) for density perturbation ``delta_rho``."""
    return jax.jvp(
        lambda n: _compute_V_H_and_V_xc_core(
            n, rho_core, rhog_core, G_cart, bdot, bvec, blat,
            truncation_2d=truncation_2d,
        ),
        (rho_val,),
        (delta_rho,),
    )[1]


@functools.partial(jax.jit, static_argnames=("truncation_2d",))
def compute_V_scf_from_V_loc(
    V_loc_r: jax.Array,
    rho_val: jax.Array,
    rho_core: jax.Array | None,
    rhog_core: jax.Array | None,
    G_cart: jax.Array | None,
    bdot: jax.Array,
    bvec: jax.Array,
    blat: float | jax.Array,
    *,
    truncation_2d: bool = False,
) -> jax.Array:
    """Single-JIT fused ``V_scf = V_loc + V_H + V_xc`` (zero eager dispatches).

    When ``G_cart`` is ``None``, builds ``G_cart`` inside the same JIT from
    ``bvec * blat``.
    """
    V_H_r, V_xc_r = _compute_V_H_and_V_xc_core(
        rho_val, rho_core, rhog_core, G_cart, bdot, bvec, blat,
        truncation_2d=truncation_2d)
    return build_V_scf(V_loc_r, V_H_r, V_xc_r)


def _compute_V_H_and_V_xc_noncollinear_impl(
    rho_val: jax.Array,
    rho_core: jax.Array | None,
    rhog_core: jax.Array | None,
    mag: jax.Array,
    G_cart: jax.Array | None,
    bdot: jax.Array,
    bvec: jax.Array,
    blat: float | jax.Array,
    *,
    ecutrho: float | jax.Array,
    truncation_2d: bool = False,
    _geometry=None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return _compute_V_H_and_V_xc_core(
        rho_val, rho_core, rhog_core, G_cart, bdot, bvec, blat,
        truncation_2d=truncation_2d, mag=mag, ecutrho=ecutrho, _geometry=_geometry)


@functools.partial(jax.jit, static_argnames=("truncation_2d",))
def compute_V_H_and_V_xc_noncollinear(
    rho_val: jax.Array,
    rho_core: jax.Array | None,
    rhog_core: jax.Array | None,
    mag: jax.Array,
    G_cart: jax.Array,
    bdot: jax.Array,
    bvec: jax.Array,
    blat: float | jax.Array,
    *,
    ecutrho: float | jax.Array,
    truncation_2d: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """V_H, v_xc and B_xc for a noncollinear magnetic run (PBE, QE's general branch).

    ``mag`` is m(r) (3, nx, ny, nz) in ρ's units; ρ_core enters ρ only.
    Returns ``(V_H_r, v_xc_r, B_xc_r)``; see :func:`psp.xc.compute_V_xc_noncollinear`.
    """
    return _compute_V_H_and_V_xc_core(
        rho_val, rho_core, rhog_core, G_cart, bdot, bvec, blat,
        truncation_2d=truncation_2d, mag=mag, ecutrho=ecutrho)


@functools.partial(jax.jit, static_argnames=("truncation_2d",))
def compute_V_scf_from_V_loc_noncollinear(
    V_loc_r: jax.Array,
    rho_val: jax.Array,
    rho_core: jax.Array | None,
    rhog_core: jax.Array | None,
    mag: jax.Array,
    G_cart: jax.Array | None,
    bdot: jax.Array,
    bvec: jax.Array,
    blat: float | jax.Array,
    *,
    ecutrho: float | jax.Array,
    truncation_2d: bool = False,
) -> jax.Array:
    """Single-JIT fused noncollinear spin-matrix ``V_scf`` from ``V_loc``, ``rho``, ``mag``."""
    V_H_r, v_xc, B_xc = _compute_V_H_and_V_xc_core(
        rho_val, rho_core, rhog_core, G_cart, bdot, bvec, blat,
        truncation_2d=truncation_2d, mag=mag, ecutrho=ecutrho)
    return build_V_scf(V_loc_r, V_H_r, v_xc, B_xc)


def local_potential(psi_r: jax.Array, V_scf: jax.Array) -> jax.Array:
    """V ψ on the real-space grid: ``V_scf`` (nx,ny,nz) scalar, or a spin matrix.

    A magnetic run carries ``V_scf`` as (2, 2, nx, ny, nz), V^{αβ} = v δ_αβ +
    B·σ_αβ (:func:`build_V_scf`), applied as (Vψ)_α = Σ_β V^{αβ} ψ_β on
    ``psi_r`` (nvec, 2, nx, ny, nz).
    """
    if V_scf.ndim == 3:
        return psi_r * V_scf
    return jnp.einsum("abxyz,vbxyz->vaxyz", V_scf, psi_r)


@jax.jit
def build_V_scf(
    V_loc_r: jax.Array,
    V_H_r: jax.Array | None = None,
    V_xc_r: jax.Array | None = None,
    B_xc_r: jax.Array | None = None,
) -> jax.Array:
    """Combine the local potentials into V_scf = V_loc + V_H + V_xc (fused JIT).

    Each argument is (nx, ny, nz) in Ry on the FFT grid, or None to omit.

    Components
    ----------
    V_loc : ionic pseudopotential (local part), from psp.ionic_gspace.build_ionic_and_core
    V_H   : Hartree potential from valence density, from poisson_potential_from_rhoG
    V_xc  : exchange-correlation from ρ_val + ρ_core, from charge_density.build_V_xc
    """
    V_scf = jnp.asarray(V_loc_r, dtype=jnp.float64)
    if V_H_r is not None:
        V_scf = V_scf + jnp.asarray(V_H_r, dtype=jnp.float64)
    if V_xc_r is not None:
        V_scf = V_scf + jnp.asarray(V_xc_r, dtype=jnp.float64)
    if B_xc_r is None:
        return V_scf
    # Spin matrix v δ + B·σ (QE vloc_psi_nc: [[v+Bz, Bx-iBy], [Bx+iBy, v-Bz]]).
    B_arr = jnp.asarray(B_xc_r, dtype=jnp.float64)
    Bx, By, Bz = B_arr[0], B_arr[1], B_arr[2]
    return jnp.stack([
        jnp.stack([V_scf + Bz, Bx - 1j * By]),
        jnp.stack([Bx + 1j * By, V_scf - Bz]),
    ]).astype(jnp.complex128)


def build_h_diag(
    T_diag: jax.Array,
    V_loc_r: jax.Array,
    vnl_Z: jax.Array,
    vnl_E: jax.Array,
) -> jax.Array:
    """Hamiltonian diagonal for the Davidson preconditioner (QE convention).

    h_diag(G) = |k+G|² + V_loc(G=0) + V_NL_diag(G)

    - V_loc(G=0) = mean(V_loc_r): the G=0 Fourier component of the local
      ionic potential.  This is the `v_of_0` in QE's `setlocal.f90`.
      V_H and V_xc are NOT included (V_H(G=0)=0 by convention;
      V_xc(G=0) is small and not included in QE's h_diag).

    - V_NL_diag(G) = Σ_R |Z(R,G)|² E(R,R): the diagonal of the KB
      nonlocal potential in the plane-wave basis.

    Parameters
    ----------
    T_diag : (nG,) — |k+G|²
    V_loc_r : (nx, ny, nz) — ionic local potential (NOT V_scf)
    vnl_Z : (total_R, nG) — KB projectors
    vnl_E : (nspinor, nspinor, total_R, total_R) — D-matrix
    """
    v_of_0 = jnp.mean(V_loc_r)

    from psp.vnl_ops import projector_coupling_diagonal
    vnl_diag = projector_coupling_diagonal(vnl_Z, vnl_E)

    return T_diag + v_of_0 + vnl_diag


# ═══════════════════════════════════════════════════════════════════════
#  Setup: build HamiltonianK for one k-point
# ═══════════════════════════════════════════════════════════════════════


def setup_H_k_from_kvec(
    kvec: np.ndarray,
    V_scf: jax.Array,
    vnl_setup,
    crystal,
    meta,
    V_loc_r: jax.Array | None = None,
    ngkmax: int | None = None,
    *, compact_vnl: bool = True,
) -> HamiltonianK:
    """Assemble per-k Hamiltonian data (standalone, no SymMaps / WFN.h5).

    Parameters
    ----------
    kvec : (3,) — k-point in crystal coordinates
    V_scf : (nx, ny, nz) — combined local potential
    vnl_setup : from vnl_ops.build_vnl_setup
    crystal : CrystalData or any object with bdot, ecutwfc, fft_grid
    meta : Meta object (for nspinor)
    V_loc_r : (nx, ny, nz) — ionic local potential alone, for h_diag.
    ngkmax : int, optional — pad all arrays to this size for uniform JIT.
        If None, no padding (arrays have natural nG length).
    compact_vnl : bool — use sparse ``CompactVNLCoupling`` (default ``True``,
        reusing ``vnl_setup.E_compact`` with zero per-k rebuild).  Pass
        ``False`` only for legacy callers explicitly requiring a dense array.
    """
    import psp.vnl_ops as vnl_ops

    T_diag, Gx, Gy, Gz = build_T_diag_from_kvec(kvec, crystal)
    nG_actual = int(Gx.shape[0])

    # Pre-pad Gk_int + per-G arrays to ngkmax BEFORE the vnl call so
    # build_vnl_kdata_traced sees a shape-stable G-sphere across all
    # k-points — its assembly (the _assemble_Z_jit kernel) then compiles
    # once and is reused for every k.  Tail-G entries hold (0,0,0); Z is
    # computed there at K=kvec (finite, in-table values) and zeroed
    # post-call via ``mask``.
    if ngkmax is not None and ngkmax > nG_actual:
        pad = ngkmax - nG_actual
        T_diag = jnp.pad(T_diag, (0, pad), constant_values=1e10)
        Gx = jnp.pad(Gx, (0, pad), constant_values=0)
        Gy = jnp.pad(Gy, (0, pad), constant_values=0)
        Gz = jnp.pad(Gz, (0, pad), constant_values=0)
        mask = jnp.concatenate([jnp.ones(nG_actual, dtype=jnp.bool_),
                                jnp.zeros(pad, dtype=jnp.bool_)])
    else:
        mask = jnp.ones(nG_actual, dtype=jnp.bool_)

    # Stay on device — avoids per-k D2H sync & immediate re-upload.
    Gk_int = jnp.stack([Gx, Gy, Gz], axis=-1)
    kdata = vnl_ops.build_vnl_kdata_traced(
        jnp.asarray(kvec, dtype=jnp.float64), Gk_int, vnl_setup)

    # Tail-G mask: padded Z entries are non-zero (computed at K=kvec) —
    # mask them so apply_vnl / Q-projections never see spurious overlap.
    vnl_Z = jnp.where(mask[None, :], kdata.Z, jnp.zeros((), dtype=kdata.Z.dtype))
    if compact_vnl:
        vnl_E = vnl_ops.preferred_coupling(vnl_setup)
    else:
        vnl_E = (kdata.E_super if kdata.E_super is not None
                 else vnl_ops.build_dense_E_super(vnl_setup))

    h_diag = (build_h_diag(T_diag, V_loc_r, vnl_Z, vnl_E)
              if V_loc_r is not None else T_diag)
    # Force h_diag = 1e10 at padded entries (T_diag is already 1e10
    # there; build_h_diag adds the constant v_of_0, so this snap-back
    # restores the old sentinel exactly for any preconditioner that
    # tests against it).
    h_diag = jnp.where(mask, h_diag, jnp.asarray(1e10, dtype=h_diag.dtype))

    return HamiltonianK(
        T_diag=T_diag,
        V_scf=V_scf,
        Gx=Gx, Gy=Gy, Gz=Gz,
        vnl_Z=vnl_Z,
        vnl_E=vnl_E,
        h_diag=h_diag,
        mask=mask,
        nG=nG_actual,
        fft_grid=tuple(int(x) for x in crystal.fft_grid),
    )


# ═══════════════════════════════════════════════════════════════════════
#  Core fused JIT kernels
# ═══════════════════════════════════════════════════════════════════════

def _resolve_dft_sphere_tx(V_scf, Gx, Gy, Gz, mask, *, dtype, sphere_tx=None):
    """Resolve explicit, scoped-context, or concrete per-k ``SphereBoxPlan``."""
    if dtype != jnp.complex128:
        return None
    grid = tuple(int(v) for v in V_scf.shape[-3:])
    tx = sphere_tx if sphere_tx is not None else active_sphere_plan(grid)
    if tx is None:
        tx = SphereBoxPlan.from_gvecs(Gx, Gy, Gz, grid, mask=mask)
    return tx


@functools.partial(jax.jit, donate_argnums=(0,), static_argnames=('sphere_tx',))
def _apply_H_k_jit(psi_box, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
                   *, sphere_tx=None):
    grid = tuple(int(v) for v in V_scf.shape[-3:])
    mask_f = mask[None, None, :].astype(psi_box.dtype)
    psi_G = psi_box[:, :, Gx, Gy, Gz] * mask_f

    # ── T: kinetic energy (diagonal in G-space) ──────────────────────
    H_G = T_diag[None, None, :] * psi_G

    # ── V_scf: self-consistent local potential (real-space multiply) ─
    plan = sphere_tx if sphere_tx is not None else SphereBoxPlan.full(grid)
    H_G = H_G + plan.apply_realspace_op(
        psi_box, lambda psi_r: local_potential(psi_r, V_scf),
        Gx=Gx, Gy=Gy, Gz=Gz, mask=mask, norm='ortho',
        is_box=True, prune_input=False,
    )

    # ── V_NL: Kleinman–Bylander (transpose-free project → D → unproject) ──
    from psp.vnl_ops import _apply_vnl_impl
    H_G = H_G + _apply_vnl_impl(psi_G, vnl_Z, vnl_E) * mask_f

    return H_G


def apply_H_k(psi_box, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
              *, sphere_tx=None):
    """H|ψ⟩ = (T + V_scf + V_NL)|ψ⟩.  Single fused JIT dispatch.

    The input psi_box is **donated** (its buffer is reused by XLA).
    After this call the caller must not read psi_box.

    Padding G-vectors (where mask=False) are zeroed in the output.

    Parameters
    ----------
    psi_box  : (nvec, nspinor, nx, ny, nz) complex128
    T_diag   : (nG_padded,) float64
    V_scf    : (nx, ny, nz) float64
    Gx,Gy,Gz : (nG_padded,) int32
    vnl_Z    : (total_R, nG_padded) complex128
    vnl_E    : (nspinor, nspinor, total_R, total_R) complex128
    mask     : (nG_padded,) bool — True for valid G-vectors

    Returns
    -------
    H_psi : (nvec, nspinor, nG_padded) complex128 — sparse-G (padding zeroed)
    """
    tx = _resolve_dft_sphere_tx(V_scf, Gx, Gy, Gz, mask, dtype=psi_box.dtype,
                                sphere_tx=sphere_tx)
    return _apply_H_k_jit(
        psi_box, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask, sphere_tx=tx)


def apply(psi_box: jax.Array, H_k: HamiltonianK) -> jax.Array:
    """Convenience: H|ψ⟩ from a HamiltonianK dataclass."""
    return apply_H_k(
        psi_box, H_k.T_diag, H_k.V_scf,
        H_k.Gx, H_k.Gy, H_k.Gz,
        H_k.vnl_Z, H_k.vnl_E, H_k.mask,
    )


def _apply_TV_k_from_G_impl(psi_G, T_diag, V_scf, Gx, Gy, Gz, mask, *, sphere_tx=None):
    """Apply ``(T + V_scf)|psi>`` directly on the G-sphere (reused by dense & streamed H)."""
    grid = tuple(int(v) for v in V_scf.shape[-3:])
    mask_f = mask[None, None, :].astype(psi_G.dtype)
    psi_G_m = psi_G * mask_f

    # T·ψ on the G-sphere directly — no scatter/gather needed.
    H_G = T_diag[None, None, :] * psi_G_m

    # V_scf path: zero-sentinel compact G-bbox gather -> pruned IFFT -> V_scf -> pruned FFT -> gather.
    plan = sphere_tx if sphere_tx is not None else SphereBoxPlan.full(grid)
    H_G = H_G + plan.apply_realspace_op(
        psi_G_m, lambda psi_r: local_potential(psi_r, V_scf),
        Gx=Gx, Gy=Gy, Gz=Gz, mask=mask, norm='ortho',
    )
    return H_G, psi_G_m, mask_f


@functools.partial(jax.jit, static_argnames=('sphere_tx',))
def _apply_H_k_from_G_jit(psi_G, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
                          *, sphere_tx=None):
    H_G, psi_G_m, mask_f = _apply_TV_k_from_G_impl(
        psi_G, T_diag, V_scf, Gx, Gy, Gz, mask, sphere_tx=sphere_tx)

    # V_NL on the G-sphere directly (transpose-free).
    from psp.vnl_ops import _apply_vnl_impl
    H_G = H_G + _apply_vnl_impl(psi_G_m, vnl_Z, vnl_E) * mask_f

    return H_G


def apply_H_k_from_G(psi_G, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
                     *, sphere_tx=None):
    """H|ψ⟩ where the input is the **G-sphere** representation (not the FFT
    box).  Skips the redundant ``scatter→gather`` round trip used by
    ``_apply_A_inline``: callers that already have ψ in G-form (e.g. CG
    iterates) can use this directly, paying for ONE compact-bbox scatter
    (only for the FFT path) and ONE compact gather (only after the FFT path).

    Parameters
    ----------
    psi_G : (nvec, nspinor, nG_padded) complex128
    All other args as in ``apply_H_k``.
    """
    tx = _resolve_dft_sphere_tx(V_scf, Gx, Gy, Gz, mask, dtype=psi_G.dtype,
                                sphere_tx=sphere_tx)
    return _apply_H_k_from_G_jit(
        psi_G, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask, sphere_tx=tx)


def _apply_H_k_dense_one_k(
    psi_G, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
    *, vector_batch=32, sphere_tx=None,
):
    """Single-k dense ``H|psi>`` hoisting ``_apply_vnl_impl`` ONCE outside the FFT batch loop."""
    if vector_batch <= 0:
        raise ValueError('vector_batch must be positive')
    if int(psi_G.shape[0]) == 0:
        return jnp.zeros_like(psi_G)
    mask_b = (
        jnp.ones((int(psi_G.shape[-1]),), dtype=jnp.bool_)
        if mask is None
        else jnp.asarray(mask, dtype=jnp.bool_)
    )
    mask_f = mask_b[None, None, :].astype(psi_G.dtype)

    def _tv_one(block):
        h_tv, _, _ = _apply_TV_k_from_G_impl(
            block, T_diag, V_scf, Gx, Gy, Gz, mask_b, sphere_tx=sphere_tx)
        return h_tv

    count, tail = divmod(int(psi_G.shape[0]), int(vector_batch))
    parts = []
    if count:
        blocks = psi_G[:count * vector_batch].reshape(
            count, vector_batch, *psi_G.shape[1:])
        parts.append(jax.lax.map(_tv_one, blocks).reshape(
            count * vector_batch, *psi_G.shape[1:]))
    if tail:
        parts.append(_tv_one(psi_G[count * vector_batch:]))
    tv_psi = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)

    # Apply dense V_NL ONCE over ALL bands outside the vector_batch FFT loop.
    from psp.vnl_ops import _apply_vnl_impl
    vnl_psi = _apply_vnl_impl(psi_G * mask_f, vnl_Z, vnl_E) * mask_f
    return tv_psi + vnl_psi


@functools.partial(jax.jit, static_argnames=('vector_batch', 'sphere_tx'))
def _apply_H_k_batched_jit(psi_G, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E,
                           mask, *, vector_batch=32, sphere_tx=None):
    return _apply_H_k_dense_one_k(
        psi_G, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
        vector_batch=vector_batch, sphere_tx=sphere_tx)


def apply_H_k_batched(psi_G, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E,
                      mask, *, vector_batch=32, sphere_tx=None):
    """Bound FFT producer memory while applying the ordinary sparse-G H.

    Runs ``(T + V_scf)|psi>`` in ``vector_batch`` FFT chunks, then applies
    ``V_NL`` ONCE across all bands outside the FFT loop so dense ``vnl_Z`` is
    read only once per call.  The output retains input ordering.
    """
    tx = _resolve_dft_sphere_tx(V_scf, Gx, Gy, Gz, mask, dtype=psi_G.dtype,
                                sphere_tx=sphere_tx)
    return _apply_H_k_batched_jit(
        psi_G, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
        vector_batch=vector_batch, sphere_tx=tx)


def _apply_H_k_dense_body(
    psi_G, G_int, live_mask, v_scf_r, vnl_Z, vnl_E, T_diag,
    *, vector_batch=32, sphere_tx=None,
):
    """Unwrapped single-k or multi-k dense ``H|psi>`` hoisting ``V_NL`` outside FFT batches."""
    if psi_G.ndim == 3:
        g_i32 = G_int.astype(jnp.int32)
        return _apply_H_k_dense_one_k(
            psi_G, T_diag, v_scf_r, g_i32[:, 0], g_i32[:, 1], g_i32[:, 2],
            vnl_Z, vnl_E, live_mask, vector_batch=vector_batch, sphere_tx=sphere_tx)
    n_k, n_G = int(psi_G.shape[0]), int(psi_G.shape[-1])
    mask_k = (
        jnp.ones((n_k, n_G), dtype=jnp.bool_)
        if live_mask is None
        else jnp.asarray(live_mask, dtype=jnp.bool_)
    )

    def _one_k(args):
        psi_k, g_k, m_k, z_k, t_k = args
        g_i32 = g_k.astype(jnp.int32)
        return _apply_H_k_dense_one_k(
            psi_k, t_k, v_scf_r, g_i32[:, 0], g_i32[:, 1], g_i32[:, 2],
            z_k, vnl_E, m_k, vector_batch=vector_batch, sphere_tx=sphere_tx)

    return jax.lax.map(_one_k, (psi_G, G_int, mask_k, vnl_Z, T_diag))


@functools.partial(jax.jit, static_argnames=('vector_batch', 'sphere_tx'))
def _apply_H_k_dense_jit(
    psi_G, G_int, live_mask, v_scf_r, vnl_Z, vnl_E, T_diag,
    *, vector_batch=32, sphere_tx=None,
):
    return _apply_H_k_dense_body(
        psi_G, G_int, live_mask, v_scf_r, vnl_Z, vnl_E, T_diag,
        vector_batch=vector_batch, sphere_tx=sphere_tx)


def apply_H_k_dense(
    psi_G, G_int, live_mask, v_scf_r, vnl_Z, vnl_E, plan=None,
    *, vector_batch=32, T_diag,
):
    """Apply ``H|psi>`` with cached device-only dense ``vnl_Z`` hoisted outside FFT batches.

    Supports single-k ``(nb, ns, n_G)`` and multi-k ``(n_k, nb, ns, n_G)`` wavefunctions;
    ``vnl_E`` may be a :class:`psp.vnl_ops.VNLStreamingPack`, ``CompactVNLCoupling``,
    or dense ``E_super``.
    """
    psi = jnp.asarray(psi_G)
    g = jnp.asarray(G_int, dtype=jnp.int32)
    if psi.ndim not in (3, 4):
        raise ValueError(
            f"apply_H_k_dense: expected psi_G ndim 3 or 4, got shape {psi.shape}")
    if int(vector_batch) <= 0:
        raise ValueError('vector_batch must be positive')
    mask = None if live_mask is None else jnp.asarray(live_mask)
    t_diag = jnp.asarray(T_diag, dtype=jnp.float64)
    tx = (plan if plan is not None else _resolve_dft_sphere_tx(
        v_scf_r, g[..., 0], g[..., 1], g[..., 2], mask,
        dtype=psi.dtype, sphere_tx=None))
    return _apply_H_k_dense_jit(
        psi, g, mask, v_scf_r, vnl_Z, vnl_E, t_diag,
        vector_batch=int(vector_batch), sphere_tx=tx)


def _apply_H_k_streamed_one_k(
    psi_G, G_int, k_crys, live_mask, v_scf_r, pack, T_diag,
    *, vector_batch=32, cap_bytes=128 << 20, sphere_tx=None,
):
    if vector_batch <= 0:
        raise ValueError('vector_batch must be positive')
    n_G = int(psi_G.shape[-1])
    G_i32 = G_int.astype(jnp.int32)
    k_f64 = k_crys.astype(jnp.float64)
    mask_b = (
        jnp.ones((n_G,), dtype=jnp.bool_)
        if live_mask is None
        else jnp.asarray(live_mask, dtype=jnp.bool_)
    )
    if T_diag is None:
        K_cart = (G_i32.astype(jnp.float64) + k_f64[None, :]) @ pack.B
        t_diag = jnp.sum(K_cart * K_cart, axis=1)
    else:
        t_diag = T_diag
    Gx, Gy, Gz = G_i32[:, 0], G_i32[:, 1], G_i32[:, 2]

    def _tv_one(block):
        h_tv, _, _ = _apply_TV_k_from_G_impl(
            block, t_diag, v_scf_r, Gx, Gy, Gz, mask_b, sphere_tx=sphere_tx)
        return h_tv

    count, tail = divmod(int(psi_G.shape[0]), int(vector_batch))
    parts = []
    if count:
        blocks = psi_G[:count * vector_batch].reshape(
            count, vector_batch, *psi_G.shape[1:])
        parts.append(jax.lax.map(_tv_one, blocks).reshape(
            count * vector_batch, *psi_G.shape[1:]))
    if tail:
        parts.append(_tv_one(psi_G[count * vector_batch:]))
    if not parts:
        return jnp.zeros_like(psi_G)
    tv_psi = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)

    # Apply V_NL ONCE over ALL bands outside the vector_batch FFT loop.
    from psp.vnl_ops import _apply_vnl_streamed_one_k
    vnl_psi = _apply_vnl_streamed_one_k(
        psi_G, G_i32, k_f64, live_mask, pack, cap_bytes=cap_bytes)
    return tv_psi + vnl_psi


@functools.partial(
    jax.jit,
    static_argnames=('vector_batch', 'cap_bytes', 'sphere_tx'),
)
def _apply_H_k_streamed_jit(
    psi_G, G_int, k_crys, live_mask, v_scf_r, pack, T_diag,
    *, vector_batch=32, cap_bytes=128 << 20, sphere_tx=None,
):
    if psi_G.ndim == 3:
        return _apply_H_k_streamed_one_k(
            psi_G, G_int, k_crys, live_mask, v_scf_r, pack, T_diag,
            vector_batch=vector_batch, cap_bytes=cap_bytes, sphere_tx=sphere_tx)

    n_k, n_G = int(psi_G.shape[0]), int(psi_G.shape[-1])
    mask_k = (
        jnp.ones((n_k, n_G), dtype=jnp.bool_)
        if live_mask is None
        else live_mask
    )
    if T_diag is None:
        def _one_k_no_t(args):
            psi_k, g_k, kc_k, m_k = args
            return _apply_H_k_streamed_one_k(
                psi_k, g_k, kc_k, m_k, v_scf_r, pack, None,
                vector_batch=vector_batch, cap_bytes=cap_bytes, sphere_tx=sphere_tx)
        return jax.lax.map(_one_k_no_t, (psi_G, G_int, k_crys, mask_k))

    def _one_k_with_t(args):
        psi_k, g_k, kc_k, m_k, t_k = args
        return _apply_H_k_streamed_one_k(
            psi_k, g_k, kc_k, m_k, v_scf_r, pack, t_k,
            vector_batch=vector_batch, cap_bytes=cap_bytes, sphere_tx=sphere_tx)
    return jax.lax.map(_one_k_with_t, (psi_G, G_int, k_crys, mask_k, T_diag))


def apply_H_k_streamed(
    psi_G, G_int, k_crys, live_mask, v_scf_r, pack, plan=None,
    *, vector_batch=32, cap_bytes=128 << 20, T_diag=None,
):
    """Apply ``H|psi> = (T + V_scf + V_NL)|psi>`` with streamed nonlocal projectors.

    Runs ``(T + V_scf)|psi>`` in ``vector_batch`` FFT chunks to bound 3D FFT
    box memory, then adds :func:`psp.vnl_ops.apply_vnl_streamed` **ONCE** over
    all ``nb`` bands outside the ``vector_batch`` loop (eliminating repeated
    projector reads across FFT batches).  Supports both single-k
    ``(nb, ns, n_G)`` and multi-k ``(n_k, nb, ns, n_G)`` wavefunctions.
    """
    psi = jnp.asarray(psi_G)
    g = jnp.asarray(G_int, dtype=jnp.int32)
    k = jnp.asarray(k_crys, dtype=jnp.float64)
    if psi.ndim not in (3, 4):
        raise ValueError(
            f"apply_H_k_streamed: expected psi_G ndim 3 or 4, got shape {psi.shape}")
    if int(psi.shape[-2]) != int(pack.nspinor):
        raise ValueError(
            f"apply_H_k_streamed: spinor mismatch psi={psi.shape[-2]} vs pack={pack.nspinor}")
    if int(vector_batch) <= 0:
        raise ValueError('vector_batch must be positive')
    mask = None if live_mask is None else jnp.asarray(live_mask)
    t_diag = None if T_diag is None else jnp.asarray(T_diag, dtype=jnp.float64)
    tx = (plan if plan is not None else _resolve_dft_sphere_tx(
        v_scf_r, g[..., 0], g[..., 1], g[..., 2], mask,
        dtype=psi.dtype, sphere_tx=None))
    return _apply_H_k_streamed_jit(
        psi, g, k, mask, v_scf_r, pack, t_diag,
        vector_batch=int(vector_batch),
        cap_bytes=max(1, int(cap_bytes)),
        sphere_tx=tx,
    )


@functools.partial(jax.jit, static_argnames=('sphere_tx',))
def _build_matrix_k_jit(psi_box, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
                        *, sphere_tx=None):
    import psp.vnl_ops as vnl_ops

    grid = tuple(int(v) for v in V_scf.shape[-3:])
    mask_f = mask[None, None, :].astype(psi_box.dtype)
    psi_G = psi_box[:, :, Gx, Gy, Gz] * mask_f

    # T
    H_mn = jnp.einsum(
        'msG,nsG->mn', jnp.conj(psi_G),
        T_diag[None, None, :] * psi_G, optimize=True,
    )

    # V_scf
    plan = sphere_tx if sphere_tx is not None else SphereBoxPlan.full(grid)
    Vpsi_G = plan.apply_realspace_op(
        psi_box, lambda psi_r: local_potential(psi_r, V_scf),
        Gx=Gx, Gy=Gy, Gz=Gz, mask=mask, norm='ortho',
        is_box=True, prune_input=False,
    )
    H_mn = H_mn + jnp.einsum(
        'msG,nsG->mn', jnp.conj(psi_G), Vpsi_G, optimize=True,
    )

    # V_NL
    H_mn = H_mn + vnl_ops.vnl_matrix(psi_G, vnl_Z, vnl_E)

    return H_mn


def build_matrix_k(psi_box, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
                   *, sphere_tx=None):
    """Full ⟨m|H|n⟩ matrix at one k-point.  Returns (nb, nb) complex128."""
    tx = _resolve_dft_sphere_tx(V_scf, Gx, Gy, Gz, mask, dtype=psi_box.dtype,
                                sphere_tx=sphere_tx)
    return _build_matrix_k_jit(
        psi_box, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask, sphere_tx=tx)


@functools.partial(jax.jit, static_argnames=("nspinor", "sphere_tx"))
def _dense_matrix_k_jit(T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask, *,
                        nspinor, sphere_tx=None):
    n = nspinor * int(T_diag.shape[0])
    unit = jnp.eye(n, dtype=jnp.complex128).reshape(n, nspinor, -1)
    columns = _apply_H_k_batched_jit(
        unit, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
        sphere_tx=sphere_tx,
    )
    H = columns.reshape(n, n).T
    h_pad = jnp.max(jnp.sum(jnp.abs(H), axis=1)) + 1.0
    pad = jnp.tile(~mask, nspinor)
    # Strictly distinct increasing spread sentinels in (h_pad, 2 * h_pad]
    # prevent degenerate pad-eigenvalue clusters from triggering cuSOLVER /
    # rocSOLVER syevd/zheevd failures in run_dense_h.solve_k (Rule K-3).
    pad_order = jnp.cumsum(pad.astype(jnp.int32))
    n_pad = jnp.maximum(jnp.int32(1), jnp.sum(pad.astype(jnp.int32)))
    pad_vals = (
        h_pad * (1.0 + pad_order.astype(jnp.float64) / n_pad.astype(jnp.float64))
    ).astype(H.dtype)
    return H + jnp.diag(jnp.where(pad, pad_vals, 0.0)), h_pad


def dense_matrix_k(T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask, *,
                   nspinor, sphere_tx=None):
    """H_k(sG, s'G') on the whole G-sphere: ``apply_H_k_batched`` on the unit basis.

    Column ``(s', G')`` is H applied to the plane wave ``e_{s'G'}``, so every
    term (T, V_scf through the FFT box, V_NL) is the operator the Davidson
    route applies, not a second assembly of it.  Rows and columns are
    spinor-major, ``s·ngkmax + G``; returns ``(N, N)`` complex128 with
    ``N = nspinor·ngkmax``.

    Padded G (``mask`` false; ``setup_H_k_from_kvec(..., ngkmax=)``) carry
    zero rows and columns except strictly distinct increasing diagonals in
    ``(h_pad, 2 * h_pad]`` above the whole spectrum (where ``h_pad`` is the
    Gershgorin bound of the physical block plus 1 Ry), so the lowest
    ``nspinor·nG`` eigenpairs are exactly the physical ones, every k has one
    shape, and pad eigenvalues never form a degenerate cluster in ``eigh``.
    Returns ``(H, h_pad)``.
    """
    tx = _resolve_dft_sphere_tx(V_scf, Gx, Gy, Gz, mask, dtype=jnp.complex128,
                                sphere_tx=sphere_tx)
    return _dense_matrix_k_jit(
        T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
        nspinor=nspinor, sphere_tx=tx,
    )


@functools.lru_cache(maxsize=16)
def _dense_matrix_k_sharded_kernel(
    mesh, nspinor: int, ngkmax: int, col_chunk: int, e_treedef, sphere_tx=None,
):
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    import lxkit

    n = int(nspinor) * int(ngkmax)
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    r_len = n // px
    c_len = n // py
    # Cap each scan chunk at 32 so _apply_H_k_from_G_jit runs directly with the
    # same bounded FFT producer memory and no redundant nested lax.map.
    blk = min(c_len, max(1, min(int(col_chunk), 32)))
    n_chunks = (c_len + blk - 1) // blk
    c_pad = n_chunks * blk
    E_spec = jax.tree_util.tree_unflatten(e_treedef, [P()] * e_treedef.num_leaves)

    def _build_tile(T_d, V_s, gx, gy, gz, z_proj, e_coup, m_g):
        ix = jax.lax.axis_index("x")
        iy = jax.lax.axis_index("y")
        r0 = ix * r_len
        c0 = iy * c_len

        def _chunk_step(row_abs_acc, ic):
            local_c = ic * blk + jnp.arange(blk, dtype=jnp.int32)
            in_tile = local_c < c_len
            global_c = jnp.minimum(c0 + local_c, n - 1)
            unit = (
                jax.nn.one_hot(global_c, n, dtype=jnp.complex128)
                * in_tile[:, None]
            ).reshape(blk, int(nspinor), int(ngkmax))
            cols = _apply_H_k_from_G_jit(
                unit, T_d, V_s, gx, gy, gz, z_proj, e_coup, m_g,
                sphere_tx=sphere_tx,
            ).reshape(blk, n)
            cols_slice = jax.lax.dynamic_slice(
                cols, (jnp.int32(0), jnp.int32(r0)), (blk, r_len)
            )
            cols_slice = jnp.where(in_tile[:, None], cols_slice, 0.0 + 0.0j)
            row_abs_acc = row_abs_acc + jnp.sum(jnp.abs(cols_slice), axis=0)
            return row_abs_acc, cols_slice

        row_abs_tile, chunks = jax.lax.scan(
            _chunk_step,
            jnp.zeros((r_len,), dtype=jnp.float64),
            jnp.arange(n_chunks, dtype=jnp.int32),
        )
        row_abs = lxkit.ordered_psum(row_abs_tile, "y")
        h_pad = jax.lax.pmax(jnp.max(row_abs), "x") + 1.0
        H_tile = chunks.reshape(c_pad, r_len)[:c_len, :].T
        pad = jnp.tile(~m_g, int(nspinor))
        pad_order = jnp.cumsum(pad.astype(jnp.int32))
        n_pad = jnp.maximum(jnp.int32(1), jnp.sum(pad.astype(jnp.int32)))
        r_ids = r0 + jnp.arange(r_len, dtype=jnp.int32)
        c_ids = c0 + jnp.arange(c_len, dtype=jnp.int32)
        diag_pad = (r_ids[:, None] == c_ids[None, :]) & pad[r_ids][:, None]
        pad_vals = (
            h_pad
            * (1.0 + pad_order[r_ids].astype(jnp.float64) / n_pad.astype(jnp.float64))[:, None]
        ).astype(H_tile.dtype)
        H_tile = H_tile + jnp.where(diag_pad, pad_vals, 0.0)
        return H_tile, h_pad

    return jax.jit(shard_map(
        _build_tile,
        mesh=mesh,
        in_specs=(P(), P(), P(), P(), P(), P(), E_spec, P()),
        out_specs=(P("x", "y"), P()),
        check_vma=False,
    ))


def clear_dense_matrix_k_sharded_cache() -> None:
    """Clear cached sharded dense-H kernels and release their ``Mesh`` references."""
    _dense_matrix_k_sharded_kernel.cache_clear()


def dense_matrix_k_sharded(
    T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask, *,
    nspinor: int,
    mesh,
    col_chunk: int = 128,
    sphere_tx=None,
):
    """Build 2D-sharded ``H_k`` at ``P('x', 'y')`` with ``O(N^2 / P)`` peak HBM per rank.

    Each rank evaluates ``_apply_H_k_from_G_jit`` only on its column block in
    chunks bounded by ``min(col_chunk, 32)`` and retains only its row block,
    avoiding any single-device ``(N, N)`` allocation.  Requires
    ``N = nspinor * ngkmax`` divisible by both ``mesh.shape['x']`` and
    ``mesh.shape['y']``.  Returns ``(H_sharded, h_pad)`` where ``H_sharded``
    has sharding ``NamedSharding(mesh, P('x', 'y'))`` and ``h_pad`` is a
    replicated scalar.
    """
    from jax.sharding import NamedSharding
    from common.collectives import gather_to_host, replicate_to_mesh

    ngkmax = int(T_diag.shape[0])
    n = int(nspinor) * ngkmax
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    if n % px != 0 or n % py != 0:
        raise ValueError(
            f"dense_matrix_k_sharded requires N={n} divisible by mesh "
            f"shape ({px}, {py})")

    host_g: dict[str, np.ndarray] = {}

    def _rep_leaf(x, *, keep_host: str | None = None):
        if x is None:
            return None
        if isinstance(x, jax.Array):
            sh = getattr(x, "sharding", None)
            if isinstance(sh, NamedSharding) and sh.mesh == mesh and sh.is_fully_replicated:
                return x
            x = gather_to_host(x)
        arr = np.asarray(x)
        if keep_host is not None:
            host_g[keep_host] = arr
        return replicate_to_mesh(arr, mesh)

    T_rep = _rep_leaf(T_diag)
    V_rep = _rep_leaf(V_scf)
    Gx_rep = _rep_leaf(Gx, keep_host="Gx")
    Gy_rep = _rep_leaf(Gy, keep_host="Gy")
    Gz_rep = _rep_leaf(Gz, keep_host="Gz")
    Z_rep = _rep_leaf(vnl_Z)
    E_rep = jax.tree_util.tree_map(_rep_leaf, vnl_E)
    mask_rep = _rep_leaf(mask, keep_host="mask")
    e_treedef = jax.tree_util.tree_structure(E_rep)
    tx = _resolve_dft_sphere_tx(
        V_rep,
        host_g.get("Gx", Gx_rep),
        host_g.get("Gy", Gy_rep),
        host_g.get("Gz", Gz_rep),
        host_g.get("mask", mask_rep),
        dtype=jnp.complex128,
        sphere_tx=sphere_tx,
    )
    eff_col_chunk = max(1, min(int(col_chunk), 32))
    return _dense_matrix_k_sharded_kernel(
        mesh, int(nspinor), ngkmax, eff_col_chunk, e_treedef, sphere_tx=tx,
    )(T_rep, V_rep, Gx_rep, Gy_rep, Gz_rep, Z_rep, E_rep, mask_rep)


def matrix(psi_box: jax.Array, H_k: HamiltonianK) -> jax.Array:
    """Convenience: ⟨m|H|n⟩ from a HamiltonianK dataclass."""
    return build_matrix_k(
        psi_box, H_k.T_diag, H_k.V_scf,
        H_k.Gx, H_k.Gy, H_k.Gz,
        H_k.vnl_Z, H_k.vnl_E, H_k.mask,
    )


# ═══════════════════════════════════════════════════════════════════════
#  Velocity / dipole matrix elements
# ═══════════════════════════════════════════════════════════════════════

@jax.jit
def apply_kinetic_velocity_to_ket(psi_G, G_int, k_crys, B):
    """v_kin^α |n,k⟩ on the same G-sphere as ``psi_G``.  Returns
    ``(3, nb, nspinor, nG)`` complex.

    The kinetic velocity in Rydberg atomic units is
    ``v_kin = 2(k + G)_cart`` (i.e. ``-i∇`` with the factor-of-2
    Rydberg-momentum convention used by the rest of LORRAX); see
    :func:`momentum_matrix_k` for the q=0 matrix-element wrapper.
    Pulling the apply step out lets the q=0 dipole path AND the
    finite-q SOS pipeline share a single source of truth for the
    velocity operator.
    """
    K_cart = (G_int.astype(jnp.float64) + k_crys[None, :]) @ B            # (nG, 3)
    return 2.0 * jnp.einsum('Gi,nsG->insG', K_cart, psi_G, optimize=True)


def apply_kinetic_contact_to_ket(psi_G):
    r"""``d2T/dK_a dK_b |psi> = 2 delta_ab |psi>`` in Ry units."""
    eye = 2.0 * jnp.eye(3, dtype=psi_G.real.dtype)
    return jnp.einsum('ab,nsG->abnsG', eye, psi_G, optimize=True)


@jax.jit
def momentum_matrix_k(psi_G, G_int, k_crys, B):
    """Kinetic part of velocity: p_i = 2(k+G)_i.  Returns (3, nb, nb).

    Thin bra-contraction wrapper around :func:`apply_kinetic_velocity_to_ket`.
    """
    v_ket = apply_kinetic_velocity_to_ket(psi_G, G_int, k_crys, B)         # (3, nb, ns, nG)
    return jnp.einsum('msG,insG->imn', jnp.conj(psi_G), v_ket,
                      optimize=True)
