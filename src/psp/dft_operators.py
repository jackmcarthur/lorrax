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

from common.fft_helpers import local_fftn3, local_ifftn3  # 3-D fields: all three axes

from common.fft_helpers import local_fftn3, local_ifftn3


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
    blat: float | None,
    truncation_2d: bool,
    *,
    need_g_cart: bool = False,
):
    """One reciprocal-grid/G2 source for scalar and transverse Poisson."""
    nx2, ny2, nz2 = (int(s) for s in fft_grid)
    fx = jnp.fft.fftfreq(nx2) * nx2
    fy = jnp.fft.fftfreq(ny2) * ny2
    fz = jnp.fft.fftfreq(nz2) * nz2
    ix, iy, iz = fx[:, None, None], fy[None, :, None], fz[None, None, :]
    M = jnp.asarray(bdot, dtype=jnp.float64)
    G2 = (M[0, 0] * ix * ix + M[1, 1] * iy * iy + M[2, 2] * iz * iz
          + 2 * M[0, 1] * ix * iy + 2 * M[0, 2] * ix * iz
          + 2 * M[1, 2] * iy * iz)
    zero_mask = ((jnp.arange(nx2)[:, None, None] == 0)
                 & (jnp.arange(ny2)[None, :, None] == 0)
                 & (jnp.arange(nz2)[None, None, :] == 0))
    G2_safe = jnp.where(zero_mask, 1.0, G2)

    G_cart = None
    f2d = None
    if (truncation_2d or need_g_cart) and bvec is not None and blat is not None:
        B = jnp.asarray(bvec, dtype=jnp.float64) * float(blat)
        G_cart = jnp.stack(jnp.broadcast_arrays(
            ix * B[0, 0] + iy * B[1, 0] + iz * B[2, 0],
            ix * B[0, 1] + iy * B[1, 1] + iz * B[2, 1],
            ix * B[0, 2] + iy * B[1, 2] + iz * B[2, 2],
        ))
        if truncation_2d:
            zc = jnp.pi / B[2, 2]
            kxy = jnp.sqrt(G_cart[0] ** 2 + G_cart[1] ** 2)
            f2d = 1.0 - jnp.exp(-zc * kxy) * jnp.cos(G_cart[2] * zc)
    return G2_safe, zero_mask, G_cart, f2d


def poisson_potential_from_rhoG(
    rho_G: jnp.ndarray,
    bdot: jnp.ndarray,
    bvec: jnp.ndarray | None = None,
    blat: float | None = None,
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

    V_G = V_G.at[..., 0, 0, 0].set(0.0)
    return jnp.real(local_ifftn3(V_G, axes=(-3, -2, -1), norm='ortho'))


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
    return _transverse_potential_from_current(
        current_r, bdot, bvec, blat, truncation_2d,
        tt_metric_sign=tt_metric_sign)


@functools.partial(jax.jit,
                   static_argnames=("blat", "truncation_2d", "tt_metric_sign"))
def _transverse_potential_from_current(
    current_r: jnp.ndarray,
    bdot: jnp.ndarray,
    bvec: jnp.ndarray,
    blat: float,
    truncation_2d: bool,
    *,
    tt_metric_sign: float,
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
    if not np.isfinite(float(tt_metric_sign)):
        raise ValueError(
            f"tt_metric_sign must be finite; got {tt_metric_sign!r}")

    geometry = _poisson_reciprocal_geometry(
        tuple(int(s) for s in J_r.shape[-3:]),
        bdot, bvec, blat, truncation_2d, need_g_cart=True)
    G2_safe, zero_mask, G_cart, _f2d = geometry
    if G_cart is None:
        raise ValueError(
            "transverse current requires bvec and blat for its Cartesian "
            "projector")

    from ffi import _services
    _services.ensure_on_path()
    from vcoul import apply_transverse_projector
    J_G = local_fftn3(J_r, axes=(-3, -2, -1), norm='ortho')
    J_transverse_G = jnp.moveaxis(apply_transverse_projector(
        jnp.moveaxis(G_cart, 0, -1), jnp.moveaxis(J_G, 0, -1),
        jnp.where(zero_mask, 0.0, G2_safe)), -1, 0)
    J_transverse_G = jnp.where(
        (~zero_mask)[None, ...], J_transverse_G,
        jnp.zeros_like(J_transverse_G))

    sign = jnp.asarray(float(tt_metric_sign), dtype=jnp.float64)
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


def generate_gvectors_k(kpoint_idx, sym, wfn, meta):
    """G-vectors for one k-point via SymMaps (GW path) — **ragged**.

    LEGACY / REFERENCE.  Every operator in ``psp`` and ``gw.kin_ion_io``
    now takes :func:`padded_gvectors`; this is kept because owner
    decision D10 gates the padded route *against* it, so the comparison
    needs both routes to stay callable from one process.

    Returns (Gk_crys, kpoint_crys): (ngk[ik], 3) int and (3,) float.

    Post-P5 migration: ``sym.get_gvecs_kfull`` moved into ``WfnLoader``;
    re-fetch the full-BZ G-table from the loader and slice the single
    requested k.  ``WfnLoader`` caches the table so this is cheap on
    repeated calls.

    The slice back to ``ngk[ik]`` is what makes every consumer's per-k
    kernel recompile once per DISTINCT ``ngk`` and blocks ``lax.scan``
    over k.  Consumers that can carry a mask should use
    :func:`padded_gvectors` instead — the loader's table is *already*
    the padded one, so the fixed-shape route is strictly less work.
    """
    loader = _as_loader(wfn)
    gvecs_full = loader.gvecs(k="full_bz")           # (n_full, ngkmax, 3) int32
    ngk_full = loader.ngk_valid(k="full_bz")         # (n_full,) int32
    kvecs_full = loader.kvecs(k="full_bz")           # paired reciprocal representative
    nk = int(kpoint_idx)
    kpoint_crys = jnp.asarray(kvecs_full[nk], dtype=jnp.float64)
    Gk_crys = jnp.asarray(gvecs_full[nk, : int(ngk_full[nk])], dtype=jnp.int32)
    return Gk_crys, kpoint_crys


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
    Returns (nx, ny, nz, 3) float64.
    """
    gx = np.fft.fftfreq(nx, d=1.0 / nx).astype(int)
    gy = np.fft.fftfreq(ny, d=1.0 / ny).astype(int)
    gz = np.fft.fftfreq(nz, d=1.0 / nz).astype(int)
    Gx, Gy, Gz = np.meshgrid(gx, gy, gz, indexing='ij')
    G_crys = np.stack([Gx, Gy, Gz], axis=-1).astype(float)
    return jnp.asarray(np.einsum('...i,ij->...j', G_crys, B), dtype=jnp.float64)


# ═══════════════════════════════════════════════════════════════════════
#  Per-component builders
# ═══════════════════════════════════════════════════════════════════════
#
# Each function constructs one piece of the Hamiltonian.
# They are called by setup_H_k_from_kvec and also available individually.

def compute_ngkmax(kpoints, bdot, ecutwfc, fft_grid):
    """Maximum number of G-vectors across all k-points.

    Pure integer counting — no large arrays stored.  Use this once at
    startup so every ``setup_H_k_from_kvec`` call can pad to the same
    ``ngkmax``, giving one JIT compilation for all k-points.

    Parameters
    ----------
    kpoints : (nk, 3) — k-points in crystal coordinates
    bdot : (3,3) — reciprocal metric in bohr⁻²
    ecutwfc : float — PW cutoff (Ry)
    fft_grid : (nx, ny, nz)
    """
    kpoints = np.asarray(kpoints, dtype=np.float64)
    bdot = np.asarray(bdot, dtype=np.float64)
    nx, ny, nz = int(fft_grid[0]), int(fft_grid[1]), int(fft_grid[2])

    gx = np.fft.fftfreq(nx, d=1.0 / nx).astype(int)
    gy = np.fft.fftfreq(ny, d=1.0 / ny).astype(int)
    gz = np.fft.fftfreq(nz, d=1.0 / nz).astype(int)
    Gx, Gy, Gz = np.meshgrid(gx, gy, gz, indexing="ij")
    G_all = np.stack([Gx.ravel(), Gy.ravel(), Gz.ravel()], axis=-1).astype(np.float64)

    ngk_max = 0
    for ik in range(len(kpoints)):
        KG = G_all + kpoints[ik][None, :]
        KG_sq = np.einsum("gi,ij,gj->g", KG, bdot, KG)
        ngk_max = max(ngk_max, int(np.sum(KG_sq <= ecutwfc)))
    return ngk_max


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


@functools.partial(jax.jit, static_argnames=("truncation_2d", "blat"))
def compute_V_H_and_V_xc(
    rho_val: jax.Array,
    rho_core: jax.Array,
    rhog_core: jax.Array,
    G_cart: jax.Array,
    bdot: jax.Array,
    bvec: jax.Array,
    blat: float,
    *,
    truncation_2d: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Compute V_H and V_xc.  Returns (V_H_r, V_xc_r) both (nx, ny, nz) in Ry.

    Uses PBE by default.  For a different functional, call compute_V_xc
    from psp.xc directly.
    """
    from psp.xc import compute_V_xc, pbe_functional

    # ── V_H via Poisson ──
    rho_G_ortho = local_fftn3(rho_val, norm='ortho')
    V_H_r = jnp.real(poisson_potential_from_rhoG(
        rho_G_ortho, bdot, bvec, blat, truncation_2d=truncation_2d))

    # ── V_xc ──
    rho_total = rho_val + rho_core
    # Precise G-space total density (analytic core + FFT valence)
    rho_core_gridded = jnp.real(local_ifftn3(rhog_core))
    rho_G_total = local_fftn3(rho_total - rho_core_gridded) + rhog_core

    xc_fn, level = pbe_functional()
    V_xc_r = compute_V_xc(rho_total, rho_G_total, G_cart, xc_fn, level)

    return V_H_r, V_xc_r


@functools.partial(jax.jit, static_argnames=("truncation_2d", "blat", "ecutrho"))
def compute_V_H_and_V_xc_noncollinear(
    rho_val: jax.Array,
    rho_core: jax.Array,
    rhog_core: jax.Array,
    mag: jax.Array,
    G_cart: jax.Array,
    bdot: jax.Array,
    bvec: jax.Array,
    blat: float,
    *,
    ecutrho: float,
    truncation_2d: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """V_H, v_xc and B_xc for a noncollinear magnetic run (PBE, QE's general branch).

    ``mag`` is m(r) (3, nx, ny, nz) in ρ's units; ρ_core enters ρ only.
    Returns ``(V_H_r, v_xc_r, B_xc_r)``; see :func:`psp.xc.compute_V_xc_noncollinear`.
    """
    from psp.xc import compute_V_xc_noncollinear, pbe_functional_polarized

    rho_G_ortho = local_fftn3(rho_val, norm='ortho')
    V_H_r = jnp.real(poisson_potential_from_rhoG(
        rho_G_ortho, bdot, bvec, blat, truncation_2d=truncation_2d))
    rho_total = rho_val + rho_core
    rho_core_gridded = jnp.real(local_ifftn3(rhog_core))
    rho_G_total = local_fftn3(rho_total - rho_core_gridded) + rhog_core
    v_xc, B_xc = compute_V_xc_noncollinear(
        rho_total, rho_G_total, mag, G_cart, pbe_functional_polarized(),
        ecutrho)
    return V_H_r, v_xc, B_xc


def local_potential(psi_r: jax.Array, V_scf: jax.Array) -> jax.Array:
    """V ψ on the real-space grid: ``V_scf`` (nx,ny,nz) scalar, or a spin matrix.

    A magnetic run carries ``V_scf`` as (2, 2, nx, ny, nz), V^{αβ} = v δ_αβ +
    B·σ_αβ (:func:`build_V_scf`), applied as (Vψ)_α = Σ_β V^{αβ} ψ_β on
    ``psi_r`` (nvec, 2, nx, ny, nz).
    """
    if V_scf.ndim == 3:
        return psi_r * V_scf
    return jnp.einsum("abxyz,vbxyz->vaxyz", V_scf, psi_r)


def build_V_scf(
    V_loc_r: jax.Array,
    V_H_r: jax.Array | None = None,
    V_xc_r: jax.Array | None = None,
    B_xc_r: jax.Array | None = None,
) -> jax.Array:
    """Combine the local potentials into V_scf = V_loc + V_H + V_xc.

    Each argument is (nx, ny, nz) in Ry on the FFT grid, or None to omit.

    Components
    ----------
    V_loc : ionic pseudopotential (local part), from build_local_ionic_potential_on_G_total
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
    Bx, By, Bz = (jnp.asarray(b, dtype=jnp.float64) for b in B_xc_r)
    return jnp.stack([
        jnp.stack([V_scf + Bz, Bx - 1j * By]),
        jnp.stack([Bx + 1j * By, V_scf - Bz]),
    ]).astype(jnp.complex128)


@jax.jit
def gather_psi_G(psi_box, Gx, Gy, Gz, mask=None):
    """Gather sparse plane-wave coefficients from the FFT box.

    Parameters
    ----------
    psi_box : (nb, nspinor, nx, ny, nz) complex128
    Gx, Gy, Gz : (nG,) int32 FFT-box indices
    mask : (nG,) bool or float, optional

    Returns
    -------
    psi_G : (nb, nspinor, nG) complex128
    """
    psi_G = psi_box[:, :, Gx, Gy, Gz]
    if mask is None:
        return psi_G
    mask_f = jnp.asarray(mask, dtype=psi_G.dtype)[None, None, :]
    return psi_G * mask_f


def gather_psi_G_from_crys(psi_box, Gk_crys, mask=None):
    """Convenience wrapper around ``gather_psi_G`` for an integer G-list."""
    G_int = jnp.asarray(Gk_crys, dtype=jnp.int32)
    return gather_psi_G(psi_box, G_int[:, 0], G_int[:, 1], G_int[:, 2], mask)


def vnl_matrix_from_kdata(psi_box, Gk_crys, kdata, mask=None):
    """Convenience: <m|V_NL|n> from FFT-box states and prebuilt VNL k-data."""
    import psp.vnl_ops as vnl_ops

    psi_G = gather_psi_G_from_crys(psi_box, Gk_crys, mask)
    # Slice to physical spinor components if bispinor wavefunctions have
    # more spinor components than the VNL coupling (e.g. 4 vs 2).
    coupling = vnl_ops.preferred_coupling(kdata)
    nspinor_E = vnl_ops.coupling_nspinor(kdata)
    if psi_G.shape[1] > nspinor_E:
        psi_G = psi_G[:, :nspinor_E, :]
    return vnl_ops.vnl_matrix(psi_G, kdata.Z, coupling)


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
    """Resolve explicit, scoped-context, or concrete per-k ``CompactSphereTransform``."""
    if dtype != jnp.complex128:
        return None
    from common.wfn_transforms import CompactSphereTransform, active_sphere_transform
    grid = tuple(int(v) for v in V_scf.shape[-3:])
    tx = sphere_tx if sphere_tx is not None else active_sphere_transform(grid)
    if tx is None:
        tx = CompactSphereTransform.from_gvecs(Gx, Gy, Gz, grid, mask=mask)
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
    if psi_box.dtype == jnp.complex128:
        from common.fourier_plan import LocalFourierPlan
        psi_r = LocalFourierPlan(grid, (-3, -2, -1), sign=+1, norm='ortho')(psi_box)
        Vpsi_r = local_potential(psi_r, V_scf)
        if sphere_tx is not None and not sphere_tx.is_full:
            Vpsi_c = sphere_tx.plan_to_gsphere(norm='ortho')(Vpsi_r)
            H_G = H_G + sphere_tx.gather_gvecs(Vpsi_c, Gx, Gy, Gz, mask=mask)
        else:
            Vpsi_box = LocalFourierPlan(grid, (-3, -2, -1), sign=-1, norm='ortho')(Vpsi_r)
            H_G = H_G + Vpsi_box[:, :, Gx, Gy, Gz] * mask_f
    else:
        psi_r = local_ifftn3(psi_box, axes=(-3, -2, -1), norm='ortho')
        H_G = H_G + local_fftn3(
            local_potential(psi_r, V_scf), axes=(-3, -2, -1), norm='ortho'
        )[:, :, Gx, Gy, Gz] * mask_f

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


@functools.partial(jax.jit, static_argnames=('sphere_tx',))
def _apply_H_k_from_G_jit(psi_G, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
                          *, sphere_tx=None):
    nx, ny, nz = (int(v) for v in V_scf.shape[-3:])
    grid = (nx, ny, nz)
    mask_f = mask[None, None, :].astype(psi_G.dtype)
    psi_G_m = psi_G * mask_f

    # T·ψ on the G-sphere directly — no scatter/gather needed.
    H_G = T_diag[None, None, :] * psi_G_m

    # V_scf path: compact G-bbox scatter → pruned IFFT → V_scf → pruned FFT → gather.
    # Uses ``.add()`` (not ``.set()``) so ngkmax-padded (0,0,0) slots cannot clobber G=0.
    if psi_G.dtype == jnp.complex128:
        if sphere_tx is not None and not sphere_tx.is_full:
            psi_c = sphere_tx.scatter_gvecs(psi_G_m, Gx, Gy, Gz, mask=mask)
            psi_r = sphere_tx.plan_to_rbox(norm='ortho')(psi_c)
            Vpsi_c = sphere_tx.plan_to_gsphere(norm='ortho')(local_potential(psi_r, V_scf))
            H_G = H_G + sphere_tx.gather_gvecs(Vpsi_c, Gx, Gy, Gz, mask=mask)
        else:
            from common.fourier_plan import LocalFourierPlan
            psi_box = jnp.zeros((*psi_G.shape[:2], nx, ny, nz), dtype=psi_G.dtype)
            psi_box = psi_box.at[:, :, Gx, Gy, Gz].add(psi_G_m)
            psi_r = LocalFourierPlan(grid, (-3, -2, -1), sign=+1, norm='ortho')(psi_box)
            Vpsi_box = LocalFourierPlan(grid, (-3, -2, -1), sign=-1, norm='ortho')(
                local_potential(psi_r, V_scf))
            H_G = H_G + Vpsi_box[:, :, Gx, Gy, Gz] * mask_f
    else:
        psi_box = jnp.zeros((*psi_G.shape[:2], nx, ny, nz), dtype=psi_G.dtype)
        psi_box = psi_box.at[:, :, Gx, Gy, Gz].add(psi_G_m)
        psi_r = local_ifftn3(psi_box, axes=(-3, -2, -1), norm='ortho')
        Vpsi_box = local_fftn3(local_potential(psi_r, V_scf), axes=(-3, -2, -1), norm='ortho')
        H_G = H_G + Vpsi_box[:, :, Gx, Gy, Gz] * mask_f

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


@functools.partial(jax.jit, static_argnames=('vector_batch', 'sphere_tx'))
def _apply_H_k_batched_jit(psi_G, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E,
                           mask, *, vector_batch=32, sphere_tx=None):
    if vector_batch <= 0:
        raise ValueError('vector_batch must be positive')
    def one(block):
        return _apply_H_k_from_G_jit(block, T_diag, V_scf, Gx, Gy, Gz,
                                     vnl_Z, vnl_E, mask, sphere_tx=sphere_tx)
    count, tail = divmod(psi_G.shape[0], vector_batch)
    parts = []
    if count:
        blocks = psi_G[:count*vector_batch].reshape(
            count, vector_batch, *psi_G.shape[1:])
        parts.append(jax.lax.map(one, blocks).reshape(
            count*vector_batch, *psi_G.shape[1:]))
    if tail:
        parts.append(one(psi_G[count*vector_batch:]))
    if not parts:
        return jnp.zeros_like(psi_G)
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)


def apply_H_k_batched(psi_G, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E,
                      mask, *, vector_batch=32, sphere_tx=None):
    """Bound FFT producer memory while applying the ordinary sparse-G H.

    Complete vector blocks run in a fixed-shape map; an exact-width tail
    avoids evaluating H on zero vectors. The output retains input ordering.
    """
    tx = _resolve_dft_sphere_tx(V_scf, Gx, Gy, Gz, mask, dtype=psi_G.dtype,
                                sphere_tx=sphere_tx)
    return _apply_H_k_batched_jit(
        psi_G, T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
        vector_batch=vector_batch, sphere_tx=tx)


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
    if psi_box.dtype == jnp.complex128:
        from common.fourier_plan import LocalFourierPlan
        psi_r = LocalFourierPlan(grid, (-3, -2, -1), sign=+1, norm='ortho')(psi_box)
        Vpsi_r = local_potential(psi_r, V_scf)
        if sphere_tx is not None and not sphere_tx.is_full:
            Vpsi_c = sphere_tx.plan_to_gsphere(norm='ortho')(Vpsi_r)
            Vpsi_G = sphere_tx.gather_gvecs(Vpsi_c, Gx, Gy, Gz, mask=mask)
        else:
            Vpsi_G = LocalFourierPlan(grid, (-3, -2, -1), sign=-1, norm='ortho')(
                Vpsi_r)[:, :, Gx, Gy, Gz] * mask_f
    else:
        psi_r = local_ifftn3(psi_box, axes=(-3, -2, -1), norm='ortho')
        Vpsi_G = local_fftn3(
            local_potential(psi_r, V_scf), axes=(-3, -2, -1), norm='ortho'
        )[:, :, Gx, Gy, Gz] * mask_f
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


@functools.partial(jax.jit, static_argnames=("nspinor",))
def dense_matrix_k(T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask, *, nspinor):
    """H_k(sG, s'G') on the whole G-sphere: ``apply_H_k_batched`` on the unit basis.

    Column ``(s', G')`` is H applied to the plane wave ``e_{s'G'}``, so every
    term (T, V_scf through the FFT box, V_NL) is the operator the Davidson
    route applies, not a second assembly of it.  Rows and columns are
    spinor-major, ``s·ngkmax + G``; returns ``(N, N)`` complex128 with
    ``N = nspinor·ngkmax``.

    Padded G (``mask`` false; ``setup_H_k_from_kvec(..., ngkmax=)``) carry
    zero rows and columns except a diagonal ``h_pad`` above the whole
    spectrum (the Gershgorin bound of the physical block plus 1 Ry), so the
    lowest ``nspinor·nG`` eigenpairs are exactly the physical ones and
    every k has one shape.  Returns ``(H, h_pad)``.
    """
    n = nspinor * int(T_diag.shape[0])
    unit = jnp.eye(n, dtype=jnp.complex128).reshape(n, nspinor, -1)
    columns = apply_H_k_batched(unit, T_diag, V_scf, Gx, Gy, Gz,
                                vnl_Z, vnl_E, mask)
    H = columns.reshape(n, n).T
    h_pad = jnp.max(jnp.sum(jnp.abs(H), axis=1)) + 1.0
    pad = jnp.tile(~mask, nspinor)
    return H + jnp.diag(jnp.where(pad, h_pad, 0.0)), h_pad


@functools.lru_cache(maxsize=16)
def _dense_matrix_k_sharded_kernel(mesh, nspinor: int, ngkmax: int, col_chunk: int, e_treedef):
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    import lxkit

    n = int(nspinor) * int(ngkmax)
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    r_len = n // px
    c_len = n // py
    blk = min(c_len, max(1, int(col_chunk)))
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
            cols = apply_H_k_batched(
                unit, T_d, V_s, gx, gy, gz, z_proj, e_coup, m_g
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
        r_ids = r0 + jnp.arange(r_len, dtype=jnp.int32)
        c_ids = c0 + jnp.arange(c_len, dtype=jnp.int32)
        diag_pad = (r_ids[:, None] == c_ids[None, :]) & pad[r_ids][:, None]
        H_tile = H_tile + jnp.where(diag_pad, h_pad, 0.0)
        return H_tile, h_pad

    return jax.jit(shard_map(
        _build_tile,
        mesh=mesh,
        in_specs=(P(), P(), P(), P(), P(), P(), E_spec, P()),
        out_specs=(P("x", "y"), P()),
        check_vma=False,
    ))


def dense_matrix_k_sharded(
    T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask, *,
    nspinor: int,
    mesh,
    col_chunk: int = 128,
):
    """Build 2D-sharded ``H_k`` at ``P('x', 'y')`` with ``O(N^2 / P)`` peak HBM per rank.

    Each rank evaluates ``apply_H_k_batched`` only on its column block in
    chunks of width ``col_chunk`` and retains only its row block, avoiding any
    single-device ``(N, N)`` allocation.  Requires ``N = nspinor * ngkmax``
    divisible by both ``mesh.shape['x']`` and ``mesh.shape['y']``.
    Returns ``(H_sharded, h_pad)`` where ``H_sharded`` has sharding
    ``NamedSharding(mesh, P('x', 'y'))`` and ``h_pad`` is replicated scalar.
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

    def _rep_leaf(x):
        if x is None:
            return None
        if isinstance(x, jax.Array):
            sh = getattr(x, "sharding", None)
            if isinstance(sh, NamedSharding) and sh.mesh == mesh and sh.is_fully_replicated:
                return x
            x = gather_to_host(x)
        return replicate_to_mesh(np.asarray(x), mesh)

    T_rep = _rep_leaf(T_diag)
    V_rep = _rep_leaf(V_scf)
    Gx_rep = _rep_leaf(Gx)
    Gy_rep = _rep_leaf(Gy)
    Gz_rep = _rep_leaf(Gz)
    Z_rep = _rep_leaf(vnl_Z)
    E_rep = jax.tree_util.tree_map(_rep_leaf, vnl_E)
    mask_rep = _rep_leaf(mask)
    e_treedef = jax.tree_util.tree_structure(E_rep)
    return _dense_matrix_k_sharded_kernel(
        mesh, int(nspinor), ngkmax, int(col_chunk), e_treedef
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
