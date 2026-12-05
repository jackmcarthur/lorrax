"""
psp/vnl_ops.py — Fast VNL operator: build once, apply many times.

All channels × atoms × betas are concatenated into a single dense
projector matrix Z of shape (total_R, nG). E may be a dense block-diagonal
(nspinor, nspinor, total_R, total_R) matrix or compact channel SOC blocks.
The ordinary action shares one coupling contraction for both formats.

Radial form factors use table lookup on a uniform q-grid (linear
interpolation) instead of spline evaluation. This keeps the production
path in a single JAX/table architecture and is still accurate with a
50k-point table (spacing ~1e-4).

Solid harmonics (Cartesian polynomials) replace angular Y_lm for
autodiff-safe behaviour at K=0.
"""
from __future__ import annotations

import functools
import os
from dataclasses import dataclass
import numpy as np
import jax
import jax.numpy as jnp

from psp.radial.build_projectors_qe import (
    build_E_blocks_full, pseudo_has_j_channels, pseudo_soc_strength_ry,
)
from psp.radial.solid_harmonics import (
    all_solid_harmonics as _all_solid_harmonics,
    all_solid_harmonics_and_grad as _all_solid_harmonics_and_grad,
    solid_harmonics_jax as _solid_harmonics_jax,
)
from runtime.padding import padded_axis
from common.log import block as log_block, get_logger, message

log = get_logger(__name__)


@functools.partial(jax.tree_util.register_dataclass,
                   data_fields=('groups', 'fast_mats', 'diag_real_all'),
                   meta_fields=('spans', 'kinds', 'dims', 'nspinor',
                                'total_R', 'is_hermitian'))
@dataclass(frozen=True)
class CompactVNLCoupling:
    """SOC matrices once per channel with exact sparsity fast-paths.

    ``groups`` holds the canonical ``(ns, ns, R_ch, R_ch)`` channel blocks
    (tiny, independent of ``natoms``).  ``fast_mats`` holds the specialized
    representation per channel selected by exact-zero classification in
    :func:`compact_vnl_coupling`:

    - ``"diag_real"``: real, spin-diagonal, row-diagonal ``(R_ch, ns)`` f64.
      When every channel qualifies, ``diag_real_all`` ``(total_R, ns)`` f64
      reduces the entire coupling to a single elementwise multiply.
    - ``"real_spin_diag_m_diag"``: real, spin-diagonal, spin-identical,
      m-diagonal ``D_beta`` ``(nbeta, nbeta)`` f64 (QE ``average_pp`` and
      scalar-relativistic non-diagonal ``PP_DIJ``).
    - ``"beta_diag_soc"``: complex128 SOC block-diagonal across ``beta``,
      ``(nbeta, msize * ns, msize * ns)``.
    - ``"full"``: general complex128 ``(R_ch * ns, R_ch * ns)`` (e.g. Gaunt
      off-diagonal ``PP_DIJ`` with ``soc=True``).
    """
    groups: tuple
    fast_mats: tuple
    diag_real_all: jax.Array | None
    spans: tuple
    kinds: tuple
    dims: tuple
    nspinor: int
    total_R: int
    is_hermitian: bool = True


def _classify_channel_coupling(E_np: np.ndarray, nbeta: int, msize: int):
    """Exact-zero algebraic classification of one ``(ns, ns, R_ch, R_ch)`` block."""
    ns = int(E_np.shape[0])
    R_ch = int(E_np.shape[2])
    is_real = bool(np.all(E_np.imag == 0.0))
    spin_diag = (ns == 1) or bool(
        np.all(E_np[0, 1] == 0.0) and np.all(E_np[1, 0] == 0.0)
    )
    if is_real and spin_diag:
        # Check row-diagonal: E[s, s, r, q] == 0 for r != q.
        eye_r = np.eye(R_ch, dtype=bool)
        row_diag = all(
            bool(np.all(E_np[s, s].real[~eye_r] == 0.0)) for s in range(ns)
        )
        if row_diag:
            d_rs = np.stack(
                [np.diag(E_np[s, s].real) for s in range(ns)], axis=1
            ).astype(np.float64, copy=False)  # (R_ch, ns)
            return "diag_real", jnp.asarray(d_rs, dtype=jnp.float64)

        # Check spin-identical and m-diagonal/m-independent: D_beta (x) I_m (x) I_s.
        spin_same = (ns == 1) or bool(np.array_equal(E_np[0, 0].real, E_np[1, 1].real))
        if spin_same and nbeta * msize == R_ch:
            E4 = E_np[0, 0].real.reshape(nbeta, msize, nbeta, msize)
            eye_m = np.eye(msize, dtype=bool)
            m_off = E4.transpose(0, 2, 1, 3)[..., ~eye_m]
            if bool(np.all(m_off == 0.0)):
                D0 = E4[:, 0, :, 0]
                if all(bool(np.array_equal(E4[:, m, :, m], D0)) for m in range(1, msize)):
                    return "real_spin_diag_m_diag", jnp.asarray(
                        np.ascontiguousarray(D0, dtype=np.float64), dtype=jnp.float64)

    # Check beta-diagonal SOC (standard ONCV FR without off-diagonal PP_DIJ).
    if nbeta > 1 and nbeta * msize == R_ch:
        E6 = E_np.reshape(ns, ns, nbeta, msize, nbeta, msize)
        eye_b = np.eye(nbeta, dtype=bool)
        if bool(np.all(E6.transpose(0, 1, 3, 5, 2, 4)[..., ~eye_b] == 0.0)):
            # (nbeta, msize, ns, msize, ns) -> (nbeta, msize*ns, msize*ns)
            blocks = [
                np.ascontiguousarray(
                    E6[:, :, b, :, b, :].transpose(2, 0, 3, 1).reshape(
                        msize * ns, msize * ns),
                    dtype=np.complex128)
                for b in range(nbeta)
            ]
            return "beta_diag_soc", jnp.asarray(np.stack(blocks, axis=0), dtype=jnp.complex128)

    # General dense channel block with fused (r, s) and (q, t) axes.
    E_rs = np.ascontiguousarray(
        E_np.transpose(2, 0, 3, 1).reshape(R_ch * ns, R_ch * ns),
        dtype=np.complex128)
    return "full", jnp.asarray(E_rs, dtype=jnp.complex128)


def compact_vnl_coupling(setup):
    """Plan the ordinary VNL action from authenticated coupled row metadata."""
    max_rows = max((ch.R for ch in setup.channels), default=1)
    blocks = _coupled_projector_row_blocks(setup, max_rows)
    groups, fast_mats, spans, kinds, dims = [], [], [], [], []
    diag_chunks = []
    all_diag_real = True
    is_hermitian = True
    cursor = 0
    ns = int(setup.nspinor)
    for ich, ch in enumerate(setup.channels):
        rows = [(start, stop) for start, stop, channel in blocks if channel == ich]
        if not rows:
            continue
        for start, stop in rows:
            if start != cursor:
                raise ValueError('compact VNL requires canonical contiguous channel rows')
            cursor = stop
        E = np.asarray(ch.E, dtype=np.complex128)[:ns, :ns]
        if E.shape != (ns, ns, ch.R, ch.R):
            raise ValueError('compact VNL coupling has inconsistent SOC block shape')
        scale = float(np.max(np.abs(E))) if E.size else 0.0
        if scale > 0.0:
            herm_err = float(np.max(np.abs(E - np.conj(E.transpose(1, 0, 3, 2)))))
            if herm_err > 1e-13 * max(scale, 1.0):
                is_hermitian = False
        kind, fast_mat = _classify_channel_coupling(E, int(ch.nbeta), int(ch.msize))
        groups.append(jnp.asarray(E, dtype=jnp.complex128))
        fast_mats.append(fast_mat)
        spans.append((rows[0][0], rows[-1][1]))
        kinds.append(kind)
        dims.append((len(rows), int(ch.nbeta), int(ch.msize), int(ch.R)))
        if kind == "diag_real":
            diag_chunks.append(np.tile(np.asarray(fast_mat, dtype=np.float64), (len(rows), 1)))
        else:
            all_diag_real = False
    if all_diag_real and int(setup.total_R) > 0:
        diag_real_all = jnp.asarray(np.concatenate(diag_chunks, axis=0), dtype=jnp.float64)
    elif all_diag_real and int(setup.total_R) == 0:
        diag_real_all = jnp.zeros((0, ns), dtype=jnp.float64)
    else:
        diag_real_all = None
    return CompactVNLCoupling(
        groups=tuple(groups),
        fast_mats=tuple(fast_mats),
        diag_real_all=diag_real_all,
        spans=tuple(spans),
        kinds=tuple(kinds),
        dims=tuple(dims),
        nspinor=ns,
        total_R=int(setup.total_R),
        is_hermitian=bool(is_hermitian),
    )


def build_dense_E_super(setup: "VNLSetup") -> jax.Array:
    """Explicitly materialize dense ``(ns, ns, total_R, total_R)`` ``E_super`` on demand.

    Production paths consume :class:`CompactVNLCoupling` exclusively so setup
    memory stays O(n_species) instead of O(N_atom^2).  This helper exists only
    for legacy diagnostics or unit tests that explicitly inspect dense ``E_super``.
    """
    ns = int(setup.nspinor)
    total_R = int(setup.total_R)
    E_super = np.zeros((ns, ns, total_R, total_R), dtype=np.complex128)
    offset = 0
    for ch in setup.channels:
        E_np = np.asarray(ch.E, dtype=np.complex128)[:ns, :ns]
        for _a in range(int(ch.natoms)):
            E_super[:, :, offset:offset + ch.R, offset:offset + ch.R] = E_np
            offset += ch.R
    return jnp.asarray(E_super, dtype=jnp.complex128)


def coupling_nspinor(obj) -> int:
    """Return the spinor count of a ``VNLSetup``, ``VNLKData``, or coupling."""
    ns = getattr(obj, "nspinor", None)
    if ns is not None:
        return int(ns)
    compact = getattr(obj, "E_compact", None)
    if compact is not None:
        return int(compact.nspinor)
    e_sup = getattr(obj, "E_super", None)
    if e_sup is not None:
        return int(e_sup.shape[0])
    if isinstance(obj, CompactVNLCoupling):
        return int(obj.nspinor)
    return int(obj.shape[0])


def preferred_coupling(obj):
    """Return sparse :class:`CompactVNLCoupling` when attached, else dense ``E_super``."""
    compact = getattr(obj, "E_compact", None)
    if compact is not None:
        return compact
    e_sup = getattr(obj, "E_super", None)
    if e_sup is not None:
        return e_sup
    if isinstance(obj, VNLSetup):
        return compact_vnl_coupling(obj)
    raise ValueError("object carries neither E_compact nor E_super")


def apply_projector_coupling(coefficients, coupling):
    """Apply E to ``coefficients[..., row, spin, vector]`` in either representation.

    Supports arbitrary leading batch axes (e.g. Cartesian ``(3, R, s, v)`` or
    stacked ``(4, R, s, v)``) without full-tensor ``moveaxis`` copies, using
    real / spin-diagonal / m-diagonal / beta-diagonal fast paths whenever the
    channel matrix has exact zero structure.
    """
    if coefficients.ndim < 3:
        raise ValueError(
            f"apply_projector_coupling: expected ndim >= 3, got shape {coefficients.shape}")
    lead = coefficients.shape[:-3]
    n_row, n_spin, n_vec = coefficients.shape[-3:]
    if not isinstance(coupling, CompactVNLCoupling):
        if lead:
            return jnp.einsum('stRQ,...Qtv->...Rsv', coupling, coefficients, optimize=True)
        return jnp.einsum('stRQ,Qtv->Rsv', coupling, coefficients, optimize=True)

    # Whole-operator fast path: every channel is real, spin-diagonal, row-diagonal.
    if coupling.diag_real_all is not None:
        d = coupling.diag_real_all.reshape((1,) * len(lead) + (n_row, n_spin, 1))
        return coefficients * d

    if not coupling.fast_mats:
        return jnp.zeros_like(coefficients)

    n_lead = int(np.prod(lead)) if lead else 1
    c_4d = coefficients.reshape((n_lead, n_row, n_spin, n_vec))
    results = []
    for mat, (start, stop), kind, (natoms, nbeta, msize, R_ch) in zip(
            coupling.fast_mats, coupling.spans, coupling.kinds, coupling.dims):
        blk = c_4d[:, start:stop, :, :]  # (L, natoms*R_ch, ns, nv)
        if kind == "diag_real":
            # mat: (R_ch, ns) float64 -> elementwise multiply
            out = blk.reshape(n_lead, natoms, R_ch, n_spin, n_vec) * mat[None, None, :, :, None]
        elif kind == "real_spin_diag_m_diag":
            # mat: (nbeta, nbeta) float64
            blk_f = blk.reshape(n_lead * natoms, nbeta, msize * n_spin * n_vec)
            out = jnp.einsum('pq,aqk->apk', mat, blk_f, optimize=True)
        elif kind == "beta_diag_soc":
            # mat: (nbeta, msize*ns, msize*ns) complex128; (m, s) are contiguous!
            blk_f = blk.reshape(n_lead * natoms, nbeta, msize * n_spin, n_vec)
            out = jnp.einsum('bij,abjv->abiv', mat, blk_f, optimize=True)
        else:
            # full: mat (R_ch*ns, R_ch*ns) complex128; (r, s) are contiguous!
            blk_f = blk.reshape(n_lead * natoms, R_ch * n_spin, n_vec)
            if n_lead * natoms == 1:
                out = mat @ blk_f[0]
            else:
                out = jnp.einsum('ij,ajv->aiv', mat, blk_f, optimize=True)
        results.append(out.reshape(n_lead, stop - start, n_spin, n_vec))
    merged = results[0] if len(results) == 1 else jnp.concatenate(results, axis=1)
    return merged.reshape(lead + (n_row, n_spin, n_vec))


def apply_projector_coupling_rns(coefficients, coupling):
    """Transpose-free E coupling for ``coefficients[..., row, vector, spin]``.

    Matches ``psi_G``'s contiguous ``(nb, ns, nG)`` layout so ``apply_vnl`` /
    ``apply_H_k`` / ``apply_vnl_velocity_to_ket`` avoid swapping ``(nb, ns)``
    around the O(nG) projection and re-expansion GEMMs.
    """
    if coefficients.ndim < 3:
        raise ValueError(
            f"apply_projector_coupling_rns: expected ndim >= 3, got shape {coefficients.shape}")
    lead = coefficients.shape[:-3]
    n_row, n_vec, n_spin = coefficients.shape[-3:]
    if not isinstance(coupling, CompactVNLCoupling):
        if lead:
            return jnp.einsum('stRQ,...Qvt->...Rvs', coupling, coefficients, optimize=True)
        return jnp.einsum('stRQ,Qvt->Rvs', coupling, coefficients, optimize=True)

    if coupling.diag_real_all is not None:
        d = coupling.diag_real_all.reshape((1,) * len(lead) + (n_row, 1, n_spin))
        return coefficients * d

    if not coupling.fast_mats:
        return jnp.zeros_like(coefficients)

    n_lead = int(np.prod(lead)) if lead else 1
    c_4d = coefficients.reshape((n_lead, n_row, n_vec, n_spin))
    results = []
    for mat, (start, stop), kind, (natoms, nbeta, msize, R_ch) in zip(
            coupling.fast_mats, coupling.spans, coupling.kinds, coupling.dims):
        blk = c_4d[:, start:stop, :, :]  # (L, natoms*R_ch, nv, ns)
        if kind == "diag_real":
            out = blk.reshape(n_lead, natoms, R_ch, n_vec, n_spin) * mat[None, None, :, None, :]
        elif kind == "real_spin_diag_m_diag":
            blk_f = blk.reshape(n_lead * natoms, nbeta, msize * n_vec * n_spin)
            out = jnp.einsum('pq,aqk->apk', mat, blk_f, optimize=True)
        elif kind == "beta_diag_soc":
            mat5 = mat.reshape(nbeta, msize, n_spin, msize, n_spin)
            blk_f = blk.reshape(n_lead * natoms, nbeta, msize, n_vec, n_spin)
            out = jnp.einsum('bmsqt,abqvt->abmvs', mat5, blk_f, optimize=True)
        else:
            mat4 = mat.reshape(R_ch, n_spin, R_ch, n_spin)
            blk_f = blk.reshape(n_lead * natoms, R_ch, n_vec, n_spin)
            out = jnp.einsum('rsqt,aqvt->arvs', mat4, blk_f, optimize=True)
        results.append(out.reshape(n_lead, stop - start, n_vec, n_spin))
    merged = results[0] if len(results) == 1 else jnp.concatenate(results, axis=1)
    return merged.reshape(lead + (n_row, n_vec, n_spin))


def projector_coupling_diagonal(Z, coupling):
    """Spin-summed diagonal of Z† E Z, retaining within-block off-diagonals."""
    if not isinstance(coupling, CompactVNLCoupling):
        result = jnp.zeros(Z.shape[1], dtype=Z.real.dtype)
        for spin in range(coupling.shape[0]):
            result = result + jnp.real(jnp.sum(
                jnp.conj(Z) * (coupling[spin, spin] @ Z), axis=0))
        return result
    if coupling.diag_real_all is not None:
        spin_sum_d = jnp.sum(coupling.diag_real_all, axis=1)  # (total_R,)
        return jnp.sum((Z.real * Z.real + Z.imag * Z.imag) * spin_sum_d[:, None], axis=0)
    result = jnp.zeros(Z.shape[1], dtype=Z.real.dtype)
    ns = int(coupling.nspinor)
    for E, mat, (start, stop), kind, (natoms, nbeta, msize, R_ch) in zip(
            coupling.groups, coupling.fast_mats, coupling.spans,
            coupling.kinds, coupling.dims):
        block_Z = Z[start:stop]
        if kind == "diag_real":
            d_sum = jnp.sum(mat, axis=1)  # (R_ch,)
            bz = block_Z.reshape(natoms, R_ch, Z.shape[1])
            result = result + jnp.sum(
                (bz.real * bz.real + bz.imag * bz.imag) * d_sum[None, :, None],
                axis=(0, 1))
        elif kind == "real_spin_diag_m_diag":
            bz = block_Z.reshape(natoms, nbeta, msize, Z.shape[1])
            EZ = jnp.einsum('pq,aqmg->apmg', float(ns) * mat, bz, optimize=True)
            result = result + jnp.real(jnp.sum(jnp.conj(bz) * EZ, axis=(0, 1, 2)))
        else:
            bz = block_Z.reshape(natoms, R_ch, Z.shape[1])
            E_ss = jnp.einsum('ssrq->rq', E)
            EZ = jnp.einsum('rq,aqg->arg', E_ss, bz, optimize=True)
            result = result + jnp.real(jnp.sum(jnp.conj(bz) * EZ, axis=(0, 1)))
    return result


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

def _build_unique_atom_and_eigts(
    row_tau_np: np.ndarray,
    B: np.ndarray,
    q_max: float,
    fft_grid=None,
):
    """Deduplicate atom positions and precompute 1D ``eigts1/2/3`` phase tables.

    Returns ``(atom_tau, atom_tau_cart, row_atom_idx, eigts_x, eigts_y,
    eigts_z, eigts_half, Binv)`` on device (except ``eigts_half`` static tuple).
    """
    B_np = np.asarray(B, dtype=np.float64)
    det = float(np.linalg.det(B_np)) if B_np.shape == (3, 3) else 0.0
    Binv_np = np.linalg.inv(B_np) if abs(det) > 1e-30 else np.zeros((3, 3), dtype=np.float64)

    tau_2d = np.asarray(row_tau_np, dtype=np.float64).reshape(-1, 3)
    n_rows = int(tau_2d.shape[0])
    if n_rows == 0:
        z_tau = jnp.zeros((0, 3), dtype=jnp.float64)
        z_idx = jnp.zeros((0,), dtype=jnp.int32)
        z_eig = jnp.zeros((0, 1), dtype=jnp.complex128)
        return (z_tau, z_tau, z_idx, z_eig, z_eig, z_eig, (0, 0, 0),
                jnp.asarray(Binv_np, dtype=jnp.float64))

    # Deduplicate exact crystal-coordinate triples while preserving first-seen order.
    uniq_list: list[np.ndarray] = []
    key_to_idx: dict[tuple[float, float, float], int] = {}
    row_atom_idx_np = np.empty(n_rows, dtype=np.int32)
    for r in range(n_rows):
        t = tau_2d[r]
        key = (float(t[0]), float(t[1]), float(t[2]))
        idx = key_to_idx.get(key)
        if idx is None:
            idx = len(uniq_list)
            key_to_idx[key] = idx
            uniq_list.append(t)
        row_atom_idx_np[r] = idx

    atom_tau_np = np.asarray(uniq_list, dtype=np.float64).reshape(-1, 3)
    atom_tau_cart_np = atom_tau_np @ Binv_np.T

    # Size each 1D phase table to cover the full FFT box and the q_max sphere.
    half = [8, 8, 8]
    if abs(det) > 1e-30 and float(q_max) > 0.0:
        for d in range(3):
            col_norm = float(np.linalg.norm(Binv_np[:, d]))
            bound = int(np.ceil(float(q_max) * col_norm)) + 4
            half[d] = max(half[d], bound)
    if fft_grid is not None:
        for d in range(3):
            half[d] = max(half[d], int(fft_grid[d]))

    eigts = []
    for d in range(3):
        m_d = int(half[d])
        g_vals = np.arange(-m_d, m_d + 1, dtype=np.float64)
        # Integer lattice shifts leave exp(-2pi i g * tau) invariant; wrap tau to
        # [0, 1) so large supercell/shifted coordinates avoid sin/cos arg-reduction loss.
        tau_frac = atom_tau_np[:, d] - np.floor(atom_tau_np[:, d])
        tab = np.exp(-2j * np.pi * np.outer(tau_frac, g_vals))
        eigts.append(jnp.asarray(tab, dtype=jnp.complex128))

    return (
        jnp.asarray(atom_tau_np, dtype=jnp.float64),
        jnp.asarray(atom_tau_cart_np, dtype=jnp.float64),
        jnp.asarray(row_atom_idx_np, dtype=jnp.int32),
        eigts[0], eigts[1], eigts[2],
        (int(half[0]), int(half[1]), int(half[2])),
        jnp.asarray(Binv_np, dtype=jnp.float64),
    )


@dataclass
class ChannelMeta:
    """Metadata for one (species, l) VNL channel."""
    l: int
    nbeta: int
    msize: int                      # 2l+1
    R: int                          # nbeta * msize
    tau: np.ndarray                 # (natoms, 3) crystal positions
    E: np.ndarray                   # (2, 2, R, R) D-matrix (full spin)
    beta_table_start: int           # index into flattened radial table
    natoms: int


@dataclass
class VNLSetup:
    """K-independent VNL data.  Built once from pseudopotentials.

    Radial form factors are stored as 4-point cubic Lagrange tables on a
    uniform q-grid.  Per-row metadata (beta_idx, l, m, atom_idx) and 1D
    separable ``eigts1/2/3`` atomic phase tables are precomputed on device so
    per-k Z and dZ assembly is fully vectorized with zero ``exp`` over G.
    """
    channels: list[ChannelMeta]
    dq: float
    n_q: int
    q_max: float
    G_table: jax.Array              # (total_nbeta, n_q)
    Gp_table: jax.Array | None      # (total_nbeta, n_q) or None if derivatives=False
    prefactor: float                # 4π/√Ω
    B: np.ndarray                   # (3,3) crystal→Cartesian
    cell_volume: float
    total_R: int
    nspinor: int
    E_super: jax.Array | None = None  # lazy/on-demand only (None by default)
    E_compact: CompactVNLCoupling | None = None
    l_max: int = 0
    # WHICH PROJECTORS THESE ARE.  True = j-resolved (spin-orbit in V_NL);
    # False = j-averaged scalar-relativistic (QE average_pp).  Read from
    # QE <spinorbit> by ``resolve_soc_mode`` and carried so a consumer can
    # stamp it into an artifact's provenance instead of guessing from
    # ``nspinor``.
    soc: bool = True
    # HOW ``soc`` was decided, as one human-readable line for the
    # producers' report blocks.
    soc_provenance: str = ""
    # ── Pre-flattened per-row metadata for vectorized Z/dZ assembly ──
    row_beta_idx: jax.Array | None = None  # (total_R,) int32 — which G_table row
    row_l: jax.Array | None = None         # (total_R,) int32 — angular momentum
    row_m: jax.Array | None = None         # (total_R,) int32 — m index into S_all[l]
    row_tau: jax.Array | None = None       # (total_R, 3) float64 — atom position (crystal)
    coupled_row_blocks: tuple[tuple[int, int, int], ...] = ()
    Gpp_table: jax.Array | None = None     # (total_nbeta, n_q)
    uniform_gauge_fingerprint: str = ""
    # ── On-device constants & 1D eigts1/2/3 atomic phase tables ──
    B_dev: jax.Array | None = None         # (3, 3) float64
    Binv_dev: jax.Array | None = None      # (3, 3) float64
    dq_dev: jax.Array | None = None        # () float64
    prefactor_dev: jax.Array | None = None # () float64
    row_cil: jax.Array | None = None       # (total_R,) complex128: prefactor * i^l
    atom_tau: jax.Array | None = None      # (N_at, 3) float64
    atom_tau_cart: jax.Array | None = None # (N_at, 3) float64: atom_tau @ Binv.T
    row_atom_idx: jax.Array | None = None  # (total_R,) int32
    eigts_x: jax.Array | None = None       # (N_at, 2*Mx+1) complex128
    eigts_y: jax.Array | None = None       # (N_at, 2*My+1) complex128
    eigts_z: jax.Array | None = None       # (N_at, 2*Mz+1) complex128
    eigts_half: tuple[int, int, int] | None = None

    def __post_init__(self):
        if self.B_dev is None and self.B is not None:
            self.B_dev = jnp.asarray(np.asarray(self.B, dtype=np.float64), dtype=jnp.float64)
        if self.dq_dev is None:
            self.dq_dev = jnp.asarray(float(self.dq), dtype=jnp.float64)
        if self.prefactor_dev is None:
            self.prefactor_dev = jnp.asarray(float(self.prefactor), dtype=jnp.float64)
        if self.row_cil is None and self.row_l is not None:
            row_l_np = np.asarray(self.row_l, dtype=np.int64)
            self.row_cil = jnp.asarray(
                float(self.prefactor) * (1j) ** row_l_np, dtype=jnp.complex128)
        if (self.atom_tau is None or self.eigts_x is None) and self.row_tau is not None:
            (self.atom_tau, self.atom_tau_cart, self.row_atom_idx,
             self.eigts_x, self.eigts_y, self.eigts_z,
             self.eigts_half, Binv_dev) = _build_unique_atom_and_eigts(
                np.asarray(self.row_tau, dtype=np.float64),
                np.asarray(self.B, dtype=np.float64),
                float(self.q_max),
            )
            if self.Binv_dev is None:
                self.Binv_dev = Binv_dev
        elif self.Binv_dev is None and self.B is not None:
            B_np = np.asarray(self.B, dtype=np.float64)
            det = float(np.linalg.det(B_np)) if B_np.shape == (3, 3) else 0.0
            self.Binv_dev = jnp.asarray(
                np.linalg.inv(B_np) if abs(det) > 1e-30 else np.zeros((3, 3)),
                dtype=jnp.float64)


@dataclass
class VNLKData:
    """Per-k-point VNL projector data.  Precomputed for fast apply."""
    Z: jax.Array                    # (total_R, nG) complex128
    E_super: jax.Array | None       # (nspinor, nspinor, total_R, total_R) or None
    nG: int
    total_R: int
    dZ: jax.Array | None            # (3, total_R, nG), or None iff not asked for
    g_mask: np.ndarray | None = None   # (nG,) float64 or None
    E_compact: CompactVNLCoupling | None = None
    Z_dZ: jax.Array | None = None      # (4, total_R, nG) stacked [Z, dZ] when compute_dZ=True


@dataclass(frozen=True)
class _VNLProjectorCoefficientBlock:
    r"""Private in-memory ``<beta|psi>`` operator-derivative carrier.

    It has no G axis and never crosses a public/persistence boundary. A
    durable carrier would require a canonical k/G/mask/PP/SOC/band-window
    fingerprint, which no shared artifact contract owns yet.
    """

    c: jax.Array                    # (R, spin, band)
    dc_cart: jax.Array | None       # (cart, R, spin, band)
    d2c_cart: jax.Array | None      # (cart, cart, R, spin, band)
    E: jax.Array


@dataclass(frozen=True)
class VNLGaugeKetDerivatives:
    """Canonical VNL current/contact action on a two-component ket block."""

    gamma_cart_ket: jax.Array | None
    lambda_cart_ket: jax.Array | None
    value_ket: jax.Array | None = None


ICL_STRAIGHT_GAUGE_PATH = "icl_straight_segment_v1"


# ---------------------------------------------------------------------------
# Setup builder
# ---------------------------------------------------------------------------

RY_TO_EV = 13.605693122994

def resolve_soc_mode(pseudos, wfn=None, *, nspinor,
                     caller: str = "", print_fn=None) -> bool:
    """j-RESOLVED vs j-AVERAGED projectors, READ from QE and announced.

    There is no caller/deck/CLI ``soc`` input: QE reports the choice and
    LORRAX assumes nothing QE does not report (owner rule 2026-10-01).

    1. No pseudo resolves j = ℓ±1/2 (scalar-relativistic UPFs, or ℓ=0
       only) → ``False``, quietly: both paths build the same operator.
    2. ``wfn.spinorbit`` — QE's ``<spinorbit>`` (lspinorb) from the
       ``data-file-schema.xml`` that authenticates the WFN
       (``WfnLoader.spinorbit``) or from a ``.save`` structure
       (``file_io.qe_save_reader``) → honored and announced.  It is not
       implied by nspinor=2: ``lspinorb=.false.`` with ``noncolin`` runs
       QE's average_pp.
    3. Not recorded + nspinor=1 → ``False``, forced and announced: a
       j-resolved V_NL needs 2-component spinors (= QE ``average_pp``).
    4. Not recorded + nspinor=2 → ``ValueError`` naming the missing schema.

    RAISES ``ValueError`` for spinorbit=true with nspinor=1: a j-resolved
    V_NL has no representation on one-component wavefunctions, and
    truncating it to the E^{↑↑} block is m-dependent and is NOT the
    scalar-relativistic operator.
    """
    tag = f"[{caller}] " if caller else ""
    j_pseudos = {el: p for el, p in (pseudos or {}).items()
                 if pseudo_has_j_channels(p)}

    # ── nothing resolves j: the question does not arise ──
    if not j_pseudos:
        return False

    declared = getattr(wfn, "spinorbit", None)
    source = "QE <spinorbit>"

    strengths = {el: pseudo_soc_strength_ry(p) for el, p in j_pseudos.items()}
    worst_ry = max(strengths.values(), default=0.0)
    worst_ev = worst_ry * RY_TO_EV

    if declared is None:
        if nspinor == 1:
            # FORCED, not assumed: one-component wavefunctions admit only
            # the j-averaged operator, so the undetermined case has a
            # unique representable resolution (= QE average_pp).  A
            # WARNING record: the spin-orbit the FR pseudos carry is
            # discarded.  A caller that hands its own ``print_fn`` still
            # gets the old line, with the WARNING prefix its filter keys on.
            forced = (f"V_NL j-AVERAGED (scalar-relativistic, QE "
                      f"average_pp), forced by nspinor=1.  FR pseudos "
                      f"{sorted(j_pseudos)}, discarding "
                      f"ΔD = {worst_ry:.6f} Ry = {worst_ev:.4f} eV of "
                      f"spin-orbit.")
            if print_fn is not None:
                print_fn(f"{tag}WARNING: {forced}")
            else:
                log.warning(
                    f"{tag}{forced}",
                    extra=message(
                        id="vnl_soc_discarded",
                        found=("spin-orbit", "not recorded in the WFN, nspinor=1"),
                        needs="an nspinor=2 WFN to keep the j-resolved V_NL",
                        fix="use an nspinor=2 WFN, or a scalar-relativistic "
                            "pseudopotential"))
            return False
        why = getattr(wfn, "qe_symmetry_diagnostic", "no QE schema reader")
        raise ValueError(
            f"{tag}V_NL spin-orbit mode unknown: fully relativistic pseudos "
            f"{sorted(j_pseudos)} (ΔD = {worst_ev:.4f} eV at stake) on an "
            f"nspinor=2 WFN, and no QE <spinorbit> record — a WFN.h5 does not "
            f"carry lspinorb ({why}).  want: the NSCF data-file-schema.xml "
            f"(or its .save) beside WFN.h5, in its directory or the two "
            f"above it.")

    declared = bool(declared)
    if declared:
        if nspinor == 1:
            raise ValueError(
                f"{tag}spin-orbit (from {source}) is impossible with "
                f"nspinor=1: a j-resolved V_NL has no representation on "
                f"one-component wavefunctions — truncating it to the "
                f"E^{{↑↑}} block is m-dependent and is NOT the "
                f"scalar-relativistic operator.  "
                f"got: {source}=true, nspinor=1 (FR pseudos "
                f"{sorted(j_pseudos)}, ΔD = {worst_ry:.6f} Ry at stake); "
                f"want: an nspinor=2 WFN (j-resolved), or the j-averaged "
                f"operator (QE average_pp) with nspinor=1; "
                f"fix: use an nspinor=2 WFN, or a scalar-relativistic "
                f"pseudopotential.")
        say = print_fn if print_fn is not None else log.info
        say(f"{tag}V_NL: j-RESOLVED (spin-orbit ON), from {source}.  "
            f"FR pseudos {sorted(j_pseudos)}, "
            f"ΔD = {worst_ry:.6f} Ry = {worst_ev:.4f} eV.")
        return True

    # declared False, and the pseudos DO resolve j → the averaged path
    say = print_fn if print_fn is not None else log.info
    say(f"{tag}V_NL: j-AVERAGED (scalar-relativistic, QE average_pp), "
        f"from {source}.  FR pseudos {sorted(j_pseudos)}, "
        f"discarding ΔD = {worst_ry:.6f} Ry = {worst_ev:.4f} eV of "
        f"spin-orbit.")
    return False


def gaunt_upf_gate(pseudos, wfn=None, *, soc: bool, nspinor: int,
                   caller: str = "", print_fn=None) -> dict[str, str]:
    """GATE gaunt_upf_j_averaged: a Gaunt-corrected UPF is valid only j-resolved.

    gaunt_pp adds the frozen-core Gaunt exchange to PP_DIJ as a full 2×2 ΔD
    per (ℓ, j) channel (two ONCV projectors per channel).  The j-RESOLVED
    E block (``build_E_blocks_full(soc=True)``) contracts the whole D
    sub-block of each j group and carries it.  The j-AVERAGED block (QE
    ``average_pp``, ``soc=False``) reads only diag(D) of each (ℓ, radial
    index) pair and silently drops the off-diagonal ΔD, so that use is
    refused.  When the operator is j-resolved, one line names the variant,
    so the run log records that the core Gaunt term is in V_NL.

    Parameters
    ----------
    pseudos : dict, element → parsed UPF.
    wfn : WFNReader or CrystalData, optional — ``atom_types`` restricts the
        check to species present in the cell (all species without it);
        ``spinorbit`` names how the verdict was reached in the refusal.
    soc : bool — the :func:`resolve_soc_mode` verdict.
    nspinor : int — the wavefunctions' spinor count (reported only).

    Returns
    -------
    dict
        element → gaunt_pp variant of every stamped, j-channelled UPF in the
        cell; empty when none is stamped.  A ``coreval_*`` variant also
        holds the reference valence shells (the on-site module reads it).

    Raises
    ------
    ValueError
        ``GATE gaunt_upf_j_averaged`` when ``soc`` is False and the dict is
        non-empty.
    """
    from psp.pseudos import gaunt_stamp, symbol_to_Z

    types = getattr(wfn, "atom_types", None)
    present = (None if types is None
               else {int(z) for z in np.asarray(types).ravel()})
    stamped = {}
    for el, p in sorted((pseudos or {}).items()):
        if present is not None and symbol_to_Z(el) not in present:
            continue
        # A file without ℓ>0 j channels never takes the averaging path:
        # build_E_blocks_full keeps its whole D there.
        if not pseudo_has_j_channels(p):
            continue
        variant = gaunt_stamp(p)
        if variant is not None:
            stamped[el] = variant
    if not stamped:
        return stamped
    listing = ", ".join(
        f"{el} ({os.path.basename(getattr(pseudos[el], '_source_path', '') or '?')}, "
        f"variant '{v}')" for el, v in stamped.items())
    tag = f"[{caller}] " if caller else ""
    if not soc:
        how = ("from QE <spinorbit> = false"
               if getattr(wfn, "spinorbit", None) is not None
               else "forced by nspinor=1 (no QE <spinorbit> record)")
        raise ValueError(
            f"GATE gaunt_upf_j_averaged: a Gaunt-corrected "
            f"pseudopotential would be read j-averaged ({caller or 'V_NL'})\n"
            f"  got:  V_NL j-AVERAGED ({how}, nspinor={int(nspinor)}) with "
            f"Gaunt-stamped UPF {listing}\n"
            f"  want: the j-RESOLVED V_NL (QE lspinorb = .true., nspinor=2 "
            f"WFN) for every Gaunt-stamped UPF\n"
            f"  why:  gaunt_pp stores the core Gaunt term as a full 2x2 dD per "
            f"(l, j) channel in PP_DIJ, valid only j-resolved; the j-averaged "
            f"operator (QE average_pp) reads only diag(D) of each channel and "
            f"silently drops the off-diagonal dD\n"
            f"  fix:  run with spin-orbit on (lspinorb = .true., nspinor=2), or "
            f"use the original unstamped UPF for a j-averaged run")
    text = (f"{tag}V_NL: Gaunt-corrected PP_DIJ, j-resolved (full 2x2 dD per "
            f"(l, j)): {listing}; the frozen-core Gaunt term is in V_NL.")
    if print_fn is not None:
        print_fn(text)
    else:
        log.info(text, extra=log_block("detail", label="V_NL Gaunt"))
    return stamped


def build_vnl_setup(
    wfn, sym=None, meta=None, pseudos=None,
    n_q: int | None = None,
    nspinor: int | None = None,
    q_max: float | None = None,
    compute_contact: bool = False,
    derivatives: bool = True,
    print_fn=None,
) -> VNLSetup:
    """Build k-independent VNL data: radial tables, channel metadata.

    Parameters
    ----------
    wfn : WFNReader or CrystalData (needs atom_crys, bvec, blat, cell_volume)
    sym : SymMaps, optional — used to determine q_max if not provided.
    meta : Meta, optional — used with sym for q_max scan.
    pseudos : dict — element → UPF
    n_q : int, optional — radial-table node count.  ``None`` (default)
        scales it with q_max for 4-point cubic Lagrange interpolation at
        ecut-independent spacing ``dq ≈ 5e-3 bohr⁻¹`` (floor 400 nodes),
        achieving ``<1e-11`` accuracy at ~10× smaller tables than linear
        interpolation at ``dq = 5e-4``.  Pass an explicit ``n_q`` to override.
    q_max : float, optional — if provided, skip the k-point scan for q_max.
    compute_contact : bool
        Opt in to the extra analytic ``G''`` radial table needed by the
        uniform nonlocal contact and uniform-gauge content fingerprint.
    derivatives : bool
        Build ``Gp_table`` (``H_{l+1}`` derivative Hankel).  Pass ``False``
        from callers that never compute ``dZ`` (``kin_ion``, ``kpm_dos``,
        ``run_nscf``) to skip the ``l+1`` radial pass.

    j-RESOLVED vs j-AVERAGED projectors are read from QE's
    ``<spinorbit>`` (:func:`resolve_soc_mode`); there is no ``soc`` input.
    The verdict lands in :attr:`VNLSetup.soc` and, as one human-readable
    line, :attr:`VNLSetup.soc_provenance`.
    """
    from psp.species import extract_species, build_atom_species_map
    from psp.radial_tables import build_all_tables

    if nspinor is None:
        nspinor = int(meta.nspinor) if meta is not None else int(wfn.nspinor)

    soc_resolved = resolve_soc_mode(
        pseudos, wfn, nspinor=int(nspinor),
        caller="build_vnl_setup", print_fn=print_fn)
    # The one place the verdict is known: every V_NL consumer (kin_ion,
    # dipoles, NSCF, Sternheimer, ...) builds its E blocks here.
    gaunt = gaunt_upf_gate(
        pseudos, wfn, soc=soc_resolved, nspinor=int(nspinor),
        caller="build_vnl_setup", print_fn=print_fn)

    B = float(wfn.blat) * np.asarray(wfn.bvec, dtype=float)
    cell_volume = float(wfn.cell_volume)
    prefactor = (4.0 * np.pi) / np.sqrt(cell_volume)

    # Determine q_max
    if q_max is None:
        if hasattr(wfn, "ecutwfc"):
            q_max = float(np.sqrt(float(wfn.ecutwfc)))
        else:
            from psp.dft_operators import padded_gvectors
            tab = padded_gvectors(wfn, k="full_bz")
            q_max = 0.0
            for ik in range(sym.nk_tot):
                G_pad, g_mask = tab.at(ik)
                kvec = np.asarray(tab.kvecs[ik], dtype=float)
                K_cart = (G_pad.astype(float) + kvec[None, :]) @ B
                qk = np.sqrt(np.sum(K_cart ** 2, axis=1)) * g_mask
                if qk.size:
                    q_max = max(q_max, float(np.max(qk)))
    q_max *= 1.01

    if n_q is None:
        # 4-point cubic Lagrange at dq ≈ 5e-3 bohr⁻¹ achieves <1e-11 error
        # with ~10× smaller L1/L2-resident tables than linear at dq = 5e-4.
        n_q = max(400, int(np.ceil(q_max / 5.0e-3)) + 1)

    # Filter species with natoms > 0 BEFORE running any radial Hankel transform.
    all_species = extract_species(pseudos)
    all_natoms, all_tau, _ = build_atom_species_map(wfn, all_species)
    live_indices = [isp for isp in range(len(all_species))
                    if int(all_natoms[isp]) > 0]
    species_list = [all_species[isp] for isp in live_indices]
    species_natoms = [int(all_natoms[isp]) for isp in live_indices]
    species_tau = [all_tau[isp, :int(all_natoms[isp])] for isp in live_indices]

    compute_contact = bool(compute_contact)
    need_derivs = bool(derivatives) or compute_contact
    tables = build_all_tables(
        species_list, q_max, n_q,
        projectors=True,
        include_vloc=False,
        derivatives=need_derivs,
        second_derivatives=compute_contact,
        return_device=True,
    )
    dq = float(tables["dq"])
    q_dev = tables["q_device"]
    q_pos = q_dev > 0.0
    q_safe = jnp.where(q_pos, q_dev, 1.0)

    # ── E blocks: the ONLY soc-dependent piece of the whole setup ──
    live = [sp.element for sp in species_list]
    E_by_el = {el: build_E_blocks_full(pseudos[el], soc=soc_resolved)
               for el in live}

    # Build channels and G_l/G'_l tables directly on device (no CPU q^l round-trip).
    channels: list[ChannelMeta] = []
    G_rows: list[jax.Array] = []
    Gp_rows: list[jax.Array] = []
    Gpp_rows: list[jax.Array] = []
    beta_idx = 0

    for isp, sp in enumerate(species_list):
        natoms = species_natoms[isp]
        tau = species_tau[isp]
        E_blocks = E_by_el[sp.element]

        per_l: dict[int, list[int]] = {}
        for ip in range(sp.n_proj):
            l = int(sp.proj_l[ip])
            per_l.setdefault(l, []).append(ip)

        for l, proj_ids in per_l.items():
            E_np = E_blocks.get(l)
            if E_np is None:
                continue
            nbeta = len(proj_ids)
            msize = 2 * l + 1
            R = nbeta * msize
            ql = None if l == 0 else (q_safe ** l)

            for ip in proj_ids:
                F_vals = tables["proj_tables"][isp][ip]
                H_vals = tables["deriv_tables"][isp][ip] if need_derivs else None
                Gpp_vals = (tables["second_deriv_tables"][isp][ip]
                            if compute_contact else None)
                if l == 0:
                    G_vals = F_vals
                    Gp_vals = -H_vals if need_derivs else None
                else:
                    origin_val = float(tables["reduced_origins"][isp][ip])
                    G_vals = jnp.where(q_pos, F_vals / ql, origin_val)
                    Gp_vals = (jnp.where(q_pos, -H_vals / ql, 0.0)
                               if need_derivs else None)
                G_rows.append(G_vals)
                if need_derivs:
                    Gp_rows.append(Gp_vals)
                if compute_contact:
                    Gpp_rows.append(Gpp_vals)

            channels.append(ChannelMeta(
                l=l, nbeta=nbeta, msize=msize, R=R,
                tau=tau, E=E_np, beta_table_start=beta_idx,
                natoms=natoms,
            ))
            beta_idx += nbeta

    G_table = (jnp.stack(G_rows, axis=0).astype(jnp.float64)
               if G_rows else jnp.zeros((0, n_q), dtype=jnp.float64))
    Gp_table = (
        (jnp.stack(Gp_rows, axis=0).astype(jnp.float64)
         if Gp_rows else jnp.zeros((0, n_q), dtype=jnp.float64))
        if need_derivs else None
    )
    Gpp_table = (
        (jnp.stack(Gpp_rows, axis=0).astype(jnp.float64)
         if Gpp_rows else jnp.zeros((0, n_q), dtype=jnp.float64))
        if compute_contact else None
    )
    total_R = sum(ch.R * ch.natoms for ch in channels)
    l_max = max((ch.l for ch in channels), default=0)

    # ── Pre-flatten per-row metadata for vectorized Z/dZ assembly ──
    row_beta_idx = []
    row_l = []
    row_m = []
    row_tau = []
    coupled_row_blocks = []
    row_offset = 0

    for channel_index, ch in enumerate(channels):
        for a in range(ch.natoms):
            block_start = row_offset
            for ib in range(ch.nbeta):
                for im in range(ch.msize):
                    row_beta_idx.append(ch.beta_table_start + ib)
                    row_l.append(ch.l)
                    row_m.append(im)
                    row_tau.append(ch.tau[a])
                    row_offset += 1
            coupled_row_blocks.append(
                (block_start, row_offset, channel_index))

    row_beta_idx_j = jnp.asarray(row_beta_idx, dtype=jnp.int32)
    row_l_np = np.asarray(row_l, dtype=np.int32)
    row_l_j = jnp.asarray(row_l_np, dtype=jnp.int32)
    row_m_j = jnp.asarray(row_m, dtype=jnp.int32)
    row_tau_np = (np.array(row_tau, dtype=np.float64).reshape(-1, 3)
                  if row_tau else np.zeros((0, 3), dtype=np.float64))
    row_tau_j = jnp.asarray(row_tau_np, dtype=jnp.float64)

    fft_grid = getattr(wfn, "fft_grid", None)
    if fft_grid is None and meta is not None:
        fft_grid = getattr(meta, "fft_grid", None)
    (atom_tau_j, atom_tau_cart_j, row_atom_idx_j,
     eigts_x, eigts_y, eigts_z, eigts_half, Binv_dev) = _build_unique_atom_and_eigts(
        row_tau_np, B, q_max, fft_grid=fft_grid)
    row_cil_j = jnp.asarray(
        float(prefactor) * (1j) ** row_l_np.astype(np.int64),
        dtype=jnp.complex128)

    # E_super is NOT built eagerly (O(N_atom^2) memory bomb at 1k atoms).
    # E_compact is mandatory everywhere; build_dense_E_super(setup) exists on demand.
    uniform_gauge_fingerprint = ""
    setup = VNLSetup(
        channels=channels,
        dq=dq, n_q=n_q, q_max=q_max,
        G_table=G_table, Gp_table=Gp_table,
        prefactor=prefactor,
        B=B, cell_volume=cell_volume,
        total_R=total_R, nspinor=nspinor,
        E_super=None, l_max=l_max,
        soc=bool(soc_resolved),
        row_beta_idx=row_beta_idx_j,
        row_l=row_l_j, row_m=row_m_j, row_tau=row_tau_j,
        coupled_row_blocks=tuple(coupled_row_blocks),
        Gpp_table=Gpp_table,
        uniform_gauge_fingerprint=uniform_gauge_fingerprint,
        B_dev=jnp.asarray(B, dtype=jnp.float64),
        Binv_dev=Binv_dev,
        dq_dev=jnp.asarray(dq, dtype=jnp.float64),
        prefactor_dev=jnp.asarray(prefactor, dtype=jnp.float64),
        row_cil=row_cil_j,
        atom_tau=atom_tau_j,
        atom_tau_cart=atom_tau_cart_j,
        row_atom_idx=row_atom_idx_j,
        eigts_x=eigts_x, eigts_y=eigts_y, eigts_z=eigts_z,
        eigts_half=eigts_half,
    )
    setup.E_compact = compact_vnl_coupling(setup)

    # ── say HOW the mode was decided (one line, report-block ready) ──
    if not any(pseudo_has_j_channels(pseudos[el]) for el in live):
        provenance = ("spin-scalar (scalar-relativistic pseudopotentials — "
                      "no j channels to resolve)")
    elif getattr(wfn, "spinorbit", None) is not None:
        provenance = (f"j-{'RESOLVED' if setup.soc else 'AVERAGED'}, "
                      f"from QE <spinorbit>")
    else:
        provenance = "j-AVERAGED, forced by nspinor=1 (QE average_pp)"
    if gaunt:
        provenance += "; Gaunt-corrected PP_DIJ: " + ", ".join(
            f"{el} '{v}'" for el, v in gaunt.items())
    setup.soc_provenance = provenance
    if compute_contact:
        # Authenticate exact radial/projector/E_compact values (no dense E_super!).
        import hashlib
        from common.parallel_transport import fingerprint_update_value

        digest = hashlib.sha256()
        digest.update(b"lorrax.vnl_uniform_gauge/v2\0")

        G_table_np = np.asarray(G_table, dtype=np.float64)
        Gp_table_np = np.asarray(Gp_table, dtype=np.float64)
        Gpp_table_np = np.asarray(Gpp_table, dtype=np.float64)
        for label, value in (
            ("B_cart", B),
            ("cell_volume", np.float64(cell_volume)),
            ("grid", np.asarray((dq, n_q, q_max), dtype=np.float64)),
            ("prefactor", np.float64(prefactor)),
            ("nspinor_soc", np.asarray(
                (int(nspinor), int(bool(setup.soc))), dtype=np.int64)),
            ("G", G_table_np),
            ("Gp", Gp_table_np),
            ("Gpp", Gpp_table_np),
            ("row_beta", np.asarray(row_beta_idx, dtype=np.int32)),
            ("row_l", row_l_np),
            ("row_m", np.asarray(row_m, dtype=np.int32)),
            ("row_tau", row_tau_np),
            ("coupled_blocks", np.asarray(coupled_row_blocks, dtype=np.int64)),
            ("E_compact_spans", np.asarray(setup.E_compact.spans, dtype=np.int64)),
        ):
            fingerprint_update_value(digest, label, value)
        for ig, grp in enumerate(setup.E_compact.groups):
            fingerprint_update_value(digest, f"E_compact_group_{ig}", np.asarray(grp))
        setup.uniform_gauge_fingerprint = (
            "sha256:" + digest.hexdigest())

    return setup


# ---------------------------------------------------------------------------
# Table-lookup radial evaluation (4-point cubic Lagrange)
# ---------------------------------------------------------------------------

def _cubic_stencil(q, dq, n_q: int):
    """Centered 4-point cubic Lagrange stencil indices & weights on uniform grid.

    Returns ``(i0, w0, w1, w2, w3)`` with each weight of shape ``(nG,)``.
    For degenerate tables with ``n_q < 4``, returns ``None`` so callers fall
    back to linear interpolation.
    """
    if n_q < 4:
        return None
    x = q / dq
    i0 = jnp.clip(jnp.floor(x).astype(jnp.int32) - 1, 0, n_q - 4)
    u = jnp.clip(x - i0.astype(q.dtype), 0.0, 3.0)
    um1 = 1.0 - u
    um2 = 2.0 - u
    um3 = 3.0 - u
    w0 = (um1 * um2 * um3) / 6.0
    w1 = (u * um2 * um3) / 2.0
    w2 = (-u * um1 * um3) / 2.0
    w3 = (u * um1 * um2) / 6.0
    return i0, w0, w1, w2, w3


def _apply_cubic_weights(table, stencil):
    i0, w0, w1, w2, w3 = stencil
    return (
        w0[None, :] * table[:, i0]
        + w1[None, :] * table[:, i0 + 1]
        + w2[None, :] * table[:, i0 + 2]
        + w3[None, :] * table[:, i0 + 3]
    )


@jax.jit
def _table_interp(q, dq, table):
    """4-point cubic Lagrange interpolation on uniform q-grid (linear if n_q < 4).

    q     : (nG,) query points
    dq    : scalar grid spacing
    table : (nbeta, n_q) values

    Returns (nbeta, nG).
    """
    n_q = int(table.shape[1])
    stencil = _cubic_stencil(q, dq, n_q)
    if stencil is not None:
        return _apply_cubic_weights(table, stencil)
    idx = jnp.clip(jnp.floor(q / dq).astype(jnp.int32), 0, max(n_q - 2, 0))
    t = jnp.clip((q - idx * dq) / dq, 0.0, 1.0)
    return (1.0 - t)[None, :] * table[:, idx] + t[None, :] * table[:, jnp.minimum(idx + 1, n_q - 1)]


def _table_interp_pair(q, dq, table_a, table_b):
    """Evaluate two radial tables at ``q`` sharing ONE cubic index/weight calculation."""
    n_q = int(table_a.shape[1])
    stencil = _cubic_stencil(q, dq, n_q)
    if stencil is not None:
        return _apply_cubic_weights(table_a, stencil), _apply_cubic_weights(table_b, stencil)
    idx = jnp.clip(jnp.floor(q / dq).astype(jnp.int32), 0, max(n_q - 2, 0))
    idx1 = jnp.minimum(idx + 1, n_q - 1)
    t = jnp.clip((q - idx * dq) / dq, 0.0, 1.0)
    om = 1.0 - t
    a = om[None, :] * table_a[:, idx] + t[None, :] * table_a[:, idx1]
    b = om[None, :] * table_b[:, idx] + t[None, :] * table_b[:, idx1]
    return a, b


@jax.custom_jvp
def _interp_with_deriv(q, dq, table, deriv_table):
    """4-point cubic interp of ``table`` at ``q`` with physical ``deriv_table`` JVP."""
    return _table_interp(q, dq, table)


@_interp_with_deriv.defjvp
def _interp_with_deriv_jvp(primals, tangents):
    q, dq, table, deriv_table = primals
    q_dot, _, _, _ = tangents
    val, slope = _table_interp_pair(q, dq, table, deriv_table)
    return val, slope * q_dot


@jax.custom_jvp
def _interp_with_two_derivs(q, dq, table, deriv_table, second_deriv_table):
    """Table interpolation carrying two physical derivative levels."""
    return _table_interp(q, dq, table)


@_interp_with_two_derivs.defjvp
def _interp_with_two_derivs_jvp(primals, tangents):
    q, dq, table, deriv_table, second_deriv_table = primals
    q_dot, _, _, _, _ = tangents
    value = _table_interp(q, dq, table)
    slope = _interp_with_deriv(
        q, dq, deriv_table, second_deriv_table)
    return value, slope * q_dot


def _reduced_radial_values_on_cart(K_cart, dq, table, deriv_table=None):
    """Exact-origin reduced radial values shared by H and gauge vertices."""
    q2 = jnp.sum(K_cart * K_cart, axis=1)
    q_safe = jnp.sqrt(jnp.where(q2 > 0.0, q2, 1.0))
    q = jnp.where(q2 > 0.0, q_safe, 0.0)
    if deriv_table is not None:
        return _interp_with_deriv(q, dq, table, deriv_table)
    return _table_interp(q, dq, table)


# ---------------------------------------------------------------------------
# Separable 1D eigts1/2/3 unique-atom structure factors
# ---------------------------------------------------------------------------

def _atom_phase_factors(
    kvec, Gk_int, K_crys,
    atom_tau, eigts_x, eigts_y, eigts_z,
    *, eigts_half: tuple[int, int, int],
):
    """Compute ``exp(-2πi (k+G)·τ_a)`` ONCE per unique atom ``(N_at, nG)``.

    Uses 3 separable 1D table lookups + 2 complex multiplies (zero ``exp`` over
    ``nG``) whenever every integer Miller index falls inside ``[-M_d, M_d]``,
    with an exact ``lax.cond`` fallback to direct ``exp`` on ``(N_at, nG)`` for
    any out-of-range ``G``.  The tiny ``(N_at,)`` ``k``-phase factor keeps
    exact forward-mode autodiff wrt ``kvec`` (required by Sternheimer JVPs).
    """
    mx, my, mz = eigts_half
    if int(atom_tau.shape[0]) == 0:
        return jnp.zeros((0, Gk_int.shape[0]), dtype=jnp.complex128)
    gx = Gk_int[:, 0]
    gy = Gk_int[:, 1]
    gz = Gk_int[:, 2]
    in_bounds = (
        jnp.all((gx >= -mx) & (gx <= mx))
        & jnp.all((gy >= -my) & (gy <= my))
        & jnp.all((gz >= -mz) & (gz <= mz))
    )

    def _from_eigts(op):
        kv, _ = op
        ix = jnp.clip(gx + mx, 0, 2 * mx)
        iy = jnp.clip(gy + my, 0, 2 * my)
        iz = jnp.clip(gz + mz, 0, 2 * mz)
        k_phase = jnp.exp(-2j * jnp.pi * (atom_tau @ kv))  # (N_at,)
        return (k_phase[:, None] * eigts_x[:, ix]) * (eigts_y[:, iy] * eigts_z[:, iz])

    def _direct(op):
        _, kc = op
        return jnp.exp(-2j * jnp.pi * (kc @ atom_tau.T)).T

    return jax.lax.cond(in_bounds, _from_eigts, _direct, operand=(kvec, K_crys))


# ---------------------------------------------------------------------------
# Per-k projector construction
# ---------------------------------------------------------------------------

def build_vnl_kdata(
    k_idx: int,
    setup: VNLSetup,
    wfn, sym, meta,
    *,
    compute_dZ: bool = False,
    include_phase_deriv: bool = False,
    gvectors=None,
) -> VNLKData:
    """Build dense Z [and dZ] for one k-point (SymMaps path)."""
    from psp.dft_operators import padded_gvectors

    tab = padded_gvectors(wfn, k="full_bz") if gvectors is None else gvectors
    G_pad, g_mask = tab.at(k_idx)
    kvec = np.asarray(tab.kvecs[int(k_idx)], dtype=float)
    kdata = _build_vnl_kdata_core(
        kvec, np.asarray(G_pad, dtype=int), setup,
        compute_dZ=compute_dZ, include_phase_deriv=include_phase_deriv)
    mask_j = jnp.asarray(g_mask, dtype=kdata.Z.real.dtype)
    if kdata.Z_dZ is not None:
        z_dz = kdata.Z_dZ * mask_j[None, None, :]
        return VNLKData(
            Z=z_dz[0],
            E_super=kdata.E_super,
            nG=kdata.nG,
            total_R=kdata.total_R,
            dZ=z_dz[1:],
            g_mask=g_mask,
            E_compact=kdata.E_compact,
            Z_dZ=z_dz,
        )
    return VNLKData(
        Z=kdata.Z * mask_j[None, :],
        E_super=kdata.E_super,
        nG=kdata.nG,
        total_R=kdata.total_R,
        dZ=None if kdata.dZ is None else kdata.dZ * mask_j[None, None, :],
        g_mask=g_mask,
        E_compact=kdata.E_compact,
        Z_dZ=None,
    )


def build_vnl_kdata_from_kvec(
    kvec: np.ndarray,
    Gk_int: np.ndarray,
    setup: VNLSetup,
    crystal=None,
    meta=None,
    *,
    compute_dZ: bool = False,
    include_phase_deriv: bool = False,
) -> VNLKData:
    """Build dense Z [and dZ] from explicit k-vector + G-list (no SymMaps)."""
    return _build_vnl_kdata_core(
        jnp.asarray(kvec, dtype=jnp.float64),
        jnp.asarray(Gk_int, dtype=jnp.int32),
        setup,
        compute_dZ=compute_dZ,
        include_phase_deriv=include_phase_deriv,
    )


def build_vnl_kdata_traced(
    kvec, Gk_int, setup: VNLSetup, *,
    compute_dZ: bool = False,
    include_phase_deriv: bool = False,
) -> VNLKData:
    """:func:`build_vnl_kdata_from_kvec` for a TRACED or device ``kvec``/``Gk_int``."""
    return _build_vnl_kdata_core(
        kvec, Gk_int, setup,
        compute_dZ=compute_dZ,
        include_phase_deriv=include_phase_deriv,
    )


@functools.partial(
    jax.jit,
    static_argnames=('l_max', 'eigts_half', 'include_phase_deriv'),
)
def _assemble_Z_dZ_jit(
    kvec, Gk_int,
    B, dq, G_table, Gp_table,
    row_beta_idx, row_l, row_m, row_atom_idx, row_cil,
    atom_tau, atom_tau_cart, eigts_x, eigts_y, eigts_z,
    *, l_max: int, eigts_half: tuple[int, int, int],
    include_phase_deriv: bool = False,
):
    """Vectorized JIT builder of stacked ``[Z, dZ]`` of shape ``(4, total_R, nG)``.

    Zero per-channel Python loops, zero ``jax.jvp`` calls, zero ``exp`` over
    ``nG`` (1D ``eigts1/2/3`` tables), exact origin ``q = 0``, shared cubic
    radial weights for ``G``/``Gp``, and omits the identically-canceling
    ``dZ_phase = -2πi τ_α Z`` term for atom-diagonal ``V_NL`` velocity paths
    unless ``include_phase_deriv=True`` (cross-atom overlaps such as Löwdin
    Hubbard ``hubbard_ops.py``).
    """
    K_crys = Gk_int.astype(jnp.float64) + kvec[None, :]
    K_cart = K_crys @ B
    q2 = jnp.sum(K_cart * K_cart, axis=1)
    nonzero = q2 > 0.0
    q_safe = jnp.sqrt(jnp.where(nonzero, q2, 1.0))
    q = jnp.where(nonzero, q_safe, 0.0)
    K_over_q = jnp.where(nonzero[:, None], K_cart / q_safe[:, None], 0.0)  # (nG, 3)

    # Shared 4-point cubic interpolation for BOTH G and Gp in one stencil pass.
    G_all, Gp_all = _table_interp_pair(q, dq, G_table, Gp_table)

    # Analytic degree <= 3 solid harmonics and exact Cartesian gradients.
    S_all, dS_all = _all_solid_harmonics_and_grad(K_cart, l_max=l_max)

    # Unique-atom 1D separable phase factors (N_at, nG).
    phase_atom = _atom_phase_factors(
        kvec, Gk_int, K_crys, atom_tau, eigts_x, eigts_y, eigts_z,
        eigts_half=eigts_half)

    G_r = G_all[row_beta_idx]                 # (total_R, nG)
    Gp_r = Gp_all[row_beta_idx]               # (total_R, nG)
    S_r = S_all[row_l, row_m]                 # (total_R, nG)
    dS_r = dS_all[:, row_l, row_m]            # (3, total_R, nG)
    pref_phase_r = row_cil[:, None] * phase_atom[row_atom_idx]  # (total_R, nG)

    Z = pref_phase_r * (G_r * S_r)            # (total_R, nG)
    GpS_r = Gp_r * S_r                        # (total_R, nG)
    dZ = pref_phase_r[None, :, :] * (
        GpS_r[None, :, :] * K_over_q.T[:, None, :]
        + G_r[None, :, :] * dS_r
    )                                         # (3, total_R, nG)
    if include_phase_deriv:
        tau_cart_r = atom_tau_cart[row_atom_idx]  # (total_R, 3)
        dZ = dZ + (-2j * jnp.pi) * tau_cart_r.T[:, :, None] * Z[None, :, :]

    return jnp.concatenate([Z[None, :, :], dZ], axis=0)   # (4, total_R, nG)


@functools.partial(jax.jit, static_argnames=('l_max', 'eigts_half'))
def _assemble_Z_jit(
    kvec, Gk_int,
    B, dq, G_table, Gp_table,
    row_beta_idx, row_l, row_m, row_atom_idx, row_cil,
    atom_tau, eigts_x, eigts_y, eigts_z,
    *, l_max: int, eigts_half: tuple[int, int, int],
):
    """Vectorized JIT builder of ``Z`` ``(total_R, nG)`` with 1D ``eigts1/2/3``."""
    K_crys = Gk_int.astype(jnp.float64) + kvec[None, :]
    K_cart = K_crys @ B
    G_all = _reduced_radial_values_on_cart(
        K_cart, dq, G_table, deriv_table=Gp_table)        # (total_nbeta, nG)
    S_all = _all_solid_harmonics(K_cart, l_max=l_max)
    phase_atom = _atom_phase_factors(
        kvec, Gk_int, K_crys, atom_tau, eigts_x, eigts_y, eigts_z,
        eigts_half=eigts_half)
    G_r = G_all[row_beta_idx]
    S_r = S_all[row_l, row_m]
    return (row_cil[:, None] * phase_atom[row_atom_idx]) * (G_r * S_r)


def _build_vnl_kdata_core(
    kvec,
    Gk_int,
    setup: VNLSetup,
    *,
    compute_dZ: bool = False,
    include_phase_deriv: bool = False,
) -> VNLKData:
    """Build dense VNL projectors Z [and dZ] — vectorized, on-device constants."""
    nG = int(Gk_int.shape[0])
    kvec_j = jnp.asarray(kvec, dtype=jnp.float64)
    Gk_j = jnp.asarray(Gk_int, dtype=jnp.int32)

    if not compute_dZ:
        Z = _assemble_Z_jit(
            kvec_j, Gk_j,
            setup.B_dev, setup.dq_dev, setup.G_table, setup.Gp_table,
            setup.row_beta_idx, setup.row_l, setup.row_m,
            setup.row_atom_idx, setup.row_cil,
            setup.atom_tau, setup.eigts_x, setup.eigts_y, setup.eigts_z,
            l_max=int(setup.l_max),
            eigts_half=setup.eigts_half,
        )
        return VNLKData(Z=Z, E_super=setup.E_super, nG=nG,
                        total_R=setup.total_R, dZ=None,
                        E_compact=setup.E_compact, Z_dZ=None)

    if setup.Gp_table is None:
        raise ValueError(
            "VNLSetup was built with derivatives=False (Gp_table is None); "
            "rebuild with derivatives=True to compute dZ")

    if not setup.channels or int(setup.total_R) == 0:
        Z = jnp.zeros((0, nG), dtype=jnp.complex128)
        Z_dZ = jnp.zeros((4, 0, nG), dtype=jnp.complex128)
        return VNLKData(Z=Z, E_super=setup.E_super, nG=nG,
                        total_R=setup.total_R,
                        dZ=Z_dZ[1:],
                        E_compact=setup.E_compact,
                        Z_dZ=Z_dZ)

    Z_dZ = _assemble_Z_dZ_jit(
        kvec_j, Gk_j,
        setup.B_dev, setup.dq_dev, setup.G_table, setup.Gp_table,
        setup.row_beta_idx, setup.row_l, setup.row_m,
        setup.row_atom_idx, setup.row_cil,
        setup.atom_tau, setup.atom_tau_cart,
        setup.eigts_x, setup.eigts_y, setup.eigts_z,
        l_max=int(setup.l_max),
        eigts_half=setup.eigts_half,
        include_phase_deriv=bool(include_phase_deriv),
    )

    return VNLKData(
        Z=Z_dZ[0], E_super=setup.E_super, nG=nG,
        total_R=setup.total_R, dZ=Z_dZ[1:],
        E_compact=setup.E_compact,
        Z_dZ=Z_dZ,
    )


# ---------------------------------------------------------------------------
# Uniform-gauge derivatives — canonical rows, bounded private coefficients
# ---------------------------------------------------------------------------

@jax.custom_jvp
def _interp_reduced_on_cart(
    K_cart, dq, table, dtable, d2table,
):
    """Exact-origin reduced radial table with physical Cartesian JVPs."""
    return _reduced_radial_values_on_cart(K_cart, dq, table)


@_interp_reduced_on_cart.defjvp
def _interp_reduced_on_cart_jvp(primals, tangents):
    K_cart, dq, table, dtable, d2table = primals
    dK_cart, _, _, _, _ = tangents
    q2 = jnp.sum(K_cart * K_cart, axis=1)
    q_safe = jnp.sqrt(jnp.where(q2 > 0.0, q2, 1.0))
    q = jnp.where(q2 > 0.0, q_safe, 0.0)
    value = _reduced_radial_values_on_cart(K_cart, dq, table)
    # The current/contact traces consume G'' only as a primal; its JVP slot
    # is zero because no third Cartesian derivative is ever requested.
    zero_d3 = jnp.zeros_like(d2table)
    radial_prime = _interp_with_two_derivs(
        q, dq, dtable, d2table, zero_d3)
    radial_second = _interp_with_deriv(q, dq, d2table, zero_d3)
    radial_prime_over_q = jnp.where(
        q2[None, :] > 0.0,
        radial_prime / q_safe[None, :],
        radial_second)
    tangent = radial_prime_over_q * jnp.sum(
        K_cart * dK_cart, axis=1)[None, :]
    return value, tangent


def _assemble_projector_rows(
    K_crys, K_cart, G_all, prefactor,
    row_beta_idx, row_l, row_m, row_tau, *, l_max,
):
    """The single flattened production projector-row spelling."""
    S_all = _all_solid_harmonics(K_cart, l_max=l_max)
    G_r = G_all[row_beta_idx]
    S_r = S_all[row_l, row_m]
    phase_r = jnp.exp(-2j * jnp.pi * (K_crys @ row_tau.T)).T
    c_il_r = prefactor * (1j) ** row_l
    return c_il_r[:, None] * G_r * S_r * phase_r


def _assemble_uniform_projector_rows(
    k_crys, G_int, setup: VNLSetup,
    row_beta_idx, row_l, row_m, row_tau,
):
    """Gauge-differentiable view of the canonical flattened row owner."""
    K_crys = G_int.astype(jnp.float64) + k_crys[None, :]
    K_cart = K_crys @ setup.B_dev
    G_all = _interp_reduced_on_cart(
        K_cart, setup.dq_dev, setup.G_table, setup.Gp_table,
        setup.Gpp_table)
    return _assemble_projector_rows(
        K_crys, K_cart, G_all, setup.prefactor_dev,
        row_beta_idx, row_l, row_m, row_tau, l_max=int(setup.l_max))


def _atom_independent_gs_derivatives(
    G_chunk, k_crys, setup: VNLSetup, *, derivative_order: int,
):
    """Precompute atom-independent radial & solid-harmonic derivatives for one G chunk.

    Hoisted out of ``row_pass`` in :func:`_apply_vnl_derivatives_between_g_carriers`
    so ``G_all`` and ``S_all`` (and their 1st/2nd Cartesian derivatives) are
    evaluated ONCE per G chunk instead of once per ``(atom_block, G_chunk)``.
    """
    l_max = int(setup.l_max)
    order = int(derivative_order)
    K_crys = G_chunk.astype(jnp.float64) + k_crys[None, :]
    K_cart = K_crys @ setup.B_dev
    q2 = jnp.sum(K_cart * K_cart, axis=1)
    nonzero = q2 > 0.0
    q_safe = jnp.sqrt(jnp.where(nonzero, q2, 1.0))
    q = jnp.where(nonzero, q_safe, 0.0)

    if order == 0:
        G0 = _table_interp(q, setup.dq_dev, setup.G_table)
        S0 = _all_solid_harmonics(K_cart, l_max=l_max)
        return (K_crys, G0, S0)

    if order == 1:
        K_over_q = jnp.where(nonzero[:, None], K_cart / q_safe[:, None], 0.0)
        G0, Gp0 = _table_interp_pair(q, setup.dq_dev, setup.G_table, setup.Gp_table)
        dG = Gp0[None, :, :] * K_over_q.T[:, None, :]   # (3, nbeta, g)
        S0, dS = _all_solid_harmonics_and_grad(K_cart, l_max=l_max)
        return (K_crys, G0, dG, S0, dS)

    # order == 2: exact analytic radial Hessian + polynomial solid-harmonic Hessian.
    G0, Gp0 = _table_interp_pair(q, setup.dq_dev, setup.G_table, setup.Gp_table)
    Gpp0 = _table_interp(q, setup.dq_dev, setup.Gpp_table)
    gp_over_q = jnp.where(nonzero[None, :], Gp0 / q_safe[None, :], Gpp0)
    dG = gp_over_q[None, :, :] * K_cart.T[:, None, :]   # (3, nbeta, g)
    q2_safe = jnp.where(nonzero, q2, 1.0)
    rad_coeff = jnp.where(nonzero[None, :], (Gpp0 - gp_over_q) / q2_safe[None, :], 0.0)
    eye3 = jnp.eye(3, dtype=K_cart.dtype)
    KK = K_cart.T[:, None, :] * K_cart.T[None, :, :]    # (3, 3, g)
    d2G = (
        gp_over_q[None, None, :, :] * eye3[:, :, None, None]
        + rad_coeff[None, None, :, :] * KK[:, :, None, :]
    )                                                    # (3, 3, nbeta, g)

    S0, dS = _all_solid_harmonics_and_grad(K_cart, l_max=l_max)
    zero3 = jnp.zeros((3,), dtype=jnp.float64)
    # Only 3D shift jacfwd over polynomial dS, hoisted ONCE per G chunk.
    d2S = jnp.moveaxis(
        jax.jacfwd(
            lambda shift: _all_solid_harmonics_and_grad(
                K_cart + shift[None, :], l_max=l_max)[1]
        )(zero3),
        -1, 1,
    )                                                    # (3, 3, l_max+1, 2*l_max+1, g)
    return (K_crys, G0, dG, d2G, S0, dS, d2S)


def _assemble_row_derivatives_from_precomputed(
    gs_chunk, mask_part, row_beta, row_l, row_m, row_tau, row_tau_cart,
    row_cil, row_mask, *, derivative_order: int,
):
    """Combine precomputed ``(G, S)`` derivatives with one row block's atomic phases."""
    order = int(derivative_order)
    K_crys = gs_chunk[0]
    phase = jnp.exp(-2j * jnp.pi * (K_crys @ row_tau.T)).T  # (row_width, g)
    mask = (
        row_mask[:, None].astype(phase.real.dtype)
        * mask_part[None, :].astype(phase.real.dtype))
    pref_phase = row_cil[:, None] * phase * mask             # (row_width, g)

    if order == 0:
        _, G0, S0 = gs_chunk
        Z = pref_phase * (G0[row_beta] * S0[row_l, row_m])
        return (Z,)

    phi = (-2j * jnp.pi) * row_tau_cart.T[:, :, None]        # (3, row_width, 1)

    if order == 1:
        _, G0, dG, S0, dS = gs_chunk
        Gr = G0[row_beta]
        dGr = dG[:, row_beta]
        Sr = S0[row_l, row_m]
        dSr = dS[:, row_l, row_m]
        F = Gr * Sr
        dF = dGr * Sr[None, :, :] + Gr[None, :, :] * dSr
        Z = pref_phase * F
        dZ = pref_phase[None, :, :] * (dF + phi * F[None, :, :])
        return (Z, dZ)

    _, G0, dG, d2G, S0, dS, d2S = gs_chunk
    Gr = G0[row_beta]
    dGr = dG[:, row_beta]
    d2Gr = d2G[:, :, row_beta]
    Sr = S0[row_l, row_m]
    dSr = dS[:, row_l, row_m]
    d2Sr = d2S[:, :, row_l, row_m]
    F = Gr * Sr
    dF = dGr * Sr[None, :, :] + Gr[None, :, :] * dSr
    d2F = (
        d2Gr * Sr[None, None, :, :]
        + dGr[:, None, :, :] * dSr[None, :, :, :]
        + dGr[None, :, :, :] * dSr[:, None, :, :]
        + Gr[None, None, :, :] * d2Sr
    )
    Z = pref_phase * F
    dZ = pref_phase[None, :, :] * (dF + phi * F[None, :, :])
    d2Z = pref_phase[None, None, :, :] * (
        d2F
        + phi[:, None, :, :] * dF[None, :, :, :]
        + phi[None, :, :, :] * dF[:, None, :, :]
        + (phi[:, None, :, :] * phi[None, :, :, :]) * F[None, None, :, :]
    )
    return (Z, dZ, d2Z)


def _projector_derivatives_cartesian_rows(
    k_crys, G_chunk, setup: VNLSetup,
    row_beta_idx, row_l, row_m, row_tau, g_mask, row_mask,
    *, derivative_order: int = 2,
):
    """Z and Cartesian derivatives through requested order zero to two."""
    order = int(derivative_order)
    if order not in (0, 1, 2):
        raise ValueError("derivative_order must be 0, 1, or 2")
    gs = _atom_independent_gs_derivatives(
        G_chunk, k_crys, setup, derivative_order=order)
    row_tau_cart = row_tau @ setup.Binv_dev.T
    row_cil = setup.prefactor_dev * (1j) ** row_l
    return _assemble_row_derivatives_from_precomputed(
        gs, g_mask, row_beta_idx, row_l, row_m, row_tau, row_tau_cart,
        row_cil, row_mask, derivative_order=order)


def _contract_projector_coefficients(
    psi_G, Z, dZ, d2Z, E,
):
    """Contract one G tile into the private low-rank coefficient carrier.

    Fuses ``[Z, dZ]`` into ONE contiguous ZGEMM when ``dZ`` is provided and
    ``d2Z`` is None, reading ``psi_G`` once from HBM with zero ``psi_G``
    transpose.
    """
    nb, ns, nG = int(psi_G.shape[0]), int(psi_G.shape[1]), int(psi_G.shape[2])
    R = int(Z.shape[0])
    psi_2d = psi_G.reshape(nb * ns, nG)

    if dZ is not None and d2Z is None:
        Z_dZ = jnp.concatenate([Z[None, :, :], dZ], axis=0)   # (4, R, nG)
        all_rnb = jax.lax.dot_general(
            jnp.conj(Z_dZ.reshape(4 * R, nG)), psi_2d,
            (((1,), (1,)), ((), ())),
        ).reshape(4, R, nb, ns)
        all_rsn = (all_rnb.reshape(4, R, ns, nb) if ns == 1
                   else jnp.swapaxes(all_rnb, -2, -1))
        return _VNLProjectorCoefficientBlock(
            c=all_rsn[0], dc_cart=all_rsn[1:], d2c_cart=None, E=E)

    c_rnb = jax.lax.dot_general(
        jnp.conj(Z), psi_2d, (((1,), (1,)), ((), ())),
    ).reshape(R, nb, ns)
    c = c_rnb.reshape(R, ns, nb) if ns == 1 else jnp.swapaxes(c_rnb, -2, -1)

    dc = None
    if dZ is not None:
        dc_rnb = jax.lax.dot_general(
            jnp.conj(dZ.reshape(3 * R, nG)), psi_2d, (((1,), (1,)), ((), ())),
        ).reshape(3, R, nb, ns)
        dc = dc_rnb.reshape(3, R, ns, nb) if ns == 1 else jnp.swapaxes(dc_rnb, -2, -1)

    d2c = None
    if d2Z is not None:
        d2c_rnb = jax.lax.dot_general(
            jnp.conj(d2Z.reshape(9 * R, nG)), psi_2d, (((1,), (1,)), ((), ())),
        ).reshape(3, 3, R, nb, ns)
        d2c = (d2c_rnb.reshape(3, 3, R, ns, nb) if ns == 1
               else jnp.swapaxes(d2c_rnb, -2, -1))

    return _VNLProjectorCoefficientBlock(c=c, dc_cart=dc, d2c_cart=d2c, E=E)


def _coupled_projector_coefficients(block):
    """Apply the canonical PP/SOC E block once to c/dc/d2c (dense or compact)."""
    E = block.E
    Ec = apply_projector_coupling(block.c, E)
    Edc = (None if block.dc_cart is None
           else apply_projector_coupling(block.dc_cart, E))
    Ed2c = (None if block.d2c_cart is None
            else apply_projector_coupling(block.d2c_cart, E))
    return Ec, Edc, Ed2c


def _apply_vnl_current_from_coupled(Ec, Edc, Z, dZ):
    """Re-expand one VNL current action from canonical coupled coefficients."""
    return (
        jnp.einsum("aRG,Rsn->ansG", dZ, Ec, optimize=True)
        + jnp.einsum("RG,aRsn->ansG", Z, Edc, optimize=True))


def _apply_vnl_contact_from_coupled(Ec, Edc, Ed2c, Z, dZ, d2Z):
    """Re-expand VNL current + contact from already-coupled ``Ec, Edc, Ed2c``."""
    gamma = _apply_vnl_current_from_coupled(Ec, Edc, Z, dZ)
    contact = (
        jnp.einsum("abRG,Rsn->abnsG", d2Z, Ec, optimize=True)
        + jnp.einsum("aRG,bRsn->abnsG", dZ, Edc, optimize=True)
        + jnp.einsum("bRG,aRsn->abnsG", dZ, Edc, optimize=True)
        + jnp.einsum("RG,abRsn->abnsG", Z, Ed2c, optimize=True))
    return VNLGaugeKetDerivatives(
        gamma_cart_ket=gamma, lambda_cart_ket=contact)


def _apply_vnl_gauge_from_coefficients(block, Z, dZ, d2Z):
    """Re-expand current/contact only where a G-space action is requested."""
    Ec, Edc, Ed2c = _coupled_projector_coefficients(block)
    if Ed2c is None:
        raise ValueError("uniform contact requires second projector coefficients")
    return _apply_vnl_contact_from_coupled(Ec, Edc, Ed2c, Z, dZ, d2Z)


def _coupled_projector_row_blocks(setup: VNLSetup, max_rows: int):
    """Validate and return each canonical coupled block exactly once."""
    if int(max_rows) <= 0:
        raise ValueError("projector_row_chunk must be positive")
    blocks = tuple(setup.coupled_row_blocks)
    if int(setup.total_R) and not blocks:
        raise ValueError(
            "GATE EM-VERTEX-VNL-ROW-PROVENANCE: coupled_row_blocks got: "
            f"empty for total_R={int(setup.total_R)}; want: canonical "
            "coupled row provenance; why: projector rows must stay aligned "
            "with their PP/SOC coupling blocks.")
    expected = 0
    normalized = []
    for raw_block in blocks:
        if len(raw_block) != 3:
            raise ValueError(
                "GATE EM-VERTEX-VNL-ROW-PROVENANCE: coupled_row_block got: "
                f"{raw_block!r}; want: (start, stop, channel_index); why: "
                "each projector row block must name its exact coupling "
                "channel.")
        block_start, block_stop, channel_index = raw_block
        start, stop = int(block_start), int(block_stop)
        ich = int(channel_index)
        if start != expected or stop <= start:
            raise ValueError(
                "GATE EM-VERTEX-VNL-ROW-COVERAGE: coupled_row_interval got: "
                f"({start}, {stop}); want: next interval starting at "
                f"{expected} with stop > start; why: blocks must cover "
                "[0, total_R) once without gaps or overlap.")
        if ich < 0 or ich >= len(setup.channels):
            raise ValueError(
                "GATE EM-VERTEX-VNL-E-PROVENANCE: channel_index got: "
                f"{ich}; want: in [0, {len(setup.channels)}); why: each "
                "projector row block must use its authenticated ChannelMeta.E.")
        expected_width = int(setup.channels[ich].R)
        if stop - start != expected_width:
            raise ValueError(
                "GATE EM-VERTEX-VNL-E-PROVENANCE: coupled_row_width got: "
                f"{stop - start} for channel={ich}; want: "
                f"ChannelMeta.R={expected_width}; why: the coupling matrix "
                "must address exactly that channel's projector rows.")
        if stop - start > int(max_rows):
            raise ValueError(
                "GATE EM-VERTEX-VNL-ROW-CHUNK: coupled_row_width got: "
                f"{stop - start}; want: <= projector_row_chunk="
                f"{int(max_rows)}; why: a PP/SOC E coupling block cannot be "
                "split across row chunks.")
        normalized.append((start, stop, ich))
        expected = stop
    if expected != int(setup.total_R):
        raise ValueError(
            "GATE EM-VERTEX-VNL-ROW-COVERAGE: final_row_stop got: "
            f"{expected}; want: total_R={int(setup.total_R)}; why: coupled "
            "blocks must cover every canonical projector row exactly once.")

    cursor = 0
    for start, stop, _ in normalized:
        if start != cursor or stop <= start:
            raise AssertionError(
                "internal VNL row packer produced a gap/overlap/duplicate")
        cursor = stop
    if cursor != int(setup.total_R):
        raise AssertionError("internal VNL row packer lost projector rows")
    return tuple(normalized)


def _compact_channel_couplings(setup: VNLSetup, row_width: int):
    """Stack canonical ``ChannelMeta.E`` blocks at one bounded scan shape.

    There is one compact entry per channel, not one ``total_R x total_R``
    matrix and not one duplicate per atom.  ``E_super`` remains the ordinary
    Hamiltonian owner's derived dense representation; this gauge action never
    pads or copies it.
    """
    blocks = []
    for ich, channel in enumerate(setup.channels):
        E = jnp.asarray(channel.E[:2, :2], dtype=jnp.complex128)
        R = int(channel.R)
        if E.shape != (2, 2, R, R):
            raise ValueError(
                "GATE EM-VERTEX-VNL-E-PROVENANCE: ChannelMeta.E.shape got: "
                f"{E.shape} for channel={ich}; want: (2, 2, {R}, {R}); "
                "why: Pauli spin and projector-row axes must match the "
                "authenticated channel metadata.")
        blocks.append(jnp.pad(
            E, ((0, 0), (0, 0), (0, row_width - R),
                (0, row_width - R))))
    return jnp.stack(blocks, axis=0)


def _apply_vnl_derivatives_between_g_carriers(
    psi_G,
    G_source_int,
    G_target_int,
    k_crys,
    setup: VNLSetup,
    g_mask_source,
    g_mask_target,
    *,
    derivative_order: int,
    projector_row_chunk: int = 64,
    g_chunk: int = 1024,
) -> VNLGaugeKetDerivatives:
    r"""One bounded source-coefficient/target-expansion derivative owner.

    ``psi_G`` must be the explicit two-component large-component block
    ``Psi_L=(band,2,G)``. Four-component input refuses; the named bispinor
    owner must slice once before entering this Pauli pseudopotential API.

    One fixed-shape outer ``lax.scan`` traverses packed complete E blocks.
    Two inner G scans first accumulate private ``c/dc/d2c`` and then
    re-expand the action. No full-G Z/dZ/d2Z or band-square matrix exists.
    ``derivative_order`` selects value only (0), current (1), or
    current/contact (2). The uniform
    callers supply the same G carrier twice.
    """
    order = int(derivative_order)
    if order not in (0, 1, 2):
        raise ValueError("derivative_order must be 0, 1, or 2")
    psi = jnp.asarray(psi_G)
    G_source = jnp.asarray(G_source_int, dtype=jnp.int32)
    mask_source = jnp.asarray(g_mask_source, dtype=jnp.float64)
    G_target = jnp.asarray(G_target_int, dtype=jnp.int32)
    mask_target = jnp.asarray(g_mask_target, dtype=jnp.float64)
    if psi.ndim != 3 or int(psi.shape[1]) != 2:
        raise ValueError(
            "GATE EM-VERTEX-LARGE-COMPONENTS: psi_G.shape got: "
            f"{tuple(psi.shape)}; want: explicit large components with "
            "shape (band, 2, G); why: the Pauli VNL action is defined on "
            "the two-component large block only.")
    if int(setup.nspinor) != 2:
        raise ValueError(
            "GATE EM-VERTEX-PAULI-VNL: VNLSetup.nspinor got: "
            f"{int(setup.nspinor)}; want: 2; why: this nonlocal "
            "pseudopotential vertex uses the two-component Pauli coupling.")
    if order >= 2 and setup.Gpp_table is None:
        raise ValueError(
            "GATE EM-VERTEX-VNL-GPP-MISSING: setup.Gpp_table got: None "
            f"for derivative_order={order}; want: second radial derivatives "
            "from compute_contact=True; why: the VNL contact vertex cannot "
            "be evaluated without them.")
    if (setup.row_beta_idx is None or setup.row_l is None
            or setup.row_m is None
            or setup.row_tau is None):
        missing = [
            name for name in ("row_beta_idx", "row_l", "row_m", "row_tau")
            if getattr(setup, name) is None
        ]
        raise ValueError(
            "GATE EM-VERTEX-VNL-SETUP: canonical row metadata got: "
            f"missing={missing}; want: all row_beta_idx/row_l/row_m/row_tau "
            "arrays; why: the VNL action must preserve canonical projector "
            "row provenance.")
    if (G_source.shape != (psi.shape[-1], 3)
            or mask_source.shape != (psi.shape[-1],)):
        raise ValueError(
            "paired source G/mask/Psi_L mismatch: got "
            f"G={G_source.shape}, mask={mask_source.shape}, psi={psi.shape}")
    if (G_target.ndim != 2 or int(G_target.shape[1]) != 3
            or mask_target.shape != (G_target.shape[0],)):
        raise ValueError(
            "paired target G/mask mismatch: got "
            f"G={G_target.shape}, mask={mask_target.shape}")
    if int(g_chunk) <= 0:
        raise ValueError("g_chunk must be positive")

    nband, nG_source = int(psi.shape[0]), int(psi.shape[-1])
    nG_target = int(G_target.shape[0])
    gstep = int(g_chunk)
    source_carrier = padded_axis(
        nG_source, gstep, name="source nonlocal-projector G chunk").carrier
    target_carrier = padded_axis(
        nG_target, gstep, name="target nonlocal-projector G chunk").carrier
    source_pad = source_carrier - nG_source
    target_pad = target_carrier - nG_target
    psi_pad = jnp.pad(psi, ((0, 0), (0, 0), (0, source_pad)))
    G_source_pad = jnp.pad(G_source, ((0, source_pad), (0, 0)))
    mask_source_pad = jnp.pad(mask_source, (0, source_pad))
    G_target_pad = jnp.pad(G_target, ((0, target_pad), (0, 0)))
    mask_target_pad = jnp.pad(mask_target, (0, target_pad))
    source_chunks = source_carrier // gstep
    target_chunks = target_carrier // gstep
    psi_chunks = jnp.moveaxis(
        psi_pad.reshape(nband, 2, source_chunks, gstep), 2, 0)
    G_source_chunks = G_source_pad.reshape(source_chunks, gstep, 3)
    mask_source_chunks = mask_source_pad.reshape(source_chunks, gstep)
    G_target_chunks = G_target_pad.reshape(target_chunks, gstep, 3)
    mask_target_chunks = mask_target_pad.reshape(target_chunks, gstep)

    value_zero = (jnp.zeros((nband, 2, target_carrier), dtype=psi.dtype)
                  if order == 0 else None)
    gamma_zero = (jnp.zeros(
        (3, nband, 2, target_carrier), dtype=psi.dtype)
        if order >= 1 else None)
    contact_zero = (jnp.zeros(
        (3, 3, nband, 2, target_carrier), dtype=psi.dtype)
        if order >= 2 else None)
    row_blocks = _coupled_projector_row_blocks(
        setup, int(projector_row_chunk))
    if not row_blocks:
        return VNLGaugeKetDerivatives(
            gamma_cart_ket=(None if gamma_zero is None
                            else gamma_zero[..., :nG_target]),
            lambda_cart_ket=(None if contact_zero is None
                             else contact_zero[..., :nG_target]),
            value_ket=(None if value_zero is None
                       else value_zero[..., :nG_target]))

    row_width = max(stop - start for start, stop, _ in row_blocks)
    row_starts = jnp.asarray(
        [start for start, _, _ in row_blocks], jnp.int32)
    row_lengths = jnp.asarray(
        [stop - start for start, stop, _ in row_blocks], jnp.int32)
    row_channels = jnp.asarray(
        [channel for _, _, channel in row_blocks], jnp.int32)
    row_beta_padded = jnp.pad(setup.row_beta_idx, (0, row_width))
    row_l_padded = jnp.pad(setup.row_l, (0, row_width))
    row_m_padded = jnp.pad(setup.row_m, (0, row_width))
    row_tau_padded = jnp.pad(setup.row_tau, ((0, row_width), (0, 0)))
    row_tau_cart_padded = row_tau_padded @ setup.Binv_dev.T
    row_cil_padded = jnp.pad(setup.row_cil, (0, row_width))
    channel_E = _compact_channel_couplings(setup, row_width)

    # Hoist atom-independent G_all / S_all (and derivatives) ONCE per G chunk
    # OUTSIDE row_pass (reused across every atom block, and shared between
    # source and target when the same G carrier is passed).
    same_carrier = G_source_int is G_target_int

    def _precompute_gs(G_part):
        return _atom_independent_gs_derivatives(
            G_part, k_crys, setup, derivative_order=order)

    src_gs_chunks = jax.lax.map(_precompute_gs, G_source_chunks)
    tgt_gs_chunks = (src_gs_chunks if same_carrier
                     else jax.lax.map(_precompute_gs, G_target_chunks))

    def row_pass(total, row_spec):
        row_start, row_length, row_channel = row_spec
        row_beta = jax.lax.dynamic_slice_in_dim(
            row_beta_padded, row_start, row_width, axis=0)
        row_l = jax.lax.dynamic_slice_in_dim(
            row_l_padded, row_start, row_width, axis=0)
        row_m = jax.lax.dynamic_slice_in_dim(
            row_m_padded, row_start, row_width, axis=0)
        row_tau = jax.lax.dynamic_slice_in_dim(
            row_tau_padded, row_start, row_width, axis=0)
        row_tau_cart = jax.lax.dynamic_slice_in_dim(
            row_tau_cart_padded, row_start, row_width, axis=0)
        row_cil = jax.lax.dynamic_slice_in_dim(
            row_cil_padded, row_start, row_width, axis=0)
        row_mask = jnp.arange(row_width, dtype=jnp.int32) < row_length
        E_block = channel_E[row_channel]
        E_block = E_block * (
            row_mask[None, None, :, None]
            * row_mask[None, None, None, :]).astype(E_block.dtype)
        coeff_zero = (jnp.zeros(
            (row_width, 2, nband), dtype=psi.dtype),)
        if order >= 1:
            coeff_zero = coeff_zero + (jnp.zeros(
                (3, row_width, 2, nband), dtype=psi.dtype),)
        if order >= 2:
            coeff_zero = coeff_zero + (jnp.zeros(
                (3, 3, row_width, 2, nband), dtype=psi.dtype),)

        def coefficient_pass(carry, xs):
            psi_part, gs_part, mask_part = xs
            derivatives = _assemble_row_derivatives_from_precomputed(
                gs_part, mask_part, row_beta, row_l, row_m,
                row_tau, row_tau_cart, row_cil, row_mask,
                derivative_order=order)
            Z = derivatives[0]
            dZ = derivatives[1] if order >= 1 else None
            d2Z = derivatives[2] if order >= 2 else None
            part = _contract_projector_coefficients(
                psi_part, Z, dZ, d2Z, E_block)
            updated = (carry[0] + part.c,)
            if order >= 1:
                updated = updated + (carry[1] + part.dc_cart,)
            if order >= 2:
                updated = updated + (carry[2] + part.d2c_cart,)
            return updated, None

        coefficient_arrays, _ = jax.lax.scan(
            coefficient_pass, coeff_zero,
            (psi_chunks, src_gs_chunks, mask_source_chunks), unroll=1)
        coefficients = _VNLProjectorCoefficientBlock(
            c=coefficient_arrays[0],
            dc_cart=(coefficient_arrays[1] if order >= 1 else None),
            d2c_cart=(coefficient_arrays[2] if order >= 2 else None),
            E=E_block)
        # Hoist E @ c / E @ dc / E @ d2c ONCE outside expansion_pass!
        Ec, Edc, Ed2c = _coupled_projector_coefficients(coefficients)

        def expansion_pass(carry, xs):
            gs_part, mask_part = xs
            derivatives = _assemble_row_derivatives_from_precomputed(
                gs_part, mask_part, row_beta, row_l, row_m,
                row_tau, row_tau_cart, row_cil, row_mask,
                derivative_order=order)
            Z = derivatives[0]
            if order == 0:
                outputs = (jnp.einsum(
                    "RG,Rsn->nsG", Z, Ec, optimize=True),)
            elif order == 1:
                dZ = derivatives[1]
                outputs = (_apply_vnl_current_from_coupled(
                    Ec, Edc, Z, dZ),)
            else:
                dZ = derivatives[1]
                out = _apply_vnl_contact_from_coupled(
                    Ec, Edc, Ed2c, Z, dZ, derivatives[2])
                outputs = (out.gamma_cart_ket, out.lambda_cart_ket)
            return carry, outputs

        _, expanded_chunks = jax.lax.scan(
            expansion_pass, None,
            (tgt_gs_chunks, mask_target_chunks), unroll=1)
        if order == 0:
            value_chunks = expanded_chunks[0]
            value_block = jnp.transpose(
                value_chunks, (1, 2, 0, 3)).reshape(
                    nband, 2, target_carrier)
            updated_total = (total[0] + value_block,)
        else:
            gamma_chunks = expanded_chunks[0]
            gamma_block = jnp.transpose(
                gamma_chunks, (1, 2, 3, 0, 4)).reshape(
                    3, nband, 2, target_carrier)
            updated_total = (total[0] + gamma_block,)
        if order >= 2:
            contact_chunks = expanded_chunks[1]
            contact_block = jnp.transpose(
                contact_chunks, (1, 2, 3, 4, 0, 5)).reshape(
                    3, 3, nband, 2, target_carrier)
            updated_total = updated_total + (total[1] + contact_block,)
        return updated_total, None

    initial = (value_zero if order == 0 else gamma_zero,)
    if order >= 2:
        initial = initial + (contact_zero,)
    totals, _ = jax.lax.scan(
        row_pass, initial,
        (row_starts, row_lengths, row_channels), unroll=1)
    return VNLGaugeKetDerivatives(
        gamma_cart_ket=(totals[0][..., :nG_target]
                        if order >= 1 else None),
        lambda_cart_ket=(totals[1][..., :nG_target]
                         if order >= 2 else None),
        value_ket=(totals[0][..., :nG_target]
                   if order == 0 else None))


def apply_uniform_vnl_derivatives_to_ket(
    psi_G,
    G_int,
    k_crys,
    setup: VNLSetup,
    g_mask,
    *,
    projector_row_chunk: int = 64,
    g_chunk: int = 1024,
    compute_contact: bool = True,
) -> VNLGaugeKetDerivatives:
    r"""Apply uniform VNL Gamma/Lambda through the shared bounded core.

    Uniform response supplies the same source/target G carrier; there is no
    second projector, coefficient, or re-expansion implementation.
    """
    return _apply_vnl_derivatives_between_g_carriers(
        psi_G, G_int, G_int, k_crys, setup, g_mask, g_mask,
        derivative_order=(2 if bool(compute_contact) else 1),
        projector_row_chunk=int(projector_row_chunk), g_chunk=int(g_chunk))


# ---------------------------------------------------------------------------
# Core operators — transpose-free, fused ZGEMMs, Hermitian velocity
# ---------------------------------------------------------------------------

def _apply_vnl_impl(psi_G, Z, coupling):
    """Transpose-free ``V_NL |psi> = Z E Z† |psi>`` keeping ``(nb, ns)`` contiguous."""
    nv, ns, nG = int(psi_G.shape[0]), int(psi_G.shape[1]), int(psi_G.shape[2])
    R = int(Z.shape[0])
    psi_2d = psi_G.reshape(nv * ns, nG)
    P = jax.lax.dot_general(
        jnp.conj(Z), psi_2d, (((1,), (1,)), ((), ())),
    ).reshape(R, nv, ns)
    D = apply_projector_coupling_rns(P, coupling)
    out_2d = jax.lax.dot_general(
        D.reshape(R, nv * ns), Z, (((0,), (0,)), ((), ())),
    )
    return out_2d.reshape(nv, ns, nG)


@jax.jit
def apply_vnl(psi_G, Z, E_super):
    """V_NL|psi> = Z E Z† |psi>.   (nvec, nspinor, nG) → same.

    Z       : (total_R, nG)
    E_super : CompactVNLCoupling or dense (nspinor, nspinor, total_R, total_R)
    """
    return _apply_vnl_impl(psi_G, Z, E_super)


def projector_coefficients_stacked(psi_G, Z_dZ):
    """Fused single-ZGEMM projection ``[Z, dZ]† psi_G`` → ``(4, R, ns, nb)``.

    Reads ``psi_G`` ``(nb, ns, nG)`` ONCE from HBM with zero ``psi_G``
    transpose, returning a single stacked ``(4, R, ns, nb)`` leaf (index 0 =
    ``c``, indices 1..3 = ``dc``) for one-collective ``ordered_psum`` /
    ``ordered_psum_scatter`` reductions in ``common.mtxel_sweep``.
    """
    nb, ns, nG = int(psi_G.shape[0]), int(psi_G.shape[1]), int(psi_G.shape[2])
    n_comp = int(Z_dZ.shape[0])
    R = int(Z_dZ.shape[1])
    out = jax.lax.dot_general(
        jnp.conj(Z_dZ.reshape(n_comp * R, nG)),
        psi_G.reshape(nb * ns, nG),
        (((1,), (1,)), ((), ())),
    ).reshape(n_comp, R, nb, ns)
    return out.reshape(n_comp, R, ns, nb) if ns == 1 else jnp.swapaxes(out, -2, -1)


def projector_coefficients(psi_G, Z, dZ=None):
    """``c = Z† ψ`` and ``dc = (∂_K Z)† ψ`` over the G columns given.

    ``psi_G`` is ``(nb, ns, nG)``, ``Z`` ``(R, nG)``, ``dZ`` ``(3, R, nG)``;
    returns ``c`` ``(R, ns, nb)`` and ``dc`` ``(3, R, ns, nb)`` (``None``
    without ``dZ``), band LAST.  Uses a single fused ZGEMM when ``dZ`` is given.
    """
    if dZ is not None:
        stacked = projector_coefficients_stacked(
            psi_G, jnp.concatenate([Z[None, :, :], dZ], axis=0))
        return stacked[0], stacked[1:]
    nb, ns, nG = int(psi_G.shape[0]), int(psi_G.shape[1]), int(psi_G.shape[2])
    R = int(Z.shape[0])
    out = jax.lax.dot_general(
        jnp.conj(Z), psi_G.reshape(nb * ns, nG), (((1,), (1,)), ((), ())),
    ).reshape(R, nb, ns)
    c = out.reshape(R, ns, nb) if ns == 1 else jnp.swapaxes(out, -2, -1)
    return c, None


def vnl_block_from_coefficients(c_m, c_n, E_super):
    """``⟨m|V_NL|n⟩ = Σ_{R,s} c*_{Rsm} (E c)_{Rsn}`` from projections."""
    D = apply_projector_coupling(c_n, E_super)
    return jnp.einsum('Rsm,Rsn->mn', jnp.conj(c_m), D, optimize=True)


def vnl_velocity_half_block_from_stacked(cd_m, cd_n, coupling):
    """Half-velocity term ``T[j, m, n] = (dc_m[j])† E c_n`` from stacked ``(4, R, ns, nb)``.

    For Hermitian ``E = E†`` (every physical pseudopotential), the full
    velocity matrix is ``T + T†`` (or ``T + ppermute(T, transpose)†`` on a 2D
    square mesh), halving both projector coupling and band-pair GEMMs.
    """
    D = apply_projector_coupling(cd_n[0], coupling)
    return jnp.einsum('jRsm,Rsn->jmn', jnp.conj(cd_m[1:]), D, optimize=True)


def vnl_velocity_block_from_stacked(cd_m, cd_n, coupling):
    """Full velocity block ``(dc_m)† E c_n + c_m† E dc_n`` from stacked ``(4, R, ns, nb)``.

    Batches ``[c_n, dc_n]`` through ONE ``apply_projector_coupling`` call.
    """
    D_all = apply_projector_coupling(cd_n, coupling)
    return (jnp.einsum('jRsm,Rsn->jmn', jnp.conj(cd_m[1:]), D_all[0], optimize=True)
            + jnp.einsum('Rsm,jRsn->jmn', jnp.conj(cd_m[0]), D_all[1:], optimize=True))


def vnl_velocity_block_from_coefficients(c_m, dc_m, c_n, dc_n, E_super):
    """``⟨m|∂V_NL/∂K_cart|n⟩ = (dc_m)† E c_n + c_m† E dc_n``.  ``(3, nb_m, nb_n)``."""
    cd_n = jnp.concatenate([c_n[None], dc_n], axis=0)
    D_all = apply_projector_coupling(cd_n, E_super)
    return (jnp.einsum('jRsm,Rsn->jmn', jnp.conj(dc_m), D_all[0], optimize=True)
            + jnp.einsum('Rsm,jRsn->jmn', jnp.conj(c_m), D_all[1:], optimize=True))


@jax.jit
def vnl_matrix(psi_G, Z, E_super):
    """V_NL matrix elements <m|V_NL|n>.   Returns (nb, nb)."""
    c, _ = projector_coefficients(psi_G, Z)
    return vnl_block_from_coefficients(c, c, E_super)


@jax.jit
def apply_vnl_velocity_to_ket(psi_G, Z, dZ, E_super):
    """∂V_NL/∂K_cart^α applied to a ket on the G-sphere.

    Returns ``(3, nb, nspinor, nG)`` complex using ONE fused ``[Z, dZ]``
    projection GEMM, ONE batched coupling call on ``(4, R, nb, ns)``, and
    transpose-free ``(nb, ns)``-contiguous re-expansion.
    """
    nb, ns, nG = int(psi_G.shape[0]), int(psi_G.shape[1]), int(psi_G.shape[2])
    R = int(Z.shape[0])
    Z_dZ = jnp.concatenate([Z[None, :, :], dZ], axis=0)   # (4, R, nG)
    P_all = jax.lax.dot_general(
        jnp.conj(Z_dZ.reshape(4 * R, nG)),
        psi_G.reshape(nb * ns, nG),
        (((1,), (1,)), ((), ())),
    ).reshape(4, R, nb, ns)
    D_all = apply_projector_coupling_rns(P_all, E_super)   # (4, R, nb, ns)
    D_flat = D_all[0].reshape(R, nb * ns)
    dD_flat = D_all[1:].reshape(3, R, nb * ns)
    # t1[j, v, G] = sum_R dZ[j, R, G] * D[R, v]
    t1 = jax.lax.dot_general(
        D_flat, dZ, (((0,), (1,)), ((), ())),
    )                                                      # (v, 3, nG)
    t1 = jnp.swapaxes(t1, 0, 1).reshape(3, nb, ns, nG)
    # t2[j, v, G] = sum_R dD[j, R, v] * Z[R, G]
    t2 = jax.lax.dot_general(
        dD_flat, Z, (((1,), (0,)), ((), ())),
    ).reshape(3, nb, ns, nG)
    return t1 + t2


@jax.jit
def vnl_velocity_matrix(psi_G, Z, dZ, E_super):
    """⟨m | ∂V_NL/∂K_cart^α | n⟩ matrix elements at one k.  Returns (3, nb, nb).

    Uses ONE fused ``[Z, dZ]`` projection GEMM and exploits Hermiticity
    ``E = E†`` to compute ``T = (dc)† (E c)`` and return ``T + T†``, halving
    coupling and band-pair GEMM FLOPs.
    """
    cd = projector_coefficients_stacked(
        psi_G, jnp.concatenate([Z[None, :, :], dZ], axis=0))
    if isinstance(E_super, CompactVNLCoupling) and E_super.is_hermitian:
        T = vnl_velocity_half_block_from_stacked(cd, cd, E_super)
        return T + jnp.conj(jnp.swapaxes(T, -1, -2))
    return vnl_velocity_block_from_stacked(cd, cd, E_super)


def vnl_velocity_finite_difference(matrix_at, kpoint_crys, G_phys_crys, B,
                                   *, h: float, h_rel: float, scheme: str):
    """``+∂V_NL/∂K_cart`` ``(3, nb, nb)`` by central differences.

    The numeric validation arm of the analytic ``dZ`` velocity (gated
    against it by ``tests/test_vnl_velocity_fd_agreement.py``).
    ``matrix_at(k_crys)`` returns ⟨m|V_NL(k)|n⟩; ``B`` is the Cartesian
    reciprocal lattice, rows b_i.  The step is ``max(h, h_rel · max(median
    |K|, 1))`` over the PHYSICAL G rows only: a pad row at G = 0 would drag
    the median toward |k|.  ``scheme = "richardson"`` extrapolates the h and
    h/2 differences, ``(4 D_{h/2} − D_h) / 3``.  The sign is the analytic
    arm's: a literal derivative of ⟨m|V_NL(k)|n⟩, with no minus.
    """
    B = np.asarray(B, dtype=float)
    Binv = np.linalg.inv(B)
    k0 = np.asarray(kpoint_crys, dtype=float)
    K_cart = (np.asarray(G_phys_crys, dtype=float) + k0[None, :]) @ B
    K_med = (float(np.median(np.linalg.norm(K_cart, axis=1)))
             if K_cart.size else 1.0)
    h1 = max(float(h), float(h_rel) * max(K_med, 1.0))

    def central(ic, step):
        d = np.zeros((3,), dtype=float)
        d[ic] = step
        dk = d @ Binv
        return (matrix_at(k0 + dk) - matrix_at(k0 - dk)) / (2.0 * step)

    out = None
    for ic in range(3):
        D1 = central(ic, h1)
        value = ((4.0 * central(ic, 0.5 * h1) - D1) / 3.0
                 if scheme == "richardson" else D1)
        if out is None:
            out = np.zeros((3,) + tuple(np.shape(value)), dtype=np.complex128)
        out[ic] = value
    return out
