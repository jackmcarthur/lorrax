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
from psp.radial.radial_jax import (
    eigts_1d_tables,
    interp_uniform_cubic_jax,
    interp_uniform_cubic_pair_jax,
)
from psp.radial.solid_harmonics import (
    all_solid_harmonics as _all_solid_harmonics,
    all_solid_harmonics_and_grad as _all_solid_harmonics_and_grad,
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
    """Exact-zero algebraic classification of one ``(ns, ns, R_ch, R_ch)`` block.

    Returns ``(kind, fast_mat_np)`` as pure NumPy arrays so callers can build
    tiled diagonal vectors without a GPU H2D → D2H → H2D bounce.
    """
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
            return "diag_real", np.ascontiguousarray(d_rs, dtype=np.float64)

        # Check spin-identical and m-diagonal/m-independent: D_beta (x) I_m (x) I_s.
        spin_same = (ns == 1) or bool(np.array_equal(E_np[0, 0].real, E_np[1, 1].real))
        if spin_same and nbeta * msize == R_ch:
            E4 = E_np[0, 0].real.reshape(nbeta, msize, nbeta, msize)
            eye_m = np.eye(msize, dtype=bool)
            m_off = E4.transpose(0, 2, 1, 3)[..., ~eye_m]
            if bool(np.all(m_off == 0.0)):
                D0 = E4[:, 0, :, 0]
                if all(bool(np.array_equal(E4[:, m, :, m], D0)) for m in range(1, msize)):
                    return "real_spin_diag_m_diag", np.ascontiguousarray(D0, dtype=np.float64)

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
            return "beta_diag_soc", np.stack(blocks, axis=0)

    # General dense channel block with fused (r, s) and (q, t) axes.
    E_rs = np.ascontiguousarray(
        E_np.transpose(2, 0, 3, 1).reshape(R_ch * ns, R_ch * ns),
        dtype=np.complex128)
    return "full", E_rs


def compact_vnl_coupling(setup):
    """Plan the ordinary VNL action from authenticated coupled row metadata."""
    max_rows = max((ch.R for ch in setup.channels), default=1)
    blocks = _coupled_projector_row_blocks(setup, max_rows)
    groups_np, fast_mats_np, spans, kinds, dims = [], [], [], [], []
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
        kind, fast_mat_np = _classify_channel_coupling(E, int(ch.nbeta), int(ch.msize))
        groups_np.append(E)
        fast_mats_np.append(fast_mat_np)
        spans.append((rows[0][0], rows[-1][1]))
        kinds.append(kind)
        dims.append((len(rows), int(ch.nbeta), int(ch.msize), int(ch.R)))
        if kind == "diag_real":
            diag_chunks.append(np.tile(fast_mat_np, (len(rows), 1)))
        else:
            all_diag_real = False

    # Single host -> device transfer per output array (zero D2H round-trips).
    groups = tuple(jnp.asarray(E, dtype=jnp.complex128) for E in groups_np)
    fast_mats = tuple(jnp.asarray(m) for m in fast_mats_np)
    if all_diag_real and int(setup.total_R) > 0:
        diag_real_all = jnp.asarray(np.concatenate(diag_chunks, axis=0), dtype=jnp.float64)
    elif all_diag_real and int(setup.total_R) == 0:
        diag_real_all = jnp.zeros((0, ns), dtype=jnp.float64)
    else:
        diag_real_all = None
    return CompactVNLCoupling(
        groups=groups,
        fast_mats=fast_mats,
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


def _apply_one_channel_coupling_rns(
    blk: jax.Array,
    mat: jax.Array,
    kind: str,
    nbeta: int,
    msize: int,
    R_ch: int,
) -> jax.Array:
    """Apply one ``CompactVNLCoupling`` channel block to ``(*lead, R_ch, n_vec, n_spin)``.

    Handles all four exact-zero sparsity classifications (``"diag_real"``,
    ``"real_spin_diag_m_diag"``, ``"beta_diag_soc"``, ``"full"``) with
    arbitrary leading batch axes (e.g. ``(n_lead, natoms)`` or ``(D, A_blk)``).
    """
    if blk.ndim < 3:
        raise ValueError(
            f"_apply_one_channel_coupling_rns: expected ndim >= 3, got shape {blk.shape}")
    lead = blk.shape[:-3]
    n_vec, n_spin = int(blk.shape[-2]), int(blk.shape[-1])
    if blk.size == 0:
        return jnp.zeros_like(blk)
    n_lead = int(np.prod(lead)) if lead else 1
    if kind == "diag_real":
        # mat: (R_ch, n_spin) float64
        return blk * mat.reshape((1,) * len(lead) + (R_ch, 1, n_spin))
    if kind == "real_spin_diag_m_diag":
        # mat: (nbeta, nbeta) float64
        blk_f = blk.reshape(n_lead, nbeta, msize * n_vec * n_spin)
        out = jnp.einsum("pq,aqk->apk", mat, blk_f, optimize=True)
        return out.reshape(lead + (R_ch, n_vec, n_spin))
    if kind == "beta_diag_soc":
        # mat: (nbeta, msize*n_spin, msize*n_spin) complex128
        mat5 = mat.reshape(nbeta, msize, n_spin, msize, n_spin)
        blk_f = blk.reshape(n_lead, nbeta, msize, n_vec, n_spin)
        out = jnp.einsum("bmsqt,abqvt->abmvs", mat5, blk_f, optimize=True)
        return out.reshape(lead + (R_ch, n_vec, n_spin))
    # "full": mat (R_ch*n_spin, R_ch*n_spin) complex128
    mat4 = mat.reshape(R_ch, n_spin, R_ch, n_spin)
    blk_f = blk.reshape(n_lead, R_ch, n_vec, n_spin)
    out = jnp.einsum("rsqt,aqvt->arvs", mat4, blk_f, optimize=True)
    return out.reshape(lead + (R_ch, n_vec, n_spin))


def apply_projector_coupling_rns(coefficients, coupling):
    """Transpose-free E coupling for ``coefficients[..., row, vector, spin]``.

    Matches ``psi_G``'s contiguous ``(nb, ns, nG)`` layout so ``apply_vnl`` /
    ``apply_H_k`` / ``apply_vnl_velocity_to_ket`` avoid swapping ``(nb, ns)``
    around the O(nG) projection and re-expansion GEMMs.
    """
    if coefficients.ndim < 3:
        raise ValueError(
            f"apply_projector_coupling_rns: expected ndim >= 3, got shape {coefficients.shape}")
    if isinstance(coupling, VNLStreamingPack):
        return _apply_pack_coupling_rns(coefficients, coupling)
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
        blk = c_4d[:, start:stop, :, :].reshape(n_lead, natoms, R_ch, n_vec, n_spin)
        out = _apply_one_channel_coupling_rns(blk, mat, kind, nbeta, msize, R_ch)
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

    axes = tuple(np.arange(-int(m_d), int(m_d) + 1, dtype=np.float64) for m_d in half)
    eigts = [jnp.asarray(tab, dtype=jnp.complex128)
             for tab in eigts_1d_tables(atom_tau_np, axes, xp=np)]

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
    z_atomic: int = 0               # atomic number Z of the owning species (0 if unset)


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
    atom_z: np.ndarray | None = None       # (N_at,) int32 — atomic number per unique atom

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
        if (self.atom_z is None and self.atom_tau is not None
                and self.row_atom_idx is not None and self.channels
                and any(int(getattr(ch, "z_atomic", 0)) > 0 for ch in self.channels)):
            n_at = int(self.atom_tau.shape[0])
            row_atom_np = np.asarray(self.row_atom_idx, dtype=np.int32)
            z_parts = [
                np.full(int(ch.natoms) * int(ch.R), int(getattr(ch, "z_atomic", 0)), dtype=np.int32)
                for ch in self.channels if int(ch.natoms) * int(ch.R) > 0
            ]
            if z_parts:
                row_z_np = np.concatenate(z_parts)
                if row_z_np.size == row_atom_np.size:
                    az = np.zeros((n_at,), dtype=np.int32)
                    az[row_atom_np] = row_z_np
                    self.atom_z = az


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
        say = print_fn if print_fn is not None else log.debug
        say(f"{tag}V_NL: j-RESOLVED (spin-orbit ON), from {source}.  "
            f"FR pseudos {sorted(j_pseudos)}, "
            f"ΔD = {worst_ry:.6f} Ry = {worst_ev:.4f} eV.")
        return True

    # declared False, and the pseudos DO resolve j → the averaged path
    say = print_fn if print_fn is not None else log.debug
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


@functools.partial(jax.jit, static_argnames=("need_derivs", "compute_contact"))
def _reduce_projector_tables_jit(
    F_cat: jax.Array,
    H_cat: jax.Array | None,
    Gpp_cat: jax.Array | None,
    flat_idx: jax.Array,
    q_dev: jax.Array,
    l_i32: jax.Array,
    origins: jax.Array,
    *,
    need_derivs: bool,
    compute_contact: bool,
):
    """Fused GPU reduction of ``F_l(q) -> G_l(q) = F_l(q)/q^l`` (+ optional ``G'_l``, ``G''_l``)."""
    F_all = jnp.take(F_cat, flat_idx, axis=0).astype(jnp.float64)
    q_pos = q_dev > 0.0
    q_safe = jnp.where(q_pos, q_dev, 1.0)
    is_l0 = (l_i32 == 0)[:, None]
    ql_all = q_safe[None, :] ** l_i32.astype(jnp.float64)[:, None]
    G_table = jnp.where(
        is_l0, F_all, jnp.where(q_pos[None, :], F_all / ql_all, origins[:, None]))
    if need_derivs:
        H_all = jnp.take(H_cat, flat_idx, axis=0).astype(jnp.float64)
        Gp_table = jnp.where(
            is_l0, -H_all, jnp.where(q_pos[None, :], -H_all / ql_all, 0.0))
    else:
        Gp_table = None
    if compute_contact:
        Gpp_table = jnp.take(Gpp_cat, flat_idx, axis=0).astype(jnp.float64)
    else:
        Gpp_table = None
    return G_table, Gp_table, Gpp_table


def build_vnl_setup(
    wfn, sym=None, meta=None, pseudos=None,
    n_q: int | None = None,
    nspinor: int | None = None,
    q_max: float | None = None,
    compute_contact: bool = False,
    derivatives: bool = True,
    build_compact: bool = True,
    species_list=None,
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
    build_compact : bool
        Build ``E_compact`` (:class:`CompactVNLCoupling`, default ``True``).
        Callers that never consume ``E_compact`` (and set
        ``compute_contact=False``) may pass ``False`` to skip coupling setup;
        :func:`preferred_coupling` still constructs it lazily on demand.
    species_list : list[SpeciesData], optional
        Pre-extracted species list from ``psp.species.extract_species(pseudos)``
        to avoid re-extracting radial data from UPF dataclasses.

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
        if getattr(wfn, "ecutwfc", None) is not None:
            q_max = float(np.sqrt(float(wfn.ecutwfc)))
        else:
            from psp.dft_operators import padded_gvectors
            k_spec = "ibz"
            if sym is not None and getattr(sym, "parent_k_domain", "ibz") != "full_bz":
                from symmetry_maps import star_wedge_rows
                from wfn_loader import IBZRows
                rows, _ = star_wedge_rows(sym)
                n_red = int(getattr(wfn, "nkpts", rows.size))
                if not (int(rows.size) == n_red and np.array_equal(rows, np.arange(n_red))):
                    k_spec = IBZRows(tuple(int(r) for r in rows))
            tab = padded_gvectors(wfn, k=k_spec)
            q_max = 0.0
            for ik in range(int(tab.kvecs.shape[0])):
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
    all_species = extract_species(pseudos) if species_list is None else list(species_list)
    all_natoms, all_tau, _ = build_atom_species_map(wfn, all_species)
    live_indices = [isp for isp in range(len(all_species))
                    if int(all_natoms[isp]) > 0]
    live_species = [all_species[isp] for isp in live_indices]
    species_natoms = [int(all_natoms[isp]) for isp in live_indices]
    species_tau = [all_tau[isp, :int(all_natoms[isp])] for isp in live_indices]

    compute_contact = bool(compute_contact)
    need_derivs = bool(derivatives) or compute_contact
    tables = build_all_tables(
        live_species, q_max, n_q,
        projectors=True,
        include_vloc=False,
        derivatives=need_derivs,
        second_derivatives=compute_contact,
        return_device=True,
    )
    dq = float(tables["dq"])
    q_dev = tables["q_device"]

    # ── E blocks: the ONLY soc-dependent piece of the whole setup ──
    live = [sp.element for sp in live_species]
    E_by_el = {el: build_E_blocks_full(pseudos[el], soc=soc_resolved)
               for el in live}

    # Build channels and flat indices in pure Python/NumPy, then reduce tables in ONE JIT.
    channels: list[ChannelMeta] = []
    flat_idx_list: list[int] = []
    l_list: list[int] = []
    origin_list: list[float] = []
    beta_idx = 0
    sp_proj_offset = 0

    for isp, sp in enumerate(live_species):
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
            flat_idx_list.extend(sp_proj_offset + int(ip) for ip in proj_ids)
            l_list.extend([l] * nbeta)
            origin_list.extend([float(tables["reduced_origins"][isp][ip]) for ip in proj_ids])
            channels.append(ChannelMeta(
                l=l, nbeta=nbeta, msize=msize, R=R,
                tau=tau, E=E_np, beta_table_start=beta_idx,
                natoms=natoms, z_atomic=int(sp.z_atomic),
            ))
            beta_idx += nbeta
        sp_proj_offset += int(sp.n_proj)

    if flat_idx_list:
        proj_list = tables["proj_tables"]
        F_cat = proj_list[0] if len(proj_list) == 1 else jnp.concatenate(proj_list, axis=0)
        if need_derivs:
            deriv_list = tables["deriv_tables"]
            H_cat = deriv_list[0] if len(deriv_list) == 1 else jnp.concatenate(deriv_list, axis=0)
        else:
            H_cat = None
        if compute_contact:
            sec_list = tables["second_deriv_tables"]
            Gpp_cat = sec_list[0] if len(sec_list) == 1 else jnp.concatenate(sec_list, axis=0)
        else:
            Gpp_cat = None
        G_table, Gp_table, Gpp_table = _reduce_projector_tables_jit(
            F_cat, H_cat, Gpp_cat,
            jnp.asarray(flat_idx_list, dtype=jnp.int32),
            q_dev,
            jnp.asarray(l_list, dtype=jnp.int32),
            jnp.asarray(origin_list, dtype=jnp.float64),
            need_derivs=need_derivs,
            compute_contact=compute_contact,
        )
    else:
        G_table = jnp.zeros((0, n_q), dtype=jnp.float64)
        Gp_table = jnp.zeros((0, n_q), dtype=jnp.float64) if need_derivs else None
        Gpp_table = jnp.zeros((0, n_q), dtype=jnp.float64) if compute_contact else None

    total_R = sum(ch.R * ch.natoms for ch in channels)
    l_max = max((ch.l for ch in channels), default=0)

    # ── Vectorized per-row metadata build for Z/dZ assembly ──
    beta_parts: list[np.ndarray] = []
    l_parts: list[np.ndarray] = []
    m_parts: list[np.ndarray] = []
    tau_parts: list[np.ndarray] = []
    z_parts: list[np.ndarray] = []
    coupled_row_blocks: list[tuple[int, int, int]] = []
    row_offset = 0

    for channel_index, ch in enumerate(channels):
        n_ch = ch.natoms * ch.R
        if n_ch == 0:
            continue
        b_one = np.repeat(np.arange(ch.beta_table_start, ch.beta_table_start + ch.nbeta, dtype=np.int32),
                          ch.msize)
        m_one = np.tile(np.arange(ch.msize, dtype=np.int32), ch.nbeta)
        beta_parts.append(np.tile(b_one, ch.natoms))
        m_parts.append(np.tile(m_one, ch.natoms))
        l_parts.append(np.full(n_ch, ch.l, dtype=np.int32))
        tau_parts.append(np.repeat(np.asarray(ch.tau, dtype=np.float64), ch.R, axis=0))
        z_parts.append(np.full(n_ch, int(ch.z_atomic), dtype=np.int32))
        for _ in range(ch.natoms):
            coupled_row_blocks.append((row_offset, row_offset + ch.R, channel_index))
            row_offset += ch.R

    if beta_parts:
        row_beta_idx = np.concatenate(beta_parts)
        row_l_np = np.concatenate(l_parts)
        row_m_np = np.concatenate(m_parts)
        row_tau_np = np.concatenate(tau_parts, axis=0)
        row_z_np = np.concatenate(z_parts)
    else:
        row_beta_idx = np.zeros((0,), dtype=np.int32)
        row_l_np = np.zeros((0,), dtype=np.int32)
        row_m_np = np.zeros((0,), dtype=np.int32)
        row_tau_np = np.zeros((0, 3), dtype=np.float64)
        row_z_np = np.zeros((0,), dtype=np.int32)

    row_beta_idx_j = jnp.asarray(row_beta_idx, dtype=jnp.int32)
    row_l_j = jnp.asarray(row_l_np, dtype=jnp.int32)
    row_m_j = jnp.asarray(row_m_np, dtype=jnp.int32)
    row_tau_j = jnp.asarray(row_tau_np, dtype=jnp.float64)

    fft_grid = getattr(wfn, "fft_grid", None)
    if fft_grid is None and meta is not None:
        fft_grid = getattr(meta, "fft_grid", None)
    (atom_tau_j, atom_tau_cart_j, row_atom_idx_j,
     eigts_x, eigts_y, eigts_z, eigts_half, Binv_dev) = _build_unique_atom_and_eigts(
        row_tau_np, B, q_max, fft_grid=fft_grid)
    n_unique_atoms = int(atom_tau_j.shape[0])
    atom_z_np = np.zeros((n_unique_atoms,), dtype=np.int32)
    if n_unique_atoms > 0 and row_z_np.size > 0:
        atom_z_np[np.asarray(row_atom_idx_j, dtype=np.int32)] = row_z_np
    row_cil_j = jnp.asarray(
        float(prefactor) * (1j) ** row_l_np.astype(np.int64),
        dtype=jnp.complex128)

    # E_super is NOT built eagerly (O(N_atom^2) memory bomb at 1k atoms).
    # E_compact is built by default; callers that never use it may pass
    # build_compact=False (unless compute_contact=True requires its fingerprint).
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
        atom_z=atom_z_np,
    )
    if build_compact or compute_contact:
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
            ("row_m", row_m_np),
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

@jax.jit
def _table_interp(q, dq, table):
    """4-point cubic Lagrange interpolation on uniform q-grid (linear if n_q < 4).

    q     : (nG,) query points
    dq    : scalar grid spacing
    table : (nbeta, n_q) values

    Returns (nbeta, nG).
    """
    return interp_uniform_cubic_jax(q, 0.0, dq, table, zero_exterior=False)


def _table_interp_pair(q, dq, table_a, table_b):
    """Evaluate two radial tables at ``q`` sharing ONE cubic index/weight calculation."""
    return interp_uniform_cubic_pair_jax(
        q, 0.0, dq, table_a, table_b, zero_exterior=False)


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
    use_eigts: bool | None = None,
):
    """Compute ``exp(-2πi (k+G)·τ_a)`` ONCE per unique atom ``(N_at, nG)``.

    Uses 3 separable 1D table lookups + 2 complex multiplies (zero ``exp`` over
    ``nG``) whenever every integer Miller index falls inside ``[-M_d, M_d]``.
    When ``use_eigts`` is host-verified (``True`` or ``False``), compiles ONLY
    the selected branch (zero ``lax.cond``, zero dead ``jnp.exp`` branch, zero
    runtime ``jnp.all`` reductions).  When ``use_eigts is None``, emits a
    ``lax.cond`` fallback for legacy callers with unverified ``Gk_int``.
    """
    mx, my, mz = eigts_half
    if int(atom_tau.shape[0]) == 0:
        return jnp.zeros((0, Gk_int.shape[0]), dtype=jnp.complex128)
    gx = Gk_int[:, 0]
    gy = Gk_int[:, 1]
    gz = Gk_int[:, 2]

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

    if use_eigts is True:
        return _from_eigts((kvec, K_crys))
    if use_eigts is False:
        return _direct((kvec, K_crys))

    in_bounds = (
        jnp.all((gx >= -mx) & (gx <= mx))
        & jnp.all((gy >= -my) & (gy <= my))
        & jnp.all((gz >= -mz) & (gz <= mz))
    )
    return jax.lax.cond(in_bounds, _from_eigts, _direct, operand=(kvec, K_crys))


# ---------------------------------------------------------------------------
# Per-k projector construction
# ---------------------------------------------------------------------------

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
# First-class per-atom projector layout & G-sphere assembly
# ---------------------------------------------------------------------------

def atom_projector_layout(
    setup: VNLSetup,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Per-atom row ownership, coupling-block table, max rows/atom, and coupling matrices.

    Returns ``(owner, block, n_beta, couplings_per_atom)``:

    - ``owner`` : ``(total_R,)`` int32 — unique atom index owning each projector row.
    - ``block`` : ``(total_R, 2)`` int32 — ``(channel_index, first_row_of_block)`` per row.
    - ``n_beta`` : ``int`` — maximum projector row count across all atoms (``0`` if none).
    - ``couplings_per_atom`` : ``(n_atoms, nspinor, nspinor, n_beta, n_beta)`` complex128 —
      zero-padded per-atom SOC/KB coupling matrices aligned with each atom's sorted rows.
    """
    ns = int(setup.nspinor)
    owner = (
        np.asarray(setup.row_atom_idx, dtype=np.int32).reshape(-1)
        if setup.row_atom_idx is not None else np.zeros((0,), dtype=np.int32)
    )
    block_rows: list[tuple[int, int]] = []
    row = 0
    for c, ch in enumerate(setup.channels):
        r_ch = int(ch.R)
        for _ in range(int(ch.natoms)):
            block_rows.extend([(c, row)] * r_ch)
            row += r_ch
    block = np.asarray(block_rows, dtype=np.int32).reshape(-1, 2)
    n_atoms = (
        int(setup.atom_tau.shape[0])
        if setup.atom_tau is not None
        else (int(owner.max()) + 1 if owner.size > 0 else 0)
    )
    n_beta = int(np.bincount(owner).max()) if owner.size > 0 else 0
    couplings_per_atom = np.zeros(
        (n_atoms, ns, ns, n_beta, n_beta), dtype=np.complex128)
    if n_atoms > 0 and n_beta > 0:
        ch_e = [np.asarray(ch.E, dtype=np.complex128)[:ns, :ns] for ch in setup.channels]
        for a in range(n_atoms):
            rows = np.flatnonzero(owner == a)
            if rows.size == 0:
                continue
            blk = block[rows]
            for c, start in np.unique(blk, axis=0):
                on = np.flatnonzero((blk == (c, start)).all(axis=1))
                couplings_per_atom[a][:, :, on[:, None], on[None]] = ch_e[int(c)]
    return owner, block, n_beta, couplings_per_atom


@functools.lru_cache(maxsize=16)
def _assemble_atom_projectors_g_program(
    l_max: int,
    eigts_half: tuple[int, int, int],
    *,
    has_taper: bool,
    with_inv_err: bool,
    use_eigts: bool,
):
    """Cached JIT builder of batched per-atom projectors ``(n_own, n_beta, n_G)`` at ``k = 0``.

    Hoists ``G_all`` and ``S_all`` once across all requested atoms, evaluates
    cubic radial tables directly without nested ``@jax.jit``, and branches on
    host-verified ``use_eigts`` (zero ``lax.cond``, zero D2H sync).  When
    ``with_inv_err=True``, returns ``(z_batch, inv_err)`` with scalar
    ``max |Z(G) - conj(Z(-G))| / max |Z|`` computed in the same JIT.
    """
    mx, my, mz = eigts_half

    def _assemble(
        g_int, b_dev, dq_dev, g_table, ramp,
        beta_idx, l_idx, m_idx, cil, firsts,
        atom_tau, eigts_x, eigts_y, eigts_z,
    ):
        k_crys = g_int.astype(jnp.float64)
        k_cart = k_crys @ b_dev
        q2 = jnp.sum(k_cart * k_cart, axis=1)
        q = jnp.where(q2 > 0.0, jnp.sqrt(jnp.where(q2 > 0.0, q2, 1.0)), 0.0)
        g_vals = interp_uniform_cubic_jax(q, 0.0, dq_dev, g_table, zero_exterior=False)
        if has_taper:
            g_vals = g_vals * ramp[None, :]
        s_all = _all_solid_harmonics(k_cart, l_max=l_max)
        if use_eigts:
            phase_atom = (
                eigts_x[firsts][:, g_int[:, 0] + mx]
                * (eigts_y[firsts][:, g_int[:, 1] + my]
                   * eigts_z[firsts][:, g_int[:, 2] + mz])
            )
        else:
            phase_atom = jnp.exp(-2j * jnp.pi * (k_crys @ atom_tau[firsts].T)).T
        return (cil[:, :, None] * phase_atom[:, None, :]) * (
            g_vals[beta_idx] * s_all[l_idx, m_idx])

    if with_inv_err:
        def _run_inv(
            g_int, b_dev, dq_dev, g_table, ramp,
            beta_idx, l_idx, m_idx, cil, firsts,
            atom_tau, eigts_x, eigts_y, eigts_z, partner,
        ):
            z = _assemble(
                g_int, b_dev, dq_dev, g_table, ramp,
                beta_idx, l_idx, m_idx, cil, firsts,
                atom_tau, eigts_x, eigts_y, eigts_z,
            )
            peak = jnp.max(jnp.abs(z))
            diff = jnp.max(jnp.abs(z - jnp.conj(jnp.take(z, partner, axis=-1))))
            inv_err = jnp.where(peak <= 1.0e-30, 0.0, diff / jnp.maximum(peak, 1.0e-30))
            return z, inv_err

        return jax.jit(_run_inv)

    return jax.jit(_assemble)


def assemble_atom_projectors_g(
    setup: VNLSetup,
    G_int,
    atom_indices,
    *,
    radial_taper=None,
    partner=None,
    layout=None,
):
    """Assemble batched per-atom ``k = 0`` projectors on ``G_int`` reusing ``setup``.

    Parameters
    ----------
    setup : VNLSetup
        Precomputed nonlocal setup carrying ``B_dev``, ``dq_dev``, ``G_table``,
        ``eigts_x/y/z``, and ``eigts_half``.
    G_int : (n_G, 3) int
        Integer Miller indices of the target G-sphere.
    atom_indices : sequence of int or None
        Unique atom indices to assemble; ``None`` or negative entries emit
        zero-padded dummy atom rows (preserving uniform batch shape across ranks).
    radial_taper : (n_G,) float64, optional
        Optional real radial taper multiplying ``G_all(|G|)`` inside the JIT.
    partner : (n_G,) int32, optional
        Optional inversion-partner index table (``G -> -G``).  When supplied,
        returns ``(z_batch, inv_err_dev)`` where ``inv_err_dev`` is the scalar
        device error ``max |Z(G) - conj(Z(-G))| / max |Z|``.
    layout : tuple, optional
        Optional precomputed tuple from :func:`atom_projector_layout` to avoid
        re-scanning ``setup.channels``.

    Returns
    -------
    z_batch : (n_own, n_beta, n_G) complex128 ``jax.Array``
        Zero-padded per-atom projector batch, or ``(z_batch, inv_err_dev)``
        when ``partner`` is provided.
    """
    g_np = np.asarray(G_int, dtype=np.int32)
    if g_np.ndim != 2 or int(g_np.shape[1]) != 3:
        raise ValueError(f"G_int must have shape (n_G, 3); got {g_np.shape}")
    n_G = int(g_np.shape[0])
    atom_list = list(atom_indices)
    n_own = len(atom_list)

    if layout is None:
        owner, _, n_beta, _ = atom_projector_layout(setup)
    else:
        owner = np.asarray(layout[0], dtype=np.int32)
        n_beta = int(layout[2])

    has_taper = radial_taper is not None
    if has_taper:
        ramp_dev = jnp.asarray(radial_taper, dtype=jnp.float64)
        if ramp_dev.ndim != 1 or int(ramp_dev.shape[0]) != n_G:
            raise ValueError(
                f"radial_taper must have shape ({n_G},); got {tuple(ramp_dev.shape)}")
    else:
        ramp_dev = None

    with_inv = partner is not None
    if with_inv:
        partner_dev = jnp.asarray(partner, dtype=jnp.int32)
        if partner_dev.ndim != 1 or int(partner_dev.shape[0]) != n_G:
            raise ValueError(
                f"partner must have shape ({n_G},); got {tuple(partner_dev.shape)}")
    else:
        partner_dev = None

    if n_own == 0 or n_beta == 0 or n_G == 0:
        z0 = jnp.zeros((n_own, n_beta, n_G), dtype=jnp.complex128)
        if with_inv:
            return z0, jnp.asarray(0.0, dtype=jnp.float64)
        return z0

    n_atoms = int(setup.atom_tau.shape[0]) if setup.atom_tau is not None else 0
    row_beta_np = np.asarray(setup.row_beta_idx, dtype=np.int32)
    row_l_np = np.asarray(setup.row_l, dtype=np.int32)
    row_m_np = np.asarray(setup.row_m, dtype=np.int32)
    row_cil_np = np.asarray(setup.row_cil, dtype=np.complex128)

    firsts = np.empty(n_own, dtype=np.int32)
    beta_idx = np.empty((n_own, n_beta), dtype=np.int32)
    l_idx = np.empty((n_own, n_beta), dtype=np.int32)
    m_idx = np.empty((n_own, n_beta), dtype=np.int32)
    cil = np.empty((n_own, n_beta), dtype=np.complex128)
    for i, a in enumerate(atom_list):
        if a is None or int(a) < 0:
            first = 0
            rows = np.empty(0, dtype=np.int64)
        else:
            first = int(a)
            if first >= n_atoms:
                raise IndexError(
                    f"atom index {first} out of range for VNLSetup with {n_atoms} atoms")
            rows = np.flatnonzero(owner == first)
        live = np.arange(n_beta) < len(rows)
        at = (np.zeros(n_beta, dtype=np.int64) if len(rows) == 0
              else np.pad(rows, (0, n_beta - len(rows)), mode="edge"))
        firsts[i] = first
        beta_idx[i] = row_beta_np[at]
        l_idx[i] = row_l_np[at]
        m_idx[i] = row_m_np[at]
        cil[i] = row_cil_np[at] * live

    eigts_half = tuple(int(x) for x in setup.eigts_half)
    use_eigts = bool(np.all(np.abs(g_np) <= np.asarray(eigts_half)))
    g_dev = (G_int.astype(jnp.int32) if isinstance(G_int, jax.Array)
             else jnp.asarray(g_np, dtype=jnp.int32))
    base_args = (
        g_dev,
        setup.B_dev, setup.dq_dev, setup.G_table, ramp_dev,
        jnp.asarray(beta_idx), jnp.asarray(l_idx), jnp.asarray(m_idx),
        jnp.asarray(cil), jnp.asarray(firsts),
        setup.atom_tau, setup.eigts_x, setup.eigts_y, setup.eigts_z,
    )
    prog = _assemble_atom_projectors_g_program(
        int(setup.l_max), eigts_half,
        has_taper=has_taper, with_inv_err=with_inv, use_eigts=use_eigts,
    )
    if with_inv:
        return prog(*base_args, partner_dev)
    return prog(*base_args)


_SYM_A = (0, 0, 0, 1, 1, 2)
_SYM_B = (0, 1, 2, 1, 2, 2)
_SYM_UNPACK = ((0, 1, 2), (1, 3, 4), (2, 4, 5))


def _atom_independent_gs_derivatives(
    G_chunk, k_crys, setup: VNLSetup, *, derivative_order: int,
):
    """Precompute atom-independent radial & solid-harmonic derivatives for one G chunk."""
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
    d2S = jnp.moveaxis(
        jax.jacfwd(
            lambda shift: _all_solid_harmonics_and_grad(
                K_cart + shift[None, :], l_max=l_max)[1]
        )(zero3),
        -1, 1,
    )                                                    # (3, 3, l_max+1, 2*l_max+1, g)
    return (K_crys, G0, dG, d2G, S0, dS, d2S)


def _form_factor_derivatives(gs_chunk, row_beta, row_l, row_m, *, derivative_order: int):
    """Stack real atom-independent form-factor derivatives ``(D, R, g)``.

    ``D = 1`` (``[F]``), ``4`` (``[F, dF_0..2]``), or ``10`` (``[F, dF_0..2,
    d2F_sym_0..5]`` in upper-triangular ``(00,01,02,11,12,22)`` order).
    """
    order = int(derivative_order)
    if order == 0:
        _, G0, S0 = gs_chunk
        return (G0[row_beta] * S0[row_l, row_m])[None, :, :]
    if order == 1:
        _, G0, dG, S0, dS = gs_chunk
        Gr, dGr = G0[row_beta], dG[:, row_beta]
        Sr, dSr = S0[row_l, row_m], dS[:, row_l, row_m]
        F = Gr * Sr
        dF = dGr * Sr[None] + Gr[None] * dSr
        return jnp.concatenate([F[None], dF], axis=0)
    _, G0, dG, d2G, S0, dS, d2S = gs_chunk
    Gr, dGr, d2Gr = G0[row_beta], dG[:, row_beta], d2G[_SYM_A, _SYM_B][:, row_beta]
    Sr, dSr, d2Sr = S0[row_l, row_m], dS[:, row_l, row_m], d2S[_SYM_A, _SYM_B][:, row_l, row_m]
    F = Gr * Sr
    dF = dGr * Sr[None] + Gr[None] * dSr
    d2F = (
        d2Gr * Sr[None]
        + dGr[_SYM_A, :] * dSr[_SYM_B, :]
        + dGr[_SYM_B, :] * dSr[_SYM_A, :]
        + Gr[None] * d2Sr
    )
    return jnp.concatenate([F[None], dF, d2F], axis=0)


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
    F_all = _form_factor_derivatives(
        gs, row_beta_idx, row_l, row_m, derivative_order=order)
    K_crys = gs[0]
    phase = jnp.exp(-2j * jnp.pi * (K_crys @ row_tau.T)).T
    mask = (row_mask[:, None].astype(phase.real.dtype)
            * g_mask[None, :].astype(phase.real.dtype))
    row_cil = setup.prefactor_dev * (1j) ** row_l
    pref_phase = row_cil[:, None] * phase * mask
    Z = pref_phase * F_all[0]
    if order == 0:
        return (Z,)
    phi = (-2j * jnp.pi) * (row_tau @ setup.Binv_dev.T).T[:, :, None]  # (3, R, 1)
    F, dF = F_all[0], F_all[1:4]
    dZ = pref_phase[None] * (dF + phi * F[None])
    if order == 1:
        return (Z, dZ)
    d2F = F_all[4:10]
    d2Z_sym = pref_phase[None] * (
        d2F
        + phi[_SYM_A, :] * dF[_SYM_B, :]
        + phi[_SYM_B, :] * dF[_SYM_A, :]
        + (phi[_SYM_A, :] * phi[_SYM_B, :]) * F[None]
    )
    return (Z, dZ, d2Z_sym[jnp.asarray(_SYM_UNPACK)])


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
        start, stop, ich = int(raw_block[0]), int(raw_block[1]), int(raw_block[2])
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
    return tuple(normalized)


def _expand_vnl_derivatives_from_coupled(B, EC, *, order: int, nband: int):
    """Re-expand ``[value]`` / ``[gamma]`` / ``[gamma, contact_sym]`` via fat ZGEMMs."""
    g = int(B.shape[-1])
    if order == 0:
        return (jax.lax.dot_general(
            EC[0], B[0], (((0,), (0,)), ((), ()))).reshape(nband, 2, g),)
    if order == 1:
        t1 = jnp.swapaxes(jax.lax.dot_general(
            EC[0], B[1:4], (((0,), (1,)), ((), ()))), 0, 1)
        t2 = jax.lax.dot_general(EC[1:4], B[0], (((1,), (0,)), ((), ())))
        return ((t1 + t2).reshape(3, nband, 2, g),)
    m_ec = jnp.swapaxes(jax.lax.dot_general(
        EC[0], B[1:10], (((0,), (1,)), ((), ()))), 0, 1)
    m_z = jax.lax.dot_general(EC[1:10], B[0], (((1,), (0,)), ((), ())))
    x = jnp.transpose(jax.lax.dot_general(
        EC[1:4], B[1:4], (((1,), (1,)), ((), ()))), (2, 0, 1, 3))
    x_sym = x[_SYM_A, _SYM_B] + x[_SYM_B, _SYM_A]
    return (
        (m_ec[:3] + m_z[:3]).reshape(3, nband, 2, g),
        (m_ec[3:9] + m_z[3:9] + x_sym).reshape(6, nband, 2, g),
    )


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
    projector_row_chunk: int = 512,
    g_chunk: int | None = None,
) -> VNLGaugeKetDerivatives:
    r"""Bounded fat-block source-coefficient / target-expansion V_NL derivative owner.

    Groups same-channel atoms into fat projector blocks (``R ~ 256-512``,
    bounded by ``TILE_BYTES``), evaluates separable 1D ``eigts1/2/3`` atomic
    phases via :func:`_atom_phase_factors`, omits the identically-canceling
    atom-diagonal ``-2πi τ Z`` phase derivative (exact at orders 0, 1, and 2),
    packs the 6 symmetric Hessian components into one fused ZGEMM, and reuses
    ``[Z, dZ, d2Z]`` without recomputation whenever the G carrier fits one tile.
    """
    from runtime.tiles import TILE_BYTES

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
            or setup.row_m is None or setup.row_tau is None):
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
    if g_chunk is not None and int(g_chunk) <= 0:
        raise ValueError("g_chunk must be positive")

    nband, nG_source = int(psi.shape[0]), int(psi.shape[-1])
    nG_target = int(G_target.shape[0])
    row_blocks = _coupled_projector_row_blocks(setup, int(projector_row_chunk))
    if not row_blocks:
        return VNLGaugeKetDerivatives(
            gamma_cart_ket=(jnp.zeros((3, nband, 2, nG_target), dtype=psi.dtype)
                            if order >= 1 else None),
            lambda_cart_ket=(jnp.zeros((3, 3, nband, 2, nG_target), dtype=psi.dtype)
                             if order >= 2 else None),
            value_ket=(jnp.zeros((nband, 2, nG_target), dtype=psi.dtype)
                       if order == 0 else None))

    D = (1, 4, 10)[order]
    max_ch_R = max(stop - start for start, stop, _ in row_blocks)
    tile_half = max(int(TILE_BYTES) // 2, 1 << 20)
    nG_max = max(nG_source, nG_target, 1)
    if g_chunk is None:
        fit_R = tile_half // (16 * D * nG_max)
        if fit_R >= max(256, max_ch_R):
            fat_row_cap = min(int(projector_row_chunk), max(max_ch_R, min(512, fit_R)))
            gstep = nG_max
        else:
            fat_row_cap = min(int(projector_row_chunk), max(max_ch_R, 256))
            gstep = max(64, min(nG_max, tile_half // max(16 * D * fat_row_cap, 1)))
    else:
        gstep = int(g_chunk)
        fit_R = tile_half // max(16 * D * gstep, 1)
        fat_row_cap = min(int(projector_row_chunk), max(max_ch_R, min(512, fit_R)))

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

    same_g = G_source_int is G_target_int
    same_masked_carrier = same_g and (g_mask_source is g_mask_target)

    def _precompute_gs(G_part):
        return _atom_independent_gs_derivatives(
            G_part, k_crys, setup, derivative_order=order)

    if source_chunks == 1:
        src_gs_chunks = jax.tree_util.tree_map(
            lambda a: a[None], _precompute_gs(G_source_chunks[0]))
    else:
        src_gs_chunks = jax.lax.map(_precompute_gs, G_source_chunks)
    if same_g:
        tgt_gs_chunks = src_gs_chunks
    elif target_chunks == 1:
        tgt_gs_chunks = jax.tree_util.tree_map(
            lambda a: a[None], _precompute_gs(G_target_chunks[0]))
    else:
        tgt_gs_chunks = jax.lax.map(_precompute_gs, G_target_chunks)

    # Group validated atom-blocks by species/angular channel for fat-block GEMMs.
    by_channel: dict[int, list[tuple[int, int]]] = {}
    for start, stop, ich in row_blocks:
        by_channel.setdefault(ich, []).append((start, stop))

    V = nband * 2
    totals = (
        jnp.zeros((nband, 2, target_carrier), dtype=psi.dtype) if order == 0
        else jnp.zeros((3, nband, 2, target_carrier), dtype=psi.dtype),
    )
    if order >= 2:
        totals = totals + (
            jnp.zeros((6, nband, 2, target_carrier), dtype=psi.dtype),)

    def _stitch_chunks(chunks):
        # chunks: (n_tgt, *lead, nband, 2, gstep) -> (*lead, nband, 2, target_carrier)
        lead = chunks.shape[1:-3]
        perm = tuple(range(1, 1 + len(lead) + 2)) + (0, 1 + len(lead) + 2)
        return jnp.transpose(chunks, perm).reshape(*lead, nband, 2, target_carrier)

    for ich, spans in by_channel.items():
        R_ch = int(setup.channels[ich].R)
        E_ch = jnp.asarray(setup.channels[ich].E[:2, :2], dtype=jnp.complex128)
        if E_ch.shape != (2, 2, R_ch, R_ch):
            raise ValueError(
                "GATE EM-VERTEX-VNL-E-PROVENANCE: ChannelMeta.E.shape got: "
                f"{E_ch.shape} for channel={ich}; want: (2, 2, {R_ch}, {R_ch}); "
                "why: Pauli spin and projector-row axes must match the "
                "authenticated channel metadata.")

        s0, e0 = spans[0]
        ch_beta = setup.row_beta_idx[s0:e0]
        ch_l = setup.row_l[s0:e0]
        ch_m = setup.row_m[s0:e0]
        ch_cil = setup.row_cil[s0:e0]  # (R_ch,)

        def _ch_form(gs_part):
            return (
                _form_factor_derivatives(
                    gs_part, ch_beta, ch_l, ch_m, derivative_order=order)
                * ch_cil[None, :, None]
            )

        if source_chunks == 1:
            src_F_chunks = _ch_form(jax.tree_util.tree_map(lambda a: a[0], src_gs_chunks))[None]
        else:
            src_F_chunks = jax.lax.map(_ch_form, src_gs_chunks)
        if same_g:
            tgt_F_chunks = src_F_chunks
        elif target_chunks == 1:
            tgt_F_chunks = _ch_form(jax.tree_util.tree_map(lambda a: a[0], tgt_gs_chunks))[None]
        else:
            tgt_F_chunks = jax.lax.map(_ch_form, tgt_gs_chunks)

        n_atoms_ch = len(spans)
        atoms_per_blk = max(1, min(n_atoms_ch, fat_row_cap // R_ch))
        n_fat = (n_atoms_ch + atoms_per_blk - 1) // atoms_per_blk
        pad_a = n_fat * atoms_per_blk - n_atoms_ch
        R_fat = atoms_per_blk * R_ch

        atom_ids = setup.row_atom_idx[jnp.asarray([s for s, _ in spans], dtype=jnp.int32)]
        atom_mask = jnp.ones((n_atoms_ch,), dtype=jnp.float64)
        if pad_a:
            atom_ids = jnp.pad(atom_ids, (0, pad_a))
            atom_mask = jnp.pad(atom_mask, (0, pad_a))
        blk_atom_ids = atom_ids.reshape(n_fat, atoms_per_blk)
        blk_atom_mask = atom_mask.reshape(n_fat, atoms_per_blk)

        def _fat_chunk_step(acc, blk_spec):
            a_ids, a_mask = blk_spec
            tau_c = setup.atom_tau[a_ids]
            ex_c = setup.eigts_x[a_ids]
            ey_c = setup.eigts_y[a_ids]
            ez_c = setup.eigts_z[a_ids]

            def _build_B(G_part, K_crys, F_part, mask_part):
                phase = _atom_phase_factors(
                    k_crys, G_part, K_crys, tau_c, ex_c, ey_c, ez_c,
                    eigts_half=setup.eigts_half)
                w = phase * (a_mask[:, None] * mask_part[None, :])
                return (w[None, :, None, :] * F_part[:, None, :, :]).reshape(D, R_fat, gstep)

            if same_masked_carrier and source_chunks == 1:
                B = _build_B(
                    G_source_chunks[0], src_gs_chunks[0][0],
                    src_F_chunks[0], mask_source_chunks[0])
                C = jax.lax.dot_general(
                    jnp.conj(B.reshape(D * R_fat, gstep)),
                    psi_chunks[0].reshape(V, gstep),
                    (((1,), (1,)), ((), ())),
                ).reshape(D, atoms_per_blk, R_ch, nband, 2)
                EC = jnp.einsum(
                    "stRQ,daQnt->daRns", E_ch, C, optimize=True).reshape(D, R_fat, V)
                out = _expand_vnl_derivatives_from_coupled(
                    B, EC, order=order, nband=nband)
                return tuple(t + o for t, o in zip(acc, out)), None

            def _coeff_step(C_acc, xs):
                psi_part, G_part, K_part, F_part, m_part = xs
                B = _build_B(G_part, K_part, F_part, m_part)
                part = jax.lax.dot_general(
                    jnp.conj(B.reshape(D * R_fat, gstep)),
                    psi_part.reshape(V, gstep),
                    (((1,), (1,)), ((), ())),
                ).reshape(D, atoms_per_blk, R_ch, nband, 2)
                return C_acc + part, None

            C_zero = jnp.zeros((D, atoms_per_blk, R_ch, nband, 2), dtype=psi.dtype)
            C, _ = jax.lax.scan(
                _coeff_step, C_zero,
                (psi_chunks, G_source_chunks, src_gs_chunks[0],
                 src_F_chunks, mask_source_chunks),
                unroll=1)
            EC = jnp.einsum(
                "stRQ,daQnt->daRns", E_ch, C, optimize=True).reshape(D, R_fat, V)

            def _expand_step(carry, xs):
                G_part, K_part, F_part, m_part = xs
                B = _build_B(G_part, K_part, F_part, m_part)
                return carry, _expand_vnl_derivatives_from_coupled(
                    B, EC, order=order, nband=nband)

            _, out_chunks = jax.lax.scan(
                _expand_step, None,
                (G_target_chunks, tgt_gs_chunks[0], tgt_F_chunks, mask_target_chunks),
                unroll=1)
            return tuple(t + _stitch_chunks(c) for t, c in zip(acc, out_chunks)), None

        if n_fat == 1:
            totals, _ = _fat_chunk_step(totals, (blk_atom_ids[0], blk_atom_mask[0]))
        else:
            totals, _ = jax.lax.scan(
                _fat_chunk_step, totals, (blk_atom_ids, blk_atom_mask), unroll=1)

    return VNLGaugeKetDerivatives(
        gamma_cart_ket=(totals[0][..., :nG_target] if order >= 1 else None),
        lambda_cart_ket=(totals[1][jnp.asarray(_SYM_UNPACK)][..., :nG_target]
                         if order >= 2 else None),
        value_ket=(totals[0][..., :nG_target] if order == 0 else None))


def apply_uniform_vnl_derivatives_to_ket(
    psi_G,
    G_int,
    k_crys,
    setup: VNLSetup,
    g_mask,
    *,
    projector_row_chunk: int = 512,
    g_chunk: int | None = None,
    compute_contact: bool = True,
) -> VNLGaugeKetDerivatives:
    r"""Apply uniform VNL Gamma/Lambda through the shared bounded core.

    Uniform response supplies the same source/target G carrier; there is no
    second projector, coefficient, or re-expansion implementation.
    """
    return _apply_vnl_derivatives_between_g_carriers(
        psi_G, G_int, G_int, k_crys, setup, g_mask, g_mask,
        derivative_order=(2 if bool(compute_contact) else 1),
        projector_row_chunk=int(projector_row_chunk),
        g_chunk=(None if g_chunk is None else int(g_chunk)))


# ---------------------------------------------------------------------------
# Core operators — transpose-free, fused ZGEMMs, Hermitian velocity
# ---------------------------------------------------------------------------

def _apply_vnl_impl(psi_G, Z, coupling):
    """Transpose-free ``V_NL |psi> = Z E Z† |psi>`` keeping ``(nb, ns)`` contiguous."""
    nv, ns, nG = int(psi_G.shape[0]), int(psi_G.shape[1]), int(psi_G.shape[2])
    R = int(Z.shape[0])
    if R == 0 or nv == 0 or nG == 0:
        return jnp.zeros_like(psi_G)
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


#: Projector block size for chunked ``[Z, dZ]`` assembly + projection.
#: Above this threshold (e.g. 192-atom supercells with ``total_R = 2176..3456``),
#: projector assembly and ``psi_G`` contraction loop over ``R_chunk`` blocks so
#: peak HBM stays O(R_chunk * nG) instead of materializing full ``(4, total_R, nG)``.
_VNL_PROJ_CHUNK = 512
_VNL_SLAB_MAX_BYTES = 256 << 20


def _effective_vnl_r_chunk(r_chunk: int, n_comp: int, nG: int, ns: int, nb: int,
                           itemsize: int) -> int:
    """Bound transient ``(n_comp, r_chunk, nG)`` + ``(n_comp, r_chunk, ns, nb)`` slab <= 256 MiB."""
    from runtime.tiles import tile_units
    per_r = max(1, int(n_comp) * (int(nG) + int(ns) * int(nb)) * max(1, int(itemsize)))
    return tile_units(per_r, max(1, int(r_chunk)), cap_bytes=_VNL_SLAB_MAX_BYTES)


@functools.partial(
    jax.jit,
    static_argnames=('l_max', 'eigts_half', 'compute_dZ', 'include_phase_deriv', 'r_chunk', 'total_R'),
)
def _project_chunked_jit(
    psi_G, kvec, Gk_int, B, dq, G_table, Gp_table,
    row_beta_idx, row_l, row_m, row_atom_idx, row_cil,
    atom_tau, atom_tau_cart, eigts_x, eigts_y, eigts_z,
    *, l_max: int, eigts_half: tuple[int, int, int],
    compute_dZ: bool, include_phase_deriv: bool = False,
    r_chunk: int = _VNL_PROJ_CHUNK, total_R: int,
):
    """Chunked ``Z† psi_G`` or ``[Z, dZ]† psi_G`` bounded to ``r_chunk`` projector rows."""
    nb, ns, nG = int(psi_G.shape[0]), int(psi_G.shape[1]), int(psi_G.shape[2])
    K_crys = Gk_int.astype(jnp.float64) + kvec[None, :]
    K_cart = K_crys @ B
    phase_atom = _atom_phase_factors(
        kvec, Gk_int, K_crys, atom_tau, eigts_x, eigts_y, eigts_z, eigts_half=eigts_half)
    if compute_dZ:
        q2 = jnp.sum(K_cart * K_cart, axis=1)
        nonzero = q2 > 0.0
        q_safe = jnp.sqrt(jnp.where(nonzero, q2, 1.0))
        q = jnp.where(nonzero, q_safe, 0.0)
        K_over_q = jnp.where(nonzero[:, None], K_cart / q_safe[:, None], 0.0)
        G_all, Gp_all = _table_interp_pair(q, dq, G_table, Gp_table)
        S_all, dS_all = _all_solid_harmonics_and_grad(K_cart, l_max=l_max)
    else:
        G_all = _reduced_radial_values_on_cart(K_cart, dq, G_table, deriv_table=Gp_table)
        S_all = _all_solid_harmonics(K_cart, l_max=l_max)

    psi_2d, R_tot = psi_G.reshape(nb * ns, nG), int(total_R)
    chunk_R = min(R_tot, max(1, int(r_chunk)))
    n_blocks = (R_tot + chunk_R - 1) // chunk_R
    acc_init = jnp.zeros(((4, R_tot, ns, nb) if compute_dZ else (R_tot, ns, nb)), dtype=psi_G.dtype)

    def _block(bi, acc):
        r0 = jnp.minimum(bi * chunk_R, R_tot - chunk_R)
        rb, rl, rm, ra, rc = (
            jax.lax.dynamic_slice_in_dim(a, r0, chunk_R, axis=0)
            for a in (row_beta_idx, row_l, row_m, row_atom_idx, row_cil)
        )
        G_r, S_r, pref_phase_r = G_all[rb], S_all[rl, rm], rc[:, None] * phase_atom[ra]
        Z_c = pref_phase_r * (G_r * S_r)
        if compute_dZ:
            dZ_c = pref_phase_r[None] * (
                (Gp_all[rb] * S_r)[None] * K_over_q.T[:, None, :] + G_r[None] * dS_all[:, rl, rm]
            )
            if include_phase_deriv:
                dZ_c = dZ_c + (-2j * jnp.pi) * atom_tau_cart[ra].T[:, :, None] * Z_c[None]
            proj_c = jax.lax.dot_general(
                jnp.conj(jnp.concatenate([Z_c[None], dZ_c], axis=0).reshape(4 * chunk_R, nG)),
                psi_2d, (((1,), (1,)), ((), ())),
            ).reshape(4, chunk_R, nb, ns)
            proj_c = proj_c.reshape(4, chunk_R, ns, nb) if ns == 1 else jnp.swapaxes(proj_c, -2, -1)
            return jax.lax.dynamic_update_slice_in_dim(acc, proj_c, r0, axis=1)
        proj_c = jax.lax.dot_general(jnp.conj(Z_c), psi_2d, (((1,), (1,)), ((), ()))).reshape(chunk_R, nb, ns)
        proj_c = proj_c.reshape(chunk_R, ns, nb) if ns == 1 else jnp.swapaxes(proj_c, -2, -1)
        return jax.lax.dynamic_update_slice_in_dim(acc, proj_c, r0, axis=0)

    return jax.lax.fori_loop(0, n_blocks, _block, acc_init)


def _projector_coefficients_chunked_impl(
    psi_G, kvec, Gk_int, setup: VNLSetup,
    *, compute_dZ: bool, r_chunk: int = _VNL_PROJ_CHUNK, include_phase_deriv: bool = False,
):
    if compute_dZ and setup.Gp_table is None:
        raise ValueError(
            "VNLSetup was built with derivatives=False (Gp_table is None); "
            "rebuild with derivatives=True to compute dZ")
    nb, ns, nG = int(psi_G.shape[0]), int(psi_G.shape[1]), int(psi_G.shape[2])
    total_R = int(setup.total_R)
    if not setup.channels or total_R == 0:
        return jnp.zeros(((4, 0, ns, nb) if compute_dZ else (0, ns, nb)), dtype=psi_G.dtype)
    eff_r_chunk = _effective_vnl_r_chunk(
        int(r_chunk), 4 if compute_dZ else 1, nG, ns, nb, int(jnp.dtype(psi_G.dtype).itemsize))
    if total_R <= eff_r_chunk:
        kdata = build_vnl_kdata_traced(
            kvec, Gk_int, setup, compute_dZ=compute_dZ, include_phase_deriv=include_phase_deriv)
        return projector_coefficients_stacked(psi_G, kdata.Z_dZ) if compute_dZ else projector_coefficients(psi_G, kdata.Z)[0]
    return _project_chunked_jit(
        psi_G, jnp.asarray(kvec, dtype=jnp.float64), jnp.asarray(Gk_int, dtype=jnp.int32),
        setup.B_dev, setup.dq_dev, setup.G_table, setup.Gp_table,
        setup.row_beta_idx, setup.row_l, setup.row_m, setup.row_atom_idx, setup.row_cil,
        setup.atom_tau, setup.atom_tau_cart if compute_dZ else None,
        setup.eigts_x, setup.eigts_y, setup.eigts_z,
        l_max=int(setup.l_max), eigts_half=setup.eigts_half,
        compute_dZ=compute_dZ, include_phase_deriv=bool(include_phase_deriv),
        r_chunk=int(eff_r_chunk), total_R=total_R,
    )


def projector_coefficients_stacked_chunked(
    psi_G, kvec, Gk_int, setup: VNLSetup, *, r_chunk: int = _VNL_PROJ_CHUNK, include_phase_deriv: bool = False,
):
    """Project ``[Z, dZ]† psi_G`` -> ``(4, total_R, ns, nb)`` without full ``Z_dZ`` peak."""
    return _projector_coefficients_chunked_impl(
        psi_G, kvec, Gk_int, setup, compute_dZ=True, r_chunk=r_chunk, include_phase_deriv=include_phase_deriv)


def projector_coefficients_chunked(
    psi_G, kvec, Gk_int, setup: VNLSetup, *, r_chunk: int = _VNL_PROJ_CHUNK,
):
    """Project ``Z† psi_G`` -> ``(total_R, ns, nb)`` with bounded ``r_chunk`` peak."""
    return _projector_coefficients_chunked_impl(psi_G, kvec, Gk_int, setup, compute_dZ=False, r_chunk=r_chunk)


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


# ---------------------------------------------------------------------------
# Canonical Separable Streaming Nonlocal-Projector Backend (VNLStreamingPack)
# ---------------------------------------------------------------------------

_VNL_STREAM_CAP_BYTES = 128 << 20
_VNL_STREAM_CAP_LARGE_BYTES = 512 << 20


def _quantize_vnl_stream_cap_bytes(
    *,
    budget_bytes: float | int | None = None,
    room_bytes: float | int | None = None,
) -> int:
    """Quantize streaming VNL scratch cap strictly to ``{128 MiB, 512 MiB}``."""
    avail = room_bytes
    if avail is None:
        from lxkit import memory
        avail = memory.room_or_none(bucketed=True)
    if avail is None:
        avail = budget_bytes
    if avail is not None and float(avail) >= float(4 << 30):
        return _VNL_STREAM_CAP_LARGE_BYTES
    return _VNL_STREAM_CAP_BYTES


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=(
        "atom_ids", "atom_tau", "eigts_x", "eigts_y", "eigts_z",
        "proj_beta_idx", "proj_l", "proj_m", "fast_mats", "diag_real_all",
    ),
    meta_fields=("n_atoms", "n_proj", "channel_spans", "channel_kinds", "channel_dims"),
)
@dataclass(frozen=True)
class VNLSpeciesPack:
    """Compact per-species projector & coupling pack inside :class:`VNLStreamingPack`."""

    atom_ids: jax.Array                     # (n_atoms,) int32 — global unique atom index
    atom_tau: jax.Array                     # (n_atoms, 3) float64 — crystal positions
    eigts_x: jax.Array                      # (n_atoms, 2*Mx+1) complex128
    eigts_y: jax.Array                      # (n_atoms, 2*My+1) complex128
    eigts_z: jax.Array                      # (n_atoms, 2*Mz+1) complex128
    proj_beta_idx: jax.Array                # (n_proj,) int32 — row into pack.G_table
    proj_l: jax.Array                       # (n_proj,) int32 — angular momentum l
    proj_m: jax.Array                       # (n_proj,) int32 — magnetic index m in 0..2l
    fast_mats: tuple[jax.Array, ...]        # one CompactVNLCoupling fast_mat per channel
    diag_real_all: jax.Array | None         # (n_proj, nspinor) float64 if all channels diag_real
    n_atoms: int
    n_proj: int
    channel_spans: tuple[tuple[int, int], ...]
    channel_kinds: tuple[str, ...]
    channel_dims: tuple[tuple[int, int, int], ...]


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=("B", "dq", "prefactor_sq", "G_table", "Gp_table", "species"),
    meta_fields=(
        "l_max", "nspinor", "n_atoms", "total_R",
        "eigts_half", "has_derivs", "is_hermitian", "use_eigts",
    ),
)
@dataclass(frozen=True)
class VNLStreamingPack:
    """Compact replicated JAX pytree for matrix-free streaming ``V_NL`` operators."""

    B: jax.Array                            # (3, 3) float64 — crystal -> Cartesian
    dq: jax.Array                           # () float64 — radial table spacing
    prefactor_sq: jax.Array                 # () float64 — (4*pi)^2 / cell_volume
    G_table: jax.Array                      # (total_nbeta, n_q) float64
    Gp_table: jax.Array | None              # (total_nbeta, n_q) float64 or None
    species: tuple[VNLSpeciesPack, ...]
    l_max: int
    nspinor: int
    n_atoms: int
    total_R: int
    eigts_half: tuple[int, int, int]
    has_derivs: bool
    is_hermitian: bool = True
    use_eigts: bool | None = None


def _normalize_grid_max(grid_max) -> tuple[int, int, int]:
    """Normalize ``grid_max`` (int or 3-sequence) into a non-negative 3-tuple."""
    if isinstance(grid_max, (int, np.integer)):
        m = max(0, int(grid_max))
        return (m, m, m)
    vals = tuple(int(v) for v in grid_max)
    if len(vals) != 3 or any(v < 0 for v in vals):
        raise ValueError(f"grid_max must be a non-negative int or 3-sequence; got {grid_max!r}")
    return vals


def build_vnl_streaming_pack(
    setup: VNLSetup,
    *,
    mesh=None,
    grid_max=None,
    g_int=None,
    use_eigts: bool | None = None,
) -> VNLStreamingPack:
    """Build a compact replicated :class:`VNLStreamingPack` from ``setup``.

    Groups channels sharing the exact same ordered unique-atom set into per-species packs,
    places dynamic leaves as replicated ``P()`` when ``mesh`` is provided, and host-verifies
    ``use_eigts`` when ``g_int`` is supplied (compiling away ``lax.cond`` in all kernels).
    """
    ns, l_max, total_R = int(setup.nspinor), int(setup.l_max), int(setup.total_R)
    B_np = np.asarray(setup.B, dtype=np.float64)
    dq_val, pref_sq_val = np.float64(setup.dq), np.float64(float(setup.prefactor) ** 2)
    has_derivs = setup.Gp_table is not None

    g_np = None if g_int is None else np.asarray(g_int, dtype=np.int64)
    if grid_max is None and g_np is not None:
        grid_max = (
            tuple(int(m) for m in np.max(np.abs(g_np), axis=tuple(range(g_np.ndim - 1))))
            if g_np.size > 0 else (0, 0, 0)
        )

    if mesh is not None:
        from jax.sharding import NamedSharding, PartitionSpec as P
        from lxkit import device_put_process_local
        rep_sharding = NamedSharding(mesh, P())

        def _place(arr, *, dtype=None):
            if arr is None:
                return None
            if isinstance(arr, jax.Array):
                if dtype is not None and arr.dtype != dtype:
                    arr = arr.astype(dtype)
                sh = getattr(arr, "sharding", None)
                if isinstance(sh, NamedSharding) and sh.mesh == mesh and sh.is_fully_replicated:
                    return arr
                return device_put_process_local(arr, rep_sharding)
            return device_put_process_local(
                np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr), rep_sharding)
    else:
        def _place(arr, *, dtype=None):
            if arr is None:
                return None
            return jnp.asarray(arr, dtype=dtype) if dtype is not None else jnp.asarray(arr)

    empty = (not setup.channels or total_R == 0)
    setup_half = tuple(int(v) for v in setup.eigts_half) if setup.eigts_half is not None else None
    if grid_max is not None:
        half = _normalize_grid_max(grid_max)
    elif empty:
        half = (0, 0, 0)
    else:
        half = setup_half if setup_half is not None else (8, 8, 8)

    if g_np is not None:
        g_fits = True if g_np.size == 0 else bool(np.all(np.abs(g_np) <= np.asarray(half, dtype=np.int64)))
        if (not empty) and use_eigts is True and not g_fits:
            raise ValueError(
                f"build_vnl_streaming_pack: use_eigts=True requested but max(|g_int|) exceeds eigts_half={half}")
        resolved_eigts = g_fits if use_eigts is None else bool(use_eigts)
    else:
        resolved_eigts = None if use_eigts is None else bool(use_eigts)

    if empty:
        g_tab = setup.G_table if setup.G_table is not None else np.zeros((0, 0), dtype=np.float64)
        n_atoms = int(setup.atom_tau.shape[0]) if setup.atom_tau is not None else 0
        species_packs: tuple[VNLSpeciesPack, ...] = ()
        is_hermitian = True
    else:
        coupling = setup.E_compact if setup.E_compact is not None else compact_vnl_coupling(setup)
        blocks = _coupled_projector_row_blocks(setup, max((int(ch.R) for ch in setup.channels), default=1))
        row_beta_np = np.asarray(setup.row_beta_idx, dtype=np.int32)
        row_l_np = np.asarray(setup.row_l, dtype=np.int32)
        row_m_np = np.asarray(setup.row_m, dtype=np.int32)
        row_atom_np = np.asarray(setup.row_atom_idx, dtype=np.int32)
        atom_tau_np = np.asarray(setup.atom_tau, dtype=np.float64)
        n_atoms = int(atom_tau_np.shape[0])
        is_hermitian = bool(coupling.is_hermitian)
        g_tab = setup.G_table

        if (setup.eigts_x is not None and setup.eigts_y is not None
                and setup.eigts_z is not None and setup_half == half):
            eigts_x_all = np.asarray(setup.eigts_x, dtype=np.complex128)
            eigts_y_all = np.asarray(setup.eigts_y, dtype=np.complex128)
            eigts_z_all = np.asarray(setup.eigts_z, dtype=np.complex128)
        else:
            axes = tuple(np.arange(-int(m_d), int(m_d) + 1, dtype=np.float64) for m_d in half)
            eigts_x_all, eigts_y_all, eigts_z_all = eigts_1d_tables(atom_tau_np, axes, xp=np)

        by_species: dict[tuple[int, ...], list[tuple]] = {}
        species_order: list[tuple[int, ...]] = []
        ci = 0
        for ich, _ch in enumerate(setup.channels):
            ch_rows = [(s, e) for s, e, channel in blocks if channel == ich]
            if not ch_rows:
                continue
            atom_ids_tuple = tuple(int(row_atom_np[s]) for s, _ in ch_rows)
            s0, e0 = ch_rows[0]
            _nat_c, nbeta, msize, R_ch = coupling.dims[ci]
            if atom_ids_tuple not in by_species:
                by_species[atom_ids_tuple] = []
                species_order.append(atom_ids_tuple)
            by_species[atom_ids_tuple].append((
                row_beta_np[s0:e0].copy(), row_l_np[s0:e0].copy(), row_m_np[s0:e0].copy(),
                np.asarray(coupling.fast_mats[ci]), str(coupling.kinds[ci]),
                (int(nbeta), int(msize), int(R_ch)),
            ))
            ci += 1

        built_sp: list[VNLSpeciesPack] = []
        for atom_ids_tuple in species_order:
            entries = by_species[atom_ids_tuple]
            a_ids_sp = np.asarray(atom_ids_tuple, dtype=np.int32)
            spans, cursor = [], 0
            for e in entries:
                spans.append((cursor, cursor + e[5][2]))
                cursor += e[5][2]
            all_diag_real = all(e[4] == "diag_real" for e in entries)
            built_sp.append(VNLSpeciesPack(
                atom_ids=_place(a_ids_sp, dtype=jnp.int32),
                atom_tau=_place(np.ascontiguousarray(atom_tau_np[a_ids_sp], dtype=np.float64), dtype=jnp.float64),
                eigts_x=_place(np.ascontiguousarray(eigts_x_all[a_ids_sp], dtype=np.complex128), dtype=jnp.complex128),
                eigts_y=_place(np.ascontiguousarray(eigts_y_all[a_ids_sp], dtype=np.complex128), dtype=jnp.complex128),
                eigts_z=_place(np.ascontiguousarray(eigts_z_all[a_ids_sp], dtype=np.complex128), dtype=jnp.complex128),
                proj_beta_idx=_place(np.concatenate([e[0] for e in entries]), dtype=jnp.int32),
                proj_l=_place(np.concatenate([e[1] for e in entries]), dtype=jnp.int32),
                proj_m=_place(np.concatenate([e[2] for e in entries]), dtype=jnp.int32),
                fast_mats=tuple(_place(e[3]) for e in entries),
                diag_real_all=(
                    _place(np.concatenate([np.asarray(e[3], dtype=np.float64) for e in entries], axis=0), dtype=jnp.float64)
                    if (all_diag_real and cursor > 0) else None
                ),
                n_atoms=int(a_ids_sp.shape[0]),
                n_proj=int(cursor),
                channel_spans=tuple(spans),
                channel_kinds=tuple(e[4] for e in entries),
                channel_dims=tuple(e[5] for e in entries),
            ))
        species_packs = tuple(built_sp)

    return VNLStreamingPack(
        B=_place(B_np, dtype=jnp.float64),
        dq=_place(dq_val, dtype=jnp.float64),
        prefactor_sq=_place(pref_sq_val, dtype=jnp.float64),
        G_table=_place(g_tab, dtype=jnp.float64),
        Gp_table=_place(setup.Gp_table, dtype=jnp.float64) if has_derivs else None,
        species=species_packs,
        l_max=l_max,
        nspinor=ns,
        n_atoms=n_atoms,
        total_R=total_R,
        eigts_half=half,
        has_derivs=has_derivs,
        is_hermitian=is_hermitian,
        use_eigts=resolved_eigts,
    )


def _apply_species_coupling_rns(
    coeff: jax.Array,
    sp: VNLSpeciesPack,
    prefactor_sq: jax.Array,
) -> jax.Array:
    """Apply ``prefactor_sq * E_sp`` to ``coeff (*lead, P_sp, n_vec, n_spin)``."""
    lead, n_spin = coeff.shape[:-3], int(coeff.shape[-1])
    if sp.diag_real_all is not None:
        return coeff * (prefactor_sq * sp.diag_real_all).reshape((1,) * len(lead) + (sp.n_proj, 1, n_spin))
    parts = [
        _apply_one_channel_coupling_rns(coeff[..., c0:c1, :, :], mat, kind, nbeta, msize, r_ch)
        for mat, (c0, c1), kind, (nbeta, msize, r_ch) in zip(
            sp.fast_mats, sp.channel_spans, sp.channel_kinds, sp.channel_dims)
    ]
    return (parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-3)) * prefactor_sq


def _apply_pack_coupling_rns(coeff: jax.Array, pack: VNLStreamingPack) -> jax.Array:
    """Apply ``prefactor_sq * E`` across all species rows ``(*lead, total_R, n_vec, n_spin)``."""
    lead = coeff.shape[:-3]
    n_vec, n_spin = int(coeff.shape[-2]), int(coeff.shape[-1])
    if not pack.species or pack.total_R == 0:
        return jnp.zeros_like(coeff)
    if all(sp.diag_real_all is not None for sp in pack.species):
        diag_parts = [jnp.tile(sp.diag_real_all, (sp.n_atoms, 1)) for sp in pack.species]
        diag_all = diag_parts[0] if len(diag_parts) == 1 else jnp.concatenate(diag_parts, axis=0)
        return coeff * (pack.prefactor_sq * diag_all).reshape((1,) * len(lead) + (pack.total_R, 1, n_spin))
    parts, cursor = [], 0
    for sp in pack.species:
        span = int(sp.n_atoms) * int(sp.n_proj)
        blk = coeff[..., cursor:cursor + span, :, :].reshape(*lead, sp.n_atoms, sp.n_proj, n_vec, n_spin)
        parts.append(_apply_species_coupling_rns(blk, sp, pack.prefactor_sq).reshape(*lead, span, n_vec, n_spin))
        cursor += span
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-3)


def _pack_atom_ids_all(pack: VNLStreamingPack) -> jax.Array:
    """Per-row global atom index ``(total_R,)`` int32 matching ``build_vnl_dense_z_from_pack``."""
    if not pack.species or pack.total_R == 0:
        return jnp.zeros((0,), dtype=jnp.int32)
    parts = [jnp.repeat(sp.atom_ids, sp.n_proj) for sp in pack.species]
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)


# ---------------------------------------------------------------------------
# Shared streaming / dense-pack primitives
# ---------------------------------------------------------------------------

def _balanced_tile(total: int, raw: int) -> int:
    """Balanced ceiling tile width for ``total`` elements targeting ``raw``."""
    step = max(1, min(int(total), int(raw)))
    n_blk = (int(total) + step - 1) // step
    return (int(total) + n_blk - 1) // n_blk


def _compile_sharded(mesh, local_fn, in_specs, out_specs):
    """Compile ``local_fn`` via ``shard_map`` + ``cuda_lhs_jit`` with explicit ``out_shardings``."""
    from distrib_la import cuda_lhs_jit
    from jax.sharding import NamedSharding, PartitionSpec as P

    out_sh = (
        NamedSharding(mesh, out_specs)
        if isinstance(out_specs, P)
        else tuple(NamedSharding(mesh, s) for s in out_specs)
    )
    fn = jax.shard_map(
        local_fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False,
    )
    return cuda_lhs_jit(mesh, fn, out_shardings=out_sh)


def _resolve_live_mask(live_mask: jax.Array | None, shape: tuple[int, ...]) -> jax.Array:
    """Return ``float64`` live mask of ``shape``, defaulting to all-ones when ``None``."""
    return jnp.ones(shape, dtype=jnp.float64) if live_mask is None else jnp.asarray(live_mask, dtype=jnp.float64)


def _map_over_k(one_k_fn, G_int, k_crys, live_mask, *extra):
    """Run ``one_k_fn(G_k, k_k, m_k, *extra_k)`` directly for single-k or via ``lax.map`` for multi-k."""
    if G_int.ndim == 2:
        return one_k_fn(G_int, k_crys, live_mask, *extra)
    mask_k = _resolve_live_mask(live_mask, (int(G_int.shape[0]), int(G_int.shape[1])))
    return jax.lax.map(lambda xs: one_k_fn(*xs), (G_int, k_crys, mask_k, *extra))


def _validate_streamed_psi(
    psi_G, G_int, k_crys, live_mask, pack: VNLStreamingPack, cap_bytes: int, caller: str,
):
    """Validate and coerce inputs shared by ``apply_vnl_streamed`` & ``apply_vnl_velocity_streamed``."""
    psi = jnp.asarray(psi_G)
    if psi.ndim not in (3, 4):
        raise ValueError(f"{caller}: expected psi_G ndim 3 or 4, got shape {psi.shape}")
    if int(psi.shape[-2]) != int(pack.nspinor):
        raise ValueError(f"{caller}: spinor mismatch psi={psi.shape[-2]} vs pack={pack.nspinor}")
    return (
        psi,
        jnp.asarray(G_int, dtype=jnp.int32),
        jnp.asarray(k_crys, dtype=jnp.float64),
        None if live_mask is None else jnp.asarray(live_mask),
        max(1, int(cap_bytes)),
    )


def _moved_chunk(psi: jax.Array, K_cart_chunk: jax.Array) -> jax.Array:
    """Stack ``[psi, +i K_x psi, +i K_y psi, +i K_z psi]`` for ``(*lead, V, gstep) -> (*lead, 4, V, gstep)``."""
    lead = psi.shape[:-2]
    k_bcast = K_cart_chunk.T.reshape((1,) * len(lead) + (3, 1, K_cart_chunk.shape[0]))
    return jnp.concatenate([psi[..., None, :, :], (1.0j * psi)[..., None, :, :] * k_bcast], axis=-3)


def _force_pair_real(a0: jax.Array, da: jax.Array, b0: jax.Array, db: jax.Array) -> jax.Array:
    """Elementwise ``Re(conj(da)*b0 + conj(a0)*db)`` for ``(*lead, nb, ns)`` / ``(*lead, 3, nb, ns)``."""
    a0e, b0e = a0[..., None, :, :], b0[..., None, :, :]
    return (da.real * b0e.real + da.imag * b0e.imag) + (a0e.real * db.real + a0e.imag * db.imag)


def _chunk_g_axis(arr: jax.Array, gstep: int, axis: int = -1) -> jax.Array:
    """Pad ``arr`` along ``axis`` to a multiple of ``gstep`` and move chunks to axis 0."""
    ax = axis % arr.ndim
    n_g = int(arr.shape[ax])
    n_chunks = (n_g + gstep - 1) // gstep
    pad = n_chunks * gstep - n_g
    if pad:
        pad_w = [(0, 0)] * arr.ndim
        pad_w[ax] = (0, pad)
        arr = jnp.pad(arr, pad_w)
    reshaped = arr.reshape(*arr.shape[:ax], n_chunks, gstep, *arr.shape[ax + 1:])
    return reshaped if ax == 0 else jnp.moveaxis(reshaped, ax, 0)


def _unchunk_g_axis(chunks: jax.Array, n_G: int) -> jax.Array:
    """Flatten ``(n_g_chunks, *lead, gstep)`` back to ``(*lead, n_G)``."""
    lead = chunks.shape[1:-1]
    return jnp.moveaxis(chunks, 0, -2).reshape(*lead, int(chunks.shape[0]) * int(chunks.shape[-1]))[..., :n_G]


def _scan_atoms(step_fn, init, atom_blks, n_a_chunks: int):
    """Run ``step_fn(carry, blk)`` directly for 1 atom-block or via ``lax.scan`` for > 1."""
    if n_a_chunks == 1:
        return step_fn(init, jax.tree_util.tree_map(lambda x: x[0], atom_blks))[0]
    return jax.lax.scan(step_fn, init, atom_blks, unroll=1)[0]


def _build_phase_and_z(
    k_f64: jax.Array,
    G_c: jax.Array,
    Kc_c: jax.Array,
    blk_spec,
    m_c: jax.Array,
    F_c: jax.Array,
    pack: VNLStreamingPack,
    *,
    build_z: bool,
) -> tuple[jax.Array, jax.Array | None]:
    """Build masked atomic phases ``(a_blk, g)`` and optional ``Z_blk (D, a_blk*P_sp, g)``."""
    _a_ids, tau_c, ex_c, ey_c, ez_c, a_mask = blk_spec
    phase_w = _atom_phase_factors(
        k_f64, G_c, Kc_c, tau_c, ex_c, ey_c, ez_c,
        eigts_half=pack.eigts_half, use_eigts=pack.use_eigts,
    ) * (a_mask[:, None] * m_c[None, :])
    if not build_z:
        return phase_w, None
    D, p_sp, g_len = int(F_c.shape[0]), int(F_c.shape[1]), int(F_c.shape[2])
    return phase_w, (phase_w[None, :, None, :] * F_c[:, None, :, :]).reshape(D, int(phase_w.shape[0]) * p_sp, g_len)


def _vnl_grad_dense_chunk(
    pL: jax.Array,
    pR: jax.Array,
    z_L: jax.Array,
    z_R: jax.Array,
    K_cart: jax.Array,
    coupling,
) -> jax.Array:
    """Per-row projector force ``(R, 3)`` for one band chunk ``pL, pR (nb_c, ns, n_G)``."""
    nb_c, ns, n_G = int(pL.shape[0]), int(pL.shape[1]), int(pL.shape[2])
    v_c, R = nb_c * ns, int(z_L.shape[0])
    moved_L = _moved_chunk(pL.reshape(v_c, n_G), K_cart)
    moved_R = _moved_chunk(pR.reshape(v_c, n_G), K_cart)
    zL_conj = jnp.conj(z_L)
    zR_conj = zL_conj if z_R is z_L else jnp.conj(z_R)
    a = jax.lax.dot_general(
        zL_conj, moved_L.reshape(4 * v_c, n_G), (((1,), (1,)), ((), ())),
    ).reshape(R, 4, nb_c, ns)
    b_raw = jax.lax.dot_general(
        zR_conj, moved_R.reshape(4 * v_c, n_G), (((1,), (1,)), ((), ())),
    ).reshape(R, 4 * nb_c, ns)
    b = apply_projector_coupling_rns(b_raw, coupling).reshape(R, 4, nb_c, ns)
    return 2.0 * jnp.sum(_force_pair_real(a[:, 0], a[:, 1:4], b[:, 0], b[:, 1:4]), axis=(2, 3))


# ---------------------------------------------------------------------------
# On-demand device-only dense Z assembly & dense-pack gradient
# ---------------------------------------------------------------------------

def _assemble_dense_z_from_pack_one_k(
    G_int: jax.Array,
    k_crys: jax.Array,
    live_mask: jax.Array | None,
    pack: VNLStreamingPack,
    *,
    need_derivs: bool = False,
    gs_basis=None,
) -> jax.Array:
    """Assemble device-only dense ``Z (total_R, n_G)`` or ``Z_dZ (4, total_R, n_G)`` from ``pack``."""
    n_G, D = int(G_int.shape[0]), (4 if need_derivs else 1)
    if not pack.species or pack.total_R == 0 or n_G == 0:
        return jnp.zeros((4, pack.total_R, n_G) if need_derivs else (pack.total_R, n_G), dtype=jnp.complex128)
    G_i32, k_f64 = G_int.astype(jnp.int32), k_crys.astype(jnp.float64)
    mask_f = _resolve_live_mask(live_mask, (n_G,))
    gs = _stream_gs_basis(G_i32, k_f64, pack, need_derivs=need_derivs) if gs_basis is None else gs_basis
    K_crys, basis_mode = gs[0], ("vel_all" if need_derivs else "vnl")
    parts = []
    for sp in pack.species:
        F_real = _stream_species_f_real(gs, sp, basis_mode=basis_mode)
        phase_w = _atom_phase_factors(
            k_f64, G_i32, K_crys, sp.atom_tau, sp.eigts_x, sp.eigts_y, sp.eigts_z,
            eigts_half=pack.eigts_half, use_eigts=pack.use_eigts,
        ) * mask_f[None, :]
        parts.append((phase_w[None, :, None, :] * F_real[:, None, :, :]).reshape(
            D, int(sp.n_atoms) * int(sp.n_proj), n_G))
    z_all = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)
    return z_all if need_derivs else z_all[0]


@functools.partial(jax.jit, static_argnames=("need_derivs",))
def _build_vnl_dense_z_from_pack_jit(
    G_int: jax.Array,
    k_crys: jax.Array,
    live_mask: jax.Array | None,
    pack: VNLStreamingPack,
    *,
    need_derivs: bool = False,
) -> jax.Array:
    return _map_over_k(
        lambda g_k, kc_k, m_k: _assemble_dense_z_from_pack_one_k(g_k, kc_k, m_k, pack, need_derivs=need_derivs),
        G_int, k_crys, live_mask,
    )


@functools.lru_cache(maxsize=4)
def _build_vnl_dense_z_program(mesh, need_derivs: bool = False):
    """Sharded ``(REP*4) -> REP`` device-only builder of dense ``Z`` from ``VNLStreamingPack``."""
    from jax.sharding import PartitionSpec as P
    rep_spec = P()

    def _build_dense_z_local(G_int, k_crys, live_mask, pack):
        return _map_over_k(
            lambda g_k, kc_k, m_k: _assemble_dense_z_from_pack_one_k(g_k, kc_k, m_k, pack, need_derivs=need_derivs),
            G_int, k_crys, live_mask,
        )

    return _compile_sharded(mesh, _build_dense_z_local, (rep_spec,) * 4, rep_spec)


def assemble_real_z_from_pack(G_int, live_mask, pack: VNLStreamingPack) -> jax.Array:
    """The projectors at Gamma as rows of real numbers ``(total_R, n_G)``, in the order of the dense ``Z``.

    Up to ``i^l``, which cancels in ``Z E Z^+``, a projector is a real function of r: ``Re Z - Im Z`` for even ``l`` and
    ``Re Z + Im Z`` for odd ones are its coefficients in the orthonormal real form of a plane-wave row
    (:func:`gw.wave_rows.real_rows`).  Inside a program; every rank gets all rows.
    """
    g, k = G_int.astype(jnp.int32), jnp.zeros(3, dtype=jnp.float64)
    mask = jnp.asarray(live_mask, dtype=jnp.float64)
    gs = _stream_gs_basis(g, k, pack, need_derivs=False)
    parts = [jnp.zeros((0, int(g.shape[0])), dtype=jnp.float64)]
    for sp in pack.species:
        radial = _stream_species_f_real(gs, sp, basis_mode="vnl")[0]                        # (P_sp, n_G)
        phase = _atom_phase_factors(k, g, gs[0], sp.atom_tau, sp.eigts_x, sp.eigts_y, sp.eigts_z,
                                    eigts_half=pack.eigts_half, use_eigts=pack.use_eigts) * mask[None, :]
        sign = jnp.where(sp.proj_l % 2 == 0, -1.0, 1.0)[None, :, None]
        parts.append(((phase.real[:, None] + sign * phase.imag[:, None]) * radial[None]).reshape(-1, int(g.shape[0])))
    return jnp.concatenate(parts, axis=0)


def build_vnl_dense_z_from_pack(
    G_int,
    k_crys,
    live_mask,
    pack: VNLStreamingPack,
    *,
    mesh=None,
    need_derivs: bool = False,
) -> jax.Array:
    """Materialize device-only dense ``Z`` (or ``Z_dZ``) directly on GPU from ``pack`` (0 B host RAM)."""
    if need_derivs and (not pack.has_derivs or pack.Gp_table is None):
        raise ValueError(
            "build_vnl_dense_z_from_pack(need_derivs=True): VNLStreamingPack has no radial "
            "derivatives (Gp_table is None); rebuild VNLSetup with derivatives=True")
    if mesh is not None:
        return _build_vnl_dense_z_program(mesh, bool(need_derivs))(G_int, k_crys, live_mask, pack)
    return _build_vnl_dense_z_from_pack_jit(
        jnp.asarray(G_int, dtype=jnp.int32),
        jnp.asarray(k_crys, dtype=jnp.float64),
        None if live_mask is None else jnp.asarray(live_mask, dtype=jnp.float64),
        pack, need_derivs=bool(need_derivs),
    )


@functools.lru_cache(maxsize=4)
def vnl_projector_gradient_dense_pack_program(mesh):
    """Sharded ``(ROWS, ROWS, REP*4) -> REP`` projector force using cached device-only dense ``Z``."""
    from jax.sharding import PartitionSpec as P
    from lxkit import ordered_psum
    from runtime.tiles import static_cap_bytes, tile_units

    rows_spec, rep_spec = P(None, ("x", "y"), None), P()

    def _grad_dense_pack_local(psi_L, psi_R, z_dense, G_int, k_crys, pack):
        n_k, nb, n_G = int(psi_L.shape[0]), int(psi_L.shape[1]), int(G_int.shape[1])
        ns, R = int(pack.nspinor), int(pack.total_R)
        if not pack.species or pack.n_atoms == 0 or n_k == 0 or nb == 0 or n_G == 0 or R == 0:
            return jnp.zeros((pack.n_atoms, 3), dtype=jnp.float64)
        atom_ids = _pack_atom_ids_all(pack)
        b_blk = tile_units(128.0 * ns * n_G, nb, balanced=True, cap_bytes=static_cap_bytes(0.05))
        n_b_chunks = (nb + b_blk - 1) // b_blk
        pad_b = n_b_chunks * b_blk - nb

        def one_k(total, args):
            pl_k, pr_k, z_k, g_k, kc_k = args
            K_cart = (g_k.astype(jnp.float64) + kc_k.astype(jnp.float64)[None, :]) @ pack.B
            pl_3d, pr_3d = pl_k.reshape(nb, ns, n_G), pr_k.reshape(nb, ns, n_G)
            if n_b_chunks == 1:
                per_row = _vnl_grad_dense_chunk(pl_3d, pr_3d, z_k, z_k, K_cart, pack)
            else:
                pl_pad = jnp.pad(pl_3d, ((0, pad_b), (0, 0), (0, 0))) if pad_b else pl_3d
                pr_pad = jnp.pad(pr_3d, ((0, pad_b), (0, 0), (0, 0))) if pad_b else pr_3d
                per_row, _ = jax.lax.scan(
                    lambda acc, xs: (acc + _vnl_grad_dense_chunk(xs[0], xs[1], z_k, z_k, K_cart, pack), None),
                    jnp.zeros((R, 3), dtype=jnp.float64),
                    (pl_pad.reshape(n_b_chunks, b_blk, ns, n_G), pr_pad.reshape(n_b_chunks, b_blk, ns, n_G)),
                    unroll=1,
                )
            return total + jax.ops.segment_sum(per_row, atom_ids, num_segments=pack.n_atoms), None

        total, _ = jax.lax.scan(
            one_k, jnp.zeros((pack.n_atoms, 3), dtype=jnp.float64),
            (psi_L, psi_R, z_dense, G_int, k_crys), unroll=1,
        )
        return ordered_psum(total, ("x", "y"))

    return _compile_sharded(mesh, _grad_dense_pack_local, (rows_spec, rows_spec, *(rep_spec,) * 4), rep_spec)


# ---------------------------------------------------------------------------
# Basis, HBM tile planners, and unified species/atom/G-chunk streaming engine
# ---------------------------------------------------------------------------

def _stream_gs_basis(G_chunk: jax.Array, k_crys: jax.Array, pack: VNLStreamingPack, *, need_derivs: bool):
    """Evaluate atom-independent ``K_crys, K_cart`` and radial/solid-harmonic basis on ``G_chunk``."""
    K_crys = G_chunk.astype(jnp.float64) + k_crys[None, :]
    K_cart = K_crys @ pack.B
    q2 = jnp.sum(K_cart * K_cart, axis=1)
    nonzero = q2 > 0.0
    q_safe = jnp.sqrt(jnp.where(nonzero, q2, 1.0))
    q = jnp.where(nonzero, q_safe, 0.0)
    if not need_derivs:
        return (
            K_crys, K_cart,
            interp_uniform_cubic_jax(q, 0.0, pack.dq, pack.G_table, zero_exterior=False),
            _all_solid_harmonics(K_cart, l_max=pack.l_max),
        )
    K_over_q = jnp.where(nonzero[:, None], K_cart / q_safe[:, None], 0.0)
    G_all, Gp_all = interp_uniform_cubic_pair_jax(q, 0.0, pack.dq, pack.G_table, pack.Gp_table, zero_exterior=False)
    S_all, dS_all = _all_solid_harmonics_and_grad(K_cart, l_max=pack.l_max)
    return (K_crys, K_cart, K_over_q, G_all, Gp_all, S_all, dS_all)


def _stream_species_f_real(
    gs_basis, sp: VNLSpeciesPack, *, basis_mode: str, axis: int | jax.Array = 0,
) -> jax.Array:
    """Assemble pure ``float64`` basis ``F_real (D, P_sp, gstep)`` for species ``sp``."""
    if basis_mode == "vnl":
        _, _, G_all, S_all = gs_basis
        return (G_all[sp.proj_beta_idx] * S_all[sp.proj_l, sp.proj_m])[None, :, :]
    _, _, K_over_q, G_all, Gp_all, S_all, dS_all = gs_basis
    Gr, Gpr, Sr = G_all[sp.proj_beta_idx], Gp_all[sp.proj_beta_idx], S_all[sp.proj_l, sp.proj_m]
    F0, GpS = Gr * Sr, Gpr * Sr
    if basis_mode == "vel_axis":
        dF_a = GpS * K_over_q[:, axis][None, :] + Gr * dS_all[axis][sp.proj_l, sp.proj_m]
        return jnp.stack([F0, dF_a], axis=0)
    dF = GpS[None, :, :] * K_over_q.T[:, None, :] + Gr[None, :, :] * dS_all[:, sp.proj_l, sp.proj_m]
    return jnp.concatenate([F0[None, :, :], dF], axis=0)


def _plan_species_stream(
    n_atoms_sp: int, P_sp: int, n_G: int, V: int, D: int, cap_bytes: int,
) -> tuple[bool, int, int]:
    """Analytic HBM crossover and balanced tile planner ``(use_path2, a_blk, gstep)``."""
    cap, n_at, p_sp = max(1, int(cap_bytes)), max(1, int(n_atoms_sp)), max(1, int(P_sp))
    ng, v, d = max(1, int(n_G)), max(1, int(V)), max(1, int(D))

    if 2 * v < n_at:
        w_per_g = 16 * d * p_sp * v + 8 * d * p_sp
        if (16 * n_at + w_per_g) * ng <= cap:
            return True, n_at, ng
        if 16 * n_at + w_per_g <= cap:
            return True, n_at, _balanced_tile(ng, cap // (16 * n_at + w_per_g))
        a_blk = _balanced_tile(n_at, (cap - w_per_g) // 16 if cap > w_per_g else 1)
        gstep = _balanced_tile(ng, cap // max(16 * a_blk + w_per_g, 1))
        if 2 * v < a_blk:
            return True, a_blk, gstep

    per_atom_per_g = 16 * d * p_sp
    if per_atom_per_g * ng <= cap:
        return False, _balanced_tile(n_at, cap // (per_atom_per_g * ng)), ng
    target_a = min(n_at, max(1, 128 // p_sp))
    raw_a = target_a if target_a * per_atom_per_g * 64 <= cap else (cap // max(per_atom_per_g * 64, 1))
    a_blk = _balanced_tile(n_at, raw_a)
    return False, a_blk, _balanced_tile(ng, cap // max(a_blk * per_atom_per_g, 1))


def _plan_gradient_stream(
    n_atoms_sp: int,
    P_sp: int,
    n_G: int,
    V: int,
    D: int,
    cap_bytes: int,
    *,
    allow_path2: bool = True,
    moved_bytes_per_v: int = 128,
) -> tuple[bool, int, int]:
    """Analytic HBM planner ``(use_path2, a_blk, gstep)`` for projector gradients & fused follow."""
    cap, n_at, p_sp = max(1, int(cap_bytes)), max(1, int(n_atoms_sp)), max(1, int(P_sp))
    ng, v, d, mv = max(1, int(n_G)), max(1, int(V)), max(1, int(D)), max(1, int(moved_bytes_per_v))

    acc_per_atom = max(1, 192 * d * p_sp * v)
    a_lim = min(n_at, max(1, max(cap // 2, 1) // acc_per_atom))

    if allow_path2 and 8 * v < a_lim:
        cap_g = max(max(cap // 2, 1), cap - a_lim * acc_per_atom)
        per_g = 16 * a_lim + mv * v + 64 * d * p_sp * v + 8 * d * p_sp
        a_blk = _balanced_tile(n_at, a_lim)
        if 8 * v < a_blk:
            return True, a_blk, _balanced_tile(ng, cap_g // max(per_g, 1))

    g_cap_moved = max(1, min(ng, max(cap // 2, 1) // max(mv * v, 1)))
    cap_z = max(1, cap - mv * v * g_cap_moved)
    a_blk = _balanced_tile(n_at, min(a_lim, max(1, cap_z // max(16 * d * p_sp * g_cap_moved, 1))))
    cap_g = max(max(cap // 2, 1), cap - a_blk * acc_per_atom)
    per_g = 16 * d * a_blk * p_sp + mv * v + 8 * d * p_sp
    return False, a_blk, _balanced_tile(ng, cap_g // max(per_g, 1))


def _prepare_species_atom_blocks(sp: VNLSpeciesPack, a_blk: int):
    """Pad and reshape species atom arrays into ``(n_a_chunks, a_blk, ...)``."""
    n_at = int(sp.n_atoms)
    n_a_chunks = (n_at + a_blk - 1) // a_blk
    pad_a = n_a_chunks * a_blk - n_at
    arrs = (sp.atom_ids, sp.atom_tau, sp.eigts_x, sp.eigts_y, sp.eigts_z, jnp.ones((n_at,), dtype=jnp.float64))
    if pad_a:
        arrs = tuple(
            jnp.pad(a, (0, pad_a)) if a.ndim == 1 else jnp.pad(a, ((0, pad_a), (0, 0)))
            for a in arrs
        )
    return n_a_chunks, tuple(a.reshape(n_a_chunks, a_blk, *a.shape[1:]) for a in arrs)


def _stream_species_blocks(
    *,
    G_i32: jax.Array,
    k_f64: jax.Array,
    mask_f: jax.Array,
    pack: VNLStreamingPack,
    gs_full,
    plans: list[tuple[bool, int, int]],
    basis_mode: str,
    axis: int | jax.Array,
    make_species_ops,
    g_out_init: jax.Array | None = None,
    scalar_init: jax.Array | None = None,
    g_inputs_full: tuple[jax.Array, ...] = (),
    g_inputs_chunk_axes: tuple[int, ...] = (),
    single_g_prepped=None,
    prep_g_chunk=None,
    outer_g_cap_bytes: int = 0,
):
    """Unified species/atom/G-chunk streaming engine shared by VNL apply, gradient, and fused follow."""
    K_crys_full, n_G = gs_full[0], int(G_i32.shape[0])
    g_out, scalar = g_out_init, scalar_init

    for sp, (use_path2, a_blk, gstep) in zip(pack.species, plans):
        n_g_chunks = (n_G + gstep - 1) // gstep
        n_a_chunks, atom_blks = _prepare_species_atom_blocks(sp, a_blk)
        F_real_full = _stream_species_f_real(gs_full, sp, basis_mode=basis_mode, axis=axis)
        make_proj_zero, project_chunk, couple_and_reduce, expand_chunk, all_acc_bytes = make_species_ops(
            sp, use_path2, a_blk, n_a_chunks)

        if n_g_chunks == 1:
            g_prepped = single_g_prepped if single_g_prepped is not None else g_inputs_full

            def _single_g_step(carry, blk_spec):
                g_acc, s_acc = carry
                phase_w, Z_blk = _build_phase_and_z(
                    k_f64, G_i32, K_crys_full, blk_spec, mask_f, F_real_full, pack, build_z=not use_path2)
                coupled, d_s = couple_and_reduce(project_chunk(phase_w, Z_blk, F_real_full, g_prepped, n_G), blk_spec)
                if expand_chunk is not None:
                    g_acc = g_acc + expand_chunk(phase_w, Z_blk, F_real_full, coupled, n_G)
                if s_acc is not None:
                    s_acc = s_acc + d_s
                return (g_acc, s_acc), None

            g_out, scalar = _scan_atoms(_single_g_step, (g_out, scalar), atom_blks, n_a_chunks)
        else:
            G_chunks = _chunk_g_axis(G_i32, gstep, axis=0)
            Kc_chunks = _chunk_g_axis(K_crys_full, gstep, axis=0)
            F_chunks = _chunk_g_axis(F_real_full, gstep, axis=-1)
            m_chunks = _chunk_g_axis(mask_f, gstep, axis=0)
            in_chunks = tuple(_chunk_g_axis(a, gstep, axis=ax) for a, ax in zip(g_inputs_full, g_inputs_chunk_axes))

            if (expand_chunk is None and n_a_chunks > 1
                    and outer_g_cap_bytes > 0 and all_acc_bytes <= max(outer_g_cap_bytes // 2, 1)):
                # Outer-G scan: compute moved chunks ONCE per G-chunk across all atom blocks.
                def _outer_g_step(proj_all, g_xs):
                    G_c, Kc_c, F_c, m_c, raw_in = g_xs
                    g_p = prep_g_chunk(raw_in, gstep) if prep_g_chunk is not None else raw_in

                    def _inner_atom(_, a_xs):
                        p_a, blk_spec = a_xs
                        phase_w, Z_blk = _build_phase_and_z(
                            k_f64, G_c, Kc_c, blk_spec, m_c, F_c, pack, build_z=not use_path2)
                        part = project_chunk(phase_w, Z_blk, F_c, g_p, gstep)
                        return None, jax.tree_util.tree_map(jnp.add, p_a, part)

                    _, next_all = jax.lax.scan(_inner_atom, None, (proj_all, atom_blks), unroll=1)
                    return next_all, None

                proj_all, _ = jax.lax.scan(
                    _outer_g_step, make_proj_zero((n_a_chunks,)),
                    (G_chunks, Kc_chunks, F_chunks, m_chunks, in_chunks), unroll=1,
                )

                def _finish_atom(s_acc, a_xs):
                    p_a, blk_spec = a_xs
                    return s_acc + couple_and_reduce(p_a, blk_spec)[1], None

                scalar, _ = jax.lax.scan(_finish_atom, scalar, (proj_all, atom_blks), unroll=1)
            else:
                sp_g_chunks = (
                    jnp.zeros((n_g_chunks, *g_out.shape[:-1], gstep), dtype=g_out.dtype)
                    if expand_chunk is not None else None
                )

                def _multi_g_step(carry, blk_spec):
                    g_c_acc, s_acc = carry

                    def _pass1(p_acc, g_xs):
                        G_c, Kc_c, F_c, m_c, raw_in = g_xs
                        phase_w, Z_blk = _build_phase_and_z(
                            k_f64, G_c, Kc_c, blk_spec, m_c, F_c, pack, build_z=not use_path2)
                        g_p = prep_g_chunk(raw_in, gstep) if prep_g_chunk is not None else raw_in
                        part = project_chunk(phase_w, Z_blk, F_c, g_p, gstep)
                        return jax.tree_util.tree_map(jnp.add, p_acc, part), None

                    proj, _ = jax.lax.scan(
                        _pass1, make_proj_zero(),
                        (G_chunks, Kc_chunks, F_chunks, m_chunks, in_chunks), unroll=1,
                    )
                    coupled, d_s = couple_and_reduce(proj, blk_spec)
                    if s_acc is not None:
                        s_acc = s_acc + d_s
                    if expand_chunk is not None:
                        def _pass2(_, xs):
                            acc_c, G_c, Kc_c, F_c, m_c = xs
                            phase_w, Z_blk = _build_phase_and_z(
                                k_f64, G_c, Kc_c, blk_spec, m_c, F_c, pack, build_z=not use_path2)
                            return None, acc_c + expand_chunk(phase_w, Z_blk, F_c, coupled, gstep)

                        _, g_c_acc = jax.lax.scan(
                            _pass2, None, (g_c_acc, G_chunks, Kc_chunks, F_chunks, m_chunks), unroll=1)
                    return (g_c_acc, s_acc), None

                sp_g_chunks, scalar = _scan_atoms(_multi_g_step, (sp_g_chunks, scalar), atom_blks, n_a_chunks)
                if expand_chunk is not None:
                    g_out = g_out + _unchunk_g_axis(sp_g_chunks, n_G)

    return g_out, scalar


# ---------------------------------------------------------------------------
# Streamed V_NL and velocity apply (dual-path Path 1 / Path 2)
# ---------------------------------------------------------------------------

def _expand_path1_chunk(
    Z_blk: jax.Array, EC_flat: jax.Array, *, basis_mode: str, nb: int, ns: int, gstep: int,
) -> jax.Array:
    """Re-expand ``Z_blk (D, R_blk, gstep)`` and ``EC_flat (D, R_blk, V)`` on one G-chunk."""
    if basis_mode == "vnl":
        return jax.lax.dot_general(EC_flat[0], Z_blk[0], (((0,), (0,)), ((), ()))).reshape(nb, ns, gstep)
    if basis_mode == "vel_axis":
        r_blk = int(Z_blk.shape[1])
        ec_swap = jnp.stack([EC_flat[1], EC_flat[0]], axis=0).reshape(2 * r_blk, nb * ns)
        return jax.lax.dot_general(
            ec_swap, Z_blk.reshape(2 * r_blk, gstep), (((0,), (0,)), ((), ())),
        ).reshape(nb, ns, gstep)
    t1 = jnp.swapaxes(jax.lax.dot_general(EC_flat[0], Z_blk[1:4], (((0,), (1,)), ((), ()))), 0, 1)
    t2 = jax.lax.dot_general(EC_flat[1:4], Z_blk[0], (((1,), (0,)), ((), ())))
    return (t1 + t2).reshape(3, nb, ns, gstep)


def _expand_path2_chunk(
    phase_w: jax.Array, F_real: jax.Array, EC: jax.Array, *, basis_mode: str, nb: int, ns: int, gstep: int,
) -> jax.Array:
    """Factorized Path-2 re-expansion ``sum_p F_real * (phase_w @ EC)`` (no ``Z_blk``)."""
    a_blk, d, p_sp = int(phase_w.shape[0]), int(F_real.shape[0]), int(F_real.shape[1])
    H_out = jax.lax.dot_general(
        EC.reshape(a_blk, d * p_sp * nb * ns), phase_w, (((0,), (0,)), ((), ())),
    ).reshape(d, p_sp, nb * ns, gstep)
    if basis_mode == "vnl":
        return jnp.sum(F_real[0, :, None, :] * H_out[0], axis=0).reshape(nb, ns, gstep)
    if basis_mode == "vel_axis":
        return jnp.sum(F_real[1, :, None, :] * H_out[0] + F_real[0, :, None, :] * H_out[1], axis=0).reshape(
            nb, ns, gstep)
    return jnp.sum(
        F_real[1:4, :, None, :] * H_out[0:1] + F_real[0:1, :, None, :] * H_out[1:4], axis=1,
    ).reshape(3, nb, ns, gstep)


def _stream_project_dual_path(
    x: jax.Array, phase_w: jax.Array, Z_blk: jax.Array | None, F_c: jax.Array,
    *, use_path2: bool, a_blk: int, nb: int, ns: int,
) -> jax.Array:
    """Project ``x (*x_lead, nb*ns, g)`` via Path 1 (``Z_blk``) or Path 2 (``phase_w @ (F_c * x)``)."""
    x_lead, v, g_len = x.shape[:-2], nb * ns, int(x.shape[-1])
    D, p_sp, n_x = int(F_c.shape[0]), int(F_c.shape[1]), (int(np.prod(x_lead)) if x_lead else 1)
    if not use_path2:
        return jax.lax.dot_general(
            jnp.conj(Z_blk.reshape(D * a_blk * p_sp, g_len)), x.reshape(n_x * v, g_len),
            (((1,), (1,)), ((), ())),
        ).reshape(D, a_blk, p_sp, *x_lead, nb, ns)
    W = F_c.reshape(D, p_sp, *(1,) * len(x_lead), 1, g_len) * x[None, None]
    return jax.lax.dot_general(
        jnp.conj(phase_w), W.reshape(D * p_sp * n_x * v, g_len), (((1,), (1,)), ((), ())),
    ).reshape(a_blk, D, p_sp, *x_lead, nb, ns)


def _apply_vnl_streamed_core_one_k(
    psi_G: jax.Array,
    G_int: jax.Array,
    k_crys: jax.Array,
    live_mask: jax.Array | None,
    pack: VNLStreamingPack,
    *,
    basis_mode: str,
    axis: int | jax.Array = 0,
    cap_bytes: int = _VNL_STREAM_CAP_BYTES,
) -> jax.Array:
    """Single-k dual-path streaming ``V_NL`` or ``dV_NL/dK`` apply core."""
    nb, ns, n_G = int(psi_G.shape[0]), int(psi_G.shape[1]), int(psi_G.shape[2])
    out_lead = (3,) if basis_mode == "vel_all" else ()
    out_dtype = jnp.result_type(psi_G.dtype, jnp.complex128)
    if not pack.species or pack.total_R == 0 or nb == 0 or n_G == 0:
        return jnp.zeros(out_lead + (nb, ns, n_G), dtype=out_dtype)

    D, V = (1 if basis_mode == "vnl" else (2 if basis_mode == "vel_axis" else 4)), nb * ns
    G_i32, k_f64 = G_int.astype(jnp.int32), k_crys.astype(jnp.float64)
    mask_f = _resolve_live_mask(live_mask, (n_G,))
    plans = [_plan_species_stream(sp.n_atoms, sp.n_proj, n_G, V, D, cap_bytes) for sp in pack.species]
    gs_full = _stream_gs_basis(G_i32, k_f64, pack, need_derivs=(basis_mode != "vnl"))

    def _make_ops(sp: VNLSpeciesPack, use_path2: bool, a_blk: int, _n_a: int):
        p_sp, r_blk = int(sp.n_proj), a_blk * int(sp.n_proj)
        p_shape = (a_blk, D, p_sp, nb, ns) if use_path2 else (D, a_blk, p_sp, nb, ns)

        def _couple(proj, _blk):
            EC = _apply_species_coupling_rns(proj, sp, pack.prefactor_sq)
            return (EC if use_path2 else EC.reshape(D, r_blk, V)), None

        def _expand(phase_w, Z_blk, F_c, coupled, g_len):
            if not use_path2:
                return _expand_path1_chunk(Z_blk, coupled, basis_mode=basis_mode, nb=nb, ns=ns, gstep=g_len)
            return _expand_path2_chunk(phase_w, F_c, coupled, basis_mode=basis_mode, nb=nb, ns=ns, gstep=g_len)

        return (
            lambda lead=(): jnp.zeros(lead + p_shape, dtype=out_dtype),
            lambda pw, Zb, Fc, g_in, g_len: _stream_project_dual_path(
                g_in[0].reshape(V, g_len), pw, Zb, Fc, use_path2=use_path2, a_blk=a_blk, nb=nb, ns=ns),
            _couple, _expand, 0,
        )

    out, _ = _stream_species_blocks(
        G_i32=G_i32, k_f64=k_f64, mask_f=mask_f, pack=pack, gs_full=gs_full, plans=plans,
        basis_mode=basis_mode, axis=axis, make_species_ops=_make_ops,
        g_out_init=jnp.zeros(out_lead + (nb, ns, n_G), dtype=out_dtype),
        g_inputs_full=(psi_G,), g_inputs_chunk_axes=(-1,),
    )
    return out


@functools.partial(jax.jit, static_argnames=("cap_bytes",))
def _apply_vnl_streamed_jit(
    psi_G: jax.Array, G_int: jax.Array, k_crys: jax.Array, live_mask: jax.Array | None,
    pack: VNLStreamingPack, *, cap_bytes: int = _VNL_STREAM_CAP_BYTES,
) -> jax.Array:
    return _map_over_k(
        lambda g_k, kc_k, m_k, psi_k: _apply_vnl_streamed_core_one_k(
            psi_k, g_k, kc_k, m_k, pack, basis_mode="vnl", axis=0, cap_bytes=cap_bytes),
        G_int, k_crys, live_mask, psi_G,
    )


def apply_vnl_streamed(
    psi_G, G_int, k_crys, live_mask, pack: VNLStreamingPack, *, cap_bytes: int = _VNL_STREAM_CAP_BYTES,
) -> jax.Array:
    """Matrix-free streaming ``V_NL |psi>`` using :class:`VNLStreamingPack` (single-k or multi-k)."""
    psi, g, k, mask, cap = _validate_streamed_psi(psi_G, G_int, k_crys, live_mask, pack, cap_bytes, "apply_vnl_streamed")
    return _apply_vnl_streamed_jit(psi, g, k, mask, pack, cap_bytes=cap)


@functools.partial(jax.jit, static_argnames=("all_axes", "cap_bytes"))
def _apply_vnl_velocity_streamed_jit(
    psi_G: jax.Array, G_int: jax.Array, k_crys: jax.Array, live_mask: jax.Array | None,
    pack: VNLStreamingPack, axis_idx: jax.Array,
    *, all_axes: bool = True, cap_bytes: int = _VNL_STREAM_CAP_BYTES,
) -> jax.Array:
    basis_mode = "vel_all" if all_axes else "vel_axis"
    out = _map_over_k(
        lambda g_k, kc_k, m_k, psi_k: _apply_vnl_streamed_core_one_k(
            psi_k, g_k, kc_k, m_k, pack, basis_mode=basis_mode, axis=axis_idx, cap_bytes=cap_bytes),
        G_int, k_crys, live_mask, psi_G,
    )
    return jnp.swapaxes(out, 0, 1) if (all_axes and G_int.ndim == 3) else out


def apply_vnl_velocity_streamed(
    psi_G, G_int, k_crys, live_mask, pack: VNLStreamingPack,
    *, axis: int | jax.Array | None = None, cap_bytes: int = _VNL_STREAM_CAP_BYTES,
) -> jax.Array:
    r"""Matrix-free streaming ``\partial V_NL / \partial K_cart`` applied to ``psi_G``."""
    if not pack.has_derivs or pack.Gp_table is None:
        raise ValueError(
            "apply_vnl_velocity_streamed: VNLStreamingPack has no radial derivatives "
            "(Gp_table is None); rebuild VNLSetup with derivatives=True")
    if axis is None:
        all_axes, axis_idx = True, jnp.int32(0)
    elif isinstance(axis, jax.core.Tracer):
        if axis.ndim != 0:
            raise ValueError(f"apply_vnl_velocity_streamed: traced axis must be scalar; got shape {axis.shape}")
        all_axes, axis_idx = False, axis.astype(jnp.int32)
    else:
        if isinstance(axis, bool) or int(axis) not in (0, 1, 2):
            raise ValueError(f"apply_vnl_velocity_streamed: axis must be None or 0/1/2; got {axis!r}")
        all_axes, axis_idx = False, jnp.asarray(int(axis), dtype=jnp.int32)
    psi, g, k, mask, cap = _validate_streamed_psi(
        psi_G, G_int, k_crys, live_mask, pack, cap_bytes, "apply_vnl_velocity_streamed")
    return _apply_vnl_velocity_streamed_jit(psi, g, k, mask, pack, axis_idx, all_axes=all_axes, cap_bytes=cap)


# ---------------------------------------------------------------------------
# Streamed projector gradients (VNL & velocity)
# ---------------------------------------------------------------------------

def _grad_contract_force_blk(
    proj_L: jax.Array, coupled_R: jax.Array, *, mode: str, use_path2: bool,
) -> jax.Array:
    """Contract ``(proj_L, coupled_R)`` into per-atom Cartesian force ``(a_blk, 3)`` float64."""
    def _d(x, i):
        return x[:, i] if use_path2 else x[i]

    pL0, cR0 = _d(proj_L, 0), _d(coupled_R, 0)
    if mode == "vnl":
        pair = _force_pair_real(pL0[:, :, 0], pL0[:, :, 1:4], cR0[:, :, 0], cR0[:, :, 1:4])
    else:
        pL1, cR1 = _d(proj_L, 1), _d(coupled_R, 1)
        pair = (
            _force_pair_real(pL1[:, :, 0], pL1[:, :, 1:4], cR0[:, :, 0], cR0[:, :, 1:4])
            + _force_pair_real(pL0[:, :, 0], pL0[:, :, 1:4], cR1[:, :, 0], cR1[:, :, 1:4])
        )
    return 2.0 * jnp.sum(pair, axis=(1, 3, 4))


def _vnl_projector_gradient_k_streamed(
    psi_L: jax.Array, psi_R: jax.Array, G_int: jax.Array, k_crys: jax.Array,
    live_mask: jax.Array, pack: VNLStreamingPack,
    *, mode: str, axis: int | jax.Array, cap_bytes: int,
) -> jax.Array:
    """Single-k streamed projector force ``(n_atoms, 3)`` with hoisted basis & moved chunks."""
    n_G, nb, ns = int(G_int.shape[0]), int(psi_L.shape[0]), int(pack.nspinor)
    if not pack.species or pack.n_atoms == 0 or nb == 0 or n_G == 0:
        return jnp.zeros((pack.n_atoms, 3), dtype=jnp.float64)

    V, D = nb * ns, (1 if mode == "vnl" else 2)
    basis_mode = "vnl" if mode == "vnl" else "vel_axis"
    psi_L_3d, psi_R_3d = psi_L.reshape(nb, ns, n_G), psi_R.reshape(nb, ns, n_G)
    G_i32, k_f64 = G_int.astype(jnp.int32), k_crys.astype(jnp.float64)
    mask_f = jnp.asarray(live_mask, dtype=jnp.float64)
    p_dtype = jnp.result_type(psi_L_3d.dtype, jnp.complex128)

    plans = [_plan_gradient_stream(sp.n_atoms, sp.n_proj, n_G, V, D, cap_bytes) for sp in pack.species]
    gs_full = _stream_gs_basis(G_i32, k_f64, pack, need_derivs=(mode == "velocity"))
    K_cart_full = gs_full[1]
    single_g_prepped = (
        (_moved_chunk(psi_L_3d.reshape(V, n_G), K_cart_full), _moved_chunk(psi_R_3d.reshape(V, n_G), K_cart_full))
        if any(gstep >= n_G for _, _, gstep in plans) else None
    )

    def _prep_g(raw, g_len):
        return (_moved_chunk(raw[0].reshape(V, g_len), raw[2]), _moved_chunk(raw[1].reshape(V, g_len), raw[2]))

    def _make_ops(sp: VNLSpeciesPack, use_path2: bool, a_blk: int, n_a_chunks: int):
        p_sp, r_blk = int(sp.n_proj), a_blk * int(sp.n_proj)
        c_lead = (a_blk, D) if use_path2 else (D, a_blk)
        p_shape = (*c_lead, p_sp, 4, nb, ns)
        all_acc_bytes = 2 * 16 * D * n_a_chunks * r_blk * 4 * V

        def _project(phase_w, Z_blk, F_c, g_p, _g):
            return (
                _stream_project_dual_path(g_p[0], phase_w, Z_blk, F_c, use_path2=use_path2, a_blk=a_blk, nb=nb, ns=ns),
                _stream_project_dual_path(g_p[1], phase_w, Z_blk, F_c, use_path2=use_path2, a_blk=a_blk, nb=nb, ns=ns),
            )

        def _couple_and_force(proj, blk_spec):
            proj_L, proj_R = proj
            coupled_R = _apply_species_coupling_rns(
                proj_R.reshape(*c_lead, p_sp, 4 * nb, ns), sp, pack.prefactor_sq,
            ).reshape(*p_shape)
            f_blk = _grad_contract_force_blk(proj_L, coupled_R, mode=mode, use_path2=use_path2)
            return None, jax.ops.segment_sum(f_blk * blk_spec[5][:, None], blk_spec[0], num_segments=pack.n_atoms)

        return (
            lambda lead=(): (jnp.zeros(lead + p_shape, dtype=p_dtype), jnp.zeros(lead + p_shape, dtype=p_dtype)),
            _project, _couple_and_force, None, all_acc_bytes,
        )

    _, total_force = _stream_species_blocks(
        G_i32=G_i32, k_f64=k_f64, mask_f=mask_f, pack=pack, gs_full=gs_full, plans=plans,
        basis_mode=basis_mode, axis=axis, make_species_ops=_make_ops,
        scalar_init=jnp.zeros((pack.n_atoms, 3), dtype=jnp.float64),
        g_inputs_full=(psi_L_3d, psi_R_3d, K_cart_full), g_inputs_chunk_axes=(-1, -1, 0),
        single_g_prepped=single_g_prepped, prep_g_chunk=_prep_g, outer_g_cap_bytes=cap_bytes,
    )
    return total_force


def _scan_streamed_grad_k(
    psi_L, psi_R, G_int, k_crys, live_mask, pack, *, mode: str, axis, cap_bytes: int,
) -> jax.Array:
    """Shared k-scan and mesh ``ordered_psum`` for streamed VNL and velocity gradients."""
    from lxkit import ordered_psum
    n_k, n_G = int(psi_L.shape[0]), int(G_int.shape[1])
    if not pack.species or pack.n_atoms == 0 or n_k == 0 or n_G == 0:
        return jnp.zeros((pack.n_atoms, 3), dtype=jnp.float64)
    mask_arr = _resolve_live_mask(live_mask, (n_k, n_G))
    total, _ = jax.lax.scan(
        lambda tot, xs: (
            tot + _vnl_projector_gradient_k_streamed(*xs, pack, mode=mode, axis=axis, cap_bytes=cap_bytes), None),
        jnp.zeros((pack.n_atoms, 3), dtype=jnp.float64),
        (psi_L, psi_R, G_int, k_crys, mask_arr), unroll=1,
    )
    return ordered_psum(total, ("x", "y"))


@functools.lru_cache(maxsize=16)
def _vnl_projector_gradient_streamed_program_cached(mesh, mode: str, cap_bytes: int):
    from jax.sharding import PartitionSpec as P
    rows_spec, rep_spec = P(None, ("x", "y"), None), P()

    def _grad_streamed_vnl_local(psi_L, psi_R, G_int, k_crys, live_mask, pack):
        return _scan_streamed_grad_k(
            psi_L, psi_R, G_int, k_crys, live_mask, pack, mode="vnl", axis=0, cap_bytes=cap_bytes)

    def _grad_streamed_vel_local(psi_L, psi_R, G_int, k_crys, live_mask, pack, axis_idx):
        if not pack.has_derivs or pack.Gp_table is None:
            raise ValueError(
                "vnl_projector_gradient_streamed_program(mode='velocity'): "
                "VNLStreamingPack has no radial derivatives (Gp_table is None); "
                "rebuild VNLSetup with derivatives=True")
        return _scan_streamed_grad_k(
            psi_L, psi_R, G_int, k_crys, live_mask, pack, mode="velocity", axis=axis_idx, cap_bytes=cap_bytes)

    if mode == "vnl":
        return _compile_sharded(mesh, _grad_streamed_vnl_local, (rows_spec, rows_spec, *(rep_spec,) * 4), rep_spec)
    return _compile_sharded(mesh, _grad_streamed_vel_local, (rows_spec, rows_spec, *(rep_spec,) * 5), rep_spec)


def vnl_projector_gradient_streamed_program(
    mesh, *, mode: str = "vnl", axis: int | None = 0, cap_bytes: int = _VNL_STREAM_CAP_BYTES,
):
    """Cached sharded ``(ROWS, ROWS, REP*4[, REP]) -> REP`` streamed projector-force program."""
    if mode not in ("vnl", "velocity"):
        raise ValueError(
            f"vnl_projector_gradient_streamed_program: mode must be 'vnl' or 'velocity'; got {mode!r}")
    prog = _vnl_projector_gradient_streamed_program_cached(mesh, mode, max(1, int(cap_bytes)))
    if mode == "vnl" or axis is None:
        return prog
    if isinstance(axis, bool) or int(axis) not in (0, 1, 2):
        raise ValueError(
            f"vnl_projector_gradient_streamed_program: axis must be None or 0/1/2; got {axis!r}")
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import device_put_process_local_cached

    axis_dev = device_put_process_local_cached(np.int32(int(axis)), NamedSharding(mesh, P()))
    return lambda psi_L, psi_R, G_int, k_crys, live_mask, pack: prog(
        psi_L, psi_R, G_int, k_crys, live_mask, pack, axis_dev)


# ---------------------------------------------------------------------------
# Fused 3-axis Cell.follow velocity + projector gradient
# ---------------------------------------------------------------------------

def _grad_contract_follow_3axis(A: jax.Array, EB_0: jax.Array, EB_1_sum: jax.Array) -> jax.Array:
    """Contract fused 3-axis ``(A, EB_0, EB_1_sum)`` into per-row Cartesian force ``(R, 3)`` float64."""
    t1 = jnp.sum(_force_pair_real(A[1:4, :, 0], A[1:4, :, 1:4], EB_0[:, :, 0], EB_0[:, :, 1:4]), axis=(0, 3, 4))
    t2 = jnp.sum(_force_pair_real(A[0, :, 0], A[0, :, 1:4], EB_1_sum[:, 0], EB_1_sum[:, 1:4]), axis=(2, 3))
    return 2.0 * (t1 + t2)


def _follow_project_block(
    Z_dZ_blk: jax.Array, moved_L: jax.Array, moved_R: jax.Array, nb: int, ns: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project ``moved_L (4, V, g)`` & ``moved_R (3, 4, V, g)`` onto ``Z_dZ_blk (4, R, g)``."""
    r_blk, g_len, v = int(Z_dZ_blk.shape[1]), int(Z_dZ_blk.shape[2]), nb * ns
    z_conj = jnp.conj(Z_dZ_blk)
    A = jax.lax.dot_general(
        z_conj.reshape(4 * r_blk, g_len), moved_L.reshape(4 * v, g_len), (((1,), (1,)), ((), ())),
    ).reshape(4, r_blk, 4, nb, ns)
    B_0 = jnp.swapaxes(
        jax.lax.dot_general(z_conj[0], moved_R.reshape(12 * v, g_len), (((1,), (1,)), ((), ()))).reshape(
            r_blk, 3, 4, nb, ns), 0, 1,
    )
    B_1_sum = jnp.sum(
        jax.lax.dot_general(z_conj[1:4], moved_R.reshape(3, 4 * v, g_len), (((2,), (2,)), ((0,), (0,)))), axis=0,
    ).reshape(r_blk, 4, nb, ns)
    return A, B_0, B_1_sum


def _follow_couple_and_force(
    A: jax.Array, B_0: jax.Array, B_1_sum: jax.Array,
    couple_fn, atom_ids: jax.Array, n_atoms: int,
    *, a_blk: int | None = None, p_sp: int | None = None, a_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Couple follow projections and accumulate Cartesian force for dense or streamed blocks."""
    r_blk, nb, ns = int(B_1_sum.shape[0]), int(B_1_sum.shape[2]), int(B_1_sum.shape[3])
    EB_stack = couple_fn(jnp.concatenate([B_0, B_1_sum[None]], axis=0)).reshape(4, r_blk, 4, nb, ns)
    EB_0, EB_1_sum = EB_stack[0:3], EB_stack[3]
    C_all_flat = jnp.concatenate([EB_1_sum[None, :, 0], EB_0[:, :, 0]], axis=0).reshape(4 * r_blk, nb * ns)
    per_row = _grad_contract_follow_3axis(A, EB_0, EB_1_sum)
    if a_mask is not None:
        per_atom = jnp.sum(per_row.reshape(a_blk, p_sp, 3), axis=1) * a_mask[:, None]
        return C_all_flat, jax.ops.segment_sum(per_atom, atom_ids, num_segments=n_atoms)
    return C_all_flat, jax.ops.segment_sum(per_row, atom_ids, num_segments=n_atoms)


def _follow_expand_block(C_all_flat: jax.Array, Z_dZ_blk: jax.Array, nb: int, ns: int) -> jax.Array:
    """Re-expand coupled follow coefficients ``C_all_flat (4*R, V)`` onto ``Z_dZ_blk (4, R, g)``."""
    r_blk, g_len = int(Z_dZ_blk.shape[1]), int(Z_dZ_blk.shape[2])
    return jax.lax.dot_general(
        C_all_flat, Z_dZ_blk.reshape(4 * r_blk, g_len), (((0,), (0,)), ((), ())),
    ).reshape(nb, ns, g_len)


def _vnl_follow_velocity_and_gradient_one_k(
    occ_k: jax.Array, g_all_k: jax.Array, G_int: jax.Array, k_crys: jax.Array,
    live_mask: jax.Array, pack: VNLStreamingPack, *, dense_single_k: bool, cap_bytes: int,
) -> tuple[jax.Array, jax.Array]:
    """Single-k fused 3-axis ``(sum_a v_a |g_a>, sum_a grad_vnl_velocity(occ, g_a, axis=a))``."""
    nb, ns, n_G = int(occ_k.shape[0]), int(pack.nspinor), int(G_int.shape[0])
    V = nb * ns
    G_i32, k_f64 = G_int.astype(jnp.int32), k_crys.astype(jnp.float64)
    mask_f = jnp.asarray(live_mask, dtype=jnp.float64)
    occ_3d, g_all_3d = occ_k.reshape(nb, ns, n_G), g_all_k.reshape(3, nb, ns, n_G)
    out_dtype = jnp.result_type(g_all_k.dtype, jnp.complex128)

    if not pack.species or pack.total_R == 0 or nb == 0 or n_G == 0:
        K_cart_kin = (G_i32.astype(jnp.float64) + k_f64[None, :]) @ pack.B
        delta_kin = jnp.einsum("ga,ansg->nsg", (2.0 * mask_f[:, None]) * K_cart_kin, g_all_3d)
        return delta_kin.reshape(occ_k.shape), jnp.zeros((pack.n_atoms, 3), dtype=jnp.float64)

    gs_full = _stream_gs_basis(G_i32, k_f64, pack, need_derivs=True)
    K_cart_full = gs_full[1]
    delta_kin = jnp.einsum("ga,ansg->nsg", (2.0 * mask_f[:, None]) * K_cart_full, g_all_3d)

    if dense_single_k:
        Z_dZ = _assemble_dense_z_from_pack_one_k(G_i32, k_f64, mask_f, pack, need_derivs=True, gs_basis=gs_full)
        moved_L = _moved_chunk(occ_3d.reshape(V, n_G), K_cart_full)
        moved_R = _moved_chunk(g_all_3d.reshape(3, V, n_G), K_cart_full)
        A, B_0, B_1_sum = _follow_project_block(Z_dZ, moved_L, moved_R, nb, ns)
        C_all_flat, force_k = _follow_couple_and_force(
            A, B_0, B_1_sum,
            lambda b: _apply_pack_coupling_rns(b.reshape(4, pack.total_R, 4 * nb, ns), pack),
            _pack_atom_ids_all(pack), pack.n_atoms,
        )
        return (delta_kin + _follow_expand_block(C_all_flat, Z_dZ, nb, ns)).reshape(occ_k.shape), force_k

    plans = [
        _plan_gradient_stream(sp.n_atoms, sp.n_proj, n_G, V, 4, cap_bytes, allow_path2=False, moved_bytes_per_v=256)
        for sp in pack.species
    ]
    single_g_prepped = (
        (_moved_chunk(occ_3d.reshape(V, n_G), K_cart_full), _moved_chunk(g_all_3d.reshape(3, V, n_G), K_cart_full))
        if any(gstep >= n_G for _, _, gstep in plans) else None
    )

    def _prep_g(raw, g_len):
        return (_moved_chunk(raw[0].reshape(V, g_len), raw[2]), _moved_chunk(raw[1].reshape(3, V, g_len), raw[2]))

    def _make_ops(sp: VNLSpeciesPack, _use_p2: bool, a_blk: int, _n_a: int):
        p_sp, r_blk = int(sp.n_proj), a_blk * int(sp.n_proj)

        def _make_zero(lead=()):
            return (
                jnp.zeros(lead + (4, r_blk, 4, nb, ns), dtype=out_dtype),
                jnp.zeros(lead + (3, r_blk, 4, nb, ns), dtype=out_dtype),
                jnp.zeros(lead + (r_blk, 4, nb, ns), dtype=out_dtype),
            )

        return (
            _make_zero,
            lambda _pw, Z_blk, _Fc, g_p, _g: _follow_project_block(Z_blk, g_p[0], g_p[1], nb, ns),
            lambda proj, blk: _follow_couple_and_force(
                *proj,
                lambda b: _apply_species_coupling_rns(b.reshape(4, a_blk, p_sp, 4 * nb, ns), sp, pack.prefactor_sq),
                blk[0], pack.n_atoms, a_blk=a_blk, p_sp=p_sp, a_mask=blk[5],
            ),
            lambda _pw, Z_blk, _Fc, C_flat, _g: _follow_expand_block(C_flat, Z_blk, nb, ns),
            0,
        )

    v_vnl_total, force_total = _stream_species_blocks(
        G_i32=G_i32, k_f64=k_f64, mask_f=mask_f, pack=pack, gs_full=gs_full, plans=plans,
        basis_mode="vel_all", axis=0, make_species_ops=_make_ops,
        g_out_init=jnp.zeros((nb, ns, n_G), dtype=out_dtype),
        scalar_init=jnp.zeros((pack.n_atoms, 3), dtype=jnp.float64),
        g_inputs_full=(occ_3d, g_all_3d, K_cart_full), g_inputs_chunk_axes=(-1, -1, 0),
        single_g_prepped=single_g_prepped, prep_g_chunk=_prep_g,
    )
    return (delta_kin + v_vnl_total).reshape(occ_k.shape), force_total


@functools.lru_cache(maxsize=16)
def _vnl_follow_velocity_and_gradient_program_cached(mesh, dense_single_k: bool, cap_bytes: int):
    from jax.sharding import PartitionSpec as P
    from lxkit import ordered_psum
    rows_spec, rep_spec = P(None, ("x", "y"), None), P()

    def _follow_vel_grad_local(occ_rows, g0, g1, g2, G_int, k_crys, live_mask, pack):
        if not pack.has_derivs or pack.Gp_table is None:
            raise ValueError(
                "vnl_follow_velocity_and_gradient_program: VNLStreamingPack has no radial "
                "derivatives (Gp_table is None); rebuild VNLSetup with derivatives=True")
        n_k, n_G = int(occ_rows.shape[0]), int(G_int.shape[1])
        if n_k == 0 or n_G == 0:
            return jnp.zeros_like(occ_rows), jnp.zeros((pack.n_atoms, 3), dtype=jnp.float64)
        mask_arr = _resolve_live_mask(live_mask, (n_k, n_G))

        def one_k(force_acc, args):
            o_k, g0_k, g1_k, g2_k, G_k, kc_k, m_k = args
            dv_k, df_k = _vnl_follow_velocity_and_gradient_one_k(
                o_k, jnp.stack([g0_k, g1_k, g2_k], axis=0), G_k, kc_k, m_k, pack,
                dense_single_k=dense_single_k, cap_bytes=cap_bytes,
            )
            return force_acc + df_k, dv_k

        total_force, delta_occ = jax.lax.scan(
            one_k, jnp.zeros((pack.n_atoms, 3), dtype=jnp.float64),
            (occ_rows, g0, g1, g2, G_int, k_crys, mask_arr), unroll=1,
        )
        return delta_occ, ordered_psum(total_force, ("x", "y"))

    return _compile_sharded(
        mesh, _follow_vel_grad_local, (*(rows_spec,) * 4, *(rep_spec,) * 4), (rows_spec, rep_spec))


def vnl_follow_velocity_and_gradient_program(
    mesh, *, dense_single_k: bool = False, cap_bytes: int = _VNL_STREAM_CAP_BYTES,
):
    """Fused single-compile 3-axis ``Cell.follow`` kernel returning ``(delta_occ, projector_force)``."""
    cap = _VNL_STREAM_CAP_BYTES if dense_single_k else max(1, int(cap_bytes))
    return _vnl_follow_velocity_and_gradient_program_cached(mesh, bool(dense_single_k), cap)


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
