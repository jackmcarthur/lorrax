"""Potentials of the interpolation vectors against the orbital tables, one q at a time.

``F_nu`` are the Coulomb-orthonormal potentials ``sum_mu v zeta_mu (V^-1/2)_(mu nu)``.  This
module forms, on the ``('x', 'y')`` mesh,

    M_kappa[mu, nu] = int conj(F_mu) (Theta-weighted derivatives of F_nu),   kappa = 0..3,

from the tables of :mod:`gw.band_tail_moments`, and the transpose: matrices ``S_kappa``
turned into tables, so that ``sum_kappa Tr[S_kappa M_kappa]`` can be read off orbital by
orbital.  The rows ``F_nu(G)`` are split over all ranks.

Production distributed execution runs on Arch P-G: ``theta`` and pull accumulators are
column-pair-sharded in ``S_{2 zeta}`` G-space (:class:`S2ZetaGrid`, :class:`OrbitalSetG`,
:class:`PulledG`) and atoms are sharded ``O(N_at / P)`` (:class:`ShardedAtoms`), collapsing
to full-box 3D FFTs when ``n_blk == 1`` and streaming plane-block slabs when ``n_blk > 1``.
Compact single-device math helpers (:func:`right_factors`, :func:`pull_block`,
:func:`pulled_tables`, :func:`constant_field_rows`) are kept for unit tests and reference checks.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import hashlib
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from .band_tail_moments import N_LEFT, N_ORB, SECOND_POWER, cover_table, spread
from .wave_rows import (
    apply_face_to_wave_rows as _apply_face_to_wave_rows,
    compiled as _compiled,
    mirrored as _mirrored,
    pad_leading_to_mesh,
    padded as _padded,
    pair_real_rows as _pair_real,
    pair_rows as _pair,
    real_rows,
    unpair_rows as _unpair,
    wave_chunks as _wave_chunks,
)

# Back-compat alias for callers importing ``_pad_leading_to_mesh`` from this module.
_pad_leading_to_mesh = pad_leading_to_mesh

_BY_ROW = P(None, ("x", "y"), None)
_FACE = P(None, "x", "y")
_EACH_HALF = P(("x", "y"))
_G_SHARD = P(("x", "y"), None)
_G_SHARD_1D = P(("x", "y"),)
_AT_SHARD_2D = P(("x", "y"), None)
_AT_SHARD_3D = P(("x", "y"), None, None)
_AT_SHARD_4D = P(("x", "y"), None, None, None)
#: ``w_I`` of the first power is ``_HALF[I]`` times weight ``_FIRST[I]`` of the second.
_FIRST = (1, 5, 6, 7, 8)
_HALF = (0.5, 1.0, 1.0, 1.0, 1.0)
_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
#: 14 independent channels of ``waves.second`` (``second[1] == -0.5*(second[9]+second[12]+second[14])``).
_INDEP_SECOND = np.asarray((0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14), dtype=np.int32)
#: Total rows in :class:`Pulled.table`: ``t0 (1) + t1 (5) + t2 (25) + t3 (75) = 106``.
_PULLED_ROWS = 1 + N_LEFT + N_LEFT * N_LEFT + N_LEFT * len(SECOND_POWER)
#: Compressed G-space channel counts: 65 (general) / 42 (alias-free spectral derivative) + co[0].
THETA_COMPRESSED_65 = 65
THETA_COMPRESSED_42 = 42
#: Compressed G-space slope channel counts (``J >= 5`` identically zero): 15 (general) / 12 (alias-free).
PULL_SLOPE_15 = 15
PULL_SLOPE_12 = 12
#: Compressed G-space pull accumulator rows (drops the 5 redundant ``d3_1`` rows): ``1 + 30 + 70 = 101``.
ACC_G_ROWS = 1 + 6 * N_LEFT + N_LEFT * len(_INDEP_SECOND)
#: Symmetric 5x5 upper-triangle index table into the first 15 channels of 65-ch ``theta``.
_SYM5_IDX = (
    (0, 1, 2, 3, 4),
    (1, 5, 6, 7, 8),
    (2, 6, 9, 10, 11),
    (3, 7, 10, 12, 13),
    (4, 8, 11, 13, 14),
)
#: Symmetric 3x3 pair index into ``_PAIRS`` (offsets 0..5 for ``D_ab = theta[2+a, 2+b]``).
_D_PAIR_IDX = ((0, 1, 2), (1, 3, 4), (2, 4, 5))
#: Static float64 selector for left-index ``i = 1`` (scatter-free constant folding).
_MASK_I1 = np.asarray((0.0, 1.0, 0.0, 0.0, 0.0), dtype=np.float64)
#: Channel indices of ``(e2_14[4], t[1], t[3], t[8])`` inside ``both (26, b, n_r)`` in :func:`pull_block`.
_PULL_ATOM_CH = (4, 15, 17, 22)
#: Legacy test-monkeypatch hook (contractions run directly on stride-1 ``n_r``).
_R_L2_TARGET_BYTES = 24 << 20
#: Peak HBM floor/test-hook and budget-scaled cap for the row super-block buffer ``r_s``.
_R_SUPER_TILE_BYTES = 512 << 20
_R_SUPER_TILE_MAX_BYTES = 1 << 30
#: Plane-block slab budget cap (monkeypatchable in tests to force ``n_blk > 1`` on small grids).
_PLANE_SLAB_BYTES = 256 << 20
_PLANE_SLAB_MAX_BYTES = 2 << 30
#: Atom plane-slab tile width (sphere points per same-atom tile).
_ATOM_SLAB_TILE_M = 64


class Atoms(NamedTuple):
    """The atoms' spheres of grid points with one real basis each, for all orbital sets."""

    index: jax.Array                    # (n_at, n_s) into the flattened grid
    position: jax.Array                 # (n_at, n_s, 3), crystal, not wrapped
    basis: jax.Array                    # (n_at, n_s, r)
    cover: jax.Array                    # (n_r, m), see band_tail_moments.cover_table


class OrbitalSet(NamedTuple):
    """Single-device orbital average: tables, constant-field rows and atomic matrices."""

    theta: jax.Array                    # (N_LEFT, N_ORB, n_r)
    constant: jax.Array                 # (3, n_r)
    kernel: jax.Array | None            # (3, n_at, r, r)


class Waves(NamedTuple):
    """The plane waves of one q."""

    index: jax.Array                    # (n_G,) slot in the plan's compact box; pads outside
    second: jax.Array                   # (15, n_G) the weights of the second power
    phase: jax.Array | None             # (n_at, n_s) exp(2 pi i q.position)
    partner: jax.Array                  # (n_G,) slot of -G - 2q; pads: themselves


def make_waves(q_crys, g_int, live, *, cart, plan, position=None,
               skip_zero_phase: bool = True) -> tuple[Waves, bool]:
    """:class:`Waves` of ``g_int`` ``(n_G, 3)`` with ``live`` marking the real entries.

    The second result says whether ``q = -q`` and the list is closed under ``G -> -G - 2q``:
    then two fields may share a transform.  Host work, once per q.
    """
    q, g = np.asarray(q_crys, float), np.where(np.asarray(live)[:, None], g_int, 0).astype(np.int64)
    live, n = np.asarray(live, bool), len(g)
    grid = tuple(int(x) for x in plan.fft_grid)
    box = np.ravel_multi_index(tuple((g % np.asarray(grid)).T), grid)
    size = int(np.prod(plan.bbox_shape))
    index = np.where(live, plan.compact_box_index_np(np.where(live, box, 0)), size + np.arange(n))
    k = (g + q) @ np.asarray(cart, float)
    q2, m = np.sum(k * k, axis=1), -1j * k.T
    second = [q2 * q2, 2.0 * q2, *(4.0 * q2 * m[a] for a in range(3)), np.ones(n)]
    second += [2.0 * m[a] for a in range(3)]
    second += [4.0 * m[a] * m[b] * (1.0 if a == b else 2.0) for a, b in _PAIRS]
    partner, twice = np.arange(n), np.rint(2.0 * q).astype(np.int64)
    paired = bool(np.abs(2.0 * q - twice).max() < 1.0e-9)
    if paired:
        real = np.flatnonzero(live)
        if len(real) == 0:
            paired = False
        else:
            from common.gvec_fft_box import gvec_inversion_partner
            found_rel = gvec_inversion_partner(g[real], grid, require_complete=False, shift=twice)
            paired = bool(np.all(found_rel >= 0))
            if paired:
                partner[real] = real[found_rel]
    phase = (None if (position is None or (skip_zero_phase and np.all(q == 0.0)))
             else np.exp(2j * np.pi * (np.asarray(position) @ q)))
    return Waves(index.astype(np.int32), np.stack(second) * live, phase,
                 partner.astype(np.int32)), paired


# ---------------------------------------------------------------------------
# A constant potential does nothing
# ---------------------------------------------------------------------------

def _first_on_box(grid, g_cart):
    """The weights of the first power on the whole box at q = 0: ``(N_LEFT, *grid)``."""
    q2 = jnp.sum(g_cart * g_cart, axis=0) + 0j
    return jnp.stack([q2, jnp.ones_like(q2), *(-2j * g_cart[a] for a in range(3))]).reshape(
        N_LEFT, *grid)


def _low_pass_taper(g_norm, long_waves):
    """Smooth cosine low-pass taper keeping ``|G| < 0.7 long_waves``, fading to ``long_waves``."""
    lw = jnp.maximum(jnp.asarray(long_waves, dtype=jnp.float64), jnp.finfo(jnp.float64).tiny)
    return jnp.cos(0.5 * jnp.pi * jnp.clip((g_norm / lw - 0.7) / 0.3, 0.0, 1.0)) ** 2


def _low_pass_weights(grid, g_cart, long_waves):
    """Smooth G-space low-pass taper ``(*grid,)`` keeping ``|G| < 0.7 long_waves``."""
    return _low_pass_taper(jnp.sqrt(jnp.sum(g_cart ** 2, axis=0)).reshape(grid), long_waves)


def _low_pass(x, grid, g_cart, long_waves):
    """Keep ``|G| < 0.7 long_waves``, fade out to ``long_waves``.  Its own transpose."""
    from common.fft_helpers import SphereBoxPlan
    full = SphereBoxPlan.full(grid)
    w = _low_pass_weights(grid, g_cart, long_waves)
    y = full.rbox_to_compact(x.reshape(*x.shape[:-1], *grid) + 0j, norm="forward")
    return jnp.real(full.compact_to_rbox(w * y, norm="forward")).reshape(x.shape)


@lru_cache(maxsize=8)
def _constant_field_rows_program(grid: tuple, has_atoms: bool):
    from common.fft_helpers import SphereBoxPlan
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))

    def _run(theta, kernel, atoms, g_cart, long_waves):
        first = _first_on_box(grid, g_cart)
        w = _low_pass_weights(grid, g_cart, long_waves)
        t0, t1, t2 = theta[0, 1], theta[:, 1], theta[:, 5]
        if has_atoms:
            one = jnp.sum(atoms.basis, axis=1)
            atom_c = n_r * spread(
                jnp.einsum("asr,parq,aq->pas", atoms.basis, kernel, one), atoms.cover)
            t0 = t0 + atom_c[0]
            t1 = t1.at[1].add(atom_c[1])
            t2 = t2.at[1].add(atom_c[2])
        fields_in = jnp.concatenate([t0[None], t1, t2], axis=0).reshape(1 + 2 * N_LEFT, *grid) + 0j
        g_all = full.rbox_to_compact(fields_in, norm="forward")
        cf = jnp.conj(first)
        g_out = w * jnp.stack([
            g_all[0],
            jnp.sum(cf * g_all[1:1 + N_LEFT], axis=0),
            jnp.sum(cf * g_all[1 + N_LEFT:], axis=0),
        ], axis=0)
        return jnp.real(full.compact_to_rbox(g_out, norm="forward")).reshape(3, n_r)

    return jax.jit(_run)


def constant_field_rows(theta, kernel, atoms: Atoms | None, g_cart, *, grid, long_waves: float):
    """Single-device constant-field residual ``c (3, n_r)`` low-passed below ``long_waves``."""
    return _constant_field_rows_program(tuple(int(n) for n in grid), atoms is not None)(
        theta, kernel, atoms, g_cart, jnp.asarray(long_waves, dtype=jnp.float64))


# ---------------------------------------------------------------------------
# One block of fields on one device
# ---------------------------------------------------------------------------

def _scatter_second_14(waves: Waves, plan):
    """Scatter the 14 independent ``waves.second`` channels once onto ``plan``'s compact box."""
    return plan.scatter_to_compact(waves.second[_INDEP_SECOND], waves.index, compact_index=True)


def _to_waves(y, waves, plan):
    box = plan.rbox_to_compact(y.reshape(*y.shape[:-1], *plan.fft_grid), norm="forward")
    return plan.gather_from_compact(box, waves.index, compact_index=True)


def _on_atoms_gathered(s, waves, atoms):
    """Project already-gathered sphere values ``(*lead, n_at, n_s)`` onto ``atoms.basis``."""
    n_at, n_s = int(atoms.basis.shape[0]), int(atoms.basis.shape[1])
    s = s.reshape(-1, n_at, n_s)
    if waves.phase is not None:
        s = s * waves.phase[None, :, :]
    s_ri = jnp.concatenate([s.real, s.imag], axis=0)
    return lax.dot_general(s_ri, atoms.basis, (((2,), (1,)), ((1,), (0,))))


def _on_atoms(f_r, waves, atoms):
    """``basis^T F`` atom by atom: ``(*lead, n_r)`` to real ``(n_at, 2 * prod(lead), r)``."""
    m = int(np.prod(f_r.shape[:-1]))
    s = jnp.take(f_r.reshape(m, -1), atoms.index, axis=1)
    return _on_atoms_gathered(s, waves, atoms)


def _off_atoms_sphere_a0(kc, waves, atoms, n_r: int, n_sets: int, b: int):
    """Sphere values ``(b, n_sets, 3, n_at, n_s)`` complex128 from ``kc (n_at, 3*n_sets, 2*b, r)``."""
    s = jnp.einsum("atbr,asr->atbs", kc, atoms.basis)
    re, im = jnp.split(s, 2, axis=2)
    sc = lax.complex(re, im)
    if waves.phase is not None:
        sc = sc * jnp.conj(waves.phase)[:, None, None, :]
    n_at, n_s = int(atoms.basis.shape[0]), int(atoms.basis.shape[1])
    return (n_r * jnp.transpose(sc, (2, 1, 0, 3))).reshape(b, n_sets, 3, n_at, n_s)


def _off_atoms_sphere(kc, waves, atoms, n_r: int, n_sets: int, b: int):
    """Sphere values ``(b, n_sets, 3, n_at, n_s)`` complex128 ready for fused :func:`spread`."""
    s = jnp.einsum("tabr,asr->btas", kc, atoms.basis)
    re, im = jnp.split(s, 2, axis=0)
    sc = lax.complex(re, im)
    if waves.phase is not None:
        sc = sc * jnp.conj(waves.phase)[None, None]
    n_at, n_s = int(atoms.basis.shape[0]), int(atoms.basis.shape[1])
    return (n_r * sc).reshape(b, n_sets, 3, n_at, n_s)


def _first_box_from_sec14(sec14_box):
    """5 first-power weights ``(5, kx, ky, kz)`` derived from the 14 independent second-power boxes."""
    sec1_box = -0.5 * (sec14_box[8] + sec14_box[11] + sec14_box[13])
    return jnp.concatenate([(0.5 * sec1_box)[None], sec14_box[4:8]], axis=0)


def _left_weights(waves: Waves):
    """Tuple of 5 conjugate first-power G-space weights ``(n_G,)``."""
    return tuple(h * jnp.conj(waves.second[j]) for j, h in zip(_FIRST, _HALF))


def right_factors(x, waves: Waves, sets, atoms: Atoms | None, plan, *,
                  _sec14_box=None, _kernels=None, _left=None):
    """``R (set, 4, b, n_G)``: ``M_kappa[mu, nu] = sum_G conj(F_mu(G)) R[set, kappa, nu, G]``."""
    n_r, b, n_sets = int(np.prod(plan.fft_grid)), int(x.shape[0]), len(sets)
    sec14_box = _scatter_second_14(waves, plan) if _sec14_box is None else _sec14_box
    x_box = plan.scatter_to_compact(x, waves.index, compact_index=True)
    e2_14 = plan.compact_to_rbox(
        x_box[:, None] * sec14_box[None], norm="forward").reshape(b, 14, n_r)

    s_atom = None
    if atoms is not None:
        c = _on_atoms(e2_14[:, 4], waves, atoms)
        kernels = (jnp.concatenate([s.kernel for s in sets], axis=0)
                   if _kernels is None else _kernels)
        kc = jnp.einsum("tarq,abq->tabr", kernels, c)
        s_atom = _off_atoms_sphere(kc, waves, atoms, n_r, n_sets, b)

    mask_i1 = jnp.asarray(_MASK_I1)
    e1_0 = -0.25 * (e2_14[:, 8] + e2_14[:, 11] + e2_14[:, 13])
    e4, e5, e6, e7 = e2_14[:, 4], e2_14[:, 5], e2_14[:, 6], e2_14[:, 7]
    left = _left_weights(waves) if _left is None else _left

    out_sets = []
    for s_idx, s in enumerate(sets):
        th, co = s.theta, s.constant
        y0 = th[0, 0][None, :] * e4
        y1 = (th[0, 0][None, :] * e1_0 + (th[0, 1] - co[0])[None, :] * e4
              + th[0, 2][None, :] * e5 + th[0, 3][None, :] * e6 + th[0, 4][None, :] * e7)
        t1 = th[:, 1] - mask_i1[:, None] * co[1:2]
        y2 = (th[:, 0][None, :, :] * e1_0[:, None, :] + t1[None, :, :] * e4[:, None, :]
              + th[:, 2][None, :, :] * e5[:, None, :] + th[:, 3][None, :, :] * e6[:, None, :]
              + th[:, 4][None, :, :] * e7[:, None, :])
        if s_atom is not None:
            y1 = y1 + spread(s_atom[:, s_idx, 0], atoms.cover)
            y2 = y2 + mask_i1[None, :, None] * spread(s_atom[:, s_idx, 1], atoms.cover)[:, None, :]
        g012 = _to_waves(jnp.concatenate([y0[:, None, :], y1[:, None, :], y2], axis=1), waves, plan)

        h15 = -0.5 * th[:, 15]
        t5 = th[:, 5] - mask_i1[:, None] * co[2:3]
        y3 = th[:, 0][None, :, :] * e2_14[:, 0][:, None, :]
        for k in range(1, 14):
            col = k + 1
            w = t5 if k == 4 else (th[:, col] + h15 if k in (8, 11, 13) else th[:, col])
            y3 = y3 + w[None, :, :] * e2_14[:, k][:, None, :]
        if s_atom is not None:
            y3 = y3 + mask_i1[None, :, None] * spread(s_atom[:, s_idx, 2], atoms.cover)[:, None, :]
        g3_raw = _to_waves(y3, waves, plan)

        g2 = sum(left[i] * g012[:, 2 + i] for i in range(N_LEFT))
        g3 = sum(left[i] * g3_raw[:, i] for i in range(N_LEFT))
        out_sets.append(jnp.stack([g012[:, 0], g012[:, 1], g2, g3], axis=0))
    return jnp.stack(out_sets, axis=0)


class Pulled(NamedTuple):
    """What :func:`pull_block` accumulates: contiguous table ``(106, n_r)`` and atomic parts."""

    table: jax.Array                    # (106, n_r): [t0(1), t1(5), t2(25), t3(75)]
    kernel: jax.Array | None            # (3, n_at, r, r)

    @property
    def t0(self):
        return self.table[0]

    @property
    def t1(self):
        return self.table[1:1 + N_LEFT]

    @property
    def t2(self):
        base = 1 + N_LEFT
        return [self.table[base + i * N_LEFT : base + (i + 1) * N_LEFT] for i in range(N_LEFT)]

    @property
    def t3(self):
        base = 1 + N_LEFT + N_LEFT * N_LEFT
        n_sec = len(SECOND_POWER)
        return [self.table[base + i * n_sec : base + (i + 1) * n_sec] for i in range(N_LEFT)]


def empty_pull(n_r: int, atoms: Atoms | None) -> Pulled:
    kernel = (None if atoms is None else
              jnp.zeros((3, int(atoms.basis.shape[0]), int(atoms.basis.shape[2]),
                         int(atoms.basis.shape[2])), dtype=jnp.float64))
    return Pulled(jnp.zeros((_PULLED_ROWS, n_r), dtype=jnp.float64), kernel)


def _pull_both_rbox(x_b, yy_b, waves: Waves, plan, sec14_box, first_box, n_r: int):
    """Scatter ``x_b`` + ``yy_b`` once and run 1 batched 3D IFFT -> ``both (26, b, n_r)``."""
    b_loc = int(x_b.shape[0])
    xy_box = plan.scatter_to_compact(
        jnp.concatenate([x_b[None], yy_b], axis=0), waves.index, compact_index=True)
    x_box, y_box = xy_box[0], xy_box[1:]
    both_box = jnp.concatenate([
        sec14_box[:, None] * x_box[None], y_box[:2],
        first_box[:, None] * y_box[2:3], first_box[:, None] * y_box[3:4],
    ], axis=0)
    return plan.compact_to_rbox(both_box, norm="forward").reshape(26, b_loc, n_r)


def _pull_atom_proj(both, waves: Waves, atoms: Atoms, b_loc: int):
    """Gather the 4 atom channels directly from ``both (26, b, n_r)`` -> ``(c, zs)``."""
    s = jnp.stack([jnp.take(both[k], atoms.index, axis=1) for k in _PULL_ATOM_CH], axis=0)
    all_c = _on_atoms_gathered(s, waves, atoms).reshape(
        int(atoms.basis.shape[0]), 2, 4, b_loc, int(atoms.basis.shape[2]))
    return all_c[:, :, 0], all_c[:, :, 1:]


def _pull_core_parts(e2_14, t):
    """Stride-1 inner-product contractions ``(d0, d12 (6,5,n), d3_14 (5,14,n))``."""
    d0 = jnp.sum(t[0].real * e2_14[4].real + t[0].imag * e2_14[4].imag, axis=0)
    e1_0 = -0.25 * (e2_14[8] + e2_14[11] + e2_14[13])
    d12_0 = jnp.sum(t[1:7].real * e1_0[None].real + t[1:7].imag * e1_0[None].imag, axis=1)
    d12_14 = jnp.sum(
        t[1:7, None].real * e2_14[None, 4:8].real + t[1:7, None].imag * e2_14[None, 4:8].imag,
        axis=2)
    d12 = jnp.concatenate([d12_0[:, None, :], d12_14], axis=1)
    d3_14 = jnp.sum(
        t[7:12, None].real * e2_14[None, :].real + t[7:12, None].imag * e2_14[None, :].imag,
        axis=2)
    return d0, d12, d3_14


def pull_block(acc: Pulled, y, x, waves: Waves, atoms: Atoms | None, plan, *,
               _sec14_box=None, _first_box=None) -> Pulled:
    """Add the fields ``x (b, n_G)`` with ``y (4, b, n_G)``, ``y_kappa = conj(S_kappa) F``."""
    n_r, b = int(np.prod(plan.fft_grid)), int(x.shape[0])
    sec14_box = _scatter_second_14(waves, plan) if _sec14_box is None else _sec14_box
    first_box = _first_box_from_sec14(sec14_box) if _first_box is None else _first_box
    both = _pull_both_rbox(x, y, waves, plan, sec14_box, first_box, n_r)
    kernel = acc.kernel
    if atoms is not None:
        c, zs = _pull_atom_proj(both, waves, atoms, b)
        kernel = kernel + jnp.einsum("adkbr,adbq->karq", zs, c)
    d0, d12, d3_14 = _pull_core_parts(both[:14], both[14:])
    d3_1 = -0.5 * (d3_14[:, 8] + d3_14[:, 11] + d3_14[:, 13])
    d3 = jnp.concatenate([d3_14[:, :1], d3_1[:, None], d3_14[:, 1:]], axis=1)
    delta = jnp.concatenate([
        d0[None], d12.reshape(6 * N_LEFT, n_r), d3.reshape(N_LEFT * len(SECOND_POWER), n_r),
    ], axis=0)
    return Pulled(acc.table + delta, kernel)


def pulled_tables(acc: Pulled):
    """``(table (2, N_LEFT, N_ORB, n_r), constant (2, 3, n_r), kernel (2, 3, n_at, r, r))``."""
    n_r = int(acc.table.shape[1])
    half, first = jnp.asarray(_HALF)[:, None], np.asarray(_FIRST)
    base2 = 1 + N_LEFT
    base3 = base2 + N_LEFT * N_LEFT
    t0, t1 = acc.table[0], acc.table[1:base2]
    t2 = acc.table[base2:base3].reshape(N_LEFT, N_LEFT, n_r)
    t3 = acc.table[base3:].reshape(N_LEFT, len(SECOND_POWER), n_r)
    value = jnp.zeros((N_LEFT, N_ORB, n_r)).at[:, SECOND_POWER].set(t3)
    value = value.at[:, :N_LEFT].add(t2).at[0, :N_LEFT].add(t1).at[0, 0].add(t0)
    slope = jnp.zeros((N_LEFT, N_ORB, n_r)).at[:, :N_LEFT].set(3.0 * half * t3[:, first])
    slope = slope.at[0, :N_LEFT].add(2.0 * t2[1]).at[0, 0].add(t1[1])
    constant = -jnp.stack([jnp.stack([t1[1], t2[1, 1], t3[1, first[1]]]),
                           jnp.stack([2.0 * t2[1, 1], 3.0 * t3[1, first[1]], jnp.zeros(n_r)])])
    kernel = (None if acc.kernel is None else
              jnp.stack([acc.kernel, jnp.stack([2.0 * acc.kernel[1], 3.0 * acc.kernel[2],
                                                0.0 * acc.kernel[0]])]))
    return jnp.stack([value, slope]) / n_r, constant / n_r, kernel


# ---------------------------------------------------------------------------
# Field assembly on the mesh
# ---------------------------------------------------------------------------


def _even_part(f, partner):
    """Even part ``0.5 * (f + conj f(-G-2q))`` and max relative odd norm across all ranks."""
    mirror = jnp.conj(jnp.take(f, partner, axis=-1))
    odd = jnp.sum(jnp.abs(f - mirror) ** 2, axis=-1)
    size = jnp.sum(jnp.abs(f) ** 2, axis=-1)
    worst = jnp.sqrt(jnp.max(odd / jnp.where(size > 0, size, 1.0)))
    return 0.5 * (f + mirror), lax.pmax(worst, ("x", "y"))


def _compute_field_rows(zeta, h_inv, v, p: int):
    z = zeta[0]
    n, n_g = z.shape
    width, starts = _wave_chunks(n_g, 32.0 * p * n)
    return _apply_face_to_wave_rows(jnp.conj(h_inv[0]), _padded(z, width), starts, width, p)[:, :n_g] * v


@lru_cache(maxsize=4)
def field_program(mesh):
    """``F = v sum_mu zeta_mu (h^-1)^+_(mu nu)`` as rows ``(1, nu, n_G)`` like ``zeta``'s."""
    p = int(mesh.shape["x"])
    return _compiled(mesh, lambda zeta, h_inv, v: _compute_field_rows(zeta, h_inv, v, p)[None],
                     (_BY_ROW, _FACE, P()), _BY_ROW)


@lru_cache(maxsize=4)
def even_program(mesh):
    """The part of ``F`` with ``F(-G-2q) = conj F(G)``, and the largest relative odd part of a row."""
    def _even_field_rows(field, partner):
        even, odd = _even_part(field[0], partner)
        return even[None], odd
    return _compiled(mesh, _even_field_rows, (_BY_ROW, P()), (_BY_ROW, P()))


@lru_cache(maxsize=4)
def field_even_real_program(mesh):
    """Fused :func:`field_program` + :func:`even_program` returning ``float64`` :func:`real_rows` and ``odd``."""
    p = int(mesh.shape["x"])

    def _field_even_real_rows(zeta, h_inv, v, partner):
        even, odd = _even_part(_compute_field_rows(zeta, h_inv, v, p), partner)
        return real_rows(even)[None], odd
    return _compiled(mesh, _field_even_real_rows, (_BY_ROW, _FACE, P(), P()), (_BY_ROW, P()))


# ===========================================================================
# Arch P-G: G-Space Sharded theta_G / acc_G + Route-G Plane-Block Streaming
#           + Sharded O(N_at / P) Atoms
# ===========================================================================

def _r_super_cap_bytes(r_super_cap: int) -> int:
    import runtime.tiles as _tiles
    if int(r_super_cap) < (512 << 20):
        return min(int(_tiles.TILE_BYTES), int(r_super_cap))
    scaled = _tiles.static_cap_bytes(
        0.06, floor=int(r_super_cap), ceil=int(_R_SUPER_TILE_MAX_BYTES))
    return min(int(_tiles.TILE_BYTES), int(scaled))


def _plane_slab_cap_bytes(override: int | None = None) -> int:
    """Budget-scaled plane-block slab cap (honors monkeypatched ``_PLANE_SLAB_BYTES``)."""
    import runtime.tiles as _tiles
    raw = int(_PLANE_SLAB_BYTES if override is None else override)
    tile_b = int(_tiles.TILE_BYTES)
    if raw < (256 << 20):
        return max(1, min(tile_b, raw))
    from .stage_inventory import BAND_TAIL_PLANE_SLAB_CEIL, BAND_TAIL_SLAB_FRAC
    ceil_b = int(BAND_TAIL_PLANE_SLAB_CEIL) if int(_PLANE_SLAB_MAX_BYTES) == (2 << 30) else int(_PLANE_SLAB_MAX_BYTES)
    scaled = _tiles.static_cap_bytes(float(BAND_TAIL_SLAB_FRAC), floor=raw, ceil=ceil_b)
    return max(1, min(tile_b, int(scaled)) if tile_b < (1 << 30) else int(scaled))


def _left_hoist_cap_bytes() -> int:
    """Budget-scaled cap for hoisting ``_mirrored(left)`` across row super-blocks."""
    import runtime.tiles as _tiles
    from common.gpu_utils import device_budget_bytes

    tile_b = int(_tiles.TILE_BYTES)
    if tile_b < (1 << 30):
        return max(1, tile_b)
    budget = float(device_budget_bytes())
    scaled = int(0.15 * budget) if (np.isfinite(budget) and budget > 0.0) else 0
    return max(tile_b, scaled)


def choose_plane_blocks(
    grid, n_sets: int, *, axis: int | None = None, cap_bytes: int | None = None,
    n_channels: int | None = None,
) -> tuple[int, int, int]:
    """Return ``(axis, n_pg, n_blk)`` for Arch P-G plane-block streaming (``n_blk == 1`` when box fits)."""
    from common.wfn_transforms import _plane_geometry
    from runtime.tiles import tile_units
    grid_t = tuple(int(n) for n in grid)
    ax = int(np.argmax(grid_t)) if axis is None else int(axis)
    n_a, (n_b, n_c), _ = _plane_geometry(grid_t, ax)
    ch = 66 * max(1, int(n_sets)) if n_channels is None else max(1, int(n_channels))
    n_pg = tile_units(8.0 * float(ch) * float(n_b * n_c), n_a,
                      cap_bytes=_plane_slab_cap_bytes(cap_bytes), balanced=True)
    return ax, int(n_pg), int(-(-n_a // n_pg))


class S2ZetaDeviceTables(NamedTuple):
    """Per-rank sharded ``P(('x', 'y'), ...)`` index tables for :class:`S2ZetaGrid`."""

    g_int: jax.Array                    # (n_2z_pad, 3) int32 — signed Miller coords (0 on pad)
    compact_cell: jax.Array             # (n_2z_pad,) int32 — flat cell in sphere_plan_2z compact box
    partner_loc: jax.Array              # (n_2z_pad,) int32 — rank-local partner idx in [0, n_2z_loc)
    cyl_slot_loc: jax.Array             # (n_2z_pad,) int32 — col_in_rank * n_za + za_pos
    inv_cyl_loc: jax.Array              # (P * n_col_loc * n_za,) int32 — inverse of cyl_slot_loc
    valid: jax.Array                    # (n_2z_pad,) bool — True on live G, False on pad


_G_TABLES_SPEC = S2ZetaDeviceTables(
    _G_SHARD, _G_SHARD_1D, _G_SHARD_1D, _G_SHARD_1D, _G_SHARD_1D, _G_SHARD_1D,
)


def _meshgrid_g_int(gx, gy, gz) -> np.ndarray:
    ix, iy, iz = np.meshgrid(gx, gy, gz, indexing="ij")
    return np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=-1)


class S2ZetaGrid:
    """Column-pair-sharded active G-space grid ``S_{2 zeta}`` for Arch P-G (frozen, hashable)."""

    __slots__ = (
        "grid", "cart", "axis", "mesh_size", "is_full_box",
        "n_a", "n_b", "n_c", "b_ax", "c_ax", "n_r",
        "n_2z", "n_2z_loc", "n_2z_pad", "n_col", "n_col_loc", "n_za",
        "za", "sup_b", "sup_c", "kb", "kc", "sphere_plan_2z",
        "col_to_bc_compact", "bc_compact_to_col",
        "g_int_all", "flat_cell_all", "compact_cell_all",
        "partner_loc_all", "cyl_slot_loc_all", "inv_cyl_loc_all", "valid_all",
        "cache_key",
    )

    def __init__(self, grid: tuple[int, int, int], cart: np.ndarray, g_int: np.ndarray,
                 mesh_size: int, *, axis: int | None = None, is_full_box: bool = False):
        from types import SimpleNamespace
        from common.fft_helpers import SphereBoxPlan
        from common.gvec_fft_box import gvec_inversion_partner
        from common.wfn_transforms import _plane_geometry
        from isdf.route_g import zeta_plane_tables

        grid_t = tuple(int(v) for v in grid)
        cart_np = np.ascontiguousarray(cart, dtype=np.float64).reshape(3, 3)
        p_sz = max(1, int(mesh_size))
        ax = int(np.argmax(grid_t)) if axis is None else int(axis)
        n_a, (n_b, n_c), (b_ax, c_ax) = _plane_geometry(grid_t, ax)
        n_r = int(grid_t[0] * grid_t[1] * grid_t[2])

        g_arr = np.ascontiguousarray(g_int, dtype=np.int32).reshape(-1, 3)
        if g_arr.shape[0] == 0:
            g_arr = np.zeros((1, 3), dtype=np.int32)
        n_2z = int(g_arr.shape[0])
        flat_all = np.ravel_multi_index(tuple((g_arr % np.asarray(grid_t)).T), grid_t).astype(np.int32)

        zc, za, _ = zeta_plane_tables(
            g_arr.T[None, :, :], np.array([n_2z], dtype=np.int32), grid_t, ax,
            SimpleNamespace(carrier=n_2z))
        n_col, n_za = int(zc.size), int(za.size)
        ga_u = (g_arr[:, ax] % n_a).astype(np.int32)
        gb_u = (g_arr[:, b_ax] % n_b).astype(np.int32)
        gc_u = (g_arr[:, c_ax] % n_c).astype(np.int32)
        col_bc = gb_u * n_c + gc_u

        sup_b, sup_c = np.unique(gb_u).astype(np.int32), np.unique(gc_u).astype(np.int32)
        kb, kc = int(sup_b.size), int(sup_c.size)
        b_pos_map = np.full(n_b, -1, dtype=np.int32)
        b_pos_map[sup_b] = np.arange(kb, dtype=np.int32)
        c_pos_map = np.full(n_c, -1, dtype=np.int32)
        c_pos_map[sup_c] = np.arange(kc, dtype=np.int32)
        za_pos_map = np.full(n_a, -1, dtype=np.int32)
        za_pos_map[za] = np.arange(n_za, dtype=np.int32)

        sups_3d = [None, None, None]
        sups_3d[ax], sups_3d[b_ax], sups_3d[c_ax] = za, sup_b, sup_c
        sphere_plan_2z = SphereBoxPlan.from_supports(grid_t, *sups_3d)
        compact_all = sphere_plan_2z.compact_box_index_np(flat_all)

        # Group points by in-plane column and partition into conjugate pairs {col, -col}.
        order_col = np.argsort(col_bc, kind="stable")
        col_sorted = col_bc[order_col]
        col_breaks = np.flatnonzero(col_sorted[1:] != col_sorted[:-1]) + 1
        col_starts = np.concatenate(([0], col_breaks))
        col_ends = np.concatenate((col_breaks, [n_2z]))
        col_keys = col_sorted[col_starts]
        col_slices = {int(ck): order_col[int(st):int(en)]
                      for ck, st, en in zip(col_keys, col_starts, col_ends)}

        seen_c: set[int] = set()
        groups: list[tuple[int, list[int]]] = []
        zero_group: list[int] | None = None
        for ck in col_keys:
            c_i = int(ck)
            if c_i in seen_c:
                continue
            cb_i, cc_i = divmod(c_i, n_c)
            neg_c = ((-cb_i) % n_b) * n_c + ((-cc_i) % n_c)
            grp = ([c_i] if (neg_c == c_i or neg_c not in col_slices)
                   else ([c_i, neg_c] if c_i < neg_c else [neg_c, c_i]))
            seen_c.update(grp)
            if 0 in grp:
                zero_group = grp
            else:
                groups.append((sum(int(col_slices[m].size) for m in grp), grp))
        groups.sort(key=lambda item: (-item[0], item[1][0]))

        rank_cols: list[list[int]] = [[] for _ in range(p_sz)]
        rank_pts_cnt = [0] * p_sz
        if zero_group is not None:
            rank_cols[0].extend(zero_group)
            rank_pts_cnt[0] += sum(int(col_slices[m].size) for m in zero_group)
        for w, grp in groups:
            r_best = min(range(p_sz), key=lambda r: (rank_pts_cnt[r], len(rank_cols[r]), r))
            rank_cols[r_best].extend(grp)
            rank_pts_cnt[r_best] += w

        n_col_loc = max(1, max(len(rc) for rc in rank_cols))
        n_2z_loc = max(1, max(rank_pts_cnt))
        n_2z_pad = p_sz * n_2z_loc

        g_int_all = np.zeros((p_sz, n_2z_loc, 3), dtype=np.int32)
        flat_cell_all = np.full((p_sz, n_2z_loc), n_r, dtype=np.int32)
        compact_cell_all = np.full((p_sz, n_2z_loc), int(sphere_plan_2z.bbox_size), dtype=np.int32)
        partner_loc_all = np.broadcast_to(
            np.arange(n_2z_loc, dtype=np.int32)[None, :], (p_sz, n_2z_loc)).copy()
        cyl_slot_loc_all = np.full((p_sz, n_2z_loc), n_col_loc * n_za, dtype=np.int32)
        inv_cyl_loc_all = np.full((p_sz, n_col_loc * n_za), n_2z_loc, dtype=np.int32)
        valid_all = np.zeros((p_sz, n_2z_loc), dtype=bool)
        col_to_bc_compact = np.full((p_sz, n_col_loc), kb * kc, dtype=np.int32)
        bc_compact_to_col = np.full((kb * kc,), p_sz * n_col_loc, dtype=np.int32)

        for r, r_cols in enumerate(rank_cols):
            if not r_cols:
                continue
            pts_r = np.concatenate([col_slices[c_i] for c_i in r_cols])
            # Keep G=(0,0,0) at slot 0 of rank 0 for O(1) mean/residual access.
            if r == 0:
                z_pos = np.flatnonzero(flat_all[pts_r] == 0)
                if z_pos.size > 0 and int(z_pos[0]) != 0:
                    zp = int(z_pos[0])
                    pts_r = pts_r.copy()
                    pts_r[0], pts_r[zp] = pts_r[zp], pts_r[0]
            m_r = int(pts_r.size)
            g_int_all[r, :m_r] = g_arr[pts_r]
            flat_cell_all[r, :m_r] = flat_all[pts_r]
            compact_cell_all[r, :m_r] = compact_all[pts_r]
            valid_all[r, :m_r] = True
            partner_loc_all[r, :m_r] = gvec_inversion_partner(
                flat_all[pts_r], grid_t, require_complete=True)

            col_pos_local = {}
            for cj, c_i in enumerate(r_cols):
                col_pos_local[c_i] = cj
                cb_i, cc_i = divmod(c_i, n_c)
                bc_c = int(b_pos_map[cb_i]) * kc + int(c_pos_map[cc_i])
                col_to_bc_compact[r, cj] = bc_c
                bc_compact_to_col[bc_c] = r * n_col_loc + cj
            c_idx_r = np.fromiter((col_pos_local[int(c_i)] for c_i in col_bc[pts_r]),
                                  dtype=np.int32, count=m_r)
            cslots = c_idx_r * n_za + za_pos_map[ga_u[pts_r]]
            cyl_slot_loc_all[r, :m_r] = cslots
            inv_cyl_loc_all[r, cslots] = np.arange(m_r, dtype=np.int32)

        self.grid, self.cart, self.axis, self.mesh_size = grid_t, cart_np, ax, p_sz
        self.is_full_box = bool(is_full_box)
        self.n_a, self.n_b, self.n_c, self.b_ax, self.c_ax, self.n_r = n_a, n_b, n_c, b_ax, c_ax, n_r
        self.n_2z, self.n_2z_loc, self.n_2z_pad = n_2z, n_2z_loc, n_2z_pad
        self.n_col, self.n_col_loc, self.n_za = n_col, n_col_loc, n_za
        self.za, self.sup_b, self.sup_c, self.kb, self.kc = za, sup_b, sup_c, kb, kc
        self.sphere_plan_2z = sphere_plan_2z
        self.col_to_bc_compact = np.ascontiguousarray(col_to_bc_compact.reshape(-1), dtype=np.int32)
        self.bc_compact_to_col = np.ascontiguousarray(bc_compact_to_col, dtype=np.int32)
        self.g_int_all = np.ascontiguousarray(g_int_all.reshape(n_2z_pad, 3), dtype=np.int32)
        self.flat_cell_all = np.ascontiguousarray(flat_cell_all.reshape(n_2z_pad), dtype=np.int32)
        self.compact_cell_all = np.ascontiguousarray(compact_cell_all.reshape(n_2z_pad), dtype=np.int32)
        self.partner_loc_all = np.ascontiguousarray(partner_loc_all.reshape(n_2z_pad), dtype=np.int32)
        self.cyl_slot_loc_all = np.ascontiguousarray(cyl_slot_loc_all.reshape(n_2z_pad), dtype=np.int32)
        self.inv_cyl_loc_all = np.ascontiguousarray(
            inv_cyl_loc_all.reshape(p_sz * n_col_loc * n_za), dtype=np.int32)
        self.valid_all = np.ascontiguousarray(valid_all.reshape(n_2z_pad), dtype=bool)

        h = hashlib.blake2b(digest_size=12)
        for arr in (cart_np, self.za, self.sup_b, self.sup_c, self.col_to_bc_compact, self.flat_cell_all):
            h.update(arr.tobytes())
        self.cache_key = (grid_t, ax, p_sz, n_2z, n_2z_loc, n_col_loc, n_za, kb, kc, h.hexdigest())

    def __hash__(self) -> int:
        return hash(self.cache_key)

    def __eq__(self, other) -> bool:
        return isinstance(other, S2ZetaGrid) and self.cache_key == other.cache_key

    @classmethod
    def from_cutoff(
        cls, grid, cart, ecut_zeta_ry: float, mesh_size: int, *,
        axis: int | None = None, long_waves: float = 0.0, force_full_box: bool = False, sym=None,
    ) -> "S2ZetaGrid":
        """Build ``S_{2 zeta}`` for ``|G|^2 <= max(4 ecut_zeta_ry, long_waves^2)``, capped at box."""
        from vcoul import fft_box_axes, fft_box_g2
        grid_t = tuple(int(v) for v in grid)
        cart_np = np.asarray(cart, dtype=np.float64).reshape(3, 3)
        gx, gy, gz = (np.rint(a).astype(np.int32) for a in fft_box_axes(grid_t))
        inv_norms = np.linalg.norm(np.linalg.inv(cart_np), axis=0)
        half_strict = np.array([(n - 1) // 2 for n in grid_t], dtype=np.float64)
        e_box_strict = float(np.min((half_strict / np.maximum(inv_norms, 1.0e-30)) ** 2))
        e_2z = max(4.0 * float(ecut_zeta_ry), float(long_waves) ** 2)
        if bool(force_full_box) or (e_2z * (1.0 + 1.0e-6) >= e_box_strict):
            return cls(grid_t, cart_np, _meshgrid_g_int(gx, gy, gz), mesh_size, axis=axis, is_full_box=True)
        g2 = np.asarray(fft_box_g2(grid_t, bvec=cart_np, device=False), dtype=np.float64)
        nyq = ((2 * np.abs(gx) == grid_t[0])[:, None, None]
               | (2 * np.abs(gy) == grid_t[1])[None, :, None]
               | (2 * np.abs(gz) == grid_t[2])[None, None, :])
        keep = (~nyq) & (g2 <= e_2z * (1.0 + 1.0e-6))
        keep[0, 0, 0] = True
        sym_pair = _sym_mats_and_inverses(sym)
        if sym_pair is not None:
            arr_s, arr_rinv = sym_pair
            ix, iy, iz = np.nonzero(keep)
            g_keep = np.stack([gx[ix], gy[iy], gz[iz]], axis=-1).astype(np.int64)
            for s_mat, rinv_mat in zip(arr_s, arr_rinv):
                for g_rot in (g_keep @ s_mat, g_keep @ rinv_mat):
                    rx = g_rot[:, 0] % grid_t[0]
                    ry = g_rot[:, 1] % grid_t[1]
                    rz = g_rot[:, 2] % grid_t[2]
                    keep[rx, ry, rz] = True
            keep &= ~nyq
        ix, iy, iz = np.nonzero(keep)
        return cls(grid_t, cart_np, np.stack([gx[ix], gy[iy], gz[iz]], axis=-1),
                   mesh_size, axis=axis, is_full_box=False)

    @classmethod
    def from_plan(cls, plan, cart, mesh_size: int, *,
                  axis: int | None = None, full_box: bool = False) -> "S2ZetaGrid":
        """Build ``S_{2 zeta}`` covering ``S_plan - S_plan`` (or full box when near boundary)."""
        from vcoul import fft_box_axes
        grid_t = tuple(int(v) for v in plan.fft_grid)
        cart_np = np.asarray(cart, dtype=np.float64).reshape(3, 3)
        gx, gy, gz = (np.rint(a).astype(np.int32) for a in fft_box_axes(grid_t))
        bounds = tuple(2 * int(m) for m in plan.mode_bounds)
        if bool(full_box) or any(bounds[d] >= (grid_t[d] - 1) // 2 for d in range(3)):
            return cls(grid_t, cart_np, _meshgrid_g_int(gx, gy, gz), mesh_size, axis=axis, is_full_box=True)
        axes_kept = [ax_g[np.abs(ax_g) <= b] for ax_g, b in zip((gx, gy, gz), bounds)]
        return cls(grid_t, cart_np, _meshgrid_g_int(*axes_kept), mesh_size, axis=axis, is_full_box=False)

    def device_tables(self, mesh) -> S2ZetaDeviceTables:
        """Place per-rank sharded index tables on ``mesh`` (zero collectives, ``O(N_{2z}/P)``)."""
        from common.collectives import device_put_process_local
        if int(mesh.size) != self.mesh_size:
            raise ValueError(
                f"S2ZetaGrid.device_tables: mesh.size={int(mesh.size)} != grid.mesh_size={self.mesh_size}")
        sh_2d, sh_1d = NamedSharding(mesh, _G_SHARD), NamedSharding(mesh, _G_SHARD_1D)
        return S2ZetaDeviceTables(
            g_int=device_put_process_local(self.g_int_all, sh_2d),
            compact_cell=device_put_process_local(self.compact_cell_all, sh_1d),
            partner_loc=device_put_process_local(self.partner_loc_all, sh_1d),
            cyl_slot_loc=device_put_process_local(self.cyl_slot_loc_all, sh_1d),
            inv_cyl_loc=device_put_process_local(self.inv_cyl_loc_all, sh_1d),
            valid=device_put_process_local(self.valid_all, sh_1d),
        )


def _sym_mats_and_inverses(sym) -> tuple[np.ndarray, np.ndarray] | None:
    """Return exact integer ``(S, S^{-1})`` tables from ``sym.sym_matrices``, or ``None``."""
    raw_s = None if sym is None else getattr(sym, "sym_matrices", None)
    if raw_s is None:
        return None
    arr_s = np.asarray(raw_s, dtype=np.int64)
    if arr_s.ndim != 3 or arr_s.shape[1:] != (3, 3) or arr_s.shape[0] == 0:
        return None
    rinv = np.rint(np.linalg.inv(arr_s.astype(np.float64))).astype(np.int64)
    return arr_s, rinv


def is_alias_free_wfn_grid(box_index, grid, *, sym=None) -> bool:
    """True iff every ``g_2 - g_1`` of the WFN sphere lies strictly inside the non-Nyquist box."""
    from common.gvec_fft_box import box_cells_to_miller, has_nyquist_cells
    grid_t = tuple(int(v) for v in grid)
    idx = np.asarray(box_index, dtype=np.int32)
    idx = idx[None, :] if idx.ndim == 1 else idx
    n_r = int(grid_t[0] * grid_t[1] * grid_t[2])
    sym_pair = _sym_mats_and_inverses(sym)
    for row in idx:
        live = (row >= 0) & (row < n_r)
        if not bool(live.any()):
            continue
        live_cells = row[live]
        if has_nyquist_cells(live_cells, grid_t):
            return False
        g_live, _ = box_cells_to_miller(live_cells, grid_t, xp=np)
        if any(2 * int(sp) >= grid_t[d] for d, sp in enumerate(np.max(g_live, axis=0) - np.min(g_live, axis=0))):
            return False
        if sym_pair is not None:
            arr_s, arr_rinv = sym_pair
            for s_mat, rinv_mat in zip(arr_s, arr_rinv):
                for g_rot in (g_live @ s_mat, g_live @ rinv_mat):
                    if any(2 * int(sp) >= grid_t[d] for d, sp in enumerate(np.max(g_rot, axis=0) - np.min(g_rot, axis=0))):
                        return False
    return True


def _from_real_rows_axis0(row, partner_loc):
    """Reconstruct complex Hermitian modes ``(n_2z_loc, ...)`` from ``float64`` ``real_rows``."""
    m = jnp.take(row, partner_loc, axis=0)
    return 0.5 * lax.complex(row + m, m - row)


def _real_rows_to_paired_complex(r_loc, partner_loc):
    """Pack ``(n_2z_loc, n_ch)`` real-row fields into ``(n_2z_loc, ceil(n_ch/2))`` complex pairs."""
    if int(r_loc.shape[-1]) % 2:
        r_loc = jnp.concatenate([r_loc, jnp.zeros((int(r_loc.shape[0]), 1), dtype=r_loc.dtype)], axis=-1)
    re, ro = r_loc[:, 0::2], r_loc[:, 1::2]
    me, mo = jnp.take(re, partner_loc, axis=0), jnp.take(ro, partner_loc, axis=0)
    return lax.complex(0.5 * (re + me + ro - mo), 0.5 * (-re + me + ro + mo))


def _paired_complex_to_real_rows(z_loc, partner_loc, n_ch: int):
    """Unpack ``(n_2z_loc, n_pairs)`` complex Fourier pairs back to ``(n_2z_loc, n_ch)`` real rows."""
    m = jnp.take(z_loc, partner_loc, axis=0)
    a = 0.5 * ((z_loc.real + m.real) - (z_loc.imag - m.imag))
    b = 0.5 * ((z_loc.imag + m.imag) + (z_loc.real - m.real))
    return jnp.stack([a, b], axis=-1).reshape(int(z_loc.shape[0]), -1)[:, :int(n_ch)]


def _hermitian_real_rows(z, partner_loc, valid_loc):
    """Symmetrize complex G-modes under ``G <-> -G``, take ``real_rows``, and zero padded slots."""
    ze = 0.5 * (z + jnp.conj(jnp.take(z, partner_loc, axis=0)))
    mask = valid_loc.reshape((int(z.shape[0]),) + (1,) * (z.ndim - 1))
    return jnp.where(mask, real_rows(ze), 0.0)


def _g_paired_to_rbox(z_loc, cell_all, plan_2z, n_r: int):
    """Gather paired complex ``(n_2z_loc, k)`` -> 3D IFFT -> replicated ``(2k, n_r)`` float64."""
    z_all = lax.all_gather(z_loc, ("x", "y"), axis=0, tiled=True)
    box = plan_2z.scatter_to_compact(jnp.swapaxes(z_all, 0, 1), cell_all, compact_index=True)
    rc = plan_2z.compact_to_rbox(box, norm="forward").reshape(int(z_loc.shape[1]), n_r)
    return jnp.stack([rc.real, rc.imag], axis=1).reshape(2 * int(z_loc.shape[1]), n_r)


def _g_real_rows_to_rbox(rr_loc, partner_loc, cell_all, plan_2z, n_r: int):
    """Paired 2-for-1 G-space ``(n_2z_loc, 2k)`` real_rows -> replicated ``(2k, n_r)`` float64."""
    return _g_paired_to_rbox(_real_rows_to_paired_complex(rr_loc, partner_loc), cell_all, plan_2z, n_r)


def _rbox_real_to_g_psum_scatter(arr_r, cell_all, partner_loc, plan_2z, grid_t):
    """Pack ``(n_ch, n_r)`` real fields 2-for-1 -> 3D FFT -> ``ordered_psum_scatter`` -> ``(n_2z_loc, n_ch)``."""
    from lxkit import ordered_psum_scatter
    n_ch, n_r = int(arr_r.shape[0]), int(arr_r.shape[1])
    if n_ch % 2:
        arr_r = jnp.concatenate([arr_r, jnp.zeros((1, n_r), dtype=jnp.float64)], axis=0)
    cplx = lax.complex(arr_r[0::2], arr_r[1::2]).reshape(-1, *grid_t)
    box = plan_2z.rbox_to_compact(cplx, norm="forward")
    g_all = jnp.swapaxes(plan_2z.gather_from_compact(box, cell_all, compact_index=True), 0, 1)
    g_loc = ordered_psum_scatter(g_all, ("x", "y"), scatter_dimension=0, tiled=True)
    return _paired_complex_to_real_rows(g_loc, partner_loc, n_ch)


def compress_theta_g_local(th_g_loc, co_g_loc, *, alias_free: bool):
    """Compress rank-local ``(n_2z_loc, 5, 16)`` or pre-compressed ``(n_2z_loc, 42|65)`` + ``(n_2z_loc, 3)``."""
    co0 = co_g_loc[:, 0:1]
    if th_g_loc.ndim == 2:
        n_ch = int(th_g_loc.shape[1])
        want = THETA_COMPRESSED_42 if alias_free else THETA_COMPRESSED_65
        if n_ch != want:
            raise ValueError(
                f"compress_theta_g_local: got pre-compressed {n_ch} channels with "
                f"alias_free={alias_free}; expected {want}."
            )
        slot_11, slot_15 = (2, 16) if alias_free else (5, 19)
        return th_g_loc.at[:, slot_11].add(-co_g_loc[:, 1]).at[:, slot_15].add(-co_g_loc[:, 2]), co0
    h15 = -0.5 * th_g_loc[:, :, 15]
    t11, t15 = th_g_loc[:, 1, 1] - co_g_loc[:, 1], th_g_loc[:, 1, 5] - co_g_loc[:, 2]
    cols58 = [t15 if (i == 1 and col == 5) else th_g_loc[:, i, col]
              for i in range(N_LEFT) for col in range(5, 9)]
    if not alias_free:
        sym5 = [t11 if (i == 1 and j == 1) else th_g_loc[:, i, j]
                for i in range(N_LEFT) for j in range(i, N_LEFT)]
        cols914 = [th_g_loc[:, i, col] + (h15[:, i] if col in (9, 12, 14) else 0.0)
                   for i in range(N_LEFT) for col in range(9, 15)]
        return jnp.stack([*sym5, *cols58, *cols914], axis=-1), co0
    d_ab = [th_g_loc[:, 2 + a, 2 + b] for a, b in _PAIRS]
    row1_914 = [th_g_loc[:, 1, col] + (h15[:, 1] if col in (9, 12, 14) else 0.0) for col in range(9, 15)]
    ch42 = [th_g_loc[:, 0, 0], th_g_loc[:, 0, 1], t11,
            th_g_loc[:, 1, 2], th_g_loc[:, 1, 3], th_g_loc[:, 1, 4],
            *d_ab, *cols58, *row1_914, h15[:, 0], h15[:, 2], h15[:, 3], h15[:, 4]]
    return jnp.stack(ch42, axis=-1), co0


def expand_theta_g_local(theta_g_loc, co0_g_loc, g_cart_loc, partner_loc, valid_loc, *, alias_free: bool):
    """Expand rank-local ``(n_2z_loc, 42 or 65)`` + ``co0_g (n_2z_loc, 1)`` -> ``(n_2z_loc, 66)``."""
    if not alias_free:
        return jnp.where(valid_loc[:, None], jnp.concatenate([theta_g_loc, co0_g_loc], axis=-1), 0.0)
    r = theta_g_loc
    rn = jnp.take(r, partner_loc, axis=0)
    g3 = (g_cart_loc[:, 0], g_cart_loc[:, 1], g_cart_loc[:, 2])
    c00, c01, c11 = r[:, 0], r[:, 1], r[:, 2]
    d_ab = [r[:, 6 + p] for p in range(6)]
    row0_914 = [-0.5 * g3[a] * g3[b] * c00 - d_ab[p] + (r[:, 38] if a == b else 0.0)
                for p, (a, b) in enumerate(_PAIRS)]
    rows234_914 = [
        -0.5 * (g3[c] * rn[:, 6 + _D_PAIR_IDX[a][b]]
                + g3[b] * rn[:, 6 + _D_PAIR_IDX[a][c]]
                - g3[a] * rn[:, 6 + _D_PAIR_IDX[b][c]])
        + (r[:, 39 + a] if b == c else 0.0)
        for a in range(3) for b, c in _PAIRS
    ]
    out = jnp.stack([
        c00, c01, *(-0.5 * g3[a] * rn[:, 0] for a in range(3)), c11, *(r[:, 3 + a] for a in range(3)),
        *d_ab, *(r[:, 12 + k] for k in range(20)), *row0_914, *(r[:, 32 + p] for p in range(6)),
        *rows234_914, co0_g_loc[:, 0],
    ], axis=-1)
    return jnp.where(valid_loc[:, None], out, 0.0)


def _pull_val_80_to_65_local(val_g_loc):
    """Fold ``(n_2z_loc, 5, 16)`` pull value table to 65 channels (symmetric 5x5 + drop redundant col 15)."""
    sym5 = [
        val_g_loc[:, i, i] if i == j else (val_g_loc[:, i, j] + val_g_loc[:, j, i])
        for i in range(N_LEFT) for j in range(i, N_LEFT)
    ]
    cols58 = [val_g_loc[:, i, col] for i in range(N_LEFT) for col in range(5, 9)]
    cols914 = [val_g_loc[:, i, col] for i in range(N_LEFT) for col in range(9, 15)]
    return jnp.stack([*sym5, *cols58, *cols914], axis=-1)


def _pull_65_to_42_adjoint_local(t65_loc, g_cart_loc, partner_loc, valid_loc):
    """Exact G-space linear adjoint ``E^T`` of ``expand_theta_g_local(..., alias_free=True)[:, :65]``.

    Satisfies ``vdot(T_65, E(theta_42)) == vdot(E^T(T_65), theta_42)`` to machine precision on any grid
    (using ``g3_n = take(g_cart_loc, partner_loc, axis=0)`` so ``(diag(g) P)^T = P diag(g)`` even on Nyquist).
    """
    t = jnp.where(valid_loc[:, None], t65_loc, 0.0)
    tn = jnp.take(t, partner_loc, axis=0)
    g3 = (g_cart_loc[:, 0], g_cart_loc[:, 1], g_cart_loc[:, 2])
    g_n = jnp.take(g_cart_loc, partner_loc, axis=0)
    g3n = (g_n[:, 0], g_n[:, 1], g_n[:, 2])

    c0 = (
        t[:, 0]
        - 0.5 * sum(g3n[a] * tn[:, 2 + a] for a in range(3))
        - 0.5 * sum(g3[a] * g3[b] * t[:, 35 + p] for p, (a, b) in enumerate(_PAIRS))
    )
    d_acc = [t[:, 9 + q] - t[:, 35 + q] for q in range(6)]
    for a in range(3):
        for p, (b, c) in enumerate(_PAIRS):
            tn_ap = tn[:, 47 + 6 * a + p]
            d_acc[_D_PAIR_IDX[a][b]] = d_acc[_D_PAIR_IDX[a][b]] - 0.5 * g3n[c] * tn_ap
            d_acc[_D_PAIR_IDX[a][c]] = d_acc[_D_PAIR_IDX[a][c]] - 0.5 * g3n[b] * tn_ap
            d_acc[_D_PAIR_IDX[b][c]] = d_acc[_D_PAIR_IDX[b][c]] + 0.5 * g3n[a] * tn_ap
    c38 = t[:, 35] + t[:, 38] + t[:, 40]
    c39_41 = [t[:, 47 + 6 * a] + t[:, 47 + 6 * a + 3] + t[:, 47 + 6 * a + 5] for a in range(3)]
    out42 = jnp.stack([
        c0, t[:, 1], t[:, 5],
        t[:, 6], t[:, 7], t[:, 8],
        *d_acc,
        *(t[:, 15 + k] for k in range(20)),
        *(t[:, 41 + p] for p in range(6)),
        c38, *c39_41,
    ], axis=-1)
    return jnp.where(valid_loc[:, None], out42, 0.0)


def compress_pull_value_g_local(table_val_g_loc, g_cart_loc, partner_loc, valid_loc, *, alias_free: bool):
    """Compress rank-local pull value table ``(n_2z_loc, 5, 16)`` -> ``(n_2z_loc, 42 or 65)``."""
    t65 = _pull_val_80_to_65_local(table_val_g_loc)
    if not alias_free:
        return jnp.where(valid_loc[:, None], t65, 0.0)
    return _pull_65_to_42_adjoint_local(t65, g_cart_loc, partner_loc, valid_loc)


def compress_pull_slope_g_local(table_slp_g_loc, g_cart_loc, partner_loc, valid_loc, *, alias_free: bool):
    """Compress rank-local pull slope table ``(n_2z_loc, 5, 16)`` (zeros for ``J >= 5``) -> ``(n_2z_loc, 12 or 15)``."""
    s15 = jnp.stack([
        table_slp_g_loc[:, i, i] if i == j else (table_slp_g_loc[:, i, j] + table_slp_g_loc[:, j, i])
        for i in range(N_LEFT) for j in range(i, N_LEFT)
    ], axis=-1)
    s15 = jnp.where(valid_loc[:, None], s15, 0.0)
    if not alias_free:
        return s15
    s15n = jnp.take(s15, partner_loc, axis=0)
    g_n = jnp.take(g_cart_loc, partner_loc, axis=0)
    c0 = s15[:, 0] - 0.5 * (g_n[:, 0] * s15n[:, 2] + g_n[:, 1] * s15n[:, 3] + g_n[:, 2] * s15n[:, 4])
    out12 = jnp.stack([
        c0, s15[:, 1], s15[:, 5], s15[:, 6], s15[:, 7], s15[:, 8],
        s15[:, 9], s15[:, 10], s15[:, 11], s15[:, 12], s15[:, 13], s15[:, 14],
    ], axis=-1)
    return jnp.where(valid_loc[:, None], out12, 0.0)


def constant_field_rows_g_local(
    th_01, th_col1, th_col5, atom_c_g, g_cart_loc, partner_loc, valid_loc, long_waves,
):
    """Rank-local G-space ``constant_field_rows`` returning ``(n_2z_loc, 3)`` ``real_rows``."""
    t0, t1, t2 = th_01, th_col1, th_col5
    if atom_c_g is not None:
        t0 = t0 + atom_c_g[:, 0]
        t1 = t1.at[:, 1].add(atom_c_g[:, 1])
        t2 = t2.at[:, 1].add(atom_c_g[:, 2])
    g_all = _from_real_rows_axis0(jnp.concatenate([t0[:, None], t1, t2], axis=1), partner_loc)
    q2 = jnp.sum(g_cart_loc * g_cart_loc, axis=1) + 0j
    cf = jnp.stack([q2, jnp.ones_like(q2), *(2j * g_cart_loc[:, a] for a in range(3))], axis=1)
    w = _low_pass_taper(jnp.sqrt(jnp.sum(g_cart_loc * g_cart_loc, axis=1)), long_waves)
    g_out_c = w[:, None] * jnp.stack([
        g_all[:, 0], jnp.sum(cf * g_all[:, 1:6], axis=1), jnp.sum(cf * g_all[:, 6:11], axis=1),
    ], axis=1)
    return _hermitian_real_rows(g_out_c, partner_loc, valid_loc)


@partial(jax.tree_util.register_dataclass,
         data_fields=("theta", "constant", "kernel", "g_tables"),
         meta_fields=("g_grid", "alias_free"))
@dataclass(frozen=True)
class OrbitalSetG:
    """Arch P-G sharded orbital set: ``O(N_{2z}/P)`` G-space ``theta`` and ``O(N_at/P)`` ``kernel``."""

    theta: jax.Array                    # (n_2z_pad, 42 or 65) float64, P(("x", "y"), None)
    constant: jax.Array                 # (n_2z_pad, 1) float64, P(("x", "y"), None) [co[0]]
    kernel: jax.Array | None            # (n_at_pad, 3, r, r) float64, P(("x", "y"), None, None, None)
    g_tables: S2ZetaDeviceTables
    g_grid: S2ZetaGrid
    alias_free: bool = False

    def to_rbox_66(self, mesh) -> jax.Array:
        """Reconstruct dense ``(66, n_r)`` real-space channels (diagnostics / unit tests)."""
        return expand_orbital_set_g_to_rbox_program(
            mesh, self.g_grid, self.alias_free)(self.theta, self.constant, self.g_tables)


@partial(jax.tree_util.register_dataclass,
         data_fields=("basis", "atom_id", "grid_off", "s_id", "cover"),
         meta_fields=("n_blk", "n_pg", "axis", "tile_m", "n_tiles_own", "slab_grid_size", "m_cov"))
@dataclass(frozen=True)
class AtomSlabs:
    """Load-balanced plane-slab atom shards (all leading-axis ``P(('x', 'y'), ...)``)."""

    basis: jax.Array                    # (P * K_own, n_blk, M, r) float64
    atom_id: jax.Array                  # (P * K_own, n_blk) int32 (n_atoms on pad)
    grid_off: jax.Array                 # (P * K_own, n_blk, M) int32 (n_pg * ps on pad)
    s_id: jax.Array                     # (P * K_own, n_blk, M) int32 (0 on pad)
    cover: jax.Array                    # (P * slab_grid_loc, n_blk, m_cov) int32
    n_blk: int
    n_pg: int
    axis: int
    tile_m: int
    n_tiles_own: int
    slab_grid_size: int
    m_cov: int


@partial(jax.tree_util.register_dataclass,
         data_fields=("index", "basis", "counts", "cover_sharded", "slabs"),
         meta_fields=("n_atoms", "n_s", "rank", "grid", "axis", "n_r_pad", "m_cov_full"))
@dataclass(frozen=True)
class ShardedAtoms:
    """Sharded ``O(N_at / P)`` atoms across ``('x', 'y')`` (zero replicated ``basis`` or ``cover``)."""

    index: jax.Array                    # (n_at_pad, n_s) int32, P(("x", "y"), None)
    basis: jax.Array                    # (n_at_pad, n_s, r) float64, P(("x", "y"), None, None)
    counts: jax.Array                   # (n_at_pad,) int32, P(("x", "y"),)
    cover_sharded: jax.Array | None     # (n_r_pad, m_cov) int32, P(("x", "y"), None) for n_blk == 1
    slabs: AtomSlabs | None             # pre-packed plane-slab shards for n_blk > 1
    n_atoms: int
    n_s: int
    rank: int
    grid: tuple[int, int, int]
    axis: int = 0
    n_r_pad: int = 0
    m_cov_full: int = 0


@partial(jax.tree_util.register_dataclass,
         data_fields=("table", "kernel", "g_tables"),
         meta_fields=("g_grid", "n_atoms", "rank"))
@dataclass(frozen=True)
class PulledG:
    """Arch P-G sharded pull accumulator: ``table (n_2z_pad, 101)`` and ``kernel (n_at_pad, 3, r, r)``."""

    table: jax.Array                    # (n_2z_pad, 101) float64, P(("x", "y"), None)
    kernel: jax.Array | None            # (n_at_pad, 3, r, r) float64, P(("x", "y"), None, None, None)
    g_tables: S2ZetaDeviceTables
    g_grid: S2ZetaGrid
    n_atoms: int = 0
    rank: int = 0


def _load_host_idx_cnt(atoms: ShardedAtoms, index_host, counts_host) -> tuple[np.ndarray, np.ndarray]:
    from common.collectives import gather_to_host
    n_at = int(atoms.n_atoms)
    idx_h = (np.asarray(gather_to_host(atoms.index), dtype=np.int32)[:n_at]
             if index_host is None else np.asarray(index_host, dtype=np.int32)[:n_at])
    cnt_h = (np.asarray(gather_to_host(atoms.counts), dtype=np.int32)[:n_at]
             if counts_host is None else np.asarray(counts_host, dtype=np.int32)[:n_at])
    return idx_h, cnt_h


def _build_cover_sharded(idx_h, cnt_h, n_at: int, n_at_pad: int, n_s: int, n_r: int, mesh,
                         cover_host=None) -> tuple[jax.Array, int, int]:
    from common.collectives import device_put_process_local
    cov_np = (cover_table(idx_h, cnt_h, n_r) if cover_host is None
              else np.asarray(cover_host, dtype=np.int32))
    cov_pad = pad_leading_to_mesh(cov_np, int(mesh.size), pad_val=n_at_pad * n_s)
    if n_at_pad != n_at:
        cov_pad = np.where(cov_pad >= n_at * n_s, n_at_pad * n_s, cov_pad)
    return device_put_process_local(cov_pad, NamedSharding(mesh, _G_SHARD)), int(cov_pad.shape[0]), int(cov_np.shape[1])


def build_sharded_atoms(
    index_all, basis_own_or_all, counts_all, mesh, *,
    grid: tuple[int, int, int], n_atoms: int, axis: int | None = None,
    n_blk: int = 1, n_pg: int | None = None, basis_is_sharded: bool = False,
    cover_host: np.ndarray | None = None,
) -> ShardedAtoms:
    """Construct :class:`ShardedAtoms` sharded ``O(N_at / P)`` across ``mesh``."""
    from common.collectives import device_put_process_local
    grid_t = tuple(int(v) for v in grid)
    ax = int(np.argmax(grid_t)) if axis is None else int(axis)
    p_sz, n_r, n_at = int(mesh.size), int(np.prod(grid_t)), int(n_atoms)
    idx_np = np.asarray(index_all, dtype=np.int32)[:n_at]
    cnt_np = np.asarray(counts_all, dtype=np.int32)[:n_at]
    n_s = int(idx_np.shape[1])
    idx_pad = pad_leading_to_mesh(idx_np, p_sz, pad_val=0)
    idx_dev = device_put_process_local(idx_pad, NamedSharding(mesh, _AT_SHARD_2D))
    cnt_dev = device_put_process_local(pad_leading_to_mesh(cnt_np, p_sz, pad_val=0),
                                       NamedSharding(mesh, _G_SHARD_1D))
    if basis_is_sharded:
        basis_dev, rank = basis_own_or_all, int(basis_own_or_all.shape[2])
    else:
        b_np = np.asarray(basis_own_or_all, dtype=np.float64)[:n_at]
        rank = int(b_np.shape[2])
        basis_dev = device_put_process_local(pad_leading_to_mesh(b_np, p_sz, pad_val=0.0),
                                             NamedSharding(mesh, _AT_SHARD_3D))
    if int(n_blk) <= 1:
        cov_dev, n_r_pad, m_cov = _build_cover_sharded(
            idx_np, cnt_np, n_at, int(idx_pad.shape[0]), n_s, n_r, mesh, cover_host=cover_host)
        return ShardedAtoms(idx_dev, basis_dev, cnt_dev, cov_dev, None,
                            n_at, n_s, rank, grid_t, ax, n_r_pad, m_cov)
    atoms_base = ShardedAtoms(idx_dev, basis_dev, cnt_dev, None, None, n_at, n_s, rank, grid_t, ax)
    n_pg_use = (-(-grid_t[ax] // int(n_blk))) if n_pg is None else int(n_pg)
    return ensure_atom_slabs(atoms_base, mesh, n_pg=n_pg_use, n_blk=int(n_blk), axis=ax,
                             index_host=idx_np, counts_host=cnt_np)


@lru_cache(maxsize=8)
def _pack_atom_slabs_local_program(mesh):
    def local(basis_own, src_a_loc, src_s_loc, live_loc):
        return jnp.where(live_loc[..., None], basis_own[src_a_loc, src_s_loc], 0.0)
    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(_AT_SHARD_3D, _AT_SHARD_3D, _AT_SHARD_3D, _AT_SHARD_3D),
        out_specs=_AT_SHARD_4D, check_vma=False))


@lru_cache(maxsize=8)
def _pack_atom_slabs_a2a_program(mesh, k_own: int, n_blk: int, tile_m: int):
    from lxkit import all_to_all

    def local(basis_own, send_a, send_s, send_live, recv_idx, recv_live):
        pts = jnp.where(send_live[0][..., None], basis_own[send_a[0], send_s[0]], 0.0)
        exchanged = all_to_all(pts, ("x", "y"), split_axis=0, concat_axis=0, tiled=True)
        out = jnp.take(exchanged.reshape(-1, int(basis_own.shape[-1])), recv_idx[0],
                       axis=0, mode="fill", fill_value=0.0)
        return jnp.where(recv_live[0][..., None], out, 0.0).reshape(k_own, n_blk, tile_m, -1)

    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(_AT_SHARD_3D, _AT_SHARD_3D, _AT_SHARD_3D, _AT_SHARD_3D, _AT_SHARD_2D, _AT_SHARD_2D),
        out_specs=_AT_SHARD_4D, check_vma=False))


def ensure_atom_slabs(
    atoms: ShardedAtoms, mesh, *, n_pg: int, n_blk: int, axis: int,
    index_host: np.ndarray | None = None, counts_host: np.ndarray | None = None,
) -> ShardedAtoms:
    """Ensure ``atoms.slabs`` is packed for ``(n_blk, n_pg, axis)`` (no-op if already matching)."""
    n_blk_i, n_pg_i, ax = int(n_blk), int(n_pg), int(axis)
    if (atoms.slabs is not None and atoms.slabs.n_blk == n_blk_i
            and atoms.slabs.n_pg == n_pg_i and atoms.slabs.axis == ax):
        return atoms

    from common.collectives import device_put_process_local
    from common.wfn_transforms import _plane_geometry, plane_split

    p_sz, grid_t = int(mesh.size), atoms.grid
    _, (n_b, n_c), _ = _plane_geometry(grid_t, ax)
    ps = n_b * n_c
    slab_grid_size = n_pg_i * ps
    n_at, n_s = int(atoms.n_atoms), int(atoms.n_s)
    n_own = int(atoms.basis.shape[0]) // p_sz
    tile_m = min(_ATOM_SLAB_TILE_M, max(1, n_s))
    idx_h, cnt_h = _load_host_idx_cnt(atoms, index_host, counts_host)

    tiles_per_slab: list[list[tuple[int, int, np.ndarray, np.ndarray]]] = [[] for _ in range(n_blk_i)]
    owner_counts = np.zeros((p_sz, n_blk_i), dtype=np.int32)
    for a in range(n_at):
        c_a = int(cnt_h[a])
        if c_a <= 0:
            continue
        coord_a, inp_a = plane_split(idx_h[a, :c_a], grid_t, ax)
        p_arr = coord_a // n_pg_i
        off_arr = (coord_a - p_arr * n_pg_i) * ps + inp_a
        own_r = a // n_own
        for p_int in (int(v) for v in np.unique(p_arr)):
            mask = p_arr == p_int
            s_sub, o_sub = np.flatnonzero(mask).astype(np.int32), off_arr[mask].astype(np.int32)
            for t0 in range(0, s_sub.size, tile_m):
                tiles_per_slab[p_int].append((own_r, a, s_sub[t0:t0 + tile_m], o_sub[t0:t0 + tile_m]))
                owner_counts[own_r, p_int] += 1

    k_balanced = max(1, -(-max((len(t) for t in tiles_per_slab), default=0) // p_sz))
    k_local_max = max(1, int(owner_counts.max(initial=0)))
    use_local = (p_sz == 1) or (k_local_max <= max(2, 2 * k_balanced))
    k_own = k_local_max if use_local else k_balanced

    atom_id_np = np.full((p_sz, k_own, n_blk_i), n_at, dtype=np.int32)
    grid_off_np = np.full((p_sz, k_own, n_blk_i, tile_m), slab_grid_size, dtype=np.int32)
    s_id_np = np.zeros((p_sz, k_own, n_blk_i, tile_m), dtype=np.int32)
    live_np = np.zeros((p_sz, k_own, n_blk_i, tile_m), dtype=bool)
    sh_2d, sh_3d = NamedSharding(mesh, _AT_SHARD_2D), NamedSharding(mesh, _AT_SHARD_3D)

    if use_local:
        src_a_np = np.zeros((p_sz, k_own, n_blk_i, tile_m), dtype=np.int32)
        for p_i, tiles_p in enumerate(tiles_per_slab):
            curs = [0] * p_sz
            for own_r, a, s_sub, o_sub in tiles_p:
                k, m = curs[own_r], int(s_sub.size)
                curs[own_r] = k + 1
                atom_id_np[own_r, k, p_i] = a
                grid_off_np[own_r, k, p_i, :m], s_id_np[own_r, k, p_i, :m] = o_sub, s_sub
                live_np[own_r, k, p_i, :m] = True
                src_a_np[own_r, k, p_i, :m] = a - own_r * n_own
        slab_basis_dev = _pack_atom_slabs_local_program(mesh)(
            atoms.basis,
            device_put_process_local(src_a_np.reshape(p_sz * k_own, n_blk_i, tile_m), sh_3d),
            device_put_process_local(s_id_np.reshape(p_sz * k_own, n_blk_i, tile_m), sh_3d),
            device_put_process_local(live_np.reshape(p_sz * k_own, n_blk_i, tile_m), sh_3d),
        )
    else:
        send_lists: list[list[list[tuple[int, int]]]] = [[[] for _ in range(p_sz)] for _ in range(p_sz)]
        recv_src: list[list[tuple[int, int, int, int, int]]] = [[] for _ in range(p_sz)]
        for p_i, tiles_p in enumerate(tiles_per_slab):
            for t_idx, (own_r, a, s_sub, o_sub) in enumerate(tiles_p):
                dest_r, k, m = t_idx % p_sz, t_idx // p_sz, int(s_sub.size)
                atom_id_np[dest_r, k, p_i] = a
                grid_off_np[dest_r, k, p_i, :m], s_id_np[dest_r, k, p_i, :m] = o_sub, s_sub
                live_np[dest_r, k, p_i, :m] = True
                a_loc = a - own_r * n_own
                for j in range(m):
                    recv_src[dest_r].append((own_r, len(send_lists[own_r][dest_r]), k, p_i, j))
                    send_lists[own_r][dest_r].append((a_loc, int(s_sub[j])))
        n_msg = max(1, max(len(sl) for row in send_lists for sl in row))
        send_a = np.zeros((p_sz, p_sz, n_msg), dtype=np.int32)
        send_s = np.zeros((p_sz, p_sz, n_msg), dtype=np.int32)
        send_live = np.zeros((p_sz, p_sz, n_msg), dtype=bool)
        for r1 in range(p_sz):
            for r2 in range(p_sz):
                for idx_m, (a_l, s_l) in enumerate(send_lists[r1][r2]):
                    send_a[r1, r2, idx_m], send_s[r1, r2, idx_m], send_live[r1, r2, idx_m] = a_l, s_l, True
        recv_idx = np.full((p_sz, k_own * n_blk_i * tile_m), p_sz * n_msg, dtype=np.int32)
        recv_live = np.zeros((p_sz, k_own * n_blk_i * tile_m), dtype=bool)
        for dest_r, items in enumerate(recv_src):
            for own_r, pos, k, p_i, j in items:
                flat_dst = (k * n_blk_i + p_i) * tile_m + j
                recv_idx[dest_r, flat_dst], recv_live[dest_r, flat_dst] = own_r * n_msg + pos, True
        slab_basis_dev = _pack_atom_slabs_a2a_program(mesh, k_own, n_blk_i, tile_m)(
            atoms.basis, device_put_process_local(send_a, sh_3d),
            device_put_process_local(send_s, sh_3d), device_put_process_local(send_live, sh_3d),
            device_put_process_local(recv_idx, sh_2d), device_put_process_local(recv_live, sh_2d),
        )

    k_tot = p_sz * k_own
    cov_list = [cover_table(grid_off_np[:, :, p_i, :].reshape(k_tot, tile_m),
                            live_np[:, :, p_i, :].reshape(k_tot, tile_m).sum(axis=1).astype(np.int32),
                            slab_grid_size)
                for p_i in range(n_blk_i)]
    max_mc = max((int(c.shape[1]) for c in cov_list), default=1)
    slab_grid_pad = max(p_sz, -(-slab_grid_size // p_sz) * p_sz)
    cov_all = np.full((slab_grid_pad, n_blk_i, max_mc), k_tot * tile_m, dtype=np.int32)
    for p_i, cov_p in enumerate(cov_list):
        cov_all[:slab_grid_size, p_i, :cov_p.shape[1]] = cov_p

    slabs = AtomSlabs(
        basis=slab_basis_dev,
        atom_id=device_put_process_local(atom_id_np.reshape(k_tot, n_blk_i), sh_2d),
        grid_off=device_put_process_local(grid_off_np.reshape(k_tot, n_blk_i, tile_m), sh_3d),
        s_id=device_put_process_local(s_id_np.reshape(k_tot, n_blk_i, tile_m), sh_3d),
        cover=device_put_process_local(cov_all, sh_3d),
        n_blk=n_blk_i, n_pg=n_pg_i, axis=ax, tile_m=tile_m,
        n_tiles_own=k_own, slab_grid_size=slab_grid_size, m_cov=max_mc,
    )
    return ShardedAtoms(
        atoms.index, atoms.basis, atoms.counts, atoms.cover_sharded, slabs,
        atoms.n_atoms, atoms.n_s, atoms.rank, atoms.grid, ax, atoms.n_r_pad, atoms.m_cov_full,
    )


def ensure_atom_cover(
    atoms: ShardedAtoms, mesh, *, index_host: np.ndarray | None = None, counts_host: np.ndarray | None = None,
) -> ShardedAtoms:
    """Ensure ``atoms.cover_sharded`` is populated for the ``n_blk == 1`` small-cell path."""
    if atoms.cover_sharded is not None:
        return atoms
    idx_h, cnt_h = _load_host_idx_cnt(atoms, index_host, counts_host)
    cov_dev, n_r_pad, m_cov = _build_cover_sharded(
        idx_h, cnt_h, int(atoms.n_atoms), int(atoms.basis.shape[0]),
        int(atoms.n_s), int(np.prod(atoms.grid)), mesh)
    return ShardedAtoms(
        atoms.index, atoms.basis, atoms.counts, cov_dev, atoms.slabs,
        atoms.n_atoms, atoms.n_s, atoms.rank, atoms.grid, atoms.axis, n_r_pad, m_cov,
    )


@lru_cache(maxsize=8)
def expand_orbital_set_g_to_rbox_program(mesh, g_grid: S2ZetaGrid, alias_free: bool):
    """Expand one :class:`OrbitalSetG` to dense ``(66, n_r)`` real space (diagnostics/tests)."""
    plan_2z, n_r, cart_np = g_grid.sphere_plan_2z, g_grid.n_r, np.asarray(g_grid.cart, dtype=np.float64)

    def local(theta_g, co0_g, g_tables):
        g_cart = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(cart_np)
        t66 = expand_theta_g_local(
            theta_g, co0_g, g_cart, g_tables.partner_loc, g_tables.valid, alias_free=alias_free)
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        return _g_real_rows_to_rbox(t66, g_tables.partner_loc, cell_all, plan_2z, n_r)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(_G_SHARD, _G_SHARD, _G_TABLES_SPEC), out_specs=P(), check_vma=False))


def _finalize_sets_g_local(
    th_g, kernels_own, atoms_t, g_tables, long_waves, *,
    g_grid: S2ZetaGrid, n_sets: int, has_atoms: bool, alias_free: bool, cell_all=None,
):
    """Shared Arch P-G body: optional own-atom scatter -> ``constant_field_rows_g_local`` -> compress."""
    atom_c_g_all = None
    if has_atoms:
        idx_own, bas_own, cnt_own = atoms_t
        if cell_all is None:
            cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        n_r = g_grid.n_r
        sp_own = jnp.einsum("asr,aekrq,aq->ekas", bas_own, kernels_own, jnp.sum(bas_own, axis=1))
        sp_flat = (n_r * sp_own).reshape(n_sets * 3, int(idx_own.shape[0]), int(idx_own.shape[1]))
        s_arange = jnp.arange(int(idx_own.shape[1]), dtype=jnp.int32)

        def _add_atom(buf, a_i):
            idx_a = jnp.where(s_arange < cnt_own[a_i], idx_own[a_i], jnp.int32(n_r))
            return buf.at[:, idx_a].add(sp_flat[:, a_i, :], mode="drop", unique_indices=True), None

        atom_r, _ = lax.scan(
            _add_atom, jnp.zeros((n_sets * 3, n_r), dtype=jnp.float64),
            lax.optimization_barrier(jnp.arange(int(idx_own.shape[0]), dtype=jnp.int32)))
        atom_c_g_all = _rbox_real_to_g_psum_scatter(
            atom_r, cell_all, g_tables.partner_loc, g_grid.sphere_plan_2z, g_grid.grid
        ).reshape(g_grid.n_2z_loc, n_sets, 3)

    g_cart = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(g_grid.cart, dtype=jnp.float64)
    if th_g.ndim == 3 and int(th_g.shape[2]) == N_LEFT * N_ORB:
        th_g = th_g.reshape(g_grid.n_2z_loc, n_sets, N_LEFT, N_ORB)
    thetas_out, co0s_out = [], []
    for s_i in range(n_sets):
        th_s = th_g[:, s_i]
        if th_s.ndim == 2:
            n_ch = int(th_s.shape[1])
            if n_ch == THETA_COMPRESSED_42:
                th_01, th_col1, th_col5 = th_s[:, 1], th_s[:, 1:6], th_s[:, 12:29:4]
            elif n_ch == THETA_COMPRESSED_65:
                th_01 = th_s[:, 1]
                th_col1 = jnp.take(th_s, jnp.asarray((1, 5, 6, 7, 8), dtype=jnp.int32), axis=1)
                th_col5 = th_s[:, 15:32:4]
            else:
                raise ValueError(
                    f"_finalize_sets_g_local: unexpected compressed channel count {n_ch} "
                    f"(expected {THETA_COMPRESSED_42} or {THETA_COMPRESSED_65})."
                )
        else:
            th_01, th_col1, th_col5 = th_s[:, 0, 1], th_s[:, :, 1], th_s[:, :, 5]
        co_g = constant_field_rows_g_local(
            th_01, th_col1, th_col5,
            None if atom_c_g_all is None else atom_c_g_all[:, s_i],
            g_cart, g_tables.partner_loc, g_tables.valid, long_waves)
        tc, c0 = compress_theta_g_local(th_s, co_g, alias_free=alias_free)
        thetas_out.append(tc)
        co0s_out.append(c0)
    return tuple(thetas_out), tuple(co0s_out)


@lru_cache(maxsize=16)
def _compress_theta_to_sets_g_program(
    mesh, g_grid: S2ZetaGrid, n_sets: int, has_atoms: bool, alias_free: bool,
    theta_is_g: bool, theta_compressed: bool = False,
):
    """Build compressed :class:`OrbitalSetG`s from R-space or already-sharded G-space ``theta``."""
    plan_2z, grid_t, n_r, p_y = g_grid.sphere_plan_2z, g_grid.grid, g_grid.n_r, int(mesh.shape["y"])

    def local(theta_in, kernels_own, atoms_t, g_tables, long_waves):
        cell_all = None
        if theta_is_g:
            th_g = theta_in
        else:
            flat_r = theta_in.reshape(n_sets * N_LEFT * N_ORB, n_r)
            n_tot, ch_blk = int(flat_r.shape[0]), 8
            n_ch_blk = -(-n_tot // ch_blk)
            pad_ch = n_ch_blk * ch_blk - n_tot
            if pad_ch:
                flat_r = jnp.pad(flat_r, ((0, pad_ch), (0, 0)))
            cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)

            def _fft_chunk(_, blk):
                cplx = lax.complex(blk[0::2], blk[1::2]).reshape(ch_blk // 2, *grid_t)
                g_box = plan_2z.rbox_to_compact(cplx, norm="forward")
                g_all = jnp.swapaxes(
                    plan_2z.gather_from_compact(g_box, cell_all, compact_index=True), 0, 1)
                r_idx = lax.axis_index("x") * p_y + lax.axis_index("y")
                g_loc = lax.dynamic_slice_in_dim(g_all, r_idx * g_grid.n_2z_loc, g_grid.n_2z_loc, axis=0)
                return None, _paired_complex_to_real_rows(g_loc, g_tables.partner_loc, ch_blk)

            _, th_g_chunks = lax.scan(_fft_chunk, None, flat_r.reshape(n_ch_blk, ch_blk, n_r))
            th_g = jnp.transpose(th_g_chunks, (1, 0, 2)).reshape(g_grid.n_2z_loc, -1)[:, :n_tot]
            th_g = th_g.reshape(g_grid.n_2z_loc, n_sets, N_LEFT, N_ORB)

        return _finalize_sets_g_local(
            th_g, kernels_own, atoms_t, g_tables, long_waves,
            g_grid=g_grid, n_sets=n_sets, has_atoms=has_atoms, alias_free=alias_free, cell_all=cell_all)

    th_spec = (
        (P(("x", "y"), None, None) if theta_compressed else P(("x", "y"), None, None, None))
        if theta_is_g else P()
    )
    k_spec = P(("x", "y"), None, None, None, None) if has_atoms else P()
    at_spec = (_AT_SHARD_2D, _AT_SHARD_3D, _G_SHARD_1D) if has_atoms else P()
    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(th_spec, k_spec, at_spec, _G_TABLES_SPEC, P()),
        out_specs=((_G_SHARD,) * n_sets, (_G_SHARD,) * n_sets), check_vma=False))


def build_orbital_sets_g(
    theta_r_or_g, kernels_own_or_all, atoms: ShardedAtoms | None,
    g_grid: S2ZetaGrid, g_tables: S2ZetaDeviceTables, *,
    mesh, long_waves: float, alias_free: bool = False,
    theta_is_g: bool = False, kernels_sharded: bool = False,
) -> list[OrbitalSetG]:
    """Build Arch P-G :class:`OrbitalSetG` list with sharded ``theta_G`` and ``kernel``."""
    from common.collectives import device_put_process_local, device_put_process_local_cached
    rep = NamedSharding(mesh, P())
    n_sets = int(theta_r_or_g.shape[1] if theta_is_g else theta_r_or_g.shape[0])
    has_atoms = atoms is not None
    theta_compressed = bool(theta_is_g and theta_r_or_g.ndim == 3)
    lw_rep = device_put_process_local_cached(np.float64(long_waves), rep)

    k_sh, k_per_set = None, [None] * n_sets
    if has_atoms:
        if kernels_sharded:
            k_sh = kernels_own_or_all
        else:
            k_a = np.ascontiguousarray(np.moveaxis(np.asarray(kernels_own_or_all, dtype=np.float64), 2, 0))
            k_sh = device_put_process_local(
                pad_leading_to_mesh(k_a, int(mesh.size), pad_val=0.0),
                NamedSharding(mesh, P(("x", "y"), None, None, None, None)))
        k_per_set = [k_sh[:, s_i] for s_i in range(n_sets)]

    atoms_t = None if not has_atoms else (atoms.index, atoms.basis, atoms.counts)
    theta_in = (
        theta_r_or_g if (theta_is_g or (
            isinstance(theta_r_or_g, jax.Array)
            and getattr(getattr(theta_r_or_g, "sharding", None), "mesh", None) == mesh
            and getattr(getattr(theta_r_or_g, "sharding", None), "spec", None) == P()))
        else device_put_process_local(np.asarray(theta_r_or_g, dtype=np.float64), rep)
    )
    prog = _compress_theta_to_sets_g_program(
        mesh, g_grid, n_sets, has_atoms, bool(alias_free), bool(theta_is_g), theta_compressed)
    thetas_g, co0s_g = prog(theta_in, k_sh, atoms_t, g_tables, lw_rep)
    return [OrbitalSetG(thetas_g[i], co0s_g[i], k_per_set[i], g_tables, g_grid, bool(alias_free))
            for i in range(n_sets)]


# ---------------------------------------------------------------------------
# Plane-block streaming math & shared Arch P-G kernel helpers
# ---------------------------------------------------------------------------

def _axis_perm(axis: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if axis == 0:
        return (0, 1, 2), (0, 1, 2)
    if axis == 1:
        return (1, 0, 2), (1, 0, 2)
    return (2, 0, 1), (1, 2, 0)


def _axial_dft_matrices(
    sup_a: np.ndarray, signed_a: np.ndarray, n_a: int, n_blk: int, n_pg: int, *,
    max_inv_deg: int = 4, max_fwd_deg: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact reduced-phase axial DFT matrices ``(E_inv_poly, E_fwd_poly)`` with ``a < n_a`` mask."""
    a_idx = np.arange(int(n_blk) * int(n_pg), dtype=np.int64)
    on_a = (a_idx < int(n_a)).astype(np.float64)
    m_phase = np.outer(np.asarray(sup_a, dtype=np.int64) % int(n_a), a_idx) % int(n_a)
    m_phase = np.where(2 * m_phase > int(n_a), m_phase - int(n_a), m_phase)
    base_inv = np.exp((2j * np.pi / float(n_a)) * m_phase.astype(np.float64)) * on_a[None, :]
    base_fwd = (1.0 / float(n_a)) * np.conj(base_inv.T)
    ga_f = np.asarray(signed_a, dtype=np.float64)
    e_inv = np.stack([(ga_f ** s)[:, None] * base_inv for s in range(max_inv_deg + 1)], axis=0)
    e_fwd = np.stack([base_fwd * (ga_f ** m)[None, :] for m in range(max_fwd_deg + 1)], axis=0)
    return np.ascontiguousarray(e_inv, dtype=np.complex128), np.ascontiguousarray(e_fwd, dtype=np.complex128)


def _waves_axial_poly_coeffs(waves: Waves, plan, cart_np: np.ndarray, axis: int):
    """Exact per-column ``(kb, kc)`` polynomial tables ``(P_sec(14,5,kb,kc), P_first(5,3,kb,kc), P_left(3,5,kb,kc))``."""
    from common.wfn_transforms import _plane_geometry
    _, _, (b_ax, c_ax) = _plane_geometry(plan.fft_grid, axis)
    _, ky, kz = plan.bbox_shape
    kb, kc = plan.bbox_shape[b_ax], plan.bbox_shape[c_ax]
    live = (waves.index >= 0) & (waves.index < int(plan.bbox_size))
    safe = jnp.where(live, waves.index, jnp.int32(0))
    coords = (safe // (ky * kz), (safe // kz) % ky, safe % kz)
    ca, cb, cc = coords[axis], coords[b_ax], coords[c_ax]
    ga_signed = jnp.asarray(plan.signed_supports[axis], dtype=jnp.float64)[ca]
    k_cart = (0.5j * waves.second[6:9]).real
    v = jnp.asarray(cart_np[axis], dtype=jnp.float64)
    v_bc = [jnp.broadcast_to(v[mu], (kb, kc)) for mu in range(3)]
    bc_flat = jnp.where(live, cb * kc + cc, jnp.int32(kb * kc))
    u = jnp.zeros((3, kb * kc), dtype=jnp.float64).at[:, bc_flat].set(
        k_cart - v[:, None] * ga_signed[None, :], mode="drop").reshape(3, kb, kc)

    a0 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
    a1 = 2.0 * (u[0] * v[0] + u[1] * v[1] + u[2] * v[2])
    a2 = jnp.broadcast_to(v[0] * v[0] + v[1] * v[1] + v[2] * v[2], (kb, kc))
    z, one = jnp.zeros((kb, kc), dtype=jnp.complex128), jnp.ones((kb, kc), dtype=jnp.complex128)

    p_sec_rows = [
        jnp.stack([a0 * a0 + 0j, 2.0 * a0 * a1 + 0j, a1 * a1 + 2.0 * a0 * a2 + 0j,
                   2.0 * a1 * a2 + 0j, a2 * a2 + 0j], axis=0),
        *(jnp.stack([-4j * a0 * u[mu], -4j * (a0 * v_bc[mu] + a1 * u[mu]),
                     -4j * (a1 * v_bc[mu] + a2 * u[mu]), -4j * a2 * v_bc[mu], z], axis=0)
          for mu in range(3)),
        jnp.stack([one, z, z, z, z], axis=0),
        *(jnp.stack([-2j * u[mu], -2j * v_bc[mu], z, z, z], axis=0) for mu in range(3)),
        *(jnp.stack([(-4.0 if mu == nu else -8.0) * u[mu] * u[nu] + 0j,
                     (-4.0 if mu == nu else -8.0) * (u[mu] * v_bc[nu] + v_bc[mu] * u[nu]) + 0j,
                     (-4.0 if mu == nu else -8.0) * v_bc[mu] * v_bc[nu] + 0j, z, z], axis=0)
          for mu, nu in _PAIRS),
    ]
    p_first = jnp.stack([
        jnp.stack([a0 + 0j, a1 + 0j, a2 + 0j], axis=0),
        jnp.stack([one, z, z], axis=0),
        *(jnp.stack([-2j * u[mu], -2j * v_bc[mu], z], axis=0) for mu in range(3)),
    ], axis=0)
    p_left = jnp.stack([
        jnp.stack([a0 + 0j, one, 2j * u[0], 2j * u[1], 2j * u[2]], axis=0),
        jnp.stack([a1 + 0j, z, 2j * v_bc[0], 2j * v_bc[1], 2j * v_bc[2]], axis=0),
        jnp.stack([a2 + 0j, z, z, z, z], axis=0),
    ], axis=0)
    return jnp.stack(p_sec_rows, axis=0), p_first, p_left


def _contract_theta_66_slab(theta_66_p, e2_14_p, s_atom_p):
    """Contract ``theta_66_p (n_sets, 66, n_pts)`` with ``e2_14_p (b, 14, n_pts)``."""
    e1_0 = -0.25 * (e2_14_p[:, 8] + e2_14_p[:, 11] + e2_14_p[:, 13])
    e4, e5, e6, e7 = e2_14_p[:, 4], e2_14_p[:, 5], e2_14_p[:, 6], e2_14_p[:, 7]
    y012_out, y3_out = [], []
    for s_idx in range(int(theta_66_p.shape[0])):
        t = theta_66_p[s_idx]
        y0 = t[0][None, :] * e4
        y1 = (t[0][None, :] * e1_0 + (t[1] - t[65])[None, :] * e4
              + t[2][None, :] * e5 + t[3][None, :] * e6 + t[4][None, :] * e7)
        y2 = jnp.stack([
            t[s5[0]][None, :] * e1_0 + t[s5[1]][None, :] * e4
            + t[s5[2]][None, :] * e5 + t[s5[3]][None, :] * e6 + t[s5[4]][None, :] * e7
            for s5 in _SYM5_IDX
        ], axis=1)
        if s_atom_p is not None:
            y1 = y1 + s_atom_p[:, s_idx, 0]
            y2 = y2.at[:, 1].add(s_atom_p[:, s_idx, 1])
        y012_out.append(jnp.concatenate([y0[:, None, :], y1[:, None, :], y2], axis=1))

        y3 = jnp.stack([
            (t[s5[0]][None, :] * e2_14_p[:, 0] + t[s5[2]][None, :] * e2_14_p[:, 1]
             + t[s5[3]][None, :] * e2_14_p[:, 2] + t[s5[4]][None, :] * e2_14_p[:, 3]
             + sum(t[15 + 4 * i + j][None, :] * e2_14_p[:, 4 + j] for j in range(4))
             + sum(t[35 + 6 * i + j][None, :] * e2_14_p[:, 8 + j] for j in range(6)))
            for i, s5 in enumerate(_SYM5_IDX)
        ], axis=1)
        if s_atom_p is not None:
            y3 = y3.at[:, 1].add(s_atom_p[:, s_idx, 2])
        y3_out.append(y3)
    return y012_out, y3_out


def _pull_101_delta_slab(e2_14_p, t_p):
    """Exact 101-channel pull delta ``(101, n_pts)`` from ``e2_14_p`` and ``t_p``."""
    n_pts = int(e2_14_p.shape[-1])
    d0, d12, d3_14 = _pull_core_parts(e2_14_p, t_p)
    return jnp.concatenate([
        d0[None], d12.reshape(6 * N_LEFT, n_pts), d3_14.reshape(N_LEFT * len(_INDEP_SECOND), n_pts),
    ], axis=0)


def _make_2d_plans_for_axes(plan, g_grid: S2ZetaGrid, mesh):
    """Build pruned 2D ``LocalFourierPlan`` quadruple for ``plan`` and ``g_grid``."""
    from common.sphere_fft import make_plane_fft_plan
    n_b, n_c, b_ax, c_ax = g_grid.n_b, g_grid.n_c, g_grid.b_ax, g_grid.c_ax

    def _sup(sb, sc):
        d = {}
        if not np.array_equal(sb, np.arange(n_b, dtype=np.int32)):
            d[-2] = sb
        if not np.array_equal(sc, np.arange(n_c, dtype=np.int32)):
            d[-1] = sc
        return d or None

    sup_z, sup_2z = _sup(plan.supports[b_ax], plan.supports[c_ax]), _sup(g_grid.sup_b, g_grid.sup_c)
    return (
        make_plane_fft_plan((n_b, n_c), sign=+1, norm="forward", in_support=sup_z, mesh=mesh),
        make_plane_fft_plan((n_b, n_c), sign=-1, norm="forward", out_support=sup_z, mesh=mesh),
        make_plane_fft_plan((n_b, n_c), sign=+1, norm="forward", in_support=sup_2z, mesh=mesh),
        make_plane_fft_plan((n_b, n_c), sign=-1, norm="forward", out_support=sup_2z, mesh=mesh),
    )


class _PGPlaneCtx(NamedTuple):
    fwd_perm: tuple[int, int, int]
    inv_perm: tuple[int, int, int]
    has_nyq_a: bool
    ifft_z: object
    fft_z: object
    ifft_2z: object
    fft_2z: object
    e_inv_z: np.ndarray | None
    e_fwd_z: np.ndarray | None
    e_inv_2z: np.ndarray | None
    e_fwd_2z: np.ndarray | None


def _pg_plane_setup(mesh, plan, g_grid: S2ZetaGrid, n_pg: int, n_blk: int, *, for_moment: bool) -> _PGPlaneCtx:
    ax, n_a = g_grid.axis, g_grid.n_a
    fwd_perm, inv_perm = _axis_perm(ax)
    has_nyq_a = (n_a % 2 == 0) and bool(np.any(plan.supports[ax] == (n_a // 2)))
    if n_blk <= 1:
        return _PGPlaneCtx(fwd_perm, inv_perm, has_nyq_a, None, None, None, None, None, None, None, None)
    ifft_z, fft_z, ifft_2z, fft_2z = _make_2d_plans_for_axes(plan, g_grid, mesh)
    e_inv_z, e_fwd_z = _axial_dft_matrices(
        plan.supports[ax], plan.signed_supports[ax], n_a, n_blk, n_pg,
        max_inv_deg=4, max_fwd_deg=(2 if for_moment else 0))
    e_inv_2z, e_fwd_2z = _axial_dft_matrices(
        g_grid.za, np.zeros(g_grid.n_za, dtype=np.float64), n_a, n_blk, n_pg,
        max_inv_deg=0, max_fwd_deg=0)
    return _PGPlaneCtx(fwd_perm, inv_perm, has_nyq_a, ifft_z, fft_z, ifft_2z, fft_2z,
                       e_inv_z, e_fwd_z, e_inv_2z[0], e_fwd_2z[0])


def _choose_b_slab(n: int, many: int, block: int, n_blk: int, n_pts_slab: int, slab_cap_eff: int) -> int:
    import runtime.tiles as _tiles
    n_fields_max = max(1, -(-n // many))
    return min(n_fields_max, max(1, min(
        block * n_blk,
        _tiles.tile_units(16.0 * 26.0 * float(n_pts_slab), n_fields_max, cap_bytes=slab_cap_eff, balanced=True),
    )))


def _prepare_pg_atoms(atoms, mesh, *, with_atoms: bool, n_pg: int, n_blk: int, ax: int, need_cover: bool):
    if with_atoms and isinstance(atoms, ShardedAtoms):
        if n_blk > 1:
            return ensure_atom_slabs(atoms, mesh, n_pg=n_pg, n_blk=n_blk, axis=ax)
        if need_cover:
            return ensure_atom_cover(atoms, mesh)
    return atoms


def _release_temp_atoms(atoms_use, atoms):
    if atoms_use is not atoms and isinstance(atoms_use, ShardedAtoms):
        from common.host_spill import safe_delete
        if atoms_use.slabs is not None and atoms_use.slabs is not atoms.slabs:
            safe_delete(*jax.tree.leaves(atoms_use.slabs))
        if atoms_use.cover_sharded is not None and atoms_use.cover_sharded is not atoms.cover_sharded:
            safe_delete(atoms_use.cover_sharded)


def _pack_pg_atoms(atoms, *, with_atoms: bool, n_blk: int, with_cover: bool):
    if not with_atoms:
        return None
    if n_blk == 1:
        return (atoms.index, atoms.basis, atoms.cover_sharded) if with_cover else (atoms.index, atoms.basis)
    sl = atoms.slabs
    return ((sl.basis, sl.atom_id, sl.grid_off, sl.s_id, sl.cover) if with_cover
            else (sl.basis, sl.atom_id, sl.grid_off, sl.s_id))


def _pg_atoms_spec(*, with_atoms: bool, n_blk: int, with_cover: bool):
    if not with_atoms:
        return P()
    if n_blk == 1:
        return (_AT_SHARD_2D, _AT_SHARD_3D, _G_SHARD) if with_cover else (_AT_SHARD_2D, _AT_SHARD_3D)
    base = (_AT_SHARD_4D, _AT_SHARD_2D, _AT_SHARD_3D, _AT_SHARD_3D)
    return (*base, _AT_SHARD_3D) if with_cover else base


def _gather_full_atoms_and_waves(atoms_t, waves: Waves, n_r: int, *, with_cover: bool):
    idx_all = lax.all_gather(atoms_t[0], ("x", "y"), axis=0, tiled=True)
    bas_all = lax.all_gather(atoms_t[1], ("x", "y"), axis=0, tiled=True)
    cov_all = None
    if with_cover:
        cov_pad = lax.all_gather(atoms_t[2], ("x", "y"), axis=0, tiled=True)
        cov_all = cov_pad[:n_r]
    n_at_pad = int(bas_all.shape[0])
    waves_eff = waves
    if waves.phase is not None and int(waves.phase.shape[0]) < n_at_pad:
        ph_pad = jnp.pad(waves.phase, ((0, n_at_pad - int(waves.phase.shape[0])), (0, 0)))
        waves_eff = Waves(waves.index, waves.second, ph_pad, waves.partner)
    return Atoms(idx_all, None, bas_all, cov_all), waves_eff, n_at_pad


def _gather_slab_atoms(slabs_t, p_i, waves: Waves, n_atoms_i: int, n_pts_slab: int, *,
                       need_goff: bool = True, need_cover: bool = False):
    tb = lax.all_gather(slabs_t[0][:, p_i], ("x", "y"), axis=0, tiled=True)
    ta = lax.all_gather(slabs_t[1][:, p_i], ("x", "y"), axis=0, tiled=True)
    to = lax.all_gather(slabs_t[2][:, p_i], ("x", "y"), axis=0, tiled=True) if need_goff else None
    ts = lax.all_gather(slabs_t[3][:, p_i], ("x", "y"), axis=0, tiled=True)
    tc = None
    if need_cover:
        tc_pad = lax.all_gather(slabs_t[4][:, p_i], ("x", "y"), axis=0, tiled=True)
        tc = tc_pad[:n_pts_slab]
    ph_p = (None if waves.phase is None
            else waves.phase[jnp.minimum(ta, jnp.int32(max(0, n_atoms_i - 1)))[:, None], ts])
    return tb, ta, to, ts, tc, ph_p


def _project_slab_atoms(vals, tb, ta, ph_p, n_atoms_i: int):
    """Project slab values ``(*lead, K, M)`` onto ``tb (K, M, r)`` and ``segment_sum`` to ``n_atoms_i``."""
    s = vals.reshape(-1, int(tb.shape[0]), int(tb.shape[1]))
    if ph_p is not None:
        s = s * ph_p[None, :, :]
    c_tiles = lax.dot_general(jnp.concatenate([s.real, s.imag], axis=0), tb, (((2,), (1,)), ((1,), (0,))))
    return jax.ops.segment_sum(c_tiles, ta, num_segments=n_atoms_i, indices_are_sorted=False)


def _eval_sec14_plane_slab(x_ib, ei_p, p_sec, sec14_box_full, *, has_nyq_a: bool, field_first: bool):
    out_sub = "ndpbc" if field_first else "dnpbc"
    if not has_nyq_a:
        x5 = jnp.einsum("nabc,sap->nspbc", x_ib, ei_p)
        return jnp.einsum(f"nspbc,dsbc->{out_sub}", x5, p_sec)
    return jnp.einsum(f"nabc,dabc,ap->{out_sub}", x_ib, sec14_box_full, ei_p[0])


def _prepare_moment_super_layout(
    f, waves: Waves, p: int, b_use: int, many: int, count: int,
    elem_bytes: float, r_cap: int, hoist_cap: int, paired: bool,
):
    """Shared row super-block, wave-chunk, and ``_mirrored(left)`` hoist layout."""
    import runtime.tiles as _tiles
    n, n_g = f.shape
    rows, n_fblk = many * b_use, -(-n // (many * b_use))
    blocks_per_tile = _tiles.tile_units(elem_bytes * rows * count * n_g, n_fblk, cap_bytes=r_cap, balanced=True)
    n_super = -(-n_fblk // blocks_per_tile)
    r_tile = blocks_per_tile * rows
    width, starts = _wave_chunks(n_g, elem_bytes * p * (r_tile * count + n))
    starts = lax.optimization_barrier(starts)
    is_real_f = paired and not jnp.iscomplexobj(f)
    x = jnp.pad(f, ((0, n_super * r_tile - n), (0, 0))).reshape(n_super * blocks_per_tile, rows, n_g)
    if paired:
        x = _pair_real(x, waves.partner) if is_real_f else _pair(x)
    x_super = x.reshape(n_super, blocks_per_tile, b_use, n_g)
    left = _padded(f if (is_real_f or not paired) else real_rows(f), width)
    n_g_pad = int(left.shape[-1])
    hoist_left = (n_super > 1) and (elem_bytes * p * n * n_g_pad <= hoist_cap)
    left_mirrored = _mirrored(left, p) if hoist_left else None
    return (n, n_g, rows, blocks_per_tile, n_super, r_tile, width, starts,
            x_super, left, n_g_pad, hoist_left, left_mirrored)


def _contract_r_super_with_left(
    r_s, left, left_mirrored, hoist_left: bool, starts, width: int, p: int,
    r_tile: int, count: int, n: int,
):
    def add(m_acc, start):
        a = lax.all_gather(
            lax.dynamic_slice_in_dim(r_s, start, width, axis=-1).reshape(-1, width),
            "y", axis=0, tiled=True)
        b_m = (lax.dynamic_slice_in_dim(left_mirrored, start, width, axis=-1) if hoist_left
               else _mirrored(lax.dynamic_slice_in_dim(left, start, width, axis=-1), p))
        return m_acc + a @ b_m.T, None

    m_s, _ = lax.scan(add, jnp.zeros((p * r_tile * count, p * n), left.dtype), starts)
    return jnp.transpose(m_s.reshape(p, r_tile, count, p * n), (2, 0, 1, 3))


def _moment_super_loop(f, waves: Waves, p: int, b_use: int, many: int, count: int,
                       elem_bytes: float, r_cap: int, hoist_cap: int, paired: bool, make_r_super):
    """Shared row super-block + wave-chunk accumulation loop for ``n_blk == 1`` and ``n_super == 1``."""
    (n, _, rows, blocks_per_tile, n_super, r_tile, width, starts,
     x_super, left, n_g_pad, hoist_left, left_mirrored) = _prepare_moment_super_layout(
        f, waves, p, b_use, many, count, elem_bytes, r_cap, hoist_cap, paired)

    def _one_super(x_s):
        r_s = make_r_super(x_s, blocks_per_tile, rows, r_tile, width, n_g_pad, left.dtype)
        return _contract_r_super_with_left(
            r_s, left, left_mirrored, hoist_left, starts, width, p, r_tile, count, n)

    if n_super == 1:
        return _one_super(x_super[0])[:, :, :n, :].reshape(count, p * n, p * n)

    def super_step(m_out, args):
        s_idx, x_s = args
        return lax.dynamic_update_slice_in_dim(m_out, _one_super(x_s), s_idx * r_tile, axis=2), None

    m_init = jnp.zeros((count, p, n_super * r_tile, p * n), left.dtype)
    m_full, _ = lax.scan(
        super_step, m_init, (lax.optimization_barrier(jnp.arange(n_super, dtype=jnp.int32)), x_super))
    return m_full[:, :, :n, :].reshape(count, p * n, p * n)


# ---------------------------------------------------------------------------
# Arch P-G distributed moment, pull, and finish-and-fold programs
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _moment_program_pg(
    mesh, plan, g_grid: S2ZetaGrid, block: int, paired: bool, n_sets: int, with_atoms: bool,
    alias_free: bool, n_pg: int, n_blk: int, n_atoms_i: int, rank_a: int, r_super_cap: int, slab_cap: int,
    hoist_cap: int,
):
    """Arch P-G ``moment_program`` on sharded ``OrbitalSetG`` + ``ShardedAtoms``."""
    import runtime.tiles as _tiles
    p = int(mesh.shape["x"])
    many, count, elem_bytes = (2 if paired else 1), 4 * n_sets, (8.0 if paired else 16.0)
    r_cap = _r_super_cap_bytes(r_super_cap)
    hoist_cap_i = int(hoist_cap)
    slab_cap_eff = _plane_slab_cap_bytes(slab_cap)
    ax, n_b, n_c, n_r = g_grid.axis, g_grid.n_b, g_grid.n_c, g_grid.n_r
    ps, plan_2z = n_b * n_c, g_grid.sphere_plan_2z
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)
    ctx = _pg_plane_setup(mesh, plan, g_grid, n_pg, n_blk, for_moment=True)

    def _moment_pg_kernel(field, waves, sets_t, g_tables, atoms_t):
        f = field[0]
        n, n_g = f.shape
        g_cart_loc = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(cart_np)
        z_loc = jnp.concatenate([
            _real_rows_to_paired_complex(
                expand_theta_g_local(s_th, s_co, g_cart_loc, g_tables.partner_loc,
                                     g_tables.valid, alias_free=alias_free),
                g_tables.partner_loc)
            for s_th, s_co, _ in sets_t
        ], axis=1)

        # Keep atom axis a at axis 0: (n_at_pad, 3 * n_sets, r, r) — zero swapaxes/copy-transpose!
        kernels_full = (None if not with_atoms else jnp.concatenate([
            lax.all_gather(s_ker, ("x", "y"), axis=0, tiled=True)
            for _, _, s_ker in sets_t
        ], axis=1))

        if n_blk == 1:
            cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
            theta_66_r = _g_paired_to_rbox(z_loc, cell_all, plan_2z, n_r).reshape(n_sets, 66, n_r)
            atoms_full, waves_eff = None, waves
            if with_atoms:
                atoms_full, waves_eff, _ = _gather_full_atoms_and_waves(atoms_t, waves, n_r, with_cover=True)
            sec14_box, left_w = _scatter_second_14(waves_eff, plan), _left_weights(waves_eff)

            def _make_r_1(x_s, _bpt, _rows, r_tile, width, _ngp, _dt):
                def right(v):
                    b_loc = int(v.shape[0])
                    x_box = plan.scatter_to_compact(v, waves_eff.index, compact_index=True)
                    e2_14 = plan.compact_to_rbox(
                        x_box[:, None] * sec14_box[None], norm="forward").reshape(b_loc, 14, n_r)
                    s_atom_r = None
                    if with_atoms:
                        c = _on_atoms(e2_14[:, 4], waves_eff, atoms_full)
                        kc = jnp.einsum("atrq,abq->atbr", kernels_full, c)
                        s_atom_r = spread(_off_atoms_sphere_a0(kc, waves_eff, atoms_full, n_r, n_sets, b_loc),
                                          atoms_full.cover)
                    y012_list, y3_list = _contract_theta_66_slab(theta_66_r, e2_14, s_atom_r)
                    out_sets = []
                    for s_i in range(n_sets):
                        g012 = _to_waves(y012_list[s_i], waves_eff, plan)
                        g3_raw = _to_waves(y3_list[s_i], waves_eff, plan)
                        g2 = sum(left_w[i] * g012[:, 2 + i] for i in range(N_LEFT))
                        g3 = sum(left_w[i] * g3_raw[:, i] for i in range(N_LEFT))
                        out_sets.append(jnp.stack([g012[:, 0], g012[:, 1], g2, g3], axis=0))
                    r = jnp.stack(out_sets, axis=0).reshape(count, b_loc, n_g)
                    r = _unpair(r, waves_eff.partner) if paired else jnp.conj(r)
                    return jnp.moveaxis(_padded(r, width), 1, 0)
                return lax.map(right, x_s).reshape(r_tile, count, -1)

            return _moment_super_loop(f, waves, p, block, many, count, elem_bytes, r_cap, hoist_cap_i, paired, _make_r_1)

        # ---- n_blk > 1: ISDF route_g plane-block streaming ----
        n_pts_slab = n_pg * ps
        b_slab = _choose_b_slab(n, many, block, n_blk, n_pts_slab, slab_cap_eff)
        cyl_theta_loc = jnp.take(
            z_loc, g_tables.inv_cyl_loc, axis=0, mode="fill", fill_value=0.0,
        ).reshape(g_grid.n_col_loc, g_grid.n_za, n_sets * 33)
        e_inv_2z, e_inv_z, e_fwd_z = jnp.asarray(ctx.e_inv_2z), jnp.asarray(ctx.e_inv_z), jnp.asarray(ctx.e_fwd_z)
        bc_to_col = jnp.asarray(g_grid.bc_compact_to_col)
        p_sec, _, p_left = _waves_axial_poly_coeffs(waves, plan, cart_np, ax)
        sec14_box_full = (None if not ctx.has_nyq_a else jnp.transpose(
            _scatter_second_14(waves, plan),
            (0, 1 + ctx.fwd_perm[0], 1 + ctx.fwd_perm[1], 1 + ctx.fwd_perm[2])))
        left_w_full = None if not ctx.has_nyq_a else _left_weights(waves)
        k_atoms_full = None if not with_atoms else kernels_full[:n_atoms_i]
        p_sched = lax.optimization_barrier(jnp.arange(n_blk, dtype=jnp.int32))

        def _theta_66_for_plane(p_i):
            e2z_p = lax.dynamic_slice_in_dim(e_inv_2z, p_i * n_pg, n_pg, axis=1)
            t_col_all = lax.all_gather(
                jnp.einsum("cam,ap->cmp", cyl_theta_loc, e2z_p), ("x", "y"), axis=0, tiled=True)
            t_bc = jnp.transpose(
                jnp.take(t_col_all, bc_to_col, axis=0, mode="fill", fill_value=0.0).reshape(
                    g_grid.kb, g_grid.kc, n_sets * 33, n_pg), (2, 3, 0, 1))
            t_r_c = ctx.ifft_2z(t_bc).reshape(n_sets, 33, n_pts_slab)
            return jnp.stack([t_r_c.real, t_r_c.imag], axis=2).reshape(n_sets, 66, n_pts_slab)

        def _scatter_x_abc(x_s):
            x_box_s = plan.scatter_to_compact(x_s, waves.index, compact_index=True)
            return jnp.transpose(
                x_box_s, (0, 1, 2 + ctx.fwd_perm[0], 2 + ctx.fwd_perm[1], 2 + ctx.fwd_perm[2]))

        def _r_delta_one_ib(x_ib, kc_ib, theta_66_p, ei_p, ef_p, tb, ta, tc, ph_p, width):
            x14 = _eval_sec14_plane_slab(
                x_ib, ei_p, p_sec, sec14_box_full, has_nyq_a=ctx.has_nyq_a, field_first=True)
            e2_14_p = ctx.ifft_z(x14).reshape(b_slab, 14, n_pts_slab)
            s_atom_p = None
            if with_atoms:
                kc_t = jnp.take(kc_ib, ta, axis=0, mode="fill", fill_value=0.0)
                s_k = jnp.einsum("ktbr,kmr->ktbm", kc_t, tb)
                re_s, im_s = jnp.split(s_k, 2, axis=2)
                sc = lax.complex(re_s, im_s)
                if ph_p is not None:
                    sc = sc * jnp.conj(ph_p)[:, None, None, :]
                s_atom_p = spread(
                    (n_r * jnp.transpose(sc, (2, 1, 0, 3))).reshape(
                        b_slab, n_sets, 3, int(tb.shape[0]), int(tb.shape[1])),
                    tc,
                )
            y012_list, y3_list = _contract_theta_66_slab(theta_66_p, e2_14_p, s_atom_p)
            out_sets = []
            for s_i in range(n_sets):
                f012 = ctx.fft_z(y012_list[s_i].reshape(b_slab, 7, n_pg, n_b, n_c))
                f3 = ctx.fft_z(y3_list[s_i].reshape(b_slab, 5, n_pg, n_b, n_c))
                if not ctx.has_nyq_a:
                    g_abc = jnp.stack([
                        jnp.einsum("npbc,pa->nabc", f012[:, 0], ef_p[0]),
                        jnp.einsum("npbc,pa->nabc", f012[:, 1], ef_p[0]),
                        jnp.einsum("nmpbc,mpa->nabc", jnp.einsum("nipbc,mibc->nmpbc", f012[:, 2:], p_left), ef_p),
                        jnp.einsum("nmpbc,mpa->nabc", jnp.einsum("nipbc,mibc->nmpbc", f3, p_left), ef_p),
                    ], axis=0)
                    g_xyz = jnp.transpose(
                        g_abc, (0, 1, 2 + ctx.inv_perm[0], 2 + ctx.inv_perm[1], 2 + ctx.inv_perm[2]))
                    out_sets.append(plan.gather_from_compact(g_xyz, waves.index, compact_index=True))
                else:
                    g_abc = jnp.einsum("nkpbc,pa->nkabc", jnp.concatenate([f012, f3], axis=1), ef_p[0])
                    g_xyz = jnp.transpose(
                        g_abc, (0, 1, 2 + ctx.inv_perm[0], 2 + ctx.inv_perm[1], 2 + ctx.inv_perm[2]))
                    g_w = plan.gather_from_compact(g_xyz, waves.index, compact_index=True)
                    g2 = sum(left_w_full[i] * g_w[:, 2 + i] for i in range(N_LEFT))
                    g3 = sum(left_w_full[i] * g_w[:, 7 + i] for i in range(N_LEFT))
                    out_sets.append(jnp.stack([g_w[:, 0], g_w[:, 1], g2, g3], axis=0))
            r_p = jnp.stack(out_sets, axis=0).reshape(count, b_slab, n_g)
            r_p = _unpair(r_p, waves.partner) if paired else jnp.conj(r_p)
            return jnp.moveaxis(_padded(r_p, width), 1, 0)

        (n_rows, _, rows, blocks_per_tile, n_super, r_tile, width, starts,
         x_super, left, n_g_pad, hoist_left, left_mirrored) = _prepare_moment_super_layout(
            f, waves, p, b_slab, many, count, elem_bytes, r_cap, hoist_cap_i, paired)

        if n_super == 1:
            x_abc_s = _scatter_x_abc(x_super[0])
            kc_all = None
            if with_atoms:
                def _pre_step_1(c_all_acc, p_i):
                    tb, ta, to, _, _, ph_p = _gather_slab_atoms(
                        atoms_t, p_i, waves, n_atoms_i, n_pts_slab, need_goff=True, need_cover=False)
                    e0_p = lax.dynamic_slice_in_dim(e_inv_z[0], p_i * n_pg, n_pg, axis=1)

                    def _one_ib_pre(args):
                        c_ib, x_ib = args
                        e4_p = ctx.ifft_z(jnp.einsum("nabc,ap->npbc", x_ib, e0_p)).reshape(b_slab, n_pts_slab)
                        vals = jnp.take(e4_p, to, axis=-1, mode="fill", fill_value=0.0)
                        return c_ib + _project_slab_atoms(vals, tb, ta, ph_p, n_atoms_i)

                    return lax.map(_one_ib_pre, (c_all_acc, x_abc_s)), None

                c_all, _ = lax.scan(
                    _pre_step_1, jnp.zeros((blocks_per_tile, n_atoms_i, 2 * b_slab, rank_a), dtype=jnp.float64),
                    p_sched)
                kc_all = jnp.einsum("atrq,iabq->iatbr", k_atoms_full, c_all)

            def _plane_step_1(r_acc, p_i):
                theta_66_p = _theta_66_for_plane(p_i)
                tb = ta = tc = ph_p = None
                if with_atoms:
                    tb, ta, _, _, tc, ph_p = _gather_slab_atoms(
                        atoms_t, p_i, waves, n_atoms_i, n_pts_slab, need_goff=False, need_cover=True)
                ei_p = lax.dynamic_slice_in_dim(e_inv_z, p_i * n_pg, n_pg, axis=2)
                ef_p = lax.dynamic_slice_in_dim(e_fwd_z, p_i * n_pg, n_pg, axis=1)

                def _inner_ib_1(args):
                    r_ib, x_ib, kc_ib = args
                    return r_ib + _r_delta_one_ib(
                        x_ib, kc_ib if with_atoms else None, theta_66_p, ei_p, ef_p, tb, ta, tc, ph_p, width)

                kc_arg = jnp.zeros((blocks_per_tile,), dtype=jnp.int32) if kc_all is None else kc_all
                return lax.map(_inner_ib_1, (r_acc, x_abc_s, kc_arg)), None

            r_blocks, _ = lax.scan(
                _plane_step_1, jnp.zeros((blocks_per_tile, rows, count, n_g_pad), dtype=left.dtype), p_sched)
            m_0 = _contract_r_super_with_left(
                r_blocks.reshape(r_tile, count, n_g_pad),
                left, left_mirrored, hoist_left, starts, width, p, r_tile, count, n_rows)
            return m_0[:, :, :n_rows, :].reshape(count, p * n_rows, p * n_rows)

        # n_super > 1: invert n_blk outside n_super so theta_66_p and slab atoms are computed/all-gathered
        # 1x per plane block (per macro-group) instead of n_super times.
        if with_atoms:
            c_per_sup_b = 8.0 * float(blocks_per_tile) * float(n_atoms_i) * float(2 * b_slab) * float(rank_a)
            sup_per_grp = _tiles.tile_units(c_per_sup_b, n_super, cap_bytes=r_cap, balanced=True)
        else:
            sup_per_grp = n_super
        n_grp = -(-n_super // sup_per_grp)
        n_sup_pad = n_grp * sup_per_grp
        if n_sup_pad > n_super:
            x_super = jnp.pad(x_super, ((0, n_sup_pad - n_super), (0, 0), (0, 0), (0, 0)))
        x_groups = x_super.reshape(n_grp, sup_per_grp, blocks_per_tile, b_slab, n_g)
        s_local_sched = lax.optimization_barrier(jnp.arange(sup_per_grp, dtype=jnp.int32))

        def _run_macro_group(m_full, grp_args):
            g_idx, x_grp = grp_args
            c_grp = None
            if with_atoms:
                def _pre_grp_step(c_acc, p_i):
                    tb, ta, to, _, _, ph_p = _gather_slab_atoms(
                        atoms_t, p_i, waves, n_atoms_i, n_pts_slab, need_goff=True, need_cover=False)
                    e0_p = lax.dynamic_slice_in_dim(e_inv_z[0], p_i * n_pg, n_pg, axis=1)

                    def _one_sup_pre(_, sup_args):
                        c_s, x_s = sup_args
                        x_abc_s = _scatter_x_abc(x_s)

                        def _one_ib_pre(ib_args):
                            c_ib, x_ib = ib_args
                            e4_p = ctx.ifft_z(jnp.einsum("nabc,ap->npbc", x_ib, e0_p)).reshape(b_slab, n_pts_slab)
                            vals = jnp.take(e4_p, to, axis=-1, mode="fill", fill_value=0.0)
                            return c_ib + _project_slab_atoms(vals, tb, ta, ph_p, n_atoms_i)

                        return None, lax.map(_one_ib_pre, (c_s, x_abc_s))

                    _, c_next = lax.scan(_one_sup_pre, None, (c_acc, x_grp))
                    return c_next, None

                c_grp, _ = lax.scan(
                    _pre_grp_step,
                    jnp.zeros((sup_per_grp, blocks_per_tile, n_atoms_i, 2 * b_slab, rank_a), dtype=jnp.float64),
                    p_sched,
                )

            def _plane_outer(m_cur, p_i):
                theta_66_p = _theta_66_for_plane(p_i)
                tb = ta = tc = ph_p = None
                if with_atoms:
                    tb, ta, _, _, tc, ph_p = _gather_slab_atoms(
                        atoms_t, p_i, waves, n_atoms_i, n_pts_slab, need_goff=False, need_cover=True)
                ei_p = lax.dynamic_slice_in_dim(e_inv_z, p_i * n_pg, n_pg, axis=2)
                ef_p = lax.dynamic_slice_in_dim(e_fwd_z, p_i * n_pg, n_pg, axis=1)

                def _super_inner(m_s_acc, sup_item):
                    s_loc, x_s, c_s = sup_item
                    x_abc_s = _scatter_x_abc(x_s)
                    if with_atoms:
                        c_arg = c_s

                        def _one_ib_main(ib_args):
                            x_ib, c_ib = ib_args
                            kc_ib = jnp.einsum("atrq,abq->atbr", k_atoms_full, c_ib)
                            return _r_delta_one_ib(x_ib, kc_ib, theta_66_p, ei_p, ef_p, tb, ta, tc, ph_p, width)
                    else:
                        c_arg = jnp.zeros((blocks_per_tile,), dtype=jnp.int32)

                        def _one_ib_main(ib_args):
                            x_ib, _ = ib_args
                            return _r_delta_one_ib(x_ib, None, theta_66_p, ei_p, ef_p, None, None, None, None, width)

                    r_p_s = lax.map(_one_ib_main, (x_abc_s, c_arg)).reshape(r_tile, count, n_g_pad)
                    dm_s = _contract_r_super_with_left(
                        r_p_s, left, left_mirrored, hoist_left, starts, width, p, r_tile, count, n_rows)
                    row_off = (g_idx * sup_per_grp + s_loc) * r_tile
                    prev = lax.dynamic_slice_in_dim(m_s_acc, row_off, r_tile, axis=2)
                    return lax.dynamic_update_slice_in_dim(m_s_acc, prev + dm_s, row_off, axis=2), None

                c_scan = jnp.zeros((sup_per_grp,), dtype=jnp.int32) if c_grp is None else c_grp
                m_next, _ = lax.scan(_super_inner, m_cur, (s_local_sched, x_grp, c_scan))
                return m_next, None

            m_out, _ = lax.scan(_plane_outer, m_full, p_sched)
            return m_out, None

        m_init = jnp.zeros((count, p, n_sup_pad * r_tile, p * n_rows), left.dtype)
        if n_grp == 1:
            m_full, _ = _run_macro_group(m_init, (jnp.int32(0), x_groups[0]))
        else:
            m_full, _ = lax.scan(
                _run_macro_group, m_init,
                (lax.optimization_barrier(jnp.arange(n_grp, dtype=jnp.int32)), x_groups))
        return m_full[:, :, :n_rows, :].reshape(count, p * n_rows, p * n_rows)

    rep = P()
    set_spec = (_G_SHARD, _G_SHARD, (_AT_SHARD_4D if with_atoms else None))
    atoms_spec = _pg_atoms_spec(with_atoms=with_atoms, n_blk=n_blk, with_cover=True)
    return _compiled(mesh, _moment_pg_kernel, (_BY_ROW, rep, (set_spec,) * n_sets, _G_TABLES_SPEC, atoms_spec), _FACE)


@lru_cache(maxsize=8)
def moment_program(mesh, plan, block: int, paired: bool, n_sets: int, with_atoms: bool):
    """``M_kappa^dagger`` of every Arch P-G :class:`OrbitalSetG` as faces ``(set kappa, nu, mu)``."""
    r_super_cap, slab_cap = int(_R_SUPER_TILE_BYTES), int(_PLANE_SLAB_BYTES)

    def _dispatch(field, waves, sets, atoms):
        if not sets or not isinstance(sets[0], OrbitalSetG):
            raise TypeError("moment_program requires Arch P-G OrbitalSetG sets")
        g_grid = sets[0].g_grid
        ax, n_pg, n_blk = choose_plane_blocks(g_grid.grid, n_sets, axis=g_grid.axis, cap_bytes=slab_cap)
        hoist_cap = _left_hoist_cap_bytes()
        atoms_use = _prepare_pg_atoms(
            atoms, mesh, with_atoms=with_atoms, n_pg=n_pg, n_blk=n_blk, ax=ax, need_cover=True)
        try:
            fn = _moment_program_pg(
                mesh, plan, g_grid, int(block), bool(paired), int(n_sets), bool(with_atoms),
                bool(sets[0].alias_free), int(n_pg), int(n_blk),
                int(atoms_use.n_atoms) if with_atoms else 0,
                int(atoms_use.rank) if with_atoms else 0, r_super_cap, slab_cap, hoist_cap)
            sets_t = tuple((s.theta, s.constant, s.kernel) for s in sets)
            atoms_t = _pack_pg_atoms(atoms_use, with_atoms=with_atoms, n_blk=n_blk, with_cover=True)
            return fn(field, waves, sets_t, sets[0].g_tables, atoms_t)
        finally:
            _release_temp_atoms(atoms_use, atoms)

    return _dispatch


@lru_cache(maxsize=8)
def _empty_pull_g_program(mesh, n_2z_loc: int, n_own_atoms: int, rank: int, with_atoms: bool):
    def local():
        tab = jnp.zeros((int(n_2z_loc), ACC_G_ROWS), dtype=jnp.float64)
        ker = (jnp.zeros((int(n_own_atoms), 3, int(rank), int(rank)), dtype=jnp.float64)
               if with_atoms else None)
        return tab, ker

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(), out_specs=(_G_SHARD, _AT_SHARD_4D if with_atoms else P()),
        check_vma=False))


def empty_pull_for_crystal(mesh, crystal, *, plan=None) -> PulledG:
    """Allocate the Arch P-G sharded :class:`PulledG` pull accumulator for ``crystal``."""
    del plan
    g_grid, g_tables = getattr(crystal, "g_grid", None), getattr(crystal, "g_tables", None)
    if g_grid is None or g_tables is None:
        raise ValueError("empty_pull_for_crystal requires Arch P-G crystal.g_grid and crystal.g_tables")
    atoms = crystal.atoms
    with_atoms = atoms is not None
    if with_atoms:
        n_own = int(atoms.basis.shape[0]) // int(mesh.size)
        rank = int(atoms.rank if isinstance(atoms, ShardedAtoms) else atoms.basis.shape[2])
        n_atoms = int(atoms.n_atoms if isinstance(atoms, ShardedAtoms) else atoms.basis.shape[0])
    else:
        n_own, rank, n_atoms = 0, 0, 0
    tab, ker = _empty_pull_g_program(mesh, g_grid.n_2z_loc, n_own, rank, with_atoms)()
    return PulledG(tab, ker, g_tables, g_grid, n_atoms=n_atoms, rank=rank)


@lru_cache(maxsize=16)
def _pull_program_pg_jit(
    mesh, plan, g_grid: S2ZetaGrid, block: int, paired: bool, with_atoms: bool,
    n_pg: int, n_blk: int, n_atoms_i: int, rank_a: int, r_super_cap: int, slab_cap: int,
    return_turned: bool = False,
    with_half: bool = False,
    half_many: int = 1,
    half_atoms_sharded: bool = False,
):
    """Compiled Arch P-G ``pull_program`` donating ONLY ``(acc_table, acc_kernel_or_half)`` (never ``g_tables``).

    With ``with_half=True`` (mutually exclusive with ``with_atoms=True``), fuses :func:`half_pull_program`
    into the same 3D/slab IFFT pass so ``both`` is computed once per block instead of twice.
    """
    import runtime.tiles as _tiles
    from common.wfn_transforms import plane_split
    from lxkit import ordered_psum_scatter
    p, many = int(mesh.shape["x"]), (2 if paired else 1)
    r_cap, slab_cap_eff = _r_super_cap_bytes(r_super_cap), _plane_slab_cap_bytes(slab_cap)
    ax, n_b, n_c, n_r = g_grid.axis, g_grid.n_b, g_grid.n_c, g_grid.n_r
    ps, plan_2z = n_b * n_c, g_grid.sphere_plan_2z
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)
    ctx = _pg_plane_setup(mesh, plan, g_grid, n_pg, n_blk, for_moment=False)

    def _pull_pg_kernel(acc_pair, field, s, waves, atoms_t, g_tables):
        acc_tab, acc_ker = acc_pair
        f = field[0]
        n, n_g = f.shape
        width, starts = _wave_chunks(n_g, (8.0 if paired else 16.0) * p * n * 5)
        is_real_f = paired and not jnp.iscomplexobj(f)
        f_eff = f if (is_real_f or not paired) else real_rows(f)
        left = _padded(f_eff, width)
        s_eff = (s.real if jnp.iscomplexobj(s) else s) if paired else jnp.conj(s)
        s_mat = jnp.transpose(s_eff.reshape(4, p, n, p * n), (1, 0, 2, 3)).reshape(
            p * 4 * n, p * n)
        y = _apply_face_to_wave_rows(s_mat, left, starts, width, p).reshape(4, n, -1)[..., :n_g]
        turned_out = jnp.concatenate([f_eff[None], y[1:]], axis=0) if return_turned else None

        h_idx = h_bas = live_h = phase_h = ph_live = None
        n_at_h = n_s_h = rank_h = 0
        if with_half:
            if half_atoms_sharded:
                h_idx = lax.all_gather(atoms_t[0], ("x", "y"), axis=0, tiled=True)
                h_bas = lax.all_gather(atoms_t[1], ("x", "y"), axis=0, tiled=True)
            else:
                h_idx, h_bas = atoms_t
            n_at_h, n_s_h, rank_h = (int(d) for d in h_bas.shape)
            live_h = jnp.any(h_bas != 0.0, axis=2)
            phase_h = waves.phase
            if phase_h is not None:
                if int(phase_h.shape[0]) < n_at_h:
                    phase_h = jnp.pad(phase_h, ((0, n_at_h - int(phase_h.shape[0])), (0, 0)))
                phase_h = jnp.where(live_h, phase_h, 0.0)
            ph_live = live_h if phase_h is None else phase_h

        if n_blk == 1:
            if with_half:
                rows, n_fblk = many * block, -(-n // (many * block))
                m_sup = max(1, min(int(half_many), n_fblk))
                n_sup = -(-n_fblk // m_sup)
                sec14_box = _scatter_second_14(waves, plan)
                first_box = _first_box_from_sec14(sec14_box)

                def cut_sup(a):
                    a = jnp.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, n_sup * m_sup * rows - n), (0, 0)])
                    a = a.reshape(*a.shape[:-2], n_sup, m_sup, rows, n_g)
                    return jnp.moveaxis(a, (-4, -3), (0, 1))

                def _one_blk_half(tab_c, b_args):
                    x_b, yy_b = b_args
                    if paired:
                        x_b = _pair_real(x_b, waves.partner) if is_real_f else _pair(x_b)
                        yy_b = _pair_real(yy_b, waves.partner)
                    both = _pull_both_rbox(x_b, yy_b, waves, plan, sec14_box, first_box, n_r)
                    tab_next = tab_c + _pull_101_delta_slab(both[:14], both[14:])
                    on4 = jnp.stack([jnp.take(both[k], h_idx, axis=1) for k in _PULL_ATOM_CH], axis=0)
                    on4 = on4 * ph_live[None, None, :, :]
                    on4_ri = jnp.concatenate([on4.real, on4.imag], axis=1)
                    # Keep atom axis a at axis 0 for contiguous batched GEMMs:
                    # on0: (n_at_h, 2*b_loc, n_s_h), on13: (n_at_h, 2*b_loc, n_s_h, 3).
                    on0 = jnp.swapaxes(on4_ri[0], 0, 1)
                    on13 = jnp.transpose(on4_ri[1:], (2, 1, 3, 0))
                    return tab_next, (on0, on13)

                def _one_sup_half(carry, sup_args):
                    tab_c, half_c = carry
                    x_s, y_s = sup_args
                    if m_sup == 1:
                        tab_next, (on0, on13) = _one_blk_half(tab_c, (x_s[0], y_s[0]))
                    else:
                        tab_next, (on0_stk, on13_stk) = lax.scan(_one_blk_half, tab_c, (x_s, y_s), unroll=1)
                        on0 = jnp.swapaxes(on0_stk, 0, 1).reshape(n_at_h, -1, n_s_h)
                        on13 = jnp.swapaxes(on13_stk, 0, 1).reshape(n_at_h, -1, n_s_h, 3)
                    c_sup = jnp.einsum("abs,asr->abr", on0, h_bas)
                    half_next = half_c + jnp.einsum("absk,abr->askr", on13, c_sup)
                    return (tab_next, half_next), None

                (tab_r, half_fin), _ = lax.scan(
                    _one_sup_half,
                    (jnp.zeros((ACC_G_ROWS, n_r), dtype=jnp.float64), acc_ker[0]),
                    (cut_sup(f), cut_sup(y)),
                    unroll=1,
                )
                cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
                tab_delta = _rbox_real_to_g_psum_scatter(tab_r, cell_all, g_tables.partner_loc, plan_2z, g_grid.grid)
                new_tab = acc_tab + jnp.where(g_tables.valid[:, None], tab_delta, 0.0)
                new_half = half_fin[None]
                return ((new_tab, new_half), turned_out) if return_turned else (new_tab, new_half)

            atoms_full, waves_eff, n_at_pad = None, waves, 0
            if with_atoms:
                atoms_full, waves_eff, n_at_pad = _gather_full_atoms_and_waves(atoms_t, waves, n_r, with_cover=False)
            rows, n_fblk = many * block, -(-n // (many * block))
            sec14_box = _scatter_second_14(waves_eff, plan)
            first_box = _first_box_from_sec14(sec14_box)

            def cut(a):
                a = jnp.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, n_fblk * rows - n), (0, 0)])
                return jnp.moveaxis(a.reshape(*a.shape[:-2], n_fblk, rows, n_g), -3, 0)

            def one_1(carry, args):
                tab_r, ker_r = carry
                x_b, yy_b = args
                if paired:
                    x_b = _pair_real(x_b, waves_eff.partner) if is_real_f else _pair(x_b)
                    yy_b = _pair_real(yy_b, waves_eff.partner)
                both = _pull_both_rbox(x_b, yy_b, waves_eff, plan, sec14_box, first_box, n_r)
                if with_atoms:
                    c_a, zs_a = _pull_atom_proj(both, waves_eff, atoms_full, int(x_b.shape[0]))
                    ker_r = ker_r + jnp.einsum("adkbr,adbq->akrq", zs_a, c_a)
                return (tab_r + _pull_101_delta_slab(both[:14], both[14:]), ker_r), None

            init_k = jnp.zeros((n_at_pad, 3, rank_a, rank_a), dtype=jnp.float64) if with_atoms else None
            (tab_r, dk_all), _ = lax.scan(
                one_1, (jnp.zeros((ACC_G_ROWS, n_r), dtype=jnp.float64), init_k), (cut(f), cut(y)))
            cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
            tab_delta = _rbox_real_to_g_psum_scatter(tab_r, cell_all, g_tables.partner_loc, plan_2z, g_grid.grid)
            new_tab = acc_tab + jnp.where(g_tables.valid[:, None], tab_delta, 0.0)
            new_ker = (acc_ker + ordered_psum_scatter(dk_all, ("x", "y"), scatter_dimension=0, tiled=True)
                       if with_atoms else acc_ker)
            return ((new_tab, new_ker), turned_out) if return_turned else (new_tab, new_ker)

        # ---- n_blk > 1: ISDF route_g plane-block streaming ----
        n_pts_slab = n_pg * ps
        b_slab = _choose_b_slab(n, many, block, n_blk, n_pts_slab, slab_cap_eff)
        if with_half:
            b_slab = min(
                b_slab,
                _tiles.tile_units(
                    16.0 * float(n_at_h) * float(3 * n_s_h + rank_h),
                    b_slab, cap_bytes=r_cap,
                ),
            )
            if int(half_many) > 0:
                b_slab = max(1, min(b_slab, max(1, int(half_many) * block)))
        rows = many * b_slab
        n_fblk = -(-n // rows)
        p_of_as = off_of_as = None
        if with_atoms:
            n_at_pad = int(acc_ker.shape[0]) * int(mesh.size)
            blocks_per_super = _tiles.tile_units(
                8.0 * float(n_atoms_i) * 8.0 * float(b_slab) * float(rank_a),
                n_fblk, cap_bytes=r_cap, balanced=True)
        elif with_half:
            n_at_pad = 0
            blocks_per_super = _tiles.tile_units(
                8.0 * float(n_at_h) * float(3 * n_s_h + rank_h) * float(2 * b_slab),
                n_fblk, cap_bytes=r_cap, balanced=True)
            if int(half_many) > 0:
                blocks_per_super = max(1, min(blocks_per_super, max(1, int(half_many) * block // max(1, b_slab))))
            coord_a_h, inp_a_h = plane_split(h_idx, g_grid.grid, ax)
            p_of_as = coord_a_h // n_pg
            off_of_as = (coord_a_h - p_of_as * n_pg) * ps + inp_a_h
        else:
            n_at_pad, blocks_per_super = 0, n_fblk
        n_super, r_super = -(-n_fblk // blocks_per_super), blocks_per_super * rows

        def _prep_fields(arr):
            arr_p = jnp.pad(arr, [(0, 0)] * (arr.ndim - 2) + [(0, n_super * r_super - n), (0, 0)])
            arr_b = arr_p.reshape(*arr_p.shape[:-2], n_super * blocks_per_super, rows, n_g)
            if paired:
                is_r = (arr is f) and is_real_f
                arr_b = _pair_real(arr_b, waves.partner) if (is_r or (arr is not f)) else _pair(arr_b)
            return jnp.moveaxis(
                arr_b.reshape(*arr_p.shape[:-2], n_super, blocks_per_super, b_slab, n_g), -4, 0)

        x_sup = _prep_fields(f)
        y_sup = jnp.swapaxes(_prep_fields(y), 1, 2)
        e_inv_z, e_fwd_2z = jnp.asarray(ctx.e_inv_z), jnp.asarray(ctx.e_fwd_2z)
        col_to_bc = jnp.asarray(g_grid.col_to_bc_compact)
        p_sec, p_first, _ = _waves_axial_poly_coeffs(waves, plan, cart_np, ax)
        sec14_box_full = first_box_full = None
        if ctx.has_nyq_a:
            s14 = _scatter_second_14(waves, plan)
            perm4 = (0, 1 + ctx.fwd_perm[0], 1 + ctx.fwd_perm[1], 1 + ctx.fwd_perm[2])
            sec14_box_full = jnp.transpose(s14, perm4)
            first_box_full = jnp.transpose(_first_box_from_sec14(s14), perm4)
        p_sched = lax.optimization_barrier(jnp.arange(n_blk, dtype=jnp.int32))

        def _one_super_pull(carry, sup_args):
            cyl_acc, dk_acc = carry
            x_s, y_s = sup_args
            xy_box = plan.scatter_to_compact(
                jnp.concatenate([x_s[:, None, :, :], y_s], axis=1), waves.index, compact_index=True)
            xy_abc = jnp.transpose(
                xy_box, (0, 1, 2, 3 + ctx.fwd_perm[0], 3 + ctx.fwd_perm[1], 3 + ctx.fwd_perm[2]))

            def _p_step(p_carry, p_i):
                cyl_c, ap_c = p_carry
                ei_p = lax.dynamic_slice_in_dim(e_inv_z, p_i * n_pg, n_pg, axis=2)
                ef2z_p = lax.dynamic_slice_in_dim(e_fwd_2z, p_i * n_pg, n_pg, axis=0)
                tb = ta = to = ph_p = off_p = None
                if with_atoms:
                    tb, ta, to, _, _, ph_p = _gather_slab_atoms(
                        atoms_t, p_i, waves, n_atoms_i, n_pts_slab, need_goff=True, need_cover=False)
                elif with_half:
                    in_slab = live_h & (p_of_as == p_i)
                    off_p = jnp.where(in_slab, off_of_as, jnp.int32(n_pts_slab))

                def _ib_step(acc_p_c, ib_args):
                    xy_ib, ap_ib = ib_args
                    x_ib, y_ib = xy_ib[0], xy_ib[1:]
                    e14_bc = _eval_sec14_plane_slab(
                        x_ib, ei_p, p_sec, sec14_box_full, has_nyq_a=ctx.has_nyq_a, field_first=False)
                    y01_bc = jnp.einsum("mnabc,ap->mnpbc", y_ib[:2], ei_p[0])
                    if not ctx.has_nyq_a:
                        t2_bc = jnp.einsum("nspbc,fsbc->fnpbc", jnp.einsum("nabc,sap->nspbc", y_ib[2], ei_p[:3]), p_first)
                        t3_bc = jnp.einsum("nspbc,fsbc->fnpbc", jnp.einsum("nabc,sap->nspbc", y_ib[3], ei_p[:3]), p_first)
                    else:
                        t2_bc = jnp.einsum("nabc,fabc,ap->fnpbc", y_ib[2], first_box_full, ei_p[0])
                        t3_bc = jnp.einsum("nabc,fabc,ap->fnpbc", y_ib[3], first_box_full, ei_p[0])
                    both_p = ctx.ifft_z(jnp.concatenate([e14_bc, y01_bc, t2_bc, t3_bc], axis=0)).reshape(
                        26, b_slab, n_pts_slab)
                    acc_p_new = acc_p_c + _pull_101_delta_slab(both_p[:14], both_p[14:])
                    if with_atoms:
                        s_at = jnp.stack([jnp.take(both_p[k], to, axis=-1, mode="fill", fill_value=0.0)
                                          for k in _PULL_ATOM_CH], axis=0)
                        ap_ib = ap_ib + _project_slab_atoms(s_at, tb, ta, ph_p, n_atoms_i).reshape(
                            n_atoms_i, 2, 4, b_slab, rank_a)
                    elif with_half:
                        c_ib, y_at_ib = ap_ib
                        on4_p = jnp.stack([jnp.take(both_p[k], off_p, axis=-1, mode="fill", fill_value=0.0)
                                           for k in _PULL_ATOM_CH], axis=0)
                        if phase_h is not None:
                            on4_p = on4_p * phase_h[None, None, :, :]
                        on4_ri = jnp.concatenate([on4_p.real, on4_p.imag], axis=1)
                        on0_p = jnp.swapaxes(on4_ri[0], 0, 1)
                        on13_p = jnp.transpose(on4_ri[1:], (2, 1, 3, 0))
                        ap_ib = (c_ib + jnp.einsum("abs,asr->abr", on0_p, h_bas), y_at_ib + on13_p)
                    return acc_p_new, ap_ib

                ap_dummy = ap_c if (with_atoms or with_half) else jnp.zeros((blocks_per_super,), dtype=jnp.int32)
                acc_p, ap_new = lax.scan(
                    _ib_step, jnp.zeros((ACC_G_ROWS, n_pts_slab), dtype=jnp.float64), (xy_abc, ap_dummy))
                acc_p_pad = jnp.concatenate([acc_p, jnp.zeros((1, n_pts_slab), dtype=jnp.float64)], axis=0)
                f_bc = ctx.fft_2z(
                    lax.complex(acc_p_pad[0::2], acc_p_pad[1::2]).reshape(51, n_pg, n_b, n_c)
                ).reshape(51, n_pg, g_grid.kb * g_grid.kc)
                f_cols_t = jnp.transpose(jnp.take(f_bc, col_to_bc, axis=-1, mode="fill", fill_value=0.0), (2, 0, 1))
                f_loc = ordered_psum_scatter(f_cols_t, ("x", "y"), scatter_dimension=0, tiled=True)
                return (cyl_c + jnp.einsum("cmp,pa->cma", f_loc, ef2z_p),
                        ap_new if (with_atoms or with_half) else ap_c), None

            if with_atoms:
                ap_init = jnp.zeros((blocks_per_super, n_atoms_i, 2, 4, b_slab, rank_a), dtype=jnp.float64)
            elif with_half:
                ap_init = (
                    jnp.zeros((blocks_per_super, n_at_h, 2 * b_slab, rank_h), dtype=jnp.float64),
                    jnp.zeros((blocks_per_super, n_at_h, 2 * b_slab, n_s_h, 3), dtype=jnp.float64),
                )
            else:
                ap_init = jnp.zeros((), dtype=jnp.int32)
            (cyl_acc, ap_fin), _ = lax.scan(_p_step, (cyl_acc, ap_init), p_sched)
            if with_atoms:
                dk_phys = jnp.einsum("iadkbr,iadbq->akrq", ap_fin[:, :, :, 1:], ap_fin[:, :, :, 0])
                if n_at_pad > n_atoms_i:
                    dk_phys = jnp.pad(dk_phys, ((0, n_at_pad - n_atoms_i), (0, 0), (0, 0), (0, 0)))
                dk_acc = dk_acc + dk_phys
            elif with_half:
                c_fin, y_at_fin = ap_fin
                c_flat = jnp.swapaxes(c_fin, 0, 1).reshape(n_at_h, -1, rank_h)
                y_flat = jnp.swapaxes(y_at_fin, 0, 1).reshape(n_at_h, -1, n_s_h, 3)
                dk_acc = dk_acc + jnp.einsum("absk,abr->askr", y_flat, c_flat)
            return (cyl_acc, dk_acc), None

        cyl_zero = jnp.zeros((g_grid.n_col_loc, 51, g_grid.n_za), dtype=jnp.complex128)
        if with_atoms:
            dk_zero = jnp.zeros((n_at_pad, 3, rank_a, rank_a), dtype=jnp.float64)
        elif with_half:
            dk_zero = acc_ker[0]
        else:
            dk_zero = jnp.zeros((), dtype=jnp.int32)
        if n_super == 1:
            (cyl_fin, dk_fin), _ = _one_super_pull((cyl_zero, dk_zero), (x_sup[0], y_sup[0]))
        else:
            (cyl_fin, dk_fin), _ = lax.scan(_one_super_pull, (cyl_zero, dk_zero), (x_sup, y_sup))

        cyl_flat = jnp.transpose(cyl_fin, (0, 2, 1)).reshape(g_grid.n_col_loc * g_grid.n_za, 51)
        z_loc = jnp.take(cyl_flat, g_tables.cyl_slot_loc, axis=0, mode="fill", fill_value=0.0)
        tab_delta = _paired_complex_to_real_rows(z_loc, g_tables.partner_loc, ACC_G_ROWS)
        new_tab = acc_tab + jnp.where(g_tables.valid[:, None], tab_delta, 0.0)
        if with_atoms:
            new_ker = acc_ker + ordered_psum_scatter(dk_fin, ("x", "y"), scatter_dimension=0, tiled=True)
        elif with_half:
            new_ker = dk_fin[None]
        else:
            new_ker = acc_ker
        return ((new_tab, new_ker), turned_out) if return_turned else (new_tab, new_ker)

    rep = P()
    acc_spec = (_G_SHARD, _EACH_HALF if with_half else (_AT_SHARD_4D if with_atoms else rep))
    if with_half:
        atoms_spec = (_AT_SHARD_2D, _AT_SHARD_3D) if half_atoms_sharded else (rep, rep)
    else:
        atoms_spec = _pg_atoms_spec(with_atoms=with_atoms, n_blk=n_blk, with_cover=False)
    out_spec = (acc_spec, _BY_ROW) if return_turned else acc_spec
    return _compiled(mesh, _pull_pg_kernel, (acc_spec, _BY_ROW, _FACE, rep, atoms_spec, _G_TABLES_SPEC),
                     out_spec, donate_argnums=(0,))


@lru_cache(maxsize=32)
def pull_program(
    mesh, plan, block: int, paired: bool, with_atoms: bool, *,
    return_turned: bool = False, with_half: bool = False, half_many: int = 1,
):
    """Add one q to the Arch P-G :class:`PulledG` accumulator; ``s`` ``(4, nu, mu)`` are Hermitian faces.

    With ``return_turned=True``, also returns ``[F, y_1, y_2, y_3]`` (shape ``(4, nu, n_G)``,
    ``_BY_ROW``, real rows when ``paired=True``) so callers needing :func:`half_pull_program` do
    not recompute ``y = s F``.

    With ``with_half=True`` (mutually exclusive with ``with_atoms=True``), fuses sphere
    half-pull accumulation into the same IFFT pass: call as ``prog(acc, field, s, waves, atoms_half, half_acc)``
    (accepting replicated or ``P(('x', 'y'), ...)``-sharded ``atoms_half``) and returns
    ``(acc_out, half_out)`` (or ``(acc_out, half_out, turned_out)`` when ``return_turned=True``).
    """
    if with_half and with_atoms:
        raise ValueError("pull_program: with_half=True is mutually exclusive with with_atoms=True")
    r_super_cap, slab_cap = int(_R_SUPER_TILE_BYTES), int(_PLANE_SLAB_BYTES)

    def _is_sharded_xy(arr) -> bool:
        spec = getattr(getattr(arr, "sharding", None), "spec", None)
        return bool(spec is not None and len(spec) >= 1 and spec[0] == ("x", "y"))

    def _dispatch(acc, field, s, waves, atoms, half=None):
        if not isinstance(acc, PulledG):
            raise TypeError(f"pull_program requires Arch P-G PulledG accumulator, got {type(acc).__name__}")
        if with_half:
            if half is None or atoms is None:
                raise ValueError("pull_program(..., with_half=True) requires atoms and half accumulator.")
            if acc.kernel is not None:
                raise ValueError("pull_program(..., with_half=True) is mutually exclusive with acc.kernel.")
        g_grid = acc.g_grid
        ax, n_pg, n_blk = choose_plane_blocks(
            g_grid.grid, 2, axis=g_grid.axis, cap_bytes=slab_cap, n_channels=ACC_G_ROWS)
        if with_half:
            h_sharded = _is_sharded_xy(atoms.basis)
            if _is_sharded_xy(atoms.index) != h_sharded:
                raise ValueError(
                    "pull_program(..., with_half=True): atoms.index and atoms.basis must have "
                    "matching ('x', 'y') sharding."
                )
            fn = _pull_program_pg_jit(
                mesh, plan, g_grid, int(block), bool(paired), False, int(n_pg), int(n_blk),
                0, 0, r_super_cap, slab_cap, bool(return_turned),
                True, max(1, int(half_many)), h_sharded,
            )
            res = fn((acc.table, half), field, s, waves, (atoms.index, atoms.basis), acc.g_tables)
            if return_turned:
                (new_tab, new_half), turned_out = res
                return (PulledG(new_tab, None, acc.g_tables, acc.g_grid, n_atoms=acc.n_atoms, rank=acc.rank),
                        new_half, turned_out)
            new_tab, new_half = res
            return PulledG(new_tab, None, acc.g_tables, acc.g_grid, n_atoms=acc.n_atoms, rank=acc.rank), new_half

        atoms_use = _prepare_pg_atoms(
            atoms, mesh, with_atoms=with_atoms, n_pg=n_pg, n_blk=n_blk, ax=ax, need_cover=False)
        try:
            fn = _pull_program_pg_jit(
                mesh, plan, g_grid, int(block), bool(paired), bool(with_atoms), int(n_pg), int(n_blk),
                int(atoms_use.n_atoms) if with_atoms else 0,
                int(atoms_use.rank) if with_atoms else 0, r_super_cap, slab_cap,
                bool(return_turned))
            atoms_t = _pack_pg_atoms(atoms_use, with_atoms=with_atoms, n_blk=n_blk, with_cover=False)
            res = fn((acc.table, acc.kernel), field, s, waves, atoms_t, acc.g_tables)
            if return_turned:
                (new_tab, new_ker), turned_out = res
                return PulledG(new_tab, new_ker, acc.g_tables, acc.g_grid, n_atoms=acc.n_atoms, rank=acc.rank), turned_out
            new_tab, new_ker = res
            return PulledG(new_tab, new_ker, acc.g_tables, acc.g_grid, n_atoms=acc.n_atoms, rank=acc.rank)
        finally:
            _release_temp_atoms(atoms_use, atoms)

    return _dispatch


# ---------------------------------------------------------------------------
# Open-leg atomic pull (one leg on every sphere point, one in atoms.basis)
# ---------------------------------------------------------------------------

def half_pull_bytes(n_atoms: int, n_s: int, rank: int) -> int:
    """Peak per-device bytes of ``half`` (input accumulator + reduced output) for ``n_atoms`` atoms."""
    return 2 * 8 * 3 * int(n_atoms) * int(n_s) * int(rank)


@lru_cache(maxsize=8)
def turn_fields_program(mesh, paired: bool):
    """``F`` and ``y_kappa = s_kappa^* F`` as rows ``(1 + k, nu, n_G)``; real rows if ``paired``."""
    p = int(mesh.shape["x"])

    def local(field, s):
        f = real_rows(field[0]) if (paired and jnp.iscomplexobj(field[0])) else field[0]
        s_eff = (s.real if jnp.iscomplexobj(s) else s) if paired else jnp.conj(s)
        k, n, n_g = int(s_eff.shape[0]), int(f.shape[0]), int(f.shape[1])
        width, starts = _wave_chunks(n_g, (8.0 if paired else 16.0) * p * n * (k + 1))
        s_mat = jnp.transpose(s_eff.reshape(k, p, n, p * n), (1, 0, 2, 3)).reshape(k * p * n, p * n)
        y = _apply_face_to_wave_rows(s_mat, _padded(f, width), starts, width, p).reshape(k, n, -1)
        return jnp.concatenate([f[None], y[..., :n_g]], axis=0)

    return _compiled(mesh, local, (_BY_ROW, _FACE), _BY_ROW)


@lru_cache(maxsize=16)
def _half_pull_jit(mesh, plan, block: int, many: int, paired: bool, atoms_sharded: bool):
    rows = (2 if paired else 1) * block

    def _half_pull_kernel(half, fields, waves, at_index, at_basis):
        if atoms_sharded:
            idx = lax.all_gather(at_index, ("x", "y"), axis=0, tiled=True)
            bas = lax.all_gather(at_basis, ("x", "y"), axis=0, tiled=True)
        else:
            idx, bas = at_index, at_basis
        fields = jnp.pad(fields, ((0, 0), (0, max(rows - fields.shape[1], 0)), (0, 0)))
        n, live = fields.shape[1], jnp.any(bas != 0.0, axis=2)
        n_at_h, n_s_h = int(bas.shape[0]), int(bas.shape[1])
        phase = waves.phase
        if phase is not None and int(phase.shape[0]) < n_at_h:
            phase = jnp.pad(phase, ((0, n_at_h - int(phase.shape[0])), (0, 0)))
        ph_live = live if phase is None else (phase * live)
        is_real = paired and not jnp.iscomplexobj(fields)

        def on_atoms(start):                                        # the last tile starts early, repeats left out
            first = jnp.minimum(start, n - rows)
            new = (first + jnp.arange(rows) >= start)[:, None]
            x = lax.dynamic_slice_in_dim(fields, first, rows, axis=1) * new
            x_in = (_pair_real(x, waves.partner) if is_real else _pair(x)) if paired else x
            on = plan.to_rbox(x_in, waves.index, norm="forward",
                              compact_index=True).reshape(4, block, -1)[..., idx]
            on = on * ph_live
            on_ri = jnp.concatenate([on.real, on.imag], axis=1)
            on0 = jnp.swapaxes(on_ri[0], 0, 1)                      # (n_at_h, 2*block, n_s_h)
            on13 = jnp.transpose(on_ri[1:], (2, 1, 3, 0))           # (n_at_h, 2*block, n_s_h, 3)
            return on0, on13

        def one(half_c, starts_b):
            on0_stk, on13_stk = lax.map(on_atoms, starts_b)
            on0 = jnp.swapaxes(on0_stk, 0, 1).reshape(n_at_h, -1, n_s_h)
            on13 = jnp.swapaxes(on13_stk, 0, 1).reshape(n_at_h, -1, n_s_h, 3)
            c = jnp.einsum("abs,asr->abr", on0, bas)
            return half_c + jnp.einsum("absk,abr->askr", on13, c), None

        starts = lax.optimization_barrier(
            jnp.arange(0, -(-n // (many * rows)) * many * rows, rows, dtype=jnp.int32).reshape(-1, many))
        return lax.scan(one, half[0], starts, unroll=1)[0][None]

    idx_spec = _AT_SHARD_2D if atoms_sharded else P()
    bas_spec = _AT_SHARD_3D if atoms_sharded else P()
    return _compiled(mesh, _half_pull_kernel, (_EACH_HALF, _BY_ROW, P(), idx_spec, bas_spec), _EACH_HALF, donate_argnums=(0,))


@lru_cache(maxsize=16)
def half_pull_program(mesh, plan, block: int, many: int, paired: bool, *, atoms_sharded: bool = False):
    """Add one q to ``half[atom, s, kappa, r] = Re sum_nu y_kappa(s)^* [basis^T F_nu](r)``.

    As :func:`pull_block` for its atomic part, without the basis on the first leg.  ``block``
    functions per transform; ``many`` such blocks are the inner dimension of the products, which
    would pass over all of ``half`` for a few functions otherwise.
    """
    fn = _half_pull_jit(mesh, plan, int(block), int(many), bool(paired), bool(atoms_sharded))
    return lambda half, fields, waves, atoms: fn(half, fields, waves, atoms.index, atoms.basis)


@lru_cache(maxsize=8)
def _summed_half_pull_jit(mesh, grid: tuple[int, int, int], scatter_atoms: bool):
    from lxkit import ordered_psum, ordered_psum_scatter
    n_r = int(np.prod(grid))

    def local(half, constant, at_index, at_basis):
        c0 = constant[0] if constant.ndim == 3 else constant
        live = jnp.any(at_basis != 0.0, axis=2) * 1.0
        a = n_r * c0[:, at_index] * live
        a, one = jnp.moveaxis(a, 0, 2), jnp.sum(at_basis, axis=1)        # (atom, s, kappa)
        reduced = (
            ordered_psum_scatter(half[0], ("x", "y"), scatter_dimension=0, tiled=True)
            if scatter_atoms else ordered_psum(half[0], ("x", "y"))
        )
        return reduced + 0.5 * (
            a[..., None] * one[:, None, None]
            + live[..., None, None] * jnp.einsum("ask,asr->akr", a, at_basis)[:, None])

    if scatter_atoms:
        return _compiled(mesh, local, (_EACH_HALF, P(), _AT_SHARD_2D, _AT_SHARD_3D), _AT_SHARD_4D)
    return _compiled(mesh, local, (_EACH_HALF, P(), P(), P()), P())


@lru_cache(maxsize=8)
def summed_half_pull_program(mesh, grid, *, scatter_atoms: bool = False):
    """The halves of all ranks, with the part of a constant field, low-passed.

    With ``scatter_atoms=True``, reduces via ``ordered_psum_scatter(..., scatter_dimension=0, tiled=True)``
    and applies the constant-field correction strictly to each rank's own atoms (``atoms.index`` /
    ``atoms.basis`` sharded on ``P(('x', 'y'), ...)`` with ``n_at_pad`` divisible by ``mesh.size``),
    returning ``half_own`` sharded on ``P(('x', 'y'), None, None, None)``.
    """
    fn = _summed_half_pull_jit(mesh, tuple(int(v) for v in grid), bool(scatter_atoms))
    return lambda half, constant, atoms: fn(half, constant, atoms.index, atoms.basis)


@lru_cache(maxsize=8)
def _finish_and_fold_pull_g_jit(mesh, g_grid: S2ZetaGrid, has_atoms: bool, with_constant: bool):
    """Rank-local G-space ``pulled_tables`` + ``fold_constant`` (0 3D FFTs on ``table``)."""
    plan_2z, n_r = g_grid.sphere_plan_2z, g_grid.n_r
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)
    first_idx, half_v = np.asarray(_FIRST, dtype=np.int32), np.asarray(_HALF, dtype=np.float64)

    def local(acc_tab, acc_ker, atoms_t, g_tables, long_waves):
        n_loc = int(acc_tab.shape[0])
        base2 = 1 + N_LEFT
        base3 = base2 + N_LEFT * N_LEFT
        t0, t1 = acc_tab[:, 0], acc_tab[:, 1:base2]
        t2 = acc_tab[:, base2:base3].reshape(n_loc, N_LEFT, N_LEFT)
        d3_14 = acc_tab[:, base3:].reshape(n_loc, N_LEFT, len(_INDEP_SECOND))
        d3_1 = -0.5 * (d3_14[:, :, 8] + d3_14[:, :, 11] + d3_14[:, :, 13])
        t3 = jnp.concatenate([d3_14[:, :, :1], d3_1[:, :, None], d3_14[:, :, 1:]], axis=2)

        value = jnp.zeros((n_loc, N_LEFT, N_ORB), dtype=jnp.float64).at[:, :, SECOND_POWER].set(t3)
        value = value.at[:, :, :N_LEFT].add(t2).at[:, 0, :N_LEFT].add(t1).at[:, 0, 0].add(t0)
        slope = jnp.zeros((n_loc, N_LEFT, N_ORB), dtype=jnp.float64).at[:, :, :N_LEFT].set(
            3.0 * jnp.asarray(half_v)[None, None, :] * t3[:, :, first_idx])
        slope = slope.at[:, 0, :N_LEFT].add(2.0 * t2[:, 1, :]).at[:, 0, 0].add(t1[:, 1])
        table_g = jnp.stack([value, slope], axis=1) / float(n_r)

        c_g = -jnp.stack([
            jnp.stack([t1[:, 1], t2[:, 1, 1], t3[:, 1, first_idx[1]]], axis=1),
            jnp.stack([2.0 * t2[:, 1, 1], 3.0 * t3[:, 1, first_idx[1]], jnp.zeros((n_loc,), dtype=jnp.float64)], axis=1),
        ], axis=1) / float(n_r)

        g_cart = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(cart_np)
        q2 = jnp.sum(g_cart * g_cart, axis=1) + 0j
        first_g = jnp.stack([q2, jnp.ones_like(q2), *(-2j * g_cart[:, a] for a in range(3))], axis=1)
        w = _low_pass_taper(jnp.sqrt(jnp.sum(g_cart * g_cart, axis=1)), long_waves)
        c_cplx = w[:, None, None] * _from_real_rows_axis0(
            c_g.reshape(n_loc, 6), g_tables.partner_loc).reshape(n_loc, 2, 3)

        table_g = (
            table_g.at[:, :, 0, 1].add(_hermitian_real_rows(c_cplx[:, :, 0], g_tables.partner_loc, g_tables.valid))
            .at[:, :, :, 1].add(_hermitian_real_rows(first_g[:, None, :] * c_cplx[:, :, 1:2], g_tables.partner_loc, g_tables.valid))
            .at[:, :, :, 5].add(_hermitian_real_rows(first_g[:, None, :] * c_cplx[:, :, 2:3], g_tables.partner_loc, g_tables.valid))
        )
        table_g = jnp.where(g_tables.valid[:, None, None, None], table_g, 0.0)
        if not (has_atoms or with_constant):
            return table_g, None

        c_lp_rr = _hermitian_real_rows(c_cplx.reshape(n_loc, 6), g_tables.partner_loc, g_tables.valid)
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        const_lp = _g_real_rows_to_rbox(c_lp_rr, g_tables.partner_loc, cell_all, plan_2z, n_r).reshape(2, 3, n_r)
        if with_constant:
            return table_g, const_lp
        k_raw = jnp.stack([
            acc_ker, jnp.stack([2.0 * acc_ker[:, 1], 3.0 * acc_ker[:, 2], 0.0 * acc_ker[:, 0]], axis=1),
        ], axis=1)
        a_idx, a_bas = atoms_t
        a_own = n_r * jnp.einsum("asr,epas->aepr", a_bas, const_lp[:, :, a_idx])
        one_own = jnp.einsum("aepr,aq->aeprq", a_own, jnp.sum(a_bas, axis=1))
        return table_g, k_raw + 0.5 * (one_own + jnp.swapaxes(one_own, -1, -2))

    rep = P()
    at_spec = (_AT_SHARD_2D, _AT_SHARD_3D) if has_atoms else rep
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(_G_SHARD, _AT_SHARD_4D if has_atoms else rep, at_spec, _G_TABLES_SPEC, rep),
        out_specs=(P(("x", "y"), None, None, None),
                   P(("x", "y"), None, None, None, None) if has_atoms else rep),
        check_vma=False))


@lru_cache(maxsize=8)
def finish_and_fold_pull_g_program(mesh, g_grid: S2ZetaGrid, has_atoms: bool, *, with_constant: bool = False):
    """Arch P-G fused G-space pull finalizer: consumes ``acc.table``/``acc.kernel`` (preserves ``g_tables``).

    ``with_constant`` (without atoms): the low-passed pull of a constant field ``(2, 3, n_r)`` on every device in place
    of the kernel, for callers with matrices of their own on the atoms (:mod:`gw.forces.closure`).
    """
    if with_constant and has_atoms:
        raise ValueError("finish_and_fold_pull_g_program: the constant part goes into the kernel of the atoms")
    fn = _finish_and_fold_pull_g_jit(mesh, g_grid, bool(has_atoms), bool(with_constant))

    def _run(acc: PulledG, atoms: ShardedAtoms | None, long_waves):
        from common.collectives import device_put_process_local_cached
        from common.host_spill import safe_delete
        lw = (long_waves if isinstance(long_waves, jax.Array)
              else device_put_process_local_cached(np.float64(long_waves), NamedSharding(mesh, P())))
        out = fn(acc.table, acc.kernel, None if not has_atoms else (atoms.index, atoms.basis), acc.g_tables, lw)
        safe_delete(acc.table, acc.kernel)
        return out

    return _run


@lru_cache(maxsize=8)
def expand_table_g_to_rbox_program(mesh, g_grid: S2ZetaGrid, ch_chunk: int = 8):
    """Transform sharded ``table_eval_G (n_2z_pad, 2, 5, 16)`` -> replicated ``(2, 5, 16, n_r)`` in chunks."""
    plan_2z, n_r, c_blk = g_grid.sphere_plan_2z, g_grid.n_r, max(2, (int(ch_chunk) // 2) * 2)

    def local(table_g, g_tables):
        n_loc = int(table_g.shape[0])
        flat_g = table_g.reshape(n_loc, 2 * N_LEFT * N_ORB)
        n_tot = int(flat_g.shape[1])
        n_blk_c = -(-n_tot // c_blk)
        pad_c = n_blk_c * c_blk - n_tot
        if pad_c:
            flat_g = jnp.pad(flat_g, ((0, 0), (0, pad_c)))
        chunks = jnp.transpose(flat_g.reshape(n_loc, n_blk_c, c_blk), (1, 0, 2))
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        _, r_chunks = lax.scan(
            lambda _, blk_g: (None, _g_real_rows_to_rbox(blk_g, g_tables.partner_loc, cell_all, plan_2z, n_r)),
            None, chunks)
        return r_chunks.reshape(-1, n_r)[:n_tot].reshape(2, N_LEFT, N_ORB, n_r)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(P(("x", "y"), None, None, None), _G_TABLES_SPEC),
        out_specs=P(), check_vma=False))


def _expand_flat_g_chunks_to_rbox(flat_g, g_tables, plan_2z, n_r: int, c_blk: int):
    """Transform rank-local ``(n_2z_loc, n_ch)`` real-row G-modes -> replicated ``(n_ch, n_r)`` in chunks."""
    n_loc, n_tot = int(flat_g.shape[0]), int(flat_g.shape[1])
    n_blk_c = -(-n_tot // c_blk)
    pad_c = n_blk_c * c_blk - n_tot
    if pad_c:
        flat_g = jnp.pad(flat_g, ((0, 0), (0, pad_c)))
    chunks = jnp.transpose(flat_g.reshape(n_loc, n_blk_c, c_blk), (1, 0, 2))
    cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
    _, r_chunks = lax.scan(
        lambda _, blk_g: (None, _g_real_rows_to_rbox(blk_g, g_tables.partner_loc, cell_all, plan_2z, n_r)),
        None, chunks)
    return r_chunks.reshape(-1, n_r)[:n_tot]


@lru_cache(maxsize=16)
def compress_pull_table_g_program(mesh, g_grid: S2ZetaGrid, alias_free: bool, *, with_slope: bool = False):
    """Compress sharded ``table_g (n_2z_pad, 2, 5, 16)`` in G-space (0 3D FFTs) -> sharded ``(n_2z_pad, n_ch)``.

    Channel counts:
    - ``with_slope=False``: ``42`` (``alias_free=True``) or ``65`` (general) value channels.
    - ``with_slope=True``: ``54`` (``42 + 12``, ``alias_free=True``) or ``80`` (``65 + 15``, general) channels.
    """
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)

    def local(table_g, g_tables):
        g_cart = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(cart_np)
        val_c = compress_pull_value_g_local(
            table_g[:, 0], g_cart, g_tables.partner_loc, g_tables.valid, alias_free=alias_free)
        if not with_slope:
            return val_c
        slp_c = compress_pull_slope_g_local(
            table_g[:, 1], g_cart, g_tables.partner_loc, g_tables.valid, alias_free=alias_free)
        return jnp.concatenate([val_c, slp_c], axis=1)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(P(("x", "y"), None, None, None), _G_TABLES_SPEC),
        out_specs=_G_SHARD, check_vma=False))


@lru_cache(maxsize=16)
def expand_table_g_value_to_rbox_program(mesh, g_grid: S2ZetaGrid, alias_free: bool, ch_chunk: int = 8):
    """Compress value slice (``e = 0``) of sharded ``table_g`` and expand ONLY ``42`` or ``65`` grids -> ``(n_ch, n_r)``."""
    plan_2z, n_r, c_blk = g_grid.sphere_plan_2z, g_grid.n_r, max(2, (int(ch_chunk) // 2) * 2)
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)

    def local(table_g, g_tables):
        g_cart = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(cart_np)
        val_c = compress_pull_value_g_local(
            table_g[:, 0], g_cart, g_tables.partner_loc, g_tables.valid, alias_free=alias_free)
        return _expand_flat_g_chunks_to_rbox(val_c, g_tables, plan_2z, n_r, c_blk)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(P(("x", "y"), None, None, None), _G_TABLES_SPEC),
        out_specs=P(), check_vma=False))


@lru_cache(maxsize=16)
def expand_table_g_compressed_to_rbox_program(mesh, g_grid: S2ZetaGrid, alias_free: bool, ch_chunk: int = 8):
    """Compress both ``(value, slope)`` of sharded ``table_g`` and expand ``54`` or ``80`` grids -> ``(n_tot, n_r)``."""
    plan_2z, n_r, c_blk = g_grid.sphere_plan_2z, g_grid.n_r, max(2, (int(ch_chunk) // 2) * 2)
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)

    def local(table_g, g_tables):
        g_cart = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(cart_np)
        val_c = compress_pull_value_g_local(
            table_g[:, 0], g_cart, g_tables.partner_loc, g_tables.valid, alias_free=alias_free)
        slp_c = compress_pull_slope_g_local(
            table_g[:, 1], g_cart, g_tables.partner_loc, g_tables.valid, alias_free=alias_free)
        return _expand_flat_g_chunks_to_rbox(
            jnp.concatenate([val_c, slp_c], axis=1), g_tables, plan_2z, n_r, c_blk)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(P(("x", "y"), None, None, None), _G_TABLES_SPEC),
        out_specs=P(), check_vma=False))
