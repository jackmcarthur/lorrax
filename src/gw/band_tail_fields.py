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

from dataclasses import dataclass, replace
from functools import lru_cache, partial
import hashlib
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from .band_tail_moments import N_LEFT, N_ORB, SECOND_POWER, spread
from .wave_rows import (
    _over_panels,
    _panels,
    apply_face_to_wave_rows as _apply_face_to_wave_rows,
    compiled as _compiled,
    pair_real_rows as _pair_real,
    pair_rows as _pair,
    real_rows,
    unpair_rows as _unpair,
    wave_rows_product as _wave_rows_product,
)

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
#: Five moments: ``M_4`` joins all pairs ``k <= l`` of the 14 independent weights, 105 tables per orbital set.  They are
#: stored with three rows of zeros: two real ones share a transform, and 54 transforms come in groups of any size.
N_SECOND = len(_INDEP_SECOND)
_ROW4, _COL4 = np.triu_indices(N_SECOND)
FOURTH_TABLES, FOURTH_ROWS = len(_ROW4), 108
_PLACE4 = np.zeros((N_SECOND, N_SECOND), dtype=np.int64)
_PLACE4[_ROW4, _COL4] = _PLACE4[_COL4, _ROW4] = np.arange(FOURTH_TABLES)
#: Among the 14 weights: the 1, those that add up to the first weight of the first power, and the others of it.
_ONE4, _KINETIC4, _FIRST_OF4 = 4, (8, 11, 13), (4, 5, 6, 7)
#: The first-power weights without that of the constant field, which stands with the nonlocal potential.
_LOCAL_FIRST = (0, 2, 3, 4)
#: What :mod:`gw.band_tail_outside` adds: products and faces of the moments, rows only the slope of the pull reads.
_LOCAL_PRODUCTS, LOCAL_FACES, _LOCAL_ROWS = 6, 3, 5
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
_R_SUPER_TILE_MAX_BYTES = 4 << 30
#: Plane-block slab budget cap (monkeypatchable in tests to force ``n_blk > 1`` on small grids).
_PLANE_SLAB_BYTES = 256 << 20
_PLANE_SLAB_MAX_BYTES = 2 << 30
#: Atom-tile width inside :func:`half_pull_program` (Lever L1: eliminates ``+1.4x half`` einsum temp).
_HALF_PULL_ATOM_BLK = 4
#: Maximum per-GPU bytes of ``on_atoms`` in chunked atom projection (Lever L4-bt).
_ON_ATOMS_CAP_BYTES = 2 << 30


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


def second_weights(g_cart):
    """The 14 independent weights of the second power at q = 0 for wave vectors ``(3, n)``: ``(14, n)``."""
    q2, m = jnp.sum(g_cart * g_cart, axis=0) + 0j, -1j * g_cart
    return jnp.stack([q2 * q2, *(4.0 * q2 * m[a] for a in range(3)), jnp.ones_like(q2), *(2.0 * m[a] for a in range(3)),
                      *(4.0 * m[a] * m[b] * (1.0 if a == b else 2.0) for a, b in _PAIRS)])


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


@lru_cache(maxsize=4)
def field_program(mesh):
    """``F = v sum_mu zeta_mu (h^-1)^+_(mu nu)`` as rows ``(1, nu, n_G)`` like ``zeta``'s: complex, or real rows."""
    p = int(mesh.shape["x"])
    return _compiled(mesh, lambda zeta, h_inv, v: (_apply_face_to_wave_rows(jnp.conj(h_inv[0]), zeta[0], p) * v)[None],
                     (_BY_ROW, _FACE, P()), _BY_ROW)


@lru_cache(maxsize=8)
def field_part_program(mesh, paired: bool):
    """Accumulate one streamed zeta row part into ``f_acc`` in place (0 full ``rows`` buffer).

    ``part`` holds ``m`` local rows per rank starting at local index ``first`` (with leading
    ``skip`` rows masked to zero when ``read_rows`` overlaps its final strip).  When
    ``paired=True``, converts ``part`` to real even rows and updates ``odd`` in the same kernel.
    """
    from lxkit import ordered_psum_scatter
    from runtime.tiles import tile_units

    p = int(mesh.shape["x"])

    def _accum(f_acc, rows_part, h_inv, v, first):
        m, n_g = int(rows_part.shape[0]), int(rows_part.shape[1])
        h0 = jnp.conj(h_inv[0])
        n_nu_p, n_mu_p = int(h0.shape[0]), int(h0.shape[1])
        n_loc = n_mu_p // p
        mat = lax.dynamic_slice_in_dim(h0.reshape(n_nu_p, p, n_loc), first, m, axis=2).reshape(n_nu_p, p * m)
        dtype = jnp.result_type(mat, rows_part)
        real_mat_cplx_rows = (not jnp.iscomplexobj(mat)) and jnp.iscomplexobj(rows_part)
        width, n_panel = _panels(n_g, float(dtype.itemsize) * float(mat.shape[0] + mat.shape[1]))

        def multiply(out, j, c, _a=None):
            at = jnp.minimum(j * width, n_g - width)
            if real_mat_cplx_rows:
                prod = lax.complex(*jnp.split(mat @ jnp.concatenate([c.real, c.imag], axis=1), 2, axis=1))
            else:
                prod = mat @ c
            delta = ordered_psum_scatter(prod, "y", scatter_dimension=0, tiled=True)
            if n_panel * width > n_g:
                delta = jnp.where(jnp.arange(width) + at >= j * width, delta, 0)
            v_sl = lax.dynamic_slice_in_dim(v, at, width, axis=0)
            prev = lax.dynamic_slice_in_dim(out, at, width, axis=1)
            return lax.dynamic_update_slice_in_dim(out, prev + delta * v_sl[None, :], at, axis=1)

        return _over_panels(rows_part, p, width, n_panel, multiply, f_acc[0])[None]

    if not paired:
        def local_cplx(f_acc, part, h_inv, v, first, skip):
            m = int(part.shape[1])
            rows_part = jnp.where((jnp.arange(m, dtype=jnp.int32) >= skip)[:, None], part[0], 0)
            return _accum(f_acc, rows_part, h_inv, v, first)

        return _compiled(
            mesh, local_cplx, (_BY_ROW, _BY_ROW, _FACE, P(), P(), P()), _BY_ROW, donate_argnums=(0,),
        )

    def local_real(f_acc, odd, part, h_inv, v, partner, first, skip):
        m, n_g = int(part.shape[1]), int(part.shape[2])
        few = tile_units(64.0 * n_g, m, balanced=True)
        p0 = part[0]

        def one(carry, start):
            out, odd_c = carry
            x = lax.dynamic_slice_in_dim(p0, start, few, axis=0)
            new_mask = (start + jnp.arange(few, dtype=jnp.int32) >= skip)[:, None]
            x = jnp.where(new_mask, x, 0)
            mirror = jnp.conj(jnp.take(x, partner, axis=-1))
            size = jnp.sum(jnp.abs(x) ** 2, axis=-1)
            left = jnp.sum(jnp.abs(x - mirror) ** 2, axis=-1) / jnp.where(size > 0, size, 1.0)
            out = lax.dynamic_update_slice_in_dim(out, real_rows(0.5 * (x + mirror)), start, axis=0)
            return (out, jnp.maximum(odd_c, jnp.sqrt(jnp.max(left)))), None

        starts = lax.optimization_barrier(jnp.minimum(jnp.arange(0, m, few, dtype=jnp.int32), m - few))
        (rows_part, odd_new), _ = lax.scan(one, (jnp.zeros((m, n_g), dtype=jnp.float64), odd), starts, unroll=1)
        return _accum(f_acc, rows_part, h_inv, v, first), lax.pmax(odd_new, ("x", "y"))

    return _compiled(
        mesh, local_real, (_BY_ROW, P(), _BY_ROW, _FACE, P(), P(), P(), P()), (_BY_ROW, P()),
        donate_argnums=(0,),
    )


@lru_cache(maxsize=4)
def even_rows_program(mesh):
    """Rows of zeta to the :func:`real_rows` of their even part ``(zeta(G) + conj zeta(-G-2q)) / 2``.

    ``(rows, odd, part, partner, first) -> (rows, odd)``: every rank writes the ``m`` rows it has of ``part`` ``(1, m P, n_G)``
    into its own of ``rows (1, N, n_G)`` from ``first`` on.  ``odd`` is the largest relative norm of what was left out.
    A real matrix between fields, and a potential even in ``G + q``, act on the real rows as on the fields.
    """
    from runtime.tiles import tile_units

    def local(rows, odd, part, partner, first):
        m, n_g = part.shape[1:]
        few = tile_units(64.0 * n_g, m, balanced=True)              # the work space of a few rows at a time

        def one(carry, start):
            out, odd = carry
            x = lax.dynamic_slice_in_dim(part[0], start, few, axis=0)
            mirror = jnp.conj(jnp.take(x, partner, axis=-1))
            size = jnp.sum(jnp.abs(x) ** 2, axis=-1)
            left = jnp.sum(jnp.abs(x - mirror) ** 2, axis=-1) / jnp.where(size > 0, size, 1.0)
            out = lax.dynamic_update_slice_in_dim(out, real_rows(0.5 * (x + mirror)), first + start, axis=0)
            return (out, jnp.maximum(odd, jnp.sqrt(jnp.max(left)))), None

        starts = lax.optimization_barrier(jnp.minimum(jnp.arange(0, m, few, dtype=jnp.int32), m - few))
        (out, odd), _ = lax.scan(one, (rows[0], odd), starts, unroll=1)
        return out[None], lax.pmax(odd, ("x", "y"))
    return _compiled(mesh, local, (_BY_ROW, P(), _BY_ROW, P(), P()), (_BY_ROW, P()), donate_argnums=(0,))


# ===========================================================================
# Arch P-G: G-Space Sharded theta_G / acc_G + Route-G Plane-Block Streaming
#           + Sharded O(N_at / P) Atoms
# ===========================================================================

def _quantize_tile_budget_bytes(tile_budget_bytes: float | None) -> float | None:
    """Anchor ``tile_budget_bytes`` to ``min(run_budget, tile_budget_bytes)`` (power-of-2 bucketed)."""
    if tile_budget_bytes is None:
        return None
    tb = float(tile_budget_bytes)
    if not (np.isfinite(tb) and tb > 0.0):
        return None
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory as _lx_mem
    raw_b = _lx_mem.run().get("budget")
    base_b = float(raw_b) if (raw_b is not None and not isinstance(raw_b, bool) and float(raw_b) > 0.0) else float(device_budget_bytes())
    eff = min(base_b, tb)
    return float(_lx_mem.snap_pow2_bucket(eff, floor=float(256 << 20), ceil=float(1 << 40)))


def _r_super_cap_bytes(r_super_cap: int, *, budget_bytes: float | None = None) -> int:
    import runtime.tiles as _tiles
    tile_b, cap = int(_tiles.TILE_BYTES), int(r_super_cap)
    if cap >= (512 << 20):
        from .stage_inventory import BAND_TAIL_R_SUPER_FRAC
        cap = _tiles.static_cap_bytes(
            BAND_TAIL_R_SUPER_FRAC, floor=cap, ceil=int(_R_SUPER_TILE_MAX_BYTES),
            budget_bytes=budget_bytes,
        )
    return cap if tile_b >= (1 << 30) else min(tile_b, cap)


def _plane_slab_cap_bytes(override: int | None = None, *, budget_bytes: float | None = None) -> int:
    """Budget-scaled plane-block slab cap (honors monkeypatched ``_PLANE_SLAB_BYTES`` and ``budget_bytes``)."""
    import runtime.tiles as _tiles
    raw = int(_PLANE_SLAB_BYTES if override is None else override)
    tile_b = int(_tiles.TILE_BYTES)
    if raw < (256 << 20):
        return max(1, min(tile_b, raw))
    from .stage_inventory import BAND_TAIL_PLANE_SLAB_CEIL, BAND_TAIL_SLAB_FRAC
    ceil_b = int(BAND_TAIL_PLANE_SLAB_CEIL) if int(_PLANE_SLAB_MAX_BYTES) == (2 << 30) else int(_PLANE_SLAB_MAX_BYTES)
    scaled = _tiles.static_cap_bytes(
        float(BAND_TAIL_SLAB_FRAC), floor=raw, ceil=ceil_b, budget_bytes=budget_bytes,
    )
    return max(1, min(tile_b, int(scaled)) if tile_b < (1 << 30) else int(scaled))


def _kept_tables_cap_bytes(budget_bytes: float | None = None) -> int:
    """Kept-table cap in :func:`_moment_program_pg`, anchored to ``budget_bytes`` when set."""
    import runtime.tiles as _tiles
    from .stage_inventory import BAND_TAIL_KEPT_FRAC
    if budget_bytes is None:
        return int(_tiles.static_cap_bytes(BAND_TAIL_KEPT_FRAC, floor=1, ceil=1 << 40, snap=False))
    return int(_tiles.static_cap_bytes(
        BAND_TAIL_KEPT_FRAC, floor=1, ceil=1 << 40, snap=True, budget_bytes=budget_bytes,
    ))


def choose_plane_blocks(
    grid, n_sets: int, *, axis: int | None = None, cap_bytes: int | None = None,
    n_channels: int | None = None, budget_bytes: float | None = None,
) -> tuple[int, int, int]:
    """Return ``(axis, n_pg, n_blk)`` for Arch P-G plane-block streaming (``n_blk == 1`` when box fits)."""
    from common.wfn_transforms import _plane_geometry
    from runtime.tiles import tile_units
    grid_t = tuple(int(n) for n in grid)
    ax = int(np.argmax(grid_t)) if axis is None else int(axis)
    n_a, (n_b, n_c), _ = _plane_geometry(grid_t, ax)
    ch = 66 * max(1, int(n_sets)) if n_channels is None else max(1, int(n_channels))
    plane, cap = 8.0 * float(ch) * float(n_b * n_c), _plane_slab_cap_bytes(cap_bytes, budget_bytes=budget_bytes)
    n_pg = tile_units(plane, n_a, cap_bytes=cap, balanced=True)
    if n_pg < n_a:                                                  # fewer planes and two fields at a time are as fast
        n_pg = tile_units(plane, n_a, cap_bytes=cap // 2, balanced=True)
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
         data_fields=("theta", "constant", "kernel", "g_tables", "fourth"),
         meta_fields=("g_grid", "alias_free"))
@dataclass(frozen=True)
class OrbitalSetG:
    """Arch P-G sharded orbital set: ``O(N_{2z}/P)`` G-space ``theta`` and ``O(N_at/P)`` ``kernel``."""

    theta: jax.Array                    # (n_2z_pad, 42 or 65) float64, P(("x", "y"), None)
    constant: jax.Array                 # (n_2z_pad, 1) float64, P(("x", "y"), None) [co[0]]
    kernel: jax.Array | None            # (n_at_pad, 3 or 4, r, r) float64, P(("x", "y"), None, None, None)
    g_tables: S2ZetaDeviceTables
    g_grid: S2ZetaGrid
    alias_free: bool = False
    fourth: jax.Array | None = None     # (n_2z_pad, FOURTH_ROWS) float64: the tables of M_4 (five moments)

    def to_rbox_66(self, mesh) -> jax.Array:
        """Reconstruct dense ``(66, n_r)`` real-space channels (diagnostics / unit tests)."""
        return expand_orbital_set_g_to_rbox_program(
            mesh, self.g_grid, self.alias_free)(self.theta, self.constant, self.g_tables)


@partial(jax.tree_util.register_dataclass,
         data_fields=("index", "basis", "counts"), meta_fields=("n_atoms", "n_s", "rank", "grid"))
@dataclass(frozen=True)
class ShardedAtoms:
    """Sharded ``O(N_at / P)`` atoms across ``('x', 'y')`` (zero replicated ``basis``)."""

    index: jax.Array                    # (n_at_pad, n_s) int32, P(("x", "y"), None)
    basis: jax.Array                    # (n_at_pad, n_s, r) float64, P(("x", "y"), None, None)
    counts: jax.Array                   # (n_at_pad,) int32, P(("x", "y"),)
    n_atoms: int
    n_s: int
    rank: int
    grid: tuple[int, int, int]


@partial(jax.tree_util.register_dataclass,
         data_fields=("table", "kernel", "g_tables"),
         meta_fields=("g_grid", "n_atoms", "rank", "five", "local"))
@dataclass(frozen=True)
class PulledG:
    """Arch P-G sharded pull accumulator: ``table (n_2z_pad, pull_rows)`` and ``kernel (n_at_pad, 3 or 4, r, r)``.

    ``five``: with ``M_4``; ``local``: with a part that is read with the local Hamiltonian (:func:`pull_program`).
    """

    table: jax.Array                    # (n_2z_pad, pull_rows) float64, P(("x", "y"), None)
    kernel: jax.Array | None            # (n_at_pad, 3 or 4, r, r) float64, P(("x", "y"), None, None, None)
    g_tables: S2ZetaDeviceTables
    g_grid: S2ZetaGrid
    n_atoms: int = 0
    rank: int = 0
    five: bool = False
    local: bool = False


def _pad_leading_to_mesh(arr: np.ndarray, p_sz: int, pad_val=0) -> np.ndarray:
    n = int(arr.shape[0])
    n_pad = max(p_sz, -(-n // p_sz) * p_sz)
    if n_pad == n:
        return np.ascontiguousarray(arr)
    out = np.full((n_pad, *arr.shape[1:]), pad_val, dtype=arr.dtype)
    out[:n] = arr
    return out


def build_sharded_atoms(index_all, basis_own_or_all, counts_all, mesh, *, grid: tuple[int, int, int], n_atoms: int,
                        basis_is_sharded: bool = False) -> ShardedAtoms:
    """Construct :class:`ShardedAtoms` sharded ``O(N_at / P)`` across ``mesh``."""
    from common.collectives import device_put_process_local
    p_sz, n_at = int(mesh.size), int(n_atoms)
    idx_np = np.asarray(index_all, dtype=np.int32)[:n_at]
    cnt_np = np.asarray(counts_all, dtype=np.int32)[:n_at]
    idx_dev = device_put_process_local(_pad_leading_to_mesh(idx_np, p_sz, pad_val=0), NamedSharding(mesh, _AT_SHARD_2D))
    cnt_dev = device_put_process_local(_pad_leading_to_mesh(cnt_np, p_sz, pad_val=0), NamedSharding(mesh, _G_SHARD_1D))
    basis_dev = basis_own_or_all
    if not basis_is_sharded:
        basis_dev = device_put_process_local(
            _pad_leading_to_mesh(np.asarray(basis_own_or_all, dtype=np.float64)[:n_at], p_sz, pad_val=0.0),
            NamedSharding(mesh, _AT_SHARD_3D))
    return ShardedAtoms(idx_dev, basis_dev, cnt_dev, n_at, int(idx_np.shape[1]), int(basis_dev.shape[2]),
                        tuple(int(v) for v in grid))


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
    fourth=None,
):
    """Shared Arch P-G body: optional own-atom scatter -> ``constant_field_rows_g_local`` -> compress.

    ``fourth`` ``(n_2z_loc, set, 105)``: the tables of ``M_4``, returned without what they give for a constant field.
    """
    atom_c_g_all = None
    if has_atoms:
        idx_own, bas_own, cnt_own = atoms_t
        if cell_all is None:
            cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        n_r = g_grid.n_r
        n_k = int(kernels_own.shape[2])
        sp_own = jnp.einsum("asr,aekrq,aq->ekas", bas_own, kernels_own, jnp.sum(bas_own, axis=1))
        sp_flat = (n_r * sp_own).reshape(n_sets * n_k, int(idx_own.shape[0]), int(idx_own.shape[1]))
        s_arange = jnp.arange(int(idx_own.shape[1]), dtype=jnp.int32)

        def _add_atom(buf, a_i):
            idx_a = jnp.where(s_arange < cnt_own[a_i], idx_own[a_i], jnp.int32(n_r))
            return buf.at[:, idx_a].add(sp_flat[:, a_i, :], mode="drop"), None

        atom_r, _ = lax.scan(
            _add_atom, jnp.zeros((n_sets * n_k, n_r), dtype=jnp.float64),
            lax.optimization_barrier(jnp.arange(int(idx_own.shape[0]), dtype=jnp.int32)))
        atom_c_g_all = _rbox_real_to_g_psum_scatter(
            atom_r, cell_all, g_tables.partner_loc, g_grid.sphere_plan_2z, g_grid.grid
        ).reshape(g_grid.n_2z_loc, n_sets, n_k)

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
            None if atom_c_g_all is None else atom_c_g_all[:, s_i, :3],
            g_cart, g_tables.partner_loc, g_tables.valid, long_waves)
        tc, c0 = compress_theta_g_local(th_s, co_g, alias_free=alias_free)
        thetas_out.append(tc)
        co0s_out.append(c0)
    fourths_out = []
    for s_i in range(n_sets if fourth is not None else 0):
        rows = fourth[:, s_i, _PLACE4[:, _ONE4]]
        if atom_c_g_all is not None:
            rows = rows.at[:, _ONE4].add(atom_c_g_all[:, s_i, 3])
        taper = _low_pass_taper(jnp.sqrt(jnp.sum(g_cart * g_cart, axis=1)), long_waves)
        c = taper * jnp.sum(jnp.conj(second_weights(g_cart.T)).T * _from_real_rows_axis0(rows, g_tables.partner_loc), axis=1)
        c = _hermitian_real_rows(c[:, None], g_tables.partner_loc, g_tables.valid)[:, 0]
        t4 = jnp.where(g_tables.valid[:, None], fourth[:, s_i].at[:, _PLACE4[_ONE4, _ONE4]].add(-c), 0.0)
        fourths_out.append(jnp.pad(t4, ((0, 0), (0, FOURTH_ROWS - FOURTH_TABLES))))
    return tuple(thetas_out), tuple(co0s_out), tuple(fourths_out)


@lru_cache(maxsize=16)
def _compress_theta_to_sets_g_program(
    mesh, g_grid: S2ZetaGrid, n_sets: int, has_atoms: bool, alias_free: bool,
    theta_is_g: bool, theta_compressed: bool = False, five: bool = False,
):
    """Build compressed :class:`OrbitalSetG`s from R-space or already-sharded G-space ``theta``."""
    plan_2z, grid_t, n_r, p_y = g_grid.sphere_plan_2z, g_grid.grid, g_grid.n_r, int(mesh.shape["y"])

    def local(theta_in, kernels_own, atoms_t, g_tables, long_waves, fourth):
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
            g_grid=g_grid, n_sets=n_sets, has_atoms=has_atoms, alias_free=alias_free, cell_all=cell_all,
            fourth=fourth)

    th_spec = (
        (P(("x", "y"), None, None) if theta_compressed else P(("x", "y"), None, None, None))
        if theta_is_g else P()
    )
    k_spec = P(("x", "y"), None, None, None, None) if has_atoms else P()
    at_spec = (_AT_SHARD_2D, _AT_SHARD_3D, _G_SHARD_1D) if has_atoms else P()
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(th_spec, k_spec, at_spec, _G_TABLES_SPEC, P(), P(("x", "y"), None, None) if five else P()),
        out_specs=((_G_SHARD,) * n_sets, (_G_SHARD,) * n_sets, (_G_SHARD,) * (n_sets if five else 0)),
        check_vma=False))


def build_orbital_sets_g(
    theta_r_or_g, kernels_own_or_all, atoms: ShardedAtoms | None,
    g_grid: S2ZetaGrid, g_tables: S2ZetaDeviceTables, *,
    mesh, long_waves: float, alias_free: bool = False,
    theta_is_g: bool = False, kernels_sharded: bool = False, fourth=None,
) -> list[OrbitalSetG]:
    """Build Arch P-G :class:`OrbitalSetG` list with sharded ``theta_G`` and ``kernel``.

    ``fourth`` ``(n_2z_pad, set, 105)``: the tables of ``M_4`` (:func:`gw.band_tail_fifth.orbital_tables`).
    """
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
                _pad_leading_to_mesh(k_a, int(mesh.size), pad_val=0.0),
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
        mesh, g_grid, n_sets, has_atoms, bool(alias_free), bool(theta_is_g), theta_compressed,
        five=fourth is not None)
    thetas_g, co0s_g, fourths_g = prog(theta_in, k_sh, atoms_t, g_tables, lw_rep, fourth)
    return [OrbitalSetG(thetas_g[i], co0s_g[i], k_per_set[i], g_tables, g_grid, bool(alias_free),
                        fourths_g[i] if fourths_g else None) for i in range(n_sets)]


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


def _table_products(theta, e2_14):
    """The tables ``theta (p, 66 n_sets, *pts)`` times the derivatives ``e2_14 (p, b, 14, *pts)`` of ``b`` fields.

    A list of 12 products ``(p, b, *pts)`` per set: ``t0 (1)``, ``t1 (1)``, ``t2 (5)``, ``t3 (5)``.  Memory limits their
    speed.  Stacked behind the planes ``p`` all channels of a plane are in the cache at once: 6 times faster than channel
    by channel over all planes.
    """
    t, e = lambda i: theta[:, None, i], lambda j: e2_14[:, :, j]
    e1_0, out = -0.25 * (e(8) + e(11) + e(13)), []
    for o in range(0, int(theta.shape[1]), 66):
        out += [t(o) * e(4),
                t(o) * e1_0 + (t(o + 1) - t(o + 65)) * e(4) + t(o + 2) * e(5) + t(o + 3) * e(6) + t(o + 4) * e(7)]
        out += [t(o + k[0]) * e1_0 + sum(t(o + k[1 + j]) * e(4 + j) for j in range(4)) for k in _SYM5_IDX]
        out += [t(o + k[0]) * e(0) + sum(t(o + k[2 + j]) * e(1 + j) for j in range(3))
                + sum(t(o + 15 + 4 * i + j) * e(4 + j) for j in range(4))
                + sum(t(o + 35 + 6 * i + j) * e(8 + j) for j in range(6)) for i, k in enumerate(_SYM5_IDX)]
    return out


def _local_products(theta, e2_14):
    """What a purely local Hamiltonian gives for ``M_1`` and ``M_2`` of the first set and ``M_1`` of the second.

    :func:`_table_products` without the orbital function that stands with the constant field: 1 + 4 + 1 products.
    """
    t, e = lambda i: theta[:, None, i], lambda j: e2_14[:, :, j]
    e1_0, out = -0.25 * (e(8) + e(11) + e(13)), []
    for o, rows in ((0, (0, *_LOCAL_FIRST)), (66, (0,))):
        out += [t(o + k[0]) * e1_0 + sum(t(o + k[2 + j]) * e(5 + j) for j in range(3)) for k in (_SYM5_IDX[i] for i in rows)]
    return out


def _fourth_products(tables, e2_14):
    """The 14 products ``sum_l Theta_kl d_l F`` of every set; ``tables (p, FOURTH_ROWS n_sets, *pts)``."""
    return [sum(tables[:, None, o + int(_PLACE4[k, l])] * e2_14[:, :, l] for l in range(N_SECOND))
            for o in range(0, int(tables.shape[1]), FOURTH_ROWS) for k in range(N_SECOND)]


@lru_cache(maxsize=4)
def pull_rows(five: bool = False, local: bool = False) -> int:
    """Rows of the accumulated table: 101, five of :func:`_pull_channels` for ``local``, 105 of ``M_4``."""
    return ACC_G_ROWS + (_LOCAL_ROWS if local else 0) + (FOURTH_TABLES if five else 0)


@lru_cache(maxsize=4)
def _pull_channels(five: bool, local: bool) -> tuple:
    """``(y of the channels with e1_0, x, y of the others, place)``: which two derivatives every channel joins.

    ``x`` has channels 0 to 13, ``y_0 .. y_3`` 14 to 25, then come the 14 of ``y_4`` (``five``) and the 1 + 5 of the
    second ``y_1, y_2`` (``local``).  These have what is read with the local part of the Hamiltonian only, in all
    channels but those of the weight 1; the five channels behind the 101 are the ones the slope takes from them.
    ``place``: where the accumulator's row stands among the channels.
    """
    first = (None, 4, 5, 6, 7)                                      # x with the first-power weights, None: e1_0
    more = 26 + (N_SECOND if five else 0)
    y1, y2 = (more, more + 1) if local else (15, 16)
    rows = [(4, 14)]
    rows += [(x, 15 if j == 1 else y1) for j, x in enumerate(first)]
    rows += [(x, (16 if 1 in (i, j) else y2) + i) for i in range(N_LEFT) for j, x in enumerate(first)]
    rows += [(j, 21 + i) for i in range(N_LEFT) for j in range(N_SECOND)]
    if local:
        rows += [(4, y1), *((x, y2 + 1) for j, x in enumerate(first) if j != 1)]
    summed = [k for k, r in enumerate(rows) if r[0] is None]
    plain = [k for k, r in enumerate(rows) if r[0] is not None]
    place = np.argsort(np.array(summed + plain))
    if five:
        place = np.concatenate([place, np.arange(len(rows), len(rows) + FOURTH_TABLES)])
    return (np.array([rows[k][1] for k in summed]), np.array([rows[k][0] for k in plain]),
            np.array([rows[k][1] for k in plain]), place)


def _pull_products(both, five: bool = False, local: bool = False):
    """The channels ``(p, pull_rows, *pts)`` of the pull of ``both (p, b, 26 or more, *pts)``: 14 derivatives of ``b`` fields ``x``, the rest of ``y``.

    In the order of :func:`_pull_channels`: some with a sum of derivatives, the others with two factors looked up in
    ``both``.  One loop over all of them, as slices and products of blocks, would be written out as copies.
    """
    def summed(u, v):
        return jnp.sum(u.real * v.real + u.imag * v.imag, axis=1)
    y_sum, x_at, y_at, _ = _pull_channels(five, local)
    e1_0 = -0.25 * (both[:, :, 8] + both[:, :, 11] + both[:, :, 13])
    out = [summed(jnp.take(both, y_sum, axis=2), e1_0[:, :, None]),
           summed(jnp.take(both, y_at, axis=2), jnp.take(both, x_at, axis=2))]
    if five:                                                        # d_k x with d_l y and d_l x with d_k y
        pair = [jnp.take(both, i, axis=2) for i in (_ROW4, 26 + _COL4, _COL4, 26 + _ROW4)]
        twice = jnp.asarray(_ROW4 != _COL4).reshape(1, 1, -1, *([1] * (both.ndim - 3))) * 1.0
        u, v, w, z = pair
        out.append(jnp.sum(u.real * v.real + u.imag * v.imag + twice * (w.real * z.real + w.imag * z.imag), axis=1))
    return jnp.concatenate(out, axis=1)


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


def _pg_plane_setup(mesh, plan, g_grid: S2ZetaGrid, n_pg: int, n_blk: int, *, for_moment: bool,
                    five: bool = False) -> _PGPlaneCtx:
    ax, n_a = g_grid.axis, g_grid.n_a
    fwd_perm, inv_perm = _axis_perm(ax)
    has_nyq_a = (n_a % 2 == 0) and bool(np.any(plan.supports[ax] == (n_a // 2)))
    if n_blk <= 1:
        return _PGPlaneCtx(fwd_perm, inv_perm, has_nyq_a, None, None, None, None, None, None, None, None)
    ifft_z, fft_z, ifft_2z, fft_2z = _make_2d_plans_for_axes(plan, g_grid, mesh)
    e_inv_z, e_fwd_z = _axial_dft_matrices(
        plan.supports[ax], plan.signed_supports[ax], n_a, n_blk, n_pg,
        max_inv_deg=4, max_fwd_deg=((4 if five else 2) if for_moment else 0))
    e_inv_2z, e_fwd_2z = _axial_dft_matrices(
        g_grid.za, np.zeros(g_grid.n_za, dtype=np.float64), n_a, n_blk, n_pg,
        max_inv_deg=0, max_fwd_deg=0)
    return _PGPlaneCtx(fwd_perm, inv_perm, has_nyq_a, ifft_z, fft_z, ifft_2z, fft_2z,
                       e_inv_z, e_fwd_z, e_inv_2z[0], e_fwd_2z[0])


def _choose_b_slab(n: int, many: int, n_channels: int, n_pts_slab: int, slab_cap_eff: int) -> int:
    """Complex fields at a time where the planes come in blocks; ``n_channels`` transforms of each."""
    from runtime.tiles import tile_units
    return tile_units(16.0 * n_channels * n_pts_slab, max(1, -(-n // many)), cap_bytes=5 * slab_cap_eff // 8, balanced=True)


def _derivatives(x_box, ei_p, coeffs, full_box, *, has_nyq_a: bool):
    """The boxes ``(n, a, b, c)`` times each of the polynomials ``d`` in G on the planes of ``ei_p``: ``(p, n, d, b, c)``."""
    if not has_nyq_a:
        s = int(coeffs.shape[1])
        return jnp.einsum("nspbc,dsbc->pndbc", jnp.einsum("nabc,sap->nspbc", x_box, ei_p[:s]), coeffs)
    return jnp.einsum("nabc,dabc,ap->pndbc", x_box, full_box, ei_p[0])


def _box_order(index, plan, perm):
    """The slots of ``waves.index`` in the compact box with its axes in the order ``perm``; pads stay outside."""
    k, size = plan.bbox_shape, int(plan.bbox_size)
    live = (index >= 0) & (index < size)
    at = jnp.where(live, index, jnp.int32(0))
    c = (at // (k[1] * k[2]), (at // k[2]) % k[1], at % k[2])
    turned = (c[perm[0]] * k[perm[1]] + c[perm[1]]) * k[perm[2]] + c[perm[2]]
    return jnp.where(live, turned, size + jnp.arange(index.shape[0], dtype=jnp.int32))


def _fields_of_rows(rows, first, blocks: int, b: int, waves: Waves, paired: bool):
    """``blocks`` blocks of rows from ``first`` on as fields ``(.., blocks, b, n_G)``, two real ones in each; zeros past the end."""
    many = 2 if paired else 1
    x = jnp.take(rows, first + jnp.arange(blocks * many * b), axis=-2, mode="fill", fill_value=0)
    x = x.reshape(*rows.shape[:-2], blocks, many * b, rows.shape[-1])
    if not paired:
        return x
    return _pair(x) if jnp.iscomplexobj(rows) else _pair_real(x, waves.partner)


def _channel_tile(n_channels: int, n_pts: int) -> int:
    """Channels of a table to transform at a time: a divisor of ``n_channels`` whose work space is about one tile."""
    import runtime.tiles as _tiles
    most = _tiles.tile_units(16.0 * 4 * n_pts, n_channels)
    return max(d for d in range(1, most + 1) if n_channels % d == 0)


def _row_tiles_of(f, b_use: int, count: int, r_cap: int, paired: bool) -> tuple:
    """``(blocks of b_use fields in a tile, tiles)``: right factors of a tile take at most ``r_cap`` bytes."""
    from runtime.tiles import tile_units
    n, n_g = f.shape
    n_fblk = -(-n // ((2 if paired else 1) * b_use))
    blocks = tile_units(16.0 * b_use * count * n_g, n_fblk, cap_bytes=r_cap, balanced=True)
    return blocks, -(-n_fblk // blocks)


def _moment_tiles(f, waves: Waves, p: int, b_use: int, count: int, r_cap: int, paired: bool, right):
    """``(count, p n, p n)``: the right factors of one tile of rows at a time, times the rows ``f`` of all ranks.

    ``right`` turns the fields ``(blocks, b, n_G)`` of a tile into their right factors ``(rows, count, n_G)``.
    """
    n, n_g = f.shape
    dtype = jnp.float64 if paired else jnp.complex128
    blocks, n_tile = _row_tiles_of(f, b_use, count, r_cap, paired)
    r_tile = blocks * (2 if paired else 1) * b_use
    keep = min(r_tile, n)
    left = real_rows(f) if (paired and jnp.iscomplexobj(f)) else f

    def tile(m, i):
        first = jnp.clip(i * r_tile, 0, n - keep)                   # the last tile starts early and does some rows twice
        r = right(_fields_of_rows(f, first, blocks, b_use, waves, paired))
        part = _wave_rows_product(r.reshape(r_tile * count, n_g), left, p).reshape(p, r_tile, count, p * n)
        return lax.dynamic_update_slice_in_dim(m, jnp.transpose(part[:, :keep], (2, 0, 1, 3)), first, axis=2), None

    m = jnp.zeros((count, p, n, p * n), dtype)
    if n_tile == 1:
        m, _ = tile(m, 0)
    else:
        m, _ = lax.scan(tile, m, lax.optimization_barrier(jnp.arange(n_tile, dtype=jnp.int32)))
    return m.reshape(count, p * n, p * n)


# ---------------------------------------------------------------------------
# Arch P-G distributed moment, pull, and finish-and-fold programs
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _moment_program_pg(
    mesh, plan, g_grid: S2ZetaGrid, block: int, paired: bool, n_sets: int,
    alias_free: bool, n_pg: int, n_blk: int, r_cap: int, slab_cap_eff: int,
    kept_cap: int, five: bool = False, with_local: bool = False,
):
    """Arch P-G ``moment_program`` on sharded ``OrbitalSetG``."""
    p, count = int(mesh.shape["x"]), (5 if five else 4) * n_sets + (LOCAL_FACES if with_local else 0)
    # Products: 12 of every set, those of the local Hamiltonian, 14 of every set for M_4.  Pairs of tables: 33 and 54.
    at_four = 12 * n_sets + (_LOCAL_PRODUCTS if with_local else 0)
    n_prod, n_pair = at_four + (N_SECOND * n_sets if five else 0), n_sets * (33 + (FOURTH_ROWS // 2 if five else 0))
    ax, n_b, n_c, n_r = g_grid.axis, g_grid.n_b, g_grid.n_c, g_grid.n_r
    ps, plan_2z = n_b * n_c, g_grid.sphere_plan_2z
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)
    ctx = _pg_plane_setup(mesh, plan, g_grid, n_pg, n_blk, for_moment=True, five=five)

    def products(theta, e2_14):
        """All products ``(p, b, *pts)`` of the tables ``(p, 2 n_pair, *pts)`` with the derivatives of ``b`` fields."""
        low = theta[:, :66 * n_sets]
        return (_table_products(low, e2_14) + (_local_products(low, e2_14) if with_local else [])
                + (_fourth_products(theta[:, 66 * n_sets:], e2_14) if five else []))

    def local(field, waves, sets_t, g_tables):
        f = field[0]
        n_g = int(f.shape[1])
        g_cart_loc = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(cart_np)
        z_loc = jnp.concatenate([
            _real_rows_to_paired_complex(
                expand_theta_g_local(s_th, s_co, g_cart_loc, g_tables.partner_loc,
                                     g_tables.valid, alias_free=alias_free),
                g_tables.partner_loc)
            for s_th, s_co, _ in sets_t
        ] + ([_real_rows_to_paired_complex(four, g_tables.partner_loc) for _, _, four in sets_t] if five else []),
            axis=1)

        def finished(r):                                            # (count, b, n_G) to (rows, count, n_G)
            return jnp.moveaxis(_unpair(r, waves.partner) if paired else jnp.conj(r), 1, 0)

        def moments(g, w):                                          # the products in waves to the moments of all sets
            out, w4 = [], jnp.conj(waves.second[_INDEP_SECOND]) if five else None
            for i in range(n_sets):
                m = g[12 * i: 12 * (i + 1)]
                out += [m[0], m[1], sum(w[j] * m[2 + j] for j in range(N_LEFT)), sum(w[j] * m[7 + j] for j in range(N_LEFT))]
                if five:
                    out.append(sum(w4[k] * g[at_four + N_SECOND * i + k] for k in range(N_SECOND)))
            if with_local:
                m = g[12 * n_sets: at_four]
                out += [m[0], sum(w[j] * m[1 + i] for i, j in enumerate(_LOCAL_FIRST)), m[5]]
            return jnp.stack(out)

        if n_blk == 1:
            cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
            theta_r = _g_paired_to_rbox(z_loc, cell_all, plan_2z, n_r).reshape(1, 2 * n_pair, n_r)
            sec14_box, left_w = _scatter_second_14(waves, plan), _left_weights(waves)

            def right(v):
                x_box = plan.scatter_to_compact(v, waves.index, compact_index=True)
                e2_14 = plan.compact_to_rbox(x_box[:, None] * sec14_box[None], norm="forward")
                # A transform wants the points last: made with the channels there, for the cache, and turned.
                y = lax.optimization_barrier(jnp.stack(products(theta_r, e2_14.reshape(1, -1, 14, n_r)), axis=-1))
                g = _to_waves(jnp.moveaxis(y[0], -1, 0).reshape(n_prod, -1, n_r), waves, plan)
                return finished(moments(g, left_w))

            return _moment_tiles(f, waves, p, block, count, r_cap, paired, lambda x: lax.map(right, x))

        # ---- n_blk > 1: ISDF route_g plane-block streaming ----
        n_pts_slab = n_pg * ps
        b_slab = _choose_b_slab(int(f.shape[0]), 2 if paired else 1, 14 + n_prod, n_pts_slab, slab_cap_eff)
        cyl_theta_loc = jnp.take(
            z_loc, g_tables.inv_cyl_loc, axis=0, mode="fill", fill_value=0.0,
        ).reshape(g_grid.n_col_loc, g_grid.n_za, n_pair)
        e_inv_2z, e_inv_z, e_fwd_z = jnp.asarray(ctx.e_inv_2z), jnp.asarray(ctx.e_inv_z), jnp.asarray(ctx.e_fwd_z)
        bc_to_col = jnp.asarray(g_grid.bc_compact_to_col)
        p_sec, _, p_left = _waves_axial_poly_coeffs(waves, plan, cart_np, ax)
        sec14_box_full = (None if not ctx.has_nyq_a else jnp.transpose(
            _scatter_second_14(waves, plan),
            (0, 1 + ctx.fwd_perm[0], 1 + ctx.fwd_perm[1], 1 + ctx.fwd_perm[2])))
        left_w_full = None if not ctx.has_nyq_a else _left_weights(waves)
        p_sched = lax.optimization_barrier(jnp.arange(n_blk, dtype=jnp.int32))

        turned = _box_order(waves.index, plan, ctx.fwd_perm)        # planes first: no box is turned
        k_abc = tuple(plan.bbox_shape[a] for a in ctx.fwd_perm)
        few = _channel_tile(n_pair, n_pts_slab)

        def to_waves(g_abc):
            return plan.gather_from_compact(
                g_abc.reshape(*g_abc.shape[:-3], *plan.bbox_shape), turned, compact_index=True)

        def table(p_i):
            """The tables on block ``p_i`` of planes, ``(p, 2 n_pair, b, c)``."""
            e2z_p = lax.dynamic_slice_in_dim(e_inv_2z, p_i * n_pg, n_pg, axis=1)

            def channels(theta, first):
                t_col = lax.all_gather(
                    jnp.einsum("cam,ap->cmp", lax.dynamic_slice_in_dim(cyl_theta_loc, first, few, axis=2), e2z_p),
                    ("x", "y"), axis=0, tiled=True)
                t_bc = jnp.transpose(jnp.take(t_col, bc_to_col, axis=0, mode="fill", fill_value=0.0).reshape(
                    g_grid.kb, g_grid.kc, few, n_pg), (3, 2, 0, 1))
                t = ctx.ifft_2z(t_bc)
                two = jnp.stack([t.real, t.imag], axis=2).reshape(n_pg, 2 * few, n_b, n_c)
                return lax.dynamic_update_slice_in_dim(theta, two, 2 * first, axis=1), None
            first = lax.optimization_barrier(jnp.arange(0, n_pair, few, dtype=jnp.int32))
            return lax.scan(channels, jnp.zeros((n_pg, 2 * n_pair, n_b, n_c), dtype=jnp.float64), first)[0]

        # Every tile of rows needs the tables of all planes: kept where they are small beside the tile budget.
        whole = 8.0 * 2 * n_pair * n_blk * n_pts_slab
        keep = (_row_tiles_of(f, b_slab, count, r_cap, paired)[1] > 1 and whole <= float(kept_cap))
        tables = lax.map(table, p_sched) if keep else None

        def right_slab(x):
            def plane(r_acc, p_i):
                theta_p = lax.dynamic_index_in_dim(tables, p_i, keepdims=False) if keep else table(p_i)
                ei_p = lax.dynamic_slice_in_dim(e_inv_z, p_i * n_pg, n_pg, axis=2)
                ef_p = lax.dynamic_slice_in_dim(e_fwd_z, p_i * n_pg, n_pg, axis=1)

                def one(args):
                    r_ib, x_ib = args
                    x_box = plan.scatter_to_compact(x_ib, turned, compact_index=True).reshape(b_slab, *k_abc)
                    e2_14 = ctx.ifft_z(_derivatives(x_box, ei_p, p_sec, sec14_box_full, has_nyq_a=ctx.has_nyq_a))
                    y_all = ctx.fft_z(jnp.stack(products(theta_p, e2_14), axis=2))         # (p, b, n_prod, kb, kc)
                    if ctx.has_nyq_a:
                        return r_ib + finished(moments(to_waves(jnp.einsum("pnkbc,pa->knabc", y_all, ef_p[0])), left_w_full))
                    y = y_all[:, :, :12 * n_sets].reshape(n_pg, b_slab, n_sets, 12, *y_all.shape[-2:])
                    g01 = jnp.einsum("pnikbc,pa->iknabc", y[:, :, :, :2], ef_p[0])
                    y23 = y[:, :, :, 2:].reshape(n_pg, b_slab, n_sets, 2, N_LEFT, *y_all.shape[-2:])
                    g23 = jnp.einsum("mpnikbc,mpa->iknabc", jnp.einsum("pnikjbc,mjbc->mpnikbc", y23, p_left), ef_p[:3])
                    parts = [g01, g23]
                    if five:
                        y4 = y_all[:, :, at_four:].reshape(n_pg, b_slab, n_sets, N_SECOND, *y_all.shape[-2:])
                        parts.append(jnp.einsum("mpnibc,mpa->inabc", jnp.einsum(
                            "pnikbc,kmbc->mpnibc", y4, jnp.conj(p_sec)), ef_p)[:, None])
                    g = jnp.concatenate(parts, axis=1)
                    g = g.reshape(-1, *g.shape[2:])                                        # set by set
                    if with_local:
                        h = y_all[:, :, 12 * n_sets: at_four]
                        one_l, two_l, three_l = (
                            jnp.einsum("pnbc,pa->nabc", h[:, :, 0], ef_p[0]),
                            jnp.einsum(
                                "mpnbc,mpa->nabc",
                                jnp.einsum("pnjbc,mjbc->mpnbc", h[:, :, 1:5], p_left[:, np.array(_LOCAL_FIRST)]),
                                ef_p[:3]),
                            jnp.einsum("pnbc,pa->nabc", h[:, :, 5], ef_p[0]),
                        )
                        g = jnp.concatenate([g, jnp.stack([one_l, two_l, three_l])], axis=0)
                    return r_ib + finished(to_waves(g).reshape(count, b_slab, n_g))

                return lax.map(one, (r_acc, x)), None

            r = jnp.zeros((int(x.shape[0]), (2 if paired else 1) * b_slab, count, n_g),
                          dtype=jnp.float64 if paired else jnp.complex128)
            return lax.scan(plane, r, p_sched)[0]

        return _moment_tiles(f, waves, p, b_slab, count, r_cap, paired, right_slab)

    rep = P()
    set_spec = (_G_SHARD, _G_SHARD, _G_SHARD if five else rep)
    return _compiled(mesh, local, (_BY_ROW, rep, (set_spec,) * n_sets, _G_TABLES_SPEC), _FACE)


@lru_cache(maxsize=16)
def moment_program(mesh, plan, block: int, paired: bool, n_sets: int, with_local: bool = False, *,
                   tile_budget_bytes: float | None = None):
    """``M_kappa^dagger`` of every Arch P-G :class:`OrbitalSetG` as faces ``(set kappa, nu, mu)``, from the tables alone.

    Four of every set, or five if the sets have the tables of ``M_4``.  The atoms come on top
    (:func:`atom_moments_program`).  ``with_local`` (two sets): :data:`LOCAL_FACES` more behind them, ``M_1`` and
    ``M_2`` of the first set and ``M_1`` of the second for a purely local Hamiltonian.
    """
    if with_local and n_sets != 2:
        raise ValueError("moment_program: with_local needs the occupied and the external set")
    r_super_raw, slab_raw = int(_R_SUPER_TILE_BYTES), int(_PLANE_SLAB_BYTES)
    eff_tb = _quantize_tile_budget_bytes(tile_budget_bytes)
    r_cap = _r_super_cap_bytes(r_super_raw, budget_bytes=eff_tb)
    slab_cap_eff = _plane_slab_cap_bytes(slab_raw, budget_bytes=eff_tb)
    kept_cap = _kept_tables_cap_bytes(budget_bytes=eff_tb)

    def _dispatch(field, waves, sets):
        if not sets or not isinstance(sets[0], OrbitalSetG):
            raise TypeError("moment_program requires Arch P-G OrbitalSetG sets")
        g_grid, five = sets[0].g_grid, sets[0].fourth is not None
        more = dict(n_channels=n_sets * (66 + FOURTH_ROWS)) if five else {}
        _, n_pg, n_blk = choose_plane_blocks(
            g_grid.grid, n_sets, axis=g_grid.axis, cap_bytes=slab_raw, budget_bytes=eff_tb, **more)
        fn = _moment_program_pg(
            mesh, plan, g_grid, int(block), bool(paired), int(n_sets), bool(sets[0].alias_free), int(n_pg), int(n_blk),
            int(r_cap), int(slab_cap_eff), int(kept_cap), five, bool(with_local))
        return fn(field, waves, tuple((s.theta, s.constant, s.fourth) for s in sets), sets[0].g_tables)

    return _dispatch


# ---------------------------------------------------------------------------
# The atoms: every field in the basis of every sphere
# ---------------------------------------------------------------------------

def on_atoms_chunk_size(n_mu: int, n_own: int, rank: int, paired: bool, *, cap_bytes: int | None = None) -> int:
    """Atom-chunk width bounding ``on_atoms (N_mu, chunk, r)`` to ``<= cap_bytes`` (default 2 GiB/GPU)."""
    from runtime.tiles import tile_units
    cap = int(_ON_ATOMS_CAP_BYTES if cap_bytes is None else cap_bytes)
    elem = 8.0 if paired else 16.0
    return tile_units(elem * float(max(1, n_mu)) * float(max(1, rank)), max(1, int(n_own)),
                      cap_bytes=max(1, cap), balanced=True)


def _atom_projection_body(plan, block: int, paired: bool, p_sz: int, field, waves, at_index, at_basis,
                          first, count: int, skip=None):
    from lxkit import all_to_all
    rows = (2 if paired else 1) * int(block)
    n = int(field.shape[1])
    n_steps = -(-n // rows)
    idx_sl = lax.dynamic_slice_in_dim(at_index, first, count, axis=0)
    bas_sl = lax.dynamic_slice_in_dim(at_basis, first, count, axis=0)
    if skip is not None:
        bas_sl = jnp.where((jnp.arange(count, dtype=jnp.int32) >= skip)[:, None, None], bas_sl, 0.0)
    weight = jnp.any(bas_sl != 0.0, axis=2)
    if waves.phase is not None:
        at = lax.axis_index(("x", "y")) * int(at_index.shape[0]) + first + jnp.arange(count, dtype=jnp.int32)
        weight = weight * jnp.take(waves.phase, at, axis=0, mode="fill", fill_value=0.0)
    index, weight = (lax.all_gather(a, ("x", "y"), axis=0, tiled=True) for a in (idx_sl, weight))

    def step(_, i):
        x = _fields_of_rows(field[0], i * rows, 1, int(block), waves, paired)[0]
        on = plan.to_rbox(x, waves.index, norm="forward", compact_index=True).reshape(int(block), -1)[:, index] * weight
        on = jnp.stack([on.real, on.imag], axis=1).reshape(rows, *index.shape) if paired else on
        on = jnp.moveaxis(on, 1, 0)                             # (atom, nu, s)
        if p_sz > 1:
            on = all_to_all(on, ("x", "y"), split_axis=0, concat_axis=1, tiled=True)
        return None, jnp.moveaxis(jnp.matmul(on, bas_sl.astype(on.dtype)), 0, 1)

    _, c = lax.scan(step, None, lax.optimization_barrier(jnp.arange(n_steps, dtype=jnp.int32)), unroll=1)
    c = jnp.moveaxis(c.reshape(n_steps, p_sz, rows, *c.shape[2:]), 1, 0)        # (rank, step, nu, atom, r)
    return c.reshape(p_sz, n_steps * rows, *c.shape[3:])[:, :n].reshape(p_sz * n, *c.shape[3:])


@lru_cache(maxsize=16)
def atom_projection_program(mesh, plan, block: int, paired: bool):
    """``c (nu, own atom, r) = sum_s F_nu(s) basis(s, r)`` of all fields on this rank's atoms; complex unless ``paired``.

    Every rank transforms its own fields, ``block`` functions at a time, and sends the values on the spheres to the
    owners of the atoms.  All that the atoms add to a moment or to a pull is a product of these matrices.
    """
    p_sz = int(mesh.size)

    def local(field, waves, at_index, at_basis):
        return _atom_projection_body(
            plan, block, paired, p_sz, field, waves, at_index, at_basis,
            jnp.int32(0), int(at_index.shape[0]), skip=None,
        )

    return _compiled(mesh, local, (_BY_ROW, P(), _AT_SHARD_2D, _AT_SHARD_3D), P(None, ("x", "y"), None))


@lru_cache(maxsize=16)
def atom_projection_chunk_program(mesh, plan, block: int, paired: bool, count: int):
    """Chunked :func:`atom_projection_program` for ``count`` local atoms ``[first : first + count)`` (zeroing ``< skip``)."""
    p_sz, cnt = int(mesh.size), int(count)

    def local(field, waves, at_index, at_basis, first, skip):
        return _atom_projection_body(
            plan, block, paired, p_sz, field, waves, at_index, at_basis, first, cnt, skip=skip,
        )

    return _compiled(
        mesh, local, (_BY_ROW, P(), _AT_SHARD_2D, _AT_SHARD_3D, P(), P()), P(None, ("x", "y"), None),
    )


def _row_tiles(n_face: int, p: int, bytes_per_row: float) -> tuple:
    """``(width, (starts, new))``: the rows of a face that every rank takes at a time.

    The last tile starts early; ``new`` ``(tile, width)`` is 0 for its repeats, else 1.
    """
    from runtime.tiles import static_cap_bytes, tile_units
    width = tile_units(p * bytes_per_row, n_face, cap_bytes=static_cap_bytes(0.03), balanced=True)
    wanted = np.arange(0, n_face, width)
    starts = np.minimum(wanted, n_face - width)
    new = (starts[:, None] + np.arange(width) >= wanted[:, None]) * 1.0
    return width, lax.optimization_barrier((jnp.asarray(starts), jnp.asarray(new)))


def _atom_moments_body(m, c, kernels, p: int, n_sets: int):
    from lxkit import ordered_psum_scatter
    n_face, n_all, n_k = int(m.shape[1]), int(c.shape[0]), int(kernels[0].shape[1])
    flat, n_op = c.reshape(n_all, -1), n_k * n_sets
    width, tiles = _row_tiles(n_face, p, 2.0 * n_op * float(c.dtype.itemsize) * n_all)
    at = jnp.asarray([(n_k + 1) * i + k + 1 for i in range(n_sets) for k in range(n_k)])

    def add(m_acc, tile):
        start, new = tile
        rows = (jnp.arange(p)[:, None] * n_face + start + jnp.arange(width)).reshape(-1)
        left = jnp.conj(c[rows]) * jnp.tile(new, p)[:, None, None]
        turned = jnp.stack([jnp.einsum("war,arq->waq", left, k[:, j]) for k in kernels for j in range(n_k)])
        made = jnp.matmul(turned.reshape(n_op, p * width, -1), flat.T)
        made = jnp.moveaxis(made.reshape(n_op, p, width, p, n_face), (1, 3), (0, 1))
        made = ordered_psum_scatter(made.reshape(p * p, n_op, width, n_face), ("x", "y"),
                                    scatter_dimension=0, tiled=True)[0]
        old = lax.dynamic_slice_in_dim(m_acc, start, width, axis=1)
        return lax.dynamic_update_slice_in_dim(m_acc, old.at[at].add(made), start, axis=1), None

    return lax.scan(add, m, tiles, unroll=1)[0]


@lru_cache(maxsize=16)
def atom_moments_program(mesh, n_sets: int):
    """``M^dagger (set kappa, nu, mu)`` with the atoms: plus ``conj(c) k_kappa c^T`` for kappa = 1.. of every set.

    ``c`` from :func:`atom_projection_program`, kernels ``k`` ``(own atom, 3 or 4, r, r)`` of every set.  Faces behind
    those of the sets stay as they are.
    """
    p = int(mesh.shape["x"])

    def local(m, c, kernels):
        return _atom_moments_body(m, c, kernels, p, n_sets)

    return _compiled(mesh, local, (_FACE, P(None, ("x", "y"), None), (_AT_SHARD_4D,) * n_sets), _FACE)


@lru_cache(maxsize=16)
def atom_moments_chunk_program(mesh, n_sets: int, count: int):
    """Donated chunked :func:`atom_moments_program` accumulating local atoms ``[first : first + count)``."""
    p, cnt = int(mesh.shape["x"]), int(count)

    def local(m, c, kernels, first):
        k_sl = tuple(lax.dynamic_slice_in_dim(k, first, cnt, axis=0) for k in kernels)
        return _atom_moments_body(m, c, k_sl, p, n_sets)

    return _compiled(
        mesh, local, (_FACE, P(None, ("x", "y"), None), (_AT_SHARD_4D,) * n_sets, P()), _FACE,
        donate_argnums=(0,),
    )


def _atom_pulls_body(acc_init, c, s, p: int):
    n_k, n_face, n_all = int(s.shape[0]), int(s.shape[1]), int(c.shape[0])
    flat = jnp.conj(c).reshape(n_all, -1)
    s = s.real if not jnp.iscomplexobj(c) else s
    width, tiles = _row_tiles(n_face, p, 8.0 * n_k * n_all + float(c.dtype.itemsize) * 2 * flat.shape[1])

    def add(acc, tile):
        start, new = tile
        rows = (jnp.arange(p)[:, None] * n_face + start + jnp.arange(width)).reshape(-1)
        part = lax.all_gather(lax.dynamic_slice_in_dim(s, start, width, axis=1), ("x", "y"), axis=0)
        part = jnp.moveaxis(part.reshape(p, p, n_k, width, n_face), (2, 0, 3), (0, 1, 2)).reshape(n_k, p * width, n_all)
        right = c[rows] * jnp.tile(new, p)[:, None, None]

        def one(s_kappa):
            turned = jnp.matmul(s_kappa.astype(flat.dtype), flat).reshape(right.shape)
            return jnp.einsum("war,waq->arq", turned, right).real
        return acc + jnp.stack([one(part[k]) for k in range(n_k)], axis=1), None

    return lax.scan(add, acc_init, tiles, unroll=1)[0]


@lru_cache(maxsize=16)
def atom_pulls_program(mesh):
    """The transpose: ``kernel[atom, kappa, r, q] += Re sum s_kappa[nu, mu] conj(c_mu r) c_nu q``, ``s`` ``(3 or 4, nu, mu)``."""
    p = int(mesh.shape["x"])

    def local(kernel, c, s):
        return _atom_pulls_body(kernel, c, s, p)

    return _compiled(mesh, local, (_AT_SHARD_4D, P(None, ("x", "y"), None), _FACE), _AT_SHARD_4D, donate_argnums=(0,))


@lru_cache(maxsize=16)
def atom_pulls_chunk_program(mesh, count: int):
    """Donated chunked :func:`atom_pulls_program` updating local atoms ``[first : first + count)`` (zeroing ``< skip``)."""
    p, cnt = int(mesh.shape["x"]), int(count)

    def local(kernel, c, s, first, skip):
        old = lax.dynamic_slice_in_dim(kernel, first, cnt, axis=0)
        delta = _atom_pulls_body(jnp.zeros_like(old), c, s, p)
        delta = jnp.where((jnp.arange(cnt, dtype=jnp.int32) >= skip)[:, None, None, None], delta, 0.0)
        return lax.dynamic_update_slice_in_dim(kernel, old + delta, first, axis=0)

    return _compiled(
        mesh, local, (_AT_SHARD_4D, P(None, ("x", "y"), None), _FACE, P(), P()), _AT_SHARD_4D,
        donate_argnums=(0,),
    )


@lru_cache(maxsize=8)
def _empty_pull_g_program(mesh, n_2z_loc: int, n_own_atoms: int, rank: int, with_atoms: bool,
                          rows: int = ACC_G_ROWS, n_kernels: int = 3):
    def local():
        tab = jnp.zeros((int(n_2z_loc), int(rows)), dtype=jnp.float64)
        ker = (jnp.zeros((int(n_own_atoms), int(n_kernels), int(rank), int(rank)), dtype=jnp.float64)
               if with_atoms else None)
        return tab, ker

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(), out_specs=(_G_SHARD, _AT_SHARD_4D if with_atoms else P()),
        check_vma=False))


def empty_pull_for_crystal(mesh, crystal, *, plan=None, local: bool = False) -> PulledG:
    """Allocate the Arch P-G sharded :class:`PulledG` pull accumulator for ``crystal``.

    Five moments if the crystal's sets have the tables of ``M_4``; ``local`` as in :func:`pull_program`.
    """
    del plan
    five = bool(getattr(crystal, "five", False))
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
    tab, ker = _empty_pull_g_program(
        mesh, g_grid.n_2z_loc, n_own, rank, with_atoms, pull_rows(five, bool(local)), 4 if five else 3)()
    return PulledG(tab, ker, g_tables, g_grid, n_atoms=n_atoms, rank=rank, five=five, local=bool(local))


@lru_cache(maxsize=16)
def _pull_program_pg_jit(
    mesh, plan, g_grid: S2ZetaGrid, block: int, paired: bool, n_rows: int, n_pg: int, n_blk: int, slab_cap_eff: int,
    turned: bool = False, five: bool = False, with_local: bool = False,
):
    """Compiled Arch P-G ``pull_program`` donating ONLY the accumulated table (never ``g_tables``).

    ``turned``: the rows ``[F, y_0, .., y_3]`` of :func:`turned_rows_program` in place of the fields, ``s`` and ``start``.
    """
    from lxkit import ordered_psum_scatter
    p, many = int(mesh.shape["x"]), (2 if paired else 1)
    # Derivatives: 14 of x, 12 of y_0 .. y_3, 14 of y_4, 6 of the second y_1 and y_2.
    n_both, n_acc = 26 + (N_SECOND if five else 0) + (6 if with_local else 0), pull_rows(five, with_local)
    place = _pull_channels(five, with_local)[3]
    n_pair = -(-n_acc // 108) * 54 if five or with_local else (n_acc + 1) // 2      # any part of 54 is a group
    ax, n_b, n_c, n_r = g_grid.axis, g_grid.n_b, g_grid.n_c, g_grid.n_r
    ps, plan_2z = n_b * n_c, g_grid.sphere_plan_2z
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)
    ctx = _pg_plane_setup(mesh, plan, g_grid, n_pg, n_blk, for_moment=False)

    def local(acc_tab, field, s, waves, g_tables, start):
        return add(acc_tab, field[0], _turned_rows(field[0], s, start, n_rows, p, paired), start, waves, g_tables)

    def local_turned(acc_tab, rows, waves, g_tables):
        return add(acc_tab, rows[0], rows[1:], 0, waves, g_tables)

    def add(acc_tab, f, y, start, waves, g_tables):
        def blocks_of(b: int):
            """``(i of every block of b fields, i -> its fields x (b, n_G) and y (.., b, n_G))``."""
            rows = many * b
            return lax.optimization_barrier(jnp.arange(-(-n_rows // rows), dtype=jnp.int32)), lambda i: (
                _fields_of_rows(f, start + i * rows, 1, b, waves, paired)[0],
                _fields_of_rows(y, i * rows, 1, b, waves, paired)[:, 0])

        def weighted(box, second, first, plain):
            """The derivatives of the boxes of x and of every y, joined along the channels."""
            parts = [second(box[0]), plain(box[1:3]), first(box[3]), first(box[4])]
            if five:
                parts.append(second(box[5]))
            if with_local:
                parts += [plain(box[-2:-1]), first(box[-1])]
            return parts

        if n_blk == 1:
            every, block_of = blocks_of(block)
            sec14_box = _scatter_second_14(waves, plan)
            first_box = _first_box_from_sec14(sec14_box)

            line = int(g_grid.grid[-1])                             # all channels of a line of points together

            def one(tab_r, i):
                x_i, y_i = block_of(i)
                box = plan.scatter_to_compact(jnp.concatenate([x_i[None], y_i], axis=0), waves.index, compact_index=True)
                both = plan.compact_to_rbox(jnp.concatenate(weighted(
                    box, lambda a: sec14_box[:, None] * a[None], lambda a: first_box[:, None] * a[None], lambda a: a),
                    axis=0), norm="forward").reshape(n_both, block, -1, line)
                return tab_r + _pull_products(jnp.transpose(both, (2, 1, 0, 3)), five, with_local), None

            tab_r, _ = lax.scan(one, jnp.zeros((n_r // line, n_acc, line), dtype=jnp.float64), every)
            tab_r = jnp.swapaxes(jnp.take(tab_r, place, axis=1), 0, 1).reshape(n_acc, n_r)
            cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
            tab_delta = _rbox_real_to_g_psum_scatter(tab_r, cell_all, g_tables.partner_loc, plan_2z, g_grid.grid)
            return acc_tab + jnp.where(g_tables.valid[:, None], tab_delta, 0.0)

        # ---- n_blk > 1: ISDF route_g plane-block streaming ----
        n_pts_slab = n_pg * ps
        b_slab = _choose_b_slab(n_rows, many, n_both, n_pts_slab, slab_cap_eff)
        every, block_of = blocks_of(b_slab)
        e_inv_z, e_fwd_2z = jnp.asarray(ctx.e_inv_z), jnp.asarray(ctx.e_fwd_2z)
        col_to_bc = jnp.asarray(g_grid.col_to_bc_compact)
        p_sec, p_first, _ = _waves_axial_poly_coeffs(waves, plan, cart_np, ax)
        sec14_box_full = first_box_full = None
        if ctx.has_nyq_a:
            s14 = _scatter_second_14(waves, plan)
            perm4 = (0, 1 + ctx.fwd_perm[0], 1 + ctx.fwd_perm[1], 1 + ctx.fwd_perm[2])
            sec14_box_full = jnp.transpose(s14, perm4)
            first_box_full = jnp.transpose(_first_box_from_sec14(s14), perm4)
        order = _box_order(waves.index, plan, ctx.fwd_perm)         # planes first: no box is turned
        k_abc = tuple(plan.bbox_shape[a] for a in ctx.fwd_perm)
        few = _channel_tile(n_pair, n_pts_slab)

        def plane(cyl, p_i):
            ei_p = lax.dynamic_slice_in_dim(e_inv_z, p_i * n_pg, n_pg, axis=2)
            ef2z_p = lax.dynamic_slice_in_dim(e_fwd_2z, p_i * n_pg, n_pg, axis=0)

            def add_block(acc_p, i):
                # The boxes are made anew for every block of planes: kept for all of them, they were the peak.
                x_i, y_i = block_of(i)
                box = plan.scatter_to_compact(jnp.concatenate([x_i[None], y_i], axis=0), order, compact_index=True)
                box = box.reshape(-1, b_slab, *k_abc)
                first = partial(_derivatives, ei_p=ei_p, coeffs=p_first, full_box=first_box_full, has_nyq_a=ctx.has_nyq_a)
                second = partial(_derivatives, ei_p=ei_p, coeffs=p_sec, full_box=sec14_box_full, has_nyq_a=ctx.has_nyq_a)
                both = ctx.ifft_z(jnp.concatenate(weighted(
                    box, second, first, lambda a: jnp.einsum("mnabc,ap->pnmbc", a, ei_p[0])), axis=2))
                return acc_p + _pull_products(both, five, with_local), None

            acc_p, _ = lax.scan(add_block, jnp.zeros((n_pg, n_acc, n_b, n_c), dtype=jnp.float64), every)

            def channels(cyl, first):                               # two real ones share a transform, the last has none
                at = lax.dynamic_slice_in_dim(jnp.asarray([*place, *([n_acc] * (2 * n_pair - n_acc))]), 2 * first, 2 * few)
                two = jnp.take(acc_p, at, axis=1, mode="fill", fill_value=0)
                f_bc = ctx.fft_2z(lax.complex(two[:, 0::2], two[:, 1::2])).reshape(n_pg, few, g_grid.kb * g_grid.kc)
                f_cols = jnp.transpose(jnp.take(f_bc, col_to_bc, axis=-1, mode="fill", fill_value=0.0), (2, 1, 0))
                f_loc = ordered_psum_scatter(f_cols, ("x", "y"), scatter_dimension=0, tiled=True)
                old = lax.dynamic_slice_in_dim(cyl, first, few, axis=1)
                return lax.dynamic_update_slice_in_dim(
                    cyl, old + jnp.einsum("cmp,pa->cma", f_loc, ef2z_p), first, axis=1), None
            return lax.scan(channels, cyl, lax.optimization_barrier(jnp.arange(0, n_pair, few, dtype=jnp.int32)))[0], None

        cyl_fin, _ = lax.scan(plane, jnp.zeros((g_grid.n_col_loc, n_pair, g_grid.n_za), dtype=jnp.complex128),
                              lax.optimization_barrier(jnp.arange(n_blk, dtype=jnp.int32)))

        cyl_flat = jnp.transpose(cyl_fin, (0, 2, 1)).reshape(g_grid.n_col_loc * g_grid.n_za, n_pair)
        z_loc = jnp.take(cyl_flat, g_tables.cyl_slot_loc, axis=0, mode="fill", fill_value=0.0)
        tab_delta = _paired_complex_to_real_rows(z_loc, g_tables.partner_loc, n_acc)
        return acc_tab + jnp.where(g_tables.valid[:, None], tab_delta, 0.0)

    if turned:
        return _compiled(mesh, local_turned, (_G_SHARD, _BY_ROW, P(), _G_TABLES_SPEC), _G_SHARD, donate_argnums=(0,))
    return _compiled(mesh, local, (_G_SHARD, _BY_ROW, _FACE, P(), _G_TABLES_SPEC, P()), _G_SHARD, donate_argnums=(0,))


def _turned_rows(f, s, start, n_rows: int, p: int, paired: bool):
    """``y = s^* F`` ``(k, nu, n_G)`` of ``n_rows`` of this rank's fields ``nu``, zeros behind the last one.

    ``s`` ``(k, nu, mu)``: Hermitian faces.  The rows are real where two fields share a transform.
    """
    n, k = int(f.shape[0]), int(s.shape[0])
    s = (s.real if jnp.iscomplexobj(s) else s) if paired else jnp.conj(s)
    s = jnp.take(s.reshape(k, p, n, p * n), start + jnp.arange(n_rows), axis=2, mode="fill", fill_value=0)
    s = jnp.transpose(s, (1, 0, 2, 3)).reshape(p * k * n_rows, p * n)
    return _apply_face_to_wave_rows(s, real_rows(f) if (paired and jnp.iscomplexobj(f)) else f, p).reshape(k, n_rows, -1)


@lru_cache(maxsize=8)
def turned_rows_program(mesh, paired: bool, n_rows: int):
    """``[F, y_1, y_2, ..]`` ``(1 + k, nu, n_G)`` of ``n_rows`` fields of every rank, from ``start`` on; ``s`` ``(k, nu, mu)``."""
    p = int(mesh.shape["x"])

    def local(field, s, start):
        y = _turned_rows(field[0], s, start, n_rows, p, paired)
        f = jnp.take(field[0], start + jnp.arange(n_rows), axis=0, mode="fill", fill_value=0)
        return jnp.concatenate([(real_rows(f) if (paired and jnp.iscomplexobj(f)) else f)[None], y], axis=0)
    return _compiled(mesh, local, (_BY_ROW, _FACE, P()), _BY_ROW)


def _pull_of(mesh, plan, block: int, paired: bool, acc, n_rows: int, turned: bool, *,
             tile_budget_bytes: float | None = None):
    if not isinstance(acc, PulledG):
        raise TypeError(f"pull_program requires Arch P-G PulledG accumulator, got {type(acc).__name__}")
    slab_raw, g_grid = int(_PLANE_SLAB_BYTES), acc.g_grid
    eff_tb = _quantize_tile_budget_bytes(tile_budget_bytes)
    slab_cap_eff = _plane_slab_cap_bytes(slab_raw, budget_bytes=eff_tb)
    _, n_pg, n_blk = choose_plane_blocks(
        g_grid.grid, 2, axis=g_grid.axis, cap_bytes=slab_raw,
        n_channels=pull_rows(acc.five, acc.local), budget_bytes=eff_tb)
    return _pull_program_pg_jit(
        mesh, plan, g_grid, int(block), bool(paired), int(n_rows), int(n_pg), int(n_blk), int(slab_cap_eff),
        turned, acc.five, acc.local)


@lru_cache(maxsize=32)
def pull_program(mesh, plan, block: int, paired: bool, n_rows: int, *, tile_budget_bytes: float | None = None):
    """Add ``n_rows`` fields of every rank, from ``start`` on, to the table of the Arch P-G :class:`PulledG` accumulator.

    ``s`` ``(4, nu, mu)`` are Hermitian faces, five with ``acc.five``.  The atoms come on top
    (:func:`atom_pulls_program`).  With ``acc.local`` two more follow, a second ``s_1`` and ``s_2``: they stand for the
    first ones in everything that a purely local Hamiltonian has.
    """
    eff_tb = _quantize_tile_budget_bytes(tile_budget_bytes)

    def _dispatch(acc, field, s, waves, start):
        fn = _pull_of(mesh, plan, block, paired, acc, n_rows, False, tile_budget_bytes=eff_tb)
        return replace(acc, table=fn(acc.table, field, s, waves, acc.g_tables, start))
    return _dispatch


@lru_cache(maxsize=32)
def turned_pull_program(mesh, plan, block: int, paired: bool, *, tile_budget_bytes: float | None = None):
    """The same from rows that are there already: ``(acc, turned, waves) -> acc``.

    ``turned``: ``[F, y_0, .., y_3]`` of :func:`turned_rows_program`, which :func:`half_pull_program` takes as well.
    """
    eff_tb = _quantize_tile_budget_bytes(tile_budget_bytes)

    def _dispatch(acc, turned, waves):
        fn = _pull_of(
            mesh, plan, block, paired, acc, -(-int(turned.shape[1]) // int(mesh.size)), True,
            tile_budget_bytes=eff_tb,
        )
        return replace(acc, table=fn(acc.table, turned, waves, acc.g_tables))
    return _dispatch


@lru_cache(maxsize=16)
def half_pull_program(mesh, plan, block: int, many: int, paired: bool, count: int):
    """Add one q to ``half[atom, s, kappa, r] = Re sum_nu y_kappa(s)^* [basis^T F_nu](r)`` of ``count`` atoms of each rank.

    ``(half, fields, waves, index, basis, first) -> half``, atoms ``first ..`` of the rank.  As :func:`pull_block` for its
    atomic part, without the basis on the first leg.  Every rank transforms its own ``fields`` ``[F, .., y_1, y_2, y_3]``,
    ``block`` functions at a time, and sends their values on the spheres to the owners of the atoms; ``many`` such blocks
    of all ranks are the inner dimension of the products.  A constant field is taken out afterwards
    (:func:`gw.band_tail_electrons.atom_matrices_program`).
    """
    from lxkit import all_to_all
    rows, p_sz = (2 if paired else 1) * int(block), int(mesh.size)

    def local(half, fields, waves, at_index, at_basis, first):
        index, basis = (lax.dynamic_slice_in_dim(a, first, count, axis=0) for a in (at_index, at_basis))
        weight = jnp.any(basis != 0.0, axis=2)
        if waves.phase is not None:
            at = lax.axis_index(("x", "y")) * at_index.shape[0] + first + jnp.arange(count)
            weight = weight * jnp.take(waves.phase, at, axis=0, mode="fill", fill_value=0.0)
        index, weight = (lax.all_gather(a, ("x", "y"), axis=0, tiled=True) for a in (index, weight))
        fields = jnp.pad(fields, ((0, 0), (0, max(rows - fields.shape[1], 0)), (0, 0)))
        n, is_real = fields.shape[1], paired and not jnp.iscomplexobj(fields)

        def on_atoms(start):                                        # the last tile starts early, repeats left out
            begin = jnp.minimum(start, n - rows)
            new = (begin + jnp.arange(rows) >= start)[:, None]
            x = lax.dynamic_slice_in_dim(fields, begin, rows, axis=1) * new
            x = jnp.concatenate([x[:1], x[-3:]])                    # F and what belongs to the three upper matrices
            x = (_pair_real(x, waves.partner) if is_real else _pair(x)) if paired else x
            on = plan.to_rbox(x, waves.index, norm="forward",
                              compact_index=True).reshape(4, block, -1)[..., index] * weight
            return jnp.concatenate([on.real, on.imag], axis=1)

        def one(half_c, starts_b):
            on = jnp.moveaxis(lax.map(on_atoms, starts_b), 0, 1).reshape(4, -1, *index.shape)
            if p_sz > 1:
                on = all_to_all(on, ("x", "y"), split_axis=2, concat_axis=1, tiled=True)
            cnt = int(count)
            if cnt == 0:
                return half_c, None
            a_blk = int(_HALF_PULL_ATOM_BLK)
            if cnt <= a_blk:
                c = jnp.einsum("bas,asr->bar", on[0], basis)
                return half_c + jnp.einsum("kbas,bar->askr", on[1:], c), None
            n_full, rem = divmod(cnt, a_blk)

            def _atom_tile(h_acc, a0):
                on_a = lax.dynamic_slice_in_dim(on, a0, a_blk, axis=2)
                bas_a = lax.dynamic_slice_in_dim(basis, a0, a_blk, axis=0)
                c_a = jnp.einsum("bas,asr->bar", on_a[0], bas_a)
                upd = lax.dynamic_slice_in_dim(h_acc, a0, a_blk, axis=0) + jnp.einsum("kbas,bar->askr", on_a[1:], c_a)
                return lax.dynamic_update_slice_in_dim(h_acc, upd, a0, axis=0), None

            starts_a = lax.optimization_barrier(jnp.arange(n_full, dtype=jnp.int32) * a_blk)
            half_c, _ = lax.scan(_atom_tile, half_c, starts_a, unroll=1)
            if rem > 0:
                a_tail = n_full * a_blk
                on_t = on[:, :, a_tail:]
                bas_t = basis[a_tail:]
                c_t = jnp.einsum("bas,asr->bar", on_t[0], bas_t)
                upd_t = half_c[a_tail:] + jnp.einsum("kbas,bar->askr", on_t[1:], c_t)
                half_c = lax.dynamic_update_slice_in_dim(half_c, upd_t, a_tail, axis=0)
            return half_c, None

        starts = lax.optimization_barrier(
            jnp.arange(0, -(-n // (many * rows)) * many * rows, rows, dtype=jnp.int32).reshape(-1, many))
        return lax.scan(one, half, starts, unroll=1)[0]

    return _compiled(mesh, local, (_AT_SHARD_4D, _BY_ROW, P(), _AT_SHARD_2D, _AT_SHARD_3D, P()), _AT_SHARD_4D,
                     donate_argnums=(0,))


@lru_cache(maxsize=8)
def _finish_and_fold_pull_g_jit(mesh, g_grid: S2ZetaGrid, has_atoms: bool, with_constant: bool,
                                five: bool = False, with_local: bool = False):
    """Rank-local G-space ``pulled_tables`` + ``fold_constant`` (0 3D FFTs on ``table``).

    ``five``: third output, the tables of ``Tr[S_4 M_4]`` ``(n_2z_loc, 105)`` between the functions of :data:`_ROW4`
    and of its slope ``4 Tr[S_4 M_3]`` ``(n_2z_loc, 5 14)`` between those of the first and of the second power.
    """
    plan_2z, n_r = g_grid.sphere_plan_2z, g_grid.n_r
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)
    first_idx, half_v = np.asarray(_FIRST, dtype=np.int32), np.asarray(_HALF, dtype=np.float64)
    n_acc, n_k = pull_rows(five, with_local), 4 if five else 3

    def local(acc_tab, acc_ker, atoms_t, g_tables, long_waves):
        n_loc = int(acc_tab.shape[0])
        base2 = 1 + N_LEFT
        base3 = base2 + N_LEFT * N_LEFT
        t0, t1 = acc_tab[:, 0], acc_tab[:, 1:base2]
        t2 = acc_tab[:, base2:base3].reshape(n_loc, N_LEFT, N_LEFT)
        d3_14 = acc_tab[:, base3:ACC_G_ROWS].reshape(n_loc, N_LEFT, len(_INDEP_SECOND))
        # The slope reads one power less: where that has no nonlocal part, from the rows made for it.
        t1_down, t2_down = t1[:, 1], t2[:, 1, :]
        if with_local:
            own = acc_tab[:, ACC_G_ROWS: ACC_G_ROWS + _LOCAL_ROWS]
            t1_down, t2_down = own[:, 0], t2_down.at[:, np.array(_LOCAL_FIRST)].set(own[:, 1:])
        d3_1 = -0.5 * (d3_14[:, :, 8] + d3_14[:, :, 11] + d3_14[:, :, 13])
        t3 = jnp.concatenate([d3_14[:, :, :1], d3_1[:, :, None], d3_14[:, :, 1:]], axis=2)

        value = jnp.zeros((n_loc, N_LEFT, N_ORB), dtype=jnp.float64).at[:, :, SECOND_POWER].set(t3)
        value = value.at[:, :, :N_LEFT].add(t2).at[:, 0, :N_LEFT].add(t1).at[:, 0, 0].add(t0)
        slope = jnp.zeros((n_loc, N_LEFT, N_ORB), dtype=jnp.float64).at[:, :, :N_LEFT].set(
            3.0 * jnp.asarray(half_v)[None, None, :] * t3[:, :, first_idx])
        slope = slope.at[:, 0, :N_LEFT].add(2.0 * t2_down).at[:, 0, 0].add(t1_down)
        table_g = jnp.stack([value, slope], axis=1) / float(n_r)

        ones = [t1[:, 1], t2[:, 1, 1], t3[:, 1, first_idx[1]]]      # the weight 1 on both sides
        if five:
            t4 = acc_tab[:, n_acc - FOURTH_TABLES:] / float(n_r)
            ones.append(t4[:, _PLACE4[_ONE4, _ONE4]] * float(n_r))
        c_g = -jnp.stack([
            jnp.stack(ones, axis=1),
            jnp.stack([(k + 2.0) * x for k, x in enumerate(ones[1:])] + [jnp.zeros((n_loc,), dtype=jnp.float64)], axis=1),
        ], axis=1) / float(n_r)

        g_cart = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(cart_np)
        q2 = jnp.sum(g_cart * g_cart, axis=1) + 0j
        first_g = jnp.stack([q2, jnp.ones_like(q2), *(-2j * g_cart[:, a] for a in range(3))], axis=1)
        w = _low_pass_taper(jnp.sqrt(jnp.sum(g_cart * g_cart, axis=1)), long_waves)
        c_cplx = w[:, None, None] * _from_real_rows_axis0(
            c_g.reshape(n_loc, 2 * n_k), g_tables.partner_loc).reshape(n_loc, 2, n_k)

        c_third = c_cplx[:, :, 2:3]
        if five:                                                    # its slope has a table of its own, slope4
            c_third = c_third.at[:, 1].set(0.0)
        table_g = (
            table_g.at[:, :, 0, 1].add(_hermitian_real_rows(c_cplx[:, :, 0], g_tables.partner_loc, g_tables.valid))
            .at[:, :, :, 1].add(_hermitian_real_rows(first_g[:, None, :] * c_cplx[:, :, 1:2], g_tables.partner_loc, g_tables.valid))
            .at[:, :, :, 5].add(_hermitian_real_rows(first_g[:, None, :] * c_third, g_tables.partner_loc, g_tables.valid))
        )
        table_g = jnp.where(g_tables.valid[:, None, None, None], table_g, 0.0)
        fourth = None
        if five:
            def even(x):
                return _hermitian_real_rows(x, g_tables.partner_loc, g_tables.valid)
            half = lambda k, l: t4[:, _PLACE4[k, l]] * (1.0 if k == l else 0.5)
            second = second_weights(g_cart.T)                       # at q = 0
            slope4 = jnp.stack([
                jnp.stack([-0.25 * sum(half(m, l) for m in _KINETIC4) for l in range(N_SECOND)], axis=1),
                *(jnp.stack([half(k, l) for l in range(N_SECOND)], axis=1) for k in _FIRST_OF4)], axis=1)
            slope4 = 4.0 * slope4.at[:, :, _ONE4].add(even(first_g * c_cplx[:, 0, 3:4]))
            value4 = t4.at[:, _PLACE4[:, _ONE4]].add(even(second.T * c_cplx[:, 0, 3:4]))
            fourth = jnp.where(g_tables.valid[:, None],
                               jnp.concatenate([value4, slope4.reshape(n_loc, -1)], axis=1), 0.0)
        if not (has_atoms or with_constant):
            return table_g, None, fourth

        c_lp_rr = _hermitian_real_rows(c_cplx.reshape(n_loc, 2 * n_k), g_tables.partner_loc, g_tables.valid)
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        const_lp = _g_real_rows_to_rbox(c_lp_rr, g_tables.partner_loc, cell_all, plan_2z, n_r).reshape(2, n_k, n_r)
        if with_constant:
            return table_g, const_lp, fourth
        k_raw = jnp.stack([
            acc_ker, jnp.stack([(k + 2.0) * acc_ker[:, k + 1] for k in range(n_k - 1)] + [0.0 * acc_ker[:, 0]], axis=1),
        ], axis=1)
        a_idx, a_bas = atoms_t
        a_own = n_r * jnp.einsum("asr,epas->aepr", a_bas, const_lp[:, :, a_idx])
        one_own = jnp.einsum("aepr,aq->aeprq", a_own, jnp.sum(a_bas, axis=1))
        return table_g, k_raw + 0.5 * (one_own + jnp.swapaxes(one_own, -1, -2)), fourth

    rep = P()
    at_spec = (_AT_SHARD_2D, _AT_SHARD_3D) if has_atoms else rep
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(_G_SHARD, _AT_SHARD_4D if has_atoms else rep, at_spec, _G_TABLES_SPEC, rep),
        out_specs=(P(("x", "y"), None, None, None),
                   P(("x", "y"), None, None, None, None) if has_atoms else rep,
                   _G_SHARD if five else rep),
        check_vma=False))


@lru_cache(maxsize=8)
def finish_and_fold_pull_g_program(mesh, g_grid: S2ZetaGrid, has_atoms: bool, *, with_constant: bool = False):
    """Arch P-G fused G-space pull finalizer: consumes ``acc.table``/``acc.kernel`` (preserves ``g_tables``).

    ``with_constant`` (without atoms): the low-passed pull of a constant field ``(2, 3, n_r)`` on every device in place
    of the kernel, for callers with matrices of their own on the atoms (:mod:`gw.forces.closure`).  With ``acc.five`` a
    third output follows, the tables of the fifth moment.
    """
    if with_constant and has_atoms:
        raise ValueError("finish_and_fold_pull_g_program: the constant part goes into the kernel of the atoms")

    def _run(acc: PulledG, atoms: ShardedAtoms | None, long_waves):
        fn = _finish_and_fold_pull_g_jit(mesh, g_grid, bool(has_atoms), bool(with_constant), acc.five, acc.local)
        from common.collectives import device_put_process_local_cached
        from common.host_spill import safe_delete
        lw = (long_waves if isinstance(long_waves, jax.Array)
              else device_put_process_local_cached(np.float64(long_waves), NamedSharding(mesh, P())))
        out = fn(acc.table, acc.kernel, None if not has_atoms else (atoms.index, atoms.basis), acc.g_tables, lw)
        safe_delete(acc.table, acc.kernel)
        return out if acc.five else out[:2]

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
