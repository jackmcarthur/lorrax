"""Potentials of the interpolation vectors against the orbital tables, one q at a time.

``F_nu`` are the Coulomb-orthonormal potentials ``sum_mu v zeta_mu (V^-1/2)_(mu nu)``.  This
module forms, on the ``('x', 'y')`` mesh,

    M_kappa[mu, nu] = int conj(F_mu) (Theta-weighted derivatives of F_nu),   kappa = 0..3,

from the tables of :mod:`gw.band_tail_moments`, and the transpose: matrices ``S_kappa``
turned into tables, so that ``sum_kappa Tr[S_kappa M_kappa]`` can be read off orbital by
orbital.  The rows ``F_nu(G)`` are split over all ranks.

How the work is arranged.  A field needs 15 transforms to the grid (the weights of the first
power are multiples of those of the second), and per orbital set 12 back.  The nonlocal
part acts on the atoms' grid points and goes back through the same transforms.  Where
``q = -q`` every field, table and result is real: two fields share one complex transform, and
the overlaps are products of real matrices, a quarter of the flops.  Matrices are formed as
``M^dagger``, because then only one operand crosses nodes, once: the rows of ``F`` go to the
mirrored rank and every other gather stays on the ``y`` axis.  The products run over chunks of
plane waves, so that no rank ever holds more rows of ``F`` than its own for all of them.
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

_BY_ROW = P(None, ("x", "y"), None)
_FACE = P(None, "x", "y")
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
_D_PAIR_IDX = (
    (0, 1, 2),
    (1, 3, 4),
    (2, 4, 5),
)
#: Static float64 selector for left-index ``i = 1`` (scatter-free constant folding).
_MASK_I1 = np.asarray((0.0, 1.0, 0.0, 0.0, 0.0), dtype=np.float64)
#: Channel indices of ``(e2_14[4], t[1], t[3], t[8])`` inside ``both (26, b, n_r)`` in :func:`pull_block`.
_PULL_ATOM_CH = (4, 15, 17, 22)
#: Legacy test-monkeypatch hook (retained for compatibility; contractions run directly on stride-1 ``n_r``).
_R_L2_TARGET_BYTES = 24 << 20
#: Plane-block slab budget cap (monkeypatchable in tests to force ``n_blk > 1`` on small grids).
_PLANE_SLAB_BYTES = 256 << 20
_PLANE_SLAB_MAX_BYTES = 512 << 20
#: Atom plane-slab tile width (sphere points per same-atom tile).
_ATOM_SLAB_TILE_M = 64


class Atoms(NamedTuple):
    """The atoms' spheres of grid points with one real basis each, for all orbital sets."""

    index: jax.Array                    # (n_at, n_s) into the flattened grid
    position: jax.Array                 # (n_at, n_s, 3), crystal, not wrapped
    basis: jax.Array                    # (n_at, n_s, r)
    cover: jax.Array                    # (n_r, m), see band_tail_moments.cover_table


class OrbitalSet(NamedTuple):
    """One average over orbitals: its tables, constant-field rows and atomic matrices."""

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
    if position is None or (skip_zero_phase and np.all(q == 0.0)):
        phase = None
    else:
        phase = np.exp(2j * np.pi * (np.asarray(position) @ q))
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


def _low_pass_weights(grid, g_cart, long_waves):
    """Smooth G-space low-pass taper ``(*grid,)`` keeping ``|G| < 0.7 long_waves``."""
    g = jnp.sqrt(jnp.sum(g_cart**2, axis=0)).reshape(grid)
    lw = jnp.maximum(jnp.asarray(long_waves, dtype=jnp.float64), jnp.finfo(jnp.float64).tiny)
    return jnp.cos(0.5 * jnp.pi * jnp.clip((g / lw - 0.7) / 0.3, 0.0, 1.0)) ** 2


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
        # Fuse divergence + atom contribution + low-pass in G-space (11 fwd + 3 bwd FFTs
        # in 2 batched calls instead of 18 FFTs in 6 calls).  Because first[1] == 1,
        # atom[1] and atom[2] fold directly into theta[1, 1] and theta[1, 5] before FFT.
        t0 = theta[0, 1]
        t1 = theta[:, 1]
        t2 = theta[:, 5]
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


@lru_cache(maxsize=8)
def _constant_field_rows_batch_program(grid: tuple, has_atoms: bool):
    from common.fft_helpers import SphereBoxPlan
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))

    def _run(thetas, kernels, atoms, g_cart, long_waves):
        first = _first_on_box(grid, g_cart)
        w = _low_pass_weights(grid, g_cart, long_waves)
        n_s = int(thetas.shape[0])
        t0 = thetas[:, 0, 1]
        t1 = thetas[:, :, 1]
        t2 = thetas[:, :, 5]
        if has_atoms:
            one = jnp.sum(atoms.basis, axis=1)
            atom_c = n_r * spread(
                jnp.einsum("asr,eparq,aq->epas", atoms.basis, kernels, one), atoms.cover)
            t0 = t0 + atom_c[:, 0]
            t1 = t1.at[:, 1].add(atom_c[:, 1])
            t2 = t2.at[:, 1].add(atom_c[:, 2])
        fields_in = jnp.concatenate([t0[:, None], t1, t2], axis=1).reshape(
            n_s, 1 + 2 * N_LEFT, *grid) + 0j
        g_all = full.rbox_to_compact(fields_in, norm="forward")
        cf = jnp.conj(first)[None]
        g_out = w[None, None] * jnp.stack([
            g_all[:, 0],
            jnp.sum(cf * g_all[:, 1:1 + N_LEFT], axis=1),
            jnp.sum(cf * g_all[:, 1 + N_LEFT:], axis=1),
        ], axis=1)
        return jnp.real(full.compact_to_rbox(g_out, norm="forward")).reshape(n_s, 3, n_r)

    return jax.jit(_run)


def constant_field_rows_batch(thetas, kernels, atoms: Atoms | None, g_cart, *, grid,
                              long_waves: float):
    """Batched :func:`constant_field_rows` over ``n_sets`` orbital sets: ``(n_sets, 3, n_r)``.

    Fuses all orbital sets into one forward and one backward batched 3D FFT call.
    ``kernels`` may be ``None`` (when ``atoms is None``), a ``(n_sets, 3, n_at, r, r)`` array,
    or a sequence of ``n_sets`` per-set ``(3, n_at, r, r)`` arrays.
    """
    grid_t = tuple(int(n) for n in grid)
    has_atoms = atoms is not None
    if has_atoms:
        k_arr = (jnp.stack([jnp.asarray(k) for k in kernels], axis=0)
                 if isinstance(kernels, (list, tuple)) else jnp.asarray(kernels))
    else:
        k_arr = None
    return _constant_field_rows_batch_program(grid_t, has_atoms)(
        jnp.asarray(thetas), k_arr, atoms, g_cart, jnp.asarray(long_waves, dtype=jnp.float64))


def constant_field_rows(theta, kernel, atoms: Atoms | None, g_cart, *, grid, long_waves: float):
    """What the tables give for a constant potential: ``c`` ``(3, n_r)`` (or ``(n_sets, 3, n_r)``).

    ``[H, F] psi`` vanishes when ``F`` is constant, so every function ``c_kappa(r)`` must
    vanish.  It does not quite, because the projector spheres are cut.  At small q a field
    is nearly constant and large (1/q), and the leftover would swamp ``M_3``.
    :func:`right_factors` subtracts ``int conj(F_mu) F_nu c_kappa``, with the part of
    ``c_kappa`` below ``long_waves`` (1/bohr, :func:`_low_pass`).  ``g_cart`` ``(3, n_r)`` is
    :func:`gw.band_tail_moments.box_momenta`.  Also accepts a batched 4D ``theta``
    ``(n_sets, N_LEFT, N_ORB, n_r)``, delegating to :func:`constant_field_rows_batch`.
    """
    if jnp.ndim(theta) == 4:
        return constant_field_rows_batch(
            theta, kernel, atoms, g_cart, grid=grid, long_waves=long_waves)
    grid_t = tuple(int(n) for n in grid)
    return _constant_field_rows_program(grid_t, atoms is not None)(
        theta, kernel, atoms, g_cart, jnp.asarray(long_waves, dtype=jnp.float64))


def _fold_constant_body(table, constant, kernel, atoms, g_cart, long_waves, *,
                        full, grid: tuple, n_r: int, has_atoms: bool):
    """Pure traced body shared by :func:`fold_constant` and :func:`finish_and_fold_pull_program`."""
    first = _first_on_box(grid, g_cart)
    w = _low_pass_weights(grid, g_cart, long_waves)
    n_e = int(constant.shape[0])
    # Fuse _low_pass and gradient(c[1]), gradient(c[2]) directly in G-space (1 fwd + 1 bwd
    # batched FFT call; first[1] == 1 so grad1[:, 1] == c_lp[:, 1] and grad2[:, 1] == c_lp[:, 2]).
    c_g = w * full.rbox_to_compact(constant.reshape(n_e, 3, *grid) + 0j, norm="forward")
    bwd_in = jnp.concatenate([
        c_g[:, 0:1],
        first[None] * c_g[:, 1:2],
        first[None] * c_g[:, 2:3],
    ], axis=1)                                                      # (n_e, 1 + 2*N_LEFT, *grid)
    bwd = jnp.real(full.compact_to_rbox(bwd_in, norm="forward")).reshape(
        n_e, 1 + 2 * N_LEFT, n_r)
    c0_lp = bwd[:, 0]
    grad1 = bwd[:, 1:1 + N_LEFT]
    grad2 = bwd[:, 1 + N_LEFT:]
    table = table.at[:, 0, 1].add(c0_lp).at[:, :, 1].add(grad1).at[:, :, 5].add(grad2)
    if not has_atoms:
        return table, None
    constant_lp = jnp.stack([c0_lp, grad1[:, 1], grad2[:, 1]], axis=1)
    # atoms.basis is zero on padded sphere slots; no separate live-point mask needed.
    a = n_r * jnp.einsum("asr,epas->epar", atoms.basis, constant_lp[:, :, atoms.index])
    one = jnp.einsum("epar,aq->eparq", a, jnp.sum(atoms.basis, axis=1))
    return table, kernel + 0.5 * (one + jnp.swapaxes(one, -1, -2))


@lru_cache(maxsize=8)
def _fold_constant_program(grid: tuple, has_atoms: bool):
    from common.fft_helpers import SphereBoxPlan
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))

    def _run(table, constant, kernel, atoms, g_cart, long_waves):
        return _fold_constant_body(
            table, constant, kernel, atoms, g_cart, long_waves,
            full=full, grid=grid, n_r=n_r, has_atoms=has_atoms,
        )

    return jax.jit(_run)


def fold_constant(table, constant, kernel, atoms: Atoms | None, g_cart, *, grid, long_waves: float):
    """``(table, kernel)`` with the ``constant`` part of :func:`pulled_tables` folded in.

    ``c_kappa`` is linear in the orbital tables and the kernels
    (:func:`constant_field_rows`); this is the transpose of that map.
    """
    grid_t = tuple(int(n) for n in grid)
    return _fold_constant_program(grid_t, atoms is not None)(
        table, constant, kernel, atoms, g_cart, jnp.asarray(long_waves, dtype=jnp.float64))


# ---------------------------------------------------------------------------
# One block of fields on one device
# ---------------------------------------------------------------------------

def _scatter_second_14(waves: Waves, plan):
    """Scatter the 14 independent ``waves.second`` channels once onto ``plan``'s compact box."""
    return plan.scatter_to_compact(
        waves.second[_INDEP_SECOND], waves.index, compact_index=True)       # (14, kx, ky, kz)


def _to_waves(y, waves, plan):
    box = plan.rbox_to_compact(y.reshape(*y.shape[:-1], *plan.fft_grid), norm="forward")
    return plan.gather_from_compact(box, waves.index, compact_index=True)


def _on_atoms_gathered(s, waves, atoms):
    """Project already-gathered sphere values ``(*lead, n_at, n_s)`` onto ``atoms.basis``."""
    n_at, n_s = int(atoms.basis.shape[0]), int(atoms.basis.shape[1])
    s = s.reshape(-1, n_at, n_s)                                            # (m, n_at, n_s)
    if waves.phase is not None:
        s = s * waves.phase[None, :, :]
    s_ri = jnp.concatenate([s.real, s.imag], axis=0)                        # (2 m, n_at, n_s)
    return lax.dot_general(s_ri, atoms.basis, (((2,), (1,)), ((1,), (0,))))


def _on_atoms(f_r, waves, atoms):
    """``basis^T F`` atom by atom: ``(*lead, n_r)`` to real ``(n_at, 2 * prod(lead), r)``."""
    # Gather directly along n_r (never transpose the full (*lead, n_r) grid just to read sphere points).
    m = int(np.prod(f_r.shape[:-1]))
    s = jnp.take(f_r.reshape(m, -1), atoms.index, axis=1)                   # (m, n_at, n_s)
    return _on_atoms_gathered(s, waves, atoms)


def _off_atoms_sphere(kc, waves, atoms, n_r: int, n_sets: int, b: int):
    """Sphere values ``(b, n_sets, 3, n_at, n_s)`` complex128 ready for fused :func:`spread`."""
    # kc: (3 n_sets, n_at, 2 b, r), atoms.basis: (n_at, n_s, r) -> s: (2 b, 3 n_sets, n_at, n_s)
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
    """``R (set, 4, b, n_G)``: ``M_kappa[mu, nu] = sum_G conj(F_mu(G)) R[set, kappa, nu, G]``.

    ``x`` ``(b, n_G)`` are fields; any complex combination of fields gives the same
    combination of results.

    Evaluates each set zero-copy (``n_sets <= 2``) directly on stride-1 innermost ``n_r`` with
    zero stacked ``theta`` duplication, zero ``n_r`` transposes, zero ``optimization_barrier``,
    zero ``_add_atom_ch1``/``y3`` concatenates, and halves peak real-space FFT residency.
    """
    n_r = int(np.prod(plan.fft_grid))
    b = int(x.shape[0])
    n_sets = len(sets)
    sec14_box = _scatter_second_14(waves, plan) if _sec14_box is None else _sec14_box
    x_box = plan.scatter_to_compact(x, waves.index, compact_index=True)     # (b, kx, ky, kz)
    # Direct (b, 14, n_r) output from IFFT: zero transpose and stride-1 n_r throughout.
    e2_14 = plan.compact_to_rbox(
        x_box[:, None] * sec14_box[None], norm="forward").reshape(b, 14, n_r)

    s_atom = None
    if atoms is not None:
        c = _on_atoms(e2_14[:, 4], waves, atoms)                            # (n_at, 2 b, r)
        kernels = (jnp.concatenate([s.kernel for s in sets], axis=0)
                   if _kernels is None else _kernels)                       # (3 n_sets, n_at, r, r)
        kc = jnp.einsum("tarq,abq->tabr", kernels, c)
        s_atom = _off_atoms_sphere(kc, waves, atoms, n_r, n_sets, b)        # (b, n_sets, 3, n_at, n_s)

    mask_i1 = jnp.asarray(_MASK_I1)
    e1_0 = -0.25 * (e2_14[:, 8] + e2_14[:, 11] + e2_14[:, 13])              # (b, n_r)
    e4, e5, e6, e7 = e2_14[:, 4], e2_14[:, 5], e2_14[:, 6], e2_14[:, 7]
    left = _left_weights(waves) if _left is None else _left

    out_sets = []
    for s_idx, s in enumerate(sets):
        th, co = s.theta, s.constant                                        # (5, 16, n_r), (3, n_r)
        y0 = th[0, 0][None, :] * e4                                         # (b, n_r)
        y1 = (
            th[0, 0][None, :] * e1_0
            + (th[0, 1] - co[0])[None, :] * e4
            + th[0, 2][None, :] * e5
            + th[0, 3][None, :] * e6
            + th[0, 4][None, :] * e7
        )                                                                   # (b, n_r)
        t1 = th[:, 1] - mask_i1[:, None] * co[1:2]                          # (5, n_r)
        y2 = (
            th[:, 0][None, :, :] * e1_0[:, None, :]
            + t1[None, :, :] * e4[:, None, :]
            + th[:, 2][None, :, :] * e5[:, None, :]
            + th[:, 3][None, :, :] * e6[:, None, :]
            + th[:, 4][None, :, :] * e7[:, None, :]
        )                                                                   # (b, 5, n_r)
        if s_atom is not None:
            y1 = y1 + spread(s_atom[:, s_idx, 0], atoms.cover)
            y2 = y2 + mask_i1[None, :, None] * spread(s_atom[:, s_idx, 1], atoms.cover)[:, None, :]
        g012 = _to_waves(
            jnp.concatenate([y0[:, None, :], y1[:, None, :], y2], axis=1),
            waves, plan,
        )                                                                   # (b, 7, n_G)

        # y012 is dead before y3 is allocated; pure uniform kLoop with zero concatenate.
        h15 = -0.5 * th[:, 15]
        t5 = th[:, 5] - mask_i1[:, None] * co[2:3]
        y3 = th[:, 0][None, :, :] * e2_14[:, 0][:, None, :]
        for k in range(1, 14):
            col = k + 1
            w = t5 if k == 4 else (th[:, col] + h15 if k in (8, 11, 13) else th[:, col])
            y3 = y3 + w[None, :, :] * e2_14[:, k][:, None, :]
        if s_atom is not None:
            y3 = y3 + mask_i1[None, :, None] * spread(s_atom[:, s_idx, 2], atoms.cover)[:, None, :]
        g3_raw = _to_waves(y3, waves, plan)                                 # (b, 5, n_G)

        g0 = g012[:, 0]
        g1 = g012[:, 1]
        g2 = sum(left[i] * g012[:, 2 + i] for i in range(N_LEFT))
        g3 = sum(left[i] * g3_raw[:, i] for i in range(N_LEFT))
        out_sets.append(jnp.stack([g0, g1, g2, g3], axis=0))
    return jnp.stack(out_sets, axis=0)                                      # (n_sets, 4, b, n_G)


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
    kernel = None
    if atoms is not None:
        n_at, r = int(atoms.basis.shape[0]), int(atoms.basis.shape[2])
        kernel = jnp.zeros((3, n_at, r, r), dtype=jnp.float64)
    return Pulled(jnp.zeros((_PULLED_ROWS, n_r), dtype=jnp.float64), kernel)


def pull_block(acc: Pulled, y, x, waves: Waves, atoms: Atoms | None, plan, *,
               _sec14_box=None, _first_box=None) -> Pulled:
    """Add the fields ``x (b, n_G)`` with ``y (4, b, n_G)``, ``y_kappa = conj(S_kappa) F``.

    Operates directly on stride-1 innermost ``n_r`` with zero ``n_r`` transposes, zero
    ``optimization_barrier``, zero ``e1`` complex-buffer copy, zero batched ``dot_general``
    on ``n_r``, and direct ``(5, 14, n_r)`` ``d3_14`` layout.
    """
    n_r = int(np.prod(plan.fft_grid))
    b = int(x.shape[0])
    sec14_box = _scatter_second_14(waves, plan) if _sec14_box is None else _sec14_box
    first_box = _first_box_from_sec14(sec14_box) if _first_box is None else _first_box
    # Scatter x (b) and y (4*b) once instead of 27 separate scatters, and run 1 batched IFFT (26*b).
    xy_box = plan.scatter_to_compact(
        jnp.concatenate([x[None], y], axis=0), waves.index, compact_index=True)
    x_box, y_box = xy_box[0], xy_box[1:]                                    # (b,...), (4,b,...)
    both_box = jnp.concatenate([
        sec14_box[:, None] * x_box[None],
        y_box[:2],
        first_box[:, None] * y_box[2:3],
        first_box[:, None] * y_box[3:4],
    ], axis=0)                                                              # (26, b, kx, ky, kz)
    both = plan.compact_to_rbox(both_box, norm="forward").reshape(26, b, n_r)
    e2_14, t = both[:14], both[14:]                                         # (14, b, n_r), (12, b, n_r)

    kernel = acc.kernel
    if atoms is not None:
        # Gather only sphere points directly from the 4 atom channels (zero (4, b, n_r) gather).
        s = jnp.stack([jnp.take(both[k], atoms.index, axis=1) for k in _PULL_ATOM_CH], axis=0)
        all_c = _on_atoms_gathered(s, waves, atoms).reshape(
            atoms.basis.shape[0], 2, 4, b, atoms.basis.shape[2])
        c, zs = all_c[:, :, 0], all_c[:, :, 1:]
        kernel = kernel + jnp.einsum("adkbr,adbq->karq", zs, c)

    # Direct stride-1 reductions over axis b (zero transposes, zero e1 complex concat copy).
    d0 = jnp.sum(t[0].real * e2_14[4].real + t[0].imag * e2_14[4].imag, axis=0)
    e1_0 = -0.25 * (e2_14[8] + e2_14[11] + e2_14[13])                       # (b, n_r)
    d12_0 = jnp.sum(
        t[1:7].real * e1_0[None].real + t[1:7].imag * e1_0[None].imag,
        axis=1)                                                             # (6, n_r)
    d12_14 = jnp.sum(
        t[1:7, None].real * e2_14[None, 4:8].real + t[1:7, None].imag * e2_14[None, 4:8].imag,
        axis=2)                                                             # (6, 4, n_r)
    d12 = jnp.concatenate([d12_0[:, None, :], d12_14], axis=1)              # (6, 5, n_r)
    d3_14 = jnp.sum(
        t[7:12, None].real * e2_14[None, :].real + t[7:12, None].imag * e2_14[None, :].imag,
        axis=2)                                                             # (5, 14, n_r)
    d3_1 = -0.5 * (d3_14[:, 8] + d3_14[:, 11] + d3_14[:, 13])               # (5, n_r)
    d3 = jnp.concatenate([d3_14[:, :1], d3_1[:, None], d3_14[:, 1:]], axis=1)
    delta = jnp.concatenate([
        d0[None],
        d12.reshape(6 * N_LEFT, n_r),
        d3.reshape(N_LEFT * len(SECOND_POWER), n_r),
    ], axis=0)                                                              # (106, n_r)
    return Pulled(acc.table + delta, kernel)


def pulled_tables(acc: Pulled):
    """``(table (2, N_LEFT, N_ORB, n_r), constant (2, 3, n_r), kernel (2, 3, n_at, r, r))``.

    Entry 0 belongs to ``sum_m Tr[S_m M_m]``, entry 1 to its slope ``sum_m (m+1)
    Tr[S_(m+1) M_m]``.  The slope needs nothing new: the first power has weight 1 for the
    field itself, so a table of ``S_(m+1)`` contains the one it would give with ``M_m``.
    """
    n_r = int(acc.table.shape[1])
    half = jnp.asarray(_HALF)[:, None]
    first = np.asarray(_FIRST)
    t0 = acc.table[0]
    t1 = acc.table[1:1 + N_LEFT]
    base2 = 1 + N_LEFT
    base3 = base2 + N_LEFT * N_LEFT
    t2 = acc.table[base2:base3].reshape(N_LEFT, N_LEFT, n_r)
    t3 = acc.table[base3:].reshape(N_LEFT, len(SECOND_POWER), n_r)
    value = jnp.zeros((N_LEFT, N_ORB, n_r)).at[:, SECOND_POWER].set(t3)
    value = value.at[:, :N_LEFT].add(t2).at[0, :N_LEFT].add(t1).at[0, 0].add(t0)
    slope = jnp.zeros((N_LEFT, N_ORB, n_r)).at[:, :N_LEFT].set(3.0 * half * t3[:, first])
    slope = slope.at[0, :N_LEFT].add(2.0 * t2[1]).at[0, 0].add(t1[1])
    zero = jnp.zeros(n_r)
    constant = -jnp.stack([jnp.stack([t1[1], t2[1, 1], t3[1, first[1]]]),
                           jnp.stack([2.0 * t2[1, 1], 3.0 * t3[1, first[1]], zero])])
    kernel = None
    if acc.kernel is not None:
        k = acc.kernel
        kernel = jnp.stack([k, jnp.stack([2.0 * k[1], 3.0 * k[2], 0.0 * k[0]])])
    return jnp.stack([value, slope]) / n_r, constant / n_r, kernel


# ---------------------------------------------------------------------------
# Two real fields in one complex transform
# ---------------------------------------------------------------------------

def real_rows(f):
    """Orthonormal real coefficients of fields with ``f(-G-2q) = conj f(G)``: ``Re f - Im f``."""
    return f.real - f.imag


def _pair(x):
    """``(2 b, n_G)`` complex rows of real fields to ``b`` complex fields."""
    return x[..., 0::2, :] + 1j * x[..., 1::2, :]


def _unpair(r, partner):
    """The :func:`real_rows` of both fields of every pair, in their old order."""
    m = jnp.take(r, partner, axis=-1)
    a = 0.5 * ((r.real + m.real) - (r.imag - m.imag))
    b = 0.5 * ((r.imag + m.imag) + (r.real - m.real))
    return jnp.stack([a, b], axis=-2).reshape(*r.shape[:-2], 2 * r.shape[-2], r.shape[-1])


def _from_real_rows(row, partner):
    """Reconstruct even complex fields ``F(-G-2q) = conj F(G)`` from :func:`real_rows`."""
    m = jnp.take(row, partner, axis=-1)
    return 0.5 * lax.complex(row + m, m - row)


def _pair_real(h, partner):
    """:func:`_pair` of fields given by their :func:`real_rows`."""
    return _pair(_from_real_rows(h, partner))


# ---------------------------------------------------------------------------
# On the mesh
# ---------------------------------------------------------------------------

def _mirrored(rows, p: int):
    """Rows ``(n, n_G)`` of this rank to all rows of block ``y``: ``(p n, n_G)``."""
    from common.collectives import to_transpose_partner
    return to_transpose_partner(lax.all_gather(rows, "y", axis=0, tiled=True), p)


def _wave_chunks(n_g: int, bytes_per_wave: float) -> tuple:
    """``(width, starts)`` of equal chunks of plane waves bounded by ``<= 256 MiB``."""
    import runtime.tiles as _tiles
    cap = min(int(_tiles.TILE_BYTES), int(_tiles.PJRT_DOUBLE_BUF_BYTES))
    width = _tiles.tile_units(bytes_per_wave, n_g, cap_bytes=cap, balanced=True)
    return width, lax.optimization_barrier(jnp.arange(0, n_g, width))


def _padded(a, width: int):
    """Zeros behind the last axis up to a multiple of ``width``."""
    return jnp.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, -a.shape[-1] % width)])


def _compiled(mesh, fn, in_specs, out_specs, **options):
    from distrib_la import cuda_lhs_jit
    shardings = jax.tree.map(lambda spec: NamedSharding(mesh, spec), out_specs,
                             is_leaf=lambda x: isinstance(x, P))
    return cuda_lhs_jit(mesh, shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs,
                                        check_vma=False), out_shardings=shardings, **options)


def _apply_face_to_wave_rows(mat, rows_padded, starts, width: int, p: int):
    """Apply face matrix ``mat (p*m, p*n)`` across wave chunks of ``rows_padded (n, n_g_pad)``."""
    from lxkit import ordered_psum_scatter
    real_mat_cplx_rows = (not jnp.iscomplexobj(mat)) and jnp.iscomplexobj(rows_padded)

    def one(_, start):
        c = _mirrored(lax.dynamic_slice_in_dim(rows_padded, start, width, axis=-1), p)
        if real_mat_cplx_rows:
            both = mat @ jnp.concatenate([c.real, c.imag], axis=1)
            prod = lax.complex(*jnp.split(both, 2, axis=1))
        else:
            prod = mat @ c
        return None, ordered_psum_scatter(prod, "y", scatter_dimension=0, tiled=True)

    _, out = lax.scan(one, None, starts)
    return jnp.moveaxis(out, 0, 1).reshape(int(mat.shape[0]) // p, -1)


def _even_part(f, partner):
    """Even part ``0.5 * (f + conj f(-G-2q))`` and max relative odd norm across all ranks."""
    mirror = jnp.conj(jnp.take(f, partner, axis=-1))
    odd = jnp.sum(jnp.abs(f - mirror) ** 2, axis=-1)
    size = jnp.sum(jnp.abs(f) ** 2, axis=-1)
    worst = jnp.sqrt(jnp.max(odd / jnp.where(size > 0, size, 1.0)))
    return 0.5 * (f + mirror), lax.pmax(worst, ("x", "y"))


def _compute_field_rows(zeta, h_inv, v, p: int):
    """Local ``shard_map`` body for ``F = v sum_mu zeta_mu (h^-1)^+_(mu nu)``."""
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
    """The part of ``F`` with ``F(-G-2q) = conj F(G)``, and the largest relative odd part of a row.

    Where V is real the odd part is rounding error of ``zeta``, blown up by ``h^-1`` in the
    directions where V is small.  Without it the matrices are the real parts of the complex ones.
    """
    def local(field, partner):
        even, odd = _even_part(field[0], partner)
        return even[None], odd
    return _compiled(mesh, local, (_BY_ROW, P()), (_BY_ROW, P()))


@lru_cache(maxsize=4)
def field_even_real_program(mesh):
    """Fused :func:`field_program` + :func:`even_program` returning ``float64`` :func:`real_rows` and ``odd``."""
    p = int(mesh.shape["x"])

    def local(zeta, h_inv, v, partner):
        even, odd = _even_part(_compute_field_rows(zeta, h_inv, v, p), partner)
        return real_rows(even)[None], odd
    return _compiled(mesh, local, (_BY_ROW, _FACE, P(), P()), (_BY_ROW, P()))


@lru_cache(maxsize=4)
def from_real_rows_program(mesh):
    """Reconstruct even complex ``F`` ``(1, nu, n_G)`` from ``float64`` :func:`real_rows`."""
    return _compiled(mesh, lambda h, partner: _from_real_rows(h[0], partner)[None],
                     (_BY_ROW, P()), _BY_ROW)


#: Peak HBM floor/test-hook and budget-scaled cap for the row super-block buffer ``r_s`` in :func:`moment_program`.
_R_SUPER_TILE_BYTES = 512 << 20
_R_SUPER_TILE_MAX_BYTES = 1 << 30


@lru_cache(maxsize=8)
def _moment_program_legacy(
    mesh, plan, block: int, paired: bool, n_sets: int, with_atoms: bool, r_super_cap: int,
):
    """Legacy replicated R-space ``moment_program`` (backward compatible for existing tests)."""
    import runtime.tiles as _tiles
    p = int(mesh.shape["x"])
    many, count = 2 if paired else 1, 4 * n_sets
    elem_bytes = 8.0 if paired else 16.0
    if int(r_super_cap) < (512 << 20):
        r_cap = min(int(_tiles.TILE_BYTES), int(r_super_cap))
    else:
        scaled = _tiles.static_cap_bytes(
            0.06, floor=int(r_super_cap), ceil=int(_R_SUPER_TILE_MAX_BYTES))
        r_cap = min(int(_tiles.TILE_BYTES), int(scaled))
    hoist_cap = min(int(_tiles.TILE_BYTES), int(_tiles.PJRT_DOUBLE_BUF_BYTES))

    def local(field, waves, sets, atoms):
        f = field[0]
        n, n_g = f.shape
        rows, n_b = many * block, -(-n // (many * block))
        blocks_per_tile = _tiles.tile_units(
            elem_bytes * rows * count * n_g, n_b, cap_bytes=r_cap, balanced=True)
        n_super = -(-n_b // blocks_per_tile)
        r_tile = blocks_per_tile * rows
        width, starts = _wave_chunks(n_g, elem_bytes * p * (r_tile * count + n))
        starts = lax.optimization_barrier(starts)
        is_real_f = paired and not jnp.iscomplexobj(f)
        x = jnp.pad(f, ((0, n_super * r_tile - n), (0, 0))).reshape(n_super * blocks_per_tile,
                                                                     rows, n_g)
        if paired:
            x = _pair_real(x, waves.partner) if is_real_f else _pair(x)
        x_super = x.reshape(n_super, blocks_per_tile, block, n_g)
        left = _padded(f if (is_real_f or not paired) else real_rows(f), width)
        hoist_left = (n_super > 1) and (elem_bytes * p * n * int(left.shape[-1]) <= hoist_cap)
        left_mirrored = _mirrored(left, p) if hoist_left else None
        sec14_box = _scatter_second_14(waves, plan)
        kernels_all = (None if not with_atoms
                       else jnp.concatenate([s.kernel for s in sets], axis=0))
        left_w = _left_weights(waves)

        def right(v):                                               # (rows, set kappa, G)
            r = right_factors(
                v, waves, sets, atoms, plan,
                _sec14_box=sec14_box, _kernels=kernels_all, _left=left_w,
            ).reshape(count, block, n_g)
            r = _unpair(r, waves.partner) if paired else jnp.conj(r)
            return jnp.moveaxis(_padded(r, width), 1, 0)

        def _one_super(x_s):
            r_s = lax.map(right, x_s).reshape(r_tile, count, -1)

            def add(m_acc, start):
                a = lax.dynamic_slice_in_dim(r_s, start, width, axis=-1)
                a = lax.all_gather(a.reshape(-1, width), "y", axis=0, tiled=True)
                if hoist_left:
                    b_m = lax.dynamic_slice_in_dim(left_mirrored, start, width, axis=-1)
                else:
                    b_m = _mirrored(lax.dynamic_slice_in_dim(left, start, width, axis=-1), p)
                return m_acc + a @ b_m.T, None

            m_s, _ = lax.scan(add, jnp.zeros((p * r_tile * count, p * n), left.dtype), starts)
            return jnp.transpose(m_s.reshape(p, r_tile, count, p * n), (2, 0, 1, 3))

        if n_super == 1:
            return _one_super(x_super[0])[:, :, :n, :].reshape(count, p * n, p * n)

        def super_step(m_out, args):
            s_idx, x_s = args
            m_blk = _one_super(x_s)
            return lax.dynamic_update_slice_in_dim(m_out, m_blk, s_idx * r_tile, axis=2), None

        m_init = jnp.zeros((count, p, n_super * r_tile, p * n), left.dtype)
        super_starts = lax.optimization_barrier(jnp.arange(n_super, dtype=jnp.int32))
        m_full, _ = lax.scan(super_step, m_init, (super_starts, x_super))
        return m_full[:, :, :n, :].reshape(count, p * n, p * n)
    rep = P()
    return _compiled(mesh, local, (_BY_ROW, rep, rep, rep), _FACE)


@lru_cache(maxsize=8)
def moment_program(mesh, plan, block: int, paired: bool, n_sets: int, with_atoms: bool):
    """``M_kappa^dagger`` of every orbital set as faces ``(set kappa, nu, mu)``.

    Accepts BOTH legacy replicated R-space :class:`OrbitalSet`/:class:`Atoms` AND Arch P-G
    G-sharded :class:`OrbitalSetG`/:class:`ShardedAtoms` (automatic small-cell ``n_blk == 1``
    collapse and large-cell ISDF ``route_g`` plane-block streaming when ``n_blk > 1``).
    """
    r_super_cap = int(_R_SUPER_TILE_BYTES)
    slab_cap = int(_PLANE_SLAB_BYTES)

    def _dispatch(field, waves, sets, atoms):
        if sets and isinstance(sets[0], OrbitalSetG):
            g_grid = sets[0].g_grid
            alias_free = bool(sets[0].alias_free)
            ax, n_pg, n_blk = choose_plane_blocks(
                g_grid.grid, n_sets, axis=g_grid.axis, cap_bytes=slab_cap)
            atoms_use = atoms
            if with_atoms and isinstance(atoms, ShardedAtoms):
                if n_blk > 1:
                    atoms_use = ensure_atom_slabs(atoms, mesh, n_pg=n_pg, n_blk=n_blk, axis=ax)
                else:
                    atoms_use = ensure_atom_cover(atoms, mesh)
            try:
                n_atoms_i = int(atoms_use.n_atoms) if with_atoms else 0
                rank_a = int(atoms_use.rank) if with_atoms else 0
                fn = _moment_program_pg(
                    mesh, plan, g_grid, int(block), bool(paired), int(n_sets), bool(with_atoms),
                    alias_free, int(n_pg), int(n_blk), n_atoms_i, rank_a, r_super_cap, slab_cap,
                )
                sets_t = tuple((s.theta, s.constant, s.kernel) for s in sets)
                g_tables = sets[0].g_tables
                if not with_atoms:
                    atoms_t = None
                elif n_blk == 1:
                    atoms_t = (atoms_use.index, atoms_use.basis, atoms_use.counts, atoms_use.cover_sharded)
                else:
                    sl = atoms_use.slabs
                    atoms_t = (
                        atoms_use.index, atoms_use.basis, atoms_use.counts,
                        (sl.basis, sl.atom_id, sl.grid_off, sl.s_id, sl.cover),
                    )
                return fn(field, waves, sets_t, g_tables, atoms_t)
            finally:
                if atoms_use is not atoms and isinstance(atoms_use, ShardedAtoms):
                    from common.host_spill import safe_delete
                    if atoms_use.slabs is not None and atoms_use.slabs is not atoms.slabs:
                        safe_delete(*jax.tree.leaves(atoms_use.slabs))
                    if (atoms_use.cover_sharded is not None
                            and atoms_use.cover_sharded is not atoms.cover_sharded):
                        safe_delete(atoms_use.cover_sharded)
        fn_leg = _moment_program_legacy(
            mesh, plan, int(block), bool(paired), int(n_sets), bool(with_atoms), r_super_cap)
        return fn_leg(field, waves, sets, atoms)

    return _dispatch


_ACC = P(("x", "y"))


@lru_cache(maxsize=4)
def empty_pull_program(mesh, n_r: int, atoms_shape):
    """Zero accumulators, one per rank."""
    def local():
        atoms = None if atoms_shape is None else Atoms(
            None, None, jnp.zeros((atoms_shape[0], 1, atoms_shape[1])), None)
        return jax.tree.map(lambda a: a[None], empty_pull(n_r, atoms))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(), out_specs=_ACC, check_vma=False))


@lru_cache(maxsize=8)
def _pull_program_legacy(mesh, plan, block: int, paired: bool, with_atoms: bool):
    """Legacy replicated R-space ``pull_program``."""
    p = int(mesh.shape["x"])
    many = 2 if paired else 1

    def local(acc, field, s, waves, atoms):
        f = field[0]
        n, n_g = f.shape
        rows, n_b = many * block, -(-n // (many * block))
        width, starts = _wave_chunks(n_g, (8.0 if paired else 16.0) * p * n * 5)
        is_real_f = paired and not jnp.iscomplexobj(f)
        left = _padded(f if (is_real_f or not paired) else real_rows(f), width)
        # Hoist conjugation and stack all 4 moments so each wave chunk runs 1 GEMM + 1 collective.
        s_eff = s if paired else jnp.conj(s)
        s_mat = jnp.transpose(s_eff.reshape(4, p, n, p * n), (1, 0, 2, 3)).reshape(
            p * 4 * n, p * n)
        y = _apply_face_to_wave_rows(s_mat, left, starts, width, p).reshape(4, n, -1)[..., :n_g]
        sec14_box = _scatter_second_14(waves, plan)
        first_box = _first_box_from_sec14(sec14_box)

        def cut(a):                                                 # (blocks, ..., rows, n_G)
            a = jnp.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, n_b * rows - n), (0, 0)])
            return jnp.moveaxis(a.reshape(*a.shape[:-2], n_b, rows, n_g), -3, 0)

        def one(carry, args):
            x, yy = args
            if paired:
                x = _pair_real(x, waves.partner) if is_real_f else _pair(x)
                yy = _pair_real(yy, waves.partner)
            return pull_block(
                carry, yy, x, waves, atoms, plan,
                _sec14_box=sec14_box, _first_box=first_box,
            ), None
        out, _ = lax.scan(one, jax.tree.map(lambda a: a[0], acc), (cut(f), cut(y)))
        return jax.tree.map(lambda a: a[None], out)
    rep = P()
    return _compiled(mesh, local, (_ACC, _BY_ROW, _FACE, rep, rep), _ACC, donate_argnums=(0,))


@lru_cache(maxsize=8)
def pull_program(mesh, plan, block: int, paired: bool, with_atoms: bool):
    """Add one q to the per-rank accumulators; ``s`` ``(4, nu, mu)`` are Hermitian faces.

    Accepts BOTH legacy :class:`Pulled`/:class:`Atoms` AND Arch P-G G-sharded
    :class:`PulledG`/:class:`ShardedAtoms`.
    """
    r_super_cap = int(_R_SUPER_TILE_BYTES)
    slab_cap = int(_PLANE_SLAB_BYTES)

    def _dispatch(acc, field, s, waves, atoms):
        if isinstance(acc, PulledG):
            g_grid = acc.g_grid
            ax, n_pg, n_blk = choose_plane_blocks(
                g_grid.grid, 2, axis=g_grid.axis, cap_bytes=slab_cap)
            atoms_use = atoms
            if with_atoms and isinstance(atoms, ShardedAtoms) and n_blk > 1:
                atoms_use = ensure_atom_slabs(atoms, mesh, n_pg=n_pg, n_blk=n_blk, axis=ax)
            try:
                n_atoms_i = int(atoms_use.n_atoms) if with_atoms else 0
                rank_a = int(atoms_use.rank) if with_atoms else 0
                fn = _pull_program_pg(
                    mesh, plan, g_grid, int(block), bool(paired), bool(with_atoms),
                    int(n_pg), int(n_blk), n_atoms_i, rank_a, r_super_cap, slab_cap,
                )
                return fn(acc, field, s, waves, atoms_use)
            finally:
                if (atoms_use is not atoms and isinstance(atoms_use, ShardedAtoms)
                        and atoms_use.slabs is not None and atoms_use.slabs is not atoms.slabs):
                    from common.host_spill import safe_delete
                    safe_delete(*jax.tree.leaves(atoms_use.slabs))
        fn_leg = _pull_program_legacy(mesh, plan, int(block), bool(paired), bool(with_atoms))
        return fn_leg(acc, field, s, waves, atoms)

    return _dispatch


@lru_cache(maxsize=4)
def _sum_pull_program(mesh):
    """In-place donated ``ordered_psum`` of per-rank ``Pulled`` accumulators."""
    from lxkit import ordered_psum

    def local(acc):
        return jax.tree.map(lambda a: ordered_psum(a[0], ("x", "y"))[None], acc)

    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_ACC,), out_specs=P(), check_vma=False),
                   donate_argnums=(0,))


@lru_cache(maxsize=4)
def _tables_from_pull_program(mesh):
    def local(acc):
        return pulled_tables(jax.tree.map(lambda a: a[0], acc))

    return jax.jit(shard_map(local, mesh=mesh, in_specs=(P(),), out_specs=P(), check_vma=False))


@lru_cache(maxsize=4)
def finish_pull_program(mesh):
    """Sum the accumulators over the ranks (donating ``acc``) and form :func:`pulled_tables`."""
    sum_fn = _sum_pull_program(mesh)
    tab_fn = _tables_from_pull_program(mesh)

    def _run(acc):
        from common.host_spill import safe_delete
        summed = sum_fn(acc)
        out = tab_fn(summed)
        safe_delete(*jax.tree.leaves(summed))
        return out

    return _run


@lru_cache(maxsize=8)
def _finish_and_fold_pull_jit(mesh, grid: tuple, has_atoms: bool):
    from common.fft_helpers import SphereBoxPlan
    from lxkit import ordered_psum
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))

    def local(acc, atoms, g_cart, long_waves):
        summed = jax.tree.map(lambda a: ordered_psum(a[0], ("x", "y")), acc)
        table, constant, kernel = pulled_tables(summed)
        return _fold_constant_body(
            table, constant, kernel, atoms, g_cart, long_waves,
            full=full, grid=grid, n_r=n_r, has_atoms=has_atoms,
        )

    rep = P()
    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(_ACC, rep, rep, rep), out_specs=(rep, rep), check_vma=False))


@lru_cache(maxsize=8)
def finish_and_fold_pull_program(mesh, grid: tuple, has_atoms: bool):
    """Fused ``ordered_psum(acc)`` + :func:`pulled_tables` + :func:`fold_constant` in 1 JIT call.

    Consumes and deletes ``acc`` (sharded ``P(('x', 'y'))``).  ``atoms`` (or ``None``),
    ``g_cart`` ``(3, n_r)``, and scalar ``long_waves`` are replicated ``P()``; returns
    replicated ``(table, kernel)`` identical to ``fold_constant(*finish_pull_program(mesh)(acc), ...)``.
    """
    grid_t = tuple(int(n) for n in grid)
    fn = _finish_and_fold_pull_jit(mesh, grid_t, bool(has_atoms))

    def _run(acc, atoms, g_cart, long_waves):
        from common.host_spill import safe_delete
        lw = long_waves if isinstance(long_waves, jax.Array) else np.float64(long_waves)
        out = fn(acc, atoms, g_cart, lw)
        safe_delete(*jax.tree.leaves(acc))
        return out

    return _run


# ===========================================================================
# Arch P-G: G-Space Sharded theta_G / acc_G + Route-G Plane-Block Streaming
#           + Sharded O(N_at / P) Atoms
# ===========================================================================

def _plane_slab_cap_bytes(override: int | None = None) -> int:
    """Budget-scaled plane-block slab cap (honors monkeypatched ``_PLANE_SLAB_BYTES``)."""
    import runtime.tiles as _tiles
    raw = int(_PLANE_SLAB_BYTES if override is None else override)
    if raw < (256 << 20):
        return max(1, min(int(_tiles.TILE_BYTES), raw))
    from .stage_inventory import BAND_TAIL_SLAB_FRAC
    scaled = _tiles.static_cap_bytes(float(BAND_TAIL_SLAB_FRAC), floor=raw, ceil=int(_PLANE_SLAB_MAX_BYTES))
    return max(1, min(int(_tiles.TILE_BYTES), int(scaled)))


def choose_plane_blocks(
    grid,
    n_sets: int,
    *,
    axis: int | None = None,
    cap_bytes: int | None = None,
) -> tuple[int, int, int]:
    """Return ``(axis, n_pg, n_blk)`` for Arch P-G plane-block streaming.

    Collapses automatically to ``n_blk == 1`` on small/medium cells where the full
    expanded ``theta`` slab (``66 * n_sets * n_r * 8`` bytes) fits inside ``cap_bytes``.
    """
    from common.wfn_transforms import _plane_geometry
    from runtime.tiles import tile_units
    grid_t = tuple(int(n) for n in grid)
    ax = int(np.argmax(grid_t)) if axis is None else int(axis)
    n_a, (n_b, n_c), _ = _plane_geometry(grid_t, ax)
    ps = n_b * n_c
    ch = 66 * max(1, int(n_sets))
    cap = _plane_slab_cap_bytes(cap_bytes)
    n_pg = tile_units(8.0 * float(ch) * float(ps), n_a, cap_bytes=cap, balanced=True)
    n_blk = -(-n_a // n_pg)
    return ax, int(n_pg), int(n_blk)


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


class S2ZetaGrid:
    """Column-pair-sharded active G-space grid ``S_{2 zeta}`` for Arch P-G.

    Pure Python/NumPy frozen descriptor (zero ``jax.Array`` fields; safely hashable in
    ``@lru_cache`` JIT keys).  Partitions ``S_{2 zeta}`` across ``mesh_size = P`` ranks by
    conjugate in-plane column pairs ``{(g_b, g_c), (-g_b, -g_c)}`` so every rank's local
    G-slice is 100% closed under 3D inversion ``G <-> -G`` (rank-local Hermitian
    ``real_rows`` arithmetic, rank-local ``42 -> 65`` spectral expansion, rank-local
    ``constant_field_rows`` / ``fold_constant``, and ``1/P`` weak-scaled axial GEMMs).
    """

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

    def __init__(
        self,
        grid: tuple[int, int, int],
        cart: np.ndarray,
        g_int: np.ndarray,
        mesh_size: int,
        *,
        axis: int | None = None,
        is_full_box: bool = False,
    ):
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

        # Reuse isdf.route_g.zeta_plane_tables for canonical cylinder column/axis tables.
        zc, za, _ = zeta_plane_tables(
            g_arr.T[None, :, :],
            np.array([n_2z], dtype=np.int32),
            grid_t,
            ax,
            SimpleNamespace(carrier=n_2z),
        )
        n_col = int(zc.size)
        n_za = int(za.size)
        ga_u = (g_arr[:, ax] % n_a).astype(np.int32)
        gb_u = (g_arr[:, b_ax] % n_b).astype(np.int32)
        gc_u = (g_arr[:, c_ax] % n_c).astype(np.int32)
        col_bc = gb_u * n_c + gc_u

        sup_b = np.unique(gb_u).astype(np.int32)
        sup_c = np.unique(gc_u).astype(np.int32)
        kb, kc = int(sup_b.size), int(sup_c.size)
        b_pos_map = np.full(n_b, -1, dtype=np.int32)
        b_pos_map[sup_b] = np.arange(kb, dtype=np.int32)
        c_pos_map = np.full(n_c, -1, dtype=np.int32)
        c_pos_map[sup_c] = np.arange(kc, dtype=np.int32)
        za_pos_map = np.full(n_a, -1, dtype=np.int32)
        za_pos_map[za] = np.arange(n_za, dtype=np.int32)

        sups_3d = [None, None, None]
        sups_3d[ax] = za
        sups_3d[b_ax] = sup_b
        sups_3d[c_ax] = sup_c
        sphere_plan_2z = SphereBoxPlan.from_supports(grid_t, sups_3d[0], sups_3d[1], sups_3d[2])
        compact_all = sphere_plan_2z.compact_box_index_np(flat_all)

        # Group points by in-plane column using O(N log N) stable argsort.
        order_col = np.argsort(col_bc, kind="stable")
        col_sorted = col_bc[order_col]
        col_breaks = np.flatnonzero(col_sorted[1:] != col_sorted[:-1]) + 1
        col_starts = np.concatenate(([0], col_breaks))
        col_ends = np.concatenate((col_breaks, [n_2z]))
        col_keys = col_sorted[col_starts]
        col_slices = {
            int(ck): order_col[int(st):int(en)]
            for ck, st, en in zip(col_keys, col_starts, col_ends)
        }

        # Partition columns into conjugate pairs {col, -col} so every rank's slice is
        # 100% closed under 3D inversion G <-> -G.
        seen_c: set[int] = set()
        groups: list[tuple[int, list[int]]] = []
        zero_group: list[int] | None = None
        for ck in col_keys:
            c_i = int(ck)
            if c_i in seen_c:
                continue
            cb_i, cc_i = divmod(c_i, n_c)
            neg_c = ((-cb_i) % n_b) * n_c + ((-cc_i) % n_c)
            if neg_c == c_i or neg_c not in col_slices:
                grp = [c_i]
            else:
                grp = [c_i, neg_c] if c_i < neg_c else [neg_c, c_i]
            for m in grp:
                seen_c.add(m)
            if 0 in grp:
                zero_group = grp
            else:
                w = sum(int(col_slices[m].size) for m in grp)
                groups.append((w, grp))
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

        for r in range(p_sz):
            r_cols = rank_cols[r]
            if not r_cols:
                continue
            pts_chunks = [col_slices[c_i] for c_i in r_cols]
            pts_r = np.concatenate(pts_chunks)
            # Ensure G=(0,0,0) sits at slot 0 of rank 0 for O(1) mean/residual access.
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
            c_idx_r = np.array([col_pos_local[int(c_i)] for c_i in col_bc[pts_r]], dtype=np.int32)
            a_idx_r = za_pos_map[ga_u[pts_r]]
            cslots = c_idx_r * n_za + a_idx_r
            cyl_slot_loc_all[r, :m_r] = cslots
            inv_cyl_loc_all[r, cslots] = np.arange(m_r, dtype=np.int32)

        self.grid = grid_t
        self.cart = cart_np
        self.axis = ax
        self.mesh_size = p_sz
        self.is_full_box = bool(is_full_box)
        self.n_a = n_a
        self.n_b = n_b
        self.n_c = n_c
        self.b_ax = b_ax
        self.c_ax = c_ax
        self.n_r = n_r
        self.n_2z = n_2z
        self.n_2z_loc = n_2z_loc
        self.n_2z_pad = n_2z_pad
        self.n_col = n_col
        self.n_col_loc = n_col_loc
        self.n_za = n_za
        self.za = za
        self.sup_b = sup_b
        self.sup_c = sup_c
        self.kb = kb
        self.kc = kc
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
        h.update(cart_np.tobytes())
        h.update(self.za.tobytes())
        h.update(self.sup_b.tobytes())
        h.update(self.sup_c.tobytes())
        h.update(self.col_to_bc_compact.tobytes())
        h.update(self.flat_cell_all.tobytes())
        self.cache_key = (
            grid_t, ax, p_sz, n_2z, n_2z_loc, n_col_loc, n_za, kb, kc, h.hexdigest(),
        )

    def __hash__(self) -> int:
        return hash(self.cache_key)

    def __eq__(self, other) -> bool:
        return isinstance(other, S2ZetaGrid) and self.cache_key == other.cache_key

    @classmethod
    def from_cutoff(
        cls,
        grid,
        cart,
        ecut_zeta_ry: float,
        mesh_size: int,
        *,
        axis: int | None = None,
        long_waves: float = 0.0,
        force_full_box: bool = False,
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
        use_full = bool(force_full_box) or (e_2z * (1.0 + 1.0e-6) >= e_box_strict)
        if use_full:
            ix, iy, iz = np.meshgrid(gx, gy, gz, indexing="ij")
            g_int = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=-1)
            return cls(grid_t, cart_np, g_int, mesh_size, axis=axis, is_full_box=True)
        g2 = np.asarray(fft_box_g2(grid_t, bvec=cart_np, device=False), dtype=np.float64)
        nyq = (
            (2 * np.abs(gx) == grid_t[0])[:, None, None]
            | (2 * np.abs(gy) == grid_t[1])[None, :, None]
            | (2 * np.abs(gz) == grid_t[2])[None, None, :]
        )
        keep = (~nyq) & (g2 <= e_2z * (1.0 + 1.0e-6))
        keep[0, 0, 0] = True
        ix, iy, iz = np.nonzero(keep)
        g_int = np.stack([gx[ix], gy[iy], gz[iz]], axis=-1)
        return cls(grid_t, cart_np, g_int, mesh_size, axis=axis, is_full_box=False)

    @classmethod
    def from_plan(
        cls,
        plan,
        cart,
        mesh_size: int,
        *,
        axis: int | None = None,
        full_box: bool = False,
    ) -> "S2ZetaGrid":
        """Build ``S_{2 zeta}`` covering ``S_plan - S_plan`` (or full box when near boundary)."""
        from vcoul import fft_box_axes
        grid_t = tuple(int(v) for v in plan.fft_grid)
        cart_np = np.asarray(cart, dtype=np.float64).reshape(3, 3)
        gx, gy, gz = (np.rint(a).astype(np.int32) for a in fft_box_axes(grid_t))
        bounds = tuple(2 * int(m) for m in plan.mode_bounds)
        use_full = bool(full_box) or any(bounds[d] >= (grid_t[d] - 1) // 2 for d in range(3))
        if use_full:
            ix, iy, iz = np.meshgrid(gx, gy, gz, indexing="ij")
            g_int = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=-1)
            return cls(grid_t, cart_np, g_int, mesh_size, axis=axis, is_full_box=True)
        keep_axes = [np.abs(ax_g) <= b for ax_g, b in zip((gx, gy, gz), bounds)]
        ix, iy, iz = np.meshgrid(gx[keep_axes[0]], gy[keep_axes[1]], gz[keep_axes[2]], indexing="ij")
        g_int = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=-1)
        return cls(grid_t, cart_np, g_int, mesh_size, axis=axis, is_full_box=False)

    def device_tables(self, mesh) -> S2ZetaDeviceTables:
        """Place per-rank sharded index tables on ``mesh`` (zero collectives, ``O(N_{2z}/P)``)."""
        from common.collectives import device_put_process_local
        if int(mesh.size) != self.mesh_size:
            raise ValueError(
                f"S2ZetaGrid.device_tables: mesh.size={int(mesh.size)} != grid.mesh_size={self.mesh_size}")
        sh_2d = NamedSharding(mesh, _G_SHARD)
        sh_1d = NamedSharding(mesh, _G_SHARD_1D)
        return S2ZetaDeviceTables(
            g_int=device_put_process_local(self.g_int_all, sh_2d),
            compact_cell=device_put_process_local(self.compact_cell_all, sh_1d),
            partner_loc=device_put_process_local(self.partner_loc_all, sh_1d),
            cyl_slot_loc=device_put_process_local(self.cyl_slot_loc_all, sh_1d),
            inv_cyl_loc=device_put_process_local(self.inv_cyl_loc_all, sh_1d),
            valid=device_put_process_local(self.valid_all, sh_1d),
        )


def is_alias_free_wfn_grid(box_index, grid, *, sym=None) -> bool:
    """True iff every ``g_2 - g_1`` of the WFN sphere lies strictly inside the non-Nyquist box.

    When True, the 27 spectral-derivative identities on ``theta`` (reducing ``65 -> 42``
    channels per orbital set) hold identically to machine precision for arbitrary complex
    Bloch ``k`` and triclinic lattices.
    """
    from common.gvec_fft_box import box_cells_to_miller, has_nyquist_cells
    grid_t = tuple(int(v) for v in grid)
    idx = np.asarray(box_index, dtype=np.int32)
    if idx.ndim == 1:
        idx = idx[None, :]
    n_r = int(grid_t[0] * grid_t[1] * grid_t[2])
    sym_mats = None
    if sym is not None:
        raw_s = getattr(sym, "sym_matrices", None)
        if raw_s is not None:
            arr_s = np.asarray(raw_s, dtype=np.int64)
            if arr_s.ndim == 3 and arr_s.shape[1:] == (3, 3):
                sym_mats = arr_s
    for k in range(idx.shape[0]):
        row = idx[k]
        live = (row >= 0) & (row < n_r)
        if not bool(live.any()):
            continue
        live_cells = row[live]
        if has_nyquist_cells(live_cells, grid_t):
            return False
        g_live, _ = box_cells_to_miller(live_cells, grid_t, xp=np)
        spans = np.max(g_live, axis=0) - np.min(g_live, axis=0)
        if any(2 * int(spans[d]) >= grid_t[d] for d in range(3)):
            return False
        if sym_mats is not None:
            for s_mat in sym_mats:
                for g_rot in (g_live @ s_mat, g_live @ s_mat.T):
                    sp_r = np.max(g_rot, axis=0) - np.min(g_rot, axis=0)
                    if any(2 * int(sp_r[d]) >= grid_t[d] for d in range(3)):
                        return False
    return True


def _from_real_rows_axis0(row, partner_loc):
    """Reconstruct complex Hermitian modes ``(n_2z_loc, ...)`` from ``float64`` ``real_rows``."""
    m = jnp.take(row, partner_loc, axis=0)
    return 0.5 * lax.complex(row + m, m - row)


def _real_rows_to_paired_complex(r_loc, partner_loc):
    """Pack ``(n_2z_loc, n_ch)`` real-row fields into ``(n_2z_loc, ceil(n_ch/2))`` complex pairs."""
    n_ch = int(r_loc.shape[-1])
    if n_ch % 2:
        r_loc = jnp.concatenate([r_loc, jnp.zeros((int(r_loc.shape[0]), 1), dtype=r_loc.dtype)], axis=-1)
    re = r_loc[:, 0::2]
    ro = r_loc[:, 1::2]
    me = jnp.take(re, partner_loc, axis=0)
    mo = jnp.take(ro, partner_loc, axis=0)
    return lax.complex(0.5 * (re + me + ro - mo), 0.5 * (-re + me + ro + mo))


def _paired_complex_to_real_rows(z_loc, partner_loc, n_ch: int):
    """Unpack ``(n_2z_loc, n_pairs)`` complex Fourier pairs back to ``(n_2z_loc, n_ch)`` real rows."""
    m = jnp.take(z_loc, partner_loc, axis=0)
    a = 0.5 * ((z_loc.real + m.real) - (z_loc.imag - m.imag))
    b = 0.5 * ((z_loc.imag + m.imag) + (z_loc.real - m.real))
    out = jnp.stack([a, b], axis=-1).reshape(int(z_loc.shape[0]), -1)
    return out[:, :int(n_ch)]


def compress_theta_g_local(th_g_loc, co_g_loc, *, alias_free: bool):
    """Compress rank-local ``(n_2z_loc, 5, 16)`` + ``(n_2z_loc, 3)`` -> ``(theta_comp, co0_g)``.

    Produces ``(n_2z_loc, 42)`` when ``alias_free=True`` else ``(n_2z_loc, 65)``, plus
    ``co0_g (n_2z_loc, 1)``.  Exact in both modes.
    """
    h15 = -0.5 * th_g_loc[:, :, 15]                                     # (n_2z_loc, 5)
    t11 = th_g_loc[:, 1, 1] - co_g_loc[:, 1]
    t15 = th_g_loc[:, 1, 5] - co_g_loc[:, 2]
    co0 = co_g_loc[:, 0:1]

    cols58 = []
    for i in range(N_LEFT):
        for col in range(5, 9):
            cols58.append(t15 if (i == 1 and col == 5) else th_g_loc[:, i, col])

    if not alias_free:
        sym5 = []
        for i in range(N_LEFT):
            for j in range(i, N_LEFT):
                sym5.append(t11 if (i == 1 and j == 1) else th_g_loc[:, i, j])
        cols914 = []
        for i in range(N_LEFT):
            for col in range(9, 15):
                v = th_g_loc[:, i, col]
                if col in (9, 12, 14):
                    v = v + h15[:, i]
                cols914.append(v)
        return jnp.stack([*sym5, *cols58, *cols914], axis=-1), co0

    # Alias-free 42-channel compression (drops 27 spectral-derivative channels, keeps 4 h15 channels).
    d_ab = [
        th_g_loc[:, 2, 2], th_g_loc[:, 2, 3], th_g_loc[:, 2, 4],
        th_g_loc[:, 3, 3], th_g_loc[:, 3, 4], th_g_loc[:, 4, 4],
    ]
    row1_914 = []
    for col in range(9, 15):
        v = th_g_loc[:, 1, col]
        if col in (9, 12, 14):
            v = v + h15[:, 1]
        row1_914.append(v)
    ch42 = [
        th_g_loc[:, 0, 0], th_g_loc[:, 0, 1], t11,
        th_g_loc[:, 1, 2], th_g_loc[:, 1, 3], th_g_loc[:, 1, 4],
        *d_ab, *cols58, *row1_914,
        h15[:, 0], h15[:, 2], h15[:, 3], h15[:, 4],
    ]
    return jnp.stack(ch42, axis=-1), co0


def expand_theta_g_local(
    theta_g_loc,
    co0_g_loc,
    g_cart_loc,
    partner_loc,
    valid_loc,
    *,
    alias_free: bool,
):
    """Expand rank-local ``(n_2z_loc, 42 or 65)`` + ``co0_g (n_2z_loc, 1)`` -> ``(n_2z_loc, 66)``."""
    if not alias_free:
        out = jnp.concatenate([theta_g_loc, co0_g_loc], axis=-1)
        return jnp.where(valid_loc[:, None], out, 0.0)

    r = theta_g_loc
    rn = jnp.take(r, partner_loc, axis=0)
    g3 = (g_cart_loc[:, 0], g_cart_loc[:, 1], g_cart_loc[:, 2])
    c00 = r[:, 0]
    c01 = r[:, 1]
    c0_234 = [-0.5 * g3[a] * rn[:, 0] for a in range(3)]
    c11 = r[:, 2]
    c1_234 = [r[:, 3 + a] for a in range(3)]
    d_ab = [r[:, 6 + p] for p in range(6)]
    cols58 = [r[:, 12 + k] for k in range(20)]

    row0_914 = []
    for p, (a, b) in enumerate(_PAIRS):
        v = -0.5 * g3[a] * g3[b] * c00 - d_ab[p]
        if a == b:
            v = v + r[:, 38]
        row0_914.append(v)

    row1_914 = [r[:, 32 + p] for p in range(6)]

    rows234_914 = []
    for a in range(3):
        for b, c in _PAIRS:
            v = -0.5 * (
                g3[c] * rn[:, 6 + _D_PAIR_IDX[a][b]]
                + g3[b] * rn[:, 6 + _D_PAIR_IDX[a][c]]
                - g3[a] * rn[:, 6 + _D_PAIR_IDX[b][c]]
            )
            if b == c:
                v = v + r[:, 39 + a]
            rows234_914.append(v)

    out = jnp.stack([
        c00, c01, *c0_234, c11, *c1_234, *d_ab,
        *cols58, *row0_914, *row1_914, *rows234_914, co0_g_loc[:, 0],
    ], axis=-1)
    return jnp.where(valid_loc[:, None], out, 0.0)


def constant_field_rows_g_local(
    th_01,
    th_col1,
    th_col5,
    atom_c_g,
    g_cart_loc,
    partner_loc,
    valid_loc,
    long_waves,
):
    """Rank-local G-space ``constant_field_rows`` (0 forward 3D FFTs on ``theta``).

    Inputs are ``float64`` Hermitian ``real_rows`` on ``n_2z_loc``:
    ``th_01 (n_2z_loc,)``, ``th_col1 (n_2z_loc, 5)``, ``th_col5 (n_2z_loc, 5)``,
    and optional ``atom_c_g (n_2z_loc, 3)``.  Returns ``(n_2z_loc, 3)`` ``real_rows``.
    """
    t0 = th_01
    t1 = th_col1
    t2 = th_col5
    if atom_c_g is not None:
        t0 = t0 + atom_c_g[:, 0]
        t1 = t1.at[:, 1].add(atom_c_g[:, 1])
        t2 = t2.at[:, 1].add(atom_c_g[:, 2])
    fields = jnp.concatenate([t0[:, None], t1, t2], axis=1)             # (n_2z_loc, 11)
    g_all = _from_real_rows_axis0(fields, partner_loc)                  # (n_2z_loc, 11) complex128
    q2 = jnp.sum(g_cart_loc * g_cart_loc, axis=1) + 0j
    cf = jnp.stack(
        [q2, jnp.ones_like(q2), *(2j * g_cart_loc[:, a] for a in range(3))], axis=1)
    g_norm = jnp.sqrt(jnp.sum(g_cart_loc * g_cart_loc, axis=1))
    lw = jnp.maximum(jnp.asarray(long_waves, dtype=jnp.float64), jnp.finfo(jnp.float64).tiny)
    w = jnp.cos(0.5 * jnp.pi * jnp.clip((g_norm / lw - 0.7) / 0.3, 0.0, 1.0)) ** 2
    g_out_c = w[:, None] * jnp.stack([
        g_all[:, 0],
        jnp.sum(cf * g_all[:, 1:6], axis=1),
        jnp.sum(cf * g_all[:, 6:11], axis=1),
    ], axis=1)
    g_even = 0.5 * (g_out_c + jnp.conj(jnp.take(g_out_c, partner_loc, axis=0)))
    return jnp.where(valid_loc[:, None], real_rows(g_even), 0.0)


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


_ATOM_SLABS_SPEC = AtomSlabs(
    P(("x", "y"), None, None, None),
    P(("x", "y"), None),
    P(("x", "y"), None, None),
    P(("x", "y"), None, None),
    P(("x", "y"), None, None),
    0, 0, 0, 0, 0, 0, 0,
)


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


def _sharded_atoms_spec(atoms: ShardedAtoms | None):
    if atoms is None:
        return P()
    return ShardedAtoms(
        _AT_SHARD_2D,
        _AT_SHARD_3D,
        _G_SHARD_1D,
        (_G_SHARD if atoms.cover_sharded is not None else None),
        (_ATOM_SLABS_SPEC if atoms.slabs is not None else None),
        atoms.n_atoms, atoms.n_s, atoms.rank, atoms.grid, atoms.axis,
        atoms.n_r_pad, atoms.m_cov_full,
    )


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


def _pad_leading_to_mesh(arr: np.ndarray, p_sz: int, pad_val=0) -> np.ndarray:
    n = int(arr.shape[0])
    n_pad = max(p_sz, -(-n // p_sz) * p_sz)
    if n_pad == n:
        return np.ascontiguousarray(arr)
    out = np.full((n_pad, *arr.shape[1:]), pad_val, dtype=arr.dtype)
    out[:n] = arr
    return out


def build_sharded_atoms(
    index_all,
    basis_own_or_all,
    counts_all,
    mesh,
    *,
    grid: tuple[int, int, int],
    n_atoms: int,
    axis: int | None = None,
    n_blk: int = 1,
    n_pg: int | None = None,
    basis_is_sharded: bool = False,
    cover_host: np.ndarray | None = None,
) -> ShardedAtoms:
    """Construct :class:`ShardedAtoms` sharded ``O(N_at / P)`` across ``mesh``.

    ``basis_own_or_all`` may already be sharded ``(n_at_pad, n_s, r)`` on
    ``P(('x', 'y'), None, None)`` (``basis_is_sharded=True``) or a host/device array of
    shape ``(n_atoms, n_s, r)`` (sliced per-process via ``device_put_process_local``).
    """
    from common.collectives import device_put_process_local
    grid_t = tuple(int(v) for v in grid)
    ax = int(np.argmax(grid_t)) if axis is None else int(axis)
    p_sz = int(mesh.size)
    n_r = int(np.prod(grid_t))
    idx_np = np.asarray(index_all, dtype=np.int32)
    cnt_np = np.asarray(counts_all, dtype=np.int32)
    n_at = int(n_atoms)
    n_s = int(idx_np.shape[1])

    idx_pad = _pad_leading_to_mesh(idx_np[:n_at], p_sz, pad_val=0)
    cnt_pad = _pad_leading_to_mesh(cnt_np[:n_at], p_sz, pad_val=0)
    idx_dev = device_put_process_local(idx_pad, NamedSharding(mesh, _AT_SHARD_2D))
    cnt_dev = device_put_process_local(cnt_pad, NamedSharding(mesh, _G_SHARD_1D))

    if basis_is_sharded:
        basis_dev = basis_own_or_all
        rank = int(basis_dev.shape[2])
    else:
        b_np = np.asarray(basis_own_or_all, dtype=np.float64)[:n_at]
        rank = int(b_np.shape[2])
        b_pad = _pad_leading_to_mesh(b_np, p_sz, pad_val=0.0)
        basis_dev = device_put_process_local(b_pad, NamedSharding(mesh, _AT_SHARD_3D))

    if int(n_blk) <= 1:
        cov_np = (
            cover_table(idx_np[:n_at], cnt_np[:n_at], n_r)
            if cover_host is None else np.asarray(cover_host, dtype=np.int32)
        )
        m_cov = int(cov_np.shape[1])
        cov_pad = _pad_leading_to_mesh(cov_np, p_sz, pad_val=int(idx_pad.shape[0]) * n_s)
        # Remap original sentinel n_at * n_s to padded sentinel n_at_pad * n_s.
        if int(idx_pad.shape[0]) != n_at:
            cov_pad = np.where(cov_pad >= n_at * n_s, int(idx_pad.shape[0]) * n_s, cov_pad)
        cov_dev = device_put_process_local(cov_pad, NamedSharding(mesh, _G_SHARD))
        return ShardedAtoms(
            index=idx_dev, basis=basis_dev, counts=cnt_dev,
            cover_sharded=cov_dev, slabs=None,
            n_atoms=n_at, n_s=n_s, rank=rank, grid=grid_t, axis=ax,
            n_r_pad=int(cov_pad.shape[0]), m_cov_full=m_cov,
        )

    atoms_base = ShardedAtoms(
        index=idx_dev, basis=basis_dev, counts=cnt_dev,
        cover_sharded=None, slabs=None,
        n_atoms=n_at, n_s=n_s, rank=rank, grid=grid_t, axis=ax,
        n_r_pad=0, m_cov_full=0,
    )
    n_a = grid_t[ax]
    n_pg_use = (-(-n_a // int(n_blk))) if n_pg is None else int(n_pg)
    return ensure_atom_slabs(
        atoms_base, mesh, n_pg=n_pg_use, n_blk=int(n_blk), axis=ax,
        index_host=idx_np[:n_at], counts_host=cnt_np[:n_at],
    )


@lru_cache(maxsize=8)
def _pack_atom_slabs_local_program(mesh):
    """Rank-local gather of each rank's own atoms into plane-slab tiles (0 collectives)."""
    def local(basis_own, src_a_loc, src_s_loc, live_loc):
        # basis_own: (n_own, n_s, r); src_a_loc/src_s_loc/live_loc: (K_own, n_blk, M)
        vals = basis_own[src_a_loc, src_s_loc]
        return jnp.where(live_loc[..., None], vals, 0.0)

    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(_AT_SHARD_3D, P(("x", "y"), None, None), P(("x", "y"), None, None), P(("x", "y"), None, None)),
        out_specs=P(("x", "y"), None, None, None),
        check_vma=False,
    ))


@lru_cache(maxsize=8)
def _pack_atom_slabs_a2a_program(mesh, k_own: int, n_blk: int, tile_m: int):
    """Balanced ``all_to_all`` redistribution of atom basis points onto load-balanced plane slabs."""
    from lxkit import all_to_all

    def local(basis_own, send_a, send_s, send_live, recv_idx, recv_live):
        # send_a/send_s/send_live: (1, P, n_msg) per rank -> strip rank-1 axis -> (P, n_msg, r)
        pts = basis_own[send_a[0], send_s[0]]
        pts = jnp.where(send_live[0][..., None], pts, 0.0)
        exchanged = all_to_all(pts, ("x", "y"), split_axis=0, concat_axis=0, tiled=True)
        # exchanged: (P * n_msg, r) -> gather into (k_own, n_blk, tile_m, r)
        flat = exchanged.reshape(-1, int(basis_own.shape[-1]))
        out = jnp.take(flat, recv_idx[0], axis=0, mode="fill", fill_value=0.0)
        return jnp.where(recv_live[0][..., None], out, 0.0).reshape(k_own, n_blk, tile_m, -1)

    p1 = P(("x", "y"), None, None)
    p2 = P(("x", "y"), None)
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(_AT_SHARD_3D, p1, p1, p1, p2, p2),
        out_specs=P(("x", "y"), None, None, None),
        check_vma=False,
    ))


def ensure_atom_slabs(
    atoms: ShardedAtoms,
    mesh,
    *,
    n_pg: int,
    n_blk: int,
    axis: int,
    index_host: np.ndarray | None = None,
    counts_host: np.ndarray | None = None,
) -> ShardedAtoms:
    """Ensure ``atoms.slabs`` is packed for ``(n_blk, n_pg, axis)`` (no-op if already matching)."""
    if (atoms.slabs is not None
            and atoms.slabs.n_blk == int(n_blk)
            and atoms.slabs.n_pg == int(n_pg)
            and atoms.slabs.axis == int(axis)):
        return atoms

    from common.collectives import device_put_process_local, gather_to_host
    from common.wfn_transforms import _plane_geometry, plane_split

    p_sz = int(mesh.size)
    grid_t = atoms.grid
    ax = int(axis)
    n_a, (n_b, n_c), _ = _plane_geometry(grid_t, ax)
    ps = n_b * n_c
    slab_grid_size = int(n_pg) * ps
    n_at = int(atoms.n_atoms)
    n_s = int(atoms.n_s)
    n_at_pad = int(atoms.basis.shape[0])
    n_own = n_at_pad // p_sz
    tile_m = min(_ATOM_SLAB_TILE_M, max(1, n_s))

    if index_host is None:
        idx_h = np.asarray(gather_to_host(atoms.index), dtype=np.int32)[:n_at]
    else:
        idx_h = np.asarray(index_host, dtype=np.int32)[:n_at]
    if counts_host is None:
        cnt_h = np.asarray(gather_to_host(atoms.counts), dtype=np.int32)[:n_at]
    else:
        cnt_h = np.asarray(counts_host, dtype=np.int32)[:n_at]

    # Partition each atom's live sphere points into (slab p, same-atom tiles of width tile_m).
    # Each tile record: (owner_rank, a_id, s_ids_arr, off_arr)
    tiles_per_slab: list[list[tuple[int, int, np.ndarray, np.ndarray]]] = [[] for _ in range(int(n_blk))]
    owner_counts = np.zeros((p_sz, int(n_blk)), dtype=np.int32)
    for a in range(n_at):
        c_a = int(cnt_h[a])
        if c_a <= 0:
            continue
        pts_a = idx_h[a, :c_a]
        coord_a, inp_a = plane_split(pts_a, grid_t, ax)
        p_arr = coord_a // int(n_pg)
        off_arr = (coord_a - p_arr * int(n_pg)) * ps + inp_a
        own_r = a // n_own
        for p_i in np.unique(p_arr):
            p_int = int(p_i)
            mask = p_arr == p_int
            s_sub = np.flatnonzero(mask).astype(np.int32)
            o_sub = off_arr[mask].astype(np.int32)
            for t0 in range(0, s_sub.size, tile_m):
                t1 = min(t0 + tile_m, s_sub.size)
                tiles_per_slab[p_int].append((own_r, a, s_sub[t0:t1], o_sub[t0:t1]))
                owner_counts[own_r, p_int] += 1

    max_total_tiles = max((len(t) for t in tiles_per_slab), default=0)
    k_balanced = max(1, -(-max_total_tiles // p_sz))
    k_local_max = max(1, int(owner_counts.max(initial=0)))
    use_local = (p_sz == 1) or (k_local_max <= max(2, 2 * k_balanced))

    k_own = k_local_max if use_local else k_balanced
    atom_id_np = np.full((p_sz, k_own, int(n_blk)), n_at, dtype=np.int32)
    grid_off_np = np.full((p_sz, k_own, int(n_blk), tile_m), slab_grid_size, dtype=np.int32)
    s_id_np = np.zeros((p_sz, k_own, int(n_blk), tile_m), dtype=np.int32)
    live_np = np.zeros((p_sz, k_own, int(n_blk), tile_m), dtype=bool)
    src_atom_global = np.zeros((p_sz, k_own, int(n_blk), tile_m), dtype=np.int32)

    if use_local:
        for p_i in range(int(n_blk)):
            curs = [0] * p_sz
            for own_r, a, s_sub, o_sub in tiles_per_slab[p_i]:
                k = curs[own_r]
                curs[own_r] = k + 1
                m = int(s_sub.size)
                atom_id_np[own_r, k, p_i] = a
                grid_off_np[own_r, k, p_i, :m] = o_sub
                s_id_np[own_r, k, p_i, :m] = s_sub
                live_np[own_r, k, p_i, :m] = True
                src_atom_global[own_r, k, p_i, :m] = a - own_r * n_own
        src_a_dev = device_put_process_local(
            src_atom_global.reshape(p_sz * k_own, int(n_blk), tile_m),
            NamedSharding(mesh, P(("x", "y"), None, None)),
        )
        src_s_dev = device_put_process_local(
            s_id_np.reshape(p_sz * k_own, int(n_blk), tile_m),
            NamedSharding(mesh, P(("x", "y"), None, None)),
        )
        live_dev = device_put_process_local(
            live_np.reshape(p_sz * k_own, int(n_blk), tile_m),
            NamedSharding(mesh, P(("x", "y"), None, None)),
        )
        slab_basis_dev = _pack_atom_slabs_local_program(mesh)(
            atoms.basis, src_a_dev, src_s_dev, live_dev)
    else:
        # Perfectly balanced round-robin assignment across P ranks + 1 all_to_all.
        send_lists: list[list[list[tuple[int, int]]]] = [[[] for _ in range(p_sz)] for _ in range(p_sz)]
        recv_src: list[list[tuple[int, int, int, int, int]]] = [[] for _ in range(p_sz)]
        for p_i in range(int(n_blk)):
            for t_idx, (own_r, a, s_sub, o_sub) in enumerate(tiles_per_slab[p_i]):
                dest_r = t_idx % p_sz
                k = t_idx // p_sz
                m = int(s_sub.size)
                atom_id_np[dest_r, k, p_i] = a
                grid_off_np[dest_r, k, p_i, :m] = o_sub
                s_id_np[dest_r, k, p_i, :m] = s_sub
                live_np[dest_r, k, p_i, :m] = True
                a_loc = a - own_r * n_own
                for j in range(m):
                    pos = len(send_lists[own_r][dest_r])
                    send_lists[own_r][dest_r].append((a_loc, int(s_sub[j])))
                    recv_src[dest_r].append((own_r, pos, k, p_i, j))
        n_msg = max(1, max(len(send_lists[r1][r2]) for r1 in range(p_sz) for r2 in range(p_sz)))
        send_a = np.zeros((p_sz, p_sz, n_msg), dtype=np.int32)
        send_s = np.zeros((p_sz, p_sz, n_msg), dtype=np.int32)
        send_live = np.zeros((p_sz, p_sz, n_msg), dtype=bool)
        for r1 in range(p_sz):
            for r2 in range(p_sz):
                for idx_m, (a_l, s_l) in enumerate(send_lists[r1][r2]):
                    send_a[r1, r2, idx_m] = a_l
                    send_s[r1, r2, idx_m] = s_l
                    send_live[r1, r2, idx_m] = True
        recv_idx = np.full((p_sz, k_own * int(n_blk) * tile_m), p_sz * n_msg, dtype=np.int32)
        recv_live = np.zeros((p_sz, k_own * int(n_blk) * tile_m), dtype=bool)
        for dest_r in range(p_sz):
            for own_r, pos, k, p_i, j in recv_src[dest_r]:
                flat_dst = (k * int(n_blk) + p_i) * tile_m + j
                recv_idx[dest_r, flat_dst] = own_r * n_msg + pos
                recv_live[dest_r, flat_dst] = True
        p1 = NamedSharding(mesh, P(("x", "y"), None, None))
        p2 = NamedSharding(mesh, P(("x", "y"), None))
        slab_basis_dev = _pack_atom_slabs_a2a_program(mesh, k_own, int(n_blk), tile_m)(
            atoms.basis,
            device_put_process_local(send_a, p1),
            device_put_process_local(send_s, p1),
            device_put_process_local(send_live, p1),
            device_put_process_local(recv_idx, p2),
            device_put_process_local(recv_live, p2),
        )

    # Build deterministic slab-local cover tables (sharded P(('x','y'), None, None) across grid_off).
    k_tot = p_sz * k_own
    sentinel_slot = k_tot * tile_m
    cov_list = []
    max_mc = 1
    for p_i in range(int(n_blk)):
        offs_p = grid_off_np[:, :, p_i, :].reshape(k_tot, tile_m)
        live_p = live_np[:, :, p_i, :].reshape(k_tot, tile_m)
        cnts_p = live_p.sum(axis=1).astype(np.int32)
        cov_p = cover_table(offs_p, cnts_p, slab_grid_size)
        max_mc = max(max_mc, int(cov_p.shape[1]))
        cov_list.append(cov_p)
    slab_grid_pad = max(p_sz, -(-slab_grid_size // p_sz) * p_sz)
    cov_all = np.full((slab_grid_pad, int(n_blk), max_mc), sentinel_slot, dtype=np.int32)
    for p_i, cov_p in enumerate(cov_list):
        cov_all[:slab_grid_size, p_i, :cov_p.shape[1]] = cov_p

    slabs = AtomSlabs(
        basis=slab_basis_dev,
        atom_id=device_put_process_local(
            atom_id_np.reshape(k_tot, int(n_blk)), NamedSharding(mesh, P(("x", "y"), None))),
        grid_off=device_put_process_local(
            grid_off_np.reshape(k_tot, int(n_blk), tile_m),
            NamedSharding(mesh, P(("x", "y"), None, None))),
        s_id=device_put_process_local(
            s_id_np.reshape(k_tot, int(n_blk), tile_m),
            NamedSharding(mesh, P(("x", "y"), None, None))),
        cover=device_put_process_local(
            cov_all, NamedSharding(mesh, P(("x", "y"), None, None))),
        n_blk=int(n_blk), n_pg=int(n_pg), axis=ax,
        tile_m=tile_m, n_tiles_own=k_own,
        slab_grid_size=slab_grid_size, m_cov=max_mc,
    )
    return ShardedAtoms(
        index=atoms.index, basis=atoms.basis, counts=atoms.counts,
        cover_sharded=atoms.cover_sharded, slabs=slabs,
        n_atoms=atoms.n_atoms, n_s=atoms.n_s, rank=atoms.rank,
        grid=atoms.grid, axis=ax, n_r_pad=atoms.n_r_pad, m_cov_full=atoms.m_cov_full,
    )


def ensure_atom_cover(
    atoms: ShardedAtoms,
    mesh,
    *,
    index_host: np.ndarray | None = None,
    counts_host: np.ndarray | None = None,
) -> ShardedAtoms:
    """Ensure ``atoms.cover_sharded`` is populated for the ``n_blk == 1`` small-cell path."""
    if atoms.cover_sharded is not None:
        return atoms
    from common.collectives import device_put_process_local, gather_to_host
    p_sz = int(mesh.size)
    n_at = int(atoms.n_atoms)
    n_s = int(atoms.n_s)
    n_at_pad = int(atoms.basis.shape[0])
    n_r = int(np.prod(atoms.grid))
    idx_h = (np.asarray(gather_to_host(atoms.index), dtype=np.int32)[:n_at]
             if index_host is None else np.asarray(index_host, dtype=np.int32)[:n_at])
    cnt_h = (np.asarray(gather_to_host(atoms.counts), dtype=np.int32)[:n_at]
             if counts_host is None else np.asarray(counts_host, dtype=np.int32)[:n_at])
    cov_np = cover_table(idx_h, cnt_h, n_r)
    m_cov = int(cov_np.shape[1])
    cov_pad = _pad_leading_to_mesh(cov_np, p_sz, pad_val=n_at_pad * n_s)
    if n_at_pad != n_at:
        cov_pad = np.where(cov_pad >= n_at * n_s, n_at_pad * n_s, cov_pad)
    cov_dev = device_put_process_local(cov_pad, NamedSharding(mesh, _G_SHARD))
    return ShardedAtoms(
        index=atoms.index, basis=atoms.basis, counts=atoms.counts,
        cover_sharded=cov_dev, slabs=atoms.slabs,
        n_atoms=atoms.n_atoms, n_s=atoms.n_s, rank=atoms.rank,
        grid=atoms.grid, axis=atoms.axis,
        n_r_pad=int(cov_pad.shape[0]), m_cov_full=m_cov,
    )


@lru_cache(maxsize=8)
def expand_orbital_set_g_to_rbox_program(mesh, g_grid: S2ZetaGrid, alias_free: bool):
    """Expand one :class:`OrbitalSetG` to dense ``(66, n_r)`` real space (diagnostics/tests)."""
    plan_2z = g_grid.sphere_plan_2z
    n_r = g_grid.n_r
    cart_j = np.asarray(g_grid.cart, dtype=np.float64)

    def local(theta_g, co0_g, g_tables):
        g_cart = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(cart_j)
        t66 = expand_theta_g_local(
            theta_g, co0_g, g_cart, g_tables.partner_loc, g_tables.valid, alias_free=alias_free)
        z_loc = _real_rows_to_paired_complex(t66, g_tables.partner_loc)   # (n_2z_loc, 33)
        z_all = lax.all_gather(z_loc, ("x", "y"), axis=0, tiled=True)     # (n_2z_pad, 33)
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        box = plan_2z.scatter_to_compact(jnp.swapaxes(z_all, 0, 1), cell_all, compact_index=True)
        r_cplx = plan_2z.compact_to_rbox(box, norm="forward").reshape(33, n_r)
        return jnp.stack([r_cplx.real, r_cplx.imag], axis=1).reshape(66, n_r)

    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(_G_SHARD, _G_SHARD, _G_TABLES_SPEC),
        out_specs=P(), check_vma=False,
    ))


@lru_cache(maxsize=8)
def _compress_rbox_theta_to_sets_g_program(
    mesh,
    g_grid: S2ZetaGrid,
    n_sets: int,
    has_atoms: bool,
    alias_free: bool,
    n_atoms: int,
):
    """Transform R-space ``theta (n_sets, 5, 16, n_r)`` + sharded atoms/kernels -> :class:`OrbitalSetG`s.

    Computes ``constant_field_rows`` in G-space (0 forward FFTs on ``theta`` after its single
    2-for-1 transform into ``S_{2 zeta}``) and returns sharded ``(theta_comp, co0_g)`` per set
    plus ``local_res`` scalar from ``G=0``.
    """
    from lxkit import ordered_psum_scatter
    plan_2z = g_grid.sphere_plan_2z
    grid_t = g_grid.grid
    n_r = g_grid.n_r
    p_y = int(mesh.shape["y"])
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)

    def local(theta_r, kernels_own, atoms_t, g_tables, long_waves):
        # theta_r: (n_sets, 5, 16, n_r) replicated; stream 8-channel chunks -> paired 3D FFT -> scatter G.
        flat_r = theta_r.reshape(n_sets * N_LEFT * N_ORB, n_r)
        n_tot = int(flat_r.shape[0])                                    # n_sets * 80 (even!)
        ch_blk = 8
        n_ch_blk = -(-n_tot // ch_blk)
        pad_ch = n_ch_blk * ch_blk - n_tot
        if pad_ch:
            flat_r = jnp.pad(flat_r, ((0, pad_ch), (0, 0)))
        flat_chunks = flat_r.reshape(n_ch_blk, ch_blk, n_r)
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)

        def _fft_chunk(_, blk):
            # blk: (ch_blk, n_r) -> pack 2-for-1 into (ch_blk//2, *grid) complex
            cplx = lax.complex(blk[0::2], blk[1::2]).reshape(ch_blk // 2, *grid_t)
            g_box = plan_2z.rbox_to_compact(cplx, norm="forward")
            g_all = jnp.swapaxes(
                plan_2z.gather_from_compact(g_box, cell_all, compact_index=True), 0, 1)
            # Local rank slice: every rank holds identical theta_r -> pick own slice (0 collectives!).
            r_idx = lax.axis_index("x") * p_y + lax.axis_index("y")
            g_loc = lax.dynamic_slice_in_dim(g_all, r_idx * g_grid.n_2z_loc, g_grid.n_2z_loc, axis=0)
            return None, _paired_complex_to_real_rows(g_loc, g_tables.partner_loc, ch_blk)

        _, th_g_chunks = lax.scan(_fft_chunk, None, flat_chunks)        # (n_ch_blk, n_2z_loc, ch_blk)
        th_g = jnp.transpose(th_g_chunks, (1, 0, 2)).reshape(g_grid.n_2z_loc, -1)[:, :n_tot]
        th_g = th_g.reshape(g_grid.n_2z_loc, n_sets, N_LEFT, N_ORB)

        atom_c_g_all = None
        if has_atoms:
            idx_own, bas_own, cnt_own = atoms_t
            # Compute atom_c locally on each rank's own atoms -> paired 3D FFT -> ordered_psum_scatter!
            one_own = jnp.sum(bas_own, axis=1)                          # (n_own, r)
            # kernels_own: (n_own, n_sets, 3, r, r)
            sp_own = jnp.einsum("asr,aekrq,aq->ekas", bas_own, kernels_own, one_own)
            # Deterministic scatter of own atoms' spheres into (n_sets * 3, n_r)
            sp_flat = (n_r * sp_own).reshape(n_sets * 3, int(idx_own.shape[0]), int(idx_own.shape[1]))
            s_arange = jnp.arange(int(idx_own.shape[1]), dtype=jnp.int32)

            def _add_atom(buf, a_i):
                idx_a = jnp.where(s_arange < cnt_own[a_i], idx_own[a_i], jnp.int32(n_r))
                return buf.at[:, idx_a].add(sp_flat[:, a_i, :], mode="drop", unique_indices=True), None

            atom_r, _ = lax.scan(
                _add_atom,
                jnp.zeros((n_sets * 3, n_r), dtype=jnp.float64),
                lax.optimization_barrier(jnp.arange(int(idx_own.shape[0]), dtype=jnp.int32)),
            )
            n_ac = n_sets * 3
            if n_ac % 2:
                atom_r = jnp.concatenate([atom_r, jnp.zeros((1, n_r), dtype=jnp.float64)], axis=0)
            ac_cplx = lax.complex(atom_r[0::2], atom_r[1::2]).reshape(-1, *grid_t)
            ac_box = plan_2z.rbox_to_compact(ac_cplx, norm="forward")
            ac_all = jnp.swapaxes(
                plan_2z.gather_from_compact(ac_box, cell_all, compact_index=True), 0, 1)
            ac_loc = ordered_psum_scatter(ac_all, ("x", "y"), scatter_dimension=0, tiled=True)
            atom_c_g_all = _paired_complex_to_real_rows(
                ac_loc, g_tables.partner_loc, n_ac).reshape(g_grid.n_2z_loc, n_sets, 3)

        g_cart = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(cart_np)
        thetas_out = []
        co0s_out = []
        for s_i in range(n_sets):
            ac_s = None if atom_c_g_all is None else atom_c_g_all[:, s_i]
            co_g = constant_field_rows_g_local(
                th_g[:, s_i, 0, 1], th_g[:, s_i, :, 1], th_g[:, s_i, :, 5],
                ac_s, g_cart, g_tables.partner_loc, g_tables.valid, long_waves,
            )
            tc, c0 = compress_theta_g_local(th_g[:, s_i], co_g, alias_free=alias_free)
            thetas_out.append(tc)
            co0s_out.append(c0)
        return tuple(thetas_out), tuple(co0s_out)

    k_spec = P(("x", "y"), None, None, None, None) if has_atoms else P()
    at_spec = (_AT_SHARD_2D, _AT_SHARD_3D, _G_SHARD_1D) if has_atoms else P()
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(P(), k_spec, at_spec, _G_TABLES_SPEC, P()),
        out_specs=((_G_SHARD,) * n_sets, (_G_SHARD,) * n_sets),
        check_vma=False,
    ))


@lru_cache(maxsize=8)
def _compress_g_theta_to_sets_g_program(
    mesh,
    g_grid: S2ZetaGrid,
    n_sets: int,
    has_atoms: bool,
    alias_free: bool,
    n_atoms: int,
):
    """Build compressed :class:`OrbitalSetG`s directly from already-sharded G-space ``theta_g``."""
    from lxkit import ordered_psum_scatter
    plan_2z = g_grid.sphere_plan_2z
    grid_t = g_grid.grid
    n_r = g_grid.n_r
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)

    def local(th_g, kernels_own, atoms_t, g_tables, long_waves):
        # th_g: (n_2z_loc, n_sets, 5, 16) float64 real_rows
        atom_c_g_all = None
        if has_atoms:
            idx_own, bas_own, cnt_own = atoms_t
            cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
            one_own = jnp.sum(bas_own, axis=1)
            sp_own = jnp.einsum("asr,aekrq,aq->ekas", bas_own, kernels_own, one_own)
            sp_flat = (n_r * sp_own).reshape(n_sets * 3, int(idx_own.shape[0]), int(idx_own.shape[1]))
            s_arange = jnp.arange(int(idx_own.shape[1]), dtype=jnp.int32)

            def _add_atom(buf, a_i):
                idx_a = jnp.where(s_arange < cnt_own[a_i], idx_own[a_i], jnp.int32(n_r))
                return buf.at[:, idx_a].add(sp_flat[:, a_i, :], mode="drop", unique_indices=True), None

            atom_r, _ = lax.scan(
                _add_atom,
                jnp.zeros((n_sets * 3, n_r), dtype=jnp.float64),
                lax.optimization_barrier(jnp.arange(int(idx_own.shape[0]), dtype=jnp.int32)),
            )
            n_ac = n_sets * 3
            if n_ac % 2:
                atom_r = jnp.concatenate([atom_r, jnp.zeros((1, n_r), dtype=jnp.float64)], axis=0)
            ac_cplx = lax.complex(atom_r[0::2], atom_r[1::2]).reshape(-1, *grid_t)
            ac_box = plan_2z.rbox_to_compact(ac_cplx, norm="forward")
            ac_all = jnp.swapaxes(
                plan_2z.gather_from_compact(ac_box, cell_all, compact_index=True), 0, 1)
            ac_loc = ordered_psum_scatter(ac_all, ("x", "y"), scatter_dimension=0, tiled=True)
            atom_c_g_all = _paired_complex_to_real_rows(
                ac_loc, g_tables.partner_loc, n_ac).reshape(g_grid.n_2z_loc, n_sets, 3)

        g_cart = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(cart_np)
        thetas_out = []
        co0s_out = []
        for s_i in range(n_sets):
            ac_s = None if atom_c_g_all is None else atom_c_g_all[:, s_i]
            co_g = constant_field_rows_g_local(
                th_g[:, s_i, 0, 1], th_g[:, s_i, :, 1], th_g[:, s_i, :, 5],
                ac_s, g_cart, g_tables.partner_loc, g_tables.valid, long_waves,
            )
            tc, c0 = compress_theta_g_local(th_g[:, s_i], co_g, alias_free=alias_free)
            thetas_out.append(tc)
            co0s_out.append(c0)
        return tuple(thetas_out), tuple(co0s_out)

    k_spec = P(("x", "y"), None, None, None, None) if has_atoms else P()
    at_spec = (_AT_SHARD_2D, _AT_SHARD_3D, _G_SHARD_1D) if has_atoms else P()
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(P(("x", "y"), None, None, None), k_spec, at_spec, _G_TABLES_SPEC, P()),
        out_specs=((_G_SHARD,) * n_sets, (_G_SHARD,) * n_sets),
        check_vma=False,
    ))


def build_orbital_sets_g(
    theta_r_or_g,
    kernels_own_or_all,
    atoms: ShardedAtoms | None,
    g_grid: S2ZetaGrid,
    g_tables: S2ZetaDeviceTables,
    *,
    mesh,
    long_waves: float,
    alias_free: bool = False,
    theta_is_g: bool = False,
    kernels_sharded: bool = False,
) -> list[OrbitalSetG]:
    """Build Arch P-G :class:`OrbitalSetG` list with sharded ``theta_G`` and ``kernel``.

    ``theta_r_or_g`` is either replicated R-space ``(n_sets, 5, 16, n_r)`` (``theta_is_g=False``)
    or already-sharded G-space ``(n_2z_pad, n_sets, 5, 16)`` (``theta_is_g=True``).
    ``kernels_own_or_all`` is ``None`` when ``atoms is None``, else ``(n_sets, 3, n_at, r, r)``
    (or ``(n_at_pad, n_sets, 3, r, r)`` when ``kernels_sharded=True``).
    """
    from common.collectives import device_put_process_local, device_put_process_local_cached
    rep = NamedSharding(mesh, P())
    n_sets = int(theta_r_or_g.shape[1] if theta_is_g else theta_r_or_g.shape[0])
    has_atoms = atoms is not None
    p_sz = int(mesh.size)
    lw_rep = device_put_process_local_cached(np.float64(long_waves), rep)

    k_sh = None
    k_per_set: list[jax.Array | None] = [None] * n_sets
    if has_atoms:
        if kernels_sharded:
            k_sh = kernels_own_or_all                                   # (n_at_pad, n_sets, 3, r, r)
        else:
            k_np = np.asarray(kernels_own_or_all, dtype=np.float64)     # (n_sets, 3, n_at, r, r)
            k_a = np.ascontiguousarray(np.moveaxis(k_np, 2, 0))         # (n_at, n_sets, 3, r, r)
            k_pad = _pad_leading_to_mesh(k_a, p_sz, pad_val=0.0)
            k_sh = device_put_process_local(
                k_pad, NamedSharding(mesh, P(("x", "y"), None, None, None, None)))
        k_per_set = [k_sh[:, s_i] for s_i in range(n_sets)]

    atoms_t = None if not has_atoms else (atoms.index, atoms.basis, atoms.counts)
    if theta_is_g:
        prog = _compress_g_theta_to_sets_g_program(
            mesh, g_grid, n_sets, has_atoms, bool(alias_free),
            0 if not has_atoms else atoms.n_atoms,
        )
        thetas_g, co0s_g = prog(theta_r_or_g, k_sh, atoms_t, g_tables, lw_rep)
    else:
        theta_rep = (
            theta_r_or_g
            if (isinstance(theta_r_or_g, jax.Array)
                and getattr(getattr(theta_r_or_g, "sharding", None), "mesh", None) == mesh
                and getattr(getattr(theta_r_or_g, "sharding", None), "spec", None) == P())
            else device_put_process_local(np.asarray(theta_r_or_g, dtype=np.float64), rep)
        )
        prog = _compress_rbox_theta_to_sets_g_program(
            mesh, g_grid, n_sets, has_atoms, bool(alias_free),
            0 if not has_atoms else atoms.n_atoms,
        )
        thetas_g, co0s_g = prog(theta_rep, k_sh, atoms_t, g_tables, lw_rep)

    return [
        OrbitalSetG(
            theta=thetas_g[s_i],
            constant=co0s_g[s_i],
            kernel=k_per_set[s_i],
            g_tables=g_tables,
            g_grid=g_grid,
            alias_free=bool(alias_free),
        )
        for s_i in range(n_sets)
    ]


# ---------------------------------------------------------------------------
# Plane-block streaming math helpers (5-ch axial polynomial + 8-ch left fold)
# ---------------------------------------------------------------------------

def _axis_perm(axis: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Forward permutation ``(x,y,z) -> (a,b,c)`` and inverse ``(a,b,c) -> (x,y,z)``."""
    if axis == 0:
        return (0, 1, 2), (0, 1, 2)
    if axis == 1:
        return (1, 0, 2), (1, 0, 2)
    return (2, 0, 1), (1, 2, 0)


def _axial_dft_matrices(
    sup_a: np.ndarray,
    signed_a: np.ndarray,
    n_a: int,
    n_blk: int,
    n_pg: int,
    *,
    max_inv_deg: int = 4,
    max_fwd_deg: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact reduced-phase axial DFT matrices ``(E_inv_poly, E_fwd_poly)`` with ``a < n_a`` mask."""
    n_p_tot = int(n_blk) * int(n_pg)
    a_idx = np.arange(n_p_tot, dtype=np.int64)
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
    k_cart = (0.5j * waves.second[6:9]).real                            # (3, n_G)
    v = jnp.asarray(cart_np[axis], dtype=jnp.float64)                   # (3,)
    v_bc = [jnp.broadcast_to(v[mu], (kb, kc)) for mu in range(3)]
    k_perp_slot = k_cart - v[:, None] * ga_signed[None, :]              # (3, n_G)
    bc_flat = jnp.where(live, cb * kc + cc, jnp.int32(kb * kc))
    u = jnp.zeros((3, kb * kc), dtype=jnp.float64).at[:, bc_flat].set(
        k_perp_slot, mode="drop").reshape(3, kb, kc)

    a0 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
    a1 = 2.0 * (u[0] * v[0] + u[1] * v[1] + u[2] * v[2])
    a2 = jnp.broadcast_to(v[0] * v[0] + v[1] * v[1] + v[2] * v[2], (kb, kc))
    z = jnp.zeros((kb, kc), dtype=jnp.complex128)
    one = jnp.ones((kb, kc), dtype=jnp.complex128)

    p_sec_rows = [
        jnp.stack([a0 * a0 + 0j, 2.0 * a0 * a1 + 0j, a1 * a1 + 2.0 * a0 * a2 + 0j,
                   2.0 * a1 * a2 + 0j, a2 * a2 + 0j], axis=0),
    ]
    for mu in range(3):
        p_sec_rows.append(jnp.stack([
            -4j * a0 * u[mu],
            -4j * (a0 * v_bc[mu] + a1 * u[mu]),
            -4j * (a1 * v_bc[mu] + a2 * u[mu]),
            -4j * a2 * v_bc[mu],
            z,
        ], axis=0))
    p_sec_rows.append(jnp.stack([one, z, z, z, z], axis=0))
    for mu in range(3):
        p_sec_rows.append(jnp.stack([-2j * u[mu], -2j * v_bc[mu], z, z, z], axis=0))
    for mu, nu in _PAIRS:
        fac = -4.0 if mu == nu else -8.0
        p_sec_rows.append(jnp.stack([
            fac * u[mu] * u[nu] + 0j,
            fac * (u[mu] * v_bc[nu] + v_bc[mu] * u[nu]) + 0j,
            fac * v_bc[mu] * v_bc[nu] + 0j,
            z, z,
        ], axis=0))
    p_sec = jnp.stack(p_sec_rows, axis=0)                               # (14, 5, kb, kc)

    p_first = jnp.stack([
        jnp.stack([a0 + 0j, a1 + 0j, a2 + 0j], axis=0),
        jnp.stack([one, z, z], axis=0),
        *(jnp.stack([-2j * u[mu], -2j * v_bc[mu], z], axis=0) for mu in range(3)),
    ], axis=0)                                                          # (5, 3, kb, kc)

    p_left = jnp.stack([
        jnp.stack([a0 + 0j, one, 2j * u[0], 2j * u[1], 2j * u[2]], axis=0),
        jnp.stack([a1 + 0j, z, 2j * v_bc[0], 2j * v_bc[1], 2j * v_bc[2]], axis=0),
        jnp.stack([a2 + 0j, z, z, z, z], axis=0),
    ], axis=0)                                                          # (3, 5, kb, kc)
    return p_sec, p_first, p_left


def _contract_theta_66_slab(theta_66_p, e2_14_p, s_atom_p):
    """Contract ``theta_66_p (n_sets, 66, n_pts)`` with ``e2_14_p (b, 14, n_pts)``.

    Returns lists ``(y012_per_set, y3_per_set)`` of shapes ``(b, 7, n_pts)`` and ``(b, 5, n_pts)``.
    """
    n_sets = int(theta_66_p.shape[0])
    e1_0 = -0.25 * (e2_14_p[:, 8] + e2_14_p[:, 11] + e2_14_p[:, 13])
    e4, e5, e6, e7 = e2_14_p[:, 4], e2_14_p[:, 5], e2_14_p[:, 6], e2_14_p[:, 7]
    y012_out, y3_out = [], []
    for s_idx in range(n_sets):
        t = theta_66_p[s_idx]
        y0 = t[0][None, :] * e4
        y1 = (
            t[0][None, :] * e1_0
            + (t[1] - t[65])[None, :] * e4
            + t[2][None, :] * e5
            + t[3][None, :] * e6
            + t[4][None, :] * e7
        )
        y2_list = []
        for i in range(N_LEFT):
            s5 = _SYM5_IDX[i]
            y2_list.append(
                t[s5[0]][None, :] * e1_0
                + t[s5[1]][None, :] * e4
                + t[s5[2]][None, :] * e5
                + t[s5[3]][None, :] * e6
                + t[s5[4]][None, :] * e7
            )
        y2 = jnp.stack(y2_list, axis=1)
        if s_atom_p is not None:
            y1 = y1 + s_atom_p[:, s_idx, 0]
            y2 = y2.at[:, 1].add(s_atom_p[:, s_idx, 1])
        y012_out.append(jnp.concatenate([y0[:, None, :], y1[:, None, :], y2], axis=1))

        y3_list = []
        for i in range(N_LEFT):
            s5 = _SYM5_IDX[i]
            yi = (
                t[s5[0]][None, :] * e2_14_p[:, 0]
                + t[s5[2]][None, :] * e2_14_p[:, 1]
                + t[s5[3]][None, :] * e2_14_p[:, 2]
                + t[s5[4]][None, :] * e2_14_p[:, 3]
            )
            base58 = 15 + 4 * i
            for j in range(4):
                yi = yi + t[base58 + j][None, :] * e2_14_p[:, 4 + j]
            base914 = 35 + 6 * i
            for j in range(6):
                yi = yi + t[base914 + j][None, :] * e2_14_p[:, 8 + j]
            y3_list.append(yi)
        y3 = jnp.stack(y3_list, axis=1)
        if s_atom_p is not None:
            y3 = y3.at[:, 1].add(s_atom_p[:, s_idx, 2])
        y3_out.append(y3)
    return y012_out, y3_out


def _pull_101_delta_slab(e2_14_p, t_p):
    """Exact 101-channel pull delta ``(101, n_pts)`` from ``e2_14_p (14, b, n_pts)`` and ``t_p (12, b, n_pts)``."""
    n_pts = int(e2_14_p.shape[-1])
    d0 = jnp.sum(t_p[0].real * e2_14_p[4].real + t_p[0].imag * e2_14_p[4].imag, axis=0)
    e1_0 = -0.25 * (e2_14_p[8] + e2_14_p[11] + e2_14_p[13])
    d12_0 = jnp.sum(t_p[1:7].real * e1_0[None].real + t_p[1:7].imag * e1_0[None].imag, axis=1)
    d12_14 = jnp.sum(
        t_p[1:7, None].real * e2_14_p[None, 4:8].real + t_p[1:7, None].imag * e2_14_p[None, 4:8].imag,
        axis=2,
    )
    d12 = jnp.concatenate([d12_0[:, None, :], d12_14], axis=1)          # (6, 5, n_pts)
    d3_14 = jnp.sum(
        t_p[7:12, None].real * e2_14_p[None, :].real + t_p[7:12, None].imag * e2_14_p[None, :].imag,
        axis=2,
    )                                                                   # (5, 14, n_pts)
    return jnp.concatenate([
        d0[None],
        d12.reshape(6 * N_LEFT, n_pts),
        d3_14.reshape(N_LEFT * len(_INDEP_SECOND), n_pts),
    ], axis=0)                                                          # (101, n_pts)


def _make_2d_plans_for_axes(plan, g_grid: S2ZetaGrid, mesh):
    """Build pruned 2D ``LocalFourierPlan`` pair for ``plan`` and ``g_grid``."""
    from common.sphere_fft import make_plane_fft_plan
    n_b, n_c = g_grid.n_b, g_grid.n_c
    b_ax, c_ax = g_grid.b_ax, g_grid.c_ax

    def _sup_dict(sb, sc):
        d = {}
        if not np.array_equal(sb, np.arange(n_b, dtype=np.int32)):
            d[-2] = sb
        if not np.array_equal(sc, np.arange(n_c, dtype=np.int32)):
            d[-1] = sc
        return d or None

    sup_z = _sup_dict(plan.supports[b_ax], plan.supports[c_ax])
    sup_2z = _sup_dict(g_grid.sup_b, g_grid.sup_c)
    ifft_z = make_plane_fft_plan((n_b, n_c), sign=+1, norm="forward", in_support=sup_z, mesh=mesh)
    fft_z = make_plane_fft_plan((n_b, n_c), sign=-1, norm="forward", out_support=sup_z, mesh=mesh)
    ifft_2z = make_plane_fft_plan((n_b, n_c), sign=+1, norm="forward", in_support=sup_2z, mesh=mesh)
    fft_2z = make_plane_fft_plan((n_b, n_c), sign=-1, norm="forward", out_support=sup_2z, mesh=mesh)
    return ifft_z, fft_z, ifft_2z, fft_2z


@lru_cache(maxsize=8)
def _moment_program_pg(
    mesh,
    plan,
    g_grid: S2ZetaGrid,
    block: int,
    paired: bool,
    n_sets: int,
    with_atoms: bool,
    alias_free: bool,
    n_pg: int,
    n_blk: int,
    n_atoms_i: int,
    rank_a: int,
    r_super_cap: int,
    slab_cap: int,
):
    """Arch P-G ``moment_program`` on sharded ``OrbitalSetG`` + ``ShardedAtoms``.

    * ``n_blk == 1``: small-cell collapse — gathers ``theta_G`` once into 2-for-1 3D
      ``SphereBoxPlan`` IFFT (0 axial-GEMM overhead) + gathers ``ShardedAtoms`` once on axis 0.
    * ``n_blk > 1``: ISDF ``route_g`` plane-block streaming — rank-local ``42 -> 66`` expand,
      ``1/P`` axial GEMM + leading-axis ``all_gather`` of ``n_col`` columns -> 2-for-1 2D
      ``make_plane_fft_plan`` IFFT, 5-ch axial polynomial + 8-ch ``left``-folded axial GEMM,
      and slab-streamed ``AtomSlabs`` with 1 lightweight ch-4 pre-pass!
    """
    import runtime.tiles as _tiles

    p = int(mesh.shape["x"])
    many, count = 2 if paired else 1, 4 * n_sets
    elem_bytes = 8.0 if paired else 16.0
    if int(r_super_cap) < (512 << 20):
        r_cap = min(int(_tiles.TILE_BYTES), int(r_super_cap))
    else:
        scaled = _tiles.static_cap_bytes(
            0.06, floor=int(r_super_cap), ceil=int(_R_SUPER_TILE_MAX_BYTES))
        r_cap = min(int(_tiles.TILE_BYTES), int(scaled))
    hoist_cap = min(int(_tiles.TILE_BYTES), int(_tiles.PJRT_DOUBLE_BUF_BYTES))
    slab_cap_eff = _plane_slab_cap_bytes(slab_cap)

    ax = g_grid.axis
    n_a, n_b, n_c = g_grid.n_a, g_grid.n_b, g_grid.n_c
    ps = n_b * n_c
    n_r = g_grid.n_r
    plan_2z = g_grid.sphere_plan_2z
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)
    fwd_perm, inv_perm = _axis_perm(ax)
    has_nyq_a = (n_a % 2 == 0) and bool(np.any(plan.supports[ax] == (n_a // 2)))

    if n_blk > 1:
        ifft_z, fft_z, ifft_2z, _ = _make_2d_plans_for_axes(plan, g_grid, mesh)
        e_inv_z_np, e_fwd_z_np = _axial_dft_matrices(
            plan.supports[ax], plan.signed_supports[ax], n_a, n_blk, n_pg,
            max_inv_deg=4, max_fwd_deg=2,
        )
        e_inv_2z_np, _ = _axial_dft_matrices(
            g_grid.za, np.zeros(g_grid.n_za, dtype=np.float64), n_a, n_blk, n_pg,
            max_inv_deg=0, max_fwd_deg=0,
        )
        e_inv_2z_np = e_inv_2z_np[0]                                    # (n_za, n_blk * n_pg)
        bc_compact_to_col_np = g_grid.bc_compact_to_col

    def local(field, waves, sets_t, g_tables, atoms_t):
        f = field[0]
        n, n_g = f.shape
        g_cart_loc = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(cart_np)

        # Locally expand every set's 42/65-ch sharded theta_G -> 66 ch -> 33 complex pairs.
        z_sets = []
        for s_th, s_co, _ in sets_t:
            t66 = expand_theta_g_local(
                s_th, s_co, g_cart_loc, g_tables.partner_loc, g_tables.valid,
                alias_free=alias_free,
            )
            z_sets.append(_real_rows_to_paired_complex(t66, g_tables.partner_loc))
        z_loc = jnp.concatenate(z_sets, axis=1)                         # (n_2z_loc, n_sets * 33)

        kernels_full = None
        if with_atoms:
            # Each s_ker is (n_own, 3, r, r) locally -> gather axis 0 -> (n_at_pad, 3, r, r) -> (3, n_at_pad, r, r).
            k_list = []
            for _, _, s_ker in sets_t:
                k_all_s = lax.all_gather(s_ker, ("x", "y"), axis=0, tiled=True)
                k_list.append(jnp.swapaxes(k_all_s, 0, 1))
            kernels_full = jnp.concatenate(k_list, axis=0)              # (3 * n_sets, n_at_pad, r, r)

        if n_blk == 1:
            # Small-cell collapse: 1 paired 3D SphereBoxPlan IFFT + stride-1 right_factors_66.
            z_all = lax.all_gather(z_loc, ("x", "y"), axis=0, tiled=True)
            cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
            th_box = plan_2z.scatter_to_compact(jnp.swapaxes(z_all, 0, 1), cell_all, compact_index=True)
            th_cplx = plan_2z.compact_to_rbox(th_box, norm="forward").reshape(n_sets, 33, n_r)
            theta_66_r = jnp.stack([th_cplx.real, th_cplx.imag], axis=2).reshape(n_sets, 66, n_r)

            atoms_full = None
            waves_eff = waves
            if with_atoms:
                a_idx, a_bas, _, a_cov = atoms_t
                idx_all = lax.all_gather(a_idx, ("x", "y"), axis=0, tiled=True)
                bas_all = lax.all_gather(a_bas, ("x", "y"), axis=0, tiled=True)
                cov_pad = lax.all_gather(a_cov, ("x", "y"), axis=0, tiled=True)
                cov_all = cov_pad[:n_r]
                atoms_full = Atoms(idx_all, None, bas_all, cov_all)
                if waves.phase is not None and int(waves.phase.shape[0]) < int(bas_all.shape[0]):
                    ph_pad = jnp.pad(
                        waves.phase, ((0, int(bas_all.shape[0]) - int(waves.phase.shape[0])), (0, 0)))
                    waves_eff = Waves(waves.index, waves.second, ph_pad, waves.partner)

            rows, n_fblk = many * block, -(-n // (many * block))
            blocks_per_tile = _tiles.tile_units(
                elem_bytes * rows * count * n_g, n_fblk, cap_bytes=r_cap, balanced=True)
            n_super = -(-n_fblk // blocks_per_tile)
            r_tile = blocks_per_tile * rows
            width, starts = _wave_chunks(n_g, elem_bytes * p * (r_tile * count + n))
            starts = lax.optimization_barrier(starts)
            is_real_f = paired and not jnp.iscomplexobj(f)
            x = jnp.pad(f, ((0, n_super * r_tile - n), (0, 0))).reshape(
                n_super * blocks_per_tile, rows, n_g)
            if paired:
                x = _pair_real(x, waves.partner) if is_real_f else _pair(x)
            x_super = x.reshape(n_super, blocks_per_tile, block, n_g)
            left = _padded(f if (is_real_f or not paired) else real_rows(f), width)
            hoist_left = (n_super > 1) and (elem_bytes * p * n * int(left.shape[-1]) <= hoist_cap)
            left_mirrored = _mirrored(left, p) if hoist_left else None
            sec14_box = _scatter_second_14(waves_eff, plan)
            left_w = _left_weights(waves_eff)

            def right(v):
                b_loc = int(v.shape[0])
                x_box = plan.scatter_to_compact(v, waves_eff.index, compact_index=True)
                e2_14 = plan.compact_to_rbox(
                    x_box[:, None] * sec14_box[None], norm="forward").reshape(b_loc, 14, n_r)
                s_atom_r = None
                if with_atoms:
                    c = _on_atoms(e2_14[:, 4], waves_eff, atoms_full)
                    kc = jnp.einsum("tarq,abq->tabr", kernels_full, c)
                    s_sph = _off_atoms_sphere(kc, waves_eff, atoms_full, n_r, n_sets, b_loc)
                    s_atom_r = spread(s_sph, atoms_full.cover)          # (b, n_sets, 3, n_r)
                y012_list, y3_list = _contract_theta_66_slab(theta_66_r, e2_14, s_atom_r)
                out_sets = []
                for s_i in range(n_sets):
                    g012 = _to_waves(y012_list[s_i], waves_eff, plan)
                    g3_raw = _to_waves(y3_list[s_i], waves_eff, plan)
                    g0, g1 = g012[:, 0], g012[:, 1]
                    g2 = sum(left_w[i] * g012[:, 2 + i] for i in range(N_LEFT))
                    g3 = sum(left_w[i] * g3_raw[:, i] for i in range(N_LEFT))
                    out_sets.append(jnp.stack([g0, g1, g2, g3], axis=0))
                r = jnp.stack(out_sets, axis=0).reshape(count, b_loc, n_g)
                r = _unpair(r, waves_eff.partner) if paired else jnp.conj(r)
                return jnp.moveaxis(_padded(r, width), 1, 0)

            def _one_super_1(x_s):
                r_s = lax.map(right, x_s).reshape(r_tile, count, -1)

                def add(m_acc, start):
                    a = lax.dynamic_slice_in_dim(r_s, start, width, axis=-1)
                    a = lax.all_gather(a.reshape(-1, width), "y", axis=0, tiled=True)
                    if hoist_left:
                        b_m = lax.dynamic_slice_in_dim(left_mirrored, start, width, axis=-1)
                    else:
                        b_m = _mirrored(lax.dynamic_slice_in_dim(left, start, width, axis=-1), p)
                    return m_acc + a @ b_m.T, None

                m_s, _ = lax.scan(add, jnp.zeros((p * r_tile * count, p * n), left.dtype), starts)
                return jnp.transpose(m_s.reshape(p, r_tile, count, p * n), (2, 0, 1, 3))

            if n_super == 1:
                return _one_super_1(x_super[0])[:, :, :n, :].reshape(count, p * n, p * n)

            def super_step_1(m_out, args):
                s_idx, x_s = args
                m_blk = _one_super_1(x_s)
                return lax.dynamic_update_slice_in_dim(m_out, m_blk, s_idx * r_tile, axis=2), None

            m_init = jnp.zeros((count, p, n_super * r_tile, p * n), left.dtype)
            super_starts = lax.optimization_barrier(jnp.arange(n_super, dtype=jnp.int32))
            m_full, _ = lax.scan(super_step_1, m_init, (super_starts, x_super))
            return m_full[:, :, :n, :].reshape(count, p * n, p * n)

        # ---- n_blk > 1: ISDF route_g plane-block streaming ----
        n_pts_slab = n_pg * ps
        # Scale inner field batch up to n_blk * block, bounded by slab_cap_eff.
        n_fields_max = max(1, -(-n // many))
        b_slab = min(
            n_fields_max,
            max(1, min(block * n_blk, _tiles.tile_units(
                16.0 * 26.0 * float(n_pts_slab), n_fields_max, cap_bytes=slab_cap_eff, balanced=True))),
        )
        rows = many * b_slab
        n_fblk = -(-n // rows)
        blocks_per_tile = _tiles.tile_units(
            elem_bytes * rows * count * n_g, n_fblk, cap_bytes=r_cap, balanced=True)
        n_super = -(-n_fblk // blocks_per_tile)
        r_tile = blocks_per_tile * rows
        width, starts = _wave_chunks(n_g, elem_bytes * p * (r_tile * count + n))
        starts = lax.optimization_barrier(starts)
        n_g_pad = int(_padded(jnp.zeros((1, n_g), dtype=jnp.float64), width).shape[-1])
        is_real_f = paired and not jnp.iscomplexobj(f)
        x = jnp.pad(f, ((0, n_super * r_tile - n), (0, 0))).reshape(
            n_super * blocks_per_tile, rows, n_g)
        if paired:
            x = _pair_real(x, waves.partner) if is_real_f else _pair(x)
        x_super = x.reshape(n_super, blocks_per_tile, b_slab, n_g)
        left = _padded(f if (is_real_f or not paired) else real_rows(f), width)
        hoist_left = (n_super > 1) and (elem_bytes * p * n * int(left.shape[-1]) <= hoist_cap)
        left_mirrored = _mirrored(left, p) if hoist_left else None

        # Rank-local cylinder for theta_G (O(N_{2z}/P) persistent!).
        cyl_theta_loc = jnp.take(
            z_loc, g_tables.inv_cyl_loc, axis=0, mode="fill", fill_value=0.0,
        ).reshape(g_grid.n_col_loc, g_grid.n_za, n_sets * 33)

        e_inv_2z = jnp.asarray(e_inv_2z_np)                             # (n_za, n_blk * n_pg)
        e_inv_z = jnp.asarray(e_inv_z_np)                               # (5, ka_z, n_blk * n_pg)
        e_fwd_z = jnp.asarray(e_fwd_z_np)                               # (3, n_blk * n_pg, ka_z)
        bc_to_col = jnp.asarray(bc_compact_to_col_np)
        p_sec, _, p_left = _waves_axial_poly_coeffs(waves, plan, cart_np, ax)
        sec14_box_full = None if not has_nyq_a else jnp.transpose(
            _scatter_second_14(waves, plan), (0, 1 + fwd_perm[0], 1 + fwd_perm[1], 1 + fwd_perm[2]))
        left_w_full = None if not has_nyq_a else _left_weights(waves)

        slabs_t = atoms_t[3] if with_atoms else None
        k_atoms_full = None if not with_atoms else kernels_full[:, :n_atoms_i]
        p_sched = lax.optimization_barrier(jnp.arange(n_blk, dtype=jnp.int32))

        def _gather_slab_atoms(p_i):
            s_bas, s_aid, s_goff, s_sid, s_cov = slabs_t
            tb = lax.all_gather(s_bas[:, p_i], ("x", "y"), axis=0, tiled=True)
            ta = lax.all_gather(s_aid[:, p_i], ("x", "y"), axis=0, tiled=True)
            to = lax.all_gather(s_goff[:, p_i], ("x", "y"), axis=0, tiled=True)
            ts = lax.all_gather(s_sid[:, p_i], ("x", "y"), axis=0, tiled=True)
            tc_pad = lax.all_gather(s_cov[:, p_i], ("x", "y"), axis=0, tiled=True)
            tc = tc_pad[:n_pts_slab]
            return tb, ta, to, ts, tc

        def _slab_phase(ta, ts):
            if waves.phase is None:
                return None
            safe_a = jnp.minimum(ta, jnp.int32(max(0, n_atoms_i - 1)))
            return waves.phase[safe_a[:, None], ts]

        def _one_super_pg(x_s):
            # x_s: (blocks_per_tile, b_slab, n_g)
            # Pre-scatter x_s into compact (blocks_per_tile, b_slab, ka_z, kb_z, kc_z).
            x_box_s = plan.scatter_to_compact(x_s, waves.index, compact_index=True)
            x_abc_s = jnp.transpose(
                x_box_s, (0, 1, 2 + fwd_perm[0], 2 + fwd_perm[1], 2 + fwd_perm[2]))

            kc_all = None
            if with_atoms:
                # 1 lightweight channel-4 pre-pass (F_nu(r) only = +2.6% FFTs) -> exact full-sphere c_all.
                def _pre_step_batched(c_all_acc, p_i):
                    tb, ta, to, ts, _ = _gather_slab_atoms(p_i)
                    ph_p = _slab_phase(ta, ts)
                    e0_p = lax.dynamic_slice_in_dim(e_inv_z[0], p_i * n_pg, n_pg, axis=1)

                    def _one_ib(args):
                        c_ib, x_ib = args
                        x0 = jnp.einsum("nabc,ap->npbc", x_ib, e0_p)
                        e4_p = ifft_z(x0).reshape(b_slab, n_pts_slab)
                        vals = jnp.take(e4_p, to, axis=-1, mode="fill", fill_value=0.0)
                        if ph_p is not None:
                            vals = vals * ph_p[None, :, :]
                        v_ri = jnp.concatenate([vals.real, vals.imag], axis=0)
                        c_tiles = lax.dot_general(v_ri, tb, (((2,), (1,)), ((1,), (0,))))
                        c_add = jax.ops.segment_sum(
                            c_tiles, ta, num_segments=n_atoms_i, indices_are_sorted=False)
                        return c_ib + c_add

                    return lax.map(_one_ib, (c_all_acc, x_abc_s)), None

                c_init = jnp.zeros(
                    (blocks_per_tile, n_atoms_i, 2 * b_slab, rank_a), dtype=jnp.float64)
                c_all, _ = lax.scan(_pre_step_batched, c_init, p_sched)
                kc_all = jnp.einsum("tarq,iabq->itabr", k_atoms_full, c_all)

            # Main plane-block pass: reconstruct theta_p once per slab, stream inner b_slab fields!
            def _plane_step(r_acc, p_i):
                # 1. Reconstruct theta_p (n_sets, 66, n_pts_slab) via 1/P axial GEMM + 1 all_gather + 2D IFFT.
                e2z_p = lax.dynamic_slice_in_dim(e_inv_2z, p_i * n_pg, n_pg, axis=1)  # (n_za, n_pg)
                t_col_loc = jnp.einsum("cam,ap->cmp", cyl_theta_loc, e2z_p)           # (n_col_loc, 33*ns, n_pg)
                t_col_all = lax.all_gather(t_col_loc, ("x", "y"), axis=0, tiled=True)
                t_bc = jnp.take(t_col_all, bc_to_col, axis=0, mode="fill", fill_value=0.0)
                t_bc = jnp.transpose(
                    t_bc.reshape(g_grid.kb, g_grid.kc, n_sets * 33, n_pg), (2, 3, 0, 1))
                t_r_c = ifft_2z(t_bc).reshape(n_sets, 33, n_pts_slab)
                theta_66_p = jnp.stack([t_r_c.real, t_r_c.imag], axis=2).reshape(
                    n_sets, 66, n_pts_slab)

                # 2. Gather slab atoms once per plane block.
                tb = ta = ts = tc = ph_p = None
                if with_atoms:
                    tb, ta, _, ts, tc = _gather_slab_atoms(p_i)
                    ph_p = _slab_phase(ta, ts)

                ei_p = lax.dynamic_slice_in_dim(e_inv_z, p_i * n_pg, n_pg, axis=2)    # (5, ka_z, n_pg)
                ef_p = lax.dynamic_slice_in_dim(e_fwd_z, p_i * n_pg, n_pg, axis=1)    # (3, n_pg, ka_z)

                # 3. Inner loop over blocks_per_tile batches of b_slab fields.
                def _inner_ib(args):
                    r_ib, x_ib, kc_ib = args
                    if not has_nyq_a:
                        # 5-ch axial GEMM -> 14-ch polynomial -> pruned 2D IFFT.
                        x5 = jnp.einsum("nabc,sap->nspbc", x_ib, ei_p)                # (b, 5, n_pg, kb, kc)
                        x14 = jnp.einsum("nspbc,dsbc->ndpbc", x5, p_sec)              # (b, 14, n_pg, kb, kc)
                    else:
                        x14 = jnp.einsum("nabc,dabc,ap->ndpbc", x_ib, sec14_box_full, ei_p[0])
                    e2_14_p = ifft_z(x14).reshape(b_slab, 14, n_pts_slab)

                    s_atom_p = None
                    if with_atoms:
                        kc_t = jnp.take(kc_ib, ta, axis=1, mode="fill", fill_value=0.0)
                        s_ri = jnp.einsum("tkbr,kmr->btkm", kc_t, tb)                 # (2*b, 3*ns, K, M)
                        re_s, im_s = jnp.split(s_ri, 2, axis=0)
                        sc = lax.complex(re_s, im_s)
                        if ph_p is not None:
                            sc = sc * jnp.conj(ph_p)[None, None, :, :]
                        sc = (n_r * sc).reshape(b_slab, n_sets, 3, int(tb.shape[0]), int(tb.shape[1]))
                        s_atom_p = spread(sc, tc)                                     # (b, n_sets, 3, n_pts_slab)

                    y012_list, y3_list = _contract_theta_66_slab(theta_66_p, e2_14_p, s_atom_p)
                    out_sets = []
                    for s_i in range(n_sets):
                        # 2D pruned FFT on (b_slab, 7, n_pg, n_b, n_c) and (b_slab, 5, n_pg, n_b, n_c).
                        f012 = fft_z(y012_list[s_i].reshape(b_slab, 7, n_pg, n_b, n_c))
                        f3 = fft_z(y3_list[s_i].reshape(b_slab, 5, n_pg, n_b, n_c))
                        if not has_nyq_a:
                            # 8-ch left-folded axial GEMM!
                            g0_abc = jnp.einsum("npbc,pa->nabc", f012[:, 0], ef_p[0])
                            g1_abc = jnp.einsum("npbc,pa->nabc", f012[:, 1], ef_p[0])
                            z2 = jnp.einsum("nipbc,mibc->nmpbc", f012[:, 2:], p_left)  # (b, 3, n_pg, kb, kc)
                            z3 = jnp.einsum("nipbc,mibc->nmpbc", f3, p_left)
                            g2_abc = jnp.einsum("nmpbc,mpa->nabc", z2, ef_p)
                            g3_abc = jnp.einsum("nmpbc,mpa->nabc", z3, ef_p)
                            g_abc = jnp.stack([g0_abc, g1_abc, g2_abc, g3_abc], axis=0)
                            g_xyz = jnp.transpose(
                                g_abc, (0, 1, 2 + inv_perm[0], 2 + inv_perm[1], 2 + inv_perm[2]))
                            out_sets.append(
                                plan.gather_from_compact(g_xyz, waves.index, compact_index=True))
                        else:
                            f_all = jnp.concatenate([f012, f3], axis=1)                # (b, 12, n_pg, kb, kc)
                            g_abc = jnp.einsum("nkpbc,pa->nkabc", f_all, ef_p[0])
                            g_xyz = jnp.transpose(
                                g_abc, (0, 1, 2 + inv_perm[0], 2 + inv_perm[1], 2 + inv_perm[2]))
                            g_w = plan.gather_from_compact(g_xyz, waves.index, compact_index=True)
                            g2 = sum(left_w_full[i] * g_w[:, 2 + i] for i in range(N_LEFT))
                            g3 = sum(left_w_full[i] * g_w[:, 7 + i] for i in range(N_LEFT))
                            out_sets.append(jnp.stack([g_w[:, 0], g_w[:, 1], g2, g3], axis=0))

                    r_p = jnp.stack(out_sets, axis=0).reshape(count, b_slab, n_g)
                    r_p = _unpair(r_p, waves.partner) if paired else jnp.conj(r_p)
                    return r_ib + jnp.moveaxis(_padded(r_p, width), 1, 0)

                kc_arg = (
                    jnp.zeros((blocks_per_tile,), dtype=jnp.int32)
                    if kc_all is None else kc_all
                )
                return lax.map(_inner_ib, (r_acc, x_abc_s, kc_arg)), None

            r_init = jnp.zeros((blocks_per_tile, rows, count, n_g_pad), dtype=left.dtype)
            r_blocks, _ = lax.scan(_plane_step, r_init, p_sched)
            r_s = r_blocks.reshape(r_tile, count, n_g_pad)

            def add(m_acc, start):
                a = lax.dynamic_slice_in_dim(r_s, start, width, axis=-1)
                a = lax.all_gather(a.reshape(-1, width), "y", axis=0, tiled=True)
                if hoist_left:
                    b_m = lax.dynamic_slice_in_dim(left_mirrored, start, width, axis=-1)
                else:
                    b_m = _mirrored(lax.dynamic_slice_in_dim(left, start, width, axis=-1), p)
                return m_acc + a @ b_m.T, None

            m_s, _ = lax.scan(add, jnp.zeros((p * r_tile * count, p * n), left.dtype), starts)
            return jnp.transpose(m_s.reshape(p, r_tile, count, p * n), (2, 0, 1, 3))

        if n_super == 1:
            return _one_super_pg(x_super[0])[:, :, :n, :].reshape(count, p * n, p * n)

        def super_step_pg(m_out, args):
            s_idx, x_s = args
            m_blk = _one_super_pg(x_s)
            return lax.dynamic_update_slice_in_dim(m_out, m_blk, s_idx * r_tile, axis=2), None

        m_init = jnp.zeros((count, p, n_super * r_tile, p * n), left.dtype)
        super_starts = lax.optimization_barrier(jnp.arange(n_super, dtype=jnp.int32))
        m_full, _ = lax.scan(super_step_pg, m_init, (super_starts, x_super))
        return m_full[:, :, :n, :].reshape(count, p * n, p * n)

    rep = P()
    set_spec = (_G_SHARD, _G_SHARD, (_AT_SHARD_4D if with_atoms else None))
    slab_spec = (
        P(("x", "y"), None, None, None),
        P(("x", "y"), None),
        P(("x", "y"), None, None),
        P(("x", "y"), None, None),
        P(("x", "y"), None, None),
    )
    if not with_atoms:
        atoms_spec = rep
    elif n_blk == 1:
        atoms_spec = (_AT_SHARD_2D, _AT_SHARD_3D, _G_SHARD_1D, _G_SHARD)
    else:
        atoms_spec = (_AT_SHARD_2D, _AT_SHARD_3D, _G_SHARD_1D, slab_spec)
    return _compiled(mesh, local, (_BY_ROW, rep, (set_spec,) * n_sets, _G_TABLES_SPEC, atoms_spec), _FACE)


@lru_cache(maxsize=8)
def _empty_pull_g_program(mesh, n_2z_loc: int, n_own_atoms: int, rank: int, with_atoms: bool):
    """Allocate sharded ``(table (n_2z_pad, 101), kernel (n_at_pad, 3, r, r) | None)``."""
    def local():
        tab = jnp.zeros((int(n_2z_loc), ACC_G_ROWS), dtype=jnp.float64)
        ker = (jnp.zeros((int(n_own_atoms), 3, int(rank), int(rank)), dtype=jnp.float64)
               if with_atoms else None)
        return tab, ker

    out_spec = (_G_SHARD, _AT_SHARD_4D if with_atoms else P())
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(), out_specs=out_spec, check_vma=False))


def empty_pull_for_crystal(mesh, crystal, *, plan=None):
    """Allocate the pull accumulator matching ``crystal`` (Arch P-G :class:`PulledG` or legacy :class:`Pulled`)."""
    del plan
    g_grid = getattr(crystal, "g_grid", None)
    g_tables = getattr(crystal, "g_tables", None)
    if g_grid is not None and g_tables is not None:
        atoms = crystal.atoms
        with_atoms = atoms is not None
        if with_atoms:
            p_sz = int(mesh.size)
            n_at_pad = int(atoms.basis.shape[0])
            n_own = n_at_pad // p_sz
            rank = int(atoms.rank if isinstance(atoms, ShardedAtoms) else atoms.basis.shape[2])
            n_atoms = int(atoms.n_atoms if isinstance(atoms, ShardedAtoms) else atoms.basis.shape[0])
        else:
            n_own, rank, n_atoms = 0, 0, 0
        tab, ker = _empty_pull_g_program(mesh, g_grid.n_2z_loc, n_own, rank, with_atoms)()
        return PulledG(tab, ker, g_tables, g_grid, n_atoms=n_atoms, rank=rank)
    atoms = crystal.atoms
    shape = None if atoms is None else (int(atoms.basis.shape[0]), int(atoms.basis.shape[2]))
    return empty_pull_program(mesh, int(np.prod(crystal.grid)), shape)()


@lru_cache(maxsize=8)
def _pull_program_pg_jit(
    mesh,
    plan,
    g_grid: S2ZetaGrid,
    block: int,
    paired: bool,
    with_atoms: bool,
    n_pg: int,
    n_blk: int,
    n_atoms_i: int,
    rank_a: int,
    r_super_cap: int,
    slab_cap: int,
):
    """Compiled Arch P-G ``pull_program`` donating ONLY ``(acc_table, acc_kernel)`` (never ``g_tables``)."""
    import runtime.tiles as _tiles
    from lxkit import ordered_psum_scatter

    p = int(mesh.shape["x"])
    many = 2 if paired else 1
    if int(r_super_cap) < (512 << 20):
        r_cap = min(int(_tiles.TILE_BYTES), int(r_super_cap))
    else:
        scaled = _tiles.static_cap_bytes(
            0.06, floor=int(r_super_cap), ceil=int(_R_SUPER_TILE_MAX_BYTES))
        r_cap = min(int(_tiles.TILE_BYTES), int(scaled))
    slab_cap_eff = _plane_slab_cap_bytes(slab_cap)

    ax = g_grid.axis
    n_a, n_b, n_c = g_grid.n_a, g_grid.n_b, g_grid.n_c
    ps = n_b * n_c
    n_r = g_grid.n_r
    plan_2z = g_grid.sphere_plan_2z
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)
    fwd_perm, _ = _axis_perm(ax)
    has_nyq_a = (n_a % 2 == 0) and bool(np.any(plan.supports[ax] == (n_a // 2)))

    if n_blk > 1:
        ifft_z, _, _, fft_2z = _make_2d_plans_for_axes(plan, g_grid, mesh)
        e_inv_z_np, _ = _axial_dft_matrices(
            plan.supports[ax], plan.signed_supports[ax], n_a, n_blk, n_pg,
            max_inv_deg=4, max_fwd_deg=0,
        )
        _, e_fwd_2z_np = _axial_dft_matrices(
            g_grid.za, np.zeros(g_grid.n_za, dtype=np.float64), n_a, n_blk, n_pg,
            max_inv_deg=0, max_fwd_deg=0,
        )
        e_fwd_2z_np = e_fwd_2z_np[0]                                    # (n_blk * n_pg, n_za)
        col_to_bc_np = g_grid.col_to_bc_compact

    def local(acc_pair, field, s, waves, atoms_t, g_tables):
        acc_tab, acc_ker = acc_pair
        f = field[0]
        n, n_g = f.shape
        width, starts = _wave_chunks(n_g, (8.0 if paired else 16.0) * p * n * 5)
        is_real_f = paired and not jnp.iscomplexobj(f)
        left = _padded(f if (is_real_f or not paired) else real_rows(f), width)
        s_eff = s if paired else jnp.conj(s)
        s_mat = jnp.transpose(s_eff.reshape(4, p, n, p * n), (1, 0, 2, 3)).reshape(
            p * 4 * n, p * n)
        y = _apply_face_to_wave_rows(s_mat, left, starts, width, p).reshape(4, n, -1)[..., :n_g]

        if n_blk == 1:
            # Small-cell collapse: fast R-space accumulation -> 1 paired 3D FFT -> ordered_psum_scatter!
            atoms_full = None
            waves_eff = waves
            n_at_pad = 0
            if with_atoms:
                a_idx, a_bas = atoms_t
                idx_all = lax.all_gather(a_idx, ("x", "y"), axis=0, tiled=True)
                bas_all = lax.all_gather(a_bas, ("x", "y"), axis=0, tiled=True)
                atoms_full = Atoms(idx_all, None, bas_all, None)
                n_at_pad = int(bas_all.shape[0])
                if waves.phase is not None and int(waves.phase.shape[0]) < n_at_pad:
                    ph_pad = jnp.pad(
                        waves.phase, ((0, n_at_pad - int(waves.phase.shape[0])), (0, 0)))
                    waves_eff = Waves(waves.index, waves.second, ph_pad, waves.partner)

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
                b_loc = int(x_b.shape[0])
                xy_box = plan.scatter_to_compact(
                    jnp.concatenate([x_b[None], yy_b], axis=0), waves_eff.index, compact_index=True)
                x_box, y_box = xy_box[0], xy_box[1:]
                both_box = jnp.concatenate([
                    sec14_box[:, None] * x_box[None],
                    y_box[:2],
                    first_box[:, None] * y_box[2:3],
                    first_box[:, None] * y_box[3:4],
                ], axis=0)
                both = plan.compact_to_rbox(both_box, norm="forward").reshape(26, b_loc, n_r)
                e2_14, t_r = both[:14], both[14:]
                if with_atoms:
                    s_at = jnp.stack(
                        [jnp.take(both[k], atoms_full.index, axis=1) for k in _PULL_ATOM_CH], axis=0)
                    all_c = _on_atoms_gathered(s_at, waves_eff, atoms_full).reshape(
                        n_at_pad, 2, 4, b_loc, rank_a)
                    c_a, zs_a = all_c[:, :, 0], all_c[:, :, 1:]
                    ker_r = ker_r + jnp.einsum("adkbr,adbq->akrq", zs_a, c_a)
                return (tab_r + _pull_101_delta_slab(e2_14, t_r), ker_r), None

            init_k = (jnp.zeros((n_at_pad, 3, rank_a, rank_a), dtype=jnp.float64)
                      if with_atoms else None)
            (tab_r, dk_all), _ = lax.scan(
                one_1,
                (jnp.zeros((ACC_G_ROWS, n_r), dtype=jnp.float64), init_k),
                (cut(f), cut(y)),
            )
            # Pack 101 real fields into 51 complex fields -> 1 batched 3D FFT -> ordered_psum_scatter!
            tab_pad = jnp.concatenate([tab_r, jnp.zeros((1, n_r), dtype=jnp.float64)], axis=0)
            tab_cplx = lax.complex(tab_pad[0::2], tab_pad[1::2]).reshape(51, *g_grid.grid)
            cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
            g_box = plan_2z.rbox_to_compact(tab_cplx, norm="forward")
            g_all = jnp.swapaxes(
                plan_2z.gather_from_compact(g_box, cell_all, compact_index=True), 0, 1)
            g_loc = ordered_psum_scatter(g_all, ("x", "y"), scatter_dimension=0, tiled=True)
            tab_delta = _paired_complex_to_real_rows(g_loc, g_tables.partner_loc, ACC_G_ROWS)
            new_tab = acc_tab + jnp.where(g_tables.valid[:, None], tab_delta, 0.0)
            if with_atoms:
                dk_own = ordered_psum_scatter(dk_all, ("x", "y"), scatter_dimension=0, tiled=True)
                return new_tab, acc_ker + dk_own
            return new_tab, acc_ker

        # ---- n_blk > 1: ISDF route_g plane-block streaming ----
        n_pts_slab = n_pg * ps
        n_fields_max = max(1, -(-n // many))
        b_slab = min(
            n_fields_max,
            max(1, min(block * n_blk, _tiles.tile_units(
                16.0 * 26.0 * float(n_pts_slab), n_fields_max, cap_bytes=slab_cap_eff, balanced=True))),
        )
        rows = many * b_slab
        n_fblk = -(-n // rows)
        if with_atoms:
            n_at_pad = int(acc_ker.shape[0]) * int(mesh.size)
            blocks_per_super = _tiles.tile_units(
                8.0 * float(n_atoms_i) * 8.0 * float(b_slab) * float(rank_a),
                n_fblk, cap_bytes=r_cap, balanced=True,
            )
        else:
            n_at_pad = 0
            blocks_per_super = n_fblk
        n_super = -(-n_fblk // blocks_per_super)
        r_super = blocks_per_super * rows

        def _prep_fields(arr):
            arr_p = jnp.pad(arr, [(0, 0)] * (arr.ndim - 2) + [(0, n_super * r_super - n), (0, 0)])
            arr_b = arr_p.reshape(*arr_p.shape[:-2], n_super * blocks_per_super, rows, n_g)
            if paired:
                is_r = (arr is f) and is_real_f
                arr_b = _pair_real(arr_b, waves.partner) if (is_r or (arr is not f)) else _pair(arr_b)
            return jnp.moveaxis(
                arr_b.reshape(*arr_p.shape[:-2], n_super, blocks_per_super, b_slab, n_g), -4, 0)

        x_sup = _prep_fields(f)                                         # (n_super, blocks_per_super, b_slab, n_g)
        y_sup = _prep_fields(y)                                         # (n_super, 4, blocks_per_super, b_slab, n_g)
        y_sup = jnp.swapaxes(y_sup, 1, 2)                               # (n_super, blocks_per_super, 4, b_slab, n_g)

        e_inv_z = jnp.asarray(e_inv_z_np)                               # (5, ka_z, n_blk * n_pg)
        e_fwd_2z = jnp.asarray(e_fwd_2z_np)                             # (n_blk * n_pg, n_za)
        col_to_bc = jnp.asarray(col_to_bc_np)
        p_sec, p_first, _ = _waves_axial_poly_coeffs(waves, plan, cart_np, ax)
        sec14_box_full = first_box_full = None
        if has_nyq_a:
            s14 = _scatter_second_14(waves, plan)
            f5 = _first_box_from_sec14(s14)
            sec14_box_full = jnp.transpose(
                s14, (0, 1 + fwd_perm[0], 1 + fwd_perm[1], 1 + fwd_perm[2]))
            first_box_full = jnp.transpose(
                f5, (0, 1 + fwd_perm[0], 1 + fwd_perm[1], 1 + fwd_perm[2]))
        slabs_t = atoms_t if with_atoms else None
        p_sched = lax.optimization_barrier(jnp.arange(n_blk, dtype=jnp.int32))

        def _one_super_pull(carry, sup_args):
            cyl_acc, dk_acc = carry
            x_s, y_s = sup_args                                         # (B_s, b_slab, n_g), (B_s, 4, b_slab, n_g)
            # Pre-scatter x_s and y_s onto compact (ka_z, kb_z, kc_z).
            xy_in = jnp.concatenate([x_s[:, None, :, :], y_s], axis=1)  # (B_s, 5, b_slab, n_g)
            xy_box = plan.scatter_to_compact(xy_in, waves.index, compact_index=True)
            xy_abc = jnp.transpose(
                xy_box, (0, 1, 2, 3 + fwd_perm[0], 3 + fwd_perm[1], 3 + fwd_perm[2]))

            def _p_step(p_carry, p_i):
                cyl_c, ap_c = p_carry
                ei_p = lax.dynamic_slice_in_dim(e_inv_z, p_i * n_pg, n_pg, axis=2)    # (5, ka_z, n_pg)
                ef2z_p = lax.dynamic_slice_in_dim(e_fwd_2z, p_i * n_pg, n_pg, axis=0) # (n_pg, n_za)

                tb = ta = to = ph_p = None
                if with_atoms:
                    s_bas, s_aid, s_goff, s_sid = slabs_t
                    tb = lax.all_gather(s_bas[:, p_i], ("x", "y"), axis=0, tiled=True)
                    ta = lax.all_gather(s_aid[:, p_i], ("x", "y"), axis=0, tiled=True)
                    to = lax.all_gather(s_goff[:, p_i], ("x", "y"), axis=0, tiled=True)
                    ts = lax.all_gather(s_sid[:, p_i], ("x", "y"), axis=0, tiled=True)
                    if waves.phase is not None:
                        safe_a = jnp.minimum(ta, jnp.int32(max(0, n_atoms_i - 1)))
                        ph_p = waves.phase[safe_a[:, None], ts]

                def _ib_step(acc_p_c, ib_args):
                    xy_ib, ap_ib = ib_args                              # (5, b_slab, ka, kb, kc)
                    x_ib, y_ib = xy_ib[0], xy_ib[1:]
                    if not has_nyq_a:
                        x5 = jnp.einsum("nabc,sap->nspbc", x_ib, ei_p)
                        e14_bc = jnp.einsum("nspbc,dsbc->dnpbc", x5, p_sec)           # (14, b, n_pg, kb, kc)
                        y01_bc = jnp.einsum("mnabc,ap->mnpbc", y_ib[:2], ei_p[0])     # (2, b, n_pg, kb, kc)
                        y2_3 = jnp.einsum("nabc,sap->nspbc", y_ib[2], ei_p[:3])
                        y3_3 = jnp.einsum("nabc,sap->nspbc", y_ib[3], ei_p[:3])
                        t2_bc = jnp.einsum("nspbc,fsbc->fnpbc", y2_3, p_first)        # (5, b, n_pg, kb, kc)
                        t3_bc = jnp.einsum("nspbc,fsbc->fnpbc", y3_3, p_first)        # (5, b, n_pg, kb, kc)
                    else:
                        e14_bc = jnp.einsum("nabc,dabc,ap->dnpbc", x_ib, sec14_box_full, ei_p[0])
                        y01_bc = jnp.einsum("mnabc,ap->mnpbc", y_ib[:2], ei_p[0])
                        t2_bc = jnp.einsum("nabc,fabc,ap->fnpbc", y_ib[2], first_box_full, ei_p[0])
                        t3_bc = jnp.einsum("nabc,fabc,ap->fnpbc", y_ib[3], first_box_full, ei_p[0])
                    both_bc = jnp.concatenate([e14_bc, y01_bc, t2_bc, t3_bc], axis=0)
                    both_p = ifft_z(both_bc).reshape(26, b_slab, n_pts_slab)
                    e2_14_p, t_p = both_p[:14], both_p[14:]
                    acc_p_new = acc_p_c + _pull_101_delta_slab(e2_14_p, t_p)
                    if with_atoms:
                        s_at = jnp.stack(
                            [jnp.take(both_p[k], to, axis=-1, mode="fill", fill_value=0.0)
                             for k in _PULL_ATOM_CH], axis=0)                         # (4, b, K, M)
                        if ph_p is not None:
                            s_at = s_at * ph_p[None, None, :, :]
                        s_ri = jnp.stack([s_at.real, s_at.imag], axis=0).reshape(
                            8 * b_slab, int(tb.shape[0]), int(tb.shape[1]))
                        c_tiles = lax.dot_general(s_ri, tb, (((2,), (1,)), ((1,), (0,)))).reshape(
                            int(tb.shape[0]), 2, 4, b_slab, rank_a)
                        ap_add = jax.ops.segment_sum(
                            c_tiles, ta, num_segments=n_atoms_i, indices_are_sorted=False)
                        ap_ib = ap_ib + ap_add
                    return acc_p_new, ap_ib

                ap_dummy = jnp.zeros((blocks_per_super,), dtype=jnp.int32) if not with_atoms else ap_c
                acc_p, ap_new = lax.scan(
                    _ib_step,
                    jnp.zeros((ACC_G_ROWS, n_pts_slab), dtype=jnp.float64),
                    (xy_abc, ap_dummy),
                )
                # Pair 101 real channels -> 51 complex -> 2D pruned FFT -> ordered_psum_scatter -> 1/P axial GEMM!
                acc_p_pad = jnp.concatenate(
                    [acc_p, jnp.zeros((1, n_pts_slab), dtype=jnp.float64)], axis=0)
                acc_p_c = lax.complex(acc_p_pad[0::2], acc_p_pad[1::2]).reshape(51, n_pg, n_b, n_c)
                f_bc = fft_2z(acc_p_c).reshape(51, n_pg, g_grid.kb * g_grid.kc)
                f_cols = jnp.take(f_bc, col_to_bc, axis=-1, mode="fill", fill_value=0.0)
                f_cols_t = jnp.transpose(f_cols, (2, 0, 1))             # (P * n_col_loc, 51, n_pg)
                f_loc = ordered_psum_scatter(f_cols_t, ("x", "y"), scatter_dimension=0, tiled=True)
                cyl_add = jnp.einsum("cmp,pa->cma", f_loc, ef2z_p)      # (n_col_loc, 51, n_za)
                return (cyl_c + cyl_add, ap_new if with_atoms else ap_c), None

            ap_init = (
                jnp.zeros((blocks_per_super, n_atoms_i, 2, 4, b_slab, rank_a), dtype=jnp.float64)
                if with_atoms else jnp.zeros((), dtype=jnp.int32)
            )
            (cyl_acc, ap_fin), _ = lax.scan(_p_step, (cyl_acc, ap_init), p_sched)
            if with_atoms:
                c_all, zs_all = ap_fin[:, :, :, 0], ap_fin[:, :, :, 1:]
                dk_phys = jnp.einsum("iadkbr,iadbq->akrq", zs_all, c_all)
                if n_at_pad > n_atoms_i:
                    dk_phys = jnp.pad(dk_phys, ((0, n_at_pad - n_atoms_i), (0, 0), (0, 0), (0, 0)))
                dk_acc = dk_acc + dk_phys
            return (cyl_acc, dk_acc), None

        cyl_zero = jnp.zeros((g_grid.n_col_loc, 51, g_grid.n_za), dtype=jnp.complex128)
        dk_zero = (jnp.zeros((n_at_pad, 3, rank_a, rank_a), dtype=jnp.float64)
                   if with_atoms else jnp.zeros((), dtype=jnp.int32))
        if n_super == 1:
            (cyl_fin, dk_fin), _ = _one_super_pull((cyl_zero, dk_zero), (x_sup[0], y_sup[0]))
        else:
            (cyl_fin, dk_fin), _ = lax.scan(_one_super_pull, (cyl_zero, dk_zero), (x_sup, y_sup))

        # Gather rank-local n_2z_loc slots from cylinder -> _paired_complex_to_real_rows -> update acc_tab.
        cyl_flat = jnp.transpose(cyl_fin, (0, 2, 1)).reshape(g_grid.n_col_loc * g_grid.n_za, 51)
        z_loc = jnp.take(cyl_flat, g_tables.cyl_slot_loc, axis=0, mode="fill", fill_value=0.0)
        tab_delta = _paired_complex_to_real_rows(z_loc, g_tables.partner_loc, ACC_G_ROWS)
        new_tab = acc_tab + jnp.where(g_tables.valid[:, None], tab_delta, 0.0)
        if with_atoms:
            dk_own = ordered_psum_scatter(dk_fin, ("x", "y"), scatter_dimension=0, tiled=True)
            return new_tab, acc_ker + dk_own
        return new_tab, acc_ker

    rep = P()
    acc_spec = (_G_SHARD, _AT_SHARD_4D if with_atoms else rep)
    if not with_atoms:
        atoms_spec = rep
    elif n_blk == 1:
        atoms_spec = (_AT_SHARD_2D, _AT_SHARD_3D)
    else:
        atoms_spec = (
            P(("x", "y"), None, None, None),
            P(("x", "y"), None),
            P(("x", "y"), None, None),
            P(("x", "y"), None, None),
        )
    return _compiled(
        mesh, local,
        (acc_spec, _BY_ROW, _FACE, rep, atoms_spec, _G_TABLES_SPEC),
        acc_spec, donate_argnums=(0,),
    )


@lru_cache(maxsize=8)
def _pull_program_pg(
    mesh,
    plan,
    g_grid: S2ZetaGrid,
    block: int,
    paired: bool,
    with_atoms: bool,
    n_pg: int,
    n_blk: int,
    n_atoms_i: int,
    rank_a: int,
    r_super_cap: int,
    slab_cap: int,
):
    fn = _pull_program_pg_jit(
        mesh, plan, g_grid, block, paired, with_atoms, n_pg, n_blk,
        n_atoms_i, rank_a, r_super_cap, slab_cap,
    )

    def _run(acc: PulledG, field, s, waves, atoms):
        if not with_atoms:
            atoms_t = None
        elif n_blk == 1:
            atoms_t = (atoms.index, atoms.basis)
        else:
            sl = atoms.slabs
            atoms_t = (sl.basis, sl.atom_id, sl.grid_off, sl.s_id)
        new_tab, new_ker = fn((acc.table, acc.kernel), field, s, waves, atoms_t, acc.g_tables)
        return PulledG(new_tab, new_ker, acc.g_tables, acc.g_grid, n_atoms=acc.n_atoms, rank=acc.rank)

    return _run


@lru_cache(maxsize=8)
def _finish_and_fold_pull_g_jit(mesh, g_grid: S2ZetaGrid, has_atoms: bool):
    """Rank-local G-space ``pulled_tables`` + ``fold_constant`` (0 3D FFTs on ``table``!)."""
    plan_2z = g_grid.sphere_plan_2z
    n_r = g_grid.n_r
    cart_np = np.asarray(g_grid.cart, dtype=np.float64)
    first_idx = np.asarray(_FIRST, dtype=np.int32)
    half_v = np.asarray(_HALF, dtype=np.float64)

    def local(acc_tab, acc_ker, atoms_t, g_tables, long_waves):
        # acc_tab: (n_2z_loc, 101) float64 real_rows, already globally reduced & scattered!
        n_loc = int(acc_tab.shape[0])
        t0 = acc_tab[:, 0]
        t1 = acc_tab[:, 1:1 + N_LEFT]
        base2 = 1 + N_LEFT
        base3 = base2 + N_LEFT * N_LEFT
        t2 = acc_tab[:, base2:base3].reshape(n_loc, N_LEFT, N_LEFT)
        d3_14 = acc_tab[:, base3:].reshape(n_loc, N_LEFT, len(_INDEP_SECOND))
        d3_1 = -0.5 * (d3_14[:, :, 8] + d3_14[:, :, 11] + d3_14[:, :, 13])
        t3 = jnp.concatenate([d3_14[:, :, :1], d3_1[:, :, None], d3_14[:, :, 1:]], axis=2)

        value = jnp.zeros((n_loc, N_LEFT, N_ORB), dtype=jnp.float64).at[:, :, SECOND_POWER].set(t3)
        value = value.at[:, :, :N_LEFT].add(t2).at[:, 0, :N_LEFT].add(t1).at[:, 0, 0].add(t0)
        slope = jnp.zeros((n_loc, N_LEFT, N_ORB), dtype=jnp.float64).at[:, :, :N_LEFT].set(
            3.0 * jnp.asarray(half_v)[None, None, :] * t3[:, :, first_idx])
        slope = slope.at[:, 0, :N_LEFT].add(2.0 * t2[:, 1, :]).at[:, 0, 0].add(t1[:, 1])
        table_g = jnp.stack([value, slope], axis=1) / float(n_r)        # (n_2z_loc, 2, 5, 16)

        zero = jnp.zeros((n_loc,), dtype=jnp.float64)
        c_g = -jnp.stack([
            jnp.stack([t1[:, 1], t2[:, 1, 1], t3[:, 1, first_idx[1]]], axis=1),
            jnp.stack([2.0 * t2[:, 1, 1], 3.0 * t3[:, 1, first_idx[1]], zero], axis=1),
        ], axis=1) / float(n_r)                                         # (n_2z_loc, 2, 3)

        # Fold constant in G-space (100% rank-local, 0 3D FFTs for table!).
        g_cart = g_tables.g_int.astype(jnp.float64) @ jnp.asarray(cart_np)
        q2 = jnp.sum(g_cart * g_cart, axis=1) + 0j
        first_g = jnp.stack(
            [q2, jnp.ones_like(q2), *(-2j * g_cart[:, a] for a in range(3))], axis=1)  # (n_loc, 5)
        g_norm = jnp.sqrt(jnp.sum(g_cart * g_cart, axis=1))
        lw = jnp.maximum(jnp.asarray(long_waves, dtype=jnp.float64), jnp.finfo(jnp.float64).tiny)
        w = jnp.cos(0.5 * jnp.pi * jnp.clip((g_norm / lw - 0.7) / 0.3, 0.0, 1.0)) ** 2

        c_cplx = w[:, None, None] * _from_real_rows_axis0(
            c_g.reshape(n_loc, 6), g_tables.partner_loc).reshape(n_loc, 2, 3)
        c0_lp_c = c_cplx[:, :, 0]                                       # (n_loc, 2)
        g1_c = first_g[:, None, :] * c_cplx[:, :, 1:2]                  # (n_loc, 2, 5)
        g2_c = first_g[:, None, :] * c_cplx[:, :, 2:3]                  # (n_loc, 2, 5)

        def _to_even_rr(z):
            ze = 0.5 * (z + jnp.conj(jnp.take(z, g_tables.partner_loc, axis=0)))
            return jnp.where(g_tables.valid.reshape((n_loc,) + (1,) * (z.ndim - 1)), real_rows(ze), 0.0)

        c0_lp = _to_even_rr(c0_lp_c)
        grad1 = _to_even_rr(g1_c)
        grad2 = _to_even_rr(g2_c)
        table_g = (
            table_g.at[:, :, 0, 1].add(c0_lp)
            .at[:, :, :, 1].add(grad1)
            .at[:, :, :, 5].add(grad2)
        )
        table_g = jnp.where(g_tables.valid[:, None, None, None], table_g, 0.0)

        if not has_atoms:
            return table_g, None

        # Kernel fold: only 6 low-pass scalar fields (3 complex pairs -> 1 tiny 3D IFFT!).
        k_raw = jnp.stack([
            acc_ker,
            jnp.stack([2.0 * acc_ker[:, 1], 3.0 * acc_ker[:, 2], 0.0 * acc_ker[:, 0]], axis=1),
        ], axis=1)                                                      # (n_own, 2, 3, r, r)
        c_lp_rr = _to_even_rr(c_cplx.reshape(n_loc, 6))                 # (n_loc, 6) real_rows
        z_lp_loc = _real_rows_to_paired_complex(c_lp_rr, g_tables.partner_loc)  # (n_loc, 3)
        z_lp_all = lax.all_gather(z_lp_loc, ("x", "y"), axis=0, tiled=True)
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        lp_box = plan_2z.scatter_to_compact(jnp.swapaxes(z_lp_all, 0, 1), cell_all, compact_index=True)
        lp_c = plan_2z.compact_to_rbox(lp_box, norm="forward").reshape(3, n_r)
        const_lp = jnp.stack([lp_c.real, lp_c.imag], axis=1).reshape(2, 3, n_r)
        # Rank-local own atoms only!
        a_idx, a_bas = atoms_t
        a_own = n_r * jnp.einsum("asr,epas->aepr", a_bas, const_lp[:, :, a_idx])
        one_own = jnp.einsum("aepr,aq->aeprq", a_own, jnp.sum(a_bas, axis=1))
        ker_out = k_raw + 0.5 * (one_own + jnp.swapaxes(one_own, -1, -2))
        return table_g, ker_out

    rep = P()
    at_spec = (_AT_SHARD_2D, _AT_SHARD_3D) if has_atoms else rep
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(_G_SHARD, _AT_SHARD_4D if has_atoms else rep, at_spec, _G_TABLES_SPEC, rep),
        out_specs=(P(("x", "y"), None, None, None), P(("x", "y"), None, None, None, None) if has_atoms else rep),
        check_vma=False,
    ))


@lru_cache(maxsize=8)
def finish_and_fold_pull_g_program(mesh, g_grid: S2ZetaGrid, has_atoms: bool):
    """Arch P-G fused G-space pull finalizer: returns sharded ``(table_eval_G, kernel_own)``.

    Consumes and deletes ``acc.table`` and ``acc.kernel`` (preserving shared ``acc.g_tables``).
    """
    fn = _finish_and_fold_pull_g_jit(mesh, g_grid, bool(has_atoms))

    def _run(acc: PulledG, atoms: ShardedAtoms | None, long_waves):
        from common.collectives import device_put_process_local_cached
        from common.host_spill import safe_delete
        lw = (long_waves if isinstance(long_waves, jax.Array)
              else device_put_process_local_cached(np.float64(long_waves), NamedSharding(mesh, P())))
        atoms_t = None if not has_atoms else (atoms.index, atoms.basis)
        out = fn(acc.table, acc.kernel, atoms_t, acc.g_tables, lw)
        safe_delete(acc.table, acc.kernel)
        return out

    return _run


@lru_cache(maxsize=8)
def expand_table_g_to_rbox_program(mesh, g_grid: S2ZetaGrid, ch_chunk: int = 8):
    """Transform sharded ``table_eval_G (n_2z_pad, 2, 5, 16)`` -> replicated ``(2, 5, 16, n_r)`` in chunks."""
    plan_2z = g_grid.sphere_plan_2z
    n_r = g_grid.n_r
    c_blk = max(2, (int(ch_chunk) // 2) * 2)

    def local(table_g, g_tables):
        n_loc = int(table_g.shape[0])
        flat_g = table_g.reshape(n_loc, 2 * N_LEFT * N_ORB)             # (n_loc, 160)
        n_tot = int(flat_g.shape[1])
        n_blk_c = -(-n_tot // c_blk)
        pad_c = n_blk_c * c_blk - n_tot
        if pad_c:
            flat_g = jnp.pad(flat_g, ((0, 0), (0, pad_c)))
        chunks = jnp.transpose(flat_g.reshape(n_loc, n_blk_c, c_blk), (1, 0, 2))
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)

        def _one(_, blk_g):
            z_loc = _real_rows_to_paired_complex(blk_g, g_tables.partner_loc)  # (n_loc, c_blk//2)
            z_all = lax.all_gather(z_loc, ("x", "y"), axis=0, tiled=True)
            box = plan_2z.scatter_to_compact(jnp.swapaxes(z_all, 0, 1), cell_all, compact_index=True)
            rc = plan_2z.compact_to_rbox(box, norm="forward").reshape(c_blk // 2, n_r)
            return None, jnp.stack([rc.real, rc.imag], axis=1).reshape(c_blk, n_r)

        _, r_chunks = lax.scan(_one, None, chunks)
        return r_chunks.reshape(-1, n_r)[:n_tot].reshape(2, N_LEFT, N_ORB, n_r)

    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(P(("x", "y"), None, None, None), _G_TABLES_SPEC),
        out_specs=P(), check_vma=False,
    ))
