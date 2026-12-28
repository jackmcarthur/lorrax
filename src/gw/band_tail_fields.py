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

from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from .band_tail_moments import N_LEFT, N_ORB, SECOND_POWER, spread

_BY_ROW = P(None, ("x", "y"), None)
_FACE = P(None, "x", "y")
#: ``w_I`` of the first power is ``_HALF[I]`` times weight ``_FIRST[I]`` of the second.
_FIRST = (1, 5, 6, 7, 8)
_HALF = (0.5, 1.0, 1.0, 1.0, 1.0)
_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
#: 14 independent channels of ``waves.second`` (``second[1] == -0.5*(second[9]+second[12]+second[14])``).
_INDEP_SECOND = np.asarray((0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14), dtype=np.int32)
#: Total rows in :class:`Pulled.table`: ``t0 (1) + t1 (5) + t2 (25) + t3 (75) = 106``.
_PULLED_ROWS = 1 + N_LEFT + N_LEFT * N_LEFT + N_LEFT * len(SECOND_POWER)
#: Static float64 selector for left-index ``i = 1`` (scatter-free constant folding).
_MASK_I1 = np.asarray((0.0, 1.0, 0.0, 0.0, 0.0), dtype=np.float64)
#: Channel indices of ``(e2_14[4], t[1], t[3], t[8])`` inside ``both (26, b, n_r)`` in :func:`pull_block`.
_PULL_ATOM_CH = (4, 15, 17, 22)
#: Legacy test-monkeypatch hook (retained for compatibility; contractions run directly on stride-1 ``n_r``).
_R_L2_TARGET_BYTES = 24 << 20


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
            span = int(np.abs(g).max(initial=0)) + int(np.abs(twice).max()) + 2
            key = np.ravel_multi_index(tuple((g + span).T), (2 * span + 1,) * 3)
            back = np.ravel_multi_index(tuple((span - g - twice).T), (2 * span + 1,) * 3)
            order = real[np.argsort(key[real])]
            found = order[np.minimum(np.searchsorted(key[order], back[real]), len(real) - 1)]
            paired = bool((key[found] == back[real]).all())
            partner[real] = found if paired else real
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
def moment_program(mesh, plan, block: int, paired: bool, n_sets: int, with_atoms: bool):
    """``M_kappa^dagger`` of every orbital set as faces ``(set kappa, nu, mu)``.

    ``block`` complex fields per transform.  Real faces where ``paired`` (accepting either
    complex ``F`` or ``float64`` :func:`real_rows` of even ``F``).  Tiles over row
    super-blocks bounded by ``<= 1 GiB`` with zero extra FFTs and hoists ``_mirrored(left)``
    outside ``super_step`` when bounded ``<= 256 MiB``.
    """
    import runtime.tiles as _tiles
    p = int(mesh.shape["x"])
    many, count = 2 if paired else 1, 4 * n_sets
    elem_bytes = 8.0 if paired else 16.0
    if int(_R_SUPER_TILE_BYTES) < (512 << 20):
        r_cap = min(int(_tiles.TILE_BYTES), int(_R_SUPER_TILE_BYTES))
    else:
        scaled = _tiles.static_cap_bytes(
            0.06, floor=int(_R_SUPER_TILE_BYTES), ceil=int(_R_SUPER_TILE_MAX_BYTES))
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
def pull_program(mesh, plan, block: int, paired: bool, with_atoms: bool):
    """Add one q to the per-rank accumulators; ``s`` ``(4, nu, mu)`` are Hermitian faces."""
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
