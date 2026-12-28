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
import math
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
_PULL_ATOM_CH = np.asarray((4, 15, 17, 22), dtype=np.int32)
#: Target L2 working-set budget (24 MiB, safely within A100 40 MiB L2) for r-tiled contractions.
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


def _on_atoms(f_r, waves, atoms):
    """``basis^T F`` atom by atom: ``(*lead, n_r)`` to real ``(n_at, 2 * prod(lead), r)``."""
    # Gather directly along n_r (never transpose the full (*lead, n_r) grid just to read sphere points).
    m = int(np.prod(f_r.shape[:-1]))
    s = jnp.take(f_r.reshape(m, -1), atoms.index, axis=1)                   # (m, n_at, n_s)
    if waves.phase is not None:
        s = s * waves.phase[None, :, :]
    s_ri = jnp.concatenate([s.real, s.imag], axis=0)                        # (2 m, n_at, n_s)
    return lax.dot_general(s_ri, atoms.basis, (((2,), (1,)), ((1,), (0,))))


def _off_atoms_sphere(kc, waves, atoms, n_r: int, n_sets: int, b: int):
    """Sphere values ``(b, n_sets, 3, n_at, n_s)`` complex128 ready for fused :func:`spread`."""
    # kc: (3 n_sets, n_at, 2 b, r), atoms.basis: (n_at, n_s, r) -> s: (3 n_sets, 2 b, n_at, n_s)
    s = jnp.einsum("tabr,asr->tbas", kc, atoms.basis)
    re, im = jnp.split(s, 2, axis=1)
    sc = lax.complex(re, im)
    if waves.phase is not None:
        sc = sc * jnp.conj(waves.phase)[None, None]
    n_at, n_s = int(atoms.basis.shape[0]), int(atoms.basis.shape[1])
    return jnp.moveaxis((n_r * sc).reshape(n_sets, 3, b, n_at, n_s), 2, 0)


def _choose_r_tile(n_r: int, bytes_per_r: int) -> int:
    """Largest exact divisor of ``n_r`` fitting L2 ``_R_L2_TARGET_BYTES`` (stride-1 ``r`` view).

    Using an exact divisor of ``n_r`` lets ``reshape(..., n_chunks, r_c)`` partition the grid
    with zero padding, zero ``lax.scan``, and zero ``dynamic_update_slice``; rare prime-like
    ``n_r`` without a suitable divisor falls back to a 256-aligned prefix + untiled remainder.
    """
    n_r = int(n_r)
    if n_r <= 256:
        return n_r
    target = max(256, int(_R_L2_TARGET_BYTES // max(1, int(bytes_per_r))))
    if n_r <= target:
        return n_r
    lim = int(math.isqrt(n_r))
    best = 0
    for d in range(1, lim + 1):
        if n_r % d == 0:
            q = n_r // d
            if d <= target and d > best:
                best = d
            if q <= target and q > best:
                best = q
    if best >= 256 or best * 4 >= target:
        return best
    return max(256, min(n_r, (target // 256) * 256))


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

    Keeps ``n_r`` contiguous stride-1 as the innermost axis throughout (zero ``moveaxis(r->0)``,
    zero batched ``dot_general``/``gemmSN``, zero ``r_chunk`` ``lax.scan``, zero ``y_init``
    zero-fill, zero ``dynamic_update_slice``).  Computes ``(y0, y1, y2)`` via algebraic reuse
    ``s1[0] == s2[0] - const[0]*F + u[0]``, transforms and frees ``y01`` and ``y2`` before
    materializing ``y3``, and tiles ``r`` into large L2-resident exact-divisor slabs so both
    ``theta`` and ``e2_14[b]`` stay L2-resident with ``b``-independent working set.
    """
    n_r = int(np.prod(plan.fft_grid))
    b = int(x.shape[0])
    n_sets = len(sets)
    sec14_box = _scatter_second_14(waves, plan) if _sec14_box is None else _sec14_box
    x_box = plan.scatter_to_compact(x, waves.index, compact_index=True)     # (b, kx, ky, kz)
    # Direct (b, 14, n_r) output from IFFT: zero transpose and b-outer L2 reuse of theta.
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
    thetas = tuple(s.theta for s in sets)
    consts = tuple(s.constant for s in sets)

    def _y2_slice(e_sl, ths, cos, r_len: int, r_c: int):
        n_ch = r_len // r_c
        if n_ch == 1:
            e1_0 = -0.25 * (e_sl[:, 8] + e_sl[:, 11] + e_sl[:, 13])         # (b, r_len)

            def _one(th, co):
                t1 = th[:, 1] - mask_i1[:, None] * co[1][None, :]
                return (
                    th[:, 0][None, :, :] * e1_0[:, None, :]
                    + t1[None, :, :] * e_sl[:, 4][:, None, :]
                    + th[:, 2][None, :, :] * e_sl[:, 5][:, None, :]
                    + th[:, 3][None, :, :] * e_sl[:, 6][:, None, :]
                    + th[:, 4][None, :, :] * e_sl[:, 7][:, None, :]
                )                                                           # (b, 5, r_len)

            if n_sets == 1:
                return _one(ths[0], cos[0])[:, None, :, :]
            return jnp.stack([_one(t, c) for t, c in zip(ths, cos)], axis=1)

        def _eb(k: int):
            return jnp.swapaxes(e_sl[:, k].reshape(b, n_ch, r_c), 0, 1)     # (n_ch, b, r_c)

        e1_0 = -0.25 * (_eb(8) + _eb(11) + _eb(13))
        e4, e5, e6, e7 = _eb(4), _eb(5), _eb(6), _eb(7)

        def _one(th, co):
            def _tb(j: int):
                return jnp.swapaxes(th[:, j].reshape(N_LEFT, n_ch, r_c), 0, 1)

            c1 = co[1].reshape(n_ch, r_c)
            t1 = _tb(1) - mask_i1[None, :, None] * c1[:, None, :]
            return (
                _tb(0)[:, None, :, :] * e1_0[:, :, None, :]
                + t1[:, None, :, :] * e4[:, :, None, :]
                + _tb(2)[:, None, :, :] * e5[:, :, None, :]
                + _tb(3)[:, None, :, :] * e6[:, :, None, :]
                + _tb(4)[:, None, :, :] * e7[:, :, None, :]
            )                                                               # (n_ch, b, 5, r_c)

        y2_ch = (_one(ths[0], cos[0])[:, :, None, :, :] if n_sets == 1
                 else jnp.stack([_one(t, c) for t, c in zip(ths, cos)], axis=2))
        y2_ch = lax.optimization_barrier(y2_ch)
        return jnp.moveaxis(y2_ch, 0, -2).reshape(b, n_sets, N_LEFT, r_len)

    def _y3_slice(e_sl, ths, cos, r_len: int, r_c: int):
        n_ch = r_len // r_c
        if n_ch == 1:
            def _one(th, co):
                h15 = -0.5 * th[:, 15]
                t5 = th[:, 5] - mask_i1[:, None] * co[2][None, :]
                acc = th[:, 0][None, :, :] * e_sl[:, 0][:, None, :]
                for k in range(1, 14):
                    col = k + 1
                    w = t5 if k == 4 else (th[:, col] + h15 if k in (8, 11, 13) else th[:, col])
                    acc = acc + w[None, :, :] * e_sl[:, k][:, None, :]
                return acc                                                  # (b, 5, r_len)

            if n_sets == 1:
                return _one(ths[0], cos[0])[:, None, :, :]
            return jnp.stack([_one(t, c) for t, c in zip(ths, cos)], axis=1)

        def _eb(k: int):
            return jnp.swapaxes(e_sl[:, k].reshape(b, n_ch, r_c), 0, 1)     # (n_ch, b, r_c)

        es = [_eb(k) for k in range(14)]

        def _one(th, co):
            def _tb(j: int):
                return jnp.swapaxes(th[:, j].reshape(N_LEFT, n_ch, r_c), 0, 1)

            h15 = -0.5 * _tb(15)
            c2 = co[2].reshape(n_ch, r_c)
            t5 = _tb(5) - mask_i1[None, :, None] * c2[:, None, :]
            acc = _tb(0)[:, None, :, :] * es[0][:, :, None, :]
            for k in range(1, 14):
                col = k + 1
                w = t5 if k == 4 else (_tb(col) + h15 if k in (8, 11, 13) else _tb(col))
                acc = acc + w[:, None, :, :] * es[k][:, :, None, :]
            return acc                                                      # (n_ch, b, 5, r_c)

        y3_ch = (_one(ths[0], cos[0])[:, :, None, :, :] if n_sets == 1
                 else jnp.stack([_one(t, c) for t, c in zip(ths, cos)], axis=2))
        y3_ch = lax.optimization_barrier(y3_ch)
        return jnp.moveaxis(y3_ch, 0, -2).reshape(b, n_sets, N_LEFT, r_len)

    def _run_tiled(slice_fn, bytes_per_r: int):
        r_c = _choose_r_tile(n_r, bytes_per_r)
        rem = n_r % r_c
        if rem == 0:
            return slice_fn(e2_14, thetas, consts, n_r, r_c)
        main = n_r - rem
        y_main = slice_fn(
            e2_14[:, :, :main], tuple(t[:, :, :main] for t in thetas),
            tuple(c[:, :main] for c in consts), main, r_c)
        y_rem = slice_fn(
            e2_14[:, :, main:], tuple(t[:, :, main:] for t in thetas),
            tuple(c[:, main:] for c in consts), rem, rem)
        return jnp.concatenate([y_main, y_rem], axis=-1)

    def _add_atom_ch1(y, k_atom: int):
        if s_atom is None:
            return y
        u_k = spread(s_atom[:, :, k_atom], atoms.cover)                     # (b, n_sets, n_r)
        return jnp.concatenate([
            y[:, :, 0:1], (y[:, :, 1] + u_k)[:, :, None], y[:, :, 2:],
        ], axis=2)

    # Active L2 working set per r (independent of b!): theta_s2 (200*n_sets B) + const (8*n_sets B)
    # + 7 complex e2 channels for one b (112 B).  Apply atom channel 1 before reading y2[:, :, 0]
    # (untouched by u_1) so moveaxis(y2_ch) + _add_atom_ch1 fuses into one single coalesced pass.
    y2 = _add_atom_ch1(_run_tiled(_y2_slice, 208 * n_sets + 112), 1)        # (b, n_sets, 5, n_r)
    y0 = (thetas[0][0, 0][None, None, :] * e2_14[:, 4:5, :] if n_sets == 1
          else jnp.stack([th[0, 0][None, :] * e2_14[:, 4] for th in thetas], axis=1))
    c0_f = (consts[0][0][None, None, :] * e2_14[:, 4:5, :] if n_sets == 1
            else jnp.stack([co[0][None, :] * e2_14[:, 4] for co in consts], axis=1))
    y1 = y2[:, :, 0] - c0_f
    if s_atom is not None:
        y1 = y1 + spread(s_atom[:, :, 0], atoms.cover)
    g01 = _to_waves(jnp.stack([y0, y1], axis=2), waves, plan)               # (b, n_sets, 2, n_g)
    g2_raw = _to_waves(y2, waves, plan)                                     # (b, n_sets, 5, n_g)

    # y01 and y2 are now dead before y3 is allocated (active L2 set: theta_s3 600*n_sets + 224 B/r).
    y3 = _add_atom_ch1(_run_tiled(_y3_slice, 608 * n_sets + 224), 2)        # (b, n_sets, 5, n_r)
    g3_raw = _to_waves(y3, waves, plan)                                     # (b, n_sets, 5, n_g)

    left = _left_weights(waves) if _left is None else _left
    g0 = jnp.swapaxes(g01[:, :, 0], 0, 1)
    g1 = jnp.swapaxes(g01[:, :, 1], 0, 1)
    g2 = jnp.swapaxes(sum(left[i] * g2_raw[:, :, i] for i in range(N_LEFT)), 0, 1)
    g3 = jnp.swapaxes(sum(left[i] * g3_raw[:, :, i] for i in range(N_LEFT)), 0, 1)
    return jnp.stack([g0, g1, g2, g3], axis=1)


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

    Keeps ``n_r`` contiguous stride-1 as the innermost axis throughout (zero ``moveaxis(r->0)``,
    zero batched ``dot_general``/``gemmSN``/``cutlass_32x32``, zero ``r_chunk`` ``lax.scan``,
    zero ``dynamic_update_slice``).  Tiles ``r`` via exact-divisor zero-copy reshapes so the
    active 5-channel ``t``/``e1`` operand stays L2-resident inside each column reduction over ``b``.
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
        # Gather only the 4 atom channels directly from `both` at sphere points (zero full-grid copy/transpose).
        all_c = _on_atoms(jnp.take(both, _PULL_ATOM_CH, axis=0), waves, atoms).reshape(
            atoms.basis.shape[0], 2, 4, b, atoms.basis.shape[2])
        c, zs = all_c[:, :, 0], all_c[:, :, 1:]
        kernel = kernel + jnp.einsum("adkbr,adbq->karq", zs, c)

    def _dot_slice(e_sl, t_sl, r_len: int, r_c: int):
        n_ch = r_len // r_c
        d0 = jnp.sum(t_sl[0].real * e_sl[4].real + t_sl[0].imag * e_sl[4].imag, axis=0)
        if n_ch == 1:
            e1_0 = -0.25 * (e_sl[8] + e_sl[11] + e_sl[13])
            e1 = jnp.concatenate([e1_0[None], e_sl[4:8]], axis=0)           # (5, b, r_len)
            d12 = jnp.sum(
                t_sl[1:7, None].real * e1[None, :].real
                + t_sl[1:7, None].imag * e1[None, :].imag,
                axis=2)                                                     # (6, 5, r_len)
            # j outer, i inner keeps 5-channel t[7:12] resident across j = 0..13.
            d3_14_ji = jnp.sum(
                e_sl[:, None].real * t_sl[None, 7:12].real
                + e_sl[:, None].imag * t_sl[None, 7:12].imag,
                axis=2)                                                     # (14, 5, r_len)
            d3_14 = jnp.swapaxes(lax.optimization_barrier(d3_14_ji), 0, 1)  # (5, 14, r_len)
        else:
            # Each reshape->moveaxis keeps r_c innermost and has a single reduction consumer
            # so XLA fuses it as stride-1 index arithmetic with zero materialized transpose.
            t16_c = jnp.moveaxis(t_sl[1:7].reshape(6, b, n_ch, r_c), 2, 0)  # (n_ch, 6, b, r_c)
            e1_0_c = -0.25 * (
                jnp.moveaxis(e_sl[8].reshape(b, n_ch, r_c), 1, 0)
                + jnp.moveaxis(e_sl[11].reshape(b, n_ch, r_c), 1, 0)
                + jnp.moveaxis(e_sl[13].reshape(b, n_ch, r_c), 1, 0)
            )                                                               # (n_ch, b, r_c)
            e47_c = jnp.moveaxis(e_sl[4:8].reshape(4, b, n_ch, r_c), 2, 0)  # (n_ch, 4, b, r_c)
            e1_c = jnp.concatenate([e1_0_c[:, None], e47_c], axis=1)        # (n_ch, 5, b, r_c)
            d12_c = jnp.sum(
                t16_c[:, :, None].real * e1_c[:, None, :].real
                + t16_c[:, :, None].imag * e1_c[:, None, :].imag,
                axis=3)                                                     # (n_ch, 6, 5, r_c)
            e14_c = jnp.moveaxis(e_sl.reshape(14, b, n_ch, r_c), 2, 0)      # (n_ch, 14, b, r_c)
            t712_c = jnp.moveaxis(t_sl[7:12].reshape(5, b, n_ch, r_c), 2, 0)  # (n_ch, 5, b, r_c)
            d3_14_c = jnp.sum(
                e14_c[:, :, None].real * t712_c[:, None, :].real
                + e14_c[:, :, None].imag * t712_c[:, None, :].imag,
                axis=3)                                                     # (n_ch, 14, 5, r_c)
            d12_c, d3_14_c = lax.optimization_barrier((d12_c, d3_14_c))
            d12 = jnp.moveaxis(d12_c, 0, -2).reshape(6, N_LEFT, r_len)
            d3_14 = jnp.transpose(d3_14_c, (2, 1, 0, 3)).reshape(N_LEFT, 14, r_len)
        d3_1 = -0.5 * (d3_14[:, 8] + d3_14[:, 11] + d3_14[:, 13])           # (5, r_len)
        d3 = jnp.concatenate([d3_14[:, :1], d3_1[:, None], d3_14[:, 1:]], axis=1)
        return jnp.concatenate([
            d0[None],
            d12.reshape(6 * N_LEFT, r_len),
            d3.reshape(N_LEFT * len(SECOND_POWER), r_len),
        ], axis=0)                                                          # (106, r_len)

    # Active L2 working set per r: 5 resident complex channels + 1 streamed channel (6*16*b B)
    # + 106 float64 output rows.
    r_c = _choose_r_tile(n_r, 6 * 16 * b + _PULLED_ROWS * 8)
    rem = n_r % r_c
    if rem == 0:
        delta = _dot_slice(e2_14, t, n_r, r_c)
    else:
        main = n_r - rem
        delta = jnp.concatenate([
            _dot_slice(e2_14[:, :, :main], t[:, :, :main], main, r_c),
            _dot_slice(e2_14[:, :, main:], t[:, :, main:], rem, rem),
        ], axis=1)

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
