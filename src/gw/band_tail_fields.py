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
_ROWS = P(("x", "y"), None)
#: ``w_I`` of the first power is ``_HALF[I]`` times weight ``_FIRST[I]`` of the second.
_FIRST = (1, 5, 6, 7, 8)
_HALF = (0.5, 1.0, 1.0, 1.0, 1.0)
_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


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


def make_waves(q_crys, g_int, live, *, cart, plan, position=None) -> tuple[Waves, bool]:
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
    phase = None if position is None else np.exp(2j * np.pi * (np.asarray(position) @ q))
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


def _low_pass(x, grid, g_cart, long_waves):
    """Keep ``|G| < 0.7 long_waves``, fade out to ``long_waves``.  Its own transpose."""
    from common.fft_helpers import SphereBoxPlan
    full = SphereBoxPlan.full(grid)
    g = jnp.sqrt(jnp.sum(g_cart**2, axis=0)).reshape(grid)
    lw = jnp.maximum(jnp.asarray(long_waves, dtype=jnp.float64), jnp.finfo(jnp.float64).tiny)
    w = jnp.cos(0.5 * jnp.pi * jnp.clip((g / lw - 0.7) / 0.3, 0.0, 1.0)) ** 2
    y = full.rbox_to_compact(x.reshape(*x.shape[:-1], *grid) + 0j, norm="forward")
    return jnp.real(full.compact_to_rbox(w * y, norm="forward")).reshape(x.shape)


@lru_cache(maxsize=8)
def _constant_field_rows_program(grid: tuple, has_atoms: bool):
    from common.fft_helpers import SphereBoxPlan
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))

    def _run(theta, kernel, atoms, g_cart, long_waves):
        first = _first_on_box(grid, g_cart)

        def divergence(t):                                  # int conj(w_I F) t_I = int conj(F) c
            g = full.rbox_to_compact(t.reshape(N_LEFT, *grid) + 0j, norm="forward")
            return jnp.real(full.compact_to_rbox(
                jnp.sum(jnp.conj(first) * g, axis=0), norm="forward")).reshape(n_r)
        c = jnp.stack([theta[0, 1], divergence(theta[:, 1]), divergence(theta[:, 5])])
        if has_atoms:
            one = jnp.sum(atoms.basis, axis=1)
            c = c + n_r * spread(jnp.einsum("asr,parq,aq->pas", atoms.basis, kernel, one),
                                 atoms.cover)
        return _low_pass(c, grid, g_cart, long_waves)

    return jax.jit(_run)


def constant_field_rows(theta, kernel, atoms: Atoms | None, g_cart, *, grid, long_waves: float):
    """What the tables give for a constant potential: ``c`` ``(3, n_r)``, kappa = 1, 2, 3.

    ``[H, F] psi`` vanishes when ``F`` is constant, so every function ``c_kappa(r)`` must
    vanish.  It does not quite, because the projector spheres are cut.  At small q a field
    is nearly constant and large (1/q), and the leftover would swamp ``M_3``.
    :func:`right_factors` subtracts ``int conj(F_mu) F_nu c_kappa``, with the part of
    ``c_kappa`` below ``long_waves`` (1/bohr, :func:`_low_pass`).  ``g_cart`` ``(3, n_r)`` is
    :func:`gw.band_tail_moments.box_momenta`.
    """
    grid_t = tuple(int(n) for n in grid)
    return _constant_field_rows_program(grid_t, atoms is not None)(
        theta, kernel, atoms, g_cart, jnp.asarray(long_waves, dtype=jnp.float64))


@lru_cache(maxsize=8)
def _fold_constant_program(grid: tuple, has_atoms: bool):
    from common.fft_helpers import SphereBoxPlan
    full, n_r = SphereBoxPlan.full(grid), int(np.prod(grid))

    def _run(table, constant, kernel, atoms, g_cart, long_waves):
        first = _first_on_box(grid, g_cart)
        constant = _low_pass(constant, grid, g_cart, long_waves)

        def gradient(x):
            g = full.rbox_to_compact(x.reshape(grid) + 0j, norm="forward")
            return jnp.real(full.compact_to_rbox(first * g[None], norm="forward")).reshape(
                N_LEFT, n_r)
        table = jnp.stack([
            t.at[0, 1].add(c[0]).at[:, 1].add(gradient(c[1])).at[:, 5].add(gradient(c[2]))
            for t, c in zip(table, constant)])
        if not has_atoms:
            return table, None
        # atoms.basis is zero on padded sphere slots; no separate live-point mask needed.
        a = n_r * jnp.einsum("asr,epas->epar", atoms.basis, constant[:, :, atoms.index])
        one = jnp.einsum("epar,aq->eparq", a, jnp.sum(atoms.basis, axis=1))
        return table, kernel + 0.5 * (one + jnp.swapaxes(one, -1, -2))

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

def _to_grid(x, waves, plan):
    box = plan.scatter_to_compact(x, waves.index, compact_index=True)
    return plan.compact_to_rbox(box, norm="forward").reshape(*x.shape[:-1], -1)


def _to_waves(y, waves, plan):
    box = plan.rbox_to_compact(y.reshape(*y.shape[:-1], *plan.fft_grid), norm="forward")
    return plan.gather_from_compact(box, waves.index, compact_index=True)


def _on_atoms(f_r, waves, atoms):
    """``basis^T F`` atom by atom: ``(b, n_r)`` to real ``(n_at, 2 b, r)``, re and im apart."""
    s = jnp.take(f_r, atoms.index, axis=1) * waves.phase
    return jnp.einsum("bas,asr->abr", jnp.concatenate([s.real, s.imag]), atoms.basis)


def _off_atoms(c, waves, atoms):
    """The transpose of :func:`_on_atoms` for a stack ``(t, n_at, 2 b, r)``: ``(t, b, n_r)``."""
    s = jnp.einsum("tabr,asr->tbas", c, atoms.basis)
    re, im = jnp.split(s, 2, axis=1)
    return spread(lax.complex(re, im) * jnp.conj(waves.phase), atoms.cover)


def _first(e2):
    return [h * e2[j] if h != 1.0 else e2[j] for j, h in zip(_FIRST, _HALF)]


def right_factors(x, waves: Waves, sets, atoms: Atoms | None, plan):
    """``R (set, 4, b, n_G)``: ``M_kappa[mu, nu] = sum_G conj(F_mu(G)) R[set, kappa, nu, G]``.

    ``x`` ``(b, n_G)`` are fields; any complex combination of fields gives the same
    combination of results.
    """
    n_r = int(np.prod(plan.fft_grid))
    e2 = _to_grid(waves.second[:, None] * x[None], waves, plan)            # (15, b, n_r)
    e1 = _first(e2)
    c = None if atoms is None else _on_atoms(e1[1], waves, atoms)
    left = [h * jnp.conj(waves.second[j]) for j, h in zip(_FIRST, _HALF)]
    out = []
    for theta, constant, kernel in sets:
        # Written out: a contraction over I and J alone would become one tiny matrix
        # product per grid point.
        s1 = [sum(theta[0, j] * e1[j] for j in range(N_LEFT))]
        s2 = [sum(theta[i, j] * e1[j] for j in range(N_LEFT)) for i in range(N_LEFT)]
        s3 = [sum(theta[i, col] * e2[j] for j, col in enumerate(SECOND_POWER))
              for i in range(N_LEFT)]
        extra = [-constant[k] * e1[1] for k in range(3)]
        if c is not None:
            u = _off_atoms(jnp.einsum("tarq,abq->tabr", kernel, c), waves, atoms)
            extra = [a + n_r * u[k] for k, a in enumerate(extra)]
        s1[0], s2[1], s3[1] = s1[0] + extra[0], s2[1] + extra[1], s3[1] + extra[2]
        g = _to_waves(jnp.stack([theta[0, 0] * e1[1], *s1, *s2, *s3]), waves, plan)
        out.append(jnp.stack([g[0], g[1],
                              sum(left[i] * g[2 + i] for i in range(N_LEFT)),
                              sum(left[i] * g[2 + N_LEFT + i] for i in range(N_LEFT))]))
    return jnp.stack(out)


class Pulled(NamedTuple):
    """What :func:`pull_block` accumulates: one table per ``kappa`` and the atomic parts."""

    t0: jax.Array                       # (n_r,)
    t1: jax.Array                       # (5, n_r)
    t2: list                            # 5 x (5, n_r)
    t3: list                            # 5 x (15, n_r)
    kernel: jax.Array | None            # (3, n_at, r, r)


def empty_pull(n_r: int, atoms: Atoms | None) -> Pulled:
    kernel = None
    if atoms is not None:
        n_at, r = int(atoms.basis.shape[0]), int(atoms.basis.shape[2])
        kernel = jnp.zeros((3, n_at, r, r))
    return Pulled(jnp.zeros(n_r), jnp.zeros((N_LEFT, n_r)),
                  [jnp.zeros((N_LEFT, n_r)) for _ in range(N_LEFT)],
                  [jnp.zeros((len(SECOND_POWER), n_r)) for _ in range(N_LEFT)], kernel)


def pull_block(acc: Pulled, y, x, waves: Waves, atoms: Atoms | None, plan) -> Pulled:
    """Add the fields ``x (b, n_G)`` with ``y (4, b, n_G)``, ``y_kappa = conj(S_kappa) F``."""
    e2 = _to_grid(waves.second[:, None] * x[None], waves, plan)
    e1 = _first(e2)
    first = jnp.stack([h * waves.second[j] for j, h in zip(_FIRST, _HALF)])[:, None]
    t = _to_grid(jnp.concatenate([y[:2], first * y[2], first * y[3]]), waves, plan)
    t2, t3 = t[2:2 + N_LEFT], t[2 + N_LEFT:]

    def dot(a, b):                                                  # sum over fields of Re a^* b
        return jnp.sum(a.real * b.real + a.imag * b.imag, axis=0)

    def rows(a, bs):
        return jnp.stack([dot(a, b) for b in bs])
    kernel = acc.kernel
    if atoms is not None:
        # One batched _on_atoms pass streams atoms.basis once instead of 4x.
        b_len = int(e1[1].shape[0])
        stacked = jnp.concatenate([e1[1], t[1], t2[1], t3[1]], axis=0)
        all_c = _on_atoms(stacked, waves, atoms).reshape(
            atoms.basis.shape[0], 2, 4, b_len, atoms.basis.shape[2])
        c, zs = all_c[:, :, 0], all_c[:, :, 1:]
        kernel = kernel + jnp.einsum("adkbr,adbq->karq", zs, c)
    return Pulled(acc.t0 + dot(t[0], e1[1]), acc.t1 + rows(t[1], e1),
                  [old + rows(t2[i], e1) for i, old in enumerate(acc.t2)],
                  [old + rows(t3[i], e2) for i, old in enumerate(acc.t3)], kernel)


def pulled_tables(acc: Pulled):
    """``(table (2, N_LEFT, N_ORB, n_r), constant (2, 3, n_r), kernel (2, 3, n_at, r, r))``.

    Entry 0 belongs to ``sum_m Tr[S_m M_m]``, entry 1 to its slope ``sum_m (m+1)
    Tr[S_(m+1) M_m]``.  The slope needs nothing new: the first power has weight 1 for the
    field itself, so a table of ``S_(m+1)`` contains the one it would give with ``M_m``.
    """
    n_r = int(acc.t0.shape[0])
    half = jnp.asarray(_HALF)[:, None]
    first = np.asarray(_FIRST)
    t2, t3 = jnp.stack(acc.t2), jnp.stack(acc.t3)
    value = jnp.zeros((N_LEFT, N_ORB, n_r)).at[:, SECOND_POWER].set(t3)
    value = value.at[:, :N_LEFT].add(t2).at[0, :N_LEFT].add(acc.t1).at[0, 0].add(acc.t0)
    slope = jnp.zeros((N_LEFT, N_ORB, n_r)).at[:, :N_LEFT].set(3.0 * half * t3[:, first])
    slope = slope.at[0, :N_LEFT].add(2.0 * t2[1]).at[0, 0].add(acc.t1[1])
    zero = jnp.zeros(n_r)
    constant = -jnp.stack([jnp.stack([acc.t1[1], t2[1, 1], t3[1, first[1]]]),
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


def _pair_real(h, partner):
    """:func:`_pair` of fields given by their :func:`real_rows`."""
    m = jnp.take(h, partner, axis=-1)
    return _pair(0.5 * lax.complex(h + m, m - h))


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


@lru_cache(maxsize=4)
def field_program(mesh):
    """``F = v sum_mu zeta_mu (h^-1)^+_(mu nu)`` as rows ``(1, nu, n_G)`` like ``zeta``'s."""
    from lxkit import ordered_psum_scatter
    p = int(mesh.shape["x"])

    def local(zeta, h_inv, v):
        z, h = zeta[0], jnp.conj(h_inv[0])
        n, n_g = z.shape
        width, starts = _wave_chunks(n_g, 32.0 * p * n)
        z = _padded(z, width)

        def product(c):
            if jnp.iscomplexobj(h):
                return h @ c
            both = h @ jnp.concatenate([c.real, c.imag], axis=1)    # one real product
            return lax.complex(*jnp.split(both, 2, axis=1))

        def one(_, start):
            c = lax.dynamic_slice_in_dim(z, start, width, axis=1)
            return None, ordered_psum_scatter(product(_mirrored(c, p)), "y", scatter_dimension=0,
                                              tiled=True)
        _, out = lax.scan(one, None, starts)
        return (jnp.moveaxis(out, 0, 1).reshape(n, -1)[:, :n_g] * v)[None]
    return _compiled(mesh, local, (_BY_ROW, _FACE, P()), _BY_ROW)


@lru_cache(maxsize=4)
def even_program(mesh):
    """The part of ``F`` with ``F(-G-2q) = conj F(G)``, and the largest relative odd part of a row.

    Where V is real the odd part is rounding error of ``zeta``, blown up by ``h^-1`` in the
    directions where V is small.  Without it the matrices are the real parts of the complex ones.
    """
    def local(field, partner):
        f = field[0]
        mirror = jnp.conj(jnp.take(f, partner, axis=-1))
        odd = jnp.sum(jnp.abs(f - mirror) ** 2, axis=-1)
        size = jnp.sum(jnp.abs(f) ** 2, axis=-1)
        worst = jnp.sqrt(jnp.max(odd / jnp.where(size > 0, size, 1.0)))
        return (0.5 * (f + mirror))[None], lax.pmax(worst, ("x", "y"))
    return _compiled(mesh, local, (_BY_ROW, P()), (_BY_ROW, P()))


#: Peak HBM cap for the row super-block buffer ``r_s`` in :func:`moment_program`.
_R_SUPER_TILE_BYTES = 512 << 20


@lru_cache(maxsize=8)
def moment_program(mesh, plan, block: int, paired: bool, n_sets: int, with_atoms: bool):
    """``M_kappa^dagger`` of every orbital set as faces ``(set kappa, nu, mu)``.

    ``block`` complex fields per transform.  Real faces where ``paired``.  Tiles over
    row super-blocks so peak ``r`` HBM stays bounded ``<= 512 MiB`` with zero extra FFTs.
    """
    import runtime.tiles as _tiles
    p = int(mesh.shape["x"])
    many, count = 2 if paired else 1, 4 * n_sets
    elem_bytes = 8.0 if paired else 16.0

    def local(field, waves, sets, atoms):
        f = field[0]
        n, n_g = f.shape
        rows, n_b = many * block, -(-n // (many * block))
        r_cap = min(int(_tiles.TILE_BYTES), _R_SUPER_TILE_BYTES)
        blocks_per_tile = _tiles.tile_units(
            elem_bytes * rows * count * n_g, n_b, cap_bytes=r_cap, balanced=True)
        n_super = -(-n_b // blocks_per_tile)
        r_tile = blocks_per_tile * rows
        width, starts = _wave_chunks(n_g, elem_bytes * p * (r_tile * count + n))
        starts = lax.optimization_barrier(starts)
        x = jnp.pad(f, ((0, n_super * r_tile - n), (0, 0))).reshape(n_super * blocks_per_tile,
                                                                     rows, n_g)
        x = _pair(x) if paired else x
        x_super = x.reshape(n_super, blocks_per_tile, block, n_g)
        left = _padded(real_rows(f) if paired else f, width)

        def right(v):                                               # (rows, set kappa, G)
            r = right_factors(v, waves, sets, atoms, plan).reshape(count, block, n_g)
            r = _unpair(r, waves.partner) if paired else jnp.conj(r)
            return jnp.moveaxis(_padded(r, width), 1, 0)

        def super_step(m_out, args):
            s_idx, x_s = args
            r_s = lax.map(right, x_s).reshape(r_tile, count, -1)

            def add(m_acc, start):
                a = lax.dynamic_slice_in_dim(r_s, start, width, axis=-1)
                b = lax.dynamic_slice_in_dim(left, start, width, axis=-1)
                a = lax.all_gather(a.reshape(-1, width), "y", axis=0, tiled=True)
                return m_acc + a @ _mirrored(b, p).T, None

            m_s, _ = lax.scan(add, jnp.zeros((p * r_tile * count, p * n), left.dtype), starts)
            m_blk = jnp.transpose(m_s.reshape(p, r_tile, count, p * n), (2, 0, 1, 3))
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
    from lxkit import ordered_psum_scatter
    p = int(mesh.shape["x"])
    many = 2 if paired else 1

    def local(acc, field, s, waves, atoms):
        f = field[0]
        n, n_g = f.shape
        rows, n_b = many * block, -(-n // (many * block))
        width, starts = _wave_chunks(n_g, (8.0 if paired else 16.0) * p * n * 5)
        left = _padded(real_rows(f) if paired else f, width)
        # Hoist conjugation and stack all 4 moments so each wave chunk runs 1 GEMM + 1 collective.
        s_eff = s if paired else jnp.conj(s)
        s_mat = jnp.transpose(s_eff.reshape(4, p, n, p * n), (1, 0, 2, 3)).reshape(
            p * 4 * n, p * n)

        def product(_, start):
            c = _mirrored(lax.dynamic_slice_in_dim(left, start, width, axis=-1), p)
            out = ordered_psum_scatter(s_mat @ c, "y", scatter_dimension=0, tiled=True)
            return None, out.reshape(4, n, width)
        _, y = lax.scan(product, None, starts)
        y = jnp.moveaxis(y, 0, 2).reshape(4, n, -1)[..., :n_g]

        def cut(a):                                                 # (blocks, ..., rows, n_G)
            a = jnp.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, n_b * rows - n), (0, 0)])
            return jnp.moveaxis(a.reshape(*a.shape[:-2], n_b, rows, n_g), -3, 0)

        def one(carry, args):
            x, yy = args
            if paired:
                x, yy = _pair(x), _pair_real(yy, waves.partner)
            return pull_block(carry, yy, x, waves, atoms, plan), None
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
        summed = sum_fn(acc)
        out = tab_fn(summed)
        for leaf in jax.tree.leaves(summed):
            if isinstance(leaf, jax.Array) and not leaf.is_deleted():
                leaf.delete()
        return out

    return _run
