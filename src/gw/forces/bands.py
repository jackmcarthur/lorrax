"""The stored bands: pairs of an outer state and an internal band, and what they give back.

Everything the stored bands contribute is a sum of separable terms

    E = (1/N_k) sum_q sum_k sum_na  f(e_n) g(e_a)  <a,k+q| F |n,k> Z_q <F n,k|a,k+q> ,

one per time and one per power of ``e_a - e_n``.  Outer states ``n`` are the occupied ones (chi0) or the
carriers (Sigma), internal ones ``a`` all stored bands.  Backwards, with ``Z`` given, two operators appear,

    T = sum_n f(e_n) F |n> Z <n| F^+   on the internal bands,     Y = sum_a g(e_a) F^+ |a> Z^+ <a| F   on the outer.

In both, one leg is the varied orbital.  Its products with other orbitals were never fitted by the
interpolation vectors, so that leg stays on the FFT grid; only the other one is taken at the points.
Cost: a product ``N_mu^2 N_G`` per matrix ``Z``, two products ``N_mu N_G N_band`` per ``g``, a few smaller ones, and one
transform per point for every ``Z`` and two for every ``f`` and ``g``.

An exciton of a defect has two or three outer states.  For so few it is cheaper to take one after the other with the fields,
:meth:`Backward.few`: three products ``N_mu N_G N_band`` and three transforms per field and state, whatever the number of
matrices.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from math import comb

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding

from common import collectives
from common.q_sweep import ParkedArraySet

from ..band_tail_crystal import here
from ..degen_average import TOL_DEGENERACY_RY
from ..wave_rows import real_rows_sharded_program
from .planewaves import (
    FACE, REP, ROWS, Convolution, Orbitals, RealGammaGauge, _compiled, _concat_rows_local_program,
    _contiguous_to_cyclic_rows, _energy_diff_program, _multiplet_groups, _padded, _part_padded_program,
    _part_program, _scatter_face_cols_program,
    _slice_mirrored_local_program, _slice_rows_local_program, _wave_chunks,
    at_points, build_real_gamma_gauge, combine, combine_all, complex_rows, device_face, device_rows, everywhere,
    is_hybrid_occ_prefix,
    join, load_orbital_rows, load_orbitals, make_real_gamma_orbitals, mirror_rows, overlaps, part,
    part_spin_up, partners, parts, piece, project_out_rows, read_spheres, row_products, split, zeros)
from .quadrature import N_POWERS, CarrierRule, channels


def _aside_needed(prep) -> bool:
    if hasattr(prep, "aside_needed"):
        return bool(prep.aside_needed())
    roomy_fn = getattr(prep, "roomy", None)
    return not (callable(roomy_fn) and roomy_fn())


def _eff_target(prep) -> float:
    budget = float(getattr(prep, "device_budget", 0.0) or 0.0)
    target = float(getattr(prep, "dyson_target_bytes", budget) or budget)
    return min(budget, target) if budget > 0.0 else target


def _rows_shape(orbitals) -> tuple[int, int, int]:
    if hasattr(orbitals, "rows_shape"):
        return tuple(int(d) for d in orbitals.rows_shape)
    return tuple(int(d) for d in orbitals.rows.shape)


def _raw_rows(orbitals):
    return orbitals.raw_rows if hasattr(orbitals, "raw_rows") else getattr(orbitals, "rows", None)


def _raw_split(orbitals):
    return orbitals.raw_split if hasattr(orbitals, "raw_split") else getattr(orbitals, "split", None)


def _temp_rows_ctx(orbitals):
    return orbitals.temp_rows() if hasattr(orbitals, "temp_rows") else nullcontext(orbitals.rows)


def _temp_split_ctx(orbitals):
    return orbitals.temp_split() if hasattr(orbitals, "temp_split") else nullcontext(orbitals.split)


def _detach_occupied_view(bands, occupied):
    """If ``occupied`` is a lazy view of ``bands``, materialize its slice onto ``occupied`` before parking ``bands``."""
    if occupied is None or occupied is bands or getattr(occupied, "_parent", None) is not bands:
        return None
    had_r = occupied.__dict__.get("rows") is not None
    had_s = occupied.__dict__.get("split") is not None
    if had_r or had_s:
        return None
    if occupied.real_gamma:
        sp = occupied._materialize_split()
        object.__setattr__(occupied, "split", sp)
        return (occupied, False, True)
    r = occupied._materialize_rows()
    sp = occupied._materialize_split()
    object.__setattr__(occupied, "rows", r)
    if sp is not None:
        object.__setattr__(occupied, "split", sp)
    return (occupied, r is not None, sp is not None)


def _reattach_occupied_view(info) -> None:
    """Drop temporary slices materialized by :func:`_detach_occupied_view` back to a zero-byte lazy view."""
    if info is None:
        return
    from common.host_spill import safe_delete
    occupied, made_r, made_s = info
    if made_r:
        r = occupied.__dict__.get("rows")
        object.__setattr__(occupied, "rows", None)
        safe_delete(r)
    if made_s:
        sp = occupied.__dict__.get("split")
        object.__setattr__(occupied, "split", None)
        safe_delete(sp)


def _park_target_arrays(prep, targets: list[tuple[object, str]], *, tag: str):
    """Park live ``jax.Array`` attributes listed in ``targets`` via ``prep._park_arrays`` / ``ParkedArraySet``."""
    slots: list[tuple[object, str, int]] = []
    unique: list[jax.Array] = []
    seen: dict[int, int] = {}
    for owner, attr in targets:
        if owner is None:
            continue
        d = getattr(owner, "__dict__", None)
        val = d.get(attr) if isinstance(d, dict) else getattr(owner, attr, None)
        if not (isinstance(val, jax.Array) and not val.is_deleted()):
            continue
        uid = id(val)
        idx = seen.get(uid)
        if idx is None:
            idx = len(unique)
            seen[uid] = idx
            unique.append(val)
        slots.append((owner, attr, idx))
    if not unique:
        return None
    for owner, attr, _ in slots:
        object.__setattr__(owner, attr, None)
    try:
        if hasattr(prep, "_park_arrays"):
            parked, host_b = prep._park_arrays(unique, tag=tag, kind="other")
            use_prep = True
        else:
            parked = ParkedArraySet.park(
                unique, mesh=getattr(prep, "mesh", None), live_host_bytes=0.0, tag=tag, delete=True,
            )
            host_b = float(parked.host_bytes)
            use_prep = False
    except BaseException:
        for owner, attr, idx in slots:
            if not unique[idx].is_deleted():
                object.__setattr__(owner, attr, unique[idx])
        raise
    del unique
    return (parked, host_b, slots, use_prep)


def _restore_target_arrays(prep, handle) -> None:
    if handle is None:
        return
    parked, host_b, slots, use_prep = handle
    restored = prep._restore_arrays(parked, host_b, kind="other") if use_prep else parked.restore(consume=True)
    for owner, attr, idx in slots:
        object.__setattr__(owner, attr, restored[idx])


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Term:
    """``share f g``, with matrix ``cos`` for its real part and ``sin`` for the imaginary one, if there is any.

    All weights are ``(n_k, stored bands)``; those of the outer states include their own weight.  Backwards, neighbours
    with the same ``block`` (else the same ``cos``) run together, and an array that several of them share counts once.
    """

    cos: int
    sin: int | None
    f: np.ndarray
    df: np.ndarray                      # d/de_n
    g: np.ndarray
    dg: np.ndarray                      # d/de_a
    share: float = 1.0
    block: int | None = None


def response_terms(energy, n_occ: int, times, first: int = 0):
    """chi0: ``exp(i t (e_a - e_i))`` for occupied ``i`` and empty ``a``."""
    filled = np.arange(energy.shape[1]) < n_occ
    for (cos, sin), t in zip(channels(times), times):
        f = filled * np.exp(-1.0j * t * np.minimum(energy, 0.0))
        g = ~filled * np.exp(1.0j * t * np.maximum(energy, 0.0))
        yield Term(first + cos, None if sin is None else first + sin, f, -1.0j * t * f, g, 1.0j * t * g)


def power_terms(energy, weight, first: int):
    """``(e_a - e_n)^kappa`` over all stored bands, in channels ``first + kappa``: four powers of either energy."""
    outer = [(weight * (-energy) ** p, -p * weight * (-energy) ** max(p - 1, 0)) for p in range(N_POWERS)]
    inner = [(energy**m, m * energy ** max(m - 1, 0)) for m in range(N_POWERS)]
    for kappa in range(N_POWERS):
        for m in range(kappa + 1):
            yield Term(first + kappa, None, *outer[kappa - m], *inner[m], share=comb(kappa, m), block=first)


def carrier_terms(energy, n_occ: int, weight, gap: float, rule: CarrierRule, outer=None):
    """Sigma_c: ``X = e_a - e_n`` with internal electrons, which count negative, ``e_n - e_a`` with holes.

    ``outer``: ``(e_n, where Sigma_c is read)``, if the outer states are not the bands of ``energy``.  From there it is
    a straight line in ``e_n``.
    """
    filled, first = np.arange(energy.shape[1]) < n_occ, 0
    own, read = (np.where(weight != 0.0, e, 0.0) for e in (outer or (energy, energy)))       # no overflow of others
    for window in rule.windows:
        kinds = []
        for inside, x, sign, (low, high) in ((~filled, energy - gap, 1.0, window.electrons),
                                             (filled, -energy, -1.0, window.holes)):
            inside = inside & (np.maximum(x, 0.0) >= low) & (x < high)
            if inside.any() or not kinds:
                kinds.append((inside, np.where(inside, np.maximum(x, 0.0), 0.0), sign))
        for (cos, sin), t in zip(channels(window.times), window.times):
            for inside, x, sign in kinds:
                g = inside * np.exp(1.0j * t * x)
                f = -sign * weight * np.exp(-sign * 1.0j * t * (read - (gap if sign > 0 else 0.0)))
                df = -sign * 1.0j * t * f
                yield Term(first + cos, None if sin is None else first + sin,
                           f + df * (own - read), df, g, sign * 1.0j * t * g)
        first += sum(1 if sin is None else 2 for _, sin in channels(window.times))


def exchange_term(energy, n_occ: int, weight, channel: int) -> Term:
    """The bare exchange: occupied internal states, no times."""
    filled, zero = (np.arange(energy.shape[1]) < n_occ) * np.ones(energy.shape), np.zeros(energy.shape)
    return Term(channel, None, weight, zero, filled, zero)


# ---------------------------------------------------------------------------
# First-order mixing
# ---------------------------------------------------------------------------

def add_mixing(total, operator, energy, weight, slope, mesh):
    """``total += O[m, n] (w_m - w_n) / (e_m - e_n)``, the slope of ``w`` where energies agree.

    ``sum_n w(e_n) <n|O|n>`` changes with the Hamiltonian by ``sum_mn`` of this times ``<n|dH|m>``, as long as
    the space of these states stays the same.
    """
    return _energy_diff_program(mesh, "weighted")(
        total, operator, *(everywhere(x, mesh) for x in (energy, weight, slope)))


def _weights_are_real(arrays) -> bool:
    """Whether every array in ``arrays`` has negligible imaginary part."""
    for x in arrays:
        arr = np.asarray(x)
        if np.iscomplexobj(arr):
            scale = max(float(np.abs(arr).max()) if arr.size else 0.0, 1.0e-300)
            if float(np.abs(arr.imag).max()) > 1.0e-15 * scale:
                return False
    return True


class Outer:
    """Outer states and what the terms leave on them.

    ``dE = sum_mn mixing[m, n] <n|dH|m>`` for changes of these states among themselves, and
    ``sum_n 2 Re <dn|open_n>`` for all others.
    """

    def __init__(self, orbitals: Orbitals, mesh):
        self.orbitals, self.mesh = orbitals, mesh
        self.by_point = collectives.transpose_xy(orbitals.points, mesh)
        n_k, n = orbitals.energy.shape
        self.mixing = zeros((n_k, n, n), FACE, mesh)
        self.open = zeros(_rows_shape(orbitals), ROWS, mesh)

    def add(self, rows, f, df, *, ov=None) -> None:
        """``sum_n f(e_n) <n|O|n>`` with ``rows = O|n>`` (optionally reusing precomputed ``ov = <n|O|m>``)."""
        o = self.orbitals
        if ov is None:
            with _temp_rows_ctx(o) as o_rows:
                ov = overlaps(o_rows, rows, self.mesh)
        self.mixing = add_mixing(self.mixing, ov, o.energy, f, df, self.mesh)
        self.open = self.open + rows * everywhere(np.asarray(f)[..., None], self.mesh)


# ---------------------------------------------------------------------------
# Backwards
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _pack_face_cols_program(mesh, count: int):
    """Interleave ``count`` ``FACE`` matrices ``(q, m, n)`` along columns -> ``(q, m, count * n)`` (0 collectives)."""
    return _compiled(
        mesh,
        lambda *mats: jnp.stack(mats, axis=-1).reshape(mats[0].shape[0], mats[0].shape[1], -1),
        (FACE,) * count,
        FACE,
    )


@lru_cache(maxsize=8)
def _unpack_face_cols_program(mesh, count: int):
    """Split a wider ``FACE`` matrix ``(q, m, count * n)`` back into ``count`` ``(q, m, n)`` faces (0 collectives)."""
    def _unpack_face_cols_local(wide):
        q, m, cn = wide.shape
        x = wide.reshape(q, m, cn // count, count)
        return tuple(x[:, :, :, i] for i in range(count))
    return _compiled(mesh, _unpack_face_cols_local, (FACE,), (FACE,) * count)


def _matmul_frame_batch(frame, mats: list, mesh, *, device_budget: float) -> list:
    """Compute ``[frame @ m for m in mats]`` in ONE wider ``panel_matmul`` when memory permits."""
    from common.host_spill import safe_delete
    from distrib_la import matmul
    k = len(mats)
    if k == 0:
        return []
    if k == 1:
        return [matmul(frame, mats[0], mesh=mesh, batched_route="auto")]
    want_cplx = jnp.iscomplexobj(frame) or any(jnp.iscomplexobj(m) for m in mats)
    frame_use = frame.astype(jnp.complex128) if (want_cplx and not jnp.iscomplexobj(frame)) else frame
    mats_use = [m.astype(jnp.complex128) if (want_cplx and not jnp.iscomplexobj(m)) else m for m in mats]
    mat_bytes = float(frame_use.nbytes) / max(1, int(mesh.size))
    if device_budget > 0.0 and 2.0 * float(k) * mat_bytes <= 0.15 * float(device_budget):
        wide_in = _pack_face_cols_program(mesh, k)(*mats_use)
        try:
            wide_out = matmul(frame_use, wide_in, mesh=mesh, batched_route="auto")
        finally:
            safe_delete(wide_in)
        try:
            return list(_unpack_face_cols_program(mesh, k)(wide_out))
        finally:
            safe_delete(wide_out)
    return [matmul(frame_use, m, mesh=mesh, batched_route="auto") for m in mats_use]


@lru_cache(maxsize=1)
def _add_into_program():
    return jax.jit(lambda total, x: total + x, donate_argnums=(0,))


@lru_cache(maxsize=1)
def _add_weighted_program():
    return jax.jit(lambda total, x, weight: total + x * weight, donate_argnums=(0,))


@lru_cache(maxsize=8)
def _slice_leading_rows_program(mesh, n_out: int):
    """Extract global rows ``0 .. n_keep - 1`` (zero-padded to ``n_out``) from a ``ROWS`` array."""
    from lxkit import ordered_psum_scatter
    ranks = int(mesh.size)
    o_loc = int(n_out) // ranks

    def _slice_leading_rows_local(rows, n_keep):
        _, b_loc, n_g = rows.shape
        r = lax.axis_index(("x", "y"))
        g_idx = jnp.arange(n_out, dtype=jnp.int32)
        valid = g_idx < n_keep
        owner = g_idx // b_loc
        mine = valid & (owner == r)
        pos = jnp.where(mine, g_idx - owner * b_loc, 0)
        width, starts = _wave_chunks(n_g, float(rows.dtype.itemsize) * n_out)

        def one_k(row_k):
            def step(_, start):
                blk = lax.dynamic_slice_in_dim(row_k, start, width, axis=1)
                gathered = jnp.where(mine[:, None], blk[pos], jnp.zeros((), dtype=rows.dtype))
                return None, ordered_psum_scatter(gathered, ("x", "y"), scatter_dimension=0, tiled=True)
            _, chunks = lax.scan(step, None, starts, unroll=1)
            return jnp.moveaxis(chunks, 0, 1).reshape(o_loc, -1)[:, :n_g]
        return lax.map(one_k, _padded(rows, width))
    return _compiled(mesh, _slice_leading_rows_local, (ROWS, REP), ROWS)


@lru_cache(maxsize=2)
def _real_gamma_rows_err_program(mesh):
    """Return ``(max|c(G) - conj(c(-G))|, max|c(G)|)`` for ``ROWS`` ``(1, nb, n_g)``."""
    def _real_gamma_rows_err_local(rows, partner):
        c = rows[0]
        diff = jnp.abs(c - jnp.conj(jnp.take(c, partner[0], axis=-1)))
        return lax.pmax(jnp.stack([jnp.max(diff), jnp.max(jnp.abs(c))]), ("x", "y"))

    return _compiled(mesh, _real_gamma_rows_err_local, (ROWS, REP), REP)


def is_real_gamma_rows(rows, partner, mesh, *, tol: float = 1.0e-11) -> bool:
    """True iff ``ROWS`` ``(1, nb, n_g)`` obeys ``c(-G) == conj(c(G))`` within ``tol``."""
    if int(rows.shape[0]) != 1 or int(rows.shape[1]) == 0 or int(rows.shape[2]) == 0:
        return False
    if not jnp.iscomplexobj(rows):
        return True
    err, scale = (float(v) for v in np.asarray(jax.device_get(_real_gamma_rows_err_program(mesh)(rows, partner))))
    return bool(np.isfinite(err) and np.isfinite(scale) and err <= float(tol) * max(scale, 1.0e-300))


def _slice_leading_rows(rows, n_keep: int, n_out: int, mesh):
    """Extract leading ``n_keep`` rows zero-padded to ``n_out`` (multiple of ``mesh.size``) on ``ROWS``."""
    if int(rows.shape[1]) == int(n_out) and int(n_keep) == int(n_out):
        return rows
    return _slice_leading_rows_program(mesh, int(n_out))(rows, everywhere(np.int32(n_keep), mesh))


#: Share of agreed free room that transient mirrored basis rows may occupy.
_MIRRORED_ROWS_ROOM_FRAC = 0.1
#: Share of agreed free room that cached ``y``-mirrored ``fields`` may occupy (Safe Lever 1).
_MIRRORED_FIELDS_ROOM_FRAC = 0.25
#: Explicit post-mirror free-room safety floor for ``acquire_mirrored_fields``:
#: ``room - p * shard_bytes >= max(0.35 * device_budget, 8 GiB)``.
_MIRRORED_FIELDS_SAFETY_FLOOR_FRAC = 0.35
_MIRRORED_FIELDS_SAFETY_FLOOR_BYTES = 8 << 30


def _maybe_mirror_rows(rows, mesh, room: float | None):
    """Mirror ``rows`` to ``MIRRORED_ROWS`` if ``p > 1`` and ``p * shard_bytes <= 0.1 * room``."""
    p = int(mesh.shape["x"])
    if p <= 1 or rows is None or room is None or float(room) <= 0.0:
        return None
    shard_bytes = float(rows.nbytes) / max(1, int(mesh.size))
    if float(p) * shard_bytes > _MIRRORED_ROWS_ROOM_FRAC * float(room):
        return None
    return mirror_rows(rows, mesh)


def _real_gamma_gauge_compatible(energy, count: int, n_occ: int, *, carriers=None, kernel=None) -> bool:
    """Whether rotating degenerate Gamma multiplets via :class:`RealGammaGauge` preserves ``carriers`` and ``kernel``.

    Forward carrier sums read unrotated WFN orbitals weighted by ``carriers[0]``, while ``Kernel.rest``
    subtracts the diagonal ``carriers`` from rotated ``kernel.density_matrix[0]``.  Rotating a degenerate
    Gamma multiplet leaves both invariant iff ``carriers[0]`` is constant across every degenerate multiplet
    and ``kernel.density_matrix[0]`` is a scalar multiple of identity on every degenerate multiplet.
    """
    if carriers is None and kernel is None:
        return True
    e_arr = np.asarray(energy, dtype=np.float64)
    if e_arr.ndim != 2 or e_arr.shape[0] != 1 or int(count) <= 0:
        return True
    n_b = min(int(count), int(e_arr.shape[1]))
    n_chk = n_b
    if kernel is not None:
        n_chk = min(int(e_arr.shape[1]), max(n_b, int(kernel.stop)))
    groups = _multiplet_groups(e_arr[0], n_chk, n_occ=int(n_occ), tol=TOL_DEGENERACY_RY)
    if carriers is not None:
        c_arr = np.asarray(carriers)
        if c_arr.ndim == 2 and c_arr.shape[0] >= 1:
            p0 = np.zeros(n_b, dtype=np.result_type(c_arr.dtype, np.float64))
            n_c = min(n_b, int(c_arr.shape[1]))
            p0[:n_c] = c_arr[0, :n_c]
            scale_p = max(float(np.max(np.abs(p0))) if p0.size else 0.0, 1.0e-30)
            for lo, hi in groups:
                if lo >= n_b:
                    break
                hi_b = min(hi, n_b)
                if hi_b - lo > 1:
                    sub = p0[lo:hi_b]
                    if float(np.max(np.abs(sub - sub[0]))) > 1.0e-12 * scale_p:
                        return False
    if kernel is not None:
        dm_all = np.asarray(kernel.density_matrix)
        if dm_all.ndim == 3 and dm_all.shape[0] >= 1:
            dm = dm_all[0]
            k_lo, k_hi = int(kernel.first), int(kernel.stop)
            scale_dm = max(float(np.max(np.abs(dm))) if dm.size else 0.0, 1.0e-30)
            for lo, hi in groups:
                if hi <= k_lo or lo >= k_hi:
                    continue
                if lo < k_lo or hi > k_hi:
                    return False
                d = hi - lo
                if d > 1:
                    sub = dm[lo - k_lo:hi - k_lo, lo - k_lo:hi - k_lo]
                    mean_diag = np.trace(sub) / float(d)
                    if float(np.max(np.abs(sub - mean_diag * np.eye(d, dtype=sub.dtype)))) > 1.0e-12 * scale_dm:
                        return False
    return True


def _active_local_range(g_arr, bands: Orbitals, n_occ: int, ranks: int) -> tuple[int, int]:
    """Two-width active rank-local band slice: ``(0, l_occ)`` when all active bands are occupied, else ``(0, l_tot)``."""
    ranks_i = max(1, int(ranks))
    nb_pad = int(_rows_shape(bands)[1])
    l_tot = nb_pad // ranks_i
    l_occ = min(l_tot, -(-int(n_occ) // ranks_i))
    if l_tot <= 1 or l_occ <= 0 or l_occ >= l_tot:
        return 0, l_tot
    w = bands.pad(g_arr)
    w_loc = np.abs(w).reshape(len(w), ranks_i, l_tot)
    col_max = w_loc.max(axis=(0, 1))
    w_max = float(col_max.max()) if col_max.size else 0.0
    if w_max <= 0.0:
        return 0, l_occ
    nz = np.flatnonzero(col_max >= 1.0e-15 * w_max)
    if nz.size == 0 or int(nz[-1]) + 1 <= l_occ:
        return 0, l_occ
    return 0, l_tot


class StoredBands:
    """The orbitals of one ground state as rows, and the two operators."""

    def __init__(self, prep, *, kernel=None):
        from common.host_spill import safe_delete
        self.prep, self.mesh = prep, prep.mesh
        self.spheres = spheres = read_spheres(prep.wfn, prep.meta)
        n_stored, n_occ = int(prep.levels.n_stored), int(prep.n_occ)
        ranks = int(self.mesh.size)
        n_emp = n_stored - n_occ
        has_rot = (
            (kernel is not None and getattr(kernel, "rotation", None) is not None)
            or getattr(prep, "states", None) is not None
        )
        allow_rg = _real_gamma_gauge_compatible(
            prep.energy, n_stored, n_occ,
            carriers=(None if has_rot else getattr(prep, "carriers", None)),
            kernel=(None if has_rot else kernel),
        )
        if n_emp <= 0:
            occ_rows = load_orbital_rows(prep.wfn, spheres, (0, n_stored), self.mesh)
            gauged = (
                build_real_gamma_gauge(
                    occ_rows, prep.energy, n_stored, spheres, prep.wfn, self.mesh, n_occ=n_occ,
                )
                if allow_rg
                else None
            )
            if gauged is not None:
                rows_rot, self.gauge = gauged
                safe_delete(occ_rows)
                self.real_gamma = True
                self.bands = make_real_gamma_orbitals(rows_rot, spheres, prep.energy, 0, n_stored, prep.meta, self.mesh)
            else:
                self.gauge, self.real_gamma = None, False
                nb_padded = int(occ_rows.shape[1])
                last = np.minimum(np.arange(nb_padded), n_stored - 1)
                self.bands = Orbitals(
                    occ_rows,
                    at_points(occ_rows, spheres, prep.meta, self.mesh),
                    np.asarray(prep.energy, float)[:, last],
                    0,
                    n_stored,
                    None if spheres.partner is None else split(occ_rows, everywhere(spheres.partner, self.mesh), self.mesh),
                )
            self.occupied = self.bands
        else:
            # Hybrid contiguous-occupied + cyclic-empty layout (1.0x WFN read, 1x at_points/split, 0-comm occ slice).
            occ_rows = load_orbital_rows(prep.wfn, spheres, (0, n_occ), self.mesh)
            emp_rows = load_orbital_rows(prep.wfn, spheres, (n_occ, n_stored), self.mesh)
            occ_gauged = (
                build_real_gamma_gauge(
                    occ_rows, prep.energy[:, :n_occ], n_occ, spheres, prep.wfn, self.mesh, n_occ=n_occ,
                )
                if allow_rg
                else None
            )
            emp_gauged = (
                build_real_gamma_gauge(
                    emp_rows, prep.energy[:, n_occ:n_stored], n_emp, spheres, prep.wfn, self.mesh,
                )
                if occ_gauged is not None
                else None
            )
            if occ_gauged is not None and emp_gauged is not None:
                occ_use, occ_g = occ_gauged
                emp_use, emp_g = emp_gauged
                safe_delete(occ_rows, emp_rows)
                merged_blocks = occ_g.blocks + tuple(
                    (lo + n_occ, hi + n_occ, mat) for lo, hi, mat in emp_g.blocks
                )
                self.gauge = RealGammaGauge(count=n_stored, blocks=merged_blocks)
                self.real_gamma = True
            else:
                if occ_gauged is not None:
                    safe_delete(occ_gauged[0])
                occ_use, emp_use = occ_rows, emp_rows
                self.gauge, self.real_gamma = None, False
            emp_cyc = _contiguous_to_cyclic_rows(emp_use, self.mesh)
            if emp_cyc is not emp_use:
                safe_delete(emp_use)
            all_rows = _concat_rows_local_program(self.mesh)(occ_use, emp_cyc)
            safe_delete(emp_cyc)
            l_occ = int(occ_use.shape[1]) // ranks
            l_tot = int(all_rows.shape[1]) // ranks
            l_emp = l_tot - l_occ
            order = np.full((ranks, l_tot), -1, dtype=np.int32)
            r_arr = np.arange(ranks, dtype=np.int32)[:, None]
            occ_b = r_arr * l_occ + np.arange(l_occ, dtype=np.int32)[None, :]
            order[:, :l_occ] = np.where(occ_b < n_occ, occ_b, np.int32(-1))
            emp_b = n_occ + np.arange(l_emp, dtype=np.int32)[None, :] * ranks + r_arr
            order[:, l_occ:] = np.where(emp_b < n_stored, emp_b, np.int32(-1))
            order = order.reshape(-1)
            e_idx = np.where(order >= 0, order, n_stored - 1)
            all_energy = np.asarray(prep.energy, float)[:, e_idx]
            occ_energy = np.asarray(prep.energy, float)[:, np.minimum(np.arange(ranks * l_occ), n_occ - 1)]
            zero_i32 = everywhere(np.int32(0), self.mesh)
            all_shape = tuple(int(d) for d in all_rows.shape)
            occ_shape = tuple(int(d) for d in occ_use.shape)
            partner_dev = None if spheres.partner is None else everywhere(spheres.partner, self.mesh)
            if self.real_gamma:
                all_pts = at_points(all_rows, spheres, prep.meta, self.mesh, real_gamma=True)
                all_split = real_rows_sharded_program(self.mesh, ROWS)(all_rows)
                # L6: drop duplicate c128 bands.rows & occupied.rows and view occupied as leading slice of bands.
                safe_delete(all_rows, occ_use)
                occ_pts = _part_program(self.mesh, 1, l_occ)(all_pts, zero_i32)
                self.bands = Orbitals(
                    None, all_pts, all_energy, 0, n_stored, all_split, real_gamma=True, order=order,
                    _partner=partner_dev, _mesh=self.mesh, _rows_shape=all_shape,
                )
                self.occupied = Orbitals(
                    None, occ_pts, occ_energy, 0, n_occ, None, real_gamma=True, order=None,
                    _partner=partner_dev, _mesh=self.mesh,
                    _parent=self.bands, _parent_local_rows=l_occ, _rows_shape=occ_shape,
                )
            else:
                all_pts = at_points(all_rows, spheres, prep.meta, self.mesh)
                all_split = None if partner_dev is None else split(all_rows, partner_dev, self.mesh)
                occ_pts = _part_program(self.mesh, 1, l_occ)(all_pts, zero_i32)
                safe_delete(occ_use)
                self.bands = Orbitals(
                    all_rows, all_pts, all_energy, 0, n_stored, all_split, real_gamma=False, order=order,
                    _partner=partner_dev, _mesh=self.mesh, _rows_shape=all_shape,
                )
                self.occupied = Orbitals(
                    None, occ_pts, occ_energy, 0, n_occ, None, real_gamma=False, order=None,
                    _partner=partner_dev, _mesh=self.mesh,
                    _parent=self.bands, _parent_local_rows=l_occ, _rows_shape=occ_shape,
                )
        self.by_point = collectives.transpose_xy(self.bands.points, self.mesh)
        self.frame, potentials = prep.frame.all_q(0), prep.potentials
        q, g, live = potentials.q, np.moveaxis(potentials.g, 1, 2), potentials.live
        self.convolution = Convolution(spheres, q, g, live, self.mesh)
        #: Places of ``-G - 2k`` and ``-G - 2q``, if the fields are real functions.
        _fields_is_store = hasattr(prep.fields, "get_device")
        _fields_complex = (
            bool(np.iscomplexobj(np.empty((), prep.fields.dtype)))
            if _fields_is_store
            else bool(jnp.iscomplexobj(prep.fields))
        )
        _fields_ng = int(prep.fields.shape[2])
        self.opposite = None if _fields_complex else tuple(
            everywhere(x, self.mesh) for x in (spheres.partner, partners(q, g, live, self.convolution.grid)))
        # L7-f: anchor act_ws (chunk & wide) to Dyson ceiling while saturating GPU GEMMs when headroom permits.
        eff_budget = _eff_target(prep)
        raw_budget = float(getattr(prep, "device_budget", 0.0) or 0.0) or eff_budget
        act_cap = min(0.1 * raw_budget, 0.18 * eff_budget) if eff_budget > 0.0 else 0.1 * raw_budget
        n_k, per_rank = len(spheres.k_crys), prep.n_mu // self.mesh.size
        fields = 16.0 * prep.n_q * _fields_ng
        others = 16.0 * 4 * n_k * spheres.spins**2 * spheres.g.shape[1]
        self.chunk = max(1, min(per_rank, int(act_cap / (fields + others))))
        #: Points at a time for the product with the fields, which sends all of them around.
        self.wide = max(1, int(act_cap / fields))
        self._mirrored_fields = None
        self._mirrored_fields_src = None
        self._resident_fields_cache = None
        self._resident_fields_src = None

    def _live_orbitals_bytes(self) -> float:
        p_sz = max(1, int(self.mesh.size))
        bands = getattr(self, "bands", None)
        occ = getattr(self, "occupied", None)
        seen: set[int] = set()
        total = 0.0
        for obj in (
            getattr(bands, "raw_rows", None),
            getattr(bands, "raw_split", None),
            getattr(bands, "points", None),
            getattr(occ, "raw_rows", None),
            getattr(occ, "raw_split", None),
            getattr(occ, "points", None),
            getattr(self, "by_point", None),
            getattr(self, "frame", None),
        ):
            if isinstance(obj, jax.Array) and not obj.is_deleted() and id(obj) not in seen:
                seen.add(id(obj))
                total += float(obj.nbytes) / float(p_sz)
        return total

    @contextmanager
    def resident_fields_scope(self):
        """Keep ``prep.fields`` resident in ``_potentials`` when ``live + fields + act_ws <= min(budget, dyson_target)``."""
        from common.host_spill import safe_delete
        from lxkit import memory
        if getattr(self, "_resident_fields_cache", None) is not None:
            yield
            return
        fields = getattr(self.prep, "fields", None)
        if fields is None or not hasattr(fields, "get_device") or getattr(fields, "is_resident", False):
            yield
            return
        eff_target = _eff_target(self.prep)
        p_sz = max(1, int(self.mesh.size))
        fields_bytes = float(fields.nbytes_total()) / float(p_sz)
        act_ws = 0.2 * eff_target
        live_b = self._live_orbitals_bytes()
        room = memory.room_or_none(bucketed=True)
        fits_target = eff_target > 0.0 and (live_b + fields_bytes + act_ws <= eff_target)
        fits_room = room is None or (fields_bytes + act_ws <= float(room))
        if not (fits_target and fits_room):
            yield
            return
        mat = fields.materialize_device(consume=False)
        self._resident_fields_cache = mat
        self._resident_fields_src = fields
        try:
            yield
        finally:
            if getattr(self, "_mirrored_fields_src", None) is mat:
                self.release_mirrored_fields()
            self._resident_fields_cache = None
            self._resident_fields_src = None
            safe_delete(mat)

    @contextmanager
    def aside(self, *, keep_occupied: bool = False):
        """Park ``StoredBands`` arrays off GPU (all orbitals, or keeping ``occupied`` live for MeanField CG)."""
        if not _aside_needed(self.prep):
            yield
            return
        if keep_occupied and self.bands is self.occupied:
            yield
            return
        self.release_mirrored_fields()
        detach_info = _detach_occupied_view(self.bands, self.occupied) if keep_occupied else None
        targets: list[tuple[object, str]] = [
            (self.bands, "rows"), (self.bands, "split"), (self.bands, "points"), (self, "by_point"),
        ]
        if not keep_occupied and self.occupied is not self.bands:
            targets.extend([
                (self.occupied, "rows"), (self.occupied, "split"), (self.occupied, "points"),
            ])
        handle = None
        try:
            handle = _park_target_arrays(self.prep, targets, tag="forces_bands_aside")
            yield
        finally:
            _restore_target_arrays(self.prep, handle)
            _reattach_occupied_view(detach_info)

    def acquire_mirrored_fields(self) -> bool:
        """Cache ``y``-mirrored ``prep.fields`` when ``p * shard_bytes <= 0.25 * room`` under Dyson ceiling."""
        from lxkit import memory
        p = int(self.mesh.shape["x"])
        fields = getattr(self.prep, "fields", None)
        cached = getattr(self, "_resident_fields_cache", None)
        if cached is not None and not cached.is_deleted() and getattr(self, "_resident_fields_src", None) is fields:
            fields = cached
        if p <= 1 or fields is None or hasattr(fields, "get_device"):
            return False
        cur = getattr(self, "_mirrored_fields", None)
        if cur is not None:
            if getattr(self, "_mirrored_fields_src", None) is fields and not cur.is_deleted():
                return True
            self.release_mirrored_fields()
        eff_budget = _eff_target(self.prep)
        raw_room = memory.room_or_none(bucketed=True)
        room_f = float(raw_room) if raw_room is not None else float(eff_budget)
        if room_f <= 0.0:
            return False
        shard_bytes = float(fields.nbytes) / max(1, int(self.mesh.size))
        need = float(p) * shard_bytes
        budget = float(getattr(self.prep, "device_budget", 0.0) or 0.0) or eff_budget
        floor_min = float(_MIRRORED_FIELDS_SAFETY_FLOOR_BYTES)
        if 0.0 < budget < floor_min:
            room_frac = _MIRRORED_ROWS_ROOM_FRAC
            safety_floor = _MIRRORED_FIELDS_SAFETY_FLOOR_FRAC * budget
        else:
            room_frac = _MIRRORED_FIELDS_ROOM_FRAC
            safety_floor = max(_MIRRORED_FIELDS_SAFETY_FLOOR_FRAC * budget, floor_min)
        if need > room_frac * room_f or room_f - need < safety_floor:
            return False
        live_b = self._live_orbitals_bytes() if hasattr(self, "_live_orbitals_bytes") else 0.0
        alloc_live = max(0.0, budget - room_f) if raw_room is not None else 0.0
        total_live = max(live_b + shard_bytes, alloc_live)
        act_ws = 0.2 * eff_budget
        if eff_budget > 0.0 and (total_live + need + act_ws > eff_budget):
            return False
        self._mirrored_fields = mirror_rows(fields, self.mesh)
        self._mirrored_fields_src = fields
        return True

    def release_mirrored_fields(self) -> None:
        """Deterministically delete any cached ``y``-mirrored ``fields`` copy."""
        from common.host_spill import safe_delete
        buf = getattr(self, "_mirrored_fields", None)
        self._mirrored_fields = None
        self._mirrored_fields_src = None
        if buf is not None:
            safe_delete(buf)

    def release(self) -> None:
        """Release transient device caches held by :class:`StoredBands`."""
        self.release_mirrored_fields()

    def load(self, first: int, stop: int, *, use_gauge: bool = True) -> Orbitals:
        return load_orbitals(
            self.prep.wfn, self.spheres, self.prep.energy, (first, stop), self.prep.meta, self.mesh,
            gauge=(getattr(self, "gauge", None) if use_gauge else None),
        )

    def act(
        self, halves, outer: Outer, f, g, table, *, trs_spinor_ok: bool = False,
        mirrored_bands=None, mirrored_outer=None, need_t: bool = True,
        ov_out: dict | None = None,
    ) -> tuple:
        """``T = sum share f_i(e_n) F |n> Z_c <n| F^+`` for every ``g_j`` and ``Y`` for every ``f_i``, all as rows.

        ``table`` holds the terms ``(c, i, j, share)``.  ``(T|a> of the stored bands, T|i> of the occupied ones)``, one after
        the other, and the list ``Y|n>`` of the outer states.  ``halves``: ``h Z_c^+``; conjugated, it turns the fields into
        ``F Z h^+``, one function per point.  This is the most expensive product.  Real ``halves`` have real weights:
        then everything between the orbitals and the results is real.  When ``need_t=False``, skips the ``f`` sums,
        the ``T`` convolution branch, and ``t`` spread (nothing in the place of ``T``).
        """
        from common.host_spill import safe_delete
        mesh, bands, per_rank, total = self.mesh, self.bands, self.prep.n_mu // self.mesh.size, {}
        real, spins = self.opposite is not None and not jnp.iscomplexobj(halves[0]), self.spheres.spins
        # Spinor TRS half-blocks: strictly gated on measured trs_holds on both prep and wfn
        # (never assumed from spins == 2), prep.even (q & -q symmetric and time-even weights), and real weights.
        trs_holds = bool(getattr(self.prep, "trs_holds", False)) and bool(
            getattr(getattr(self.prep, "wfn", None), "trs_holds", False)
        )
        trs_spinor = (
            spins == 2
            and not real
            and bool(trs_spinor_ok)
            and trs_holds
            and bool(self.prep.even)
            and bool(getattr(self.convolution, "trs_ready", False))
            and _weights_are_real((*f, *g))
        )
        # Points at a time: real rows take half the room, and of five functions per point one is a potential.
        # Floor n_ref at 5 so single-term need_t=False calls (exchange_minus_xc, n=3) reuse response_terms chunk shapes;
        # balance chunk & wide counts to eliminate uneven remainder chunks and halve chunk-loop compiles.
        room = 2 if real else 1
        n = len(halves) + (2 * len(f) if need_t else 0) + 2 * len(g)
        n_ref = max(n, 5)
        raw_chunk = max(1, min(per_rank, room * 5 * self.chunk // n_ref))
        n_chunks = -(-per_rank // raw_chunk)
        chunk = -(-per_rank // n_chunks)
        raw_wmult = max(1, min(n_chunks, room * self.wide // (len(halves) * chunk)))
        n_wide = -(-n_chunks // raw_wmult)
        wide = chunk * (-(-n_chunks // n_wide))

        bands_rg = bool(getattr(bands, "real_gamma", False))
        occ_rg = bool(getattr(self.occupied, "real_gamma", False))
        outer_rg = bool(getattr(outer.orbitals, "real_gamma", False))
        hybrid_occ = is_hybrid_occ_prefix(bands, self.occupied, mesh)
        # occupied is the leading n_occ rows of bands (same RealGammaGauge): slice once after the loop.
        slice_occ = bool(
            hybrid_occ
            or (self.occupied.first == bands.first == 0
                and self.occupied.count <= bands.count
                and occ_rg == bands_rg
                and getattr(bands, "order", None) is None
                and getattr(self.occupied, "order", None) is None)
        )
        t_targets = ((bands, bands_rg),) if slice_occ else ((bands, bands_rg), (self.occupied, occ_rg))
        f_weights = [
            everywhere((np.real(outer.orbitals.pad(x)) if real else outer.orbitals.pad(np.conj(x)))[:, None], mesh)
            for x in f
        ] if need_t else ()

        ranks = int(mesh.size)
        n_k = len(bands.energy)
        l_tot = int(_rows_shape(bands)[1]) // ranks
        l_occ = min(l_tot, -(-int(self.occupied.count) // ranks))
        occ_prefix_ok = bool(
            (hybrid_occ or (ranks == 1 and slice_occ))
            and int(_rows_shape(self.occupied)[1]) == ranks * l_occ
            and occ_rg == bands_rg
        )
        g_groups_map: dict[tuple[int, int], list[int]] = {}
        for idx_g, x in enumerate(g):
            rng_jk = _active_local_range(x, bands, int(self.occupied.count), ranks)
            g_groups_map.setdefault(rng_jk, []).append(idx_g)

        g_specs = []
        owned_slices = []
        try:
            bands_rows_once = None
            outer_rows_once = outer_split_once = None
            if not real:
                if g_groups_map:
                    raw_b = _raw_rows(bands)
                    if raw_b is not None:
                        bands_rows_once = raw_b
                    else:
                        bands_rows_once = bands.rows
                        owned_slices.append(bands_rows_once)
                if need_t:
                    if outer.orbitals is bands and bands_rows_once is not None:
                        outer_rows_once = bands_rows_once
                    else:
                        raw_o = _raw_rows(outer.orbitals)
                        if raw_o is not None:
                            outer_rows_once = raw_o
                        else:
                            outer_rows_once = outer.orbitals.rows
                            owned_slices.append(outer_rows_once)
            else:
                if need_t or (ov_out is not None and outer_rg):
                    raw_os = _raw_split(outer.orbitals)
                    if raw_os is not None:
                        outer_split_once = raw_os
                    else:
                        cand_os = outer.orbitals.split
                        if cand_os is not None:
                            outer_split_once = cand_os
                            owned_slices.append(outer_split_once)

            for (j_lo, k_w), idxs in g_groups_map.items():
                use_occ_direct = bool(j_lo == 0 and k_w == l_occ and k_w < l_tot and occ_prefix_ok)
                use_outer_bp = bool(use_occ_direct and outer.orbitals is self.occupied)
                j_lo_dev = None if (k_w == l_tot or use_outer_bp) else everywhere(np.int32(j_lo), mesh)
                rows_g = split_g = mir_g = None
                if real:
                    k_s = k_w if bands_rg else 2 * k_w
                    j_lo_s = j_lo if bands_rg else 2 * j_lo
                    if mirrored_bands is not None:
                        if k_w == l_tot:
                            mir_g = mirrored_bands
                        elif use_outer_bp and mirrored_outer is not None:
                            mir_g = mirrored_outer
                        else:
                            mir_g = _slice_mirrored_local_program(mesh, k_s)(
                                mirrored_bands, everywhere(np.int32(j_lo_s), mesh),
                            )
                            owned_slices.append(mir_g)
                    elif use_outer_bp and mirrored_outer is not None:
                        mir_g = mirrored_outer
                    else:
                        occ_raw_sp = _raw_split(self.occupied)
                        if k_w == l_tot:
                            split_g = bands.split
                        elif use_occ_direct and occ_raw_sp is not None:
                            split_g = occ_raw_sp
                        else:
                            split_g = _slice_rows_local_program(mesh, k_s)(
                                bands.split, everywhere(np.int32(j_lo_s), mesh),
                            )
                            owned_slices.append(split_g)
                else:
                    occ_raw_r = _raw_rows(self.occupied)
                    if k_w == l_tot:
                        rows_g = bands_rows_once
                    elif use_occ_direct and occ_raw_r is not None:
                        rows_g = occ_raw_r
                    else:
                        rows_g = _slice_rows_local_program(mesh, k_w)(
                            bands_rows_once, everywhere(np.int32(j_lo), mesh),
                        )
                        owned_slices.append(rows_g)
                w_grp = []
                for idx_g in idxs:
                    wp = bands.pad(g[idx_g])
                    if k_w < l_tot:
                        wp = wp.reshape(n_k, ranks, l_tot)[:, :, j_lo:j_lo + k_w].reshape(n_k, ranks * k_w)
                    w_grp.append(everywhere((np.real(wp) if real else wp)[:, None], mesh))
                g_specs.append((k_w, j_lo_dev, use_outer_bp, idxs, rows_g, split_g, mir_g, w_grp))

            need_outer_bp = need_t or any(spec[2] for spec in g_specs)
            need_self_bp = any(not spec[2] for spec in g_specs)

            def sums(rows_arr, split_arr, by_point, weights_dev, is_real_orb: bool, mir_split=None):
                """``sum_n conj(psi_n(mu) weight_n) psi_n`` for every weight as rows, one per point."""
                if real:
                    mats = (
                        [by_point * x for x in weights_dev]
                        if is_real_orb
                        else [parts(by_point * x, 2, mesh) for x in weights_dev]
                    )
                    return combine_all(mats, split_arr, mesh, mirrored_rows=mir_split)
                return combine_all([by_point * x for x in weights_dev], rows_arr, mesh, conj=True)

            def spread(points_arr, x, is_real_orb: bool):
                """``sum_mu psi_n(mu) x_mu``."""
                points = cut(points_arr, 2)
                return combine(points if (is_real_orb or not real) else parts(points, 1, mesh), x, mesh)

            for start in range(0, per_rank, chunk):
                count, inside = min(chunk, per_rank - start), start % wide

                def cut(a, axis, start=start, count=count, each=spins):
                    return part(a, axis, start * each, count * each, mesh)
                if inside == 0:
                    potentials = None                                   # frees the last ones first
                    potentials = self._potentials(
                        [cut(half, 1, count=min(wide, per_rank - start), each=1) for half in halves], real)
                if trs_spinor:
                    inner = part_spin_up(outer.by_point, 1, start, count, mesh) if need_outer_bp else None
                    final = part_spin_up(self.by_point, 1, start, count, mesh) if need_self_bp else None
                else:
                    inner = cut(outer.by_point, 1) if need_outer_bp else None
                    final = cut(self.by_point, 1) if need_self_bp else None
                f_sums = (
                    sums(outer_rows_once, outer_split_once, inner, f_weights, outer_rg, mirrored_outer)
                    if need_t else ()
                )
                g_sums = [None] * len(g)
                for k_w, j_lo_dev, use_outer_bp, idxs, rows_g, split_g, mir_g, w_grp in g_specs:
                    if use_outer_bp:
                        final_g = inner
                    elif k_w == l_tot:
                        final_g = final
                    else:
                        final_g = _part_program(mesh, 2, k_w)(final, j_lo_dev)
                    try:
                        out_grp = sums(rows_g, split_g, final_g, w_grp, bands_rg, mir_g)
                    finally:
                        if final_g is not final and final_g is not inner:
                            safe_delete(final_g)
                    for idx_g, arr_g in zip(idxs, out_grp):
                        g_sums[idx_g] = arr_g
                conv_kw = {"trs_spinor": trs_spinor}
                if not need_t:
                    conv_kw["need_t"] = False
                t, y = self.convolution(
                    [piece(x, inside, count, mesh) for x in potentials],
                    f_sums,
                    g_sums,
                    table,
                    **conv_kw,
                )
                # In place and one result after the other: with several weights they are several times as large as all stored
                # bands, and issued ahead of the devices the arrays of many parts would be there at once.
                spreads = [(where.points, x, rg) for x in t for where, rg in t_targets]
                for i, what in enumerate([*spreads, *((outer.orbitals.points, x, outer_rg) for x in y)]):
                    found = spread(*what)
                    total[i] = found if start == 0 else _add_into_program()(total[i], found)
                    jax.block_until_ready(total[i])
                inner = final = final_g = f_sums = g_sums = out_grp = t = y = spreads = what = found = None
            n_t = len(g) * len(t_targets) if need_t else 0
            t_list, y_list = ([total[i] for i in at] for at in (range(n_t), range(n_t, len(total))))
            total.clear()
            if real:
                from distrib_la import adjoint_face
                use_mir_b = mirrored_bands is not None and not jnp.iscomplexobj(mirrored_bands)
                use_mir_o = mirrored_outer is not None and not jnp.iscomplexobj(mirrored_outer)

                def _ov_with_mirrored(basis_split, mirrored_basis, rows_in, use_mir: bool):
                    if use_mir:
                        try:
                            return adjoint_face(
                                overlaps(rows_in, mirrored_basis, mesh, mirrored_right=True),
                                mesh=mesh,
                            )
                        except TypeError:
                            pass
                    return overlaps(basis_split, rows_in, mesh)

                if ov_out is not None and need_t and bands_rg and bands.split is not None:
                    ov_out["t"] = [
                        _ov_with_mirrored(bands.split, mirrored_bands, x, use_mir_b)
                        for x in t_list[::len(t_targets)]
                    ]
                if ov_out is not None and outer_rg and outer_split_once is not None:
                    ov_out["y"] = [
                        _ov_with_mirrored(outer_split_once, mirrored_outer, x, use_mir_o)
                        for x in y_list
                    ]
                y_list = [(complex_rows if outer_rg else join)(x, self.opposite[0], mesh) for x in y_list]
        finally:
            if owned_slices:
                seen_ids: set[int] = set()
                uniq = [a for a in owned_slices if a is not None and not (id(a) in seen_ids or seen_ids.add(id(a)))]
                safe_delete(*uniq)

        def results():
            """The complex rows of one ``g`` when they are asked for: all of them at once would not fit."""
            while t_list:
                made = [t_list.pop(0) for _ in t_targets]
                if real:
                    made = [(complex_rows if rg else join)(x, self.opposite[0], mesh) for x, (_, rg) in zip(made, t_targets)]
                yield made[0], self.occupied_of(made[0]) if slice_occ else made[1]
                made = None
        return results(), y_list

    def occupied_of(self, rows):
        """The rows of the occupied bands out of those of all, where these begin with them."""
        if self.occupied is self.bands:
            return rows
        count = int(_rows_shape(self.occupied)[1])
        if is_hybrid_occ_prefix(self.bands, self.occupied, self.mesh):
            return _slice_rows_local_program(self.mesh, count // int(self.mesh.size))(rows, everywhere(np.int32(0), self.mesh))
        return _slice_leading_rows(rows, int(self.occupied.count), count, self.mesh)

    def _potentials(self, halves, real: bool) -> list:
        """``sum_nu conj(half[mu, nu]) F_nu`` for every ``half``: real rows if they are real, else complex ones."""
        mesh, fields = self.mesh, self.prep.fields                      # not kept: they may have been on the host
        cached = getattr(self, "_resident_fields_cache", None)
        if cached is not None and not cached.is_deleted() and getattr(self, "_resident_fields_src", None) is fields:
            fields = cached
        if hasattr(fields, "get_device"):
            from common.host_spill import safe_delete, safe_delete_owned
            from common.q_store import concat_q_arrays, slice_q_span
            per_half = [[] for _ in halves]
            fields_raw = getattr(fields, "raw", None)
            use_chunks = bool(hasattr(self.prep, "fields_chunks"))
            n_loc = int(self.prep.n_mu) // max(1, int(mesh.size))
            try:
                for iq in range(int(self.prep.n_q)):
                    h_q = hc_q = p_q = opp_q = None
                    acc_q: list = [None] * len(halves)
                    try:
                        h_q = [slice_q_span(h, iq, 1, mesh) for h in halves]
                        need_join = not (real or self.opposite is None)
                        if need_join:
                            opp_q = slice_q_span(self.opposite[1], iq, 1, mesh)
                            hc_q = [jnp.conj(h) for h in h_q]
                            p_q = [parts(hc, 1, mesh) for hc in hc_q]
                            mats_base = p_q
                            conj_flag = False
                        else:
                            mats_base = h_q
                            conj_flag = not real
                        if use_chunks:
                            chunk_iter = self.prep.fields_chunks(iq)
                        else:
                            f_q_one = (
                                self.prep.fields_for(range(iq, iq + 1))
                                if hasattr(self.prep, "fields_for")
                                else fields.get_device(iq, iq + 1, copy_if_resident=True)
                            )
                            chunk_iter = ((0, n_loc, n_loc, f_q_one, True),)
                        for c_lo, _valid_loc, chunk_loc, f_c, owned in chunk_iter:
                            mats_c = part_out = None
                            try:
                                if chunk_loc < n_loc:
                                    c_lo_dev = everywhere(np.int32(c_lo), mesh)
                                    slicer = _part_padded_program(mesh, 2, chunk_loc)
                                    mats_c = [slicer(m, c_lo_dev) for m in mats_base]
                                    part_out = combine_all(mats_c, f_c, mesh, conj=conj_flag)
                                else:
                                    part_out = combine_all(mats_base, f_c, mesh, conj=conj_flag)
                                for idx, p_arr in enumerate(part_out):
                                    if acc_q[idx] is None:
                                        acc_q[idx] = p_arr
                                    else:
                                        acc_q[idx] = _add_into_program()(acc_q[idx], p_arr)
                                        safe_delete_owned(p_arr, acc_q[idx])
                                part_out = None
                            finally:
                                if part_out is not None:
                                    owned_acc = {id(a) for a in acc_q if a is not None}
                                    safe_delete(*(p for p in part_out if p is not None and id(p) not in owned_acc))
                                if mats_c is not None:
                                    safe_delete(*mats_c)
                                if owned:
                                    safe_delete_owned(f_c, fields_raw)
                        if need_join:
                            out_q = []
                            try:
                                for x in acc_q:
                                    out_q.append(join(x, opp_q, mesh))
                            except BaseException:
                                safe_delete(*out_q)
                                raise
                            finally:
                                safe_delete(*acc_q)
                                acc_q = []
                        else:
                            out_q, acc_q = acc_q, []
                        for idx, oq in enumerate(out_q):
                            per_half[idx].append(oq)
                    finally:
                        if acc_q:
                            safe_delete(*(a for a in acc_q if a is not None))
                        if opp_q is not None:
                            safe_delete(opp_q)
                        if p_q is not None:
                            safe_delete(*p_q)
                        if hc_q is not None:
                            safe_delete(*hc_q)
                        if h_q is not None:
                            safe_delete(*h_q)
                return [
                    concat_q_arrays(chunks, mesh, release_parts=True)
                    for chunks in per_half
                ]
            except BaseException:
                for chunks in per_half:
                    safe_delete(*chunks)
                raise
        m_fields = getattr(self, "_mirrored_fields", None)
        if m_fields is not None and (
            getattr(self, "_mirrored_fields_src", None) is not fields or m_fields.is_deleted()
        ):
            self.release_mirrored_fields()
            m_fields = None
        if real or self.opposite is None:
            return combine_all(halves, fields, mesh, conj=not real, mirrored_rows=m_fields)
        return [join(x, self.opposite[1], mesh) for x in combine_all(
            [parts(jnp.conj(half), 1, mesh) for half in halves], fields, mesh, mirrored_rows=m_fields)]

    def halves(self, term: Term, matrices) -> list:
        """``(h Z^+, whether f and g are conjugated, share)`` of the products one term takes.

        ``Re fg C + Im fg S = [fg (C - iS) + (fg)^* (C + iS)] / 2`` with ``C`` and ``S`` Hermitian.  Time reversal
        turns the second half at (k, q) into the first at (-k, -q).  With both q in the sum and even weights
        the halves have the same sum and one is enough.
        """
        from distrib_la import matmul
        c = matrices.all_q(term.cos)
        if term.sin is None:
            return [(matmul(self.frame, c, mesh=self.mesh, batched_route="auto"), False, 1.0)]
        s_mat = matrices.all_q(term.sin)
        share = 1.0 if self.prep.even else 0.5
        if not (jnp.iscomplexobj(self.frame) or jnp.iscomplexobj(c) or jnp.iscomplexobj(s_mat)):
            budget = _eff_target(self.prep)
            fc, fs = _matmul_frame_batch(self.frame, [c, s_mat], self.mesh, device_budget=budget)
            if self.prep.even:
                return [(lax.complex(fc, fs), False, share)]
            return [(lax.complex(fc, fs), False, share), (lax.complex(fc, -fs), True, share)]
        s, frame = 1.0j * s_mat, self.frame + 0.0j
        return [(matmul(frame, x, mesh=self.mesh, batched_route="auto"), turned, share)
                for x, turned in ((c + s, False), (c - s, True))[:1 if self.prep.even else 2]]

    def halves_batch(self, terms_list: list[Term], matrices) -> list:
        """Batch ``self.frame @ Z_c`` across ``terms_list`` sharing one ``q``-block (e.g. ``power_terms`` k=0..3)."""
        if len(terms_list) > 1 and all(t.sin is None for t in terms_list):
            cs = [matrices.all_q(t.cos) for t in terms_list]
            budget = _eff_target(self.prep)
            prods = _matmul_frame_batch(self.frame, cs, self.mesh, device_budget=budget)
            return [tuple((p, False, 1.0) for p in prods)]
        return list(zip(*(self.halves(t, matrices) for t in terms_list)))


def _distinct(arrays) -> tuple:
    """The different ones of ``arrays``, by identity, and the place of each among them."""
    found, place = [], []
    for x in arrays:
        at = next((i for i, y in enumerate(found) if y is x), len(found))
        found += [x] if at == len(found) else []
        place.append(at)
    return found, place


class Backward:
    """Sums the terms of one energy: what the internal bands have to follow.

    ``mixing``: changes of the stored bands among themselves; ``final``: of the occupied ones into all others; ``open``:
    of all stored bands, of which only those of the empty bands into the omitted ones are left to do.
    """

    def __init__(self, stored: StoredBands):
        self.stored, bands = stored, stored.bands
        self.mixing = zeros((*bands.energy.shape, bands.energy.shape[1]), FACE, stored.mesh)
        self.final = zeros(_rows_shape(stored.occupied), ROWS, stored.mesh)
        self.open = zeros(_rows_shape(bands), ROWS, stored.mesh)

    @contextmanager
    def aside(self):
        """All stored bands, and what they were given so far, wait off GPU when another stage needs room."""
        stored, bands = self.stored, self.stored.bands
        if not _aside_needed(stored.prep) or bands is stored.occupied:
            yield
            return
        detach_info = _detach_occupied_view(bands, getattr(stored, "occupied", None))
        targets: list[tuple[object, str]] = [
            (bands, "rows"), (bands, "split"), (bands, "points"), (stored, "by_point"), (self, "open"),
        ]
        handle = None
        try:
            handle = _park_target_arrays(stored.prep, targets, tag="forces_backward_aside")
            yield
        finally:
            _restore_target_arrays(stored.prep, handle)
            _reattach_occupied_view(detach_info)

    def add(self, terms, matrices, outer: Outer, *, capture_y: dict | None = None) -> None:
        """``matrices``: a :class:`gw.forces.preparation.Stack` between fields, weights of q included."""
        from common.host_spill import safe_delete
        from lxkit import memory
        terms = list(terms)
        if not terms:
            return
        if self.takes_few(terms, outer):
            return self.few(terms, matrices, outer, capture_y=capture_y)
        s, mesh, bands = self.stored, self.stored.mesh, self.stored.bands
        need_real = any(t.sin is None for t in terms)
        own_cache = False
        mir_bands = mir_outer = None
        res_ctx = s.resident_fields_scope() if hasattr(s, "resident_fields_scope") else nullcontext()
        with res_ctx:
            try:
                if hasattr(s, "acquire_mirrored_fields") and getattr(s, "_mirrored_fields", None) is None:
                    own_cache = True
                    s.acquire_mirrored_fields()
                if need_real and getattr(s, "opposite", None) is not None and getattr(bands, "split", None) is not None:
                    eff = _eff_target(s.prep)
                    room = memory.room_or_none(bucketed=True)
                    if room is None:
                        room = eff
                    elif eff > 0.0:
                        room = min(float(room), eff)
                    mir_bands = _maybe_mirror_rows(bands.split, mesh, room)
                    if outer.orbitals is bands:
                        mir_outer = mir_bands
                    else:
                        with _temp_split_ctx(outer.orbitals) as outer_split:
                            mir_outer = _maybe_mirror_rows(outer_split, mesh, room)
                for _, block in groupby(terms, key=lambda t: t.cos if t.block is None else t.block):
                    block = list(block)
                    of_matrix = {t.cos: t for t in block}                   # one term of every matrix
                    (f, i), (g, j) = (_distinct([getattr(t, x) for t in block]) for x in ("f", "g"))
                    df, dg = ([next(getattr(t, d) for t in block if getattr(t, x) is y) for y in ys]
                              for d, x, ys in (("df", "f", f), ("dg", "g", g)))
                    table = tuple((list(of_matrix).index(t.cos), *at, float(t.share)) for *at, t in zip(i, j, block))
                    all_real_herm = all(t.sin is None for t in block) and _weights_are_real((*f, *g))
                    made_groups = (
                        s.halves_batch(list(of_matrix.values()), matrices)
                        if (len(of_matrix) > 1 and hasattr(s, "halves_batch"))
                        else list(zip(*(s.halves(t, matrices) for t in of_matrix.values())))
                    )
                    for made in made_groups:
                        halves, (turned, *_), (share, *_) = zip(*made)
                        turn, scale = np.conj if turned else np.asarray, share / len(s.spheres.k_crys)
                        ov_out: dict = {}
                        inner, y = s.act(
                            halves, outer, [turn(x) for x in f], [turn(x) for x in g], table,
                            trs_spinor_ok=all_real_herm,
                            mirrored_bands=mir_bands, mirrored_outer=mir_outer,
                            ov_out=ov_out,
                        )
                        t_ovs, y_ovs, inner = ov_out.get("t"), ov_out.get("y"), iter(inner)
                        for idx_g in range(len(g)):                     # zip would hold the rows it has handed out
                            x, dx, (t_bands, t_occupied) = g[idx_g], dg[idx_g], next(inner)
                            tx = bands.pad(turn(x))
                            tdx = bands.pad(turn(dx))
                            # NOTE: T is NOT Hermitian (exact grid on left leg, ISDF points on right leg),
                            # so full overlaps(bands.rows, t_bands) must be evaluated across all stored bands.
                            if t_ovs is not None and idx_g < len(t_ovs):
                                ov = t_ovs[idx_g]
                            else:
                                with _temp_rows_ctx(bands) as b_rows:
                                    ov = overlaps(b_rows, t_bands, mesh)
                            self.mixing = add_mixing(self.mixing, ov, bands.energy, scale * tx, scale * tdx, mesh)
                            self.final = _add_weighted_program()(
                                self.final, t_occupied, everywhere((scale * s.occupied.pad(turn(x)))[..., None], mesh))
                            self.open = _add_weighted_program()(self.open, t_bands, everywhere((scale * tx)[..., None], mesh))
                            t_bands = t_occupied = ov = None
                        if capture_y is not None and len(of_matrix) == 1 and not turned and len(y) > 0:
                            ch_only = next(iter(of_matrix))
                            if ch_only in capture_y:
                                with _temp_rows_ctx(outer.orbitals) as o_rows:
                                    capture_y[ch_only] = row_products(o_rows, y[0], mesh)
                        for idx_f, (x, dx, rows) in enumerate(zip(f, df, y)):
                            y_ov = y_ovs[idx_f] if (y_ovs is not None and idx_f < len(y_ovs)) else None
                            outer.add(rows, *(scale * np.conj(outer.orbitals.pad(turn(w))) for w in (x, dx)), ov=y_ov)
                        # A rank that ran out of memory fails here; else the others wait for it in a collective.
                        jax.block_until_ready((self.mixing, self.final, self.open, outer.open))
                        # The next block needs the room of what this one leaves: as much as all stored bands take, and more.
                        inner = y = ov_out = t_ovs = y_ovs = ov = y_ov = t_bands = t_occupied = rows = halves = made = None
                    made_groups = None
            finally:
                if mir_outer is not None and mir_outer is not mir_bands:
                    safe_delete(mir_outer)
                if mir_bands is not None:
                    safe_delete(mir_bands)
                if own_cache and hasattr(s, "release_mirrored_fields"):
                    s.release_mirrored_fields()

    def takes_few(self, terms, outer: Outer) -> bool:
        """Whether :meth:`few` can do these terms and is the cheaper way: fewer states than matrices, all real, at Gamma."""
        s, o = self.stored, outer.orbitals
        return bool(len(s.spheres.k_crys) == s.prep.n_q == 1 and s.opposite is not None and s.bands.real_gamma and o.real_gamma
                    and o.count <= len({t.cos for t in terms}) and all(t.sin is None for t in terms)
                    and _weights_are_real([x for t in terms for x in (t.f, t.g)]))

    def few(self, terms, matrices, outer: Outer, *, capture_y: dict | None = None) -> None:
        """:meth:`add` for a few outer states ``n``, one after the other.

        ``phi_nu = F_nu psi_n`` and ``B[nu, a] = sum_mu (h Z)[mu, nu] psi_n(mu) psi_a(mu)`` give

            T|a> = sum_n f_n sum_nu phi_nu B[nu, a],     Y|n> = sum_nu F_nu sum_a g_a B[nu, a] psi_a .

        Streams ``fields`` in ``K`` ``mu``-row chunks when ``fields`` is a chunked or non-resident ``QStore``
        to eliminate the ``2 x fields`` peak in ``with_state`` and ``combine``.
        """
        from common.collectives import gather_to_host
        from common.host_spill import safe_delete, safe_delete_owned
        from distrib_la import adjoint_face, matmul
        from .. import band_tail_algebra as algebra
        s, mesh, bands, o = self.stored, self.stored.mesh, self.stored.bands, outer.orbitals
        fields_obj = s.prep.fields
        fields_chunked = bool(hasattr(s.prep, "fields_is_chunked") and s.prep.fields_is_chunked())
        stream_chunks = bool(hasattr(s.prep, "fields_chunks") and fields_chunked)
        fields_raw = getattr(fields_obj, "raw", fields_obj)
        fields = None if stream_chunks else (
            s.prep.fields_for(range(1)) if hasattr(s.prep, "fields_for") else fields_obj
        )
        partner, n_o = s.opposite[0], int(o.count)
        n_b_pad = int(_rows_shape(bands)[1])
        n_mu = int(s.prep.n_mu)
        n_loc = n_mu // max(1, int(mesh.size))
        try:
            by_matrix: dict = {}
            for t in terms:
                by_matrix.setdefault(t.cos, []).append(t)
            with _temp_split_ctx(o) as o_sp:
                rows = np.asarray(gather_to_host(o_sp)).real[:, :n_o]
            points = np.asarray(gather_to_host(o.points)).real[:, :n_o]
            h_dag, energy = adjoint_face(s.frame, mesh=mesh), o.energy[0, :n_o]

            if stream_chunks:
                between = []
                for n in range(n_o):
                    state_n = everywhere(rows[:, n:n + 1], mesh)
                    b_n = jnp.zeros((1, n_b_pad, n_mu), np.float64, device=NamedSharding(mesh, FACE))
                    try:
                        for c_lo, _valid_loc, chunk_loc, f_c, owned in s.prep.fields_chunks(0):
                            phi_c = ov_c = None
                            try:
                                phi_c = s.convolution.with_state(f_c, state_n)
                                ov_c = overlaps(bands.split, phi_c, mesh)
                                if chunk_loc < n_loc:
                                    b_n = _scatter_face_cols_program(mesh, chunk_loc)(
                                        b_n, ov_c, everywhere(np.int32(c_lo), mesh),
                                    )
                                else:
                                    safe_delete(b_n)
                                    b_n, ov_c = ov_c, None
                            finally:
                                safe_delete(phi_c, ov_c)
                                if owned:
                                    safe_delete_owned(f_c, fields_raw)
                        between.append(jax.block_until_ready(b_n))
                    except BaseException:
                        safe_delete(b_n, *between)
                        raise
            else:
                def times_state(n):                                     # as large as the fields: made twice, not kept
                    return s.convolution.with_state(fields, everywhere(rows[:, n:n + 1], mesh))
                between = [jax.block_until_ready(overlaps(bands.split, times_state(n), mesh)) for n in range(n_o)]
            turned = [adjoint_face(x, mesh=mesh) for x in between]
            mixing, opened = np.zeros(o.energy.shape + o.energy.shape[1:]), np.zeros((1, o.energy.shape[1], rows.shape[2]))
            for n in range(n_o):
                pairs = matmul(h_dag, s.by_point * everywhere(points[:, n, :, None], mesh), mesh=mesh, batched_route="auto")
                total = 0.0
                for cos, group in by_matrix.items():
                    b = matmul(adjoint_face(matrices.all_q(cos), mesh=mesh), pairs, mesh=mesh, batched_route="auto")
                    f, df, g, dg = (np.stack([np.real(x.pad(getattr(t, w))[0]) for t in group]) for x, w in (
                        (o, "f"), (o, "df"), (bands, "g"), (bands, "dg")))
                    share = np.array([t.share for t in group])
                    w, dw = ((share * f[:, n]) @ x for x in (g, dg))
                    self.mixing = add_mixing(self.mixing, matmul(between[n], b, mesh=mesh, batched_route="auto"), bands.energy,
                                             w[None], dw[None], mesh)
                    total = total + b * everywhere(w[None, None], mesh)
                    f_scale = max(float(np.abs(f).max()) if f.size else 0.0, 1.0e-30)
                    for m, x in enumerate(turned):                  # <m|Y|n> of every term
                        y = share * (g @ algebra.column_sums(x * b, mesh)[0])
                        d = energy[n] - energy[m]
                        same_f = np.abs(f[:, n] - f[:, m]) <= 1.0e-10 * f_scale
                        use_fb = (abs(d) < TOL_DEGENERACY_RY) | ((abs(d) < 1.0e-4) & same_f)
                        quotient = np.where(use_fb, 0.5 * (df[:, n] + df[:, m]), (f[:, n] - f[:, m]) / np.where(use_fb, 1.0, d))
                        mixing[0, m, n] += float(y @ quotient)
                        if m == n and capture_y is not None and cos in capture_y:
                            kept = capture_y[cos] if capture_y[cos] is not None else np.zeros(o.energy.shape)
                            kept[0, n] = float(np.sum(y))
                            capture_y[cos] = kept
                if stream_chunks:
                    total_dag = adjoint_face(total, mesh=mesh)
                    state_n = everywhere(rows[:, n:n + 1], mesh)
                    more_r = None
                    opened_n = np.zeros((1, rows.shape[2]), dtype=np.float64)
                    try:
                        for c_lo, _valid_loc, chunk_loc, f_c, owned in s.prep.fields_chunks(0):
                            phi_c = td_c = more_delta = t_c = theta_c = None
                            try:
                                c_lo_dev = everywhere(np.int32(c_lo), mesh)
                                phi_c = s.convolution.with_state(f_c, state_n)
                                if chunk_loc < n_loc:
                                    td_c = _part_padded_program(mesh, 2, chunk_loc)(total_dag, c_lo_dev)
                                    more_delta = combine(td_c, phi_c, mesh)
                                else:
                                    more_delta = combine(total_dag, phi_c, mesh)
                                if more_r is None:
                                    more_r, more_delta = more_delta, None
                                else:
                                    more_r = _add_into_program()(more_r, more_delta)
                                    safe_delete_owned(more_delta, more_r)
                                    more_delta = None
                                safe_delete(phi_c, td_c)
                                phi_c = td_c = None
                                if chunk_loc < n_loc:
                                    t_c = _part_padded_program(mesh, 1, chunk_loc)(total, c_lo_dev)
                                    theta_c = combine(t_c, bands.split, mesh)
                                else:
                                    theta_c = combine(total, bands.split, mesh)
                                opened_n += np.asarray(here(s.convolution.added_up(f_c, theta_c)))[:, 0]
                            finally:
                                safe_delete(phi_c, td_c, more_delta, t_c, theta_c)
                                if owned:
                                    safe_delete_owned(f_c, fields_raw)
                        more = complex_rows(more_r, partner, mesh)
                        safe_delete(more_r)
                        more_r = None
                        self.open, self.final = self.open + more, self.final + s.occupied_of(more)
                        opened[:, n] = opened_n
                    finally:
                        safe_delete(total_dag, more_r)
                else:
                    more = complex_rows(combine(adjoint_face(total, mesh=mesh), times_state(n), mesh), partner, mesh)
                    self.open, self.final = self.open + more, self.final + s.occupied_of(more)
                    opened[:, n] = np.asarray(here(s.convolution.added_up(fields, combine(total, bands.split, mesh))))[:, 0]
                safe_delete(between[n])
                jax.block_until_ready((self.mixing, self.final, self.open))
            safe_delete(*turned)
            outer.mixing = outer.mixing + device_face(mixing, mesh)
            outer.open = outer.open + complex_rows(device_rows(opened, mesh), partner, mesh)
        finally:
            if fields is not None:
                safe_delete_owned(fields, fields_raw)

    def rotation(self, orbitals: Orbitals, mixing):
        """``chi`` with ``sum_n 2 Re <n|dH|chi_n> = sum_mn mixing[m, n] <n|dH|m>``."""
        from distrib_la import hermitian_part
        mesh = self.stored.mesh
        with _temp_rows_ctx(orbitals) as o_rows:
            return 0.5 * combine(hermitian_part(mixing, mesh=mesh), o_rows, mesh, conj=True)

    def outside(self, x, *, mirrored_basis=None, real_gamma_partner=None):
        """The part of rows above all stored bands."""
        mesh = self.stored.mesh
        if real_gamma_partner is not None:
            x_r = real_rows_sharded_program(mesh, ROWS)(x)
            if mirrored_basis is not None:
                y_r = project_out_rows(x_r, None, mesh, mirrored_basis=mirrored_basis)
            else:
                with _temp_split_ctx(self.stored.bands) as b_sp:
                    y_r = project_out_rows(x_r, b_sp, mesh)
            return complex_rows(y_r, real_gamma_partner, mesh)
        if mirrored_basis is not None:
            return project_out_rows(x, None, mesh, mirrored_basis=mirrored_basis)
        with _temp_rows_ctx(self.stored.bands) as b_rows:
            return project_out_rows(x, b_rows, mesh)


def __getattr__(name: str):
    if name == "_slice_face_cols_local_program":
        return lambda mesh, count: _part_program(mesh, 2, count)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
