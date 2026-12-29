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
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from math import comb

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from common import collectives

from .planewaves import (
    FACE, REP, Convolution, Orbitals, _compiled, at_points, build_real_gamma_gauge, combine, combine_all, complex_rows,
    embed_face_cols, embed_rows, everywhere, join, load_orbital_rows, load_orbitals, make_real_gamma_orbitals,
    mirror_rows, overlaps, part, part_spin_up, partners, parts, piece, read_spheres, slice_face_axis, slice_rows,
    split, zeros)
from .quadrature import N_POWERS, CarrierRule, channels

#: Negligible exponential cutoff for skipping inactive high empty bands (exp(-36) ~ 2.3e-16 < 1e-15).
_ACTIVE_BAND_TOL = 1.0e-15
_ACTIVE_SLOPE_TOL = 1.0e-14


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


def carrier_terms(energy, n_occ: int, weight, gap: float, rule: CarrierRule):
    """Sigma_c: ``X = e_a - e_n`` with internal electrons, which count negative, ``e_n - e_a`` with holes."""
    filled, first = np.arange(energy.shape[1]) < n_occ, 0
    own = np.where(weight != 0.0, energy, 0.0)                       # no overflow of other bands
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
                f = -sign * weight * np.exp(-sign * 1.0j * t * (own - (gap if sign > 0 else 0.0)))
                yield Term(first + cos, None if sin is None else first + sin,
                           f, -sign * 1.0j * t * f, g, sign * 1.0j * t * g)
        first += sum(1 if sin is None else 2 for _, sin in channels(window.times))


def exchange_term(energy, n_occ: int, weight, channel: int) -> Term:
    """The bare exchange: occupied internal states, no times."""
    filled, zero = (np.arange(energy.shape[1]) < n_occ) * np.ones(energy.shape), np.zeros(energy.shape)
    return Term(channel, None, weight, zero, filled, zero)


# ---------------------------------------------------------------------------
# First-order mixing
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _mixing_program(mesh):
    def local(total, operator, energy, weight, slope):
        rows, cols = (lax.axis_index(s) * n + jnp.arange(n)
                      for s, n in zip(("x", "y"), operator.shape[1:]))
        d = energy[:, rows][:, :, None] - energy[:, cols][:, None, :]
        dw = weight[:, rows][:, :, None] - weight[:, cols][:, None, :]
        mean = 0.5 * (slope[:, rows][:, :, None] + slope[:, cols][:, None, :])
        near = jnp.abs(d) < 1.0e-4
        return total + operator * jnp.where(near, mean, dw / jnp.where(near, 1.0, d))
    return _compiled(mesh, local, (FACE, FACE, REP, REP, REP), FACE, donate_argnums=(0,))


def add_mixing(total, operator, energy, weight, slope, mesh):
    """``total += O[m, n] (w_m - w_n) / (e_m - e_n)``, the slope of ``w`` where energies agree.

    ``sum_n w(e_n) <n|O|n>`` changes with the Hamiltonian by ``sum_mn`` of this times ``<n|dH|m>``, as long as
    the space of these states stays the same.
    """
    return _mixing_program(mesh)(total, operator, *(everywhere(x, mesh) for x in (energy, weight, slope)))


@lru_cache(maxsize=8)
def _complete_hermitian_cols_program(mesh, n_active: int):
    """Fill columns ``>= n_active`` of a Hermitian overlap matrix from its adjoint."""
    def local(padded, padded_adj):
        cols = lax.axis_index("y") * padded.shape[2] + jnp.arange(padded.shape[2])
        return jnp.where(cols[None, None, :] < n_active, padded, padded_adj)
    return _compiled(mesh, local, (FACE, FACE), FACE)


def _active_band_bucket(n_needed: int, nb_padded: int, ranks: int) -> int:
    """Quantize active band count to at most 5 compile-safe multiples of ``ranks``."""
    if n_needed >= nb_padded or nb_padded <= ranks:
        return nb_padded
    buckets = sorted({
        min(nb_padded, max(ranks, -(-max(1, int(nb_padded * frac)) // ranks) * ranks))
        for frac in (0.0625, 0.125, 0.25, 0.5, 0.75, 1.0)
    })
    for b in buckets:
        if b >= n_needed:
            return nb_padded if b > 0.75 * nb_padded else b
    return nb_padded


def _active_band_count(weights, nb_padded: int, ranks: int, *, slopes=None) -> int:
    """Compile-safe active band count skipping trailing bands with ``|g| < 1e-15 * max|g|``."""
    if not weights:
        return nb_padded
    active = np.zeros(np.shape(weights[0])[1], dtype=bool)
    for w in weights:
        mag = np.abs(w)
        scale = float(mag.max()) if mag.size else 0.0
        if scale > 0.0:
            active |= np.any(mag > _ACTIVE_BAND_TOL * scale, axis=0)
    if slopes is not None:
        for dw in slopes:
            dmag = np.abs(dw)
            dscale = float(dmag.max()) if dmag.size else 0.0
            if dscale > 0.0:
                active |= np.any(dmag > _ACTIVE_SLOPE_TOL * dscale, axis=0)
    if not active.any():
        return _active_band_bucket(1, nb_padded, ranks)
    n_needed = int(np.flatnonzero(active).max()) + 1
    return _active_band_bucket(n_needed, nb_padded, ranks)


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
        self.open = jnp.zeros_like(orbitals.rows)

    def add(self, rows, f, df) -> None:
        """``sum_n f(e_n) <n|O|n>`` with ``rows = O|n>``."""
        o = self.orbitals
        self.mixing = add_mixing(self.mixing, overlaps(o.rows, rows, self.mesh), o.energy, f, df, self.mesh)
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
    def local(wide):
        q, m, cn = wide.shape
        x = wide.reshape(q, m, cn // count, count)
        return tuple(x[:, :, :, i] for i in range(count))
    return _compiled(mesh, local, (FACE,), (FACE,) * count)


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


#: Share of agreed free room that cached ``y``-mirrored ``fields`` may occupy (Speedup #8b).
_MIRRORED_FIELDS_ROOM_FRAC = 0.1


class StoredBands:
    """The orbitals of one ground state as rows, and the two operators."""

    def __init__(self, prep):
        from common.host_spill import safe_delete
        self.prep, self.mesh = prep, prep.mesh
        self.spheres = spheres = read_spheres(prep.wfn, prep.meta)
        n_stored = prep.levels.n_stored
        raw_rows = load_orbital_rows(prep.wfn, spheres, (0, n_stored), self.mesh)
        gauged = build_real_gamma_gauge(
            raw_rows, prep.energy, n_stored, spheres, prep.wfn, self.mesh, n_occ=prep.n_occ,
        )
        if gauged is not None:
            rows_rot, self.gauge = gauged
            safe_delete(raw_rows)
            self.real_gamma = True
            self.bands = make_real_gamma_orbitals(rows_rot, spheres, prep.energy, 0, n_stored, prep.meta, self.mesh)
        else:
            self.gauge = None
            self.real_gamma = False
            nb_padded = int(raw_rows.shape[1])
            last = np.minimum(np.arange(nb_padded), n_stored - 1)
            self.bands = Orbitals(
                raw_rows,
                at_points(raw_rows, spheres, prep.meta, self.mesh),
                np.asarray(prep.energy, float)[:, last],
                0,
                n_stored,
                None if spheres.partner is None else split(raw_rows, everywhere(spheres.partner, self.mesh), self.mesh),
            )
        self.occupied = self.load(0, prep.n_occ)
        self.by_point = collectives.transpose_xy(self.bands.points, self.mesh)
        self.frame, potentials = prep.frame.all_q(0), prep.potentials
        q, g, live = potentials.q, np.moveaxis(potentials.g, 1, 2), potentials.live
        self.convolution = Convolution(spheres, q, g, live, self.mesh)
        #: Places of ``-G - 2k`` and ``-G - 2q``, if the fields are real functions.
        self.opposite = None if jnp.iscomplexobj(prep.fields) else tuple(
            everywhere(x, self.mesh) for x in (spheres.partner, partners(q, g, live, self.convolution.grid)))
        # Points at a time for one term, which holds five functions per point: a tenth of the memory for these.  A
        # second set overlaps with them, and the work space of the products comes on top.
        n_k, per_rank = len(spheres.k_crys), prep.n_mu // self.mesh.size
        fields = 16.0 * prep.n_q * prep.fields.shape[2]
        others = 16.0 * 4 * n_k * spheres.spins**2 * spheres.g.shape[1]
        self.chunk = max(1, min(per_rank, int(0.1 * prep.device_budget / (fields + others))))
        #: Points at a time for the product with the fields, which sends all of them around.
        self.wide = max(1, int(0.1 * prep.device_budget / fields))
        self._mirrored_fields = None
        self._mirrored_fields_src = None

    def acquire_mirrored_fields(self) -> bool:
        """Cache ``y``-mirrored ``prep.fields`` when ``p * shard_bytes <= 0.1 * room`` (zero input comms)."""
        from lxkit import memory
        p = int(self.mesh.shape["x"])
        fields = getattr(self.prep, "fields", None)
        if p <= 1 or fields is None:
            return False
        cur = getattr(self, "_mirrored_fields", None)
        if cur is not None:
            if getattr(self, "_mirrored_fields_src", None) is fields and not cur.is_deleted():
                return True
            self.release_mirrored_fields()
        room = memory.room_or_none(bucketed=True)
        if room is None:
            room = getattr(self.prep, "device_budget", None)
        if room is None or float(room) <= 0.0:
            return False
        shard_bytes = float(fields.nbytes) / max(1, int(self.mesh.size))
        if float(p) * shard_bytes > _MIRRORED_FIELDS_ROOM_FRAC * float(room):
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

    def load(self, first: int, stop: int) -> Orbitals:
        return load_orbitals(
            self.prep.wfn, self.spheres, self.prep.energy, (first, stop), self.prep.meta, self.mesh,
            gauge=getattr(self, "gauge", None),
        )

    def act(
        self, halves, outer: Outer, f, g, table, *,
        active_bands: int | None = None, hermitian_spread: bool = False, trs_spinor_ok: bool = False,
    ) -> tuple:
        """``T = sum share f_i(e_n) F |n> Z_c <n| F^+`` for every ``g_j`` and ``Y`` for every ``f_i``, all as rows.

        ``table`` holds the terms ``(c, i, j, share)``.  Two lists: ``(T|a> of the stored bands, T|i> of the occupied
        ones)``, and ``Y|n>`` of the outer states.  ``halves``: ``h Z_c^+``; conjugated, it turns the fields into
        ``F Z h^+``, one function per point.  This is the most expensive product.  Real ``halves`` have real weights:
        then everything between the orbitals and the results is real.
        """
        from common.host_spill import safe_delete_owned
        mesh, bands, per_rank, total = self.mesh, self.bands, self.prep.n_mu // self.mesh.size, None
        real, spins = self.opposite is not None and not jnp.iscomplexobj(halves[0]), self.spheres.spins
        nb_padded = int(bands.rows.shape[1])
        ranks = int(mesh.size)
        # Skip trailing high empty bands whose weight is < 1e-15 (bucketed to <= 5 compile-safe sizes).
        n_active = (
            _active_band_bucket(int(active_bands), nb_padded, ranks)
            if active_bands is not None
            else _active_band_count(g, nb_padded, ranks)
        )
        cut_sums = n_active < nb_padded
        cut_spread = cut_sums and bool(hermitian_spread)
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
        room, n = 2 if real else 1, len(halves) + 2 * len(f) + 2 * len(g)
        chunk = max(1, min(per_rank, room * 5 * self.chunk // n))
        wide = chunk * max(1, min(-(-per_rank // chunk), room * self.wide // (len(halves) * chunk)))

        bands_rg = bool(getattr(bands, "real_gamma", False))
        occ_rg = bool(getattr(self.occupied, "real_gamma", False))
        outer_rg = bool(getattr(outer.orbitals, "real_gamma", False))
        f_weights = [everywhere(outer.orbitals.pad(np.conj(x))[:, None], mesh) for x in f]
        g_weights = [everywhere(bands.pad(x)[:, :n_active][:, None], mesh) for x in g]
        if cut_sums:
            bands_rows = slice_rows(bands.rows, n_active, mesh)
            split_mult = 1 if bands_rg else 2
            bands_split = (
                slice_rows(bands.split, split_mult * n_active, mesh)
                if (real and bands.split is not None) else None
            )
            bands_by_point = slice_face_axis(self.by_point, 2, n_active, mesh)
            bands_points = slice_face_axis(bands.points, 1, n_active, mesh) if cut_spread else bands.points
        else:
            bands_rows, bands_split, bands_by_point, bands_points = (
                bands.rows, bands.split, self.by_point, bands.points,
            )

        def sums(rows_arr, split_arr, by_point, weights_dev, is_real_orb: bool):
            """``sum_n conj(psi_n(mu) weight_n) psi_n`` for every weight as rows, one per point."""
            if real:
                mats = (
                    [by_point * x.real for x in weights_dev]
                    if is_real_orb
                    else [parts(by_point * x.real, 2, mesh) for x in weights_dev]
                )
                return combine_all(mats, split_arr, mesh)
            return combine_all([by_point * x for x in weights_dev], rows_arr, mesh, conj=True)

        def spread(points_arr, x, is_real_orb: bool):
            """``sum_mu psi_n(mu) x_mu``."""
            points = cut(points_arr, 2)
            return combine(points if (is_real_orb or not real) else parts(points, 1, mesh), x, mesh)
        try:
            for start in range(0, per_rank, chunk):
                count, inside = min(chunk, per_rank - start), start % wide

                def cut(a, axis, start=start, count=count, each=spins):
                    return part(a, axis, start * each, count * each, mesh)
                if inside == 0:
                    potentials = None                                   # frees the last ones first
                    potentials = self._potentials(
                        [cut(half, 1, count=min(wide, per_rank - start), each=1) for half in halves], real)
                if trs_spinor:
                    inner = part_spin_up(outer.by_point, 1, start, count, mesh)
                    final = part_spin_up(bands_by_point, 1, start, count, mesh)
                else:
                    inner, final = cut(outer.by_point, 1), cut(bands_by_point, 1)
                t, y = self.convolution(
                    [piece(x, inside, count, mesh) for x in potentials],
                    sums(outer.orbitals.rows, outer.orbitals.split, inner, f_weights, outer_rg),
                    sums(bands_rows, bands_split, final, g_weights, bands_rg),
                    table,
                    trs_spinor=trs_spinor,
                )
                found = (
                    [(spread(bands_points, x, bands_rg), spread(self.occupied.points, x, occ_rg)) for x in t],
                    [spread(outer.orbitals.points, x, outer_rg) for x in y],
                )
                total = found if total is None else jax.tree.map(jnp.add, total, found)
        finally:
            if cut_sums:
                safe_delete_owned(bands_rows, bands.rows)
                if bands_split is not None:
                    safe_delete_owned(bands_split, bands.split)
                safe_delete_owned(bands_by_point, self.by_point)
                if cut_spread:
                    safe_delete_owned(bands_points, bands.points)
        if not real:
            return total
        t_list, y_list = total
        to_b = complex_rows if bands_rg else join
        to_o = complex_rows if occ_rg else join
        to_out = complex_rows if outer_rg else join
        return (
            [(to_b(a, self.opposite[0], mesh), to_o(b, self.opposite[0], mesh)) for a, b in t_list],
            [to_out(c, self.opposite[0], mesh) for c in y_list],
        )

    def _potentials(self, halves, real: bool) -> list:
        """``sum_nu conj(half[mu, nu]) F_nu`` for every ``half``: real rows if they are real, else complex ones."""
        mesh, fields = self.mesh, self.prep.fields                      # not kept: they may have been on the host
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
            budget = float(getattr(self.prep, "device_budget", 0.0))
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
            budget = float(getattr(self.prep, "device_budget", 0.0))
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
        self.final = jnp.zeros_like(stored.occupied.rows)
        self.open = jnp.zeros_like(bands.rows)

    def add(self, terms, matrices, outer: Outer) -> None:
        """``matrices``: a :class:`gw.forces.preparation.Stack` between fields, weights of q included."""
        from distrib_la import adjoint_face
        s, mesh, bands = self.stored, self.stored.mesh, self.stored.bands
        nb_padded, ranks = int(bands.rows.shape[1]), int(mesh.size)
        own_cache = hasattr(s, "acquire_mirrored_fields") and getattr(s, "_mirrored_fields", None) is None
        if own_cache:
            s.acquire_mirrored_fields()
        try:
            for _, block in groupby(terms, key=lambda t: t.cos if t.block is None else t.block):
                block = list(block)
                of_matrix = {t.cos: t for t in block}                   # one term of every matrix
                (f, i), (g, j) = (_distinct([getattr(t, x) for t in block]) for x in ("f", "g"))
                df, dg = ([next(getattr(t, d) for t in block if getattr(t, x) is y) for y in ys]
                          for d, x, ys in (("df", "f", f), ("dg", "g", g)))
                table = tuple((list(of_matrix).index(t.cos), *at, float(t.share)) for *at, t in zip(i, j, block))
                all_real_herm = all(t.sin is None for t in block) and _weights_are_real((*f, *g))
                n_active = _active_band_count(g, nb_padded, ranks, slopes=dg)
                cut_spread = all_real_herm and n_active < nb_padded
                made_groups = (
                    s.halves_batch(list(of_matrix.values()), matrices)
                    if (len(of_matrix) > 1 and hasattr(s, "halves_batch"))
                    else list(zip(*(s.halves(t, matrices) for t in of_matrix.values())))
                )
                for made in made_groups:
                    halves, (turned, *_), (share, *_) = zip(*made)
                    turn, scale = np.conj if turned else np.asarray, share / len(s.spheres.k_crys)
                    inner, y = s.act(
                        halves, outer, [turn(x) for x in f], [turn(x) for x in g], table,
                        active_bands=n_active, hermitian_spread=cut_spread, trs_spinor_ok=all_real_herm,
                    )
                    for x, dx, (t_bands, t_occupied) in zip(g, dg, inner):
                        tx = bands.pad(turn(x))
                        tdx = bands.pad(turn(dx))
                        ov = overlaps(bands.rows, t_bands, mesh)
                        if cut_spread:
                            ov_pad = embed_face_cols(ov, nb_padded, mesh)
                            ov = _complete_hermitian_cols_program(mesh, n_active)(
                                ov_pad, adjoint_face(ov_pad, mesh=mesh),
                            )
                            t_open = embed_rows(
                                t_bands * everywhere((scale * tx[:, :n_active])[..., None], mesh), nb_padded, mesh,
                            )
                        else:
                            t_open = t_bands * everywhere((scale * tx)[..., None], mesh)
                        self.mixing = add_mixing(self.mixing, ov, bands.energy, scale * tx, scale * tdx, mesh)
                        self.final = self.final + t_occupied * everywhere(
                            (scale * s.occupied.pad(turn(x)))[..., None], mesh,
                        )
                        self.open = self.open + t_open
                    for x, dx, rows in zip(f, df, y):
                        outer.add(rows, *(scale * np.conj(outer.orbitals.pad(turn(w))) for w in (x, dx)))
                    # A rank that ran out of memory fails here; else the others wait for it in a collective.
                    jax.block_until_ready((self.mixing, self.final, self.open, outer.open))
        finally:
            if own_cache and hasattr(s, "release_mirrored_fields"):
                s.release_mirrored_fields()

    def rotation(self, orbitals: Orbitals, mixing):
        """``chi`` with ``sum_n 2 Re <n|dH|chi_n> = sum_mn mixing[m, n] <n|dH|m>``."""
        from distrib_la import hermitian_part
        mesh = self.stored.mesh
        return 0.5 * combine(hermitian_part(mixing, mesh=mesh), orbitals.rows, mesh, conj=True)

    def outside(self, x):
        """The part of rows above all stored bands."""
        rows, mesh = self.stored.bands.rows, self.stored.mesh
        return x - combine(overlaps(x, rows, mesh), rows, mesh, conj=True)
