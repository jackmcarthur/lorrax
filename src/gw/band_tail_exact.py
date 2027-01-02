"""One exact product for the stored bands: the fit error of their charges in second order.

A charge ``c = psi_j psi_n*`` enters exchange, the stored electrons of ``Sigma_c`` and the subtraction
of the stored bands from the closures through its fit ``c~ = sum_mu zeta_mu c(r_mu)``.  Each of them is a
sum of

    sum_j w_j <c~|K|c~>,

``K`` a matrix between Coulomb-orthonormal fields, and the error of the fit enters once.  With

    2 Re <c|K|c~> - <c~|K|c~> = <c|K|c> - <c - c~|K|c - c~>

only its square is left.  The product with one exact charge needs no second fit:

    sum_j w_j <c|K|c~> = sum_mu psi_n*(r_mu) int psi_n(r) sum_q Xi^q_mu(r) D^(k+q)(r_mu, r) dr,
    Xi_mu = sum_nu F_nu (K h^+)_(nu mu),      D(r_mu, r) = sum_j w_j psi_j(r_mu) psi_j*(r),

matrix products on the plane-wave spheres and one transform per interpolation point, matrix and k.
``Sigma_c`` depends on the energy of the stored electron ``x = e_j - E_n`` through
``B(x) = sum_p v v^+ / (2 w (x + w))``; for this small correction a polynomial of degree 2 in x,
separately for filled and empty j, is enough.  The mixed products are sums of some 1e9 terms of random
sign in their last digits and are formed in single precision, the matrices ``K`` and the fitted products
in double.
"""
from __future__ import annotations

from functools import lru_cache
from math import comb
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.fft_helpers import SphereBoxPlan
from common.host_spill import release_spill_tree, safe_delete
from lxkit import ordered_psum, ordered_psum_scatter

from .wave_rows import apply_face_to_wave_rows, compiled, from_real_rows

_BY_ROW = P(None, ("x", "y"), None)
_FACE = P(None, "x", "y")
#: Powers of ``x`` kept.
N_POWER = 3
#: The matrices: exchange, then the powers for filled and for empty stored bands.
N_MATRIX = 1 + 2 * N_POWER
#: Floor on polynomial energy span (units of ``edge``) so single-band systems never invert a singular Vandermonde.
_MIN_REACH = 1.0e-3


def polynomial(energies, reach):
    """Coefficients ``(3, ...)`` of the parabola through ``1 / (x + w)`` at the Chebyshev points of ``[0, reach]``."""
    r = max(float(reach), _MIN_REACH)
    y = 0.5 * r * (1.0 - np.cos(np.pi * (np.arange(N_POWER) + 0.5) / N_POWER))
    inverse = np.linalg.inv(np.stack([y**p for p in range(N_POWER)], axis=1))
    if not isinstance(energies, jax.Array):
        e_np = np.asarray(energies, dtype=np.float64)
        return np.tensordot(inverse, 1.0 / (y.reshape(-1, *([1] * e_np.ndim)) + e_np), axes=1)
    inv_e = [1.0 / (float(yk) + energies) for yk in y]
    return jnp.stack([
        sum(float(inverse[p, k]) * inv_e[k] for k in range(N_POWER))
        for p in range(N_POWER)
    ])


def interactions(ops, h, v, energies, residues, nodes, pull, *, edge: float, filled: float, empty: float) -> tuple:
    """``(conj(h K), h K h^+)`` of the :data:`N_MATRIX` interactions ``K``, energies in Ry.

    ``v`` and ``energies`` the W model over the edge, ``residues`` at ``nodes`` (over the edge) the common
    poles, ``pull`` the matrices ``S_l`` of the closures; ``filled``, ``empty``: largest ``|x|`` over the edge.
    What belongs to ``x^t``: ``-V`` for exchange; ``B`` minus nothing for filled bands, ``-B`` for empty ones, and
    ``S_t`` for both, because the closures count all bands.  ``v = None``: the common poles alone.
    """
    if v is not None:
        live = energies > 0.0
        w = jnp.where(live, energies, 1.0)
    out, dressed = [ops.mm(h, h, tb="C", alpha=-1.0)], [ops.lin((-1.0, h))]
    for reach, sign in ((filled, 1.0), (empty, -1.0)):
        a = None if v is None else polynomial(w, reach)
        g = [polynomial(float(x), reach) for x in nodes]
        for t in range(N_POWER):
            common = tuple((0.5 * x * float(g[i][t]), d) for i, (x, d) in enumerate(zip(nodes, residues)))
            if v is None:
                k = ops.lin(*common)
            else:
                k = ops.herm(ops.mm(ops.col_scale(v, jnp.where(live, 0.5 / w * a[t], 0.0)), v, tb="C"))
                k = ops.lin((1.0, k), *common)
            # x = -|x| for filled bands.
            k = ops.lin((sign * (-1.0) ** (t if sign > 0 else 0) * edge**-t, k), (1.0, pull[t]))
            hk = ops.mm(h, k)
            dressed.append(hk)
            out.append(ops.herm(ops.mm(hk, h, tb="C")))
    return [jnp.conj(x) for x in dressed], out


@lru_cache(maxsize=4)
def _rows_program(mesh, paired: bool):
    """``Xi_mu`` of every matrix, rows split over the ranks as the fields: ``sum_nu conj(h K)_(mu nu) F_nu``.

    Of real functions (``paired``) the real rows, as the fields themselves come.
    """
    p, dtype = int(mesh.shape["x"]), jnp.float32 if paired else jnp.complex64

    def local(field, mats):
        return lax.map(lambda mat: apply_face_to_wave_rows(mat, field[0], p).astype(dtype), mats)
    return compiled(mesh, local, (_BY_ROW, _FACE), _BY_ROW)


def _good_size(n: int) -> int:
    while True:
        m = n
        for f in (2, 3, 5, 7):
            while m % f == 0:
                m //= f
        if m == 1:
            return n
        n += 1


@lru_cache(maxsize=4)
def _values_program(mesh, plan, lattice: tuple, n_tile: int):
    """``psi_j(r_mu)`` of the rank's stored bands: ``(k, j, s, mu)``."""
    bands, rep = P(None, ("x", "y"), None, None), P()

    def local(psi, points, index, k_crys):
        n_k, nb, ns, n_g = psi.shape

        def one_k(a):
            coef, at, k = a
            tiles = jnp.pad(coef, ((0, -nb % n_tile), (0, 0), (0, 0))).reshape(-1, n_tile, ns, n_g)
            out = lax.map(lambda c: plan.to_points(c, at, r_mu=points, lattice=lattice, norm="forward",
                                                   kvecs_frac=k, compact_index=True), tiles)
            return out.reshape(-1, ns, int(points.shape[0]))[:nb]
        return lax.map(one_k, (psi, index, k_crys))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(bands, rep, rep, rep), out_specs=bands, check_vma=False))


@lru_cache(maxsize=8)
def _ext_and_cast_psi_program(mesh, n_ext: int):
    """Extract replicated ``ext = psi[:, :n_ext]`` and cast ``(psi, ext)`` to ``complex64`` inside ``shard_map``."""
    p_y = int(mesh.shape["y"])
    n_e = int(n_ext)
    bands = P(None, ("x", "y"), None, None)

    def local(psi):
        n_k, nb_loc, ns, n_g = psi.shape
        psi_c64 = psi.astype(jnp.complex64)
        r_idx = lax.axis_index("x") * p_y + lax.axis_index("y")
        b_ids = r_idx * nb_loc + jnp.arange(nb_loc, dtype=jnp.int32)
        dst = jnp.where(b_ids < n_e, b_ids, jnp.int32(n_e))

        def one_k(p_k):
            buf = jnp.zeros((n_e, ns, n_g), dtype=jnp.complex64).at[dst].set(p_k, mode="drop")
            return ordered_psum(buf, ("x", "y"))

        ext_c64 = lax.map(one_k, psi_c64)
        return psi_c64, ext_c64

    return jax.jit(shard_map(local, mesh=mesh, in_specs=(bands,), out_specs=(bands, P()), check_vma=False))


@lru_cache(maxsize=8)
def _ext_mu_and_cast_program(mesh, n_ext: int):
    """Reshard ``at_mu[:, :n_ext]`` -> ``P(None, None, None, ('x','y'))`` (complex128) and cast ``at_mu`` -> complex64.

    Uses per-k ``ordered_psum_scatter(..., scatter_dimension=2)`` inside ``shard_map``: zero Shardy
    P-fold replication (Trap 1) and O(1/n_k) scratch memory.
    """
    p_y = int(mesh.shape["y"])
    n_e = int(n_ext)
    bands = P(None, ("x", "y"), None, None)
    mu_sh = P(None, None, None, ("x", "y"))

    def local(at_mu):
        _, nb_loc, ns, n_mu = at_mu.shape
        r_idx = lax.axis_index("x") * p_y + lax.axis_index("y")
        b_ids = r_idx * nb_loc + jnp.arange(nb_loc, dtype=jnp.int32)
        dst = jnp.where(b_ids < n_e, b_ids, jnp.int32(n_e))

        def one_k(a_k):
            buf = jnp.zeros((n_e, ns, n_mu), dtype=jnp.complex128).at[dst].set(a_k, mode="drop")
            return ordered_psum_scatter(buf, ("x", "y"), scatter_dimension=2, tiled=True)

        ext_mu_loc = lax.map(one_k, at_mu)
        return at_mu.astype(jnp.complex64), ext_mu_loc

    return jax.jit(shard_map(local, mesh=mesh, in_specs=(bands,), out_specs=(bands, mu_sh), check_vma=False))


@lru_cache(maxsize=8)
def _slice_1q_tile_program(mesh, b: int, to_complex: bool):
    """Slice ``b`` rank-local rows from one disk-restored q-point ``(N_MATRIX, n_mu, n_G)`` on ``_BY_ROW``."""
    def local(rows, first, counted, mirror_all, iq):
        part = lax.dynamic_slice_in_dim(rows, first, int(b), axis=1)
        if to_complex and not jnp.iscomplexobj(part):
            part = from_real_rows(part, mirror_all[iq])
        return jnp.where((jnp.arange(int(b)) >= counted)[:, None], part, 0)

    rep = P()
    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(_BY_ROW, rep, rep, rep, rep), out_specs=_BY_ROW, check_vma=False))


def _phase(g, grid):
    """``exp(2 pi i g.r)`` on the grid for ``g`` ``(3,)`` in units of the reciprocal vectors."""
    e = [jnp.exp(2j * jnp.pi * g[c] * jnp.arange(m) / m).astype(jnp.complex64) for c, m in enumerate(grid)]
    return e[0][:, None, None] * e[1][:, None] * e[2]


@lru_cache(maxsize=8)
def _pair_program(mesh, plan, plan_z, b: int, n_loc: int, ns: int, pairs: tuple, n_w: int, n_mat: int,
                  real: bool, stream_dens: bool = False):
    """The sums of :data:`pairs` ``(output, weight, matrix, factor)`` for ``b`` points of every rank.

    ``xi`` ``(matrix, q, b, n_G)`` are their rows, ``first`` the place of the first one on its rank;
    ``at_mu`` and ``ext_mu`` the values at the points of the stored and of the external orbitals.  ``real``: every q
    has real functions ``exp(i q r) Xi(r)``, given by their real rows, and two of them share a transform.
    ``stream_dens``: evaluate ``D^(k+q)`` on demand inside ``(k, q)`` instead of materializing all ``n_k`` grids
    simultaneously (guards large-``n_k`` HBM).
    """
    p, grid, n_out = int(mesh.size), plan.fft_grid, N_POWER + 1

    def up(plan_i, coef, index):
        return plan_i.compact_to_rbox(plan_i.scatter_to_compact(coef, index, compact_index=True), norm="forward")

    def local(psi, at_mu, weights, xi, ext, ext_mu, first, live, index_k, index_q, partner, q_crys, target, shift, star):
        n_k, n_q = int(psi.shape[0]), int(xi.shape[1])
        mine = lax.dynamic_slice_in_dim(jnp.arange(n_loc), first, b)
        chunk = (jnp.arange(p)[:, None] * n_loc + mine[None]).reshape(-1)           # of every rank

        def density(k):
            """``D_w(r_mu, r)`` of the rank's points: ``(w, b, s, s', *grid)``."""
            a = at_mu[k][:, :, chunk] * live[chunk]
            part = jnp.einsum("wj,jsm,jtg->wmstg", weights[:, k], jnp.conj(a), psi[k])
            part = ordered_psum_scatter(part, ("x", "y"), scatter_dimension=1, tiled=True)
            return up(plan, part.reshape(-1, int(psi.shape[-1])), index_k[k]).reshape(n_w, b, ns, ns, *grid)

        def field(a):
            """``Xi`` of one q ``(mat, b, *grid)``, complex, or real without its Bloch phase."""
            rows, index, mirror, q = a
            if not real:
                return up(plan_z, rows.reshape(n_mat * b, -1), index).reshape(n_mat, b, *grid)
            rows = jnp.pad(rows, ((0, n_mat % 2), (0, 0), (0, 0)))
            two = from_real_rows(rows[0::2], mirror) + 1j * from_real_rows(rows[1::2], mirror)
            two = up(plan_z, two.reshape(-1, two.shape[-1]), index).reshape(-1, b, *grid) * _phase(q, grid)
            return jnp.stack([two.real, two.imag], axis=1).reshape(-1, b, *grid)[:n_mat]
        fields = lax.map(field, (jnp.swapaxes(xi, 0, 1), index_q, partner, q_crys))  # (q, mat, b, *grid)
        dens = None if stream_dens else lax.map(density, jnp.arange(n_k))            # (k', w, b, s, s', *grid)

        def one_k(k):
            def add(total, q):
                d = density(target[k, q]) if stream_dens else dens[target[k, q]]
                x = fields[q]
                turn = star[q].astype(jnp.float32) * _phase(shift[k, q] - (q_crys[q] if real else 0.0), grid)
                new = [sum(c * x[m][:, None, None] * jnp.conj(d[w]) for out, w, m, c in pairs if out == o) for o in range(n_out)]
                return total + jnp.stack(new) * turn, None
            total, _ = lax.scan(add, jnp.zeros((n_out, b, ns, ns, *grid), jnp.complex64), jnp.arange(n_q))
            z = plan.gather_from_compact(plan.rbox_to_compact(
                jnp.conj(total).reshape(-1, *grid), norm="forward"), index_k[k], compact_index=True)
            z = jnp.conj(z).reshape(n_out, b, ns, ns, -1)
            here = jnp.conj(ext_mu[k][:, :, mine])                                    # (n, s, b)
            half = jnp.einsum("ntg,pmstg->pnms", ext[k], z)
            return jnp.einsum("pnms,nsm->pn", half.astype(jnp.complex128), here)
        out = lax.map(one_k, jnp.arange(n_k))
        return ordered_psum(jnp.moveaxis(out, 0, 1), ("x", "y"))
    rep, bands = P(), P(None, ("x", "y"), None, None)
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(bands, bands, P(None, None, ("x", "y")), P(None, None, ("x", "y"), None), rep,
                  P(None, None, None, ("x", "y")), *([rep] * 9)),
        out_specs=rep, check_vma=False))


@lru_cache(maxsize=4)
def _tile_program(mesh, b: int, n_q: int, real: bool):
    """``b`` rows of every rank from ``first`` on, of every q: ``(matrix, q, b, n_G)``, without the ``counted`` first ones."""
    def local(rows, first, counted, mirror):
        parts = [lax.dynamic_slice_in_dim(x, first, b, axis=1) for x in rows]
        if not real:
            parts = [x if jnp.iscomplexobj(x) else from_real_rows(x, mirror[iq]) for iq, x in enumerate(parts)]
        return jnp.where((jnp.arange(b) >= counted)[:, None], jnp.stack(parts, axis=1), 0)
    rep = P()
    return jax.jit(shard_map(local, mesh=mesh, in_specs=((_BY_ROW,) * n_q, rep, rep, rep),
                             out_specs=P(None, None, ("x", "y"), None), check_vma=False))


@lru_cache(maxsize=4)
def _stack_q_tiles_program(mesh, n_q: int):
    """Stack ``n_q`` per-q row tiles ``(N_MATRIX, P*b, n_G)`` on ``_BY_ROW`` into ``(N_MATRIX, n_q, P*b, n_G)``."""
    def local(*parts):
        return jnp.stack(parts, axis=1)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(_BY_ROW,) * int(n_q),
        out_specs=P(None, None, ("x", "y"), None), check_vma=False))


def _complex_rows(rows, mirror) -> np.ndarray:
    """:func:`gw.wave_rows.from_real_rows` in host memory."""
    m = rows[..., mirror]
    return (0.5 * ((rows + m) + 1j * (m - rows))).astype(np.complex64)


class ExactProduct:
    """Collects the matrices q by q in the second stage, then sums over the stored bands."""

    def __init__(self, tail, wfn, meta, mesh, n_q: int):
        levels = tail.crystal.levels
        self.tail, self.wfn, self.meta, self.mesh, self.n_q = tail, wfn, meta, mesh, n_q
        e, f = levels.band_energy, levels.occupation
        self.f = np.zeros_like(e)
        self.f[:, : f.shape[1]] = f
        self.stored = np.broadcast_to((np.arange(e.shape[1]) < levels.n_internal) * 1.0, e.shape)
        filled, empty = self.f > 0.5, (self.f <= 0.5) & (self.stored > 0)
        if not bool(filled.any()) or not bool(empty.any()):
            raise ValueError(
                f"GATE band_tail_exact_bands: got: filled={int(filled.sum())}, empty={int(empty.sum())} stored states; "
                "want: at least one filled and one empty stored band; why: exact-product polynomials expand "
                "separately over filled and empty stored states; fix: raise number_bands_sigma or set "
                "band_tail_exact = false.")
        top, bottom = float(e[filled].max()), float(e[empty].min())
        r_f = (top - float(e[filled].min())) / tail.edge_ry
        r_e = (float(e[empty].max()) - bottom) / tail.edge_ry
        self.reach = (max(float(r_f), _MIN_REACH), max(float(r_e), _MIN_REACH))
        self.rows, self.real, self.partners, self.on_device = [], [], [], True
        self._rows_to_disk = False
        self._rows_real_store = None
        self._rows_cplx_store = None
        self._row_shape: tuple[int, int, int] | None = None
        #: The matrices between centroids, one store for each; the second stage fills them.
        self.stores: list = []

    def release(self) -> None:
        """Idempotently release all device, host-spill, and disk resources held by this object."""
        if self.rows:
            release_spill_tree(self.rows)
            self.rows = []
        self.partners = []
        for attr in ("_rows_real_store", "_rows_cplx_store"):
            st = getattr(self, attr, None)
            if st is not None:
                st.release()
                setattr(self, attr, None)
        if self.stores:
            for st in self.stores:
                if st is not None:
                    st.release()
            self.stores = []

    def _get_or_alloc_rows_disk_store(self, paired: bool, shape_1q: tuple[int, int, int]):
        from common.q_sweep import allocate_q_spill_output
        attr, dtype, tag = (
            ("_rows_real_store", np.float32, "band_tail_exact_rows_real")
            if paired else
            ("_rows_cplx_store", np.complex64, "band_tail_exact_rows")
        )
        st = getattr(self, attr)
        if st is None:
            st = allocate_q_spill_output(
                (self.n_q * N_MATRIX, int(shape_1q[1]), int(shape_1q[2])),
                dtype, NamedSharding(self.mesh, _BY_ROW), force_disk=True, tag=tag, as_q_store=True,
            )
            setattr(self, attr, st)
        return st

    def add(self, f, dressed, paired: bool, partner=None) -> None:
        """Rows ``Xi`` of the next q from its fields; ``dressed`` ``(matrix, mu, nu)``.

        Stays on device when all-q rows fit within 1/6 of the static budget (agreed across ranks);
        otherwise spills via strip-chunked :func:`common.collectives.spill_to_host` or rank-local
        disk scratch (:class:`common.q_store.DiskQStore`) when host RAM headroom is tight.
        """
        from common.collectives import reduce_scalar_processes, spill_to_host
        from common.gpu_utils import host_bytes_per_process
        from runtime.tiles import static_cap_bytes

        iq = len(self.rows)
        x = _rows_program(self.mesh, bool(paired))(f, dressed)
        self.real.append(bool(paired))
        self.partners.append(None if (not paired or partner is None) else np.asarray(partner, dtype=np.int32))
        if iq == 0:
            self._row_shape = tuple(int(d) for d in x.shape)
            every = float(x.nbytes) * (2.0 if paired else 1.0) * self.n_q / int(self.mesh.size)
            all_fixed = all(map(self.tail.potentials.fixed, range(self.n_q)))
            est_bytes = every * (0.5 if all_fixed else 1.0)
            local_on_dev = bool(est_bytes <= static_cap_bytes(1.0 / 6.0, floor=1 << 30, ceil=16 << 30))
            self.on_device = bool(reduce_scalar_processes(local_on_dev, "and"))
            if not self.on_device:
                host_avail = host_bytes_per_process()
                n_loc_devs = max(1, len(self.mesh.local_devices))
                tight_host = (
                    host_avail is not None
                    and math.isfinite(float(host_avail))
                    and (est_bytes * float(n_loc_devs)) > 0.5 * float(host_avail)
                )
                local_disk = bool(getattr(self.tail, "_park_to_disk", False) or tight_host)
                self._rows_to_disk = bool(reduce_scalar_processes(local_disk, "or"))
        if self.on_device:
            self.rows.append(x)
            return
        if not self._rows_to_disk:
            self.rows.append(spill_to_host(x))
            return
        st = self._get_or_alloc_rows_disk_store(bool(paired), tuple(int(d) for d in x.shape))
        st.put_device(iq * N_MATRIX, x, delete=True)
        self.rows.append(("real_disk" if paired else "cplx_disk", iq))

    def finish(self, wfns, sym, *, room_bytes=None, force_stream_dens: bool | None = None) -> dict:
        """``2 (mixed - fitted)`` of every external state ``(k, n)`` in Ry: exchange and ``Sigma_c``."""
        from common.collectives import (
            device_put_process_local, device_put_process_local_cached, device_put_process_tiles,
        )
        from runtime.tiles import static_cap_bytes
        from . import cohsex_sigma
        from .band_tail_electrons import symmetrized
        from .band_tail_orbitals import load_orbital_blocks

        tail, mesh, meta, fields = self.tail, self.mesh, self.meta, self.tail.potentials
        levels, n_ext = tail.crystal.levels, int(tail.n_external)
        e, e0 = levels.band_energy, levels.top_ry
        rep = NamedSharding(mesh, P())

        def put(x, spec=None):
            return device_put_process_local(np.ascontiguousarray(x), rep if spec is None else NamedSharding(mesh, spec))
        occupied, vacant = self.f * self.stored, (1.0 - self.f) * self.stored
        w = np.stack([s * (e - e0) ** m for s in (occupied, vacant) for m in range(N_POWER)])
        # x^t = sum_m binom(t, m) (e_j - e0)^m (e0 - E_n)^(t - m); output 0 is exchange, 1 + p the power p of e0 - E_n.
        pairs = [(0, 0, 0, 1.0)] + [
            (1 + t - m, s * N_POWER + m, 1 + s * N_POWER + t, float(comb(t, m)))
            for s in range(2) for t in range(N_POWER) for m in range(t + 1)]

        # ---- the plane waves on a grid that is just large enough
        box = np.asarray(self.wfn.box_index(k="full_bz"))
        full = np.asarray(tail.crystal.grid)
        n_k, _ = box.shape
        live = box < int(np.prod(full))
        g = np.stack(np.unravel_index(np.where(live, box, 0), tuple(full)), axis=-1)
        g = np.where(live[..., None], (g + full // 2) % full - full // 2, 0)
        z_live = np.asarray(fields.live) & (np.asarray(fields.v) > 0.0)
        g_z = np.where(z_live[:, None, :], fields.g, 0)
        grid = tuple(_good_size(int(2 * np.abs(g[..., c]).max() + np.abs(g_z[:, c]).max() + 2)) for c in range(3))
        plan = SphereBoxPlan.from_gvecs(g[..., 0], g[..., 1], g[..., 2], grid, mask=live)
        plan_z = SphereBoxPlan.from_gvecs(g_z[:, 0], g_z[:, 1], g_z[:, 2], grid, mask=z_live)

        def compact(plan_i, g_i, on):
            flat = np.ravel_multi_index(tuple(np.moveaxis(g_i % np.asarray(plan_i.fft_grid), -1, 0)), plan_i.fft_grid)
            size = int(np.prod(plan_i.bbox_shape))
            return np.where(on, plan_i.compact_box_index_np(np.where(on, flat, 0)),
                            size + np.arange(g_i.shape[-2])).astype(np.int32)
        k_crys = np.asarray(self.wfn.kvecs(k="full_bz"), dtype=np.float64)
        moved = k_crys[:, None] + np.asarray(fields.q)[None]                          # (k, q, 3)
        apart = moved[:, :, None] - k_crys[None, None]
        target = np.argmin(np.sum(np.abs(apart - np.rint(apart)), axis=-1), axis=-1)
        shift = moved - k_crys[target]
        shift_err = float(np.abs(shift - np.rint(shift)).max()) if shift.size else 0.0
        if not shift_err < 1.0e-6:
            raise ValueError(
                f"GATE band_tail_exact_kgrid: got: k + q misses the k-grid by {shift_err:.2e}; "
                "want: every k + q on the full k-grid (error < 1e-6); why: the exact-product density "
                "D^(k+q) indexes stored orbitals at k + q mod G; fix: use a commensurate k/q grid "
                "or set band_tail_exact = false.")

        for st in (self._rows_real_store, self._rows_cplx_store):
            if st is not None and not st.is_resident:
                st.flush(agree=True)

        # ---- orbitals: all stored bands split over the ranks, the external ones on every rank
        blocks = load_orbital_blocks(self.wfn, e[:, : levels.n_internal], mesh=mesh, grid=tuple(full),
                                     per_orbital_bytes=1.0e6)
        psi_raw, owned = blocks.acquire_resident_psi_g(blocks.n_bands, keep_cached=False)
        psi = at_mu = ext = ext_mu = weights_dev = None
        fixed = ()
        try:
            nb = int(psi_raw.shape[1])
            weights = np.zeros((len(w), n_k, nb), np.float32)
            weights[:, :, : levels.n_internal] = w[:, :, : levels.n_internal]
            ns = int(psi_raw.shape[2])
            room, basis = static_cap_bytes(0.15, floor=1 << 30, ceil=6 << 30), meta.mu_basis
            whole = SphereBoxPlan.from_gvecs(g[..., 0], g[..., 1], g[..., 2], tuple(int(v) for v in full), mask=live)
            n_tile = max(1, min(nb // int(mesh.size), int(room // (48.0 * ns * float(np.prod(full))))))
            pts_d, idx_w_d, k_d = (
                put(np.asarray(basis.packed_indices, dtype=np.int32)),
                put(compact(whole, g, live)),
                put(k_crys),
            )
            try:
                at_mu_raw = _values_program(mesh, whole, tuple(int(v) for v in basis.lattice), n_tile)(
                    psi_raw, pts_d, idx_w_d, k_d)
            finally:
                safe_delete(pts_d, idx_w_d, k_d)
            psi, ext = _ext_and_cast_psi_program(mesh, n_ext)(psi_raw)
            if owned:
                safe_delete(psi_raw)
            psi_raw = None
            at_mu, ext_mu = _ext_mu_and_cast_program(mesh, n_ext)(at_mu_raw)
            safe_delete(at_mu_raw)
            del at_mu_raw

            n_mu_glob, n_g_row = int(self._row_shape[1]), int(self._row_shape[2])
            n_loc = n_mu_glob // int(mesh.size)
            real = all(self.real)                                       # else all rows are made complex
            if any(self.real):
                partner_rows = []
                for iq in range(self.n_q):
                    if not self.real[iq]:
                        partner_rows.append(np.arange(g_z.shape[-1], dtype=np.int32))
                    elif iq < len(self.partners) and self.partners[iq] is not None:
                        partner_rows.append(self.partners[iq])
                    else:
                        w_iq = fields.waves(iq)[0]
                        try:
                            partner_rows.append(np.asarray(w_iq.partner, dtype=np.int32))
                        finally:
                            safe_delete(*jax.tree.leaves(w_iq))
                mirror = np.stack(partner_rows)
            else:
                mirror = np.zeros(g_z[:, 0].shape, np.int32)
            n_grid = float(np.prod(grid))
            dens_all_bytes = 8.0 * n_grid * ns * ns * len(w) * n_k
            stream_dens = (bool(force_stream_dens) if force_stream_dens is not None
                           else bool(dens_all_bytes > 0.5 * float(room)))
            dens_factor = len(w) if stream_dens else (n_k * len(w))
            size = 8.0 * n_grid * (
                ns * ns * (dens_factor + 3 * (N_POWER + 1)) + self.n_q * (N_MATRIX + 1) * (0.5 if real else 1.0))
            b = max(1, min(n_loc, int(room // max(size, 1.0))))
            b = -(-n_loc // -(-n_loc // b))                             # equal tiles
            run = _pair_program(mesh, plan, plan_z, b, n_loc, ns, tuple(pairs), len(w), N_MATRIX, real, stream_dens)
            fixed = (put(np.asarray(basis.active_mask, np.float32)), put(compact(plan, g, live)),
                     put(compact(plan_z, np.moveaxis(g_z, 1, 2), z_live)), put(mirror),
                     put(np.asarray(fields.q, float)), put(target.astype(np.int32)),
                     put(np.rint(shift)), put(np.asarray(tail.wedge.star_sizes(), float)))
            weights_dev = put(weights, P(None, None, ("x", "y")))
            spec = NamedSharding(mesh, P(None, None, ("x", "y"), None))
            shape = (N_MATRIX, len(self.rows), int(mesh.size) * b, n_g_row)
            first = sorted(ix[2].start or 0 for ix in spec.addressable_devices_indices_map(shape).values())

            host_shards = None
            if (not self.on_device) and (not self._rows_to_disk):
                row_spec = NamedSharding(mesh, _BY_ROW)
                row_idx_map = row_spec.addressable_devices_indices_map(self._row_shape)
                host_shards = [
                    [buf for _, buf in sorted(sp.shards, key=lambda pair_db: row_idx_map[pair_db[0]][1].start or 0)]
                    for sp in self.rows
                ]

            total = 0.0
            for done in range(0, n_loc, b):
                at = min(done, n_loc - b)                # the last tile overlaps: what was counted is set to zero
                counted = done - at
                at_dev = device_put_process_local_cached(np.int32(at), rep)
                cnt_dev = device_put_process_local_cached(np.int32(counted), rep)
                if self.on_device:
                    xi = _tile_program(mesh, b, len(self.rows), real)(
                        tuple(self.rows), at_dev, cnt_dev, fixed[3])
                elif not self._rows_to_disk:
                    def tile(ix, at=at, counted=counted):
                        dev_i = first.index(ix[2].start or 0)
                        part = [hs[dev_i][:, at: at + b] for hs in host_shards]
                        if not real:
                            part = [_complex_rows(x, mirror[iq]) if self.real[iq] else x for iq, x in enumerate(part)]
                        stacked = np.stack(part, axis=1)
                        stacked[:, :, :counted] = 0.0
                        return stacked
                    xi = device_put_process_tiles(shape, spec, tile)
                else:
                    parts_q = []
                    try:
                        for iq, (kind, q_slot) in enumerate(self.rows):
                            st = self._rows_real_store if kind == "real_disk" else self._rows_cplx_store
                            full_q = st.get_device(q_slot * N_MATRIX, (q_slot + 1) * N_MATRIX)
                            iq_dev = device_put_process_local_cached(np.int32(iq), rep)
                            try:
                                part_q = _slice_1q_tile_program(mesh, b, not real)(
                                    full_q, at_dev, cnt_dev, fixed[3], iq_dev)
                            finally:
                                safe_delete(full_q)
                            parts_q.append(part_q)
                        xi = _stack_q_tiles_program(mesh, len(parts_q))(*parts_q)
                    finally:
                        safe_delete(*parts_q)
                try:
                    step_val = run(psi, at_mu, weights_dev, xi, ext, ext_mu, at_dev, *fixed)
                finally:
                    safe_delete(xi)
                if isinstance(total, jax.Array):
                    prev_tot = total
                    total = prev_tot + step_val
                    safe_delete(prev_tot, step_val)
                else:
                    total = step_val
            mixed = np.real(np.asarray(total)) / (n_k * float(np.prod(full)))        # (1 + power, k, n)
            safe_delete(total)
        finally:
            if owned and psi_raw is not None:
                safe_delete(psi_raw)
            safe_delete(ext, weights_dev, at_mu, ext_mu, psi, *fixed)
            if self.rows:
                release_spill_tree(self.rows)
                self.rows = []
            self.partners = []
            for attr in ("_rows_real_store", "_rows_cplx_store"):
                st = getattr(self, attr, None)
                if st is not None:
                    st.release()
                    setattr(self, attr, None)
            if hasattr(blocks, "release_device_cache"):
                blocks.release_device_cache()

        # ---- the same sums with fitted products
        lists = [(0, 0)] + [(1 + s * N_POWER + t, s * N_POWER + m)
                            for s in range(2) for t in range(N_POWER) for m in range(t + 1)]
        diag = cohsex_sigma.compute_sigma_x_stored_tail(
            wfns, self.stores, tail.wedge, list(w), lists, meta, mesh, nb_out=n_ext, room_bytes=room_bytes)
        fitted = np.zeros_like(mixed)
        for (m, i), d in zip(lists, diag):
            t, power = (m - 1) % N_POWER, i % N_POWER
            fitted[0 if m == 0 else 1 + t - power] += (1.0 if m == 0 else comb(t, power)) * -np.real(d)[:, :n_ext]
        back = (e0 - e[:, :n_ext])[None] ** np.arange(N_POWER)[:, None, None]
        change = 2.0 * (mixed - fitted)
        parts = np.stack([change[0], np.sum(back * change[1:], axis=0), mixed[0], fitted[0]])
        irr = np.asarray(sym.irr_idx_k)
        return dict(zip(("exchange", "correlation", "mixed_x", "fitted_x"), symmetrized(parts, e[:, :n_ext], irr)),
                    grid=grid, tile=b)
