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

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.fft_helpers import SphereBoxPlan
from common.host_spill import safe_delete
from lxkit import ordered_psum, ordered_psum_scatter

from .stage_inventory import (
    BAND_TAIL_EXACT_ROWS_CEIL,
    BAND_TAIL_EXACT_ROWS_DEV_FRAC,
    BAND_TAIL_EXACT_ROWS_FLOOR,
)
from .wave_rows import apply_face_to_wave_rows, compiled, from_real_rows

_BY_ROW = P(None, ("x", "y"), None)
_FACE = P(None, "x", "y")
#: Powers of ``x`` kept.
N_POWER = 3
#: The matrices: exchange, then the powers for filled and for empty stored bands.
N_MATRIX = 1 + 2 * N_POWER
#: Floor on polynomial energy span (units of ``edge``) so single-band systems never invert a singular Vandermonde.
_MIN_REACH = 1.0e-3
#: Transient batch cap (bytes/GPU) for streaming external bands inside :func:`_pair_program` (Lever L8).
_EXT_BATCH_BYTES = 32 << 20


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
    ``S_t`` for both, because the closures count all bands.
    """
    live = energies > 0.0
    w = jnp.where(live, energies, 1.0)
    out, dressed = [ops.mm(h, h, tb="C", alpha=-1.0)], [ops.lin((-1.0, h))]
    for reach, sign in ((filled, 1.0), (empty, -1.0)):
        a = polynomial(w, reach)
        g = [polynomial(float(x), reach) for x in nodes]
        for t in range(N_POWER):
            k = ops.herm(ops.mm(ops.col_scale(v, jnp.where(live, 0.5 / w * a[t], 0.0)), v, tb="C"))
            k = ops.lin((1.0, k), *((0.5 * x * float(g[i][t]), d) for i, (x, d) in enumerate(zip(nodes, residues))))
            # x = -|x| for filled bands.
            k = ops.lin((sign * (-1.0) ** (t if sign > 0 else 0) * edge**-t, k), (1.0, pull[t]))
            hk = ops.mm(h, k)
            dressed.append(hk)
            out.append(ops.herm(ops.mm(hk, h, tb="C")))
    return [jnp.conj(x) for x in dressed], out


@lru_cache(maxsize=4)
def _rows_program(mesh, paired: bool, as_complex: bool = False):
    """``Xi_mu`` of every matrix, rows split over the ranks as the fields: ``sum_nu conj(h K)_(mu nu) F_nu``.

    Of real functions (``paired`` and not ``as_complex``) the real rows in ``float32``; otherwise ``complex64``
    (converting paired real rows via ``from_real_rows`` on device so mixed-q grids share one canonical ``QStore``).
    """
    p = int(mesh.shape["x"])
    want_real = bool(paired and not as_complex)
    dtype = jnp.float32 if want_real else jnp.complex64

    def local(field, mats, partner):
        def _one(mat):
            row = apply_face_to_wave_rows(mat, field[0], p)
            if paired and as_complex and not jnp.iscomplexobj(row):
                row = from_real_rows(row, partner)
            return row.astype(dtype)
        return lax.map(_one, mats)

    return compiled(mesh, local, (_BY_ROW, _FACE, P()), _BY_ROW)


@lru_cache(maxsize=4)
def _promote_real_rows_to_c64_program(mesh):
    """Convert stored ``float32`` real rows ``(n_mat, mu, n_G)`` on ``_BY_ROW`` -> ``complex64`` via ``partner``."""
    def local(rows, partner):
        return from_real_rows(rows, partner).astype(jnp.complex64)

    return compiled(mesh, local, (_BY_ROW, P()), _BY_ROW)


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


@lru_cache(maxsize=4)
def _cast_psi_program(mesh):
    """Cast sharded ``psi`` to ``complex64`` on ``P(None, ('x','y'), None, None)`` (0 replicated ``ext_c64``)."""
    bands = P(None, ("x", "y"), None, None)
    return jax.jit(shard_map(lambda psi: psi.astype(jnp.complex64), mesh=mesh, in_specs=(bands,),
                             out_specs=bands, check_vma=False))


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


@lru_cache(maxsize=16)
def _strip_to_xi_program(mesh, n_q: int, n_mat: int, b: int):
    """Reshape a ``get_row_strip_device`` strip ``(n_q * n_mat, P*b, n_G)`` -> ``(n_mat, n_q, P*b, n_G)`` and mask ``< counted``."""
    nq_i, nm_i, b_i = int(n_q), int(n_mat), int(b)

    def local(strip, counted):
        xi = jnp.swapaxes(strip.reshape(nq_i, nm_i, b_i, int(strip.shape[2])), 0, 1)
        return jnp.where((jnp.arange(b_i, dtype=jnp.int32) >= counted)[None, None, :, None], xi, 0)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(_BY_ROW, P()),
        out_specs=P(None, None, ("x", "y"), None), check_vma=False))


def _phase(g, grid):
    """``exp(2 pi i g.r)`` on the grid for ``g`` ``(3,)`` in units of the reciprocal vectors."""
    e = [jnp.exp(2j * jnp.pi * g[c] * jnp.arange(m) / m).astype(jnp.complex64) for c, m in enumerate(grid)]
    return e[0][:, None, None] * e[1][:, None] * e[2]


@lru_cache(maxsize=16)
def _pair_program(mesh, plan, plan_z, b: int, n_loc: int, ns: int, pairs: tuple, n_w: int, n_mat: int,
                  real: bool, n_ext: int, ext_blk: int, stream_dens: bool = False):
    """The sums of :data:`pairs` ``(output, weight, matrix, factor)`` for ``b`` points of every rank.

    ``xi`` ``(matrix, q, b, n_G)`` are their rows, ``first`` the place of the first one on its rank;
    ``at_mu`` and ``ext_mu`` the values at the points of the stored and of the external orbitals.  External
    plane-wave bands are streamed directly from sharded ``psi`` in ``ext_blk`` batches (0 replicated
    ``ext_c64``).  ``real``: every q has real functions ``exp(i q r) Xi(r)``, given by their real rows,
    and two of them share a transform.  ``stream_dens``: evaluate ``D^(k+q)`` on demand inside ``(k, q)``
    instead of materializing all ``n_k`` grids simultaneously (guards large-``n_k`` HBM).
    """
    p, p_y, grid, n_out = int(mesh.size), int(mesh.shape["y"]), plan.fft_grid, N_POWER + 1
    n_e, eb = int(n_ext), max(1, min(int(ext_blk), int(n_ext)))
    n_ext_steps = -(-n_e // eb)
    ext_starts_np = np.arange(n_ext_steps, dtype=np.int32) * eb

    def up(plan_i, coef, index):
        return plan_i.compact_to_rbox(plan_i.scatter_to_compact(coef, index, compact_index=True), norm="forward")

    def local(psi, at_mu, weights, xi, ext_mu, first, live, index_k, index_q, partner, q_crys, target, shift, star):
        n_k, nb_loc, _, n_g = (int(d) for d in psi.shape)
        n_q = int(xi.shape[1])
        r_idx = lax.axis_index("x") * p_y + lax.axis_index("y")
        b_ids = r_idx * nb_loc + jnp.arange(nb_loc, dtype=jnp.int32)
        ext_starts = lax.optimization_barrier(jnp.asarray(ext_starts_np))
        mine = lax.dynamic_slice_in_dim(jnp.arange(n_loc), first, b)
        chunk = (jnp.arange(p)[:, None] * n_loc + mine[None]).reshape(-1)           # of every rank

        def density(k):
            """``D_w(r_mu, r)`` of the rank's points: ``(w, b, s, s', *grid)``."""
            a = at_mu[k][:, :, chunk] * live[chunk]
            part = jnp.einsum("wj,jsm,jtg->wmstg", weights[:, k], jnp.conj(a), psi[k])
            part = ordered_psum_scatter(part, ("x", "y"), scatter_dimension=1, tiled=True)
            return up(plan, part.reshape(-1, n_g), index_k[k]).reshape(n_w, b, ns, ns, *grid)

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
            psi_k = psi[k]
            ext_mu_k = ext_mu[k]

            def ext_step(_, e0):
                loc_dst = b_ids - e0
                in_blk = (loc_dst >= 0) & (loc_dst < eb) & (b_ids < n_e)
                safe_dst = jnp.where(in_blk, loc_dst, jnp.int32(eb))
                buf = jnp.zeros((eb, ns, n_g), dtype=jnp.complex64).at[safe_dst].set(psi_k, mode="drop")
                ext_b = ordered_psum(buf, ("x", "y"))                                # (eb, ns, n_g)
                idx_e = e0 + jnp.arange(eb, dtype=jnp.int32)
                here = jnp.conj(jnp.take(ext_mu_k, idx_e, axis=0, mode="fill", fill_value=0)[:, :, mine])
                half = jnp.einsum("ntg,pmstg->pnms", ext_b, z)
                return None, jnp.einsum("pnms,nsm->pn", half.astype(jnp.complex128), here)

            _, parts = lax.scan(ext_step, None, ext_starts, unroll=1)                # (n_ext_steps, n_out, eb)
            return jnp.transpose(parts, (1, 0, 2)).reshape(n_out, n_ext_steps * eb)[:, :n_e]
        out = lax.map(one_k, jnp.arange(n_k))
        return ordered_psum(jnp.moveaxis(out, 0, 1), ("x", "y"))
    rep, bands = P(), P(None, ("x", "y"), None, None)
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(bands, bands, P(None, None, ("x", "y")), P(None, None, ("x", "y"), None),
                  P(None, None, None, ("x", "y")), *([rep] * 9)),
        out_specs=rep, check_vma=False))


class ExactProduct:
    """Collects the matrices q by q in the second stage, then sums over the stored bands."""

    def __init__(self, tail, wfn, meta, mesh, n_q: int, *, scratch_dir: str | None = None):
        from common import collectives
        levels = tail.crystal.levels
        self.tail, self.wfn, self.meta, self.mesh, self.n_q = tail, wfn, meta, mesh, n_q
        self.scratch_dir = collectives.resolve_scratch_dir(scratch_dir, tail)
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
        self.real: list[bool] = []
        self._rows_store = None
        self._rows_real: bool = True
        self._row_shape: tuple[int, int, int] | None = None
        #: The matrices between centroids, one store for each; the second stage fills them.
        self.stores: list = []

    @property
    def rows_store(self):
        return self._rows_store

    def release(self) -> None:
        """Idempotently release all device, host-spill, and disk resources held by this object."""
        if self._rows_store is not None:
            self._rows_store.release()
            self._rows_store = None
        self.real = []
        if self.stores:
            for st in self.stores:
                if st is not None:
                    st.release()
            self.stores = []

    def _uncommitted_host_bytes(self) -> float:
        """Uncommitted (not-yet-written) per-device host bytes promised by lazy host stores."""
        ranks = max(1, int(self.mesh.size))
        n_loc = max(1, len(self.mesh.local_devices))
        uncommitted = 0.0
        for st in (*self.stores, *(getattr(self.tail, "residues", ()) or ())):
            if st is not None and getattr(st, "tier", None) == "host":
                planned = float(st.nbytes_total()) / float(ranks)
                committed = float(st.host_resident_bytes()) / float(n_loc)
                uncommitted += max(0.0, planned - committed)
        return uncommitted

    def _alloc_rows_store(self, shape_1q: tuple[int, int, int], *, as_real: bool):
        from common import collectives
        from common.collectives import reduce_scalar_processes
        from common.q_store import allocate_q_store
        from common.q_sweep import allocate_q_spill_output
        from runtime.tiles import static_cap_bytes

        dtype = np.float32 if as_real else np.complex64
        store_shape = (self.n_q * N_MATRIX, int(shape_1q[1]), int(shape_1q[2]))
        row_sh = NamedSharding(self.mesh, _BY_ROW)
        est_bytes = float(np.dtype(dtype).itemsize) * float(np.prod(store_shape)) / max(1, int(self.mesh.size))
        dev_cap = static_cap_bytes(
            BAND_TAIL_EXACT_ROWS_DEV_FRAC,
            floor=BAND_TAIL_EXACT_ROWS_FLOOR,
            ceil=BAND_TAIL_EXACT_ROWS_CEIL,
        )
        tpin = collectives.tier_pin_policy()
        local_on_dev = bool(
            collectives.disk_q_spill_policy() != "on"
            and tpin not in ("host", "disk")
            and not getattr(self.tail, "_park_to_disk", False)
            and est_bytes <= float(dev_cap)
        )
        on_device = bool(reduce_scalar_processes(local_on_dev, "and"))
        if on_device:
            return allocate_q_store(store_shape, dtype, row_sh, tier="device", tag="band_tail_exact_rows")
        return allocate_q_spill_output(
            store_shape, dtype, row_sh,
            qm_bytes=est_bytes,
            live_host_bytes=self._uncommitted_host_bytes(),
            force_disk=(True if getattr(self.tail, "_park_to_disk", False) else None),
            scratch_dir=self.scratch_dir,
            tag="band_tail_exact_rows",
            as_q_store=True,
        )

    def _partner_dev(self, iq: int, n_g: int, *, waves=None):
        if waves is not None and getattr(waves, "partner", None) is not None:
            return waves.partner, False
        w_fn = getattr(self.tail.potentials, "waves", None)
        if callable(w_fn):
            w_iq = w_fn(iq)[0]
            partner = w_iq.partner
            safe_delete(*(a for a in jax.tree.leaves(w_iq) if a is not partner))
            return partner, True
        from common.collectives import device_put_process_local
        return device_put_process_local(np.arange(int(n_g), dtype=np.int32), NamedSharding(self.mesh, P())), True

    def _promote_store_to_complex(self, n_written: int) -> None:
        old_st = self._rows_store
        new_st = self._alloc_rows_store(self._row_shape, as_real=False)
        if not old_st.is_resident:
            old_st.flush(agree=True)
        try:
            for prev_iq in range(n_written):
                prev_rows = old_st.get_device(
                    prev_iq * N_MATRIX, (prev_iq + 1) * N_MATRIX,
                    mesh_xy=self.mesh, agree=(old_st.tier == "disk"),
                )
                partner_d, owns_p = self._partner_dev(prev_iq, self._row_shape[2])
                try:
                    c_rows = _promote_real_rows_to_c64_program(self.mesh)(prev_rows, partner_d)
                finally:
                    safe_delete(prev_rows)
                    if owns_p:
                        safe_delete(partner_d)
                new_st.put_device(prev_iq * N_MATRIX, c_rows, delete=True)
        except BaseException:
            new_st.release()
            raise
        old_st.release()
        self._rows_store = new_st
        self._rows_real = False

    def add(self, f, dressed, paired: bool, *, waves=None) -> None:
        """Rows ``Xi`` of the next q from its fields; ``dressed`` ``(matrix, mu, nu)``.

        Stores all q-points in ONE canonical :class:`common.q_store.QStore` (``float32`` when all q are
        paired real TRIM, else ``complex64`` converted on device).  Stays on device only below
        ``0.06`` of static budget (agreed across ranks); otherwise spills via ``allocate_q_spill_output``
        (``HostQStore`` or ``DiskQStore`` respecting ``scratch_dir``).
        """
        iq = len(self.real)
        if iq == 0:
            all_fixed = bool(paired and all(map(self.tail.potentials.fixed, range(self.n_q))))
            self._rows_real = all_fixed
        elif self._rows_real and not paired:
            self._promote_store_to_complex(iq)

        as_complex = not self._rows_real
        if paired and as_complex:
            partner_d, owns_p = self._partner_dev(iq, int(f.shape[2]), waves=waves)
        else:
            from common.collectives import device_put_process_local_cached
            partner_d = device_put_process_local_cached(np.zeros((1,), dtype=np.int32), NamedSharding(self.mesh, P()))
            owns_p = False
        try:
            x = _rows_program(self.mesh, bool(paired), as_complex=as_complex)(f, dressed, partner_d)
        finally:
            if owns_p:
                safe_delete(partner_d)
        if self._rows_store is None:
            self._row_shape = tuple(int(d) for d in x.shape)
            self._rows_store = self._alloc_rows_store(self._row_shape, as_real=self._rows_real)
        self._rows_store.put_device(iq * N_MATRIX, x, delete=True)
        self.real.append(bool(paired))

    def finish(self, wfns, sym, *, room_bytes=None, force_stream_dens: bool | None = None) -> dict:
        """``2 (mixed - fitted)`` of every external state ``(k, n)`` in Ry: exchange and ``Sigma_c``."""
        from scipy.fft import next_fast_len
        from common.collectives import device_put_process_local, device_put_process_local_cached
        from common.kpoint_utils import match_kpoints_periodic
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
        grid = tuple(int(next_fast_len(int(2 * np.abs(g[..., c]).max() + np.abs(g_z[:, c]).max() + 2))) for c in range(3))
        plan = SphereBoxPlan.from_gvecs(g[..., 0], g[..., 1], g[..., 2], grid, mask=live)
        plan_z = SphereBoxPlan.from_gvecs(g_z[:, 0], g_z[:, 1], g_z[:, 2], grid, mask=z_live)

        def compact(plan_i, g_i, on):
            flat = np.ravel_multi_index(tuple(np.moveaxis(g_i % np.asarray(plan_i.fft_grid), -1, 0)), plan_i.fft_grid)
            size = int(np.prod(plan_i.bbox_shape))
            return np.where(on, plan_i.compact_box_index_np(np.where(on, flat, 0)),
                            size + np.arange(g_i.shape[-2])).astype(np.int32)
        k_crys = np.asarray(self.wfn.kvecs(k="full_bz"), dtype=np.float64)
        moved = k_crys[:, None] + np.asarray(fields.q)[None]                          # (k, q, 3)
        idx_flat, shift_err = match_kpoints_periodic(
            moved.reshape(-1, 3), k_crys, sign=-1, tol=None, require_bijection=False,
        )
        target = idx_flat.reshape(moved.shape[:2])
        shift = moved - k_crys[target]
        if not shift_err < 1.0e-6:
            raise ValueError(
                f"GATE band_tail_exact_kgrid: got: k + q misses the k-grid by {shift_err:.2e}; "
                "want: every k + q on the full k-grid (error < 1e-6); why: the exact-product density "
                "D^(k+q) indexes stored orbitals at k + q mod G; fix: use a commensurate k/q grid "
                "or set band_tail_exact = false.")

        if self._rows_store is not None and not self._rows_store.is_resident:
            self._rows_store.flush(agree=True)

        # ---- orbitals: all stored bands split over the ranks (external bands streamed in ext_blk batches)
        blocks = load_orbital_blocks(self.wfn, e[:, : levels.n_internal], mesh=mesh, grid=tuple(full),
                                     per_orbital_bytes=1.0e6)
        psi_raw, owned = blocks.acquire_resident_psi_g(blocks.n_bands, keep_cached=False)
        psi = at_mu = ext_mu = weights_dev = None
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
            psi = _cast_psi_program(mesh)(psi_raw)
            if owned:
                safe_delete(psi_raw)
            psi_raw = None
            at_mu, ext_mu = _ext_mu_and_cast_program(mesh, n_ext)(at_mu_raw)
            safe_delete(at_mu_raw)
            del at_mu_raw

            n_mu_glob = int(self._row_shape[1])
            n_loc = n_mu_glob // int(mesh.size)
            real = bool(self._rows_real and all(self.real))
            if real:
                partner_rows = []
                for iq in range(self.n_q):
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
            ext_blk = max(1, min(n_ext, int(_EXT_BATCH_BYTES) // max(1, 8 * ns * int(psi.shape[-1]))))
            run = _pair_program(
                mesh, plan, plan_z, b, n_loc, ns, tuple(pairs), len(w), N_MATRIX, real,
                n_ext, ext_blk, stream_dens,
            )
            strip_to_xi = _strip_to_xi_program(mesh, self.n_q, N_MATRIX, b)
            fixed = (put(np.asarray(basis.active_mask, np.float32)), put(compact(plan, g, live)),
                     put(compact(plan_z, np.moveaxis(g_z, 1, 2), z_live)), put(mirror),
                     put(np.asarray(fields.q, float)), put(target.astype(np.int32)),
                     put(np.rint(shift)), put(np.asarray(tail.wedge.star_sizes(), float)))
            weights_dev = put(weights, P(None, None, ("x", "y")))

            st = self._rows_store
            is_disk = bool(st.tier == "disk")
            total = 0.0
            for done in range(0, n_loc, b):
                at = min(done, n_loc - b)                # the last tile overlaps: what was counted is set to zero
                counted = done - at
                at_dev = device_put_process_local_cached(np.int32(at), rep)
                cnt_dev = device_put_process_local_cached(np.int32(counted), rep)
                strip = st.get_row_strip_device(
                    0, at, at + b, q1=self.n_q * N_MATRIX, mesh_xy=mesh, agree=is_disk,
                )
                try:
                    xi = strip_to_xi(strip, cnt_dev)
                finally:
                    if strip is not st.raw:
                        safe_delete(strip)
                try:
                    step_val = run(psi, at_mu, weights_dev, xi, ext_mu, at_dev, *fixed)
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
            safe_delete(weights_dev, at_mu, ext_mu, psi, *fixed)
            if self._rows_store is not None:
                self._rows_store.release()
                self._rows_store = None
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
