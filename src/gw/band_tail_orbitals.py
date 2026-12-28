"""The orbitals of the band tail, split over the ranks.

The tables of :mod:`gw.band_tail_moments` are sums over all needed orbitals of the full
k grid.  No rank holds them all: they are cut into blocks ``(k, bands)`` of one width, rank
``r`` owns a contiguous slice ``[r * steps : (r + 1) * steps]``, reads only those, and keeps
them on the host.  Three sweeps use them: the density, the tables together with the orbitals'
values on the atoms' spheres, and the values of single states at the end.  All blocks have
one shape (missing bands are zero), and every rank makes the same number of steps, so all
ranks run the same programs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from . import band_tail_moments as btm

_RANKS = P(("x", "y"))
_WIDTH = 16                             # bands per block at most
#: Max per-rank host orbital bytes cached stacked on device across density -> tables -> values.
_OWN_DEV_CACHE_BYTES = 128 << 20


@lru_cache(maxsize=2)
def _coupling_is_real_program():
    """Single-sync fallback check when ``Projectors.couplings_is_real`` is unset."""
    def _run(coup):
        c_max = jnp.max(jnp.abs(coup))
        c_im = jnp.max(jnp.abs(coup.imag))
        return (c_max == 0.0) | (c_im <= 1.0e-12 * c_max)

    return jax.jit(_run)


def _scatter_u_step_host(u_view: np.ndarray, part_view: np.ndarray, step: int) -> None:
    """Copy one step's ``(own_at, 2, ranks, width, ns, n_s)`` into ``u_view[:, :, :, step]``."""
    # Parallelize across own_at via the shared bounded host pool when large enough to amortize dispatch.
    n_at = int(part_view.shape[0])
    if n_at >= 2 and int(part_view.nbytes) >= (4 << 20):
        from common.collectives import _host_pool_map

        def _copy_atom(a: int) -> None:
            u_view[a, :, :, step] = part_view[a]

        _host_pool_map(_copy_atom, range(n_at), workers=min(8, n_at))
    else:
        u_view[:, :, :, step] = part_view


def process_world(mesh) -> int:
    """Number of host processes spanning ``mesh`` (1 on single-process multi-device meshes)."""
    local = getattr(mesh, "local_devices", None)
    n_local = len(local) if local is not None else 1
    return max(1, int(mesh.size) // max(1, n_local))


@lru_cache(maxsize=16)
def _density_program(plan):
    def _step(rho, coeff, index, weights):
        psi = plan.compact_to_rbox(plan.scatter_to_compact(coeff, index, compact_index=True),
                                   norm="forward")
        return rho + jnp.sum(weights[:, None, None, None, None] * (psi.real**2 + psi.imag**2),
                             axis=(0, 1))

    return jax.jit(_step, donate_argnums=(0,))


@lru_cache(maxsize=16)
def _table_program(plan, has_at: bool, pair_real: bool = False):
    def _step(theta, spill, diag_abs, diag_sq, coeff, index, k_crys, eps, weights, ham, at):
        """One block into the tables; its ``psi`` and ``(H - eps) psi`` at the points ``at``."""
        g = btm.orbital_functions(coeff, index, k_crys, eps, ham, plan=plan, real_gamma=pair_real)
        new, spill = btm.add_tables(theta[0], spill, g, weights)
        left = btm.remainder(g)
        if pair_real:
            diag = jnp.sum(jnp.mean(g[0] * left, axis=-1), axis=-1)
        else:
            diag = jnp.sum(jnp.mean(g[0].real * left.real + g[0].imag * left.imag, axis=-1), axis=-1)
        abs_w = jnp.abs(weights)
        diag_abs = diag_abs + abs_w @ jnp.abs(diag)
        diag_sq = diag_sq + abs_w @ (diag * diag)
        theta = new[None]
        if not has_at:
            return theta, spill, diag_abs, diag_sq, None
        # Gather sphere points before stacking to avoid a full-grid 2x stack buffer.
        psi_at = jnp.take(g[0], at, axis=-1)                        # (nb, ns, n_at, n_s)
        rem_at = jnp.take(left, at, axis=-1)
        values = jnp.stack([psi_at, rem_at], axis=0)                # (2, nb, ns, n_at, n_s)
        return theta, spill, diag_abs, diag_sq, jnp.transpose(values, (3, 0, 1, 2, 4))

    return jax.jit(_step, donate_argnums=(0, 1, 2, 3))


@lru_cache(maxsize=16)
def _value_program(plan, pair_real: bool = False):
    def _step(pull, coeff, index, k_crys, eps, ham):
        g = btm.orbital_functions(coeff, index, k_crys, eps, ham, plan=plan, real_gamma=pair_real)
        return btm.table_values(pull, g)

    return jax.jit(_step)


@lru_cache(maxsize=4)
def _to_atom_owners(mesh):
    """``(atom, 2, band, spin, point)``: from split over bands to split over atoms."""
    from lxkit import all_to_all
    return jax.jit(shard_map(
        lambda x: all_to_all(x, ("x", "y"), split_axis=0, concat_axis=2, tiled=True),
        mesh=mesh, in_specs=P(None, None, ("x", "y"), None, None),
        out_specs=P(("x", "y"), None, None, None, None), check_vma=False))


def _global(local, axis: int, mesh):
    """This rank's tile of an array that is split over all ranks along ``axis``."""
    from common.collectives import put_local_device_shards
    local_devs = list(mesh.local_devices)
    n_local = len(local_devs)
    spec = P(*(("x", "y") if a == axis else None for a in range(local.ndim)))
    if n_local == 1:
        shape = list(local.shape)
        shape[axis] *= int(mesh.size)
        return put_local_device_shards(tuple(shape), NamedSharding(mesh, spec),
                                       [(local_devs[0], local)])
    if local.shape[axis] % n_local != 0:
        raise ValueError(
            f"_global: local axis {axis} length {local.shape[axis]} is not divisible by "
            f"{n_local} local devices")
    shape = list(local.shape)
    shape[axis] *= process_world(mesh)
    chunks = np.split(np.asarray(local), n_local, axis=axis)
    return put_local_device_shards(tuple(shape), NamedSharding(mesh, spec),
                                   list(zip(local_devs, chunks)))


def _tile(a):
    return np.asarray(a.addressable_shards[0].data)


@dataclass
class OrbitalBlocks:
    """This rank's blocks of the lowest ``n`` orbitals of every k of the full zone.

    ``slot`` runs over ``steps * P * width`` places in contiguous ``(k, band)`` block order;
    ``k_of`` and ``band_of`` name the orbital of each, -1 for the empty ones.
    """

    mesh: object
    grid: tuple
    k_crys: np.ndarray                  # (n_k, 3)
    energy: np.ndarray                  # (n_k, n), Ry
    index: np.ndarray                   # (n_k, n_G) flat box cells, pads outside the box
    width: int
    steps: int
    k_of: np.ndarray
    band_of: np.ndarray
    own: list = field(default_factory=list)      # (k, coeff (width, ns, n_G)) per step
    plan: object = None
    _compact_index: np.ndarray | None = field(default=None, repr=False)
    _real_gamma_ok: bool | None = field(default=None, repr=False)
    _dev_own: jax.Array | None = field(default=None, repr=False)
    _dev_own_steps: int = field(default=0, repr=False)
    _dev_compact_index: dict[int, jax.Array] = field(default_factory=dict, repr=False)
    _dev_k_crys: dict[int, jax.Array] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        from common.fft_helpers import SphereBoxPlan
        if self.plan is None:
            self.plan = SphereBoxPlan.from_box_index(self.index, self.grid) or SphereBoxPlan.full(
                self.grid)
        if self._compact_index is None:
            self._compact_index = self.plan.compact_box_index_np(self.index)

    def release_device_cache(self) -> None:
        """Delete cached device copies of ``own``, ``_compact_index``, and ``k_crys``."""
        from common.host_spill import safe_delete
        safe_delete(
            self._dev_own,
            *self._dev_compact_index.values(),
            *self._dev_k_crys.values(),
        )
        self._dev_own = None
        self._dev_own_steps = 0
        self._dev_compact_index.clear()
        self._dev_k_crys.clear()

    def _ensure_device_cache(self) -> None:
        """Pre-upload unique ``_compact_index`` / ``k_crys`` and (when <= 128 MiB) stacked ``own``."""
        n_steps = len(self.own)
        if n_steps == 0:
            return
        unique_ks = {int(k) for k, _ in self.own}
        for k in sorted(unique_ks):
            arr = self._dev_compact_index.get(k)
            if arr is None or arr.is_deleted():
                self._dev_compact_index[k] = jnp.asarray(self._compact_index[k])
            k_arr = self._dev_k_crys.get(k)
            if k_arr is None or k_arr.is_deleted():
                self._dev_k_crys[k] = jnp.asarray(self.k_crys[k])
        if (self._dev_own is not None
                and (self._dev_own.is_deleted() or self._dev_own_steps != n_steps)):
            self._dev_own = None
            self._dev_own_steps = 0
        if self._dev_own is None:
            total_bytes = sum(int(np.asarray(c).nbytes) for _, c in self.own)
            if total_bytes <= _OWN_DEV_CACHE_BYTES:
                if n_steps == 1:
                    self._dev_own = jnp.asarray(self.own[0][1])[None]
                else:
                    self._dev_own = jnp.asarray(
                        np.stack([np.asarray(c) for _, c in self.own], axis=0))
                self._dev_own_steps = n_steps

    def _can_pair_real_gamma(self, ham: btm.Hamiltonian | None = None) -> bool:
        """Cross-rank agreed check for 2-for-1 real-orbital pairing at Gamma (``k = 0, ns = 1``)."""
        if self._real_gamma_ok is None:
            local_ok = False
            if (self.width >= 2
                    and self.k_crys.shape[0] == 1
                    and float(np.max(np.abs(self.k_crys))) < 1.0e-12
                    and len(self.own) > 0
                    and int(self.own[0][1].shape[1]) == 1):
                from common.gvec_fft_box import gvec_inversion_partner, has_nyquist_cells
                grid_t = tuple(int(x) for x in self.grid)
                n_r = grid_t[0] * grid_t[1] * grid_t[2]
                idx0 = np.asarray(self.index[0], dtype=np.int32)
                live_g = (idx0 >= 0) & (idx0 < n_r)
                g_live = idx0[live_g]
                if g_live.size > 0 and not has_nyquist_cells(g_live, grid_t):
                    inv_pos = gvec_inversion_partner(g_live, grid_t, require_complete=False)
                    matched = inv_pos >= 0
                    peak = 0.0
                    max_odd = 0.0
                    for _, coeff in self.own:
                        c_live = np.asarray(coeff)[:, 0, live_g]
                        if c_live.size == 0:
                            continue
                        peak = max(peak, float(np.max(np.abs(c_live))))
                        if bool(matched.any()):
                            diff = c_live[:, matched] - np.conj(c_live[:, inv_pos[matched]])
                            max_odd = max(max_odd, float(np.max(np.abs(diff))))
                        if not bool(matched.all()):
                            max_odd = max(max_odd, float(np.max(np.abs(c_live[:, ~matched]))))
                    local_ok = (peak <= 1.0e-30) or (max_odd <= 1.0e-10 * peak)
            if self.ranks > 1:
                from common.collectives import reduce_scalar_processes
                self._real_gamma_ok = bool(
                    reduce_scalar_processes(1.0 if local_ok else 0.0, op="min") > 0.5)
            else:
                self._real_gamma_ok = bool(local_ok)
        if not self._real_gamma_ok:
            return False
        if ham is not None and ham.projectors is not None:
            cached_real = getattr(ham.projectors, "couplings_is_real", None)
            if cached_real is not None:
                return bool(cached_real)
            coup = ham.projectors.coupling
            if jnp.iscomplexobj(coup):
                return bool(_coupling_is_real_program()(coup))
        return True

    @property
    def ranks(self) -> int:
        return process_world(self.mesh)

    @property
    def rank(self) -> int:
        from common.collectives import process_rank
        return 0 if self.ranks == 1 else int(process_rank())

    def own_slots(self, step: int) -> slice:
        lo = (self.rank * self.steps + step) * self.width
        return slice(lo, lo + self.width)

    def per_slot(self, values):
        """``(..., n_k, n)`` numbers of the orbitals in slot order, 0 in empty slots."""
        values = np.asarray(values)
        return np.where(self.band_of >= 0, values[..., self.k_of, self.band_of], 0.0)

    def from_slots(self, values):
        """The inverse of :meth:`per_slot`: ``(..., n_slots)`` to ``(..., n_k, n)``."""
        out = np.zeros((*np.shape(values)[:-1], *self.energy.shape))
        live = self.band_of >= 0
        out[..., self.k_of[live], self.band_of[live]] = np.asarray(values)[..., live]
        return out

    def _blocks(self):
        self._ensure_device_cache()
        dev_own = self._dev_own
        for step, (k, coeff) in enumerate(self.own):
            k_i = int(k)
            coeff_dev = dev_own[step] if dev_own is not None else jnp.asarray(coeff)
            yield (step, coeff_dev, self._dev_compact_index[k_i], self._dev_k_crys[k_i])

    def density(self, occupations, cell_volume: float, spin_factor: float, *,
                on_device: bool = False, nk_norm: int | None = None):
        """``rho(r)`` in e/bohr^3 on the FFT grid, on every rank."""
        weights = self.per_slot(occupations)
        density_fn = _density_program(self.plan)
        lo0 = self.rank * self.steps * self.width
        hi0 = lo0 + len(self.own) * self.width
        w_dev = (jnp.asarray(weights[lo0:hi0].reshape(len(self.own), self.width))
                 if self.own else None)
        self._ensure_device_cache()
        acc_dev = next((x.sharding for x in (self._dev_own, w_dev)
                        if isinstance(x, jax.Array) and x.committed), None)
        rho = jnp.zeros(self.grid, dtype=jnp.float64, device=acc_dev)
        for step, coeff, index, _ in self._blocks():
            rho = density_fn(rho, coeff, index, w_dev[step])
        denom_k = len(self.k_crys) if nk_norm is None else int(nk_norm)
        scale = float(spin_factor) / (denom_k * float(cell_volume))
        if on_device:
            if process_world(self.mesh) == 1:
                return rho * scale
            red = _reduced(rho[None], self.mesh)
            return red.addressable_data(0) * scale
        return _summed(rho, self.mesh) * scale

    def tables(self, sets, ham: btm.Hamiltonian, *, n_at_padded: int | None = None,
               return_diag: bool = False, u_on_device: bool = False,
               nk_norm: int | None = None):
        """Tables of the orbital sets ``(set, n_k, n)`` and the values on the own atoms.

        Returns ``theta (set, N_LEFT, N_ORB, n_r)`` and ``spill (set,)`` summed over the
        ranks, divided by ``nk_norm`` (defaults to ``N_k``), and ``u (own atom, 2, slot, ns, n_s)``
        on the host (or on device when ``u_on_device=True`` and within device budget): the
        periodic parts of ``psi`` and ``(H - eps) psi`` for the atoms of this rank's share of
        ``n_at_padded`` rows (None: no projectors).  When ``return_diag=True``, also appends
        ``(diag_abs, diag_sq)`` weighted per-band ``<H - eps>`` diagnostics.
        """
        from runtime.tiles import PJRT_DOUBLE_BUF_BYTES, static_cap_bytes, tile_units
        denom_k = len(self.k_crys) if nk_norm is None else int(nk_norm)
        sets = np.asarray(sets, float) / denom_k
        weights, eps = self.per_slot(sets), self.per_slot(self.energy)
        # Match committed sharding of ham (e.g. v_loc/beta from addressable_data(0) on P > 1)
        # so step 0 accumulators match step 1 outputs and _table_program compiles ONCE.
        acc_dev = next((x.sharding for x in jax.tree.leaves(ham)
                        if isinstance(x, jax.Array) and x.committed), None)
        theta = jnp.zeros((1, len(sets), btm.N_LEFT, btm.N_ORB, int(np.prod(self.grid))),
                          dtype=jnp.float64, device=acc_dev)
        spill = jnp.zeros(len(sets), dtype=jnp.float64, device=acc_dev)
        diag_abs = jnp.zeros(len(sets), dtype=jnp.float64, device=acc_dev)
        diag_sq = jnp.zeros(len(sets), dtype=jnp.float64, device=acc_dev)
        u = None
        u_view = None
        parts_dev = None
        at = None if n_at_padded is None else ham.projectors.index
        ranks = self.ranks
        slots = ranks * self.width
        pair_real = self._can_pair_real_gamma(ham)
        table_fn = _table_program(self.plan, at is not None, pair_real=pair_real)

        keep_u_dev = False
        if at is not None and u_on_device:
            own_atoms = int(n_at_padded) // ranks
            ns_u = int(self.own[0][1].shape[1]) if self.own else 1
            n_s_u = int(at.shape[1])
            elem_b = 8 if pair_real else 16
            total_u_bytes = own_atoms * 2 * (self.steps * slots) * ns_u * n_s_u * elem_b
            dev_u_cap = min(int(static_cap_bytes(0.08, default=512 << 20)), 1 << 30)
            keep_u_dev = (total_u_bytes <= dev_u_cap)
            if keep_u_dev:
                parts_dev = []

        lo0 = self.rank * self.steps * self.width
        hi0 = lo0 + len(self.own) * self.width
        eps_dev = (jnp.asarray(eps[lo0:hi0].reshape(len(self.own), self.width))
                   if self.own else None)
        w_dev = (jnp.asarray(weights[:, lo0:hi0].reshape(len(sets), len(self.own), self.width))
                 if self.own else None)

        for step, coeff, index, k in self._blocks():
            theta, spill, diag_abs, diag_sq, values = table_fn(
                theta, spill, diag_abs, diag_sq, coeff, index, k, eps_dev[step],
                w_dev[:, step], ham, at)
            if at is not None:
                pad = int(n_at_padded) - int(values.shape[0])
                if pad > 0:
                    values = jnp.pad(values, ((0, pad), (0, 0), (0, 0), (0, 0), (0, 0)))
                if ranks == 1:
                    part_dev = values
                else:
                    own_atoms = int(n_at_padded) // ranks
                    elem_f = 8.0 if pair_real else 16.0
                    bytes_per_own_atom = (
                        elem_f * ranks * 2 * int(values.shape[2]) * int(values.shape[3])
                        * int(values.shape[4]))
                    a_chunk = tile_units(bytes_per_own_atom, own_atoms,
                                         cap_bytes=PJRT_DOUBLE_BUF_BYTES, balanced=True)
                    if a_chunk >= own_atoms:
                        a2a = _to_atom_owners(self.mesh)(_global(values, 2, self.mesh))
                        part_dev = a2a.addressable_shards[0].data
                    else:
                        v_by_rank = values.reshape(ranks, own_atoms, *values.shape[1:])
                        chunks = []
                        for a0 in range(0, own_atoms, a_chunk):
                            a1 = min(a0 + a_chunk, own_atoms)
                            sub = v_by_rank[:, a0:a1].reshape(
                                ranks * (a1 - a0), *values.shape[1:])
                            a2a = _to_atom_owners(self.mesh)(_global(sub, 2, self.mesh))
                            chunks.append(a2a.addressable_shards[0].data if keep_u_dev else _tile(a2a))
                        part_dev = (jnp.concatenate(chunks, axis=0)
                                    if keep_u_dev else np.concatenate(chunks, axis=0))
                if keep_u_dev:
                    parts_dev.append(part_dev)
                else:
                    part = np.asarray(part_dev)
                    if self.steps == 1:
                        u = part
                    else:
                        if u is None:
                            u = np.empty((*part.shape[:2], self.steps * slots, *part.shape[3:]),
                                         part.dtype)
                            u_view = u.reshape(
                                *part.shape[:2], ranks, self.steps, self.width, *part.shape[3:])
                        part_view = part.reshape(
                            *part.shape[:2], ranks, self.width, *part.shape[3:])
                        _scatter_u_step_host(u_view, part_view, step)

        if keep_u_dev and parts_dev:
            if len(parts_dev) == 1:
                u = parts_dev[0]
            else:
                p0 = parts_dev[0]
                reshaped = [p.reshape(*p.shape[:2], ranks, self.width, *p.shape[3:])
                            for p in parts_dev]
                u = jnp.stack(reshaped, axis=3).reshape(
                    *p0.shape[:2], self.steps * slots, *p0.shape[3:])

        theta_out = _reduced(theta, self.mesh)
        if return_diag:
            # Stack [spill, diag_abs, diag_sq] into 1 scalar collective instead of 3.
            scalars = _summed(jnp.stack([spill, diag_abs, diag_sq], axis=0), self.mesh)
            return theta_out, scalars[0], u, scalars[1], scalars[2]
        spill_out = _summed(spill, self.mesh)
        return theta_out, spill_out, u

    def values(self, pull, ham: btm.Hamiltonian) -> np.ndarray:
        """:func:`band_tail_moments.table_values` of every orbital: ``(e, n_k, n)``."""
        from common.collectives import gather_indexed_blocks
        pull_dev = jnp.asarray(pull)
        eps, out_dev, places = self.per_slot(self.energy), [], []
        pair_real = self._can_pair_real_gamma(ham)
        value_fn = _value_program(self.plan, pair_real=pair_real)
        lo0 = self.rank * self.steps * self.width
        hi0 = lo0 + len(self.own) * self.width
        eps_dev = (jnp.asarray(eps[lo0:hi0].reshape(len(self.own), self.width))
                   if self.own else None)
        for step, coeff, index, k in self._blocks():
            out_dev.append(value_fn(pull_dev, coeff, index, k, eps_dev[step], ham))
            places.append(self.rank * self.steps + step)
        # Single host sync after all steps complete on device.
        local_np = np.asarray(jnp.stack(out_dev, axis=0))
        if self.ranks == 1:
            got = local_np
        else:
            n_blocks = self.steps * self.ranks
            got = gather_indexed_blocks(local_np, np.asarray(places), n_blocks)
        return self.from_slots(np.moveaxis(got, 0, 1).reshape(got.shape[1], -1))


@lru_cache(maxsize=4)
def _sum_program(mesh):
    from lxkit import ordered_psum
    # Output shape (1, ...) matches input shard shape (1, ...) so donate_argnums=0 fires in-place.
    return jax.jit(shard_map(lambda a: ordered_psum(a[0], ("x", "y"))[None], mesh=mesh,
                             in_specs=_RANKS, out_specs=P(), check_vma=False), donate_argnums=0)


def _reduced(a, mesh):
    """Per-rank arrays ``(1, ...)`` summed over the ranks, on every device; ``a`` is consumed."""
    if int(mesh.size) == 1:
        return a[0]
    if process_world(mesh) == 1:
        from common.collectives import device_put_process_local
        return device_put_process_local(np.asarray(a[0]), NamedSharding(mesh, P()))
    out = _sum_program(mesh)(_global(a, 0, mesh))
    res = out[0]
    if res is not out and not out.is_deleted():
        out.delete()
    return res


def _summed(a, mesh) -> np.ndarray:
    return np.asarray(a) if process_world(mesh) == 1 else _tile(_reduced(a[None], mesh))


@lru_cache(maxsize=8)
def _gather_k_strip_bands_program(mesh, n_bands: int):
    """Gather logical bands ``[:n_bands]`` for a k-strip from ``band_sphere_spec()``."""
    from common.wfn_layout import band_sphere_spec
    axes = tuple(mesh.axis_names)

    def _gather(psi_g, src_idx):
        sl = jnp.swapaxes(jnp.take(psi_g, src_idx, axis=0), 0, 1)  # (nb_loc, k_c, ns, ngkmax)
        gathered = jax.lax.all_gather(sl, axes, axis=0, tiled=True)
        return jnp.swapaxes(gathered[:int(n_bands)], 0, 1)

    return jax.jit(shard_map(
        _gather,
        mesh=mesh,
        in_specs=(band_sphere_spec(), P()),
        out_specs=P(),
        check_vma=False,
    ))


def _unpack_band_sharded_psi_to_own(
    psi_G: jax.Array,
    n_k: int,
    n: int,
    mine: list[tuple[int, int]],
    width: int,
    shape: tuple[int, int, int],
    mesh,
    ranks: int,
    *,
    k_rows: np.ndarray | None = None,
) -> dict[tuple[int, int], np.ndarray]:
    """Redistribute band-sharded ``psi_G (nk_ret, nb_pad, ns, ngkmax)`` into ``mine`` blocks.

    Runs in ``<= PJRT_DOUBLE_BUF_BYTES`` lockstep ``k``-strips via a cached ``shard_map``
    band ``all_gather`` on ``ranks > 1`` (zero shard-buffer slicing and zero host/device monolith).
    """
    from common.collectives import device_put_process_local
    from common.host_spill import safe_delete
    from runtime.tiles import PJRT_DOUBLE_BUF_BYTES, tile_units

    found: dict[tuple[int, int], np.ndarray] = {}
    if n_k == 0 or n == 0:
        return found
    mine_by_k: dict[int, list[int]] = {}
    for k_i, lo in mine:
        if k_i >= 0:
            mine_by_k.setdefault(int(k_i), []).append(int(lo))
    src_k = (np.arange(n_k, dtype=np.int32)
             if k_rows is None else np.asarray(k_rows, dtype=np.int32))
    ns, ngkmax = int(shape[1]), int(shape[2])
    bytes_per_k = 16.0 * max(1, n) * max(1, ns) * max(1, ngkmax)
    k_chunk = max(1, tile_units(bytes_per_k, n_k, cap_bytes=PJRT_DOUBLE_BUF_BYTES, balanced=True))
    rep = NamedSharding(mesh, P()) if (ranks > 1 and mesh is not None) else None
    gather_fn = _gather_k_strip_bands_program(mesh, n) if (ranks > 1 and mesh is not None) else None

    for k0 in range(0, n_k, k_chunk):
        k1 = min(k0 + k_chunk, n_k)
        src_sl = np.ascontiguousarray(src_k[k0:k1], dtype=np.int32)
        if ranks == 1:
            psi_sub_np = np.asarray(psi_G[jnp.asarray(src_sl), :n], dtype=np.complex128)
        else:
            src_dev = device_put_process_local(src_sl, rep)
            gathered_dev = gather_fn(psi_G, src_dev)
            try:
                psi_sub_np = np.asarray(gathered_dev.addressable_data(0), dtype=np.complex128)
            finally:
                safe_delete(gathered_dev, src_dev)
        for k_rel, k_glob in enumerate(range(k0, k1)):
            los = mine_by_k.get(k_glob)
            if not los:
                continue
            for lo in los:
                c = np.ascontiguousarray(psi_sub_np[k_rel, lo:min(n, lo + width)],
                                         dtype=np.complex128)
                if c.shape[0] < width:
                    c = np.concatenate(
                        [c, np.zeros((width - c.shape[0], *shape[1:]), np.complex128)])
                found[k_glob, lo] = c
    return found


def _try_load_from_retained_or_collective(
    wfn,
    n_k: int,
    n: int,
    mine: list[tuple[int, int]],
    width: int,
    shape: tuple[int, int, int],
    mesh,
    ranks: int,
    k_spec,
    k_vecs: np.ndarray,
    index: np.ndarray,
    cap: float,
) -> dict[tuple[int, int], np.ndarray] | None:
    """Zero-disk-read reuse of Stage 1 retained ``psi_G``, or collective ``wfn.load`` on P > 1."""
    from common.host_spill import safe_delete
    from common.wfn_layout import band_sphere_spec
    from .hartree import peek_retained_occupied_psi_G

    # Path 1: non-destructive reuse of Stage 1's host-retained occupied psi_G (zero disk reads).
    # Metadata filters reject shape/k_spec/sharding mismatches BEFORE any H2D restore.
    want_spec = band_sphere_spec() if ranks > 1 else None
    retained = peek_retained_occupied_psi_G(
        wfn_path=wfn,
        min_nb=n,
        k_spec=k_spec,
        n_k=n_k,
        mesh=(mesh if ranks > 1 else None),
        nspinor=int(shape[1]),
        ngkmax=int(shape[2]),
        expected_spec=want_spec,
    )
    if retained is not None:
        psi_ret, nb_ret, k_dom_ret = retained
        try:
            sh = getattr(psi_ret, "sharding", None)
            mesh_ok = (ranks == 1) or (
                getattr(sh, "mesh", None) == mesh and getattr(sh, "spec", None) == want_spec
            )
            shape_ok = (
                int(nb_ret) >= n
                and int(psi_ret.shape[2]) == int(shape[1])
                and int(psi_ret.shape[3]) == int(shape[2])
            )
            k_match = False
            k_rows = None
            if mesh_ok and shape_ok:
                if k_spec == k_dom_ret and int(psi_ret.shape[0]) == n_k:
                    k_match = True
                elif k_dom_ret == "ibz" and getattr(k_spec, "rows", None) is not None:
                    cand = np.asarray(k_spec.rows, dtype=np.int32)
                    if int(cand.size) == n_k and (
                        int(cand.size) == 0 or int(cand.max()) < int(psi_ret.shape[0])
                    ):
                        k_rows = cand
                        k_match = True
                elif (k_dom_ret == "ibz" and k_spec == "full_bz"
                      and n_k == 1 and int(psi_ret.shape[0]) == 1):
                    if (np.allclose(k_vecs, np.asarray(wfn.kvecs(k="ibz"), float), atol=1.0e-12)
                            and np.array_equal(index, np.asarray(wfn.box_index(k="ibz"), np.int32))):
                        k_match = True
            if k_match:
                return _unpack_band_sharded_psi_to_own(
                    psi_ret, n_k, n, mine, width, shape, mesh, ranks, k_rows=k_rows)
        finally:
            safe_delete(psi_ret)

    # Path 2: collective band-sharded WFN load on multi-process meshes when it fits HBM cap.
    if (ranks > 1 and n >= ranks
            and callable(getattr(wfn, "load", None))
            and getattr(wfn, "_mesh", None) == mesh):
        nb_pad = -(-n // ranks) * ranks
        per_rank_bytes = float(n_k) * nb_pad * int(shape[1]) * int(shape[2]) * 16.0 / ranks
        if per_rank_bytes <= cap:
            psi_loaded = wfn.load(bands=(0, n), k=k_spec, sharding=band_sphere_spec())
            try:
                return _unpack_band_sharded_psi_to_own(
                    psi_loaded, n_k, n, mine, width, shape, mesh, ranks, k_rows=None)
            finally:
                safe_delete(psi_loaded)
    return None


def load_orbital_blocks(wfn, energy, *, mesh, grid, per_orbital_bytes: float,
                        cap_bytes: float | None = None,
                        k_spec="full_bz", k_crys=None) -> OrbitalBlocks:
    """Read this rank's contiguous blocks of the lowest ``energy.shape[1]`` bands.

    ``per_orbital_bytes`` is what one orbital costs in the widest sweep; it sets the width
    of the blocks, alike on every rank.  ``cap_bytes`` overrides the memory budget ceiling
    (defaults to ``static_cap_bytes(0.08, default=TILE_BYTES)``).  ``k_spec`` selects the
    k-point domain (``"full_bz"``, ``"ibz"``, or ``wfn_loader.IBZRows``).  Reuses Stage 1's
    retained ``psi_G`` with zero disk reads whenever available and compatible.
    """
    from common.collectives import process_rank
    from runtime.tiles import TILE_BYTES, static_cap_bytes, tile_units
    n_k, n = energy.shape
    ranks = process_world(mesh)
    cap = float(static_cap_bytes(0.08, default=int(TILE_BYTES))
                if cap_bytes is None else cap_bytes)
    # Cap width by ceil(n_k * n / ranks) so Gamma-only supercells utilize all GPUs.
    width = min(_WIDTH, tile_units(per_orbital_bytes, n, cap_bytes=cap),
                max(1, -(-(n_k * n) // ranks)))
    blocks = [(k, lo) for k in range(n_k) for lo in range(0, n, width)]
    steps = -(-len(blocks) // ranks)
    blocks += [(-1, 0)] * (steps * ranks - len(blocks))
    k_of = np.repeat([k for k, _ in blocks], width)
    band_of = np.concatenate([lo + np.arange(width) for _, lo in blocks])
    band_of = np.where((k_of >= 0) & (band_of < n), band_of, -1)
    index = np.asarray(wfn.box_index(k=k_spec), np.int32)
    k_vecs = np.asarray(wfn.kvecs(k=k_spec) if k_crys is None else k_crys, float)
    out = OrbitalBlocks(mesh, tuple(int(x) for x in grid),
                        k_vecs, np.asarray(energy, float),
                        index, width, steps, np.maximum(k_of, 0), band_of)
    rank = 0 if ranks == 1 else int(process_rank())
    mine = blocks[rank * steps:(rank + 1) * steps]
    shape = (width, int(wfn.nspinor), index.shape[1])
    found = _try_load_from_retained_or_collective(
        wfn, n_k, n, mine, width, shape, mesh, ranks, k_spec, k_vecs, index, cap)
    if found is None:
        found = {}
        k_spec_rows = getattr(k_spec, "rows", None)
        use_ibz_rows = (k_spec == "ibz") or (k_spec_rows is not None)
        if use_ibz_rows:
            from wfn_loader import IBZRows
        # One read per band range on a contiguous k-slice: avoids P-way Lustre amplification.
        for lo in sorted({lo for k, lo in mine if k >= 0}):
            ks = [k for k, first in mine if first == lo and k >= 0]
            if k_spec_rows is not None:
                k_arg = IBZRows(tuple(int(k_spec_rows[k]) for k in ks))
            elif k_spec == "ibz":
                k_arg = IBZRows(tuple(int(k) for k in ks))
            else:
                k_arg = ks
            got = np.asarray(wfn.load_process_local(bands=(lo, min(n, lo + width)), k=k_arg,
                                                    as_numpy=True), dtype=np.complex128)
            for k, c in zip(ks, got):
                found[k, lo] = np.concatenate(
                    [c, np.zeros((width - c.shape[0], *shape[1:]), np.complex128)])
    empty = np.zeros(shape, np.complex128)
    out.own = [(max(k, 0), found.get((k, lo), empty)) for k, lo in mine]
    return out
