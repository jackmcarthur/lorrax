"""Accumulate time-domain Sigma matrices into the on-shell dynamic Sigma.

For each quadrature node, the spatial kernel produces one ``sigma(tau)``
matrix. :meth:`DeviceOmegaAccumulator.run_window` runs a whole window's nodes
as one executable and folds each ``sigma(tau)`` into what the QSGW ansatz
``½[Σ_mn(E_m) + Σ_mn(E_n)]`` and the eqp writers read
(``gw.ppm_sigma.OnShellRequest``),

    pair[0, k, m, n] = Σ_mn(k, ω_km)        pair[1, k, m, n] = Σ_mn(k, ω_kn)
    slot[j, k, n]    = Σ_nn(k, ω^(j)_kn)    slot[-1, k, n]   = dΣ_nn/dω (k, ω_kn)

with ``ω_kn`` the per-state evaluation energies.  The coefficient of a node
is the scalar ``prefactor·α·exp(-i(E_ref − s·|ω|)t)`` evaluated per state on
the device, so the fold reads each ``σ(τ)`` once and writes a depth-2 matrix;
the derivative slot is the exact ω-derivative of the same quadrature,
``i·s·s_ext·t`` times it.  It serves MPA, one-pole GN/HL-PPM and tangential
data and never stores a history of time-domain matrices.

Some one-sided control quadratures first sum their time-node contributions
into a temporary ``Z`` and then add ``(Z - Z†) / (2i)`` to the result. All
matrices retain the result's distribution over the two band axes.

``sigma_omega_grid_debug`` (opt-in) keeps the GRID evaluation beside it:
``Σ_mn(k, ω)`` at every output frequency, ``(n_omega, k, nb, nb)``, through
the same window runner with a ``(capacity, n_omega)`` coefficient
(:func:`_omega_coefficient`, :meth:`DeviceOmegaAccumulator.grid`).
"""

from __future__ import annotations

import contextlib
import logging
import weakref
from collections import OrderedDict
from collections.abc import MutableMapping
from functools import lru_cache, partial

log = logging.getLogger(__name__)


import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from lxkit import ordered_psum_scatter
import numpy as np

from common.collectives import (
    device_put_process_local,
    device_put_process_local_cached,
)

def _omega_coefficient(xp, omega, t, alpha, sign, prefactor, e_ref=0.0):
    """Return the scalar multiplying ``sigma(t)`` at each output frequency."""
    return ((prefactor * alpha)
            * xp.exp(-1j * (e_ref - sign * omega) * t))


def _omega_fold(acc, sigma, coeff, omega_axis):
    """Add one time-domain Sigma matrix to every represented frequency."""
    coeff_shape = ((1,) * omega_axis + (coeff.shape[0],)
                   + (1,) * (acc.ndim - omega_axis - 1))
    return acc + coeff.reshape(coeff_shape) * jnp.expand_dims(
        sigma, axis=omega_axis)



class WindowTable:
    """Every planned window's coefficient inputs, placed once per Σ call.

    ``fields`` are replicated device arrays with one leading row per window:
    ``t``/``alpha`` padded to the node capacity, ``n`` the active node count,
    ``own`` ``(n_table, n_parent, nb_carrier)`` the states whose energy the
    window's frequencies hold, ``scal`` (prefactor, e_ref_sum, omega_sign,
    s_ext) and caller ``extras`` (``x_<name>``).  A grid table
    (``sigma_omega_grid_debug``) carries ``omega``/``columns``, the window's
    frequencies on the full output axis, and ``scalars`` (omega_sign,
    prefactor, e_ref_sum) in place of ``own``/``scal``.
    :meth:`DeviceOmegaAccumulator.window_pick` reads one row on device behind
    a device-carried window counter, so a window transfers nothing from the
    host.  ``nodes`` are the host node counts (progress).
    """

    def __init__(self, fields, nodes):
        self.fields = fields
        self.nodes = tuple(int(n) for n in nodes)

    @property
    def nbytes(self) -> int:
        """Bytes of the table on each device (every field is replicated)."""
        return sum(int(v.nbytes) for v in self.fields.values())


@lru_cache(maxsize=64)
def _window_pick_program(replicated, grid=False):
    """``(table, w) -> (t_pad, pack, n_active, extras, w + 1)`` for row ``w``, on device.

    ``pack`` is the row's ``alpha``, ``own`` and ``scal``: the node
    coefficients are made per state inside the window
    (:func:`_on_shell_node_coefficients`).

    ``grid`` (a grid table): ``pack`` is the coefficient instead,
    :func:`_omega_coefficient` on the row's padded nodes and full-axis
    frequencies, zero outside the active nodes and columns: the host table
    of :meth:`DeviceOmegaAccumulator.integrate_window`, evaluated by the
    device's complex ``exp`` (rounding-level differences from the host's
    libm, owner-accepted 2026-10-16).
    """
    if grid:
        def pick(fields, w):
            row = {k: jax.lax.dynamic_index_in_dim(v, w, 0, keepdims=False)
                   for k, v in fields.items()}
            t, alpha, n = row["t"], row["alpha"], row["n"]
            sign, prefactor, e_ref = (row["scalars"][i] for i in range(3))
            valid = row["columns"][None, :] & (jnp.arange(t.shape[0])[:, None] < n)
            coeff = _omega_coefficient(jnp, row["omega"][None, :], t[:, None],
                                       alpha[:, None], sign, prefactor, e_ref)
            coeff = jnp.where(valid, coeff, jnp.zeros((), coeff.dtype))
            extras = {k[2:]: v for k, v in row.items() if k.startswith("x_")}
            return t, coeff, n, extras, w + jnp.ones((), w.dtype)
        return jax.jit(pick, out_shardings=replicated)

    def pick(fields, w):
        row = {k: jax.lax.dynamic_index_in_dim(v, w, 0, keepdims=False)
               for k, v in fields.items()}
        pack = {k: row[k] for k in ("alpha", "own", "scal")}
        extras = {k[2:]: v for k, v in row.items() if k.startswith("x_")}
        return row["t"], pack, row["n"], extras, w + jnp.ones((), w.dtype)
    return jax.jit(pick, out_shardings=replicated)


@lru_cache(maxsize=64)
def _zeros_program(sharding, shapes):
    """The accumulator's zero totals, made on device (no fill-value transfer)."""
    def _zeros():
        return tuple(jnp.zeros(one, jnp.complex128) for one in shapes)
    return jax.jit(_zeros, out_shardings=(sharding,) * len(shapes))


def _run_priced(program, *args, mesh, label, room_bytes: int | None = None):
    """Admit an eager Sigma program beside its live operands, then run that executable."""
    from dataclasses import replace
    from common.gpu_utils import device_budget_bytes
    from gw.tangential_execution import compiled_for
    from lxkit import memory
    from runtime.aot_memory import compiled_price

    device_budget_bytes()
    executable = compiled_for(program, args)
    face = all(isinstance(s, NamedSharding) and set(jax.tree.leaves(tuple(s.spec)))
               == set(s.mesh.axis_names) for s in jax.tree.leaves(executable.output_shardings))
    price = compiled_price(compiled=executable, ranks=mesh.size, face=face, source=label)
    admit_room = int(room_bytes) if room_bytes is not None else memory.room(bucketed=False)
    memory.admit(label, price, admit_room)
    memory.book(replace(price, increment=True))
    # The next eager phase must see these outputs in its actual resident floor.
    return jax.block_until_ready(executable(*args))


def _allocate_totals(sharding, shapes, *, room_bytes: int | None = None):
    """Admit the exact output program beside current residents before allocating it."""
    return _run_priced(_zeros_program(sharding, shapes), mesh=sharding.mesh,
                       label="Sigma accumulator outputs", room_bytes=room_bytes)


class _WindowCompiledCache(MutableMapping):
    """Weak-keyed + LRU-bounded compiled window executable cache.

    Keys are ``(run, tree_def, leaf_sigs)`` where ``run`` is the ``jax.jit``
    runner from ``_device_window_runner_cached``.  Holding only a weak key on
    ``run`` guarantees that LRU eviction from ``_device_window_runner_cached``
    never pins orphaned XLA executables in memory, while per-runner and
    fallback LRU caps bound memory even for long-lived runners or non-weakref
    keys in unit tests.
    """

    def __init__(self, *, maxsize_per_runner: int = 16, maxsize_fallback: int = 64):
        self._maxsize_per_runner = max(1, int(maxsize_per_runner))
        self._maxsize_fallback = max(1, int(maxsize_fallback))
        self._by_runner: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._fallback: OrderedDict = OrderedDict()

    @staticmethod
    def _split_key(key):
        if isinstance(key, tuple) and len(key) >= 1:
            return key[0], key[1:]
        return None, key

    def _bucket_for(self, run, *, create: bool = False):
        if run is None:
            return None
        try:
            bucket = self._by_runner.get(run)
        except TypeError:
            return None
        if bucket is None and create:
            bucket = OrderedDict()
            try:
                self._by_runner[run] = bucket
            except TypeError:
                return None
        return bucket

    def __getitem__(self, key):
        run, rest = self._split_key(key)
        bucket = self._bucket_for(run, create=False)
        if bucket is not None:
            val = bucket[rest]
            bucket.move_to_end(rest)
            return val
        val = self._fallback[key]
        self._fallback.move_to_end(key)
        return val

    def __setitem__(self, key, value):
        run, rest = self._split_key(key)
        bucket = self._bucket_for(run, create=True)
        if bucket is not None:
            bucket[rest] = value
            bucket.move_to_end(rest)
            while len(bucket) > self._maxsize_per_runner:
                bucket.popitem(last=False)
            return
        self._fallback[key] = value
        self._fallback.move_to_end(key)
        while len(self._fallback) > self._maxsize_fallback:
            self._fallback.popitem(last=False)

    def __delitem__(self, key):
        run, rest = self._split_key(key)
        bucket = self._bucket_for(run, create=False)
        if bucket is not None and rest in bucket:
            del bucket[rest]
            if not bucket:
                try:
                    del self._by_runner[run]
                except KeyError:
                    pass
            return
        del self._fallback[key]

    def __iter__(self):
        for run, bucket in list(self._by_runner.items()):
            for rest in list(bucket.keys()):
                yield (run, *rest)
        for k in list(self._fallback.keys()):
            yield k

    def __len__(self) -> int:
        return sum(len(b) for b in list(self._by_runner.values())) + len(self._fallback)

    def clear(self) -> None:
        self._by_runner.clear()
        self._fallback.clear()


_WINDOW_COMPILED = _WindowCompiledCache(maxsize_per_runner=16, maxsize_fallback=64)

# The overlapped window (lane LHS 2026-10-01, sandbox runs/DEV/730_lhs_20261001): two τ nodes
# per loop trip, compiled with XLA's latency-hiding scheduler, so the second node's W(τ)
# synthesis and its batch-to-face all_to_all run beside the first node's k-convolutions.
# Ni 20^3 SC map 0 at P64 (band extrapolation on, 657 nodes): window executables 351.7 ->
# 322.3 s (-8.4 %); the compiled window holds a second node's live set, 9.76 -> 16.95 GB per
# rank (stage peak 21.3 -> 28.5 GB); the first window's cold compile 13 -> 34 s.  Without band
# brackets (harness, 8 nodes): 0.549 -> 0.492 s per node, +2.5 GB per rank.
# The scheduler with one node per trip gains nothing (+0.3 %): a node's work waits on its own W.
# Pairing moves Σ(ω) at round-off (5.8e-16 relative); the scheduler on top of it is bitwise.
# Memory first: the caller pairs only when the compiled paired window fits the device budget
# beside the live stages (gw.mpa.sigma.SynthesisTau.fits); otherwise one node per trip and the
# default schedule, the program before this change.
# R82 (remat cloned a counter-indexed read past the counter's in-place increment, which only
# remat does): every counter read in the window's loops sits behind an optimization barrier,
# and rematerialization is off for every program (runtime.disable_xla_rematerialization).
WINDOW_OVERLAP = {
    "xla_gpu_enable_latency_hiding_scheduler": True,
    "xla_gpu_experimental_parallel_collective_overlap_limit": 2,
}


def _is_sync_only_accelerator(mesh=None) -> bool:
    """True when ``mesh`` (or default device) is an accelerator without async collectives."""
    import lxkit
    if mesh is not None:
        import distrib_la
        leg = lxkit.leg_for_platform(distrib_la.mesh_platform(mesh))
        return bool(leg.accelerator and not leg.supports_async_collectives)
    devs = jax.local_devices()
    if not devs:
        return False
    leg = lxkit.leg_for_vendor(lxkit.device_vendor(devs[0]))
    return bool(leg is not None and leg.accelerator and not leg.supports_async_collectives)


def _supports_overlap(mesh=None) -> bool:
    """True iff ``mesh`` (or default device when ``mesh is None``) supports async collective overlap."""
    import lxkit
    if mesh is not None:
        import distrib_la
        leg = lxkit.leg_for_platform(distrib_la.mesh_platform(mesh))
        if leg.accelerator:
            return bool(leg.supports_async_collectives)
        return bool(distrib_la.cuda_lhs_compiler_options(mesh))
    devs = jax.local_devices()
    if not devs:
        return False
    leg = lxkit.leg_for_vendor(lxkit.device_vendor(devs[0]))
    return bool(leg is not None and leg.supports_async_collectives)


def window_overlap_options(mesh=None) -> dict[str, bool | int] | None:
    """XLA compiler options for overlapped Σ windows on async-collective legs, else ``None``."""
    return dict(WINDOW_OVERLAP) if _supports_overlap(mesh) else None


def _window_pairing_table() -> dict[str, bool]:
    from lxkit import LEGS
    return {k: bool(leg.supports_async_collectives) for k, leg in LEGS.items() if leg.accelerator}


#: Whether the Σ window pairs two τ nodes per trip, derived from ``lxkit.LEGS.supports_async_collectives``.
WINDOW_PAIRING = _window_pairing_table()


def window_pairing(mesh) -> bool:
    """True when ``mesh``'s leg supports async-collective window pairing."""
    import lxkit
    leg = lxkit.leg_for_vendor(lxkit.device_vendor(mesh.devices.flat[0]))
    if leg is None:
        return False
    return bool(WINDOW_PAIRING.get(leg.key, leg.supports_async_collectives))


def _on_shell_node_coefficients(cpack, t):
    """``(n_slot, n_parent, nb)`` coefficients of one node at every state.

    ``cpack``: ``omega`` (n_table, k, nb), ``own`` (same, bool), ``scal``
    ``(prefactor·α, E_ref, s, s_ext)``.  ``|ω| = s_ext·ω`` on the window's
    frequency half.  Rows: the value on each table, then ``d/dω`` on table 0
    (``ω = s_ext·|ω|``, so ``dc/dω = i·s·s_ext·t·c``).
    """
    pa, e_ref, sign, ext = (cpack["scal"][i] for i in range(4))
    c = pa * jnp.exp(-1j * (e_ref - sign * (ext * cpack["omega"])) * t)
    c = jnp.where(cpack["own"], c, jnp.zeros((), c.dtype))
    return jnp.concatenate([c, (1j * sign * ext * t * c[0])[None]], axis=0)


def _on_shell_fold(acc, parts, c):
    """Fold one node's ``(matrices, count diagonals)`` into the on-shell total.

    ``acc``: ``(matrices, diagonals)``; each matrix ``(2, k, nb, nb)``, each
    diagonal ``(n_slot, k, nb, p_y)`` (``ppm_sigma.band_diagonal_slots``).
    ``parts``: the node's ``(k, nb, nb)`` matrices and ``(k, nb, p_y)``
    diagonals, one per kept count.  ``c``: :func:`_on_shell_node_coefficients`.
    """
    matrices, diagonals = acc
    m_parts, d_parts = parts
    rows, cols = c[0][:, :, None], c[0][:, None, :]
    matrices = tuple(a + jnp.stack([rows * s, cols * s])
                     for a, s in zip(matrices, m_parts))
    diagonals = tuple(a + c[:, :, :, None] * d[None]
                      for a, d in zip(diagonals, d_parts))
    return matrices, diagonals


def _transpose_band_matrix(z, sharding):
    """Swap the trailing band axes of ``z`` without GSPMD replication on ``(..., 'x', 'y')``."""
    spec = getattr(sharding, "spec", None)
    mesh = getattr(sharding, "mesh", None)
    if (mesh is not None and spec is not None and len(spec) >= 2
            and tuple(spec[-2:]) == ("x", "y")
            and int(mesh.shape["x"]) == int(mesh.shape["y"])):
        from common.collectives import transpose_xy
        out = transpose_xy(z, mesh)
        sub_spec = P(*spec[len(spec) - z.ndim:]) if len(spec) >= z.ndim else P(*((None,) * (z.ndim - 2)), "x", "y")
        return jax.lax.with_sharding_constraint(out, NamedSharding(mesh, sub_spec))
    out = jnp.swapaxes(z, -1, -2)
    if mesh is not None and spec is not None and len(spec) >= z.ndim:
        return jax.lax.with_sharding_constraint(
            out, NamedSharding(mesh, P(*spec[len(spec) - z.ndim:])))
    return out


def _on_shell_antihermitian_delta(Z, sharding=None):
    """``(Z - Z†)/(2i)`` for on-shell slots.

    ``Z†`` at the frequency carried by the ROW index is ``conj(Z[n, m])`` at
    that same frequency, which the COLUMN slot holds: ``Z_L† = conj(Z_Rᵀ)``
    and ``Z_R† = conj(Z_Lᵀ)``.  A diagonal's dagger is its conjugate (also
    for the derivative slot: ω is real).
    """
    def dag(z):
        return jnp.conj(_transpose_band_matrix(z, sharding))
    z_m, z_d = Z
    matrices = tuple(
        jnp.stack([(z[0] - dag(z[1])) / 2j, (z[1] - dag(z[0])) / 2j])
        for z in z_m)
    diagonals = tuple((z - jnp.conj(z)) / 2j for z in z_d)
    return matrices, diagonals



def _deferred_window_finish_local(z_mats_loc, z_diags_loc, *, px: int, py: int):
    """Rank-local window partials -> band-sharded ``P(None, None, 'x', 'y')`` via ONE collective.

    Packs every kept on-shell matrix ``(2, k, nb, nb)`` and every band-count
    diagonal ``(n_slot, k, nb)`` into a single ``ordered_psum_scatter`` over
    ``('x', 'y')``, matching ``reduce_scatter_to_band_block`` and
    ``band_diagonal_slots`` (exact zeros on off-diagonal ``x != y`` ranks).
    """
    if int(px) != int(py):
        raise ValueError(
            f"_deferred_window_finish_local requires a square mesh (px == py), "
            f"got px={px}, py={py}"
        )
    n_mat = len(z_mats_loc)
    n_cnt = len(z_diags_loc)
    if n_mat == 0 and n_cnt == 0:
        return (), ()
    if n_mat > 0:
        n_parent = int(z_mats_loc[0].shape[1])
        nb = int(z_mats_loc[0].shape[2])
    else:
        n_parent = int(z_diags_loc[0].shape[1])
        nb = int(z_diags_loc[0].shape[2])
    n_slot = int(z_diags_loc[0].shape[0]) if n_cnt > 0 else 0
    nb_x, nb_y = nb // px, nb // py
    n_ranks = px * py

    parts = []
    m_blk = 0
    if n_mat > 0:
        m_stack = jnp.concatenate(z_mats_loc, axis=0)                  # (2*n_mat, k, nb, nb)
        m_grid = m_stack.reshape(2 * n_mat, n_parent, px, nb_x, py, nb_y)
        m_packed = jnp.moveaxis(m_grid, (2, 4), (0, 1)).reshape(n_ranks, -1)
        m_blk = int(m_packed.shape[1])
        parts.append(m_packed)

    if n_cnt > 0:
        d_stack = jnp.concatenate(z_diags_loc, axis=0)                 # (n_cnt*n_slot, k, nb)
        d_by_x = jnp.moveaxis(
            d_stack.reshape(n_cnt * n_slot, n_parent, px, nb_x), 2, 0
        )                                                              # (px, n_cnt*n_slot, k, nb_x)
        d_grid = jnp.zeros((px, py, n_cnt * n_slot, n_parent, nb_x), d_stack.dtype)
        idx = jnp.arange(px)
        d_grid = d_grid.at[idx, idx].set(d_by_x)
        d_packed = d_grid.reshape(n_ranks, -1)
        parts.append(d_packed)

    packed = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)
    reduced = ordered_psum_scatter(packed, ("x", "y"), scatter_dimension=0, tiled=False)

    if n_mat > 0:
        m_out = reduced[:m_blk].reshape(n_mat, 2, n_parent, nb_x, nb_y)
        mats_res = tuple(m_out[i] for i in range(n_mat))
    else:
        mats_res = ()
    if n_cnt > 0:
        d_out = reduced[m_blk:].reshape(n_cnt, n_slot, n_parent, nb_x, 1)
        diags_res = tuple(d_out[j] for j in range(n_cnt))
    else:
        diags_res = ()
    return mats_res, diags_res


_SLAB_LOCAL_ACC_MAX_BYTES = 512 * 1024 * 1024


def _slab_local_acc_cap_bytes(room_bytes=None) -> int:
    """Scale deferred rank-local slab accumulator cap to ``[512 MiB, 4 GiB]`` via ``room_cap_bytes``."""
    from lxkit import memory
    floor_b = int(_SLAB_LOCAL_ACC_MAX_BYTES)
    return memory.room_cap_bytes(0.10, floor=floor_b, ceil=max(floor_b, 4 << 30), room_bytes=room_bytes)


@lru_cache(maxsize=16)
def _slab_local_zeros_program(mesh, mat_shapes_dtypes, diag_shapes_dtypes):
    """Allocate one zeroed rank-local deferred accumulator (zero collectives)."""
    mat_loc_sh = NamedSharding(mesh, P(None, ("x", "y"), None, None))
    diag_loc_sh = NamedSharding(mesh, P(None, ("x", "y"), None))

    @jax.jit
    def _zeros():
        mats = tuple(
            jax.lax.with_sharding_constraint(jnp.zeros(sh, dt), mat_loc_sh)
            for sh, dt in mat_shapes_dtypes
        )
        diags = tuple(
            jax.lax.with_sharding_constraint(jnp.zeros(sh, dt), diag_loc_sh)
            for sh, dt in diag_shapes_dtypes
        )
        return mats, diags

    return _zeros


@lru_cache(maxsize=16)
def _slab_local_finish_program(sharding, n_mat: int, n_cnt: int):
    """Reduce one accumulated rank-local partial into band-sharded ``total`` via ONE collective."""
    mesh = sharding.mesh
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    mat_loc_spec = P(None, ("x", "y"), None, None)
    diag_loc_spec = P(None, ("x", "y"), None)
    loc_specs = ((mat_loc_spec,) * int(n_mat), (diag_loc_spec,) * int(n_cnt))
    out_specs = ((P(None, None, "x", "y"),) * int(n_mat), (P(None, None, "x", "y"),) * int(n_cnt))
    finish_window = jax.shard_map(
        lambda zm, zd: _deferred_window_finish_local(zm, zd, px=px, py=py),
        mesh=mesh, in_specs=loc_specs, out_specs=out_specs, check_vma=False,
    )

    def pinned(tree):
        return jax.tree.map(lambda a: jax.lax.with_sharding_constraint(a, sharding), tree)

    @partial(jax.jit, donate_argnums=(0,))
    def _finish(total, z_mats_loc, z_diags_loc, antihermitian):
        anti = jnp.asarray(antihermitian, dtype=jnp.bool_)
        Z = finish_window(z_mats_loc, z_diags_loc)
        delta = jax.lax.cond(
            anti,
            lambda z: pinned(_on_shell_antihermitian_delta(z, sharding)),
            lambda z: pinned(z),
            Z,
        )
        return pinned(jax.tree.map(lambda a, d: a + d, total, delta))

    return _finish


def _device_window_runner(tau_kernel, sharding, antihermitian, reduce, overlap=False,
                          omega_axis=None, deferred_reduce=None, lhs=None,
                          defer_slab_finish: bool = False):
    """Cached window runner shared across ``antihermitian=False/True`` (traced 7th arg)."""
    del antihermitian
    mesh_xy = getattr(sharding, "mesh", None)
    if overlap and _is_sync_only_accelerator(mesh_xy):
        overlap = False
    use_lhs = bool(getattr(tau_kernel, "_uses_face_summa", False)) if lhs is None else bool(lhs)
    eff_lhs = False if overlap else use_lhs
    return _device_window_runner_cached(
        tau_kernel, sharding, reduce, overlap=bool(overlap),
        omega_axis=omega_axis, deferred_reduce=deferred_reduce, lhs=eff_lhs,
        defer_slab_finish=bool(defer_slab_finish))


@lru_cache(maxsize=16)
def _device_window_runner_cached(tau_kernel, sharding, reduce, overlap=False,
                                 omega_axis=None, deferred_reduce=None, lhs=False,
                                 defer_slab_finish: bool = False):
    """ONE executable for a whole quadrature window: loop the time nodes on device.

    ``pack`` is the window's on-shell coefficient pack (``alpha`` padded to
    the plan's node capacity, the ``own`` mask, ``scal`` and the resident
    ``omega`` tables), so every window of a plan shares one signature and one
    compile.  The node loop runs ``n_active`` iterations; nothing returns to
    the host between nodes.  ``antihermitian`` is a traced bool scalar so
    both ``project_code == 0`` and ``project_code == 1`` windows share ONE
    compiled executable, applying ``(Z - Z†)/(2i)`` via ``lax.cond`` after
    the node loop (:func:`_on_shell_antihermitian_delta`).

    ``reduce`` maps each ``sigma(t)`` to ``(matrices, diagonals)``, two tuples
    of arrays, before the fold; ``total`` has that structure
    (:func:`_on_shell_fold`).  When ``deferred_reduce`` is supplied on an
    on-shell sweep, each τ node returns its rank-local partial before
    ``reduce_scatter_to_band_block``; the window accumulates locally across
    all τ nodes with zero collectives and finishes once at the end of the
    window via a single ``ordered_psum_scatter``.

    ``overlap`` (:data:`WINDOW_OVERLAP`): the loop runs two nodes per trip,
    folded in node order, and an odd last node after it; the program is
    compiled with the latency-hiding scheduler.

    ``omega_axis`` (the grid, ``sigma_omega_grid_debug``): ``coeff`` is
    ``(capacity, n_omega)`` over the COMPLETE output frequency axis, exactly
    zero outside the window's frequencies, and each ``sigma(t)`` (or, with
    ``reduce``, each member of its reduction) is folded into every frequency
    on that axis (:func:`_omega_fold`).  ``reduce`` None: ``total`` is the
    cube itself.
    """
    grid = omega_axis is not None
    deferred = (deferred_reduce is not None) and (not grid)
    amortized_slab = bool(defer_slab_finish) and deferred
    mesh_xy = getattr(sharding, "mesh", None)
    if overlap and _is_sync_only_accelerator(mesh_xy):
        overlap = False

    def pinned(tree):
        return jax.tree.map(
            lambda a: jax.lax.with_sharding_constraint(a, sharding), tree)

    def run(total, tau_arguments, t_nodes, coeff, n_active, active_count,
            antihermitian=False):
        anti = jnp.asarray(antihermitian, dtype=jnp.bool_)

        def node(i):
            # The node's time and weight are read from the counter once,
            # behind a barrier: remat may otherwise clone a counter-indexed
            # slice after the counter's in-place increment (the R82 hazard).
            if grid:
                return jax.lax.optimization_barrier((t_nodes[i], coeff[i]))
            t, a = jax.lax.optimization_barrier((t_nodes[i], coeff["alpha"][i]))
            pack = dict(coeff, scal=coeff["scal"].at[0].multiply(a))
            return t, _on_shell_node_coefficients(pack, t)

        if deferred:
            mesh = sharding.mesh
            px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
            if px != py:
                raise ValueError(
                    f"_device_window_runner deferred_reduce requires a square mesh (px == py), "
                    f"got px={px}, py={py}"
                )
            n_ranks = px * py
            t_mats, t_diags = total
            n_mat, n_cnt = len(t_mats), len(t_diags)
            if n_mat > 0:
                n_parent = (int(t_mats[0].shape[1]) // n_ranks if amortized_slab
                            else int(t_mats[0].shape[1]))
                nb = int(t_mats[0].shape[2])
            elif n_cnt > 0:
                n_parent = (int(t_diags[0].shape[1]) // n_ranks if amortized_slab
                            else int(t_diags[0].shape[1]))
                nb = int(t_diags[0].shape[2])
            else:
                n_parent, nb = 0, 0
            n_slot = int(t_diags[0].shape[0]) if n_cnt > 0 else 0
            mat_loc_spec = P(None, ("x", "y"), None, None)
            diag_loc_spec = P(None, ("x", "y"), None)
            loc_specs = ((mat_loc_spec,) * n_mat, (diag_loc_spec,) * n_cnt)
            out_specs = ((P(None, None, "x", "y"),) * n_mat, (P(None, None, "x", "y"),) * n_cnt)

            def fold(acc, sigma, c):
                sigma_spec = (P(("x", "y"), None, None) if sigma.ndim == 3
                              else P(None, ("x", "y"), None, None))

                def _fold_local(a, s_loc, c_loc):
                    m_parts, d_parts = deferred_reduce(s_loc)
                    rows, cols = c_loc[0][:, :, None], c_loc[0][:, None, :]
                    mats = tuple(x + jnp.stack([rows * s, cols * s])
                                 for x, s in zip(a[0], m_parts))
                    diags = tuple(x + c_loc * d[None]
                                  for x, d in zip(a[1], d_parts))
                    return mats, diags

                return jax.shard_map(
                    _fold_local, mesh=mesh,
                    in_specs=(loc_specs, sigma_spec, P()),
                    out_specs=loc_specs, check_vma=False)(acc, sigma, c)

            finish_window = jax.shard_map(
                lambda zm, zd: _deferred_window_finish_local(zm, zd, px=px, py=py),
                mesh=mesh, in_specs=loc_specs, out_specs=out_specs, check_vma=False)
        else:
            def fold(acc, sigma, c):
                if not grid:
                    return pinned(_on_shell_fold(acc, reduce(sigma), c))
                if reduce is None:
                    return _omega_fold(acc, sigma, c, omega_axis)
                return jax.tree.map(
                    lambda a, part: _omega_fold(a, part, c, omega_axis),
                    acc, reduce(sigma))

        def one(i, acc):
            t, c = node(i)
            return fold(acc, tau_kernel(*tau_arguments, t, active_count), c)

        def two(j, acc):
            # Nodes 2j and 2j+1, read behind one barrier; neither node's Σ(τ)
            # waits on the other's, so the scheduler runs one's W exchange
            # beside the other's compute.  On an odd final trip (i0 + 1 == n_active),
            # i1 reuses i0 and only s0 is folded — keeping two (not three)
            # tau_kernel instances in HLO while staying bit-identical.
            i0 = 2 * j
            has1 = (i0 + 1) < n_active
            i1 = jnp.where(has1, i0 + 1, i0)
            (t0, c0), (t1, c1) = jax.lax.optimization_barrier(
                (node(i0), node(i1)))
            s0 = tau_kernel(*tau_arguments, t0, active_count)
            s1 = tau_kernel(*tau_arguments, t1, active_count)
            acc = fold(acc, s0, c0)
            acc1 = fold(acc, s1, c1)
            return jax.tree.map(lambda a, b: jnp.where(has1, b, a), acc, acc1)

        def nodes(acc):
            if not overlap:
                return jax.lax.fori_loop(0, n_active, one, acc)
            return jax.lax.fori_loop(0, (n_active + 1) // 2, two, acc)

        if grid:
            return _grid_window_tail(total, nodes, anti, reduce, sharding, pinned)
        if amortized_slab:
            # Cross-slab amortized deferred finish: fold straight into the
            # donated rank-local accumulator with ZERO collectives; the caller
            # finishes once after the final (c, b) slab via <= 2 collectives.
            return nodes(total)
        if deferred:
            z_zero = (
                tuple(jax.lax.with_sharding_constraint(
                    jnp.zeros((2, n_ranks * n_parent, nb, nb), m.dtype),
                    NamedSharding(mesh, mat_loc_spec)) for m in t_mats),
                tuple(jax.lax.with_sharding_constraint(
                    jnp.zeros((n_slot, n_ranks * n_parent, nb), d.dtype),
                    NamedSharding(mesh, diag_loc_spec)) for d in t_diags),
            )
            z_mats_loc, z_diags_loc = nodes(z_zero)
            Z = finish_window(z_mats_loc, z_diags_loc)
        else:
            Z = nodes(pinned(jax.tree.map(jnp.zeros_like, total)))
        delta = jax.lax.cond(
            anti,
            lambda z: pinned(_on_shell_antihermitian_delta(z, sharding)),
            lambda z: pinned(z),
            Z,
        )
        return pinned(jax.tree.map(lambda a, d: a + d, total, delta))

    if overlap:
        options = window_overlap_options(mesh_xy)
    elif lhs and mesh_xy is not None:
        from distrib_la import cuda_lhs_compiler_options
        options = cuda_lhs_compiler_options(mesh_xy)
    else:
        options = None
    if grid and reduce is None:
        return jax.jit(run, donate_argnums=(0,), out_shardings=sharding,
                       compiler_options=options)
    return jax.jit(run, donate_argnums=(0,), compiler_options=options)


def _grid_window_tail(total, nodes, anti, reduce, sharding, pinned):
    """The grid window's node loop and its traced anti-Hermitian completion (:func:`_device_window_runner`)."""
    if reduce is None:
        Z = nodes(jax.lax.with_sharding_constraint(jnp.zeros_like(total), sharding))
        delta = jax.lax.cond(
            anti,
            lambda z: jax.lax.with_sharding_constraint(
                (z - jnp.conj(_transpose_band_matrix(z, sharding))) / 2j,
                sharding),
            lambda z: jax.lax.with_sharding_constraint(z, sharding),
            Z,
        )
        return total + delta
    Z = nodes(pinned(jax.tree.map(jnp.zeros_like, total)))
    delta = jax.lax.cond(
        anti,
        lambda z: pinned((
            tuple((m - jnp.conj(_transpose_band_matrix(m, sharding))) / 2j for m in z[0]),
            tuple((d - jnp.conj(d)) / 2j for d in z[1]),
        )),
        lambda z: pinned(z),
        Z,
    )
    return pinned(jax.tree.map(lambda a, d: a + d, total, delta))


class DeviceOmegaAccumulator:
    """Build the on-shell Sigma (or, :meth:`grid`, Sigma on the omega grid) without
    retaining time-domain matrices.

    :meth:`run_window` evaluates one window's quadrature nodes in a device
    loop and folds each ``sigma(t)`` into every state's slots with its
    coefficient ``prefactor * alpha * exp(-i(E_ref_sum - sign*|omega|) t)``.
    A one-sided window first forms ``Z = sum_t coefficient * sigma(t)`` and
    then adds ``(Z-Z†)/(2i)`` on the band indices.  ``alpha`` is the
    quadrature weight before the reference energy is included; combining
    ``E_ref_sum`` and omega in one exponential avoids separately evaluating
    two large factors whose product is well conditioned.
    """

    def __init__(self, request, *, carrier, shape, sharding, reduce, deferred_reduce=None,
                 room_bytes: int | None = None):
        """``request`` (``gw.ppm_sigma.OnShellRequest``): its parent-row tables
        and frequency list (the windows' ``omega_indices`` index it), padded
        here to the band ``carrier``.  ``reduce`` returns the kept matrices
        and the diagonal of EVERY count; ``shape`` is the ``(matrices,
        diagonals)`` pair of shape tuples it folds into, with leading extents
        2 and ``request.n_slot``, every member at ``sharding``;
        :meth:`finalize` returns that pair."""
        self._sharding = sharding
        self._reduce = reduce
        self._deferred_reduce = deferred_reduce
        self._omega_axis = None
        self._replicated = NamedSharding(sharding.mesh, P())
        self._overlap_capable = _supports_overlap(sharding.mesh)
        self._is_cuda = self._overlap_capable
        self._gpu = self._overlap_capable
        self._frequencies = np.asarray(request.frequencies_ry, np.float64)
        pad = int(carrier) - int(request.parent_ry.shape[-1])
        if pad < 0:
            raise ValueError(f"on-shell tables carry {request.parent_ry.shape[-1]} bands, "
                             f"the Sigma carrier {carrier}")
        widths = ((0, 0), (0, 0), (0, pad))
        self._index = np.pad(request.parent_index, widths, constant_values=-1)
        self._omega = device_put_process_local(
            np.pad(request.parent_ry, widths), self._replicated)
        shapes = tuple(tuple(int(n) for n in one) for one in (*shape[0], *shape[1]))
        want = ((2,),) * len(shape[0]) + ((request.n_slot,),) * len(shape[1])
        if tuple(one[:1] for one in shapes) != want:
            raise ValueError(
                "DeviceOmegaAccumulator: on-shell matrices carry 2 slots and "
                f"diagonals {request.n_slot}; got {shapes}")
        # Each rank stores every slot and parent-k point for its assigned
        # block of the two band axes.
        totals = _allocate_totals(sharding, shapes, room_bytes=room_bytes)
        self._total = (totals[:len(shape[0])], totals[len(shape[0]):])
        self._slab_amortized = False
        self._slab_reg_acc = None
        self._slab_anti_acc = None
        self._slab_has_reg = False
        self._slab_has_anti = False
        self._slab_finish_collectives = 0

    @classmethod
    def grid(cls, omega_vec, *, shape, sharding, omega_axis, reduce=None, room_bytes: int | None = None):
        """The omega-grid evaluation (``sigma_omega_grid_debug``).

        Each window folds ``sigma(t)`` into every output frequency of
        ``omega_vec`` along ``omega_axis`` (:func:`_omega_fold`).  With
        ``reduce`` (:func:`_device_window_runner`), ``shape`` is the
        ``(matrices, diagonals)`` pair of shape tuples it folds into, every
        member at ``sharding``, and :meth:`finalize` returns that pair;
        otherwise ``shape`` is the cube's.
        """
        self = cls.__new__(cls)
        self._sharding = sharding
        self._reduce = reduce
        self._deferred_reduce = None
        self._replicated = NamedSharding(sharding.mesh, P())
        self._overlap_capable = _supports_overlap(sharding.mesh)
        self._is_cuda = self._overlap_capable
        self._gpu = self._overlap_capable
        self._grid_omega = np.asarray(jax.device_get(omega_vec), np.complex128)
        self._omega_axis = int(omega_axis)
        shapes = ((shape,) if reduce is None else (*shape[0], *shape[1]))
        shapes = tuple(tuple(int(n) for n in one) for one in shapes)
        for one in shapes:
            if not 0 <= self._omega_axis < len(one):
                raise ValueError(
                    "DeviceOmegaAccumulator: omega_axis outside output rank")
            if one[self._omega_axis] != self._grid_omega.size:
                raise ValueError(
                    "DeviceOmegaAccumulator: shape[omega_axis] must equal "
                    "n_omega")
        # Each rank stores every output frequency and parent-k point for its
        # assigned block of the two band axes.
        totals = _allocate_totals(sharding, shapes, room_bytes=room_bytes)
        n_matrix = 1 if reduce is None else len(shape[0])
        self._total = (totals[0] if reduce is None else
                       (totals[:n_matrix], totals[n_matrix:]))
        self._slab_amortized = False
        self._slab_reg_acc = None
        self._slab_anti_acc = None
        self._slab_has_reg = False
        self._slab_has_anti = False
        self._slab_finish_collectives = 0
        return self

    @property
    def is_grid(self) -> bool:
        """Whether this accumulator folds onto the omega grid (:meth:`grid`)."""
        return self._omega_axis is not None

    @property
    def amortized_slab_finish_active(self) -> bool:
        """Whether cross-slab deferred finish amortization is currently active."""
        return bool(self._slab_amortized)

    @property
    def slab_finish_collectives(self) -> int:
        """Number of ``ordered_psum_scatter`` collectives issued by amortized slab finishes."""
        return int(self._slab_finish_collectives)

    def local_acc_bytes(self) -> int:
        """Per-rank bytes of one rank-local deferred accumulator (reg or anti)."""
        if self._deferred_reduce is None or self.is_grid:
            return 0
        t_mats, t_diags = self._total
        total_b = 0
        for m in t_mats:
            total_b += 2 * int(m.shape[1]) * int(m.shape[2]) * int(m.shape[3]) * int(m.dtype.itemsize)
        for d in t_diags:
            total_b += int(d.shape[0]) * int(d.shape[1]) * int(d.shape[2]) * int(d.dtype.itemsize)
        return int(total_b)

    def begin_slab_accumulation(self, *, max_bytes: int | None = None) -> bool:
        """Enable cross-slab amortized ``finish()`` when ``2 * local_acc_bytes <= cap_bytes``.

        Keeps rank-local ``(reg, anti)`` partial accumulators across all ``(c, b)``
        slabs and all windows, reducing once after the final slab via at most 2
        ``ordered_psum_scatter`` collectives instead of ``N_mu * N_nu * n_windows``.
        When ``max_bytes`` is omitted, scales to ``min(4 GiB, max(512 MiB, 0.10 * room))``.
        Returns ``False`` (logging a diagnostic and falling back cleanly to per-window
        finish) if grid, non-deferred, rectangular mesh, or ``2 * local_acc_bytes > cap_bytes``.
        """
        if self._deferred_reduce is None or self.is_grid:
            return False
        if self._slab_amortized:
            return True
        mesh = self._sharding.mesh
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        if px != py:
            return False
        cap_b = _slab_local_acc_cap_bytes() if max_bytes is None else int(max_bytes)
        need_b = 2 * self.local_acc_bytes()
        if need_b > cap_b:
            log.info(
                "  [ppm_accumulators] declining cross-slab local accumulation: "
                "2 * local_acc=%.2f MiB > cap=%.2f MiB; falling back to per-window finish",
                need_b / (1024.0 * 1024.0), cap_b / (1024.0 * 1024.0),
            )
            return False
        n_ranks = px * py
        t_mats, t_diags = self._total
        mat_sd = tuple(
            ((2, n_ranks * int(m.shape[1]), int(m.shape[2]), int(m.shape[3])), m.dtype)
            for m in t_mats
        )
        diag_sd = tuple(
            ((int(d.shape[0]), n_ranks * int(d.shape[1]), int(d.shape[2])), d.dtype)
            for d in t_diags
        )
        z_fn = _slab_local_zeros_program(mesh, mat_sd, diag_sd)
        try:
            self._slab_reg_acc = z_fn()
            self._slab_anti_acc = z_fn()
        except BaseException:
            self.abort_slab_accumulation()
            raise
        self._slab_has_reg = False
        self._slab_has_anti = False
        self._slab_amortized = True
        return True

    def abort_slab_accumulation(self) -> None:
        """Delete rank-local slab partials and reset flags with zero collectives (exception-safe)."""
        for acc in (self._slab_reg_acc, self._slab_anti_acc):
            if acc is not None:
                for leaf in jax.tree.leaves(acc):
                    if isinstance(leaf, jax.Array) and not leaf.is_deleted():
                        leaf.delete()
        self._slab_reg_acc = None
        self._slab_anti_acc = None
        self._slab_has_reg = False
        self._slab_has_anti = False
        self._slab_amortized = False

    def finish_slab_accumulation(self):
        """Reduce accumulated rank-local slab partials into ``self._total`` (<= 2 collectives)."""
        if not self._slab_amortized:
            return self._total
        t_mats, t_diags = self._total
        fin = _slab_local_finish_program(self._sharding, len(t_mats), len(t_diags))
        try:
            if self._slab_has_reg and self._slab_reg_acc is not None:
                f_d = device_put_process_local_cached(np.bool_(False), self._replicated)
                self._total = fin(self._total, self._slab_reg_acc[0], self._slab_reg_acc[1], f_d)
                self._slab_finish_collectives += 1
            if self._slab_has_anti and self._slab_anti_acc is not None:
                t_d = device_put_process_local_cached(np.bool_(True), self._replicated)
                self._total = fin(self._total, self._slab_anti_acc[0], self._slab_anti_acc[1], t_d)
                self._slab_finish_collectives += 1
        finally:
            self.abort_slab_accumulation()
        return self._total

    def integrate_window(self, tau_kernel, tau_arguments, t, alpha, *,
                         active_count, capacity, omega_sign, prefactor,
                         e_ref_sum=0.0, antihermitian=False, omega_indices,
                         omega_values, overlap=False, compile_only=False):
        """Evaluate ``tau_kernel`` at a window's nodes and fold them in.

        The window is a one-row :meth:`window_table` (its frequencies are the
        list positions ``omega_indices`` holding ``omega_values``), read by
        :meth:`window_pick`: the sweep's one coefficient path.  ``compile_only``
        compiles the window executable without running it and returns it
        (for a caller that admits its peak).  ``overlap``: the overlapped
        window (:data:`WINDOW_OVERLAP`) on GPU, the plain one elsewhere.

        A grid accumulator (:meth:`grid`) builds the window's coefficient
        on the host instead, scattered into the complete frequency axis and
        padded to ``capacity`` nodes, and places it once.
        """
        if self.is_grid:
            t, alpha, columns, omega = self._window_rows(dict(
                t=jax.device_get(t), alpha=jax.device_get(alpha),
                omega_indices=omega_indices, omega_values=omega_values))
            n_active = t.size
            if not t.size <= int(capacity):
                raise ValueError("require 0 < n_active <= len(t) <= capacity")
            t_pad = np.zeros(int(capacity), np.complex128)
            t_pad[:t.size] = t
            coeff = np.zeros((int(capacity), self._grid_omega.size), np.complex128)
            coeff[:t.size, columns] = _omega_coefficient(
                np, omega[None, :], t[:, None], alpha[:, None],
                float(omega_sign), float(prefactor), float(e_ref_sum))
            coeff = device_put_process_local(coeff, self._replicated)
            t_pad, n_active = (
                device_put_process_local(np.asarray(x), self._replicated)
                for x in (t_pad, np.int32(n_active)))
            return self.run_window(tau_kernel, tau_arguments, t_pad, coeff, n_active,
                                   active_count, antihermitian=antihermitian,
                                   overlap=overlap, compile_only=compile_only)
        table = self.window_table([dict(
            t=jax.device_get(t), alpha=jax.device_get(alpha), omega_indices=omega_indices,
            omega_values=omega_values, omega_sign=omega_sign, prefactor=prefactor,
            e_ref_sum=e_ref_sum)], capacity=capacity)
        t_pad, pack, n_active, _, _ = self.window_pick(table, self.window_counter())
        return self.run_window(tau_kernel, tau_arguments, t_pad, pack, n_active, active_count,
                               antihermitian=antihermitian, overlap=overlap,
                               compile_only=compile_only)

    def _window_rows(self, window):
        """One window's host coefficient inputs, checked as :meth:`integrate_window` checks them."""
        t = np.asarray(window["t"], np.complex128)
        alpha = np.asarray(window["alpha"], np.complex128)
        if t.ndim != 1 or alpha.shape != t.shape or t.size == 0:
            raise ValueError("t and alpha must be nonempty equal vectors")
        indices, values = window.get("omega_indices"), window.get("omega_values")
        if indices is None:
            if values is not None:
                raise ValueError("omega_values requires omega_indices")
            columns, omega = np.arange(self._grid_omega.size), self._grid_omega
        else:
            columns = np.asarray(indices, dtype=np.int64)
            omega = np.asarray(values, dtype=np.complex128)
            if (columns.ndim != 1 or omega.shape != columns.shape
                    or np.any(columns < 0) or np.any(columns >= self._grid_omega.size)
                    or np.unique(columns).size != columns.size):
                raise ValueError("invalid active frequency indices/values")
        return t, alpha, columns, omega

    def window_table(self, windows, *, capacity, extras=None):
        """Place every window's coefficient inputs (and ``extras``) once: a :class:`WindowTable`.

        ``windows`` are dicts with ``t``, ``alpha``, ``omega_indices``,
        ``omega_values``, ``omega_sign``, ``prefactor``, ``e_ref_sum``;
        ``extras`` maps a name to one host array per window (equal shapes).
        A state belongs to a window when its frequency-list position is one
        of the window's ``omega_indices``; the window's frequencies all lie on
        one half, whose sign ``s_ext`` turns the state's signed ``ω`` into the
        window's ``|ω|``.  One process-local placement per field per Σ call.
        A grid accumulator places the grid fields instead (:meth:`_grid_window_table`).
        """
        if self.is_grid:
            return self._grid_window_table(windows, capacity=capacity, extras=extras)
        n_w, capacity = len(windows), int(capacity)
        host = dict(t=np.zeros((n_w, capacity), np.complex128),
                    alpha=np.zeros((n_w, capacity), np.complex128),
                    n=np.zeros(n_w, np.int32),
                    own=np.zeros((n_w,) + self._index.shape, bool),
                    scal=np.zeros((n_w, 4), np.complex128))
        for i, window in enumerate(windows):
            t = np.asarray(window["t"], np.complex128)
            alpha = np.asarray(window["alpha"], np.complex128)
            columns = np.asarray(window["omega_indices"], dtype=np.int64)
            omega_abs = np.asarray(window["omega_values"], dtype=np.complex128)
            if t.ndim != 1 or alpha.shape != t.shape or not 0 < t.size <= capacity:
                raise ValueError("t and alpha must be nonempty equal vectors within capacity")
            if (columns.ndim != 1 or omega_abs.shape != columns.shape
                    or np.any(columns < 0) or np.any(columns >= self._frequencies.size)
                    or np.unique(columns).size != columns.size):
                raise ValueError("invalid active frequency indices/values")
            signed = self._frequencies[columns]
            ext = -1.0 if np.any(signed < 0.0) else 1.0
            if not np.allclose(ext * signed, np.real(omega_abs), rtol=0.0, atol=1.0e-12):
                raise ValueError("on-shell window: its frequencies straddle omega = 0 or do "
                                 "not match their list positions")
            host["t"][i, :t.size], host["alpha"][i, :t.size], host["n"][i] = t, alpha, t.size
            host["own"][i] = np.isin(self._index, columns)
            host["scal"][i] = (window["prefactor"], window.get("e_ref_sum", 0.0),
                               window["omega_sign"], ext)
        for name, rows in (extras or {}).items():
            host["x_" + name] = np.stack([np.asarray(r) for r in rows])
        fields = {k: device_put_process_local(np.ascontiguousarray(v), self._replicated)
                  for k, v in host.items()}
        return WindowTable(fields, host["n"])

    def _grid_window_table(self, windows, *, capacity, extras=None):
        """The grid :class:`WindowTable`: each window's frequencies on the full output axis.

        One process-local placement per field per Σ call replaces the
        per-window transfers of the coefficient table (``capacity x n_omega``
        complex) and the window operands.
        """
        n_w, n_omega, capacity = len(windows), int(self._grid_omega.size), int(capacity)
        host = dict(t=np.zeros((n_w, capacity), np.complex128),
                    alpha=np.zeros((n_w, capacity), np.complex128),
                    n=np.zeros(n_w, np.int32),
                    omega=np.zeros((n_w, n_omega), np.complex128),
                    columns=np.zeros((n_w, n_omega), bool),
                    scalars=np.zeros((n_w, 3), np.float64))
        for i, window in enumerate(windows):
            t, alpha, columns, omega = self._window_rows(window)
            if t.size > capacity:
                raise ValueError("require len(t) <= capacity")
            host["t"][i, :t.size], host["alpha"][i, :t.size], host["n"][i] = t, alpha, t.size
            host["omega"][i, columns], host["columns"][i, columns] = omega, True
            host["scalars"][i] = (float(window["omega_sign"]), float(window["prefactor"]),
                                  float(window.get("e_ref_sum", 0.0)))
        for name, rows in (extras or {}).items():
            host["x_" + name] = np.stack([np.asarray(r) for r in rows])
        fields = {k: device_put_process_local(np.ascontiguousarray(v), self._replicated)
                  for k, v in host.items()}
        return WindowTable(fields, host["n"])

    def window_counter(self):
        """A device window counter at 0 for :meth:`window_pick`."""
        return device_put_process_local_cached(
            np.zeros((), dtype=np.int32), self._replicated)

    def window_pick(self, table, counter):
        """Row ``counter`` of ``table`` on device: ``(t_pad, pack, n_active, extras, counter + 1)``.

        On the grid ``pack`` is the window's ``(capacity, n_omega)`` coefficient."""
        return _window_pick_program(self._replicated, self.is_grid)(table.fields, counter)

    def run_window(self, tau_kernel, tau_arguments, t_pad, pack, n_active, active_count, *,
                   antihermitian=False, overlap=False, compile_only=False):
        """Run (or, ``compile_only``, compile) one window from its device operands."""
        amortized = bool(self._slab_amortized)
        run = _device_window_runner(
            tau_kernel, self._sharding, None, self._reduce,
            bool(overlap) and self._overlap_capable, self._omega_axis, self._deferred_reduce,
            lhs=bool(getattr(tau_kernel, "_uses_face_summa", False)),
            defer_slab_finish=amortized)
        anti_flag = bool(antihermitian)
        anti_d = device_put_process_local_cached(
            np.bool_(False if amortized else anti_flag), self._replicated)
        coeff = pack if self.is_grid else dict(pack, omega=self._omega)
        acc_in = (
            (self._slab_anti_acc if anti_flag else self._slab_reg_acc)
            if amortized else self._total
        )
        arguments = (acc_in, tuple(tau_arguments), t_pad, coeff, n_active,
                     active_count, anti_d)
        key = (run, jax.tree.structure(arguments),
               tuple((tuple(x.shape), str(x.dtype), getattr(x, 'format', x.sharding))
                     for x in jax.tree.leaves(arguments)))
        compiled = _WINDOW_COMPILED.get(key)
        if compiled is None:
            compiled = _WINDOW_COMPILED[key] = run.lower(*arguments).compile()
        if compile_only:
            return compiled
        out = compiled(*arguments)
        if amortized:
            if anti_flag:
                self._slab_anti_acc = out
                self._slab_has_anti = True
            else:
                self._slab_reg_acc = out
                self._slab_has_reg = True
            return out
        self._total = out
        return self._total

    def finalize(self):
        if self._slab_amortized:
            self.finish_slab_accumulation()
        return self._total


@contextlib.contextmanager
def amortized_slab_accumulation(accs, *, max_bytes: int | None = None):
    """Atomically enable cross-slab deferred finish across all ``accs`` (all-or-none).

    Checks aggregate ``sum(2 * a.local_acc_bytes()) <= cap_b`` before allocating
    any rank-local buffer, enters ``try:`` before allocating the first buffer,
    aborts all started accumulators on any exception, and finishes all started
    accumulators on normal exit.
    """
    acc_list = [a for a in accs if a is not None]
    eligible = [
        a for a in acc_list
        if getattr(a, "_deferred_reduce", None) is not None
        and not getattr(a, "is_grid", False)
        and not getattr(a, "_slab_amortized", False)
        and (
            int(a._sharding.mesh.shape["x"]) == int(a._sharding.mesh.shape["y"])
            if getattr(getattr(a, "_sharding", None), "mesh", None) is not None
            else True
        )
    ]
    if not eligible:
        yield False
        return
    cap_b = _slab_local_acc_cap_bytes() if max_bytes is None else int(max_bytes)
    agg_need_b = sum(2 * int(a.local_acc_bytes()) for a in eligible)
    if agg_need_b > cap_b:
        log.info(
            "  [ppm_accumulators] declining cross-slab local accumulation across %d "
            "accumulator(s): aggregate 2 * local_acc=%.2f MiB > cap=%.2f MiB; "
            "falling back to per-window finish",
            len(eligible), agg_need_b / (1024.0 * 1024.0), cap_b / (1024.0 * 1024.0),
        )
        yield False
        return
    started: list = []
    try:
        for acc in eligible:
            if acc.begin_slab_accumulation(max_bytes=agg_need_b):
                started.append(acc)
        yield bool(started)
    except BaseException:
        for acc in reversed(started):
            try:
                acc.abort_slab_accumulation()
            except BaseException as _ab_exc:
                log.debug("amortized_slab_accumulation abort failed: %s", _ab_exc)
        raise
    else:
        try:
            for acc in started:
                acc.finish_slab_accumulation()
        except BaseException:
            for acc in reversed(started):
                try:
                    acc.abort_slab_accumulation()
                except BaseException as _ab_exc:
                    log.debug("amortized_slab_accumulation finish-unwind abort failed: %s", _ab_exc)
            raise
