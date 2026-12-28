"""The orbitals of the band tail, executed directly on ``band_sphere_spec()``.

Orbitals stay natively band-sharded ``(n_k, nb_pad, nspinor, ngkmax)`` at
``common.wfn_layout.band_sphere_spec()`` (``P(None, ('x', 'y'), None, None)``) on device —
zero host repack, zero band ``all_gather``, and zero host bytes parked in ``Crystal.to_host()``.

Three unified source paths feed both :func:`gw.qsgw_density.rho_from_wfns` and the sweeps
(:meth:`OrbitalBlocks.tables`, :meth:`OrbitalBlocks.values`,
:meth:`OrbitalBlocks.values_from_g`):

* **Path A (zero disk read):** non-destructive reuse of Stage 1's host-retained ``psi_G`` via
  :func:`gw.hartree.peek_retained_occupied_psi_G` + :func:`gw.hartree.trim_retained_psi_G`.
* **Path B (collective resident):** single collective ``wfn.load(..., sharding=band_sphere_spec())``
  when all ``n_k`` rows fit device memory (reused across ``rho_from_wfns`` and ``tables()``).
* **Path C (k-chunked streaming):** ``gw.hartree.k_sub_spec`` chunks streamed through
  ``wfn.load(..., sharding=band_sphere_spec())`` and freed immediately after each chunk.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from . import band_tail_moments as btm

_RANKS = P(("x", "y"))
_AT_SHARD_1D = P(("x", "y"),)
_AT_SHARD_2D = P(("x", "y"), None)
_AT_SHARD_3D = P(("x", "y"), None, None)
_AT_SHARD_5D = P(("x", "y"), None, None, None, None)
_WIDTH = 16                             # bands per scan tile at most
#: Threshold (bytes) below which sharded projector ``beta`` is gathered once per scan instead of chunk-streamed.
_PROJ_HOIST_CAP_BYTES = 64 << 20


@partial(jax.tree_util.register_dataclass,
         data_fields=("index", "position", "beta", "coupling", "counts"),
         meta_fields=("n_atoms", "couplings_is_real"))
@dataclass(frozen=True)
class ShardedProjectors:
    """``O(N_at / P)`` sharded nonlocal projectors across ``('x', 'y')`` (zero replicated ``beta``)."""

    index: jax.Array                    # (n_at_pad, n_s) int32, P(("x", "y"), None)
    position: jax.Array                 # (n_at_pad, n_s, 3) float64, P(("x", "y"), None, None)
    beta: jax.Array                     # (n_at_pad, n_beta, n_s) float64, P(("x", "y"), None, None)
    coupling: jax.Array                 # (n_at_pad, ns, ns, n_beta, n_beta) complex128, P(("x", "y"), ...)
    counts: jax.Array                   # (n_at_pad,) int32, P(("x", "y"),)
    n_atoms: int
    couplings_is_real: bool | None = None


def _pad_leading_np(arr: np.ndarray, p_sz: int, pad_val=0) -> np.ndarray:
    n = int(arr.shape[0])
    n_pad = max(p_sz, -(-n // p_sz) * p_sz)
    if n_pad == n:
        return np.ascontiguousarray(arr)
    out = np.full((n_pad, *arr.shape[1:]), pad_val, dtype=arr.dtype)
    out[:n] = arr
    return out


def sharded_projectors_from_host(
    index_all,
    pos_all,
    beta_all,
    coup_all,
    counts_all,
    *,
    mesh: Mesh,
    couplings_is_real: bool | None = None,
) -> ShardedProjectors:
    """Place atom projectors sharded ``O(N_at / P)`` across ``mesh`` from host arrays."""
    from common.collectives import device_put_process_local

    p_sz = int(mesh.size)
    idx_np = np.asarray(index_all, dtype=np.int32)
    n_atoms = int(idx_np.shape[0])
    pos_np = np.asarray(pos_all, dtype=np.float64)[:n_atoms]
    beta_np = np.asarray(beta_all, dtype=np.float64)[:n_atoms]
    coup_np = np.asarray(coup_all, dtype=np.complex128)[:n_atoms]
    cnt_np = np.asarray(counts_all, dtype=np.int32)[:n_atoms]
    if couplings_is_real is None:
        c_max = float(np.max(np.abs(coup_np))) if coup_np.size else 0.0
        couplings_is_real = (
            c_max == 0.0 or float(np.max(np.abs(coup_np.imag))) <= 1.0e-12 * c_max
        )
    return ShardedProjectors(
        index=device_put_process_local(_pad_leading_np(idx_np, p_sz, 0), NamedSharding(mesh, _AT_SHARD_2D)),
        position=device_put_process_local(_pad_leading_np(pos_np, p_sz, 0.0), NamedSharding(mesh, _AT_SHARD_3D)),
        beta=device_put_process_local(_pad_leading_np(beta_np, p_sz, 0.0), NamedSharding(mesh, _AT_SHARD_3D)),
        coupling=device_put_process_local(_pad_leading_np(coup_np, p_sz, 0.0), NamedSharding(mesh, _AT_SHARD_5D)),
        counts=device_put_process_local(_pad_leading_np(cnt_np, p_sz, 0), NamedSharding(mesh, _AT_SHARD_1D)),
        n_atoms=n_atoms,
        couplings_is_real=bool(couplings_is_real),
    )


def sharded_projectors_from_own(
    index_own,
    pos_own,
    beta_own_dev,
    coup_own,
    counts_own,
    *,
    n_atoms: int,
    mesh: Mesh,
    couplings_is_real: bool | None = None,
) -> ShardedProjectors:
    """Construct :class:`ShardedProjectors` directly from each process's own ``n_own`` atoms (0 beta gather!)."""
    from common.collectives import device_put_process_local, put_local_device_shards

    local_devs = list(mesh.local_devices)
    n_local = len(local_devs)
    p_sz = int(mesh.size)
    n_at = int(n_atoms)
    if n_local == 1:
        # Multi-process / 1-device-per-process: zero-copy wrap of beta_own_dev into P(("x","y"), ...)!
        n_own = int(beta_own_dev.shape[0])
        g_at = n_own * p_sz
        dev = local_devs[0]

        def _wrap(arr, spec):
            a_dev = arr if isinstance(arr, jax.Array) else jnp.asarray(arr)
            return put_local_device_shards((g_at, *a_dev.shape[1:]), NamedSharding(mesh, spec), [(dev, a_dev)])

        return ShardedProjectors(
            index=_wrap(np.asarray(index_own, dtype=np.int32), _AT_SHARD_2D),
            position=_wrap(np.asarray(pos_own, dtype=np.float64), _AT_SHARD_3D),
            beta=_wrap(beta_own_dev, _AT_SHARD_3D),
            coupling=_wrap(np.asarray(coup_own, dtype=np.complex128), _AT_SHARD_5D),
            counts=_wrap(np.asarray(counts_own, dtype=np.int32), _AT_SHARD_1D),
            n_atoms=n_at,
            couplings_is_real=couplings_is_real,
        )

    # Single-process multi-device (e.g. cpu_mesh_2x2): index_own holds all n_atoms -> pad & shard across devices.
    idx_pad = _pad_leading_np(np.asarray(index_own, dtype=np.int32)[:n_at], p_sz, 0)
    pos_pad = _pad_leading_np(np.asarray(pos_own, dtype=np.float64)[:n_at], p_sz, 0.0)
    beta_pad = _pad_leading_np(np.asarray(beta_own_dev, dtype=np.float64)[:n_at], p_sz, 0.0)
    coup_pad = _pad_leading_np(np.asarray(coup_own, dtype=np.complex128)[:n_at], p_sz, 0.0)
    cnt_pad = _pad_leading_np(np.asarray(counts_own, dtype=np.int32)[:n_at], p_sz, 0)
    return ShardedProjectors(
        index=device_put_process_local(idx_pad, NamedSharding(mesh, _AT_SHARD_2D)),
        position=device_put_process_local(pos_pad, NamedSharding(mesh, _AT_SHARD_3D)),
        beta=device_put_process_local(beta_pad, NamedSharding(mesh, _AT_SHARD_3D)),
        coupling=device_put_process_local(coup_pad, NamedSharding(mesh, _AT_SHARD_5D)),
        counts=device_put_process_local(cnt_pad, NamedSharding(mesh, _AT_SHARD_1D)),
        n_atoms=n_at,
        couplings_is_real=couplings_is_real,
    )


@lru_cache(maxsize=2)
def _coupling_is_real_program():
    """Single-sync fallback check when ``Projectors.couplings_is_real`` is unset."""
    def _run(coup):
        c_max = jnp.max(jnp.abs(coup))
        c_im = jnp.max(jnp.abs(coup.imag))
        return (c_max == 0.0) | (c_im <= 1.0e-12 * c_max)

    return jax.jit(_run)


@lru_cache(maxsize=4)
def _sharded_coupling_is_real_program(mesh: Mesh):
    """Single-sync check for :class:`ShardedProjectors` when ``couplings_is_real`` is unset."""
    def _local(coup_own):
        c_max = lax.pmax(jnp.max(jnp.abs(coup_own)), ("x", "y"))
        c_im = lax.pmax(jnp.max(jnp.abs(coup_own.imag)), ("x", "y"))
        return (c_max == 0.0) | (c_im <= 1.0e-12 * c_max)

    return jax.jit(shard_map(
        _local, mesh=mesh, in_specs=(_AT_SHARD_5D,), out_specs=P(), check_vma=False))


@lru_cache(maxsize=4)
def _gamma_reality_check_program(mesh: Mesh):
    """Cross-rank check whether ``psi_G (1, nb_pad, 1, ngkmax)`` on ``band_sphere_spec`` is real-gauged."""
    from common.wfn_layout import band_sphere_spec

    def _local(psi_g, live_mask, inv_pos, matched_mask):
        c = psi_g[0, :, 0, :]                                           # (nb_loc, ngkmax)
        c_live = jnp.where(live_mask[None, :], c, 0.0)
        peak = lax.pmax(jnp.max(jnp.abs(c_live)), ("x", "y"))
        c_inv = jnp.take(c, inv_pos, axis=1)
        odd_m = jnp.where(matched_mask[None, :], jnp.abs(c_live - jnp.conj(c_inv)), 0.0)
        odd_u = jnp.where((live_mask & (~matched_mask))[None, :], jnp.abs(c_live), 0.0)
        max_odd = lax.pmax(jnp.maximum(jnp.max(odd_m), jnp.max(odd_u)), ("x", "y"))
        return (peak <= 1.0e-30) | (max_odd <= 1.0e-10 * peak)

    return jax.jit(shard_map(
        _local, mesh=mesh,
        in_specs=(band_sphere_spec(), P(), P(), P()),
        out_specs=P(), check_vma=False,
    ))


def _scatter_u_step_host(u_view: np.ndarray, part_view: np.ndarray, step: int) -> None:
    """Copy one step's ``(own_at, 2, ranks, width, ns, n_s)`` into ``u_view[:, :, :, step]``."""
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


@lru_cache(maxsize=4)
def _sum_program(mesh):
    from lxkit import ordered_psum
    return jax.jit(shard_map(lambda a: ordered_psum(a[0], ("x", "y"))[None], mesh=mesh,
                             in_specs=_RANKS, out_specs=P(), check_vma=False), donate_argnums=0)


# ---------------------------------------------------------------------------
# Sharded-projector orbital_functions (zero replicated beta on P > 1)
# ---------------------------------------------------------------------------

def _apply_vnl_gathered(psi_flat, k_crys, idx_g, pos_g, beta_g, coup_g, cnt_g, *,
                        n_r: int, real_gamma: bool):
    """Apply nonlocal potential of ``(idx_g, pos_g, beta_g, coup_g, cnt_g)`` deterministically per atom."""
    nb, ns = int(psi_flat.shape[0]), int(psi_flat.shape[1])
    n_g_at, n_s = int(idx_g.shape[0]), int(idx_g.shape[1])
    s_arange = jnp.arange(n_s, dtype=jnp.int32)
    a_sched = lax.optimization_barrier(jnp.arange(n_g_at, dtype=jnp.int32))
    if real_gamma:
        on = psi_flat[..., idx_g] / float(n_r)                          # (nb, 1, n_g_at, n_s)
        on = jnp.einsum("astxy,ayr,ntar->nsax", coup_g.real, beta_g, on)
        val = -jnp.einsum("nsax,axr->nsar", on, beta_g)

        def _add_r(buf, a_i):
            idx_a = jnp.where(s_arange < cnt_g[a_i], idx_g[a_i], jnp.int32(n_r))
            return buf.at[:, :, idx_a].add(val[:, :, a_i, :], mode="drop", unique_indices=True), None

        p_r, _ = lax.scan(_add_r, jnp.zeros((nb, ns, n_r), dtype=jnp.float64), a_sched)
        return p_r

    phase = jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", pos_g, k_crys))
    on = psi_flat[..., idx_g] * phase / float(n_r)
    on = jnp.einsum("astxy,ayr,ntar->nsax", coup_g, beta_g, on)
    val = -jnp.einsum("nsax,axr->nsar", on, beta_g) * jnp.conj(phase)

    def _add_c(buf, a_i):
        br, bi = buf
        idx_a = jnp.where(s_arange < cnt_g[a_i], idx_g[a_i], jnp.int32(n_r))
        br = br.at[:, :, idx_a].add(val[:, :, a_i, :].real, mode="drop", unique_indices=True)
        bi = bi.at[:, :, idx_a].add(val[:, :, a_i, :].imag, mode="drop", unique_indices=True)
        return (br, bi), None

    (p_re, p_im), _ = lax.scan(
        _add_c,
        (jnp.zeros((nb, ns, n_r), dtype=jnp.float64), jnp.zeros((nb, ns, n_r), dtype=jnp.float64)),
        a_sched,
    )
    return lax.complex(p_re, p_im)


def _apply_vnl_streamed(psi_flat, k_crys, proj_t, *, n_r: int, real_gamma: bool, a_chunk: int):
    """Stream sharded ``proj_t`` in ``<= 64 MiB`` atom chunks across ``('x', 'y')``."""
    idx_own, pos_own, beta_own, coup_own, cnt_own = proj_t
    n_own = int(idx_own.shape[0])
    nb, ns = int(psi_flat.shape[0]), int(psi_flat.shape[1])
    chunk = min(n_own, max(1, int(a_chunk)))
    n_chunks = -(-n_own // chunk)
    pad = n_chunks * chunk - n_own

    def _chunkify(a, val=0):
        if pad > 0:
            a = jnp.pad(a, [(0, pad)] + [(0, 0)] * (a.ndim - 1), constant_values=val)
        return a.reshape(n_chunks, chunk, *a.shape[1:])

    idx_c = _chunkify(idx_own, 0)
    pos_c = _chunkify(pos_own, 0.0)
    beta_c = _chunkify(beta_own, 0.0)
    coup_c = _chunkify(coup_own, 0.0)
    cnt_c = _chunkify(cnt_own, 0)

    def _step(p_acc, args):
        ic, pc, bc, cc, nc = args
        idx_g = lax.all_gather(ic, ("x", "y"), axis=0, tiled=True)
        beta_g = lax.all_gather(bc, ("x", "y"), axis=0, tiled=True)
        coup_g = lax.all_gather(cc, ("x", "y"), axis=0, tiled=True)
        cnt_g = lax.all_gather(nc, ("x", "y"), axis=0, tiled=True)
        pos_g = None if real_gamma else lax.all_gather(pc, ("x", "y"), axis=0, tiled=True)
        dp = _apply_vnl_gathered(
            psi_flat, k_crys, idx_g, pos_g, beta_g, coup_g, cnt_g,
            n_r=n_r, real_gamma=real_gamma,
        )
        return p_acc + dp, None

    init_dtype = jnp.float64 if real_gamma else jnp.complex128
    p_out, _ = lax.scan(_step, jnp.zeros((nb, ns, n_r), dtype=init_dtype), (idx_c, pos_c, beta_c, coup_c, cnt_c))
    return p_out


def _orbital_functions_sharded(
    coeff,
    index,
    k_crys,
    eps,
    g_cart,
    cart,
    v_scf,
    proj_t,
    *,
    plan,
    real_gamma: bool,
    a_chunk: int,
    hoisted_proj=None,
):
    """:func:`btm.orbital_functions` backed by :class:`ShardedProjectors` (0 replicated ``beta``)."""
    from common.fft_helpers import SphereBoxPlan
    from psp.dft_operators import local_potential

    grid = v_scf.shape
    full = SphereBoxPlan.full(grid)
    wfn_plan = full if plan is None else plan
    n_r = int(np.prod(grid))
    nb, ns = int(coeff.shape[0]), int(coeff.shape[1])

    if real_gamma:
        c_in, _ = btm._pack_real_pairs(coeff)
        k_cart = g_cart.reshape(3, *grid)
    else:
        c_in = coeff
        k_cart = (g_cart + (k_crys @ cart)[:, None]).reshape(3, *grid)
    c_box = wfn_plan.scatter_to_compact(c_in, index, compact_index=True)
    k_c = wfn_plan.extract_compact_from_box(k_cart)
    k2_c = jnp.sum(k_c * k_c, axis=0)
    t_c = k2_c if real_gamma else (k2_c - eps[:, None, None, None, None])
    eps_bc = eps[:, None, None, None, None]

    def _apply_v(field):
        v_f = local_potential(field, v_scf)
        return (v_f - eps_bc * field) if real_gamma else v_f

    ik_c = 1j * k_c

    def _to_rbox(spec_stack):
        r = wfn_plan.compact_to_rbox(spec_stack, norm="forward")
        return btm._unpack_real_pairs(r, nb, axis=1) if real_gamma else r

    c_terms = [
        c_box,
        *(ik_c[a] * c_box for a in range(3)),
        *(ik_c[a] * ik_c[b] * c_box for a, b in btm._PAIRS),
        t_c * c_box,
    ]
    r11 = _to_rbox(jnp.stack(c_terms, axis=0))
    psi, grads, t_psi = r11[0], (r11[1], r11[2], r11[3]), r11[10]
    psi_flat = psi.reshape(nb, ns, n_r)

    if hoisted_proj is not None:
        idx_g, pos_g, beta_g, coup_g, cnt_g = hoisted_proj
        p = _apply_vnl_gathered(
            psi_flat, k_crys, idx_g, pos_g, beta_g, coup_g, cnt_g,
            n_r=n_r, real_gamma=real_gamma,
        ).reshape(nb, ns, *grid)
    else:
        p = _apply_vnl_streamed(
            psi_flat, k_crys, proj_t, n_r=n_r, real_gamma=real_gamma, a_chunk=a_chunk,
        ).reshape(nb, ns, *grid)

    if real_gamma:
        p_in, _ = btm._pack_real_pairs(p)
        p_g = full.rbox_to_compact(p_in, norm="forward")
        neg_x = (-jnp.arange(grid[0])) % grid[0]
        neg_y = (-jnp.arange(grid[1])) % grid[1]
        neg_z = (-jnp.arange(grid[2])) % grid[2]
        k_neg = k_cart[:, neg_x][:, :, neg_y][:, :, :, neg_z]
        t_full = 0.5 * (jnp.sum(k_cart * k_cart, axis=0) + jnp.sum(k_neg * k_neg, axis=0))
        ik_full = 0.5j * (k_cart - k_neg)
    else:
        p_g = full.rbox_to_compact(p, norm="forward")
        t_full = jnp.sum(k_cart * k_cart, axis=0) - eps_bc
        ik_full = 1j * k_cart

    c_full = wfn_plan.embed_compact_to_box(c_box)
    batch4 = jnp.stack([
        t_full * p_g,
        *(ik_full[a] * p_g + t_full * ik_full[a] * c_full for a in range(3)),
    ], axis=0)
    r4 = full.compact_to_rbox(batch4, norm="forward")
    if real_gamma:
        r4 = btm._unpack_real_pairs(r4, nb, axis=1)

    out = [
        psi, p, *grads,
        r4[0] + _apply_v(p),
        *(r4[1 + a] + _apply_v(grads[a]) for a in range(3)),
        *(r11[4 + i] for i in range(6)),
        0.5 * (t_psi + _apply_v(psi) + p),
    ]
    return jnp.stack([x.reshape(nb, ns, n_r) for x in out])


def _proj_mode_and_chunk(ham: btm.Hamiltonian, mesh: Mesh) -> tuple[str, int]:
    """Resolve projector mode (``none``, ``replicated``, ``sharded_hoisted``, ``sharded_stream``)."""
    proj = ham.projectors
    if proj is None:
        return "none", 0
    if isinstance(proj, ShardedProjectors):
        p_sz = int(mesh.size)
        n_at_pad = int(proj.beta.shape[0])
        n_own = n_at_pad // p_sz
        bytes_per_atom = (
            8.0 * int(proj.beta.shape[1]) * int(proj.beta.shape[2])
            + 16.0 * int(np.prod(proj.coupling.shape[1:]))
            + 28.0 * int(proj.index.shape[1])
        )
        total_bytes = bytes_per_atom * n_at_pad
        if total_bytes <= _PROJ_HOIST_CAP_BYTES:
            return "sharded_hoisted", n_own
        a_chunk = max(1, int(_PROJ_HOIST_CAP_BYTES // max(1.0, bytes_per_atom * p_sz)))
        return "sharded_stream", min(n_own, a_chunk)
    return "replicated", 0


def _pack_ham_for_shard_map(ham: btm.Hamiltonian, mesh: Mesh, proj_mode: str):
    """Pack ``ham`` into a mesh-replicated/sharded tuple matching ``shard_map`` ``in_specs``."""
    from common.collectives import device_put_process_local, put_local_device_shards
    rep = NamedSharding(mesh, P())
    local_devs = list(mesh.local_devices)

    def _rep(a):
        if isinstance(a, jax.Array):
            sh = getattr(a, "sharding", None)
            if getattr(sh, "mesh", None) == mesh and getattr(sh, "spec", None) == P():
                return a
            if len(local_devs) == 1:
                return put_local_device_shards(a.shape, rep, [(local_devs[0], a)])
            return device_put_process_local(np.asarray(a), rep)
        return device_put_process_local(np.asarray(a), rep)

    base = (_rep(ham.g_cart), _rep(ham.cart), _rep(ham.v_scf))
    if proj_mode == "none":
        return (*base, None), (P(), P(), P(), P())
    if proj_mode == "replicated":
        pr = ham.projectors
        p_t = (_rep(pr.index), _rep(pr.position), _rep(pr.beta), _rep(pr.coupling), _rep(pr.cover))
        return (*base, p_t), (P(), P(), P(), (P(), P(), P(), P(), P()))
    pr = ham.projectors
    p_t = (pr.index, pr.position, pr.beta, pr.coupling, pr.counts)
    return (*base, p_t), (P(), P(), P(), (_AT_SHARD_2D, _AT_SHARD_3D, _AT_SHARD_3D, _AT_SHARD_5D, _AT_SHARD_1D))


def _eval_orbital_functions_in_smap(
    coeff, index, k_crys, eps, ham_t, *, plan, proj_mode: str, a_chunk: int,
    pair_real: bool, hoisted_proj,
):
    g_cart, cart, v_scf, proj_t = ham_t
    if proj_mode in ("sharded_hoisted", "sharded_stream"):
        return _orbital_functions_sharded(
            coeff, index, k_crys, eps, g_cart, cart, v_scf, proj_t,
            plan=plan, real_gamma=pair_real, a_chunk=a_chunk, hoisted_proj=hoisted_proj,
        )
    if proj_mode == "replicated":
        proj_obj = btm.Projectors(*proj_t)
    else:
        proj_obj = None
    return btm.orbital_functions(
        coeff, index, k_crys, eps, btm.Hamiltonian(g_cart, cart, v_scf, proj_obj),
        plan=plan, real_gamma=pair_real,
    )


# ---------------------------------------------------------------------------
# Compiled shard_map programs on band_sphere_spec()
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _tables_chunk_scan_program(
    mesh: Mesh,
    plan,
    n_sets: int,
    n_bchunks: int,
    bw: int,
    nb_loc: int,
    has_at: bool,
    n_at_pad_mesh: int,
    proj_mode: str,
    a_chunk: int,
    pair_real: bool,
):
    """Compiled ``shard_map`` + ``lax.scan`` over ``(k, bchunk)`` directly on ``band_sphere_spec()``."""
    from common.wfn_layout import band_sphere_spec
    from lxkit import all_to_all

    p_sz = int(mesh.size)
    pad_b = n_bchunks * bw - nb_loc

    def local(acc_in, psi_chunk, idx_chunk, k_chunk, eps_chunk, w_chunk, ham_t, at_idx_override):
        theta_c, spill_c, diag_abs_c, diag_sq_c = acc_in
        # psi_chunk: (k_c, nb_loc, ns, ngkmax), eps_chunk: (k_c, nb_loc), w_chunk: (n_sets, k_c, nb_loc)
        k_c = int(psi_chunk.shape[0])
        ns = int(psi_chunk.shape[2])
        ngk = int(psi_chunk.shape[3])

        hoisted_proj = None
        if proj_mode == "sharded_hoisted":
            ic, pc, bc, cc, nc = ham_t[3]
            idx_g = lax.all_gather(ic, ("x", "y"), axis=0, tiled=True)
            beta_g = lax.all_gather(bc, ("x", "y"), axis=0, tiled=True)
            coup_g = lax.all_gather(cc, ("x", "y"), axis=0, tiled=True)
            cnt_g = lax.all_gather(nc, ("x", "y"), axis=0, tiled=True)
            pos_g = None if pair_real else lax.all_gather(pc, ("x", "y"), axis=0, tiled=True)
            hoisted_proj = (idx_g, pos_g, beta_g, coup_g, cnt_g)

        at_all = None
        if has_at:
            if proj_mode == "sharded_hoisted":
                at_all = hoisted_proj[0]
            elif proj_mode == "sharded_stream":
                at_all = lax.all_gather(ham_t[3][0], ("x", "y"), axis=0, tiled=True)
            elif proj_mode == "replicated":
                at_all = ham_t[3][0]
            else:
                at_all = at_idx_override
            pad_at = int(n_at_pad_mesh) - int(at_all.shape[0])
            if pad_at > 0:
                at_all = jnp.pad(at_all, ((0, pad_at), (0, 0)))

        # Pad nb_loc -> n_bchunks * bw once and reshape to (k_c, n_bchunks, bw, ...).
        if pad_b > 0:
            psi_p = jnp.pad(psi_chunk, ((0, 0), (0, pad_b), (0, 0), (0, 0)))
            eps_p = jnp.pad(eps_chunk, ((0, 0), (0, pad_b)))
            w_p = jnp.pad(w_chunk, ((0, 0), (0, 0), (0, pad_b)))
        else:
            psi_p, eps_p, w_p = psi_chunk, eps_chunk, w_chunk
        psi_tiles = psi_p.reshape(k_c * n_bchunks, bw, ns, ngk)
        eps_tiles = eps_p.reshape(k_c * n_bchunks, bw)
        w_tiles = jnp.transpose(w_p.reshape(n_sets, k_c * n_bchunks, bw), (1, 0, 2))
        k_of_step = lax.optimization_barrier(jnp.repeat(jnp.arange(k_c, dtype=jnp.int32), n_bchunks))

        def _step(carry, args):
            th, sp, da, dq = carry
            c_step, e_step, w_step, k_i = args
            g = _eval_orbital_functions_in_smap(
                c_step, idx_chunk[k_i], k_chunk[k_i], e_step, ham_t,
                plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted_proj,
            )
            th_new, sp_new = btm.add_tables(th, sp, g, w_step)
            left = btm.remainder(g)
            if pair_real:
                diag = jnp.sum(jnp.mean(g[0] * left, axis=-1), axis=-1)
            else:
                diag = jnp.sum(jnp.mean(g[0].real * left.real + g[0].imag * left.imag, axis=-1), axis=-1)
            abs_w = jnp.abs(w_step)
            da_new = da + abs_w @ jnp.abs(diag)
            dq_new = dq + abs_w @ (diag * diag)
            if not has_at:
                return (th_new, sp_new, da_new, dq_new), None
            psi_at = jnp.take(g[0], at_all, axis=-1)                    # (bw, ns, n_at_pad_mesh, n_s)
            rem_at = jnp.take(left, at_all, axis=-1)
            vals = jnp.transpose(jnp.stack([psi_at, rem_at], axis=0), (3, 0, 1, 2, 4))
            if p_sz == 1:
                u_step = vals                                           # (n_at_pad_mesh, 2, bw, ns, n_s)
            else:
                u_step = all_to_all(vals, ("x", "y"), split_axis=0, concat_axis=2, tiled=True)
            return (th_new, sp_new, da_new, dq_new), u_step

        acc_out, u_steps = lax.scan(
            _step, (theta_c, spill_c, diag_abs_c, diag_sq_c),
            (psi_tiles, eps_tiles, w_tiles, k_of_step),
        )
        if not has_at:
            return acc_out, None
        # u_steps: (k_c * n_bchunks, n_own_mesh, 2, p_sz * bw, ns, n_s)
        n_own_m = int(u_steps.shape[1])
        n_s_u = int(u_steps.shape[5])
        u_re = u_steps.reshape(k_c, n_bchunks, n_own_m, 2, p_sz, bw, ns, n_s_u)
        # Reorder to (n_own_m, 2, p_sz, k_c, n_bchunks, bw, ns, n_s_u) -> slot order ((r*n_k + k)*n_bchunks + c)*bw + j
        u_out = jnp.transpose(u_re, (2, 3, 4, 0, 1, 5, 6, 7)).reshape(
            n_own_m, 2, p_sz, k_c * n_bchunks * bw, ns, n_s_u)
        return acc_out, u_out

    ham_spec = _ham_specs_for_mode(proj_mode)
    acc_spec = (P(("x", "y"), None, None, None, None), _RANKS, _RANKS, _RANKS)
    # Use leading rank axis on acc_in so donate_argnums=0 works cleanly in shard_map.
    def local_wrapped(acc_in, psi_chunk, idx_chunk, k_chunk, eps_chunk, w_chunk, ham_t, at_idx_override):
        a0 = (acc_in[0][0], acc_in[1][0], acc_in[2][0], acc_in[3][0])
        a1, u1 = local(a0, psi_chunk, idx_chunk, k_chunk, eps_chunk, w_chunk, ham_t, at_idx_override)
        return (a1[0][None], a1[1][None], a1[2][None], a1[3][None]), u1

    u_out_spec = P(("x", "y"), None, None, None, None, None) if has_at else P()
    return jax.jit(
        shard_map(
            local_wrapped, mesh=mesh,
            in_specs=(
                acc_spec, band_sphere_spec(), P(), P(),
                P(None, ("x", "y")), P(None, None, ("x", "y")),
                ham_spec, P(),
            ),
            out_specs=(acc_spec, u_out_spec),
            check_vma=False,
        ),
        donate_argnums=(0,),
    )


def _ham_specs_for_mode(proj_mode: str):
    if proj_mode == "none":
        return (P(), P(), P(), P())
    if proj_mode == "replicated":
        return (P(), P(), P(), (P(), P(), P(), P(), P()))
    return (P(), P(), P(), (_AT_SHARD_2D, _AT_SHARD_3D, _AT_SHARD_3D, _AT_SHARD_5D, _AT_SHARD_1D))


@lru_cache(maxsize=8)
def _empty_tables_carry_program(mesh: Mesh, n_sets: int, n_r: int):
    def local():
        return (
            jnp.zeros((1, int(n_sets), btm.N_LEFT, btm.N_ORB, int(n_r)), dtype=jnp.float64),
            jnp.zeros((1, int(n_sets)), dtype=jnp.float64),
            jnp.zeros((1, int(n_sets)), dtype=jnp.float64),
            jnp.zeros((1, int(n_sets)), dtype=jnp.float64),
        )

    out_spec = (P(("x", "y"), None, None, None, None), _RANKS, _RANKS, _RANKS)
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(), out_specs=out_spec, check_vma=False))


@lru_cache(maxsize=8)
def _reduce_tables_rbox_program(mesh: Mesh):
    """Reduce per-device ``(theta, spill, diag_abs, diag_sq)`` -> replicated R-space ``theta`` + scalars."""
    from lxkit import ordered_psum

    def local(acc_in):
        th = ordered_psum(acc_in[0][0], ("x", "y"))
        sc = ordered_psum(jnp.stack([acc_in[1][0], acc_in[2][0], acc_in[3][0]], axis=0), ("x", "y"))
        return th, sc

    in_spec = (P(("x", "y"), None, None, None, None), _RANKS, _RANKS, _RANKS)
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(in_spec,), out_specs=(P(), P()), check_vma=False))


@lru_cache(maxsize=8)
def _reduce_tables_to_g_program(mesh: Mesh, g_grid, n_sets: int):
    """Transform & reduce per-device ``theta_loc`` directly into sharded ``theta_G (n_2z_pad, n_sets, 5, 16)``!

    Streams 8 channels (4 complex pairs) at a time through 3D ``SphereBoxPlan`` FFT +
    ``lxkit.ordered_psum_scatter(..., scatter_dimension=0)`` — ZERO full-grid ``ordered_psum``!
    """
    from lxkit import ordered_psum, ordered_psum_scatter
    from .band_tail_fields import _G_TABLES_SPEC, _paired_complex_to_real_rows

    plan_2z = g_grid.sphere_plan_2z
    grid_t = g_grid.grid
    n_r = g_grid.n_r

    def local(acc_in, g_tables):
        th_loc = acc_in[0][0]                                           # (n_sets, 5, 16, n_r)
        local_res = jnp.mean(2.0 * th_loc[0, 0, 15] - th_loc[0, 0, 1])
        sc = ordered_psum(
            jnp.stack([
                acc_in[1][0], acc_in[2][0], acc_in[3][0],
                jnp.broadcast_to(local_res, acc_in[1][0].shape),
            ], axis=0),
            ("x", "y"),
        )
        flat_r = th_loc.reshape(n_sets * btm.N_LEFT * btm.N_ORB, n_r)
        n_tot = int(flat_r.shape[0])
        ch_blk = 8
        n_ch_blk = -(-n_tot // ch_blk)
        pad_ch = n_ch_blk * ch_blk - n_tot
        if pad_ch:
            flat_r = jnp.pad(flat_r, ((0, pad_ch), (0, 0)))
        chunks = flat_r.reshape(n_ch_blk, ch_blk, n_r)
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)

        def _fft_reduce(_, blk):
            cplx = lax.complex(blk[0::2], blk[1::2]).reshape(ch_blk // 2, *grid_t)
            g_box = plan_2z.rbox_to_compact(cplx, norm="forward")
            g_all = jnp.swapaxes(
                plan_2z.gather_from_compact(g_box, cell_all, compact_index=True), 0, 1)
            g_loc = ordered_psum_scatter(g_all, ("x", "y"), scatter_dimension=0, tiled=True)
            return None, _paired_complex_to_real_rows(g_loc, g_tables.partner_loc, ch_blk)

        _, th_g_chunks = lax.scan(_fft_reduce, None, chunks)            # (n_ch_blk, n_2z_loc, ch_blk)
        th_g = jnp.transpose(th_g_chunks, (1, 0, 2)).reshape(g_grid.n_2z_loc, -1)[:, :n_tot]
        th_g = jnp.where(g_tables.valid[:, None], th_g, 0.0)
        return th_g.reshape(g_grid.n_2z_loc, n_sets, btm.N_LEFT, btm.N_ORB), sc

    in_spec = (P(("x", "y"), None, None, None, None), _RANKS, _RANKS, _RANKS)
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(in_spec, _G_TABLES_SPEC),
        out_specs=(P(("x", "y"), None, None, None), P()),
        check_vma=False,
    ))


@lru_cache(maxsize=16)
def _values_rbox_scan_program(
    mesh: Mesh,
    plan,
    n_bchunks: int,
    bw: int,
    nb_loc: int,
    n_req: int,
    proj_mode: str,
    a_chunk: int,
    pair_real: bool,
):
    """Evaluate :func:`btm.table_values` directly on ``band_sphere_spec()`` (1 band gather per k-chunk)."""
    from common.wfn_layout import band_sphere_spec

    pad_b = n_bchunks * bw - nb_loc

    def local(pull, psi_chunk, idx_chunk, k_chunk, eps_chunk, ham_t):
        k_c = int(psi_chunk.shape[0])
        ns = int(psi_chunk.shape[2])
        ngk = int(psi_chunk.shape[3])

        hoisted_proj = None
        if proj_mode == "sharded_hoisted":
            ic, pc, bc, cc, nc = ham_t[3]
            idx_g = lax.all_gather(ic, ("x", "y"), axis=0, tiled=True)
            beta_g = lax.all_gather(bc, ("x", "y"), axis=0, tiled=True)
            coup_g = lax.all_gather(cc, ("x", "y"), axis=0, tiled=True)
            cnt_g = lax.all_gather(nc, ("x", "y"), axis=0, tiled=True)
            pos_g = None if pair_real else lax.all_gather(pc, ("x", "y"), axis=0, tiled=True)
            hoisted_proj = (idx_g, pos_g, beta_g, coup_g, cnt_g)

        if pad_b > 0:
            psi_p = jnp.pad(psi_chunk, ((0, 0), (0, pad_b), (0, 0), (0, 0)))
            eps_p = jnp.pad(eps_chunk, ((0, 0), (0, pad_b)))
        else:
            psi_p, eps_p = psi_chunk, eps_chunk
        psi_tiles = psi_p.reshape(k_c * n_bchunks, bw, ns, ngk)
        eps_tiles = eps_p.reshape(k_c * n_bchunks, bw)
        k_of_step = lax.optimization_barrier(jnp.repeat(jnp.arange(k_c, dtype=jnp.int32), n_bchunks))

        def _step(_, args):
            c_step, e_step, k_i = args
            g = _eval_orbital_functions_in_smap(
                c_step, idx_chunk[k_i], k_chunk[k_i], e_step, ham_t,
                plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted_proj,
            )
            return None, btm.table_values(pull, g)                      # (n_e, bw)

        _, out_steps = lax.scan(_step, None, (psi_tiles, eps_tiles, k_of_step))
        n_e = int(out_steps.shape[1])
        # (k_c, n_bchunks, n_e, bw) -> (nb_loc, n_e, k_c)
        loc_b = jnp.transpose(out_steps.reshape(k_c, n_bchunks, n_e, bw), (1, 3, 2, 0)).reshape(
            n_bchunks * bw, n_e, k_c)[:nb_loc]
        all_b = lax.all_gather(loc_b, ("x", "y"), axis=0, tiled=True)   # (nb_pad, n_e, k_c)
        return jnp.transpose(all_b[:int(n_req)], (1, 2, 0))             # (n_e, k_c, n_req)

    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(P(), band_sphere_spec(), P(), P(), P(None, ("x", "y")), _ham_specs_for_mode(proj_mode)),
        out_specs=P(), check_vma=False,
    ))


@lru_cache(maxsize=16)
def _values_from_g_scan_program(
    mesh: Mesh,
    plan,
    g_grid,
    n_bchunks: int,
    bw: int,
    nb_loc: int,
    n_req: int,
    proj_mode: str,
    a_chunk: int,
    pair_real: bool,
    pairs_per_chunk: int,
):
    """Stream sharded ``table_eval_G (n_2z_pad, 2, 5, 16)`` in ``<= 8``-channel chunks directly against ``g``.

    Never materializes the monolithic ``(2, 5, 16, n_r)`` real-space tensor (20x smaller peak HBM
    on large supercells!).
    """
    from common.wfn_layout import band_sphere_spec
    from .band_tail_fields import _G_TABLES_SPEC, _real_rows_to_paired_complex

    plan_2z = g_grid.sphere_plan_2z
    n_r = g_grid.n_r
    pad_b = n_bchunks * bw - nb_loc
    n_pairs_tot = btm.N_LEFT * btm.N_ORB                                # 80
    p_blk = max(1, min(n_pairs_tot, int(pairs_per_chunk)))
    n_p_chunks = -(-n_pairs_tot // p_blk)
    pad_p = n_p_chunks * p_blk - n_pairs_tot
    i_flat = np.repeat(np.arange(btm.N_LEFT, dtype=np.int32), btm.N_ORB)
    j_flat = np.tile(np.arange(btm.N_ORB, dtype=np.int32), btm.N_LEFT)
    if pad_p > 0:
        i_flat = np.pad(i_flat, (0, pad_p), constant_values=0)
        j_flat = np.pad(j_flat, (0, pad_p), constant_values=0)
    i_chunks_np = i_flat.reshape(n_p_chunks, p_blk)
    j_chunks_np = j_flat.reshape(n_p_chunks, p_blk)
    live_p_np = (np.arange(n_p_chunks * p_blk) < n_pairs_tot).reshape(n_p_chunks, p_blk).astype(np.float64)

    def local(table_g, g_tables, psi_chunk, idx_chunk, k_chunk, eps_chunk, ham_t):
        k_c = int(psi_chunk.shape[0])
        ns = int(psi_chunk.shape[2])
        ngk = int(psi_chunk.shape[3])
        n_loc = int(table_g.shape[0])

        hoisted_proj = None
        if proj_mode == "sharded_hoisted":
            ic, pc, bc, cc, nc = ham_t[3]
            idx_g = lax.all_gather(ic, ("x", "y"), axis=0, tiled=True)
            beta_g = lax.all_gather(bc, ("x", "y"), axis=0, tiled=True)
            coup_g = lax.all_gather(cc, ("x", "y"), axis=0, tiled=True)
            cnt_g = lax.all_gather(nc, ("x", "y"), axis=0, tiled=True)
            pos_g = None if pair_real else lax.all_gather(pc, ("x", "y"), axis=0, tiled=True)
            hoisted_proj = (idx_g, pos_g, beta_g, coup_g, cnt_g)

        # Reorder table_g: (n_loc, 2, 5, 16) -> (n_p_chunks, n_loc, p_blk * 2) so pair m holds (e=0, e=1).
        tg_p = jnp.transpose(table_g, (0, 2, 3, 1)).reshape(n_loc, n_pairs_tot, 2)
        if pad_p > 0:
            tg_p = jnp.pad(tg_p, ((0, 0), (0, pad_p), (0, 0)))
        tg_chunks = jnp.transpose(
            tg_p.reshape(n_loc, n_p_chunks, p_blk * 2), (1, 0, 2))      # (n_p_chunks, n_loc, 2*p_blk)
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        i_chunks = jnp.asarray(i_chunks_np)
        j_chunks = jnp.asarray(j_chunks_np)
        live_p = jnp.asarray(live_p_np)

        if pad_b > 0:
            psi_p = jnp.pad(psi_chunk, ((0, 0), (0, pad_b), (0, 0), (0, 0)))
            eps_p = jnp.pad(eps_chunk, ((0, 0), (0, pad_b)))
        else:
            psi_p, eps_p = psi_chunk, eps_chunk
        psi_tiles = psi_p.reshape(k_c * n_bchunks, bw, ns, ngk)
        eps_tiles = eps_p.reshape(k_c * n_bchunks, bw)
        k_of_step = lax.optimization_barrier(jnp.repeat(jnp.arange(k_c, dtype=jnp.int32), n_bchunks))

        def _step(_, args):
            c_step, e_step, k_i = args
            g = _eval_orbital_functions_in_smap(
                c_step, idx_chunk[k_i], k_chunk[k_i], e_step, ham_t,
                plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted_proj,
            )                                                           # (16, bw, ns, n_r)
            is_c = jnp.iscomplexobj(g)

            def _ch_step(val_acc, ch_args):
                blk_g, ic_p, jc_p, lm_p = ch_args
                z_loc = _real_rows_to_paired_complex(blk_g, g_tables.partner_loc)   # (n_loc, p_blk)
                z_all = lax.all_gather(z_loc, ("x", "y"), axis=0, tiled=True)       # (n_2z_pad, p_blk)
                box = plan_2z.scatter_to_compact(
                    jnp.swapaxes(z_all, 0, 1), cell_all, compact_index=True)
                rc = plan_2z.compact_to_rbox(box, norm="forward").reshape(p_blk, n_r)
                p_r = jnp.stack([rc.real, rc.imag], axis=1) * lm_p[:, None, None]   # (p_blk, 2, n_r)
                gi = g[ic_p]                                                        # (p_blk, bw, ns, n_r)
                gj = g[jc_p]
                if is_c:
                    prod = sum(
                        gi[:, :, sp, :].real * gj[:, :, sp, :].real
                        + gi[:, :, sp, :].imag * gj[:, :, sp, :].imag
                        for sp in range(ns)
                    )
                else:
                    prod = sum(gi[:, :, sp, :] * gj[:, :, sp, :] for sp in range(ns))
                delta = jnp.einsum("per,pbr->eb", p_r, prod)
                return val_acc + delta, None

            val_out, _ = lax.scan(
                _ch_step, jnp.zeros((2, bw), dtype=jnp.float64),
                (tg_chunks, i_chunks, j_chunks, live_p),
            )
            return None, val_out

        _, out_steps = lax.scan(_step, None, (psi_tiles, eps_tiles, k_of_step))
        loc_b = jnp.transpose(out_steps.reshape(k_c, n_bchunks, 2, bw), (1, 3, 2, 0)).reshape(
            n_bchunks * bw, 2, k_c)[:nb_loc]
        all_b = lax.all_gather(loc_b, ("x", "y"), axis=0, tiled=True)
        return jnp.transpose(all_b[:int(n_req)], (1, 2, 0))             # (2, k_c, n_req)

    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(
            P(("x", "y"), None, None, None), _G_TABLES_SPEC,
            band_sphere_spec(), P(), P(), P(None, ("x", "y")), _ham_specs_for_mode(proj_mode),
        ),
        out_specs=P(), check_vma=False,
    ))


# ---------------------------------------------------------------------------
# OrbitalBlocks: direct band_sphere_spec() execution (0 host bytes parked!)
# ---------------------------------------------------------------------------

def _try_peek_retained_psi_g(
    wfn,
    *,
    n_req: int,
    n_k: int,
    nspinor: int,
    ngkmax: int,
    k_spec,
    k_vecs: np.ndarray,
    index: np.ndarray,
    mesh: Mesh,
):
    """Path A: non-destructively reuse Stage 1's retained ``psi_G`` directly on ``band_sphere_spec()``."""
    from common.collectives import device_put_process_local
    from common.host_spill import safe_delete
    from common.wfn_layout import band_sphere_spec
    from runtime.padding import padded_axis
    from .hartree import peek_retained_occupied_psi_G, trim_retained_psi_G

    if wfn is None or not isinstance(mesh, Mesh):
        return None
    want_spec = band_sphere_spec()
    multi = int(mesh.size) > 1
    retained = peek_retained_occupied_psi_G(
        wfn_path=wfn,
        min_nb=int(n_req),
        k_spec=k_spec,
        n_k=int(n_k),
        mesh=(mesh if multi else None),
        nspinor=int(nspinor),
        ngkmax=int(ngkmax),
        expected_spec=(want_spec if multi else None),
    )
    if retained is None:
        return None
    psi_ret, nb_ret, k_dom_ret = retained
    keep_ret = False
    try:
        sh = getattr(psi_ret, "sharding", None)
        mesh_ok = (int(mesh.size) == 1) or (
            getattr(sh, "mesh", None) == mesh and getattr(sh, "spec", None) == want_spec
        )
        shape_ok = (
            int(nb_ret) >= int(n_req)
            and int(psi_ret.shape[2]) == int(nspinor)
            and int(psi_ret.shape[3]) == int(ngkmax)
        )
        k_match = False
        k_rows = None
        if mesh_ok and shape_ok:
            if k_spec == k_dom_ret and int(psi_ret.shape[0]) == int(n_k):
                k_match = True
            elif k_dom_ret == "ibz" and getattr(k_spec, "rows", None) is not None:
                cand = np.asarray(k_spec.rows, dtype=np.int32)
                if int(cand.size) == int(n_k) and (
                    int(cand.size) == 0 or int(cand.max()) < int(psi_ret.shape[0])
                ):
                    k_rows = cand
                    k_match = True
            elif (k_dom_ret == "ibz" and k_spec == "full_bz"
                  and int(n_k) == 1 and int(psi_ret.shape[0]) == 1):
                if (np.allclose(k_vecs, np.asarray(wfn.kvecs(k="ibz"), float), atol=1.0e-12)
                        and np.array_equal(index, np.asarray(wfn.box_index(k="ibz"), np.int32))):
                    k_match = True
        if not k_match:
            return None
        nb_pad = int(padded_axis(int(n_req), int(mesh.size), name="band_tail.bands").carrier)
        if k_rows is None and int(psi_ret.shape[1]) == nb_pad and int(nb_ret) == int(n_req):
            if getattr(sh, "mesh", None) == mesh and getattr(sh, "spec", None) == want_spec:
                keep_ret = True
                return psi_ret
        k_rows_dev = (
            None if k_rows is None
            else device_put_process_local(k_rows, NamedSharding(mesh, P()))
        )
        try:
            return trim_retained_psi_G(
                psi_ret, k_rows_dev, nb_load=int(n_req), nb_pad=nb_pad, mesh=mesh)
        finally:
            if k_rows_dev is not None:
                safe_delete(k_rows_dev)
    finally:
        if not keep_ret:
            safe_delete(psi_ret)


def _load_wfn_band_sharded(wfn, *, n_req: int, k_spec, mesh: Mesh, n_k_expected: int | None = None):
    """Load ``(n_k, nb_pad, ns, ngkmax)`` directly onto ``band_sphere_spec()`` (collective or mock)."""
    from common.collectives import device_put_process_local
    from common.wfn_layout import band_sphere_spec
    from runtime.padding import padded_axis

    sh = NamedSharding(mesh, band_sphere_spec())
    nb_pad = int(padded_axis(int(n_req), int(mesh.size), name="band_tail.bands").carrier)
    if callable(getattr(wfn, "load", None)):
        # Match WfnLoader's sharding contract: pass PartitionSpec when wfn._mesh matches, else NamedSharding.
        sh_arg = band_sphere_spec() if getattr(wfn, "_mesh", None) == mesh else sh
        try:
            psi = wfn.load(bands=(0, int(n_req)), k=k_spec, sharding=sh_arg, pad_to=nb_pad)
        except TypeError:
            psi = wfn.load(bands=(0, int(n_req)), k=k_spec, sharding=sh_arg)
        if int(psi.shape[1]) < nb_pad or getattr(psi, "sharding", None) != sh:
            raw_np = np.asarray(psi, dtype=np.complex128)
            if int(raw_np.shape[1]) < nb_pad:
                raw_np = np.pad(raw_np, ((0, 0), (0, nb_pad - int(raw_np.shape[1])), (0, 0), (0, 0)))
            return device_put_process_local(np.ascontiguousarray(raw_np), sh)
        return psi

    # Mock WFN fallback for unit tests lacking collective .load(): load_process_local -> band_sphere_spec().
    k_rows_attr = getattr(k_spec, "rows", None)
    if k_rows_attr is not None:
        k_arg = k_spec
    elif k_spec == "ibz":
        from wfn_loader import IBZRows
        nk_loc = int(n_k_expected) if n_k_expected is not None else int(np.asarray(wfn.kvecs(k="ibz")).shape[0])
        k_arg = IBZRows(tuple(range(nk_loc)))
    elif k_spec == "full_bz":
        nk_loc = int(n_k_expected) if n_k_expected is not None else int(np.asarray(wfn.kvecs(k="full_bz")).shape[0])
        k_arg = list(range(nk_loc))
    else:
        k_arg = k_spec
    raw = np.asarray(
        wfn.load_process_local(bands=(0, int(n_req)), k=k_arg, as_numpy=True),
        dtype=np.complex128,
    )
    nb_pad = int(padded_axis(int(n_req), int(mesh.size), name="band_tail.bands").carrier)
    if int(raw.shape[1]) < nb_pad:
        raw = np.pad(raw, ((0, 0), (0, nb_pad - int(raw.shape[1])), (0, 0), (0, 0)))
    return device_put_process_local(np.ascontiguousarray(raw), sh)


@dataclass
class OrbitalBlocks:
    """Band-tail orbital metadata and direct ``band_sphere_spec()`` execution engine.

    Holds **0 host orbital bytes** in production (``own == []``).  ``slot`` runs over
    ``p_band * n_k * n_bchunks * width`` places in deterministic ``(r, k, c, j)`` order:
    ``slot = ((r * n_k + k) * n_bchunks + c) * width + j``, with ``band_of[slot] = -1`` on pad.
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
    own: list = field(default_factory=list)      # legacy synthetic-test hook; always [] in production!
    plan: object = None
    wfn: object = field(default=None, repr=False)
    k_spec: object = field(default="full_bz", repr=False)
    n_bands: int = 0
    nb_pad: int = 0
    nb_loc: int = 0
    n_bchunks: int = 0
    nspinor: int = 1
    _compact_index: np.ndarray | None = field(default=None, repr=False)
    _real_gamma_ok: bool | None = field(default=None, repr=False)
    _psi_G: jax.Array | None = field(default=None, repr=False)
    _psi_G_n_bands: int = field(default=0, repr=False)
    _dev_compact_index_2d: jax.Array | None = field(default=None, repr=False)
    _dev_k_crys_2d: jax.Array | None = field(default=None, repr=False)

    def __post_init__(self):
        from common.fft_helpers import SphereBoxPlan
        if self.plan is None:
            self.plan = SphereBoxPlan.from_box_index(self.index, self.grid) or SphereBoxPlan.full(
                self.grid)
        if self._compact_index is None:
            self._compact_index = self.plan.compact_box_index_np(self.index)
        if self.n_bands <= 0:
            self.n_bands = int(self.energy.shape[1])
        p_sz = int(self.mesh.size) if isinstance(self.mesh, Mesh) else 1
        if self.nb_pad <= 0:
            self.nb_pad = max(p_sz, -(-self.n_bands // p_sz) * p_sz)
        if self.nb_loc <= 0:
            self.nb_loc = self.nb_pad // p_sz
        if self.n_bchunks <= 0:
            self.n_bchunks = max(1, -(-self.nb_loc // max(1, int(self.width))))

    def release_device_cache(self) -> None:
        """Delete cached device ``_psi_G``, stacked 2D ``_dev_compact_index_2d``, and ``_dev_k_crys_2d``."""
        from common.host_spill import safe_delete
        safe_delete(self._psi_G, self._dev_compact_index_2d, self._dev_k_crys_2d)
        self._psi_G = None
        self._psi_G_n_bands = 0
        self._dev_compact_index_2d = None
        self._dev_k_crys_2d = None

    def _ensure_index_and_k_dev(self) -> tuple[jax.Array, jax.Array]:
        """Single stacked 2D ``compact_index_dev (n_k, n_G)`` and ``k_crys_dev (n_k, 3)`` replicated on mesh."""
        from common.collectives import device_put_process_local
        rep = NamedSharding(self.mesh, P())
        if self._dev_compact_index_2d is None or self._dev_compact_index_2d.is_deleted():
            box_dev_fn = getattr(self.wfn, "box_index_dev", None) if self.wfn is not None else None
            if callable(box_dev_fn) and hasattr(self.plan, "compact_box_index_dev"):
                raw_dev = box_dev_fn(k=self.k_spec, mesh=self.mesh)
                self._dev_compact_index_2d = self.plan.compact_box_index_dev(raw_dev)
            else:
                self._dev_compact_index_2d = device_put_process_local(
                    np.ascontiguousarray(self._compact_index, dtype=np.int32), rep)
        if self._dev_k_crys_2d is None or self._dev_k_crys_2d.is_deleted():
            self._dev_k_crys_2d = device_put_process_local(
                np.ascontiguousarray(self.k_crys, dtype=np.float64), rep)
        return self._dev_compact_index_2d, self._dev_k_crys_2d

    def _own_list_to_band_sharded_psi(self, n_req: int) -> jax.Array:
        """Legacy synthetic-test bridge: pack manually-set ``self.own`` into ``band_sphere_spec()``."""
        from common.collectives import device_put_process_local
        from common.wfn_layout import band_sphere_spec
        from runtime.padding import padded_axis

        n_k = int(self.k_crys.shape[0])
        ns = int(self.own[0][1].shape[1]) if self.own else int(self.nspinor)
        ngk = int(self.index.shape[1])
        nb_pad = int(padded_axis(int(n_req), int(self.mesh.size), name="band_tail.bands").carrier)
        full = np.zeros((n_k, nb_pad, ns, ngk), dtype=np.complex128)
        for step, (k_i, coeff) in enumerate(self.own):
            sl = self.own_slots(step)
            c_arr = np.asarray(coeff, dtype=np.complex128)
            for j, b_id in enumerate(self.band_of[sl]):
                if 0 <= int(b_id) < int(n_req):
                    full[int(k_i), int(b_id)] = c_arr[j]
        return device_put_process_local(full, NamedSharding(self.mesh, band_sphere_spec()))

    def k_chunk_size(self, n_req: int | None = None, *, room_bytes: int | None = None) -> int:
        """Number of k-points to hold resident at once via :func:`gw.hartree.hartree_k_chunk_size`."""
        from .hartree import hartree_k_chunk_size
        n_k = int(self.k_crys.shape[0])
        if n_k <= 1 or not isinstance(self.mesh, Mesh):
            return max(1, n_k)
        nb = self.n_bands if n_req is None else int(n_req)
        agreed = room_bytes
        if agreed is None:
            try:
                from lxkit import memory
                from runtime.aot_memory import agreed_chunks
                agreed = int(agreed_chunks(int(memory.room(bucketed=False)))[0])
            except Exception:
                agreed = None
        return hartree_k_chunk_size(
            nk_irr=n_k, nb_load=nb, ns=int(self.nspinor),
            ngkmax=int(self.index.shape[1]), mesh=self.mesh, agreed_room=agreed,
        )

    def acquire_resident_psi_g(
        self,
        n_req: int | None = None,
        *,
        keep_cached: bool = True,
    ) -> tuple[jax.Array, bool]:
        """Acquire full-``n_k`` band-sharded ``psi_G`` (Path A retained -> Path B collective load).

        Returns ``(psi_G, caller_owns)`` where ``caller_owns=False`` if ``psi_G`` is cached on
        ``self._psi_G``.
        """
        from runtime.padding import padded_axis
        from .hartree import trim_retained_psi_G

        n_b = self.n_bands if n_req is None else int(n_req)
        n_k = int(self.k_crys.shape[0])
        ngk = int(self.index.shape[1])
        nb_pad = int(padded_axis(n_b, int(self.mesh.size), name="band_tail.bands").carrier)

        # 0. Already cached resident psi_G (shared across rho_from_wfns -> tables).
        if self._psi_G is not None and not self._psi_G.is_deleted() and self._psi_G_n_bands >= n_b:
            if self._psi_G_n_bands == n_b and int(self._psi_G.shape[1]) == nb_pad:
                return self._psi_G, False
            trimmed = trim_retained_psi_G(
                self._psi_G, None, nb_load=n_b, nb_pad=nb_pad, mesh=self.mesh)
            return trimmed, True

        # Legacy synthetic unit-test fallback (wfn=None with manually populated self.own).
        if self.wfn is None and self.own:
            psi_g = self._own_list_to_band_sharded_psi(n_b)
            if keep_cached:
                self._psi_G = psi_g
                self._psi_G_n_bands = n_b
                return psi_g, False
            return psi_g, True

        # Path A: non-destructive peek of Stage 1's host-retained psi_G (0 disk reads!).
        psi_ret = _try_peek_retained_psi_g(
            self.wfn, n_req=n_b, n_k=n_k, nspinor=int(self.nspinor), ngkmax=ngk,
            k_spec=self.k_spec, k_vecs=self.k_crys, index=self.index, mesh=self.mesh,
        )
        if psi_ret is not None:
            if keep_cached:
                self._psi_G = psi_ret
                self._psi_G_n_bands = n_b
                return psi_ret, False
            return psi_ret, True

        # Path B: collective band-sharded WFN load directly on device.
        psi_g = _load_wfn_band_sharded(
            self.wfn, n_req=n_b, k_spec=self.k_spec, mesh=self.mesh, n_k_expected=n_k)
        if keep_cached:
            self._psi_G = psi_g
            self._psi_G_n_bands = n_b
            return psi_g, False
        return psi_g, True

    def iter_psi_g_chunks(
        self,
        n_req: int | None = None,
        *,
        k_chunk: int | None = None,
        keep_resident: bool = False,
    ):
        """Yield ``(k0, k1, psi_G_chunk)`` on ``band_sphere_spec()``, freeing streamed chunks on exit."""
        from common.host_spill import safe_delete
        from .hartree import k_sub_spec

        n_b = self.n_bands if n_req is None else int(n_req)
        n_k = int(self.k_crys.shape[0])
        kc = self.k_chunk_size(n_b) if k_chunk is None else max(1, min(n_k, int(k_chunk)))

        # Path A/B: resident full-n_k (or already cached / synthetic self.own).
        if kc >= n_k or (self._psi_G is not None and not self._psi_G.is_deleted() and self._psi_G_n_bands >= n_b) or (self.wfn is None and self.own):
            psi_g, owned = self.acquire_resident_psi_g(n_b, keep_cached=keep_resident)
            try:
                if kc >= n_k:
                    yield 0, n_k, psi_g
                else:
                    for k0 in range(0, n_k, kc):
                        k1 = min(k0 + kc, n_k)
                        yield k0, k1, psi_g[k0:k1]
            finally:
                if owned:
                    safe_delete(psi_g)
            return

        # Path C: k-chunked collective streaming via hartree.k_sub_spec + wfn.load
        # (never restores full-n_k retained psi_G onto GPU HBM when kc < n_k streaming was chosen).
        for k0 in range(0, n_k, kc):
            k1 = min(k0 + kc, n_k)
            sub_spec = k_sub_spec(self.k_spec, k0, k1)
            psi_sub = _load_wfn_band_sharded(
                self.wfn, n_req=n_b, k_spec=sub_spec, mesh=self.mesh, n_k_expected=(k1 - k0))
            try:
                yield k0, k1, psi_sub
            finally:
                safe_delete(psi_sub)

    def _can_pair_real_gamma(
        self,
        ham: btm.Hamiltonian | None = None,
        *,
        psi_g_sample: jax.Array | None = None,
    ) -> bool:
        """Cross-rank agreed check for 2-for-1 real-orbital pairing at Gamma (``k = 0, ns = 1``)."""
        if self._real_gamma_ok is None:
            ok = False
            ns_eff = int(self.own[0][1].shape[1]) if (self.wfn is None and self.own) else int(self.nspinor)
            if (self.width >= 2
                    and self.k_crys.shape[0] == 1
                    and float(np.max(np.abs(self.k_crys))) < 1.0e-12
                    and ns_eff == 1):
                from common.gvec_fft_box import gvec_inversion_partner, has_nyquist_cells
                grid_t = tuple(int(x) for x in self.grid)
                n_r = grid_t[0] * grid_t[1] * grid_t[2]
                idx0 = np.asarray(self.index[0], dtype=np.int32)
                live_g = (idx0 >= 0) & (idx0 < n_r)
                g_live = idx0[live_g]
                if g_live.size > 0 and not has_nyquist_cells(g_live, grid_t):
                    inv_pos_live = gvec_inversion_partner(g_live, grid_t, require_complete=False)
                    live_slots = np.flatnonzero(live_g)
                    inv_full = np.arange(idx0.size, dtype=np.int32)
                    matched_full = np.zeros(idx0.size, dtype=bool)
                    m_live = inv_pos_live >= 0
                    inv_full[live_slots[m_live]] = live_slots[inv_pos_live[m_live]]
                    matched_full[live_slots[m_live]] = True
                    psi_chk = psi_g_sample
                    if psi_chk is None and self._psi_G is not None and not self._psi_G.is_deleted():
                        psi_chk = self._psi_G
                    if psi_chk is not None and isinstance(self.mesh, Mesh):
                        from common.collectives import device_put_process_local
                        rep = NamedSharding(self.mesh, P())
                        ok = bool(_gamma_reality_check_program(self.mesh)(
                            psi_chk,
                            device_put_process_local(live_g, rep),
                            device_put_process_local(inv_full, rep),
                            device_put_process_local(matched_full, rep),
                        ))
                    elif self.own:
                        peak = 0.0
                        max_odd = 0.0
                        for _, coeff in self.own:
                            c_live = np.asarray(coeff)[:, 0, live_g]
                            if c_live.size == 0:
                                continue
                            peak = max(peak, float(np.max(np.abs(c_live))))
                            if bool(m_live.any()):
                                diff = c_live[:, m_live] - np.conj(c_live[:, inv_pos_live[m_live]])
                                max_odd = max(max_odd, float(np.max(np.abs(diff))))
                            if not bool(m_live.all()):
                                max_odd = max(max_odd, float(np.max(np.abs(c_live[:, ~m_live]))))
                        ok = (peak <= 1.0e-30) or (max_odd <= 1.0e-10 * peak)
            self._real_gamma_ok = bool(ok)
        if not self._real_gamma_ok:
            return False
        if ham is not None and ham.projectors is not None:
            cached_real = getattr(ham.projectors, "couplings_is_real", None)
            if cached_real is not None:
                return bool(cached_real)
            coup = ham.projectors.coupling
            if jnp.iscomplexobj(coup):
                if isinstance(ham.projectors, ShardedProjectors):
                    return bool(_sharded_coupling_is_real_program(self.mesh)(coup))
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
        return np.where(self.band_of >= 0, values[..., self.k_of, np.maximum(self.band_of, 0)], 0.0)

    def from_slots(self, values):
        """The inverse of :meth:`per_slot`: ``(..., n_slots)`` to ``(..., n_k, n)``."""
        arr = np.asarray(values)
        out = np.zeros((*arr.shape[:-1], *self.energy.shape), dtype=arr.dtype)
        live = self.band_of >= 0
        out[..., self.k_of[live], self.band_of[live]] = arr[..., live]
        return out

    def tables(
        self,
        sets,
        ham: btm.Hamiltonian,
        *,
        n_at_padded: int | None = None,
        return_diag: bool = False,
        u_on_device: bool = False,
        nk_norm: int | None = None,
        g_grid=None,
        g_tables=None,
        k_chunk: int | None = None,
    ):
        """Tables of the orbital sets ``(set, n_k, n)`` and the values on the own atoms.

        Executes directly on ``band_sphere_spec()`` inside compiled ``shard_map`` + ``lax.scan``.
        When ``g_grid`` and ``g_tables`` are provided, transforms and reduces ``theta`` directly
        into G-sharded ``theta_G (n_2z_pad, n_sets, 5, 16)`` via ``ordered_psum_scatter`` (zero
        full-grid ``ordered_psum``!).  Otherwise returns replicated R-space ``theta``.
        """
        from common.collectives import device_put_process_local
        from common.host_spill import safe_delete
        from runtime.tiles import static_cap_bytes

        mesh = self.mesh
        p_sz = int(mesh.size)
        n_k = int(self.k_crys.shape[0])
        n_r = int(np.prod(self.grid))
        denom_k = n_k if nk_norm is None else int(nk_norm)
        sets_arr = np.asarray(sets, dtype=np.float64) / float(denom_k)
        n_sets = int(sets_arr.shape[0])
        nb_pad = int(self.nb_pad)
        nb_loc = int(self.nb_loc)
        bw = min(int(self.width), nb_loc)
        n_bchunks = max(1, -(-nb_loc // bw))
        has_at = n_at_padded is not None and ham.projectors is not None

        proj_mode, a_chunk = _proj_mode_and_chunk(ham, mesh)
        ham_t, _ = _pack_ham_for_shard_map(ham, mesh, proj_mode)
        idx_2d_dev, k_2d_dev = self._ensure_index_and_k_dev()

        # Pad energy and sets weights along band axis to nb_pad -> sharded P(None, ("x", "y")).
        eps_pad = np.zeros((n_k, nb_pad), dtype=np.float64)
        eps_pad[:, :self.n_bands] = self.energy
        w_pad = np.zeros((n_sets, n_k, nb_pad), dtype=np.float64)
        w_pad[:, :, :self.n_bands] = sets_arr
        eps_sh = device_put_process_local(eps_pad, NamedSharding(mesh, P(None, ("x", "y"))))
        w_sh = device_put_process_local(w_pad, NamedSharding(mesh, P(None, None, ("x", "y"))))

        n_at_pad_mesh = 0
        if has_at:
            raw_at = (
                int(ham.projectors.index.shape[0])
                if isinstance(ham.projectors, ShardedProjectors)
                else max(int(n_at_padded), int(ham.projectors.index.shape[0]))
            )
            n_at_pad_mesh = max(p_sz, -(-raw_at // p_sz) * p_sz)
        n_own_mesh = n_at_pad_mesh // p_sz if has_at else 0

        acc = _empty_tables_carry_program(mesh, n_sets, n_r)()
        u_chunks_dev: list[jax.Array] = []
        u_host = None
        keep_u_dev = False
        pair_real: bool | None = None
        scan_fn = None

        try:
            for k0, k1, psi_sub in self.iter_psi_g_chunks(self.n_bands, k_chunk=k_chunk, keep_resident=False):
                if pair_real is None:
                    pair_real = self._can_pair_real_gamma(ham, psi_g_sample=psi_sub if n_k == 1 else None)
                    scan_fn = _tables_chunk_scan_program(
                        mesh, self.plan, n_sets, n_bchunks, bw, nb_loc,
                        has_at, n_at_pad_mesh, proj_mode, a_chunk, pair_real,
                    )
                    if has_at and u_on_device:
                        n_slots_tot = p_sz * n_k * n_bchunks * bw
                        n_s_u = int(ham.projectors.index.shape[1])
                        elem_b = 8 if pair_real else 16
                        total_u_bytes = n_own_mesh * 2 * n_slots_tot * int(psi_sub.shape[2]) * n_s_u * elem_b
                        dev_u_cap = min(int(static_cap_bytes(0.08, default=512 << 20)), 1 << 30)
                        keep_u_dev = (total_u_bytes <= dev_u_cap)
                acc, u_sub = scan_fn(
                    acc, psi_sub, idx_2d_dev[k0:k1], k_2d_dev[k0:k1],
                    eps_sh[k0:k1], w_sh[:, k0:k1], ham_t, None,
                )
                if has_at:
                    if keep_u_dev:
                        u_chunks_dev.append(u_sub)
                    else:
                        u_part_np = _extract_own_u_np(u_sub, mesh, int(n_at_padded))
                        safe_delete(u_sub)
                        if k0 == 0 and k1 == n_k:
                            u_host = u_part_np.reshape(
                                u_part_np.shape[0], 2, -1, u_part_np.shape[4], u_part_np.shape[5])
                        else:
                            if u_host is None:
                                u_host = np.empty(
                                    (u_part_np.shape[0], 2, p_sz, n_k * n_bchunks * bw,
                                     u_part_np.shape[4], u_part_np.shape[5]),
                                    dtype=u_part_np.dtype,
                                )
                            u_host[:, :, :, k0 * n_bchunks * bw:k1 * n_bchunks * bw] = u_part_np
        finally:
            safe_delete(eps_sh, w_sh)

        # Finalize u into shape (own_atoms, 2, n_slots, ns, n_s) matching _Share.of(n_atoms, mesh).
        u_out = None
        if has_at:
            if keep_u_dev:
                if len(u_chunks_dev) == 1:
                    u_cat = u_chunks_dev[0]
                else:
                    u_cat = jnp.concatenate(u_chunks_dev, axis=3)
                    safe_delete(*u_chunks_dev)
                u_out = _extract_own_u_dev(u_cat, mesh, int(n_at_padded))
            elif u_host is not None:
                u_out = u_host.reshape(u_host.shape[0], 2, -1, u_host.shape[-2], u_host.shape[-1])

        # Reduce theta (either directly to G-sharded theta_G or replicated R-space theta).
        if g_grid is not None and g_tables is not None:
            theta_out, scalars_dev = _reduce_tables_to_g_program(mesh, g_grid, n_sets)(acc, g_tables)
        else:
            theta_out, scalars_dev = _reduce_tables_rbox_program(mesh)(acc)
        safe_delete(*acc)
        scalars = np.asarray(scalars_dev)
        safe_delete(scalars_dev)
        if return_diag:
            return theta_out, scalars[0], u_out, scalars[1], scalars[2]
        return theta_out, scalars[0], u_out

    def values(
        self,
        pull,
        ham: btm.Hamiltonian,
        *,
        n_bands: int | None = None,
        k_chunk: int | None = None,
    ) -> np.ndarray:
        """:func:`band_tail_moments.table_values` of every orbital: ``(e, n_k, n_req)``."""
        from common.collectives import device_put_process_local, put_local_device_shards
        from common.host_spill import safe_delete
        from runtime.padding import padded_axis

        mesh = self.mesh
        p_sz = int(mesh.size)
        n_k = int(self.k_crys.shape[0])
        n_req = self.n_bands if n_bands is None else min(int(n_bands), self.n_bands)
        nb_pad = int(padded_axis(n_req, p_sz, name="band_tail.bands").carrier)
        nb_loc = nb_pad // p_sz
        bw = min(int(self.width), nb_loc)
        n_bchunks = max(1, -(-nb_loc // bw))

        rep = NamedSharding(mesh, P())
        if isinstance(pull, jax.Array) and getattr(getattr(pull, "sharding", None), "mesh", None) == mesh and getattr(getattr(pull, "sharding", None), "spec", None) == P():
            pull_rep, owns_pull = pull, False
        elif isinstance(pull, jax.Array) and len(mesh.local_devices) == 1:
            pull_rep, owns_pull = put_local_device_shards(pull.shape, rep, [(mesh.local_devices[0], pull)]), False
        else:
            pull_rep, owns_pull = device_put_process_local(np.asarray(pull, dtype=np.float64), rep), True

        proj_mode, a_chunk = _proj_mode_and_chunk(ham, mesh)
        ham_t, _ = _pack_ham_for_shard_map(ham, mesh, proj_mode)
        idx_2d_dev, k_2d_dev = self._ensure_index_and_k_dev()
        eps_pad = np.zeros((n_k, nb_pad), dtype=np.float64)
        eps_pad[:, :n_req] = self.energy[:, :n_req]
        eps_sh = device_put_process_local(eps_pad, NamedSharding(mesh, P(None, ("x", "y"))))

        out_parts: list[np.ndarray] = []
        pair_real: bool | None = None
        val_fn = None
        try:
            for k0, k1, psi_sub in self.iter_psi_g_chunks(n_req, k_chunk=k_chunk, keep_resident=False):
                if pair_real is None:
                    pair_real = self._can_pair_real_gamma(ham, psi_g_sample=psi_sub if n_k == 1 else None)
                    val_fn = _values_rbox_scan_program(
                        mesh, self.plan, n_bchunks, bw, nb_loc, n_req,
                        proj_mode, a_chunk, pair_real,
                    )
                res_k = val_fn(pull_rep, psi_sub, idx_2d_dev[k0:k1], k_2d_dev[k0:k1], eps_sh[k0:k1], ham_t)
                out_parts.append(np.asarray(res_k))
                safe_delete(res_k)
        finally:
            safe_delete(eps_sh)
            if owns_pull:
                safe_delete(pull_rep)
        return out_parts[0] if len(out_parts) == 1 else np.concatenate(out_parts, axis=1)

    def values_from_g(
        self,
        table_eval_g: jax.Array,
        g_grid,
        g_tables,
        ham: btm.Hamiltonian,
        *,
        n_bands: int | None = None,
        ch_chunk: int = 8,
        k_chunk: int | None = None,
    ) -> np.ndarray:
        """Stream sharded ``table_eval_G (n_2z_pad, 2, 5, 16)`` in ``<= ch_chunk`` channels -> ``(2, n_k, n_req)``."""
        from common.collectives import device_put_process_local
        from common.host_spill import safe_delete
        from runtime.padding import padded_axis

        mesh = self.mesh
        p_sz = int(mesh.size)
        n_k = int(self.k_crys.shape[0])
        n_req = self.n_bands if n_bands is None else min(int(n_bands), self.n_bands)
        nb_pad = int(padded_axis(n_req, p_sz, name="band_tail.bands").carrier)
        nb_loc = nb_pad // p_sz
        bw = min(int(self.width), nb_loc)
        n_bchunks = max(1, -(-nb_loc // bw))
        pairs_per_chunk = max(1, int(ch_chunk) // 2)

        proj_mode, a_chunk = _proj_mode_and_chunk(ham, mesh)
        ham_t, _ = _pack_ham_for_shard_map(ham, mesh, proj_mode)
        idx_2d_dev, k_2d_dev = self._ensure_index_and_k_dev()
        eps_pad = np.zeros((n_k, nb_pad), dtype=np.float64)
        eps_pad[:, :n_req] = self.energy[:, :n_req]
        eps_sh = device_put_process_local(eps_pad, NamedSharding(mesh, P(None, ("x", "y"))))

        out_parts: list[np.ndarray] = []
        pair_real: bool | None = None
        val_fn = None
        try:
            for k0, k1, psi_sub in self.iter_psi_g_chunks(n_req, k_chunk=k_chunk, keep_resident=False):
                if pair_real is None:
                    pair_real = self._can_pair_real_gamma(ham, psi_g_sample=psi_sub if n_k == 1 else None)
                    val_fn = _values_from_g_scan_program(
                        mesh, self.plan, g_grid, n_bchunks, bw, nb_loc, n_req,
                        proj_mode, a_chunk, pair_real, pairs_per_chunk,
                    )
                res_k = val_fn(
                    table_eval_g, g_tables, psi_sub, idx_2d_dev[k0:k1], k_2d_dev[k0:k1],
                    eps_sh[k0:k1], ham_t,
                )
                out_parts.append(np.asarray(res_k))
                safe_delete(res_k)
        finally:
            safe_delete(eps_sh)
        return out_parts[0] if len(out_parts) == 1 else np.concatenate(out_parts, axis=1)


def _extract_own_u_np(u_sharded: jax.Array, mesh: Mesh, n_at_padded_proc: int) -> np.ndarray:
    """Extract this process's ``u`` slice as NumPy ``(own_at_proc, 2, P, slots_per_rank, ns, n_s)``."""
    if len(mesh.local_devices) == 1:
        return np.asarray(u_sharded.addressable_data(0))
    # Single-process multi-device (cpu_mesh_2x2): gather all local devices' atom shards and slice to process share.
    parts = [np.asarray(s.data) for s in u_sharded.addressable_shards]
    return np.concatenate(parts, axis=0)[:int(n_at_padded_proc)]


def _extract_own_u_dev(u_sharded: jax.Array, mesh: Mesh, n_at_padded_proc: int) -> jax.Array:
    """Extract this process's ``u`` slice on device as ``(own_at_proc, 2, n_slots, ns, n_s)``."""
    from common.host_spill import safe_delete
    if len(mesh.local_devices) == 1:
        raw = u_sharded.addressable_data(0)
        return raw.reshape(int(raw.shape[0]), 2, -1, int(raw.shape[4]), int(raw.shape[5]))
    # Single-process multi-device (cpu_mesh_2x2): concatenate local shards cleanly (avoid subscripting .data).
    full_np = _extract_own_u_np(u_sharded, mesh, n_at_padded_proc)
    safe_delete(u_sharded)
    return jnp.asarray(full_np.reshape(full_np.shape[0], 2, -1, full_np.shape[4], full_np.shape[5]))


def load_orbital_blocks(
    wfn,
    energy,
    *,
    mesh,
    grid,
    per_orbital_bytes: float,
    cap_bytes: float | None = None,
    k_spec="full_bz",
    k_crys=None,
) -> OrbitalBlocks:
    """Prepare direct ``band_sphere_spec()`` :class:`OrbitalBlocks` for the lowest ``energy.shape[1]`` bands.

    Parks **0 host orbital bytes** (``own == []``).  Sets ``width`` (bands per scan tile) alike on
    every rank and builds deterministic ``(k_of, band_of)`` slot tables matching ``band_sphere_spec()``.
    """
    from runtime.tiles import TILE_BYTES, static_cap_bytes, tile_units

    energy_arr = np.asarray(energy, dtype=np.float64)
    n_k, n = int(energy_arr.shape[0]), int(energy_arr.shape[1])
    p_band = int(mesh.size)
    cap = float(static_cap_bytes(0.08, default=int(TILE_BYTES))
                if cap_bytes is None else cap_bytes)
    nb_pad = max(p_band, -(-n // p_band) * p_band)
    nb_loc = nb_pad // p_band
    # Cap width by nb_loc (and ceil(n_k * n / p_band)) so Gamma-only supercells utilize all GPUs.
    width = min(
        _WIDTH,
        tile_units(per_orbital_bytes, n, cap_bytes=cap),
        max(1, -(-(n_k * n) // p_band)),
        nb_loc,
    )
    n_bchunks = max(1, -(-nb_loc // width))
    steps = n_k * n_bchunks

    r_g, k_g, c_g, j_g = np.meshgrid(
        np.arange(p_band, dtype=np.int32),
        np.arange(n_k, dtype=np.int32),
        np.arange(n_bchunks, dtype=np.int32),
        np.arange(width, dtype=np.int32),
        indexing="ij",
    )
    loc_b = c_g * width + j_g
    g_band = r_g * nb_loc + loc_b
    k_of = k_g.ravel()
    band_of = np.where((loc_b < nb_loc) & (g_band < n), g_band, -1).ravel()

    index = np.asarray(wfn.box_index(k=k_spec), dtype=np.int32)
    k_vecs = np.asarray(wfn.kvecs(k=k_spec) if k_crys is None else k_crys, dtype=np.float64)
    return OrbitalBlocks(
        mesh=mesh,
        grid=tuple(int(x) for x in grid),
        k_crys=k_vecs,
        energy=energy_arr,
        index=index,
        width=int(width),
        steps=int(steps),
        k_of=k_of,
        band_of=band_of,
        own=[],
        wfn=wfn,
        k_spec=k_spec,
        n_bands=n,
        nb_pad=nb_pad,
        nb_loc=nb_loc,
        n_bchunks=n_bchunks,
        nspinor=int(getattr(wfn, "nspinor", 1)),
    )
