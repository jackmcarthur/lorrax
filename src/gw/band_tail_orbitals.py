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
from .wave_rows import pad_leading_to_mesh

_RANKS = P(("x", "y"))
_AT_SHARD_1D = P(("x", "y"),)
_AT_SHARD_2D = P(("x", "y"), None)
_AT_SHARD_3D = P(("x", "y"), None, None)
_AT_SHARD_5D = P(("x", "y"), None, None, None, None)
_WIDTH = 16                             # bands per scan tile at most
#: Floor/test-hook (bytes) below which sharded projector ``beta`` is gathered once per scan instead of chunk-streamed.
_PROJ_HOIST_CAP_BYTES = 256 << 20
_PROJ_HOIST_MAX_BYTES = 4 << 30
#: Maximum byte size of replicated ``cover`` table ``(n_r, m_cov)`` int32 for gather-only V_NL spread.
_COVER_MAX_BYTES = 512 << 20


def _proj_hoist_cap_bytes() -> int:
    """Budget-scaled sharded-projector hoist cap (honors monkeypatched ``_PROJ_HOIST_CAP_BYTES``).

    Above it the projectors go around the ranks for every block of orbitals and are added atom by atom: ten times slower.
    """
    raw = int(_PROJ_HOIST_CAP_BYTES)
    if raw < (256 << 20):
        return max(1, raw)
    from runtime.tiles import static_cap_bytes
    return int(static_cap_bytes(0.05, floor=raw, ceil=int(_PROJ_HOIST_MAX_BYTES)))


def build_projector_cover(index, counts, n_r: int, *, max_bytes: int = _COVER_MAX_BYTES) -> np.ndarray | None:
    """Build :func:`btm.cover_table` when ``4 * m_cov * n_r <= max_bytes``, else ``None``."""
    idx = np.asarray(index, dtype=np.int32)
    cnt = np.asarray(counts, dtype=np.int32)
    n_r_i = int(n_r)
    if idx.ndim != 2 or idx.shape[0] == 0 or idx.shape[1] == 0 or n_r_i <= 0:
        return None
    live = np.arange(idx.shape[1], dtype=np.int32)[None, :] < cnt[:, None]
    pts = idx[live]
    m_cov = 1 if pts.size == 0 else int(np.bincount(pts, minlength=n_r_i).max())
    if 4 * max(1, m_cov) * n_r_i > int(max_bytes):
        return None
    return btm.cover_table(idx, cnt, n_r_i)


@partial(jax.tree_util.register_dataclass,
         data_fields=("index", "position", "beta", "coupling", "counts", "cover"),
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
    cover: jax.Array | None = None      # optional (n_r, m_cov) int32, P(), for gather-only V_NL spread


_pad_leading_np = pad_leading_to_mesh


def sharded_projectors_from_host(
    index_all, pos_all, beta_all, coup_all, counts_all, *,
    mesh: Mesh, couplings_is_real: bool | None = None, n_r: int | None = None,
) -> ShardedProjectors:
    """Place atom projectors sharded ``O(N_at / P)`` across ``mesh`` from host arrays."""
    from common.collectives import device_put_process_local

    p_sz = int(mesh.size)
    idx_np = np.asarray(index_all, dtype=np.int32)
    n_atoms = int(idx_np.shape[0])
    coup_np = np.asarray(coup_all, dtype=np.complex128)[:n_atoms]
    if couplings_is_real is None:
        c_max = float(np.max(np.abs(coup_np))) if coup_np.size else 0.0
        couplings_is_real = c_max == 0.0 or float(np.max(np.abs(coup_np.imag))) <= 1.0e-12 * c_max

    idx_pad = pad_leading_to_mesh(idx_np[:n_atoms], p_sz, 0)
    cnt_pad = pad_leading_to_mesh(np.asarray(counts_all, dtype=np.int32)[:n_atoms], p_sz, 0)
    cov_dev = None
    if n_r is not None:
        cov_np = build_projector_cover(idx_pad, cnt_pad, int(n_r))
        if cov_np is not None:
            cov_dev = device_put_process_local(cov_np, NamedSharding(mesh, P()))

    def _put(arr, dtype, pad_val, spec):
        return device_put_process_local(
            pad_leading_to_mesh(np.asarray(arr, dtype=dtype)[:n_atoms], p_sz, pad_val),
            NamedSharding(mesh, spec),
        )

    return ShardedProjectors(
        index=device_put_process_local(idx_pad, NamedSharding(mesh, _AT_SHARD_2D)),
        position=_put(pos_all, np.float64, 0.0, _AT_SHARD_3D),
        beta=_put(beta_all, np.float64, 0.0, _AT_SHARD_3D),
        coupling=_put(coup_np, np.complex128, 0.0, _AT_SHARD_5D),
        counts=device_put_process_local(cnt_pad, NamedSharding(mesh, _AT_SHARD_1D)),
        n_atoms=n_atoms,
        couplings_is_real=bool(couplings_is_real),
        cover=cov_dev,
    )


def sharded_projectors_from_own(
    index_own, pos_own, beta_own_dev, coup_own, counts_own, *,
    n_atoms: int, mesh: Mesh, couplings_is_real: bool | None = None,
) -> ShardedProjectors:
    """Construct :class:`ShardedProjectors` directly from each process's own ``n_own`` atoms (0 beta gather!)."""
    from common.collectives import put_local_device_shards

    local_devs = list(mesh.local_devices)
    n_at = int(n_atoms)
    if len(local_devs) > 1:
        # Single-process multi-device (e.g. cpu_mesh_2x2): index_own holds all n_atoms -> pad & shard.
        return sharded_projectors_from_host(
            np.asarray(index_own, dtype=np.int32)[:n_at], pos_own, beta_own_dev, coup_own, counts_own,
            mesh=mesh, couplings_is_real=couplings_is_real,
        )
    # Multi-process / 1-device-per-process: zero-copy wrap of beta_own_dev into P(("x","y"), ...)!
    g_at, dev = int(beta_own_dev.shape[0]) * int(mesh.size), local_devs[0]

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


def process_world(mesh) -> int:
    """Number of host processes spanning ``mesh`` (1 on single-process multi-device meshes)."""
    local = getattr(mesh, "local_devices", None)
    return max(1, int(mesh.size) // max(1, len(local) if local is not None else 1))


# ---------------------------------------------------------------------------
# Sharded-projector orbital_functions (zero replicated beta on P > 1)
# ---------------------------------------------------------------------------

def _spread_linear(val, cover, idx_g, cnt_g):
    """Vectorized ``btm.spread`` with gather-only exact transpose (0 scatter-adds, 0 ``lax.scan``).

    Exact for real and complex dtypes, arbitrary leading batch dims, and overlapping atom spheres
    (``m_cov >= 2``), and safe under nested ``jax.jvp`` over ``jax.vjp``.
    """
    def _fwd(res, x):
        cov, _, _ = res
        return btm.spread(x, cov)

    def _trans(res, ct):
        _, idx, cnt = res
        s_arange = jnp.arange(int(idx.shape[1]), dtype=jnp.int32)
        live = s_arange[None, :] < cnt[:, None]
        gathered = jnp.take(ct, idx, axis=-1, mode="fill", fill_value=0)
        return jnp.where(live, gathered, jnp.zeros((), dtype=ct.dtype))

    return jax.custom_derivatives.linear_call(_fwd, _trans, (cover, idx_g, cnt_g), val)


def _apply_vnl_gathered(psi_flat, k_crys, idx_g, pos_g, beta_g, coup_g, cnt_g, *,
                        n_r: int, real_gamma: bool, cover=None):
    """Apply nonlocal potential of ``(idx_g, pos_g, beta_g, coup_g, cnt_g)`` deterministically per atom."""
    nb, ns = int(psi_flat.shape[0]), int(psi_flat.shape[1])
    n_g_at, n_s = int(idx_g.shape[0]), int(idx_g.shape[1])
    s_arange = jnp.arange(n_s, dtype=jnp.int32)
    beta_eff = jnp.where(s_arange[None, None, :] < cnt_g[:, None, None], beta_g, 0.0)
    if real_gamma:
        on = jnp.einsum("astxy,ayr,ntar->nsax", coup_g.real, beta_eff, psi_flat[..., idx_g] / float(n_r))
        val = -jnp.einsum("nsax,axr->nsar", on, beta_eff)
        if cover is not None:
            return _spread_linear(val, cover, idx_g, cnt_g)
        a_sched = lax.optimization_barrier(jnp.arange(n_g_at, dtype=jnp.int32))

        def _add_r(buf, a_i):
            idx_a = jnp.where(s_arange < cnt_g[a_i], idx_g[a_i], jnp.int32(n_r))
            return buf.at[:, :, idx_a].add(val[:, :, a_i, :], mode="drop", unique_indices=True), None

        return lax.scan(_add_r, jnp.zeros((nb, ns, n_r), dtype=jnp.float64), a_sched)[0]

    phase = jnp.exp(2j * jnp.pi * jnp.einsum("asc,c->as", pos_g, k_crys))
    on = jnp.einsum("astxy,ayr,ntar->nsax", coup_g, beta_eff, psi_flat[..., idx_g] * phase / float(n_r))
    val = -jnp.einsum("nsax,axr->nsar", on, beta_eff) * jnp.conj(phase)
    if cover is not None:
        return _spread_linear(val, cover, idx_g, cnt_g)
    a_sched = lax.optimization_barrier(jnp.arange(n_g_at, dtype=jnp.int32))

    def _add_c(buf, a_i):
        idx_a = jnp.where(s_arange < cnt_g[a_i], idx_g[a_i], jnp.int32(n_r))
        v_a = val[:, :, a_i, :]
        return (
            buf[0].at[:, :, idx_a].add(v_a.real, mode="drop", unique_indices=True),
            buf[1].at[:, :, idx_a].add(v_a.imag, mode="drop", unique_indices=True),
        ), None

    z0 = jnp.zeros((nb, ns, n_r), dtype=jnp.float64)
    (p_re, p_im), _ = lax.scan(_add_c, (z0, z0), a_sched)
    return lax.complex(p_re, p_im)


def _apply_vnl_streamed(psi_flat, k_crys, proj_t, *, n_r: int, real_gamma: bool, a_chunk: int):
    """Stream sharded ``proj_t`` in bounded atom chunks across ``('x', 'y')``."""
    proj5 = proj_t[:5]
    n_own = int(proj5[0].shape[0])
    nb, ns = int(psi_flat.shape[0]), int(psi_flat.shape[1])
    chunk = min(n_own, max(1, int(a_chunk)))
    n_chunks = -(-n_own // chunk)
    pad = n_chunks * chunk - n_own

    def _chunkify(a, val):
        if pad > 0:
            a = jnp.pad(a, [(0, pad)] + [(0, 0)] * (a.ndim - 1), constant_values=val)
        return a.reshape(n_chunks, chunk, *a.shape[1:])

    chunks = tuple(_chunkify(a, v) for a, v in zip(proj5, (0, 0.0, 0.0, 0.0, 0)))

    def _step(p_acc, args):
        ic, pc, bc, cc, nc = args
        ag = lambda x: lax.all_gather(x, ("x", "y"), axis=0, tiled=True)
        dp = _apply_vnl_gathered(
            psi_flat, k_crys, ag(ic), None if real_gamma else ag(pc), ag(bc), ag(cc), ag(nc),
            n_r=n_r, real_gamma=real_gamma,
        )
        return p_acc + dp, None

    init = jnp.zeros((nb, ns, n_r), dtype=(jnp.float64 if real_gamma else jnp.complex128))
    return lax.scan(_step, init, chunks)[0]


def _resolve_sharded_vnl_inputs(proj_t, hoisted_proj, beta_own):
    """Bind optional explicit ``beta_own`` (sharded ``P(('x','y'), None, None)``) into ``proj_t`` or ``hoisted_proj``."""
    if beta_own is None:
        return proj_t, hoisted_proj
    if hoisted_proj is not None:
        if len(hoisted_proj) == 6:
            idx_g, pos_g, _, coup_g, cnt_g, cov = hoisted_proj
            beta_g = lax.all_gather(beta_own, ("x", "y"), axis=0, tiled=True)
            return proj_t, (idx_g, pos_g, beta_g, coup_g, cnt_g, cov)
        idx_g, pos_g, _, coup_g, cnt_g = hoisted_proj
        beta_g = lax.all_gather(beta_own, ("x", "y"), axis=0, tiled=True)
        return proj_t, (idx_g, pos_g, beta_g, coup_g, cnt_g)
    return (proj_t[0], proj_t[1], beta_own, proj_t[3], proj_t[4]), None


def _sharded_vnl_fn(proj_t, hoisted_proj, beta_own, k_crys, *, n_r: int, real_gamma: bool, a_chunk: int):
    """Build the sharded ``apply_vnl(psi_flat)`` closure for :func:`btm._orbital_phi_core` / ``_orbital_functions_core``."""
    proj_use, hoisted_use = _resolve_sharded_vnl_inputs(proj_t, hoisted_proj, beta_own)
    if hoisted_use is not None:
        if len(hoisted_use) == 6:
            idx_g, pos_g, beta_g, coup_g, cnt_g, cov = hoisted_use
        else:
            idx_g, pos_g, beta_g, coup_g, cnt_g = hoisted_use
            cov = None
        return lambda psi_flat: _apply_vnl_gathered(
            psi_flat, k_crys, idx_g, pos_g, beta_g, coup_g, cnt_g,
            n_r=n_r, real_gamma=real_gamma, cover=cov,
        )
    if proj_use is not None:
        return lambda psi_flat: _apply_vnl_streamed(
            psi_flat, k_crys, proj_use, n_r=n_r, real_gamma=real_gamma, a_chunk=a_chunk,
        )
    return None


def orbital_phi_sharded(
    coeff,
    index,
    k_crys,
    eps,
    g_cart,
    cart,
    v_scf,
    proj_t,
    *,
    plan=None,
    real_gamma: bool = False,
    a_chunk: int = 1,
    hoisted_proj=None,
    beta_own=None,
):
    """Compute ``[psi, (H - eps) psi]`` (shape ``(2, nb, ns, n_r)``) with only 2 pruned IFFTs."""
    apply_vnl = _sharded_vnl_fn(
        proj_t, hoisted_proj, beta_own, k_crys,
        n_r=int(np.prod(v_scf.shape)), real_gamma=real_gamma, a_chunk=a_chunk,
    )
    return btm._orbital_functions_core(
        coeff, index, k_crys, eps, g_cart, cart, v_scf, apply_vnl,
        plan=plan, real_gamma=real_gamma, phi_only=True,
    )


def orbital_functions_sharded(
    coeff,
    index,
    k_crys,
    eps,
    g_cart,
    cart,
    v_scf,
    proj_t,
    *,
    plan=None,
    real_gamma: bool = False,
    a_chunk: int = 1,
    hoisted_proj=None,
    beta_own=None,
):
    """:func:`btm.orbital_functions` backed by :class:`ShardedProjectors` (0 replicated ``beta``)."""
    apply_vnl = _sharded_vnl_fn(
        proj_t, hoisted_proj, beta_own, k_crys,
        n_r=int(np.prod(v_scf.shape)), real_gamma=real_gamma, a_chunk=a_chunk,
    )
    return btm._orbital_functions_core(
        coeff, index, k_crys, eps, g_cart, cart, v_scf, apply_vnl,
        plan=plan, real_gamma=real_gamma,
    )


_orbital_functions_sharded = orbital_functions_sharded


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
        hoist_cap = _proj_hoist_cap_bytes()
        total_bytes = bytes_per_atom * n_at_pad
        if total_bytes <= hoist_cap:
            return "sharded_hoisted", n_own
        a_chunk = max(1, int(hoist_cap // max(1.0, bytes_per_atom * p_sz)))
        return "sharded_stream", min(n_own, a_chunk)
    return "replicated", 0


def _ham_specs_for_mode(proj_mode: str):
    if proj_mode == "none":
        return (P(), P(), P(), P())
    if proj_mode == "replicated":
        return (P(), P(), P(), (P(), P(), P(), P(), P()))
    return (P(), P(), P(), (_AT_SHARD_2D, _AT_SHARD_3D, _AT_SHARD_3D, _AT_SHARD_5D, _AT_SHARD_1D, P()))


def _pack_ham_for_shard_map(ham: btm.Hamiltonian, mesh: Mesh, proj_mode: str):
    """Pack ``ham`` into a mesh-replicated/sharded tuple matching :func:`_ham_specs_for_mode`."""
    from common.collectives import device_put_process_local, put_local_device_shards
    rep, local_devs = NamedSharding(mesh, P()), list(mesh.local_devices)

    def _rep(a):
        if isinstance(a, jax.Array):
            sh = getattr(a, "sharding", None)
            if getattr(sh, "mesh", None) == mesh and getattr(sh, "spec", None) == P():
                return a
            if len(local_devs) == 1:
                return put_local_device_shards(a.shape, rep, [(local_devs[0], a)])
        return device_put_process_local(np.asarray(a), rep)

    base = (_rep(ham.g_cart), _rep(ham.cart), _rep(ham.v_scf))
    if proj_mode == "none":
        return (*base, None)
    pr = ham.projectors
    if proj_mode == "replicated":
        return (*base, (_rep(pr.index), _rep(pr.position), _rep(pr.beta), _rep(pr.coupling), _rep(pr.cover)))
    cov = None if pr.cover is None else _rep(pr.cover)
    return (*base, (pr.index, pr.position, pr.beta, pr.coupling, pr.counts, cov))


def _eval_orbital_functions_in_smap(
    coeff, index, k_crys, eps, ham_t, *, plan, proj_mode: str, a_chunk: int,
    pair_real: bool, hoisted_proj,
):
    g_cart, cart, v_scf, proj_t = ham_t
    if proj_mode in ("sharded_hoisted", "sharded_stream"):
        return orbital_functions_sharded(
            coeff, index, k_crys, eps, g_cart, cart, v_scf, proj_t,
            plan=plan, real_gamma=pair_real, a_chunk=a_chunk, hoisted_proj=hoisted_proj,
        )
    proj_obj = btm.Projectors(*proj_t) if proj_mode == "replicated" else None
    return btm.orbital_functions(
        coeff, index, k_crys, eps, btm.Hamiltonian(g_cart, cart, v_scf, proj_obj),
        plan=plan, real_gamma=pair_real,
    )


# ---------------------------------------------------------------------------
# Compiled shard_map programs on band_sphere_spec()
# ---------------------------------------------------------------------------

def _hoist_proj_and_tile_bands(
    ham_t, psi_chunk, eps_chunk, *, n_bchunks: int, bw: int, nb_loc: int,
    proj_mode: str, pair_real: bool, w_chunk=None,
):
    """Shared scan setup inside ``shard_map``: hoist small sharded projectors and tile ``(k, band)``."""
    hoisted_proj = None
    if proj_mode == "sharded_hoisted":
        ic, pc, bc, cc, nc, cov = ham_t[3]
        ag = lambda x: lax.all_gather(x, ("x", "y"), axis=0, tiled=True)
        hoisted_proj = (ag(ic), None if pair_real else ag(pc), ag(bc), ag(cc), ag(nc), cov)
    k_c, _, ns, ngk = (int(d) for d in psi_chunk.shape)
    pad_b = n_bchunks * bw - nb_loc
    if pad_b > 0:
        psi_chunk = jnp.pad(psi_chunk, ((0, 0), (0, pad_b), (0, 0), (0, 0)))
        eps_chunk = jnp.pad(eps_chunk, ((0, 0), (0, pad_b)))
        if w_chunk is not None:
            w_chunk = jnp.pad(w_chunk, ((0, 0), (0, 0), (0, pad_b)))
    psi_tiles = psi_chunk.reshape(k_c * n_bchunks, bw, ns, ngk)
    eps_tiles = eps_chunk.reshape(k_c * n_bchunks, bw)
    k_of_step = lax.optimization_barrier(jnp.repeat(jnp.arange(k_c, dtype=jnp.int32), n_bchunks))
    if w_chunk is None:
        return hoisted_proj, psi_tiles, eps_tiles, k_of_step
    w_tiles = jnp.transpose(w_chunk.reshape(int(w_chunk.shape[0]), k_c * n_bchunks, bw), (1, 0, 2))
    return hoisted_proj, psi_tiles, eps_tiles, w_tiles, k_of_step


def _gather_band_values(out_steps, k_c: int, n_bchunks: int, bw: int, nb_loc: int, n_req: int):
    """Gather scanned per-band values ``(k_c*n_bchunks, n_e, bw)`` -> replicated ``(n_e, k_c, n_req)``."""
    n_e = int(out_steps.shape[1])
    loc_b = jnp.transpose(out_steps.reshape(k_c, n_bchunks, n_e, bw), (1, 3, 2, 0)).reshape(
        n_bchunks * bw, n_e, k_c)[:nb_loc]
    all_b = lax.all_gather(loc_b, ("x", "y"), axis=0, tiled=True)
    return jnp.transpose(all_b[:int(n_req)], (1, 2, 0))


def _gather_at_all_in_smap(has_at: bool, proj_mode: str, hoisted_proj, ham_t, n_at_pad_mesh: int):
    """Gather replicated padded atom-sphere indices inside ``shard_map`` when ``has_at``."""
    if not has_at:
        return None
    if proj_mode == "sharded_hoisted":
        at_all = hoisted_proj[0]
    elif proj_mode == "sharded_stream":
        at_all = lax.all_gather(ham_t[3][0], ("x", "y"), axis=0, tiled=True)
    else:
        at_all = ham_t[3][0]
    pad_at = int(n_at_pad_mesh) - int(at_all.shape[0])
    return jnp.pad(at_all, ((0, pad_at), (0, 0))) if pad_at > 0 else at_all


def _step_scalars_and_u(
    g, w_step, sp, da, dq, lr, *, has_at: bool, at_all, p_sz: int, include_spill: bool,
):
    """Per-step ``(sp_new, da_new, dq_new, lr_new, u_step)`` from ``g (16, bw, ns, n_r)``."""
    from lxkit import all_to_all

    ns = int(g.shape[2])
    is_c = jnp.iscomplexobj(g)
    left = btm.remainder(g)
    if include_spill:
        size = sum(jnp.mean(btm._abs2(left[:, s_i]), axis=-1) for s_i in range(ns))
        sp = sp + jnp.sum(w_step * size[None, :], axis=1)
    prod_rem = (g[0].real * left.real + g[0].imag * left.imag) if is_c else (g[0] * left)
    diag = jnp.sum(jnp.mean(prod_rem, axis=-1), axis=-1)
    abs_w = jnp.abs(w_step)
    da_new = da + abs_w @ jnp.abs(diag)
    dq_new = dq + abs_w @ (diag * diag)
    h_psi = 2.0 * g[15] - g[1]
    prod_loc = (g[0].real * h_psi.real + g[0].imag * h_psi.imag) if is_c else (g[0] * h_psi)
    loc_b = jnp.sum(jnp.mean(prod_loc, axis=-1), axis=-1)
    lr_new = lr + (w_step @ loc_b)
    if not has_at:
        return sp, da_new, dq_new, lr_new, None
    vals = jnp.transpose(
        jnp.stack([jnp.take(g[0], at_all, axis=-1), jnp.take(left, at_all, axis=-1)], axis=0),
        (3, 0, 1, 2, 4),
    )
    u_step = vals if p_sz == 1 else all_to_all(vals, ("x", "y"), split_axis=0, concat_axis=2, tiled=True)
    return sp, da_new, dq_new, lr_new, u_step


def _reshape_u_steps(u_steps, bw: int, ns: int, p_sz: int):
    """Scanned ``u_steps`` as ``(own atom, 2, rank, slot, spin, s)`` with the slots ``step * bw + j``."""
    n_steps, n_own_m, n_s_u = int(u_steps.shape[0]), int(u_steps.shape[1]), int(u_steps.shape[5])
    u_re = u_steps.reshape(n_steps, n_own_m, 2, p_sz, bw, ns, n_s_u)
    return jnp.transpose(u_re, (1, 2, 3, 0, 4, 5, 6)).reshape(n_own_m, 2, p_sz, n_steps * bw, ns, n_s_u)


def _some_steps(tiles, first, n_steps: int):
    """``n_steps`` steps of a scan from ``first`` on; zeros, which add nothing, behind the last one."""
    total = int(tiles[0].shape[0])
    if n_steps >= total:
        return tiles
    behind = -total % n_steps
    return tuple(lax.dynamic_slice_in_dim(jnp.pad(a, [(0, behind)] + [(0, 0)] * (a.ndim - 1)), first, n_steps, axis=0)
                 for a in tiles)


@lru_cache(maxsize=16)
def _tables_chunk_scan_program(
    mesh: Mesh, plan, n_sets: int, n_bchunks: int, bw: int, nb_loc: int,
    has_at: bool, n_at_pad_mesh: int, proj_mode: str, a_chunk: int, pair_real: bool,
    mode: str, n_steps: int,
):
    """Regime A fast-path ``shard_map`` + ``lax.scan`` carrying compressed R-space ``(1, n_sets, n_ch, n_r)``."""
    from common.wfn_layout import band_sphere_spec

    p_sz = int(mesh.size)

    def local_wrapped(acc_in, psi_chunk, idx_chunk, k_chunk, eps_chunk, w_chunk, ham_t, first):
        k_c, ns = int(psi_chunk.shape[0]), int(psi_chunk.shape[2])
        hoisted_proj, psi_tiles, eps_tiles, w_tiles, k_of_step = _hoist_proj_and_tile_bands(
            ham_t, psi_chunk, eps_chunk, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc,
            proj_mode=proj_mode, pair_real=pair_real, w_chunk=w_chunk,
        )
        at_all = _gather_at_all_in_smap(has_at, proj_mode, hoisted_proj, ham_t, n_at_pad_mesh)

        def _step(carry, args):
            th, sp, da, dq, lr = carry
            c_step, e_step, w_step, k_i = args
            g = _eval_orbital_functions_in_smap(
                c_step, idx_chunk[k_i], k_chunk[k_i], e_step, ham_t,
                plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted_proj,
            )
            th_new, sp_new = btm.add_tables_compressed(th, sp, g, w_step, mode=mode)
            sp_new, da_new, dq_new, lr_new, u_step = _step_scalars_and_u(
                g, w_step, sp_new, da, dq, lr,
                has_at=has_at, at_all=at_all, p_sz=p_sz, include_spill=False,
            )
            return (th_new, sp_new, da_new, dq_new, lr_new), u_step

        a0 = tuple(x[0] for x in acc_in)
        a1, u_steps = lax.scan(_step, a0, _some_steps(
            (psi_tiles, eps_tiles, w_tiles, k_of_step), first, n_steps))
        acc_out = tuple(x[None] for x in a1)
        if not has_at:
            return acc_out, None
        return acc_out, _reshape_u_steps(u_steps, bw, ns, p_sz)

    acc_spec = (P(("x", "y"), None, None, None), _RANKS, _RANKS, _RANKS, _RANKS)
    u_out_spec = P(("x", "y"), None, None, None, None, None) if has_at else P()
    return jax.jit(
        shard_map(
            local_wrapped, mesh=mesh,
            in_specs=(acc_spec, band_sphere_spec(), P(), P(),
                      P(None, ("x", "y")), P(None, None, ("x", "y")), _ham_specs_for_mode(proj_mode), P()),
            out_specs=(acc_spec, u_out_spec), check_vma=False,
        ),
        donate_argnums=(0,),
    )


@lru_cache(maxsize=16)
def _tables_chunk_scan_g_program(
    mesh: Mesh, plan, g_grid, n_sets: int, n_bchunks: int, bw: int, nb_loc: int,
    has_at: bool, n_at_pad_mesh: int, proj_mode: str, a_chunk: int, pair_real: bool,
    mode: str, n_steps: int, ch_blk: int,
):
    """Regime B zero-``O(N_r)`` streaming ``shard_map`` carrying sharded ``theta_G (n_ch_blk, n_2z_loc, n_sets, ch_blk)``."""
    from common.wfn_layout import band_sphere_spec
    from lxkit import ordered_psum_scatter
    from .band_tail_fields import _G_TABLES_SPEC, _paired_complex_to_real_rows

    p_sz = int(mesh.size)
    plan_2z = g_grid.sphere_plan_2z
    grid_t = g_grid.grid
    n_2z_loc = int(g_grid.n_2z_loc)
    blk = int(ch_blk)
    half_blk = blk // 2
    has_h15_mode = mode != "full80"
    i_ch_np, j_ch_np, js_ch_np, hs_ch_np, _ = btm.theta_channel_chunks(mode, blk)

    def local_wrapped(acc_in, g_tables, psi_chunk, idx_chunk, k_chunk, eps_chunk, w_chunk, ham_t, first):
        k_c, ns = int(psi_chunk.shape[0]), int(psi_chunk.shape[2])
        hoisted_proj, psi_tiles, eps_tiles, w_tiles, k_of_step = _hoist_proj_and_tile_bands(
            ham_t, psi_chunk, eps_chunk, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc,
            proj_mode=proj_mode, pair_real=pair_real, w_chunk=w_chunk,
        )
        at_all = _gather_at_all_in_smap(has_at, proj_mode, hoisted_proj, ham_t, n_at_pad_mesh)
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        ch_sched = lax.optimization_barrier((
            jnp.asarray(i_ch_np), jnp.asarray(j_ch_np),
            jnp.asarray(js_ch_np), jnp.asarray(hs_ch_np),
        ))

        def _step(carry, args):
            th_g, sp, da, dq, lr = carry
            c_step, e_step, w_step, k_i = args
            g = _eval_orbital_functions_in_smap(
                c_step, idx_chunk[k_i], k_chunk[k_i], e_step, ham_t,
                plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted_proj,
            )
            sp_new, da_new, dq_new, lr_new, u_step = _step_scalars_and_u(
                g, w_step, sp, da, dq, lr,
                has_at=has_at, at_all=at_all, p_sz=p_sz, include_spill=True,
            )

            def _ch_step(_, ch_args):
                th_c, i_b, j_b, js_b, hs_b = ch_args
                delta_blk = btm._eval_channels_indexed(
                    g, w_step, i_b, j_b, js_b, hs_b, has_h15=has_h15_mode)
                cplx = lax.complex(delta_blk[:, 0::2], delta_blk[:, 1::2]).reshape(
                    n_sets * half_blk, *grid_t)
                g_box = plan_2z.rbox_to_compact(cplx, norm="forward")
                g_all = jnp.swapaxes(
                    plan_2z.gather_from_compact(g_box, cell_all, compact_index=True), 0, 1)
                g_loc = ordered_psum_scatter(g_all, ("x", "y"), scatter_dimension=0, tiled=True)
                rr = _paired_complex_to_real_rows(
                    g_loc, g_tables.partner_loc, n_sets * blk).reshape(n_2z_loc, n_sets, blk)
                return None, th_c + rr

            _, th_g_new = lax.scan(_ch_step, None, (th_g, *ch_sched))
            return (th_g_new, sp_new, da_new, dq_new, lr_new), u_step

        a0 = (acc_in[0], acc_in[1][0], acc_in[2][0], acc_in[3][0], acc_in[4][0])
        a1, u_steps = lax.scan(_step, a0, _some_steps(
            (psi_tiles, eps_tiles, w_tiles, k_of_step), first, n_steps))
        acc_out = (a1[0], a1[1][None], a1[2][None], a1[3][None], a1[4][None])
        if not has_at:
            return acc_out, None
        return acc_out, _reshape_u_steps(u_steps, bw, ns, p_sz)

    acc_spec = (P(None, ("x", "y"), None, None), _RANKS, _RANKS, _RANKS, _RANKS)
    u_out_spec = P(("x", "y"), None, None, None, None, None) if has_at else P()
    return jax.jit(
        shard_map(
            local_wrapped, mesh=mesh,
            in_specs=(acc_spec, _G_TABLES_SPEC, band_sphere_spec(), P(), P(),
                      P(None, ("x", "y")), P(None, None, ("x", "y")), _ham_specs_for_mode(proj_mode), P()),
            out_specs=(acc_spec, u_out_spec), check_vma=False,
        ),
        donate_argnums=(0,),
    )


@lru_cache(maxsize=16)
def _on_spheres_program(
    mesh: Mesh, plan, n_bchunks: int, bw: int, nb_loc: int, n_at_pad_mesh: int, proj_mode: str, a_chunk: int,
    pair_real: bool, n_steps: int,
):
    """``[psi, (H - eps) psi]`` on the spheres of each rank's atoms, as the table programs give them, without tables."""
    from common.wfn_layout import band_sphere_spec
    from lxkit import all_to_all

    p_sz = int(mesh.size)

    def local(psi_chunk, idx_chunk, k_chunk, eps_chunk, ham_t, first):
        hoisted_proj, *tiles, k_of_step = _hoist_proj_and_tile_bands(
            ham_t, psi_chunk, eps_chunk, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc, proj_mode=proj_mode, pair_real=pair_real)
        at_all = _gather_at_all_in_smap(True, proj_mode, hoisted_proj, ham_t, n_at_pad_mesh)
        g_cart, cart, v_scf, proj_t = ham_t

        def step(_, args):
            c, e, k_i = args
            phi = orbital_phi_sharded(
                c, idx_chunk[k_i], k_chunk[k_i], e, g_cart, cart, v_scf, proj_t, plan=plan, real_gamma=pair_real,
                a_chunk=a_chunk, hoisted_proj=hoisted_proj)
            u = jnp.moveaxis(phi[..., at_all], 3, 0)
            return None, u if p_sz == 1 else all_to_all(u, ("x", "y"), split_axis=0, concat_axis=2, tiled=True)
        _, u_steps = lax.scan(step, None, _some_steps((*tiles, k_of_step), first, n_steps))
        return _reshape_u_steps(u_steps, bw, int(psi_chunk.shape[2]), p_sz)

    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(band_sphere_spec(), P(), P(), P(None, ("x", "y")), _ham_specs_for_mode(proj_mode), P()),
        out_specs=P(("x", "y"), None, None, None, None, None), check_vma=False))


@lru_cache(maxsize=8)
def _empty_tables_carry_program(mesh: Mesh, n_sets: int, n_ch: int, n_r: int):
    def local():
        return (
            jnp.zeros((1, int(n_sets), int(n_ch), int(n_r)), dtype=jnp.float64),
            jnp.zeros((1, int(n_sets)), dtype=jnp.float64),
            jnp.zeros((1, int(n_sets)), dtype=jnp.float64),
            jnp.zeros((1, int(n_sets)), dtype=jnp.float64),
            jnp.zeros((1, int(n_sets)), dtype=jnp.float64),
        )

    out_spec = (P(("x", "y"), None, None, None), _RANKS, _RANKS, _RANKS, _RANKS)
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(), out_specs=out_spec, check_vma=False))


@lru_cache(maxsize=8)
def _empty_tables_g_carry_program(mesh: Mesh, n_ch_blk: int, n_2z_loc: int, n_sets: int, ch_blk: int):
    """Zero-``O(N_r)`` sharded ``theta_G`` carry initializer for Regime B streaming."""
    def local():
        return (
            jnp.zeros((int(n_ch_blk), int(n_2z_loc), int(n_sets), int(ch_blk)), dtype=jnp.float64),
            jnp.zeros((1, int(n_sets)), dtype=jnp.float64),
            jnp.zeros((1, int(n_sets)), dtype=jnp.float64),
            jnp.zeros((1, int(n_sets)), dtype=jnp.float64),
            jnp.zeros((1, int(n_sets)), dtype=jnp.float64),
        )

    out_spec = (P(None, ("x", "y"), None, None), _RANKS, _RANKS, _RANKS, _RANKS)
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(), out_specs=out_spec, check_vma=False))


@lru_cache(maxsize=8)
def _reduce_tables_rbox_program(mesh: Mesh):
    """Reduce per-device ``(theta, spill, diag_abs, diag_sq, local_res)`` -> replicated ``(n_sets, 5, 16, n_r)`` + scalars."""
    from lxkit import ordered_psum

    def local(acc_in):
        th_flat = ordered_psum(acc_in[0][0], ("x", "y"))
        n_sets, n_r = int(th_flat.shape[0]), int(th_flat.shape[2])
        th = th_flat.reshape(n_sets, btm.N_LEFT, btm.N_ORB, n_r)
        sc = ordered_psum(
            jnp.stack([acc_in[1][0], acc_in[2][0], acc_in[3][0], acc_in[4][0]], axis=0),
            ("x", "y"),
        )
        return th, sc

    in_spec = (P(("x", "y"), None, None, None), _RANKS, _RANKS, _RANKS, _RANKS)
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(in_spec,), out_specs=(P(), P()), check_vma=False))


@lru_cache(maxsize=8)
def _reduce_tables_to_g_program(mesh: Mesh, g_grid, n_sets: int, n_ch: int):
    """Transform & reduce Regime A ``theta_loc (n_sets, n_ch, n_r)`` -> sharded ``theta_G (n_2z_pad, n_sets, n_ch)``.

    Streams 8 channels (4 complex pairs) at a time through 3D ``SphereBoxPlan`` FFT +
    ``lxkit.ordered_psum_scatter(..., scatter_dimension=0)`` — ZERO full-grid ``ordered_psum``!
    """
    from lxkit import ordered_psum, ordered_psum_scatter
    from .band_tail_fields import _G_TABLES_SPEC, _paired_complex_to_real_rows

    plan_2z = g_grid.sphere_plan_2z
    grid_t = g_grid.grid
    n_r = g_grid.n_r

    def local(acc_in, g_tables):
        th_loc = acc_in[0][0]                                           # (n_sets, n_ch, n_r)
        sc = ordered_psum(
            jnp.stack([acc_in[1][0], acc_in[2][0], acc_in[3][0], acc_in[4][0]], axis=0),
            ("x", "y"),
        )
        flat_r = th_loc.reshape(n_sets * n_ch, n_r)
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
        return th_g.reshape(g_grid.n_2z_loc, n_sets, n_ch), sc

    in_spec = (P(("x", "y"), None, None, None), _RANKS, _RANKS, _RANKS, _RANKS)
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(in_spec, _G_TABLES_SPEC),
        out_specs=(P(("x", "y"), None, None), P()),
        check_vma=False,
    ))


@lru_cache(maxsize=8)
def _finalize_tables_g_stream_program(mesh: Mesh, n_ch: int):
    """Unpack Regime B sharded ``theta_G`` carry and reduce the 4 scalar carries (zero FFTs!)."""
    from lxkit import ordered_psum

    def local(acc_in, valid_loc):
        th_chunks = acc_in[0]                                           # (n_ch_blk, n_2z_loc, n_sets, ch_blk)
        n_loc, n_sets = int(th_chunks.shape[1]), int(th_chunks.shape[2])
        th_g = jnp.transpose(th_chunks, (1, 2, 0, 3)).reshape(n_loc, n_sets, -1)[:, :, :int(n_ch)]
        th_g = jnp.where(valid_loc[:, None, None], th_g, 0.0)
        sc = ordered_psum(
            jnp.stack([acc_in[1][0], acc_in[2][0], acc_in[3][0], acc_in[4][0]], axis=0),
            ("x", "y"),
        )
        return th_g, sc

    in_spec = (P(None, ("x", "y"), None, None), _RANKS, _RANKS, _RANKS, _RANKS)
    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(in_spec, P(("x", "y"),)),
        out_specs=(P(("x", "y"), None, None), P()),
        check_vma=False,
    ))


@lru_cache(maxsize=16)
def _values_rbox_scan_program(
    mesh: Mesh, plan, n_bchunks: int, bw: int, nb_loc: int, n_req: int,
    proj_mode: str, a_chunk: int, pair_real: bool,
):
    """Evaluate :func:`btm.table_values` directly on ``band_sphere_spec()`` (1 band gather per k-chunk)."""
    from common.wfn_layout import band_sphere_spec

    def local(pull, psi_chunk, idx_chunk, k_chunk, eps_chunk, ham_t):
        hoisted_proj, psi_tiles, eps_tiles, k_of_step = _hoist_proj_and_tile_bands(
            ham_t, psi_chunk, eps_chunk, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc,
            proj_mode=proj_mode, pair_real=pair_real,
        )

        def _step(_, args):
            c_step, e_step, k_i = args
            g = _eval_orbital_functions_in_smap(
                c_step, idx_chunk[k_i], k_chunk[k_i], e_step, ham_t,
                plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted_proj,
            )
            return None, btm.table_values(pull, g)

        _, out_steps = lax.scan(_step, None, (psi_tiles, eps_tiles, k_of_step))
        return _gather_band_values(out_steps, int(psi_chunk.shape[0]), n_bchunks, bw, nb_loc, n_req)

    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(P(), band_sphere_spec(), P(), P(), P(None, ("x", "y")), _ham_specs_for_mode(proj_mode)),
        out_specs=P(), check_vma=False,
    ))


@lru_cache(maxsize=16)
def _values_from_g_scan_program(
    mesh: Mesh, plan, g_grid, n_bchunks: int, bw: int, nb_loc: int, n_req: int,
    proj_mode: str, a_chunk: int, pair_real: bool, pairs_per_chunk: int,
):
    """Stream sharded ``table_eval_G (n_2z_pad, 2, 5, 16)`` in ``<= 8``-channel chunks directly against ``g``."""
    from common.wfn_layout import band_sphere_spec
    from .band_tail_fields import _G_TABLES_SPEC, _real_rows_to_paired_complex

    plan_2z, n_r = g_grid.sphere_plan_2z, g_grid.n_r
    n_pairs_tot = btm.N_LEFT * btm.N_ORB
    p_blk = max(1, min(n_pairs_tot, int(pairs_per_chunk)))
    n_p_chunks = -(-n_pairs_tot // p_blk)
    pad_p = n_p_chunks * p_blk - n_pairs_tot
    i_flat = np.pad(np.repeat(np.arange(btm.N_LEFT, dtype=np.int32), btm.N_ORB), (0, pad_p))
    j_flat = np.pad(np.tile(np.arange(btm.N_ORB, dtype=np.int32), btm.N_LEFT), (0, pad_p))
    i_chunks_np, j_chunks_np = i_flat.reshape(n_p_chunks, p_blk), j_flat.reshape(n_p_chunks, p_blk)
    live_p_np = (np.arange(n_p_chunks * p_blk) < n_pairs_tot).reshape(n_p_chunks, p_blk).astype(np.float64)

    def local(table_g, g_tables, psi_chunk, idx_chunk, k_chunk, eps_chunk, ham_t):
        k_c, ns, n_loc = int(psi_chunk.shape[0]), int(psi_chunk.shape[2]), int(table_g.shape[0])
        hoisted_proj, psi_tiles, eps_tiles, k_of_step = _hoist_proj_and_tile_bands(
            ham_t, psi_chunk, eps_chunk, n_bchunks=n_bchunks, bw=bw, nb_loc=nb_loc,
            proj_mode=proj_mode, pair_real=pair_real,
        )
        tg_p = jnp.transpose(table_g, (0, 2, 3, 1)).reshape(n_loc, n_pairs_tot, 2)
        if pad_p > 0:
            tg_p = jnp.pad(tg_p, ((0, 0), (0, pad_p), (0, 0)))
        tg_chunks = jnp.transpose(tg_p.reshape(n_loc, n_p_chunks, p_blk * 2), (1, 0, 2))
        cell_all = lax.all_gather(g_tables.compact_cell, ("x", "y"), axis=0, tiled=True)
        ch_sched = (tg_chunks, jnp.asarray(i_chunks_np), jnp.asarray(j_chunks_np), jnp.asarray(live_p_np))

        def _step(_, args):
            c_step, e_step, k_i = args
            g = _eval_orbital_functions_in_smap(
                c_step, idx_chunk[k_i], k_chunk[k_i], e_step, ham_t,
                plan=plan, proj_mode=proj_mode, a_chunk=a_chunk,
                pair_real=pair_real, hoisted_proj=hoisted_proj,
            )
            is_c = jnp.iscomplexobj(g)

            def _ch_step(val_acc, ch_args):
                blk_g, ic_p, jc_p, lm_p = ch_args
                z_all = lax.all_gather(_real_rows_to_paired_complex(blk_g, g_tables.partner_loc),
                                       ("x", "y"), axis=0, tiled=True)
                box = plan_2z.scatter_to_compact(jnp.swapaxes(z_all, 0, 1), cell_all, compact_index=True)
                rc = plan_2z.compact_to_rbox(box, norm="forward").reshape(p_blk, n_r)
                p_r = jnp.stack([rc.real, rc.imag], axis=1) * lm_p[:, None, None]
                gi, gj = g[ic_p], g[jc_p]
                prod = sum(
                    (gi[:, :, sp, :].real * gj[:, :, sp, :].real + gi[:, :, sp, :].imag * gj[:, :, sp, :].imag)
                    if is_c else (gi[:, :, sp, :] * gj[:, :, sp, :])
                    for sp in range(ns)
                )
                return val_acc + jnp.einsum("per,pbr->eb", p_r, prod), None

            return None, lax.scan(_ch_step, jnp.zeros((2, bw), dtype=jnp.float64), ch_sched)[0]

        _, out_steps = lax.scan(_step, None, (psi_tiles, eps_tiles, k_of_step))
        return _gather_band_values(out_steps, k_c, n_bchunks, bw, nb_loc, n_req)

    return jax.jit(shard_map(
        local, mesh=mesh,
        in_specs=(P(("x", "y"), None, None, None), _G_TABLES_SPEC,
                  band_sphere_spec(), P(), P(), P(None, ("x", "y")), _ham_specs_for_mode(proj_mode)),
        out_specs=P(), check_vma=False,
    ))


# ---------------------------------------------------------------------------
# OrbitalBlocks: direct band_sphere_spec() execution (0 host bytes parked!)
# ---------------------------------------------------------------------------

def _try_peek_retained_psi_g(
    wfn, *, n_req: int, n_k: int, nspinor: int, ngkmax: int,
    k_spec, k_vecs: np.ndarray, index: np.ndarray, mesh: Mesh,
):
    """Path A: non-destructively reuse Stage 1's retained ``psi_G`` directly on ``band_sphere_spec()``."""
    from common.collectives import device_put_process_local
    from common.host_spill import safe_delete
    from common.wfn_layout import band_sphere_spec
    from runtime.padding import padded_axis
    from .hartree import peek_retained_occupied_psi_G, trim_retained_psi_G

    if wfn is None or not isinstance(mesh, Mesh):
        return None
    want_spec, multi = band_sphere_spec(), int(mesh.size) > 1
    retained = peek_retained_occupied_psi_G(
        wfn_path=wfn, min_nb=int(n_req), k_spec=k_spec, n_k=int(n_k),
        mesh=(mesh if multi else None), nspinor=int(nspinor), ngkmax=int(ngkmax),
        expected_spec=(want_spec if multi else None),
    )
    if retained is None:
        return None
    psi_ret, nb_ret, k_dom_ret = retained
    keep_ret = False
    try:
        sh = getattr(psi_ret, "sharding", None)
        mesh_ok = (not multi) or (getattr(sh, "mesh", None) == mesh and getattr(sh, "spec", None) == want_spec)
        shape_ok = int(nb_ret) >= int(n_req) and int(psi_ret.shape[2]) == int(nspinor) and int(psi_ret.shape[3]) == int(ngkmax)
        k_match, k_rows = False, None
        if mesh_ok and shape_ok:
            if k_spec == k_dom_ret and int(psi_ret.shape[0]) == int(n_k):
                k_match = True
            elif k_dom_ret == "ibz" and getattr(k_spec, "rows", None) is not None:
                cand = np.asarray(k_spec.rows, dtype=np.int32)
                if int(cand.size) == int(n_k) and (cand.size == 0 or int(cand.max()) < int(psi_ret.shape[0])):
                    k_rows, k_match = cand, True
            elif (k_dom_ret == "ibz" and k_spec == "full_bz" and int(n_k) == 1 and int(psi_ret.shape[0]) == 1
                  and np.allclose(k_vecs, np.asarray(wfn.kvecs(k="ibz"), float), atol=1.0e-12)
                  and np.array_equal(index, np.asarray(wfn.box_index(k="ibz"), np.int32))):
                k_match = True
        if not k_match:
            return None
        nb_pad = int(padded_axis(int(n_req), int(mesh.size), name="band_tail.bands").carrier)
        if (k_rows is None and int(psi_ret.shape[1]) == nb_pad and int(nb_ret) == int(n_req)
                and getattr(sh, "mesh", None) == mesh and getattr(sh, "spec", None) == want_spec):
            keep_ret = True
            return psi_ret
        k_rows_dev = None if k_rows is None else device_put_process_local(k_rows, NamedSharding(mesh, P()))
        try:
            return trim_retained_psi_G(psi_ret, k_rows_dev, nb_load=int(n_req), nb_pad=nb_pad, mesh=mesh)
        finally:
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

    def _pad_and_put(arr):
        raw = np.asarray(arr, dtype=np.complex128)
        if int(raw.shape[1]) < nb_pad:
            raw = np.pad(raw, ((0, 0), (0, nb_pad - int(raw.shape[1])), (0, 0), (0, 0)))
        return device_put_process_local(np.ascontiguousarray(raw), sh)

    if callable(getattr(wfn, "load", None)):
        sh_arg = band_sphere_spec() if getattr(wfn, "_mesh", None) == mesh else sh
        try:
            psi = wfn.load(bands=(0, int(n_req)), k=k_spec, sharding=sh_arg, pad_to=nb_pad)
        except TypeError:
            psi = wfn.load(bands=(0, int(n_req)), k=k_spec, sharding=sh_arg)
        return psi if (int(psi.shape[1]) >= nb_pad and getattr(psi, "sharding", None) == sh) else _pad_and_put(psi)

    if getattr(k_spec, "rows", None) is not None:
        k_arg = k_spec
    elif k_spec in ("ibz", "full_bz"):
        nk_loc = int(n_k_expected) if n_k_expected is not None else int(np.asarray(wfn.kvecs(k=k_spec)).shape[0])
        if k_spec == "ibz":
            from wfn_loader import IBZRows
            k_arg = IBZRows(tuple(range(nk_loc)))
        else:
            k_arg = list(range(nk_loc))
    else:
        k_arg = k_spec
    return _pad_and_put(wfn.load_process_local(bands=(0, int(n_req)), k=k_arg, as_numpy=True))


@dataclass
class OrbitalBlocks:
    """Band-tail orbital metadata and direct ``band_sphere_spec()`` execution engine.

    Parks **0 host orbital bytes**.  ``slot`` runs over ``p_band * n_k * n_bchunks * width``
    places in deterministic ``(r, k, c, j)`` order:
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
            self.plan = SphereBoxPlan.from_box_index(self.index, self.grid) or SphereBoxPlan.full(self.grid)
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
        self._psi_G = self._dev_compact_index_2d = self._dev_k_crys_2d = None
        self._psi_G_n_bands = 0

    def _ensure_index_and_k_dev(self) -> tuple[jax.Array, jax.Array]:
        """Single stacked 2D ``compact_index_dev (n_k, n_G)`` and ``k_crys_dev (n_k, 3)`` replicated on mesh."""
        from common.collectives import device_put_process_local
        rep = NamedSharding(self.mesh, P())
        if self._dev_compact_index_2d is None or self._dev_compact_index_2d.is_deleted():
            box_dev_fn = getattr(self.wfn, "box_index_dev", None) if self.wfn is not None else None
            if callable(box_dev_fn) and hasattr(self.plan, "compact_box_index_dev"):
                self._dev_compact_index_2d = self.plan.compact_box_index_dev(
                    box_dev_fn(k=self.k_spec, mesh=self.mesh))
            else:
                self._dev_compact_index_2d = device_put_process_local(
                    np.ascontiguousarray(self._compact_index, dtype=np.int32), rep)
        if self._dev_k_crys_2d is None or self._dev_k_crys_2d.is_deleted():
            self._dev_k_crys_2d = device_put_process_local(
                np.ascontiguousarray(self.k_crys, dtype=np.float64), rep)
        return self._dev_compact_index_2d, self._dev_k_crys_2d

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
        self, n_req: int | None = None, *, keep_cached: bool = True,
    ) -> tuple[jax.Array, bool]:
        """Acquire full-``n_k`` band-sharded ``psi_G`` (Path A retained -> Path B collective load)."""
        from runtime.padding import padded_axis
        from .hartree import trim_retained_psi_G

        n_b = self.n_bands if n_req is None else int(n_req)
        n_k, ngk = int(self.k_crys.shape[0]), int(self.index.shape[1])
        nb_pad = int(padded_axis(n_b, int(self.mesh.size), name="band_tail.bands").carrier)

        if self._psi_G is not None and not self._psi_G.is_deleted() and self._psi_G_n_bands >= n_b:
            if self._psi_G_n_bands == n_b and int(self._psi_G.shape[1]) == nb_pad:
                return self._psi_G, False
            return trim_retained_psi_G(self._psi_G, None, nb_load=n_b, nb_pad=nb_pad, mesh=self.mesh), True

        psi_g = _try_peek_retained_psi_g(
            self.wfn, n_req=n_b, n_k=n_k, nspinor=int(self.nspinor), ngkmax=ngk,
            k_spec=self.k_spec, k_vecs=self.k_crys, index=self.index, mesh=self.mesh,
        )
        if psi_g is None:
            psi_g = _load_wfn_band_sharded(
                self.wfn, n_req=n_b, k_spec=self.k_spec, mesh=self.mesh, n_k_expected=n_k)
        if keep_cached:
            self._psi_G, self._psi_G_n_bands = psi_g, n_b
            return psi_g, False
        return psi_g, True

    def iter_psi_g_chunks(
        self, n_req: int | None = None, *, k_chunk: int | None = None, keep_resident: bool = False,
    ):
        """Yield ``(k0, k1, psi_G_chunk)`` on ``band_sphere_spec()``, freeing streamed chunks on exit."""
        from common.host_spill import safe_delete
        from .hartree import k_sub_spec

        n_b, n_k = (self.n_bands if n_req is None else int(n_req)), int(self.k_crys.shape[0])
        kc = self.k_chunk_size(n_b) if k_chunk is None else max(1, min(n_k, int(k_chunk)))
        has_cached = self._psi_G is not None and not self._psi_G.is_deleted() and self._psi_G_n_bands >= n_b
        if kc >= n_k or has_cached:
            psi_g, owned = self.acquire_resident_psi_g(n_b, keep_cached=keep_resident)
            try:
                if kc >= n_k:
                    yield 0, n_k, psi_g
                else:
                    for k0 in range(0, n_k, kc):
                        yield k0, min(k0 + kc, n_k), psi_g[k0:min(k0 + kc, n_k)]
            finally:
                if owned:
                    safe_delete(psi_g)
            return

        # Path C: k-chunked collective streaming via hartree.k_sub_spec + wfn.load.
        for k0 in range(0, n_k, kc):
            k1 = min(k0 + kc, n_k)
            psi_sub = _load_wfn_band_sharded(
                self.wfn, n_req=n_b, k_spec=k_sub_spec(self.k_spec, k0, k1),
                mesh=self.mesh, n_k_expected=(k1 - k0),
            )
            try:
                yield k0, k1, psi_sub
            finally:
                safe_delete(psi_sub)

    def _can_pair_real_gamma(
        self, ham: btm.Hamiltonian | None = None, *, psi_g_sample: jax.Array | None = None,
    ) -> bool:
        """Cross-rank agreed check for 2-for-1 real-orbital pairing at Gamma (``k = 0, ns = 1``)."""
        if self._real_gamma_ok is None:
            ok = False
            if (self.width >= 2 and self.k_crys.shape[0] == 1
                    and float(np.max(np.abs(self.k_crys))) < 1.0e-12 and int(self.nspinor) == 1):
                from common.gvec_fft_box import gvec_inversion_partner, has_nyquist_cells
                grid_t = tuple(int(x) for x in self.grid)
                idx0 = np.asarray(self.index[0], dtype=np.int32)
                live_g = (idx0 >= 0) & (idx0 < grid_t[0] * grid_t[1] * grid_t[2])
                g_live = idx0[live_g]
                psi_chk = (psi_g_sample if psi_g_sample is not None else
                           (self._psi_G if (self._psi_G is not None and not self._psi_G.is_deleted()) else None))
                if psi_chk is not None and isinstance(self.mesh, Mesh) and g_live.size > 0 and not has_nyquist_cells(g_live, grid_t):
                    from common.collectives import device_put_process_local
                    inv_pos_live = gvec_inversion_partner(g_live, grid_t, require_complete=False)
                    live_slots = np.flatnonzero(live_g)
                    inv_full = np.arange(idx0.size, dtype=np.int32)
                    matched_full = np.zeros(idx0.size, dtype=bool)
                    m_live = inv_pos_live >= 0
                    inv_full[live_slots[m_live]] = live_slots[inv_pos_live[m_live]]
                    matched_full[live_slots[m_live]] = True
                    rep = NamedSharding(self.mesh, P())
                    ok = bool(_gamma_reality_check_program(self.mesh)(
                        psi_chk,
                        device_put_process_local(live_g, rep),
                        device_put_process_local(inv_full, rep),
                        device_put_process_local(matched_full, rep),
                    ))
            self._real_gamma_ok = bool(ok)
        if not self._real_gamma_ok:
            return False
        if ham is not None and ham.projectors is not None:
            cached_real = getattr(ham.projectors, "couplings_is_real", None)
            if cached_real is not None:
                return bool(cached_real)
            coup = ham.projectors.coupling
            if jnp.iscomplexobj(coup):
                fn = (_sharded_coupling_is_real_program(self.mesh)
                      if isinstance(ham.projectors, ShardedProjectors) else _coupling_is_real_program())
                return bool(fn(coup))
        return True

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

    def _prepare_scan_inputs(self, ham: btm.Hamiltonian, n_req: int):
        """Shared per-sweep band-tiling, sharded ``eps``, and packed ``ham_t`` setup."""
        from common.collectives import device_put_process_local, gather_to_host
        from runtime.padding import padded_axis

        mesh = self.mesh
        p_sz, n_k = int(mesh.size), int(self.k_crys.shape[0])
        nb_pad = int(padded_axis(n_req, p_sz, name="band_tail.bands").carrier)
        nb_loc = nb_pad // p_sz
        bw = min(int(self.width), nb_loc)
        n_bchunks = max(1, -(-nb_loc // bw))
        proj_mode, a_chunk = _proj_mode_and_chunk(ham, mesh)
        ham_t = _pack_ham_for_shard_map(ham, mesh, proj_mode)
        temp_cover = None
        if proj_mode == "sharded_hoisted" and ham.projectors.cover is None:
            pr = ham.projectors
            idx_pad = np.asarray(gather_to_host(pr.index), dtype=np.int32)
            cnt_pad = np.asarray(gather_to_host(pr.counts), dtype=np.int32).copy()
            cnt_pad[int(pr.n_atoms):] = 0
            cov_np = build_projector_cover(idx_pad, cnt_pad, int(np.prod(self.grid)))
            if cov_np is not None:
                temp_cover = device_put_process_local(cov_np, NamedSharding(mesh, P()))
                ham_t = (*ham_t[:3], (*ham_t[3][:5], temp_cover))
        idx_2d_dev, k_2d_dev = self._ensure_index_and_k_dev()
        eps_pad = np.zeros((n_k, nb_pad), dtype=np.float64)
        eps_pad[:, :n_req] = self.energy[:, :n_req]
        eps_sh = device_put_process_local(eps_pad, NamedSharding(mesh, P(None, ("x", "y"))))
        return nb_pad, nb_loc, bw, n_bchunks, proj_mode, a_chunk, ham_t, idx_2d_dev, k_2d_dev, eps_sh, temp_cover

    def _run_values_scan(self, n_req: int, ham: btm.Hamiltonian, k_chunk: int | None,
                         make_fn, prefix_args: tuple) -> np.ndarray:
        """Shared k-chunked ``values`` / ``values_from_g`` driver on ``band_sphere_spec()``."""
        from common.host_spill import safe_delete

        n_k = int(self.k_crys.shape[0])
        _, nb_loc, bw, n_bchunks, proj_mode, a_chunk, ham_t, idx_2d_dev, k_2d_dev, eps_sh, temp_cover = (
            self._prepare_scan_inputs(ham, n_req)
        )
        out_parts: list[np.ndarray] = []
        val_fn = None
        try:
            for k0, k1, psi_sub in self.iter_psi_g_chunks(n_req, k_chunk=k_chunk, keep_resident=False):
                if val_fn is None:
                    pair_real = self._can_pair_real_gamma(ham, psi_g_sample=psi_sub if n_k == 1 else None)
                    val_fn = make_fn(n_bchunks, bw, nb_loc, proj_mode, a_chunk, pair_real)
                res_k = val_fn(*prefix_args, psi_sub, idx_2d_dev[k0:k1], k_2d_dev[k0:k1], eps_sh[k0:k1], ham_t)
                out_parts.append(np.asarray(res_k))
                safe_delete(res_k)
        finally:
            safe_delete(eps_sh, temp_cover)
        return out_parts[0] if len(out_parts) == 1 else np.concatenate(out_parts, axis=1)

    def tables(
        self, sets, ham: btm.Hamiltonian, *, n_at_padded: int | None = None,
        return_diag: bool = False, return_local_res: bool = False,
        u_on_device: bool = False, nk_norm: int | None = None,
        g_grid=None, g_tables=None, alias_free: bool = False,
        acc_cap_bytes: int | None = None, k_chunk: int | None = None, take=None,
    ):
        """Tables of the orbital sets ``(set, n_k, n)`` and the values on the own atoms.

        ``take(u, slots)`` gets the values in parts and none are returned; see :meth:`on_spheres`.

        When ``g_grid`` and ``g_tables`` are supplied, builds compressed ``42``-ch
        (``alias_free=True``) or ``65``-ch (``alias_free=False``) sharded ``theta_G`` using a
        two-regime memory cap:

        * **Regime A (fast path, ``8 * n_sets * n_ch * n_r <= acc_cap``):** carries compressed
          R-space ``(1, n_sets, n_ch, n_r)`` and transforms once into sharded ``theta_G``.
        * **Regime B (zero-``O(N_r)`` streaming, ``> acc_cap``):** carries sharded ``theta_G``
          directly and streams even channel tiles ``ch_blk`` per scan step through 2-for-1
          pruned 3D FFTs + ``ordered_psum_scatter``.
        """
        from common.collectives import device_put_process_local
        from common.host_spill import safe_delete
        from runtime.tiles import static_cap_bytes
        from .stage_inventory import BAND_TAIL_SLAB_CEIL, BAND_TAIL_SLAB_FLOOR, BAND_TAIL_SLAB_FRAC

        mesh = self.mesh
        p_sz, n_k, n_r = int(mesh.size), int(self.k_crys.shape[0]), int(np.prod(self.grid))
        sets_arr = np.asarray(sets, dtype=np.float64) / float(n_k if nk_norm is None else int(nk_norm))
        n_sets = int(sets_arr.shape[0])
        has_at = n_at_padded is not None and ham.projectors is not None
        use_g = g_grid is not None and g_tables is not None
        mode = "ch42" if (use_g and alias_free) else ("ch65" if use_g else "full80")
        n_ch = btm.THETA_MODE_CHANNELS[mode]
        acc_cap = (
            max(1, int(acc_cap_bytes))
            if acc_cap_bytes is not None
            else int(static_cap_bytes(
                float(BAND_TAIL_SLAB_FRAC),
                floor=int(BAND_TAIL_SLAB_FLOOR),
                ceil=int(BAND_TAIL_SLAB_CEIL),
            ))
        )
        stream_g = bool(use_g and (8 * n_sets * n_ch * n_r > acc_cap))
        ch_blk = 2 * max(1, min(4, int(acc_cap) // max(16 * n_sets * n_r, 1))) if stream_g else 0

        nb_pad, nb_loc, bw, n_bchunks, proj_mode, a_chunk, ham_t, idx_2d_dev, k_2d_dev, eps_sh, temp_cover = (
            self._prepare_scan_inputs(ham, self.n_bands)
        )
        w_pad = np.zeros((n_sets, n_k, nb_pad), dtype=np.float64)
        w_pad[:, :, :self.n_bands] = sets_arr
        w_sh = device_put_process_local(w_pad, NamedSharding(mesh, P(None, None, ("x", "y"))))

        n_at_pad_mesh = 0
        if has_at:
            raw_at = (int(ham.projectors.index.shape[0]) if isinstance(ham.projectors, ShardedProjectors)
                      else max(int(n_at_padded), int(ham.projectors.index.shape[0])))
            n_at_pad_mesh = max(p_sz, -(-raw_at // p_sz) * p_sz)
        n_own_mesh = n_at_pad_mesh // p_sz if has_at else 0

        if stream_g:
            n_ch_blk = -(-n_ch // ch_blk)
            acc = _empty_tables_g_carry_program(mesh, n_ch_blk, int(g_grid.n_2z_loc), n_sets, ch_blk)()
        else:
            acc = _empty_tables_carry_program(mesh, n_sets, n_ch, n_r)()
        u_chunks_dev: list[jax.Array] = []
        u_host, keep_u_dev, scan_fn = None, False, None
        try:
            for k0, k1, psi_sub in self.iter_psi_g_chunks(self.n_bands, k_chunk=k_chunk, keep_resident=False):
                if scan_fn is None:
                    pair_real = self._can_pair_real_gamma(ham, psi_g_sample=psi_sub if n_k == 1 else None)
                    n_steps = (k1 - k0) * n_bchunks
                    if has_at:
                        per_step = self._sphere_bytes(ham, n_own_mesh, psi_sub, pair_real)
                        keep_u_dev = bool(u_on_device) and per_step * n_k * n_bchunks <= min(
                            int(static_cap_bytes(0.08, default=512 << 20)), 1 << 30)
                        n_steps = self._sphere_steps(per_step, n_steps)
                    how = (has_at, n_at_pad_mesh, proj_mode, a_chunk, pair_real, mode, n_steps)
                    if stream_g:
                        scan_fn = _tables_chunk_scan_g_program(
                            mesh, self.plan, g_grid, n_sets, n_bchunks, bw, nb_loc, *how, ch_blk)
                    else:
                        scan_fn = _tables_chunk_scan_program(mesh, self.plan, n_sets, n_bchunks, bw, nb_loc, *how)
                here_k = (psi_sub, idx_2d_dev[k0:k1], k_2d_dev[k0:k1], eps_sh[k0:k1], w_sh[:, k0:k1], ham_t)
                for first in range(0, (k1 - k0) * n_bchunks, n_steps):
                    acc, u_sub = scan_fn(acc, *((g_tables,) if stream_g else ()), *here_k,
                                         device_put_process_local(np.int32(first), NamedSharding(mesh, P())))
                    if not has_at:
                        continue
                    if take is not None:
                        take(_extract_own_u_dev(u_sub, mesh, int(n_at_padded)),
                             self._slots(k0 * n_bchunks + first, min(n_steps, (k1 - k0) * n_bchunks), k1 * n_bchunks))
                        safe_delete(u_sub)
                        continue
                    if keep_u_dev:
                        u_chunks_dev.append(u_sub)
                        continue
                    part = _extract_own_u_np(u_sub, mesh, int(n_at_padded))
                    safe_delete(u_sub)
                    if u_host is None:
                        u_host = np.empty((*part.shape[:3], n_k * n_bchunks * bw, *part.shape[4:]), dtype=part.dtype)
                    slot = (k0 * n_bchunks + first) * bw
                    stop = min(slot + part.shape[3], k1 * n_bchunks * bw)
                    u_host[:, :, :, slot:stop] = part[:, :, :, :stop - slot]
        finally:
            safe_delete(eps_sh, w_sh, temp_cover)

        u_out = None
        if has_at and take is None:
            if keep_u_dev:
                u_cat = u_chunks_dev[0] if len(u_chunks_dev) == 1 else jnp.concatenate(u_chunks_dev, axis=3)
                if len(u_chunks_dev) > 1:
                    safe_delete(*u_chunks_dev)
                u_out = _extract_own_u_dev(u_cat, mesh, int(n_at_padded))
            elif u_host is not None:
                u_out = u_host.reshape(u_host.shape[0], 2, -1, u_host.shape[-2], u_host.shape[-1])

        if stream_g:
            theta_out, scalars_dev = _finalize_tables_g_stream_program(mesh, n_ch)(acc, g_tables.valid)
        elif use_g:
            theta_out, scalars_dev = _reduce_tables_to_g_program(mesh, g_grid, n_sets, n_ch)(acc, g_tables)
        else:
            theta_out, scalars_dev = _reduce_tables_rbox_program(mesh)(acc)
        safe_delete(*acc)
        scalars = np.asarray(scalars_dev)
        safe_delete(scalars_dev)
        if return_diag and return_local_res:
            return theta_out, scalars[0], u_out, scalars[1], scalars[2], scalars[3]
        if return_diag:
            return theta_out, scalars[0], u_out, scalars[1], scalars[2]
        if return_local_res:
            return theta_out, scalars[0], u_out, scalars[3]
        return theta_out, scalars[0], u_out

    def _sphere_bytes(self, ham, n_own: int, psi, real: bool) -> float:
        """Bytes per rank of what one step of a scan puts on the spheres of ``n_own`` atoms."""
        return (8.0 if real else 16.0) * n_own * 2 * int(self.mesh.size) * self.width * int(psi.shape[2]) * int(
            ham.projectors.index.shape[1])

    @staticmethod
    def _sphere_steps(per_step: float, steps: int) -> int:
        """Steps whose values on the spheres fit the device twice, which they need when they are put in order."""
        from runtime.tiles import static_cap_bytes, tile_units
        return tile_units(2.0 * per_step, steps, balanced=True, cap_bytes=static_cap_bytes(0.2, ceil=1 << 40))

    def _slots(self, first: int, n_steps: int, stop: int) -> np.ndarray:
        """``(ranks, n_steps * width)``: the slots that the steps ``first ..`` fill, -1 from the step ``stop`` on."""
        at = first * self.width + np.arange(n_steps * self.width)
        ranks = np.arange(int(self.mesh.size))[:, None]
        return np.where(at < stop * self.width, ranks * self.steps * self.width + at, -1)

    def on_spheres(self, ham: btm.Hamiltonian, take, *, n_at_padded: int, k_chunk: int | None = None) -> None:
        """``take(u, slots)`` for ``u = [psi, (H - eps) psi]`` ``(own atom, 2, orbital, spin, s)`` in parts that fit the device.

        ``slots`` ``(ranks, n)``, flat the orbitals of ``u``: their places in :attr:`k_of` and :attr:`band_of`, -1 for none.
        """
        from common.collectives import device_put_process_local
        from common.host_spill import safe_delete
        mesh, n_k, program = self.mesh, int(self.k_crys.shape[0]), None
        n_at = -(-int(ham.projectors.index.shape[0]) // int(mesh.size)) * int(mesh.size)
        _, nb_loc, bw, n_bchunks, proj_mode, a_chunk, ham_t, index, k_dev, eps, cover = self._prepare_scan_inputs(ham, self.n_bands)
        try:
            for k0, k1, psi in self.iter_psi_g_chunks(self.n_bands, k_chunk=k_chunk, keep_resident=False):
                steps = (k1 - k0) * n_bchunks
                if program is None:
                    real = self._can_pair_real_gamma(ham, psi_g_sample=psi if n_k == 1 else None)
                    n_steps = self._sphere_steps(self._sphere_bytes(ham, n_at // int(mesh.size), psi, real), steps)
                    program = _on_spheres_program(
                        mesh, self.plan, n_bchunks, bw, nb_loc, n_at, proj_mode, a_chunk, real, n_steps)
                for first in range(0, steps, n_steps):
                    u = program(psi, index[k0:k1], k_dev[k0:k1], eps[k0:k1], ham_t,
                                device_put_process_local(np.int32(first), NamedSharding(mesh, P())))
                    take(_extract_own_u_dev(u, mesh, int(n_at_padded)),
                         self._slots(k0 * n_bchunks + first, min(n_steps, steps), k1 * n_bchunks))
                    safe_delete(u)
        finally:
            safe_delete(eps, cover)

    def values(self, pull, ham: btm.Hamiltonian, *, n_bands: int | None = None, k_chunk: int | None = None) -> np.ndarray:
        """:func:`band_tail_moments.table_values` of every orbital: ``(e, n_k, n_req)``."""
        from common.collectives import device_put_process_local, put_local_device_shards
        from common.host_spill import safe_delete

        mesh, rep = self.mesh, NamedSharding(self.mesh, P())
        n_req = self.n_bands if n_bands is None else min(int(n_bands), self.n_bands)
        sh_p = getattr(pull, "sharding", None)
        if isinstance(pull, jax.Array) and getattr(sh_p, "mesh", None) == mesh and getattr(sh_p, "spec", None) == P():
            pull_rep, owns_pull = pull, False
        elif isinstance(pull, jax.Array) and len(mesh.local_devices) == 1:
            pull_rep, owns_pull = put_local_device_shards(pull.shape, rep, [(mesh.local_devices[0], pull)]), False
        else:
            pull_rep, owns_pull = device_put_process_local(np.asarray(pull, dtype=np.float64), rep), True
        try:
            return self._run_values_scan(
                n_req, ham, k_chunk,
                lambda n_bc, bw, nb_l, pm, ac, pr: _values_rbox_scan_program(
                    mesh, self.plan, n_bc, bw, nb_l, n_req, pm, ac, pr),
                (pull_rep,),
            )
        finally:
            if owns_pull:
                safe_delete(pull_rep)

    def values_from_g(
        self, table_eval_g: jax.Array, g_grid, g_tables, ham: btm.Hamiltonian, *,
        n_bands: int | None = None, ch_chunk: int = 8, k_chunk: int | None = None,
    ) -> np.ndarray:
        """Stream sharded ``table_eval_G (n_2z_pad, 2, 5, 16)`` in ``<= ch_chunk`` channels -> ``(2, n_k, n_req)``."""
        n_req = self.n_bands if n_bands is None else min(int(n_bands), self.n_bands)
        pairs_per_chunk = max(1, int(ch_chunk) // 2)
        return self._run_values_scan(
            n_req, ham, k_chunk,
            lambda n_bc, bw, nb_l, pm, ac, pr: _values_from_g_scan_program(
                self.mesh, self.plan, g_grid, n_bc, bw, nb_l, n_req, pm, ac, pr, pairs_per_chunk),
            (table_eval_g, g_tables),
        )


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
        mesh=mesh, grid=tuple(int(x) for x in grid), k_crys=k_vecs, energy=energy_arr,
        index=index, width=int(width), steps=int(steps), k_of=k_of, band_of=band_of,
        wfn=wfn, k_spec=k_spec, n_bands=n, nb_pad=nb_pad, nb_loc=nb_loc, n_bchunks=n_bchunks,
        nspinor=int(getattr(wfn, "nspinor", 1)),
    )
