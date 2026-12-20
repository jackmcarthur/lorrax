"""MPA pole sources, host/disk spill sub-tiling, validation, and census helpers (L1 leaf)."""
from __future__ import annotations

import os
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local_cached
from common.q_store import QStoreBase, allocate_q_store, iter_q_store_slots, try_wrap_q_store, wrap_q_store
from gw.ppm_accumulators import _run_priced
from gw.sigma_box_plan import pole_edge_selectors

from .poles import DiskPoleSource, _pole_range
from .sigma_windows import _stats_all_poles, summarize_sigma_poles

_iter_q_store_slots = iter_q_store_slots


def _wrap_staged_store(obj, mesh_xy=None) -> QStoreBase | None:
    """Wrap a host/disk spill or staged :class:`QStore`; return ``None`` for resident/scalar values."""
    st = try_wrap_q_store(obj, mesh_xy=mesh_xy)
    return None if (st is None or st.is_resident) else st


def _store_local_cols(store: QStoreBase, mesh_xy=None) -> int:
    """Return local trailing-axis shard width for a 3D :class:`QStore`."""
    sh = store.sharding
    if sh is not None and hasattr(sh, "shard_shape"):
        return int(sh.shard_shape(store.shape)[2])
    mesh = mesh_xy if mesh_xy is not None else store.mesh_xy
    if mesh is not None and hasattr(mesh, "shape") and "y" in mesh.shape:
        return int(store.shape[2]) // int(mesh.shape["y"])
    return int(next(iter(store.get_host(0, agree=False).values())).shape[2])


@lru_cache(maxsize=1)
def _pole_field_counts():
    """``(n_nonfinite, n_bad_causal)`` of a pole field as one fused program."""
    @jax.jit
    def counts(Omega, residue, odd_residue):
        finite = (jnp.isfinite(jnp.real(Omega))
                  & jnp.isfinite(jnp.imag(Omega))
                  & jnp.isfinite(jnp.real(residue))
                  & jnp.isfinite(jnp.imag(residue)))
        if odd_residue is None:
            live = jnp.abs(residue) > 0.0
        else:
            finite = (finite
                      & jnp.isfinite(jnp.real(odd_residue))
                      & jnp.isfinite(jnp.imag(odd_residue)))
            live = ((jnp.abs(residue + odd_residue) > 0.0)
                    | (jnp.abs(residue - odd_residue) > 0.0))
        bad_causal = live & ((jnp.real(Omega) <= 0.0)
                             | (jnp.imag(Omega) > 0.0))
        return (jnp.sum(~finite, dtype=jnp.int64),
                jnp.sum(bad_causal, dtype=jnp.int64))
    return counts


def refuse_bad_pole_fields(Omega, residue, odd_residue=None, *, where):
    """Refuse non-finite elements and live poles off the causal half-plane."""
    n_nonfinite, n_bad_causal = map(int, jax.device_get(
        _pole_field_counts()(Omega, residue, odd_residue)))
    if n_nonfinite:
        raise ValueError(
            f"{where} refuses {n_nonfinite} non-finite pole/residue elements")
    if n_bad_causal:
        raise ValueError(
            f"{where} refuses {n_bad_causal} live poles with Re Omega <= 0 "
            "or Im Omega > 0")


def _geometry_residue(B, B_odd):
    """A nonzero witness for either ordered residue, or incumbent ``B``."""
    if B_odd is None:
        return B
    plus = B + B_odd
    minus = B - B_odd
    return jnp.where(jnp.abs(plus) > 0.0, plus, minus)


def _refuse_nonfinite_pole_slab(lo, Omega, B, B_odd=None):
    """Finite-reduce one streamed pole slab before it reaches any planner."""
    arrays = [("Omega_p", Omega), ("B_p", B)]
    if B_odd is not None:
        arrays.append(("B_odd_p", B_odd))
    finite = jnp.stack([jnp.all(jnp.isfinite(value))
                        for _, value in arrays])
    flags = np.asarray(jax.device_get(finite), dtype=bool)
    if np.all(flags):
        return
    bad = [name for (name, _), ok in zip(arrays, flags) if not ok]
    width = int(Omega.shape[0])
    raise ValueError(
        "MPA streamed pole slab contains non-finite payload before window "
        f"planning/execution: pole_range=[{int(lo)},{int(lo) + width}), "
        f"datasets={bad}")


@lru_cache(maxsize=4)
def _slice_1pq_4d_program():
    """Cached single-device slicer extracting ``arr[p_idx, q_idx:q_idx+1]`` from 4D shard."""
    @jax.jit
    def _slice_1pq(a, p_idx, q_idx):
        p_sl = jax.lax.dynamic_slice_in_dim(a, p_idx, 1, axis=0)[0]
        return jax.lax.dynamic_slice_in_dim(p_sl, q_idx, 1, axis=0)
    return _slice_1pq


@lru_cache(maxsize=16)
def _concat_p_axis_4d_program(mesh_xy):
    """Cached multi-pole concat along axis 0 on ``P(None, None, 'x', 'y')``."""
    sh_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    @partial(jax.jit, out_shardings=sh_4d)
    def _cat(parts):
        return jnp.concatenate(parts, axis=0)

    return _cat


class _SpilledPole4DSubtileSource:
    """Host-backed 2D sub-tile reader for resident 4D ``(n_p, n_q, mu, nu)`` poles.

    Spills each 4D pole field 1 ``(p, q)`` slice at a time into ``QHostSpill``
    and optionally deletes the resident GPU buffer immediately so ``pole_bytes``
    never overlaps ``poles_act`` + sub-tile ``psi`` banks on GPU HBM.
    Non-4D fields (e.g. scalar MPA ``Omega``) pass through unchanged.
    """

    def __init__(self, Omega, B, B_odd, mesh_xy, *, delete: bool = False):
        self.mesh_xy = mesh_xy
        self._om_spills, self._om_passthrough = self._spill_field(Omega, delete=delete)
        self._b_spills, self._b_passthrough = self._spill_field(B, delete=delete)
        self._d_spills, self._d_passthrough = self._spill_field(B_odd, delete=delete)

    @classmethod
    def from_host_pole_source_packed(cls, host_pole_source, mu_basis, mesh_xy, *, consume: bool = False):
        """Pack a 1-pole staged ``host_pole_source`` 1-q at a time into packed :class:`QStore`s.

        Avoids materializing full ``(1, Q, mu, mu)`` on GPU during ``_pack_pole_fields`` (SF-A).
        """
        from common.q_sweep import allocate_q_spill_output, staged_q_sweep

        inst = cls.__new__(cls)
        inst.mesh_xy = mesh_xy
        sh_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        sh_3d = NamedSharding(mesh_xy, P(None, "x", "y"))
        mu_can = int(mu_basis.n_canonical)
        n_pk = int(mu_basis.n_packed)

        if getattr(host_pole_source, "disk_backed", False):
            # P1-1: never materialize full host QHostSpills or drop poles p >= 1 on DiskPoleSource!
            return host_pole_source.pack_to_disk(mu_basis, consume=bool(consume))

        def _pack_1q_store(field, *, is_omega: bool):
            if field is None:
                return None, None
            src_store = _wrap_staged_store(field, mesh_xy)
            if src_store is None:
                return None, field
            nq = int(src_store.shape[0])
            dt = np.dtype(src_store.dtype)
            should_pack = (not is_omega) or (
                len(src_store.shape) >= 3 and tuple(int(v) for v in src_store.shape[-2:]) == (mu_can, mu_can)
            )
            out_shape = (nq, n_pk, n_pk) if should_pack else tuple(int(v) for v in src_store.shape)
            out_sh = sh_3d if should_pack else src_store.sharding
            out_store = allocate_q_spill_output(
                out_shape, dt, out_sh,
                tier=src_store.tier,
                source_hint=(src_store, host_pole_source),
                tag=("mpa_om_pack" if is_omega else "mpa_b_pack"),
                as_q_store=True,
            )
            staged_q_sweep(
                range(nq), mesh_xy=mesh_xy, batch_q=1,
                inputs=(src_store,),
                consume_inputs=(frozenset({0}) if consume else frozenset()),
                outputs=(out_store,),
                step_fn=lambda chunk_in, _qc, _pc, _r: (
                    mu_basis.pack_operator(chunk_in[0], consume=True) if should_pack else chunk_in[0]
                ),
            )
            if consume and src_store.tier == "disk":
                src_store.release()
            return (sh_4d, [out_store]), None

        inst._om_spills, inst._om_passthrough = _pack_1q_store(
            getattr(host_pole_source, "_omega_store", None) or host_pole_source.Omega, is_omega=True,
        )
        inst._b_spills, inst._b_passthrough = _pack_1q_store(
            getattr(host_pole_source, "_b_store", None) or host_pole_source.B, is_omega=False,
        )
        inst._d_spills, inst._d_passthrough = _pack_1q_store(
            getattr(host_pole_source, "_b_odd_store", None) or host_pole_source.B_odd, is_omega=False,
        )
        return inst

    def _spill_field(self, arr, *, delete: bool):
        if arr is None or int(arr.ndim) != 4:
            return None, arr
        n_p, n_q, n_mu, n_nu = (int(s) for s in arr.shape)
        sh_4d = arr.sharding
        sh_3d = NamedSharding(self.mesh_xy, P(None, "x", "y"))
        dt = np.dtype(arr.dtype)
        shards = arr.addressable_shards
        slice_1pq = _slice_1pq_4d_program()
        stores: list[QStoreBase] = []
        for p in range(n_p):
            store = allocate_q_store((n_q, n_mu, n_nu), dt, sh_3d, tier="host")
            p_i = np.int32(p)
            for q in range(n_q):
                q_i = np.int32(q)
                local_subs = []
                pq_arr = None
                try:
                    for sh in shards:
                        local_subs.append(slice_1pq(sh.data, p_i, q_i))
                    pq_arr = jax.make_array_from_single_device_arrays(
                        (1, n_mu, n_nu), sh_3d, local_subs,
                    )
                    store.put_device(q, pq_arr, delete=True)
                finally:
                    if isinstance(pq_arr, jax.Array) and not pq_arr.is_deleted():
                        pq_arr.delete()
                    for sub in local_subs:
                        if isinstance(sub, jax.Array) and not sub.is_deleted():
                            sub.delete()
            stores.append(store)
        if delete and not arr.is_deleted():
            arr.delete()
        return (sh_4d, stores), None

    def _read_field(self, bundle, passthrough, rs: int, S_mu: int, cs: int, S_nu: int, *,
                    consume: bool):
        if bundle is None:
            return passthrough
        sh_4d, stores = bundle
        return _stack_staged_p_axis_4d(
            self.mesh_xy,
            len(stores),
            lambda i: stores[i].get_subtile(
                rs, S_mu, cs, S_nu, sh_4d, consume=bool(consume),
            ),
        )

    def read_subtile_2d(self, rs: int, S_mu: int, cs: int, S_nu: int, *,
                        include_odd: bool = True, consume: bool = False):
        om_s = b_s = d_s = None
        try:
            om_s = self._read_field(
                self._om_spills, self._om_passthrough, rs, S_mu, cs, S_nu, consume=consume)
            b_s = self._read_field(
                self._b_spills, self._b_passthrough, rs, S_mu, cs, S_nu, consume=consume)
            d_s = (
                self._read_field(
                    self._d_spills, self._d_passthrough, rs, S_mu, cs, S_nu, consume=consume)
                if include_odd else None
            )
            return om_s, b_s, d_s
        except BaseException:
            for arr, pt in (
                (d_s, self._d_passthrough),
                (b_s, self._b_passthrough),
                (om_s, self._om_passthrough),
            ):
                if isinstance(arr, jax.Array) and arr is not pt and not arr.is_deleted():
                    arr.delete()
            raise

    def release(self) -> None:
        for attr in ("_om_spills", "_b_spills", "_d_spills"):
            bundle = getattr(self, attr, None)
            if bundle is not None:
                for st in bundle[1]:
                    st.release()
            setattr(self, attr, None)


def _q_host_spill_row_slab(
    spill,
    slab_start: int,
    slab_rows: int,
    sharding_4d,
    *,
    consume: bool = False,
) -> jax.Array:
    """Stream local rows ``[slab_start, slab_start + slab_rows)`` from a 3D staged store into 4D."""
    st = wrap_q_store(spill)
    if st.n_q <= 0 or st.is_deleted() or st.ndim != 3:
        raise RuntimeError(f"MemoryPoleSource.read_row_slab: {st.tier} store is empty, closed, or non-3D")
    local_cols = _store_local_cols(st)
    return st.get_subtile(slab_start, slab_rows, 0, local_cols, sharding_4d, consume=bool(consume))


def _q_host_spill_subtile_2d(
    spill,
    rs: int,
    S_mu: int,
    cs: int,
    S_nu: int,
    sharding_4d,
    *,
    consume: bool = False,
) -> jax.Array:
    """Stream local 2D sub-tile ``[rs:rs+S_mu, cs:cs+S_nu]`` from a 3D staged store into 4D."""
    return wrap_q_store(spill).get_subtile(rs, S_mu, cs, S_nu, sharding_4d, consume=bool(consume))


@lru_cache(maxsize=32)
def _slice_pole_4d_subtile_program(mesh_xy, S_mu: int, S_nu: int):
    """Cached ``shard_map`` 2D local slicer for resident 4D ``(n_p, n_q, mu, nu)`` pole tensors."""
    sm, sn = int(S_mu), int(S_nu)
    spec = P(None, None, "x", "y")

    @jax.jit
    def _slice(arr, rs, cs):
        def _local(a, r0, c0):
            r_sl = jax.lax.dynamic_slice_in_dim(a, r0, sm, axis=2)
            return jax.lax.dynamic_slice_in_dim(r_sl, c0, sn, axis=3)
        return jax.shard_map(
            _local, mesh=mesh_xy, in_specs=(spec, P(), P()), out_specs=spec,
            check_vma=False,
        )(arr, rs, cs)

    return _slice


def _slice_pole_4d_subtile(arr, rs: int, S_mu: int, cs: int, S_nu: int, mesh_xy):
    """Slice ``[rs:rs+S_mu, cs:cs+S_nu]`` locally on device for 4D pole arrays (pass through non-4D)."""
    if arr is None or int(arr.ndim) != 4:
        return arr
    small = NamedSharding(mesh_xy, P())
    rs_d = device_put_process_local_cached(np.int32(rs), small)
    cs_d = device_put_process_local_cached(np.int32(cs), small)
    return _slice_pole_4d_subtile_program(mesh_xy, int(S_mu), int(S_nu))(arr, rs_d, cs_d)


def _merge_pole_summary(dst: dict, src: dict) -> dict:
    """Exact elementwise merge of per-q ``summarize_sigma_poles`` extrema dicts."""
    out = dict(dst)
    for key, val in src.items():
        if val is None:
            out.setdefault(key, None)
            continue
        prev = out.get(key)
        if prev is None:
            out[key] = val
        else:
            out[key] = (
                min(float(prev[0]), float(val[0])),
                max(float(prev[1]), float(val[1])),
                min(float(prev[2]), float(val[2])),
                max(float(prev[3]), float(val[3])),
            )
    return out


@lru_cache(maxsize=8)
def _logical_mu_fn(sharding, n_mu, consume=False):
    """Zero both trailing (mu, nu) axes past the logical extent, in place of layout."""
    def keep(x):
        live = jnp.arange(x.shape[-1]) < n_mu
        return jnp.where(live[:, None] & live[None, :], x, jnp.zeros((), x.dtype))
    return jax.jit(keep, out_shardings=sharding,
                   donate_argnums=(0,) if consume else ())


@lru_cache(maxsize=8)
def _active_mu_fn(sharding, consume=False):
    """Zero inactive packed centroid slots on both trailing (mu, nu) axes."""
    def keep(x, active):
        return jnp.where(active[:, None] & active[None, :], x, jnp.zeros((), x.dtype))
    return jax.jit(keep, out_shardings=sharding,
                   donate_argnums=(0,) if consume else ())


def _cpu_pool_workers(n_tasks: int, total_bytes: int) -> int:
    """Affinity-respecting worker count for GIL-free NumPy pole scans."""
    if n_tasks <= 1 or total_bytes < 8 * 1024 * 1024:
        return 1
    try:
        avail = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        avail = os.cpu_count() or 1
    return min(8, max(1, int(avail)), int(n_tasks))


def _array_all_finite(arr: np.ndarray) -> bool:
    """Fast contiguous-view finiteness check (1 sequential SIMD pass on complex)."""
    if np.iscomplexobj(arr):
        if arr.ndim > 0 and arr.flags.c_contiguous and arr.dtype in (np.complex128, np.complex64):
            real_dt = np.float64 if arr.dtype == np.complex128 else np.float32
            return bool(np.isfinite(arr.view(real_dt)).all())
        return bool(np.isfinite(arr.real).all() and np.isfinite(arr.imag).all())
    return bool(np.isfinite(arr).all())


def _nonzero_mask_finite(arr: np.ndarray) -> np.ndarray:
    """Exact ``|arr| > 0`` mask for finite arrays without ``hypot()``."""
    if np.iscomplexobj(arr):
        return (arr.real != 0.0) | (arr.imag != 0.0)
    return arr != 0.0


def _pad_chunk_has_nonzero(
    arr_c: np.ndarray, rm_c: np.ndarray, cm: np.ndarray, all_r: bool, all_c: bool,
) -> bool:
    if (not all_r) and (not bool(np.all(rm_c))):
        if bool(np.any(arr_c[:, ~rm_c, :] != 0)):
            return True
    if not all_c:
        if bool(np.any(arr_c[:, :, ~cm] != 0)):
            return True
    return False


def _zero_and_validate_pole_chunk(
    om_c: np.ndarray,
    b_c: np.ndarray,
    d_c: np.ndarray | None,
    rm_c: np.ndarray,
    cm: np.ndarray,
    all_r: bool,
    all_c: bool,
) -> tuple[int, int]:
    """Zero any inactive padding lanes in a 16 MiB strip and validate finiteness/positivity."""
    if not all_r and not bool(np.all(rm_c)):
        bad_r = ~rm_c
        if om_c.flags.writeable:
            om_c[:, bad_r, :] = 0
        if b_c.flags.writeable:
            b_c[:, bad_r, :] = 0
        if d_c is not None and d_c.flags.writeable:
            d_c[:, bad_r, :] = 0
    if not all_c:
        bad_c = ~cm
        if om_c.flags.writeable:
            om_c[:, :, bad_c] = 0
        if b_c.flags.writeable:
            b_c[:, :, bad_c] = 0
        if d_c is not None and d_c.flags.writeable:
            d_c[:, :, bad_c] = 0
    return _validate_pole_chunk(om_c, b_c, d_c)


def _validate_pole_chunk(
    om_c: np.ndarray, b_c: np.ndarray, d_c: np.ndarray | None,
) -> tuple[int, int]:
    """Return ``(n_nonfinite, n_bad_live_omega)`` for one host pole chunk."""
    om_is_c = np.iscomplexobj(om_c)
    if (
        _array_all_finite(om_c)
        and _array_all_finite(b_c)
        and (d_c is None or _array_all_finite(d_c))
    ):
        bad_om = (
            ((om_c.real <= 0.0) | (om_c.imag > 0.0))
            if om_is_c else (om_c <= 0.0)
        )
        if not np.any(bad_om):
            return 0, 0
        b_bad = b_c[bad_om]
        if d_c is None:
            return 0, int(np.count_nonzero(_nonzero_mask_finite(b_bad)))
        d_bad = d_c[bad_om]
        live_bad = _nonzero_mask_finite(b_bad + d_bad) | _nonzero_mask_finite(b_bad - d_bad)
        return 0, int(np.count_nonzero(live_bad))

    # Rare non-finite error path: exact elementwise counts (NaN/Inf safe).
    b_is_c = np.iscomplexobj(b_c)
    finite = (
        (np.isfinite(om_c.real) & np.isfinite(om_c.imag))
        if om_is_c else np.isfinite(om_c)
    )
    finite = finite & (
        (np.isfinite(b_c.real) & np.isfinite(b_c.imag))
        if b_is_c else np.isfinite(b_c)
    )
    if d_c is None:
        live = np.abs(b_c) > 0.0
    else:
        d_is_c = np.iscomplexobj(d_c)
        finite = finite & (
            (np.isfinite(d_c.real) & np.isfinite(d_c.imag))
            if d_is_c else np.isfinite(d_c)
        )
        live = (np.abs(b_c + d_c) > 0.0) | (np.abs(b_c - d_c) > 0.0)
    bad_om = (
        ((om_c.real <= 0.0) | (om_c.imag > 0.0))
        if om_is_c else (om_c <= 0.0)
    )
    return int(np.count_nonzero(~finite)), int(np.count_nonzero(live & bad_om))


def _census_pole_chunk(
    om_c: np.ndarray,
    b_c: np.ndarray,
    d_c: np.ndarray | None,
    sel_bounds: tuple[np.ndarray, ...],
    real_g_ok: tuple[bool, ...],
):
    """Exact per-chunk pole census with clean-chunk & selector-range short-circuits."""
    n_sel = len(sel_bounds)
    has_sel = np.zeros(n_sel, dtype=bool)
    a_min = np.full(n_sel, np.inf, dtype=np.float64)
    a_max = np.full(n_sel, -np.inf, dtype=np.float64)
    g_min = np.full(n_sel, np.inf, dtype=np.float64)
    g_max = np.full(n_sel, -np.inf, dtype=np.float64)
    om_is_c = np.iscomplexobj(om_c)

    fast_ok = _array_all_finite(om_c) and _array_all_finite(b_c)
    if fast_ok and d_c is not None:
        fast_ok = _array_all_finite(d_c)
    cached_pm = None
    if fast_ok:
        nf_om = nf_b = nf_d = nf_bres = 0
        if d_c is None:
            live = _nonzero_mask_finite(b_c)
        else:
            plus = b_c + d_c
            minus = b_c - d_c
            if _array_all_finite(plus) and _array_all_finite(minus):
                live = _nonzero_mask_finite(plus) | _nonzero_mask_finite(minus)
            else:
                cached_pm = (plus, minus)
                fast_ok = False
    if fast_ok:
        a_c = om_c.real if om_is_c else om_c
        if bool(live.all()):
            a_live = a_c.ravel()
            g_live = (-om_c.imag).ravel() if om_is_c else None
        else:
            a_live = a_c[live]
            g_live = (-om_c.imag[live]) if om_is_c else None
        if a_live.size == 0:
            return 0, 0, 0, 0, 0, has_sel, a_min, a_max, g_min, g_max
        a_lo = float(a_live.min())
        a_hi = float(a_live.max())
        if om_is_c:
            g_lo = float(g_live.min())
            g_hi = float(g_live.max())
            n_bad = (
                0 if (a_lo > 0.0 and g_lo >= 0.0)
                else int(np.count_nonzero((a_live <= 0.0) | (g_live < 0.0)))
            )
            for s_idx, bnd in enumerate(sel_bounds):
                if (
                    a_hi <= bnd[0] or a_lo > bnd[1]
                    or g_hi < bnd[2] or g_hi <= bnd[3]
                    or g_lo >= bnd[4] or g_lo > bnd[5]
                ):
                    continue
                if (
                    a_lo > bnd[0] and a_hi <= bnd[1]
                    and g_lo >= bnd[2] and g_lo > bnd[3]
                    and g_hi < bnd[4] and g_hi <= bnd[5]
                ):
                    has_sel[s_idx] = True
                    a_min[s_idx], a_max[s_idx] = a_lo, a_hi
                    g_min[s_idx], g_max[s_idx] = g_lo, g_hi
                    continue
                m = (
                    (a_live > bnd[0]) & (a_live <= bnd[1])
                    & (g_live >= bnd[2]) & (g_live > bnd[3])
                    & (g_live < bnd[4]) & (g_live <= bnd[5])
                )
                if np.any(m):
                    has_sel[s_idx] = True
                    am = a_live[m]
                    gm = g_live[m]
                    a_min[s_idx], a_max[s_idx] = float(am.min()), float(am.max())
                    g_min[s_idx], g_max[s_idx] = float(gm.min()), float(gm.max())
        else:
            n_bad = 0 if a_lo > 0.0 else int(np.count_nonzero(a_live <= 0.0))
            for s_idx, bnd in enumerate(sel_bounds):
                if not real_g_ok[s_idx] or a_hi <= bnd[0] or a_lo > bnd[1]:
                    continue
                if a_lo > bnd[0] and a_hi <= bnd[1]:
                    has_sel[s_idx] = True
                    a_min[s_idx], a_max[s_idx] = a_lo, a_hi
                    g_min[s_idx], g_max[s_idx] = 0.0, 0.0
                    continue
                m = (a_live > bnd[0]) & (a_live <= bnd[1])
                if np.any(m):
                    has_sel[s_idx] = True
                    am = a_live[m]
                    a_min[s_idx], a_max[s_idx] = float(am.min()), float(am.max())
                    g_min[s_idx], g_max[s_idx] = 0.0, 0.0
        return nf_om, nf_b, nf_d, nf_bres, n_bad, has_sel, a_min, a_max, g_min, g_max

    # Rare non-finite error path: exact elementwise accounting.
    b_is_c = np.iscomplexobj(b_c)
    fin_om = (
        (np.isfinite(om_c.real) & np.isfinite(om_c.imag))
        if om_is_c else np.isfinite(om_c)
    )
    nf_om = int(np.count_nonzero(~fin_om))
    fin_b = (
        (np.isfinite(b_c.real) & np.isfinite(b_c.imag))
        if b_is_c else np.isfinite(b_c)
    )
    nf_b = int(np.count_nonzero(~fin_b))
    nf_d = 0
    if d_c is None:
        b_res_c = b_c
        fin_bres = fin_b
    else:
        d_is_c = np.iscomplexobj(d_c)
        fin_d = (
            (np.isfinite(d_c.real) & np.isfinite(d_c.imag))
            if d_is_c else np.isfinite(d_c)
        )
        nf_d = int(np.count_nonzero(~fin_d))
        if cached_pm is not None:
            plus, minus = cached_pm
        else:
            plus = b_c + d_c
            minus = b_c - d_c
        b_res_c = np.where(np.abs(plus) > 0.0, plus, minus)
        fin_bres = (
            (np.isfinite(b_res_c.real) & np.isfinite(b_res_c.imag))
            if np.iscomplexobj(b_res_c) else np.isfinite(b_res_c)
        )
    nf_bres = int(np.count_nonzero(~fin_bres))
    live = fin_bres & (np.abs(b_res_c) > 0.0)
    a_c = om_c.real if om_is_c else om_c
    if om_is_c:
        g_c = -om_c.imag
        n_bad = int(np.count_nonzero(live & ((a_c <= 0.0) | (g_c < 0.0))))
    else:
        n_bad = int(np.count_nonzero(live & (a_c <= 0.0)))
    a_live = a_c[live]
    if a_live.size > 0:
        if om_is_c:
            g_live = g_c[live]
            for s_idx, bnd in enumerate(sel_bounds):
                m = (
                    (a_live > bnd[0]) & (a_live <= bnd[1])
                    & (g_live >= bnd[2]) & (g_live > bnd[3])
                    & (g_live < bnd[4]) & (g_live <= bnd[5])
                )
                if np.any(m):
                    has_sel[s_idx] = True
                    am = a_live[m]
                    gm = g_live[m]
                    a_min[s_idx], a_max[s_idx] = float(am.min()), float(am.max())
                    g_min[s_idx], g_max[s_idx] = float(gm.min()), float(gm.max())
        else:
            for s_idx, bnd in enumerate(sel_bounds):
                if not real_g_ok[s_idx]:
                    continue
                m = (a_live > bnd[0]) & (a_live <= bnd[1])
                if np.any(m):
                    has_sel[s_idx] = True
                    am = a_live[m]
                    a_min[s_idx], a_max[s_idx] = float(am.min()), float(am.max())
                    g_min[s_idx], g_max[s_idx] = 0.0, 0.0
    return nf_om, nf_b, nf_d, nf_bres, n_bad, has_sel, a_min, a_max, g_min, g_max


def _run_pole_census_reduction(
    batch_iter,
    branches,
    *,
    regularization_width_ry,
    edge_factor,
    extra_edges=None,
    has_odd: bool = False,
    pole_idx: int = 0,
    io_err_guard=None,
) -> dict:
    """Shared host-chunk pole census, process all-gather, validation, and bound merge.

    ``batch_iter`` yields ``(tasks, total_bytes)`` where each task is
    ``(om_chunk, b_chunk, b_odd_chunk_or_none)``. Optional ``io_err_guard`` is
    ``(is_io_err_fn, agree_err_fn)`` for deadlock-free disk error agreement before
    the collective ``all_gather_processes``.
    """
    from common import collectives as _coll
    from .sigma_windows import _geometry

    _omega_max, _eta, _edges, selectors = _geometry(
        branches, regularization_width_ry, edge_factor,
    )
    if extra_edges:
        for edge in extra_edges:
            for key, sel_b in pole_edge_selectors(edge):
                selectors[key] = sel_b
    sel_names = tuple(selectors.keys())
    sel_bounds = tuple(np.asarray(selectors[k], dtype=np.float64) for k in sel_names)
    real_g_ok = tuple(
        bool(0.0 >= bnd[2] and 0.0 > bnd[3] and 0.0 < bnd[4] and 0.0 <= bnd[5])
        for bnd in sel_bounds
    )
    n_sel = len(sel_names)
    nf_om = nf_b = nf_d = nf_bres = n_bad = 0
    has_sel = np.zeros(n_sel, dtype=bool)
    a_min = np.full(n_sel, np.inf, dtype=np.float64)
    a_max = np.full(n_sel, -np.inf, dtype=np.float64)
    g_min = np.full(n_sel, np.inf, dtype=np.float64)
    g_max = np.full(n_sel, -np.inf, dtype=np.float64)

    read_err: BaseException | None = None
    try:
        for tasks, batch_bytes in batch_iter:
            if not tasks:
                continue
            nw = _cpu_pool_workers(len(tasks), int(batch_bytes)) if len(tasks) > 1 else 1
            res = _coll._host_pool_map(
                lambda t: _census_pole_chunk(t[0], t[1], t[2], sel_bounds, real_g_ok),
                tasks,
                workers=nw,
            )
            for (c_nf_om, c_nf_b, c_nf_d, c_nf_bres, c_n_bad,
                 c_has, c_amin, c_amax, c_gmin, c_gmax) in res:
                nf_om += c_nf_om
                nf_b += c_nf_b
                nf_d += c_nf_d
                nf_bres += c_nf_bres
                n_bad += c_n_bad
                if n_sel and bool(np.any(c_has)):
                    has_sel |= c_has
                    np.minimum(a_min, c_amin, out=a_min)
                    np.maximum(a_max, c_amax, out=a_max)
                    np.minimum(g_min, c_gmin, out=g_min)
                    np.maximum(g_max, c_gmax, out=g_max)
    except Exception as exc:  # noqa: BLE001
        if io_err_guard is not None and io_err_guard[0](exc):
            read_err = exc
        else:
            raise

    if io_err_guard is not None:
        io_err_guard[1](read_err)

    payload_local = np.empty((n_sel + 1, 5), dtype=np.float64)
    payload_local[0] = (nf_om, nf_b, nf_d, nf_bres, n_bad)
    if n_sel:
        payload_local[1:, 0] = has_sel.astype(np.float64)
        payload_local[1:, 1], payload_local[1:, 2] = a_min, a_max
        payload_local[1:, 3], payload_local[1:, 4] = g_min, g_max
    all_payload = _coll.all_gather_processes(payload_local)
    counts_glob = np.sum(all_payload[:, 0, :], axis=0, dtype=np.float64)
    bad_ds = [
        nm for nm, flg in (
            ("Omega_p", int(counts_glob[0])),
            ("B_p", int(counts_glob[1])),
            ("B_odd_p", int(counts_glob[2]) if has_odd else 0),
        )
        if flg
    ]
    if bad_ds:
        p_i = int(pole_idx)
        raise ValueError(
            "MPA streamed pole slab contains non-finite payload before window "
            f"planning/execution: pole_range=[{p_i},{p_i + 1}), datasets={bad_ds}"
        )
    if int(counts_glob[3]):
        raise ValueError(f"MPA fit contains {int(counts_glob[3])} nonfinite residues")
    if int(counts_glob[4]):
        raise ValueError(
            f"MPA fit contains {int(counts_glob[4])} unsupported live poles with "
            "Re Omega <= 0 or Im Omega > 0"
        )
    all_stats = all_payload[:, 1:, :]
    return {
        name: (
            None if not bool(np.any(all_stats[:, s_idx, 0] > 0.5)) else (
                float(np.min(all_stats[:, s_idx, 1])),
                float(np.max(all_stats[:, s_idx, 2])),
                float(np.min(all_stats[:, s_idx, 3])),
                float(np.max(all_stats[:, s_idx, 4])),
            )
        )
        for s_idx, name in enumerate(sel_names)
    }


def _resolve_logical_mu_mask(
    mu_shape: tuple[int, int],
    n_mu: int,
    mesh_xy,
    *,
    already_packed: bool,
    active_mask,
    axis,
    label: str = "MemoryPoleSource",
) -> tuple[np.ndarray, bool]:
    """Validate padded/packed ``mu`` extents and return ``(mask_1d, is_packed_mask)``."""
    from runtime.padding import padded_mu_extent

    if already_packed and active_mask is not None:
        mask_np = np.asarray(active_mask, dtype=bool)
        if mask_np.ndim != 1 or mu_shape != (mask_np.size, mask_np.size):
            raise ValueError(
                f"{label}: packed mu extent {mu_shape} does not match active_mask length {mask_np.size}"
            )
        if int(np.count_nonzero(mask_np)) != n_mu:
            raise ValueError(
                f"{label}: active_mask has {int(np.count_nonzero(mask_np))} active slots; expected n_mu = {n_mu}"
            )
        return mask_np, True
    n_pad = int(padded_mu_extent(n_mu, mesh_xy) if axis is None else axis.carrier)
    if mu_shape != (n_pad, n_pad):
        raise ValueError(
            f"{label}: mu extent {mu_shape} is not the store's read extent ({n_pad}, {n_pad}) for n_mu = {n_mu}"
        )
    return np.arange(n_pad) < n_mu, False


class MemoryPoleSource:
    """Fitted poles handed to the Sigma executor in memory: PoleReader's batch interface, no store.

    Fields are ``(n_p, n_q, n_mu_pad, n_mu_pad)`` in Ry on ``P(None, None,
    'x', 'y')``, with the full-BZ q axis.  Entries past ``n_mu_logical`` (or
    inactive slots of ``active_mask`` when ``already_packed=True``) are zeroed
    once here; that is what the store round trip gave, since the store keeps
    only the logical extent and its reads zero-fill the padding.  Batches are
    device slices of the resident fields.  Nothing is gathered, copied to host,
    or written. ``consume=True`` transfers the input buffers to the pad-safe
    fields; callers must not read them afterward.  ``already_packed=True``
    declares that the fields already live in ``meta.mu_basis``'s packed
    centroid order so the executor skips redundant unpack/repack round trips.

    ``axis``: a ``runtime.padding.PaddedAxis`` naming the operator extent
    when it is not the centroid axis -- the plane-wave response sphere
    (``gw.plane_wave_screening.SphereScreening.axis``).
    ``q_wedge``: the carrier the executor wraps each residue batch in
    (``dataclasses.replace(q_wedge, values=None, load=None,
    trs_rule="pair_transpose").with_load(mesh)``, then ``values=B``): the ISDF
    ``QirrOperator``, or the plane-wave ``SphereResidues`` whose load is the
    pair convolution's tables (its τ body reads W on the q-IBZ through them).
    """

    def __init__(self, Omega_p, B_p, B_odd_p=None, *, n_mu_logical=None, mesh_xy,
                 provenance, q_wedge=None, axis=None, consume=False,
                 already_packed=False, active_mask=None, host_staged=False,
                 owns_disk_spills: bool | None = None):
        from common import collectives as _coll

        self.host_staged = bool(host_staged)
        self.owns_disk_spills = False
        self.mesh_xy = mesh_xy
        self.already_packed = bool(already_packed)
        n_mu = int(axis.logical if n_mu_logical is None else n_mu_logical)
        sharding_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        self._sharding_4d = sharding_4d

        self._omega_store: QStoreBase | None = None
        self._b_store: QStoreBase | None = None
        self._b_odd_store: QStoreBase | None = None

        if self.host_staged:
            om_st = _wrap_staged_store(Omega_p, mesh_xy)
            b_st = _wrap_staged_store(B_p, mesh_xy)
            if om_st is None or b_st is None:
                raise TypeError(
                    "MemoryPoleSource(host_staged=True) requires staged QStore/QSpillBase inputs for Omega/B"
                )
            d_st = None
            if B_odd_p is not None:
                d_st = _wrap_staged_store(B_odd_p, mesh_xy)
                if d_st is None:
                    raise TypeError(
                        "MemoryPoleSource(host_staged=True) requires staged QStore/QSpillBase or None for B_odd"
                    )
            raw_shape = tuple(int(n) for n in om_st.shape)
            if len(raw_shape) != 3 or tuple(int(n) for n in b_st.shape) != raw_shape or (
                    d_st is not None and tuple(int(n) for n in d_st.shape) != raw_shape):
                raise ValueError(
                    "MemoryPoleSource(host_staged=True): Omega/B/B_odd stores must share "
                    f"one (n_q, mu, nu) shape; got {raw_shape}, {tuple(b_st.shape)}, "
                    f"{None if d_st is None else tuple(d_st.shape)}"
                )
            shape = (1, *raw_shape)
            sharding_3d = NamedSharding(mesh_xy, P(None, "x", "y"))
            mask_1d, _ = _resolve_logical_mu_mask(
                shape[2:], n_mu, mesh_xy,
                already_packed=self.already_packed, active_mask=active_mask, axis=axis,
            )

            from common.q_sweep import allocate_q_spill_output, staged_q_sweep

            nq_tot = raw_shape[0]
            def _alloc_pole_dst(src_st: QStoreBase, tag: str) -> QStoreBase:
                return allocate_q_spill_output(
                    raw_shape, src_st.dtype, sharding_3d,
                    tier=src_st.tier,
                    source_hint=(src_st, om_st, b_st, d_st),
                    tag=tag,
                    as_q_store=True,
                )

            _owned_dsts: list[QStoreBase] = []
            om_dst_st = b_dst_st = d_dst_st = None
            try:
                if consume and om_st.writable and b_st.writable and (
                    d_st is None or d_st.writable
                ):
                    om_dst_st, b_dst_st, d_dst_st = om_st, b_st, d_st
                else:
                    om_dst_st = _alloc_pole_dst(om_st, "pole_om")
                    _owned_dsts.append(om_dst_st)
                    b_dst_st = _alloc_pole_dst(b_st, "pole_b")
                    _owned_dsts.append(b_dst_st)
                    if d_st is not None:
                        d_dst_st = _alloc_pole_dst(d_st, "pole_bodd")
                        _owned_dsts.append(d_dst_st)

                if _coll.can_stream_host_disjoint(
                    (om_st.raw, b_st.raw, None if d_st is None else d_st.raw), mesh_xy,
                    required_spec=P(None, "x", "y"), require_mesh_match=True,
                ):
                    idx_map = sharding_3d.addressable_devices_indices_map(raw_shape)
                    dev_masks = {}
                    for dev, slices in idx_map.items():
                        rm = mask_1d[slices[1]]
                        cm = mask_1d[slices[2]]
                        dev_masks[dev] = (rm, cm, bool(np.all(rm)), bool(np.all(cm)))

                    _CPU_CHUNK_BYTES = 16 * 1024 * 1024

                    def _slot_is_dirty(arr: np.ndarray, rm, cm, all_r: bool, all_c: bool, n_workers: int) -> bool:
                        if all_r and all_c:
                            return False
                        loc_r, loc_c = int(arr.shape[1]), int(arr.shape[2])
                        step_r = max(1, _CPU_CHUNK_BYTES // max(1, loc_c * int(arr.dtype.itemsize)))
                        chk_tasks = [
                            (arr[:, r0:min(loc_r, r0 + step_r), :],
                             rm[r0:min(loc_r, r0 + step_r)], cm, all_r, all_c)
                            for r0 in range(0, loc_r, step_r)
                        ]
                        return any(
                            _coll._host_pool_map(
                                lambda t: _pad_chunk_has_nonzero(*t),
                                chk_tasks,
                                workers=n_workers,
                            )
                        )

                    local_counts = np.zeros((nq_tot, 2), dtype=np.int64)
                    om_inplace, b_inplace, d_inplace = (om_dst_st is om_st), (b_dst_st is b_st), (d_dst_st is d_st)
                    om_is_disk = om_st.tier == "disk"
                    b_is_disk = b_st.tier == "disk"
                    d_is_disk = d_st is not None and d_st.tier == "disk"
                    om_dst_disk = om_dst_st.tier == "disk"
                    b_dst_disk = b_dst_st.tier == "disk"
                    d_dst_disk = d_dst_st is not None and d_dst_st.tier == "disk"
                    _sample_bytes = (
                        int(raw_shape[1]) * int(raw_shape[2]) * 16 * (3 if d_st is not None else 2)
                        // max(1, int(mesh_xy.devices.size))
                    )
                    _n_workers = _cpu_pool_workers(
                        max(2, (_sample_bytes * max(1, nq_tot)) // _CPU_CHUNK_BYTES),
                        _sample_bytes * max(1, nq_tot),
                    )
                    # Flush input disk stores symmetrically before entering the zero-collective loop
                    # so a 1-rank exception mid-loop cannot mismatch q_disk_spill.read vs flush.
                    for _src in (om_st, b_st, d_st):
                        if _src is not None and _src.tier == "disk":
                            _src.flush(agree=True)
                    loop_err: BaseException | None = None
                    try:
                        def _prep_field(buf, is_disk: bool, in_place: bool, dst_disk: bool,
                                        rm, cm, all_r: bool, all_c: bool, cur_write: bool):
                            arr = np.asarray(buf)
                            need_w = cur_write
                            if not is_disk and not (in_place and all_r and all_c):
                                if (not in_place) or (
                                    not arr.flags.writeable
                                    and _slot_is_dirty(arr, rm, cm, all_r, all_c, _n_workers)
                                ):
                                    c_arr = np.empty(arr.shape, dtype=arr.dtype, order="C")
                                    _coll._parallel_copy_2d(c_arr, arr)
                                    arr = c_arr
                            if in_place and dst_disk and not need_w:
                                if _slot_is_dirty(arr, rm, cm, all_r, all_c, _n_workers):
                                    need_w = True
                            return arr, need_w

                        for q, (om_slot, b_slot, d_slot) in _iter_q_store_slots(
                            om_st, b_st, d_st, flush_in=False, agree=False,
                        ):
                            om_out_map, b_out_map, d_out_map = {}, {}, {}
                            om_need_w = not om_inplace
                            b_need_w = not b_inplace
                            d_need_w = d_dst_st is not None and not d_inplace
                            q_tasks: list[tuple] = []
                            for dev, om_buf in om_slot.items():
                                rm, cm, all_r, all_c = dev_masks[dev]
                                om_arr, om_need_w = _prep_field(
                                    om_buf, om_is_disk, om_inplace, om_dst_disk, rm, cm, all_r, all_c, om_need_w,
                                )
                                b_arr, b_need_w = _prep_field(
                                    b_slot[dev], b_is_disk, b_inplace, b_dst_disk, rm, cm, all_r, all_c, b_need_w,
                                )
                                d_arr = None
                                if d_slot is not None:
                                    d_arr, d_need_w = _prep_field(
                                        d_slot[dev], d_is_disk, d_inplace, d_dst_disk, rm, cm, all_r, all_c, d_need_w,
                                    )
                                om_out_map[dev], b_out_map[dev] = om_arr, b_arr
                                if d_arr is not None:
                                    d_out_map[dev] = d_arr
                                local_rows, local_cols = int(om_arr.shape[1]), int(om_arr.shape[2])
                                chunk_rows = max(1, _CPU_CHUNK_BYTES // max(1, local_cols * 16))
                                need_zero = (not all_r or not all_c) and (
                                    om_arr.flags.writeable
                                    or b_arr.flags.writeable
                                    or (d_arr is not None and d_arr.flags.writeable)
                                )
                                for r0 in range(0, local_rows, chunk_rows):
                                    r1 = min(local_rows, r0 + chunk_rows)
                                    q_tasks.append((
                                        om_arr[:, r0:r1, :],
                                        b_arr[:, r0:r1, :],
                                        None if d_arr is None else d_arr[:, r0:r1, :],
                                        rm[r0:r1],
                                        cm,
                                        True if not need_zero else all_r,
                                        True if not need_zero else all_c,
                                    ))
                            q_res = _coll._host_pool_map(
                                lambda t: _zero_and_validate_pole_chunk(*t),
                                q_tasks,
                                workers=_n_workers,
                            )
                            for nf_c, bc_c in q_res:
                                local_counts[q, 0] += nf_c
                                local_counts[q, 1] += bc_c
                            if (not om_dst_disk) or om_need_w:
                                om_dst_st.put_host(q, om_out_map)
                            if (not b_dst_disk) or b_need_w:
                                b_dst_st.put_host(q, b_out_map)
                            if d_dst_st is not None and ((not d_dst_disk) or d_need_w):
                                d_dst_st.put_host(q, d_out_map)
                    except BaseException as exc:  # noqa: BLE001
                        loop_err = exc
                        raise
                    finally:
                        if loop_err is not None:
                            for _src in (om_st, b_st, d_st):
                                if _src is not None and _src.tier == "disk" and hasattr(_src.raw, "clear_prefetch"):
                                    _src.raw.clear_prefetch()
                        agreed_raws: list[tuple[object, BaseException]] = []
                        io_err: BaseException | None = None
                        for _dst in (om_dst_st, b_dst_st, d_dst_st):
                            if _dst is None or _dst.tier != "disk":
                                continue
                            try:
                                _dst.flush(agree=False)
                            except BaseException as fl_exc:  # noqa: BLE001
                                if hasattr(_dst.raw, "record_io_error"):
                                    _dst.raw.record_io_error(fl_exc)
                                if io_err is None:
                                    io_err = fl_exc
                            if hasattr(_dst.raw, "current_io_error"):
                                err_d = _dst.raw.current_io_error()
                                if err_d is not None:
                                    agreed_raws.append((_dst.raw, err_d))
                                    if io_err is None:
                                        io_err = err_d
                        for _src in (om_st, b_st, d_st):
                            if (
                                _src is not None
                                and _src.tier == "disk"
                                and hasattr(_src.raw, "current_io_error")
                            ):
                                err_s = _src.raw.current_io_error()
                                if err_s is not None:
                                    agreed_raws.append((_src.raw, err_s))
                                    if io_err is None:
                                        io_err = err_s
                        try:
                            _coll.agree_io_error(
                                io_err or loop_err,
                                path="memory_pole_source",
                                stage="memory_pole_source.init",
                            )
                        except RuntimeError:
                            if loop_err is None:
                                raise
                        finally:
                            # Mirror CollectiveIOGuard.agree_io(): clear latched errors
                            # once agreed across ranks so subsequent teardown does not
                            # re-surface a stale _io_err.
                            for _raw, _err in agreed_raws:
                                if callable(getattr(_raw, "clear_io_error", None)):
                                    _raw.clear_io_error(_err)
                                elif hasattr(_raw, "_worker_err") and _raw._worker_err is _err:
                                    _raw._worker_err = None
                    local_totals = np.asarray(
                        [int(local_counts[:, 0].sum()), int(local_counts[:, 1].sum())],
                        dtype=np.int64,
                    )
                    global_totals = np.sum(
                        _coll.all_gather_processes(local_totals), axis=0, dtype=np.int64)
                    if int(global_totals[0]) or int(global_totals[1]):
                        global_counts = np.sum(
                            _coll.all_gather_processes(local_counts), axis=0, dtype=np.int64)
                        for q in range(nq_tot):
                            where = f"MemoryPoleSource[host_staged, q={q}]"
                            if int(global_counts[q, 0]):
                                raise ValueError(
                                    f"{where} refuses {int(global_counts[q, 0])} non-finite pole/residue elements")
                            if int(global_counts[q, 1]):
                                raise ValueError(
                                    f"{where} refuses {int(global_counts[q, 1])} live poles with Re Omega <= 0 "
                                    "or Im Omega > 0")
                else:
                    if self.already_packed and active_mask is not None:
                        mask_dev = device_put_process_local_cached(
                            mask_1d, NamedSharding(mesh_xy, P()))
                        keep_fn = _active_mu_fn(sharding_3d, True)
                        keep_extra = (mask_dev,)
                    else:
                        keep_fn = _logical_mu_fn(sharding_3d, n_mu, True)
                        keep_extra = ()
                    def _mask_validate_step(chunk_in, q_chunk, _pc, _reload):
                        om_q = b_q = d_q = None
                        try:
                            om_q = keep_fn(chunk_in[0], *keep_extra)
                            b_q = keep_fn(chunk_in[1], *keep_extra)
                            d_q = None if chunk_in[2] is None else keep_fn(chunk_in[2], *keep_extra)
                            refuse_bad_pole_fields(
                                om_q[None], b_q[None], None if d_q is None else d_q[None],
                                where=f"MemoryPoleSource[host_staged, q={q_chunk[0]}]",
                            )
                            return (om_q, b_q, d_q)
                        except BaseException:
                            for _arr in (om_q, b_q, d_q):
                                _coll.release_host_spill(_arr)
                            raise

                    staged_q_sweep(
                        range(nq_tot), mesh_xy=mesh_xy, batch_q=1,
                        inputs=(om_st, b_st, d_st),
                        outputs=(om_dst_st, b_dst_st, d_dst_st),
                        step_fn=_mask_validate_step,
                        cleanup_outputs_on_error=False,
                    )
            except BaseException:
                for _od in _owned_dsts:
                    _od.release()
                raise
            self._omega_store = om_dst_st
            self._b_store = b_dst_st
            self._b_odd_store = d_dst_st
            self.Omega = om_dst_st.raw
            self.B = b_dst_st.raw
            self.B_odd = None if d_dst_st is None else d_dst_st.raw
            _has_owned_disk = any(x.tier == "disk" for x in _owned_dsts)
            self.owns_disk_spills = bool(owns_disk_spills) if owns_disk_spills is not None else _has_owned_disk
        else:
            shape = tuple(int(n) for n in Omega_p.shape)
            if len(shape) != 4 or tuple(B_p.shape) != shape or (
                    B_odd_p is not None and tuple(B_odd_p.shape) != shape):
                raise ValueError(
                    "MemoryPoleSource: Omega/B/B_odd must share one "
                    f"(n_p, n_q, mu, nu) shape; got {shape}, {tuple(B_p.shape)}, "
                    f"{None if B_odd_p is None else tuple(B_odd_p.shape)}")
            mask_1d, is_packed_mask = _resolve_logical_mu_mask(
                shape[2:], n_mu, mesh_xy,
                already_packed=self.already_packed, active_mask=active_mask, axis=axis,
            )
            if is_packed_mask:
                mask_dev = device_put_process_local_cached(
                    mask_1d, NamedSharding(mesh_xy, P()))
                keep_fn = _active_mu_fn(sharding_4d, consume)
                keep_extra = (mask_dev,)
            else:
                keep_fn = _logical_mu_fn(sharding_4d, n_mu, consume)
                keep_extra = ()

            def field(a, *, consume=consume):
                if a is None:
                    return None
                out = _run_priced(keep_fn, a, *keep_extra, mesh=mesh_xy,
                                  label="Sigma logical pole mask")
                if consume:
                    out.block_until_ready()
                    if not a.is_deleted():
                        a.delete()
                return out
            self.Omega = field(Omega_p)
            self.B = field(B_p)
            self.B_odd = field(B_odd_p)
            refuse_bad_pole_fields(
                self.Omega, self.B, self.B_odd, where="MemoryPoleSource")
        self.n_poles = shape[0]
        # The q wedge the fields live on (the GN fit's), or None: full zone.
        self.q_wedge = q_wedge
        self.ledger = {
            "n_p": shape[0], "n_q": shape[1], "n_mu": n_mu,
            "ordered_residues": B_odd_p is not None,
            "q_storage": "full" if q_wedge is None and axis is None else "ibz",
            "energy_unit": "Ry",
            "provenance": dict(provenance),
        }

    def _sync_staged_stores(self):
        """Return ``(om_st, b_st, d_st)`` synchronized with current ``self.Omega/B/B_odd`` attrs."""
        if self.Omega is None or self.B is None:
            raise RuntimeError("MemoryPoleSource: host-staged poles were already released")
        if self._omega_store is None or self._omega_store.raw is not self.Omega:
            self._omega_store = wrap_q_store(self.Omega, mesh_xy=self.mesh_xy)
        if self._b_store is None or self._b_store.raw is not self.B:
            self._b_store = wrap_q_store(self.B, mesh_xy=self.mesh_xy)
        if self.B_odd is None:
            self._b_odd_store = None
        elif self._b_odd_store is None or self._b_odd_store.raw is not self.B_odd:
            self._b_odd_store = wrap_q_store(self.B_odd, mesh_xy=self.mesh_xy)
        return self._omega_store, self._b_store, self._b_odd_store

    def summarize_host_staged(self, branches, *, regularization_width_ry, edge_factor,
                              extra_edges=None):
        """Exact pole census over host-staged :class:`QStore` poles (0 B H2D on disjoint P(None,'x','y'))."""
        from common import collectives as _coll

        if not self.host_staged:
            raise RuntimeError("summarize_host_staged called on resident MemoryPoleSource")
        om_st, b_st, d_st = self._sync_staged_stores()
        nq = int(om_st.shape[0])
        if _coll.can_stream_host_disjoint(
            (om_st.raw, b_st.raw, None if d_st is None else d_st.raw), self.mesh_xy,
            required_spec=P(None, "x", "y"), require_mesh_match=True,
        ):
            if b_st.shape != om_st.shape:
                raise ValueError("Omega_poles and B_poles must have identical shapes")
            _CPU_CHUNK_BYTES = 16 * 1024 * 1024

            def _iter_batches():
                for _q, (om_slot, b_slot, d_slot) in _iter_q_store_slots(
                    om_st, b_st, d_st, flush_in=True,
                ):
                    q_tasks: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
                    q_bytes = 0
                    for dev, om_buf in om_slot.items():
                        om_arr = np.asarray(om_buf)
                        b_arr = np.asarray(b_slot[dev])
                        d_arr = None if d_slot is None else np.asarray(d_slot[dev])
                        q_bytes += (
                            int(om_arr.nbytes) + int(b_arr.nbytes)
                            + (0 if d_arr is None else int(d_arr.nbytes))
                        )
                        local_rows, local_cols = int(om_arr.shape[1]), int(om_arr.shape[2])
                        chunk_rows = max(1, _CPU_CHUNK_BYTES // max(1, local_cols * 16))
                        for r0 in range(0, local_rows, chunk_rows):
                            r1 = min(local_rows, r0 + chunk_rows)
                            q_tasks.append((
                                om_arr[:, r0:r1, :],
                                b_arr[:, r0:r1, :],
                                None if d_arr is None else d_arr[:, r0:r1, :],
                            ))
                    yield q_tasks, q_bytes * max(1, nq)

            merged = _run_pole_census_reduction(
                _iter_batches(),
                branches,
                regularization_width_ry=regularization_width_ry,
                edge_factor=edge_factor,
                extra_edges=extra_edges,
                has_odd=(d_st is not None),
                pole_idx=0,
            )
            return ((0, merged),)

        from common.q_sweep import staged_q_sweep

        merged: dict = {}

        def _summary_step(chunk_in, _qc, _pc, _reload):
            nonlocal merged
            om_q = chunk_in[0][None, ...]
            b_q = chunk_in[1][None, ...]
            d_q = None if chunk_in[2] is None else chunk_in[2][None, ...]
            b_res_q = None
            try:
                _refuse_nonfinite_pole_slab(0, om_q, b_q, d_q)
                b_res_q = _geometry_residue(b_q, d_q)
                slab_q = summarize_sigma_poles(
                    om_q, b_res_q, branches,
                    regularization_width_ry=regularization_width_ry,
                    edge_factor=edge_factor, pole_offset=0,
                )
                if extra_edges:
                    slab_q = _augment_mpa_pole_summaries(slab_q, om_q, b_res_q, extra_edges)
                merged = _merge_pole_summary(merged, slab_q[0][1])
            finally:
                for arr in (om_q, b_q, d_q, b_res_q):
                    if isinstance(arr, jax.Array) and not arr.is_deleted():
                        arr.delete()
            return None

        staged_q_sweep(
            range(nq), mesh_xy=self.mesh_xy, batch_q=1,
            inputs=(om_st, b_st, d_st),
            outputs=(), step_fn=_summary_step,
        )
        return ((0, merged),)

    def _read_staged_fields(self, read_fn, *, include_odd: bool, label: str):
        if not self.host_staged:
            raise RuntimeError(f"{label} called on resident MemoryPoleSource")
        om_st, b_st, d_st = self._sync_staged_stores()
        om_s = b_s = d_s = None
        try:
            om_s = read_fn(om_st)
            b_s = read_fn(b_st)
            d_s = read_fn(d_st) if (include_odd and d_st is not None) else None
            return om_s, b_s, d_s
        except BaseException:
            for arr in (d_s, b_s, om_s):
                if isinstance(arr, jax.Array) and not arr.is_deleted():
                    arr.delete()
            raise

    def read_row_slab(self, slab_start: int, slab_rows: int, *, include_odd: bool = True,
                      consume: bool = False):
        """Stage one local-row slab ``[slab_start, slab_start + slab_rows)`` to devices."""
        return self._read_staged_fields(
            lambda st: st.get_subtile(
                slab_start, slab_rows, 0, _store_local_cols(st, self.mesh_xy),
                self._sharding_4d, consume=bool(consume),
            ),
            include_odd=include_odd, label="read_row_slab",
        )

    def read_subtile_2d(self, rs: int, S_mu: int, cs: int, S_nu: int, *,
                        include_odd: bool = True, consume: bool = False):
        """Stage one 2D sub-tile ``[rs:rs+S_mu, cs:cs+S_nu]`` from staged :class:`QStore`s."""
        return self._read_staged_fields(
            lambda st: st.get_subtile(rs, S_mu, cs, S_nu, self._sharding_4d, consume=bool(consume)),
            include_odd=include_odd, label="read_subtile_2d",
        )

    def release(self):
        """Delete resident device or host-staged pole buffers once their final consumer finishes."""
        from common import collectives as _coll
        for st_attr, raw_attr in (
            ("_omega_store", "Omega"),
            ("_b_store", "B"),
            ("_b_odd_store", "B_odd"),
        ):
            st = getattr(self, st_attr, None)
            raw = getattr(self, raw_attr, None)
            if st is not None:
                st.release()
                setattr(self, st_attr, None)
                if raw is not None and raw is not st.raw:
                    _coll.release_host_spill(raw)
            elif raw is not None:
                _coll.release_host_spill(raw)
            setattr(self, raw_attr, None)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read(self, pole_slice=None, *, unfold=False, return_sharded=False,
             to_unit=None, include_odd=False, consume=False):
        if not return_sharded or to_unit not in (None, "Ry"):
            raise ValueError(
                "MemoryPoleSource serves sharded Ry batches only; got "
                f"return_sharded={return_sharded}, to_unit={to_unit!r}")
        if unfold and self.q_wedge is not None:
            raise ValueError(
                "MemoryPoleSource: the fields are on the q wedge; the Sigma "
                "executor reads them there (unfold=False) and unfolds on load")
        lo, hi = _pole_range(self.ledger, pole_slice, "MemoryPoleSource.read")
        if self.host_staged:
            if self.Omega is None or self.B is None:
                raise RuntimeError("MemoryPoleSource: host-staged poles were already released")
            px = int(self.mesh_xy.shape["x"])
            local_rows = int(self.Omega.shape[1]) // px
            do_consume = bool(consume and int(hi) >= int(self.n_poles))
            om_full, b_full, d_full = self.read_row_slab(
                0, local_rows, include_odd=include_odd, consume=do_consume)
            if do_consume:
                self.release()
            take = ((lambda x: x) if (lo, hi) == (0, self.n_poles)
                    else (lambda x: x[lo:hi]))
            return take(om_full), take(b_full), (None if d_full is None else take(d_full))
        take = ((lambda x: x) if (lo, hi) == (0, self.n_poles)
                else (lambda x: x[lo:hi]))
        B_odd = (take(self.B_odd)
                 if include_odd and self.B_odd is not None else None)
        return take(self.Omega), take(self.B), B_odd


@lru_cache(maxsize=16)
def _alloc_p_axis_4d_from_first_program(mesh_xy, n_p: int):
    """Allocate ``(n_p, n_q, S_r, S_c)`` on ``P(None,None,'x','y')`` with slot 0 filled."""
    np_int = int(n_p)
    spec_4d = P(None, None, "x", "y")
    sh_4d = NamedSharding(mesh_xy, spec_4d)

    def _local(first):
        out = jnp.zeros((np_int, *first.shape[1:]), dtype=first.dtype)
        return jax.lax.dynamic_update_slice_in_dim(out, first, 0, axis=0)

    smap = jax.shard_map(
        _local, mesh=mesh_xy, in_specs=spec_4d, out_specs=spec_4d, check_vma=False,
    )
    return jax.jit(smap, in_shardings=sh_4d, out_shardings=sh_4d)


@lru_cache(maxsize=8)
def _update_p_axis_4d_program(mesh_xy):
    """Donated in-place write of ``(1, n_q, S_r, S_c)`` into ``(n_p, n_q, S_r, S_c)``."""
    spec_4d = P(None, None, "x", "y")
    sh_4d = NamedSharding(mesh_xy, spec_4d)
    rep = NamedSharding(mesh_xy, P())

    def _local(dst, part, p_idx):
        return jax.lax.dynamic_update_slice_in_dim(dst, part, p_idx, axis=0)

    smap = jax.shard_map(
        _local, mesh=mesh_xy, in_specs=(spec_4d, spec_4d, P()), out_specs=spec_4d,
        check_vma=False,
    )
    return jax.jit(
        smap, in_shardings=(sh_4d, sh_4d, rep), out_shardings=sh_4d, donate_argnums=(0,),
    )


def _stack_staged_p_axis_4d(mesh_xy, n_p: int, load_one_fn) -> jax.Array:
    """Load ``n_p`` single-pole 4D slabs into one ``(n_p, n_q, S_r, S_c)`` with ``(n_p + 1)`` peak."""
    count = int(n_p)
    if count <= 0:
        raise ValueError(f"_stack_staged_p_axis_4d requires n_p >= 1, got {count}")
    first = load_one_fn(0)
    if count == 1:
        return first
    rep = NamedSharding(mesh_xy, P())
    dst = None
    part = None
    try:
        dst = _alloc_p_axis_4d_from_first_program(mesh_xy, count)(first)
        if isinstance(first, jax.Array) and not first.is_deleted():
            first.delete()
        first = None
        upd = _update_p_axis_4d_program(mesh_xy)
        for idx in range(1, count):
            part = load_one_fn(idx)
            dst = upd(dst, part, device_put_process_local_cached(np.int32(idx), rep))
            if isinstance(part, jax.Array) and not part.is_deleted():
                part.delete()
            part = None
        res = dst
        dst = None
        return res
    finally:
        for _tmp in (first, part, dst):
            if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                _tmp.delete()


class SharedPoleSource:
    """Shared-frequency multi-pole source ``(omega_p, R_p(q))`` for G-space HL-PPM -> ISDF.

    Every pole ``p in 0..K-1`` carries a single positive real frequency
    ``omega_nodes_ry[p]`` shared across all ``(q, mu, nu)`` entries, paired with a
    Hermitian residue matrix ``R_p(q)`` on ``P(None, 'x', 'y')``.

    Storage is either:
    * **Resident**: ``B_poles`` is a 4D ``jax.Array`` ``(K, n_q, mu_pad, mu_pad)`` at
      ``P(None, None, 'x', 'y')`` (``host_staged=False``).
    * **Host/Disk-staged**: ``B_poles`` is a list/tuple of ``K`` 3D ``QSpillBase``
      objects (``QHostSpill`` or ``QDiskSpill``), each ``(n_q, mu_pad, mu_pad)`` at
      ``P(None, 'x', 'y')`` (``host_staged=True``, ``supports_pole_slice=True``).

    ``Omega`` is NEVER materialized as a 4D array on device, host, or disk: it is
    passed directly as a 1D replicated ``(n_p,)`` scalar vector ``P()`` consumed
    natively by :func:`gw.ppm_tau_kernel.build_shared_w_tau`.
    """

    supports_pole_slice = True
    omega_is_scalar = True
    disk_backed = False

    def __init__(
        self,
        omega_nodes_ry,
        B_poles,
        *,
        n_mu_logical: int,
        mesh_xy,
        provenance: dict,
        q_wedge=None,
        pole_live=None,
        already_packed: bool = True,
        active_mask=None,
        consume: bool = False,
        owns_disk_spills: bool | None = None,
    ):
        from common import collectives as _coll

        om_np = np.asarray(omega_nodes_ry, dtype=np.float64).reshape(-1)
        if om_np.size == 0 or not np.all(np.isfinite(om_np)) or not np.all(om_np > 0.0):
            raise ValueError(
                f"SharedPoleSource: omega_nodes_ry must be nonempty finite positive float64; "
                f"got shape={om_np.shape}, min={float(om_np.min()) if om_np.size else None}"
            )
        self.omega_nodes_ry = np.ascontiguousarray(om_np, dtype=np.float64)
        self.n_poles = int(om_np.size)
        self.mesh_xy = mesh_xy
        self.already_packed = bool(already_packed)
        self.q_wedge = q_wedge
        self.B_odd = None
        self.Omega = self.omega_nodes_ry
        self._sharding_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        self._rep_sharding = NamedSharding(mesh_xy, P())
        n_mu = int(n_mu_logical)
        if pole_live is None:
            self.pole_live = np.ones(self.n_poles, dtype=bool)
        else:
            pl = np.asarray(pole_live, dtype=bool).reshape(-1)
            if pl.size != self.n_poles:
                raise ValueError(
                    f"SharedPoleSource: pole_live length {pl.size} != n_poles {self.n_poles}"
                )
            self.pole_live = pl

        self._b_stores: list[QStoreBase | None] | None = None
        if isinstance(B_poles, (list, tuple)):
            if len(B_poles) != self.n_poles:
                raise ValueError(
                    f"SharedPoleSource: len(B_poles)={len(B_poles)} != n_poles={self.n_poles}"
                )
            stores = [_wrap_staged_store(sp, mesh_xy) for sp in B_poles]
            if any(st is None for st in stores):
                raise TypeError(
                    "SharedPoleSource: staged B_poles sequence must contain staged QStore/QSpillBase entries"
                )
            raw_shape = tuple(int(s) for s in stores[0].shape)
            if len(raw_shape) != 3:
                raise ValueError(f"SharedPoleSource: expected 3D staged QStore, got {raw_shape}")
            for p_i, st in enumerate(stores):
                if tuple(int(s) for s in st.shape) != raw_shape:
                    raise ValueError(
                        f"SharedPoleSource: B_poles[{p_i}] shape {tuple(st.shape)} != {raw_shape}"
                    )
            _resolve_logical_mu_mask(
                raw_shape[1:], n_mu, mesh_xy,
                already_packed=self.already_packed, active_mask=active_mask, axis=None,
                label="SharedPoleSource",
            )
            self.host_staged = True
            self._b_stores = stores
            self.B = [st.raw for st in stores]
            self._n_q = int(raw_shape[0])
            self._mu_shape = (int(raw_shape[1]), int(raw_shape[2]))
            has_disk = any(st.tier == "disk" for st in stores)
            self.owns_disk_spills = bool(owns_disk_spills) if owns_disk_spills is not None else has_disk
            self._consume = bool(consume)
        else:
            shape = tuple(int(s) for s in B_poles.shape)
            if len(shape) != 4 or shape[0] != self.n_poles:
                raise ValueError(
                    f"SharedPoleSource: resident B_poles must have shape ({self.n_poles}, n_q, mu, mu); "
                    f"got {shape}"
                )
            mask_1d, is_packed_mask = _resolve_logical_mu_mask(
                shape[2:], n_mu, mesh_xy,
                already_packed=self.already_packed, active_mask=active_mask, axis=None,
                label="SharedPoleSource",
            )
            if is_packed_mask:
                mask_dev = device_put_process_local_cached(mask_1d, self._rep_sharding)
                keep_fn = _active_mu_fn(self._sharding_4d, bool(consume))
                keep_extra = (mask_dev,)
            else:
                keep_fn = _logical_mu_fn(self._sharding_4d, n_mu, bool(consume))
                keep_extra = ()
            masked = _run_priced(
                keep_fn, B_poles, *keep_extra, mesh=mesh_xy,
                label="SharedPoleSource logical mask",
            )
            if consume and masked is not B_poles and isinstance(B_poles, jax.Array) and not B_poles.is_deleted():
                masked.block_until_ready()
                B_poles.delete()
            self.host_staged = False
            self.B = masked
            self._n_q = int(shape[1])
            self._mu_shape = (int(shape[2]), int(shape[3]))
            self.owns_disk_spills = False
            self._consume = bool(consume)

        self.ledger = {
            "n_p": self.n_poles,
            "n_q": self._n_q,
            "n_mu": n_mu,
            "ordered_residues": False,
            "q_storage": "full" if q_wedge is None else "ibz",
            "energy_unit": "Ry",
            "provenance": dict(provenance),
        }

    def summarize_host_staged(self, branches, *, regularization_width_ry, edge_factor,
                              extra_edges=None):
        """Exact O(K) analytical pole census from shared real pole frequencies."""
        from .sigma_windows import _geometry

        _omega_max, _eta, _edges, selectors = _geometry(
            branches, regularization_width_ry, edge_factor,
        )
        if extra_edges:
            for edge in extra_edges:
                for key, sel_b in pole_edge_selectors(edge):
                    selectors[key] = sel_b
        sel_items = tuple(
            (name, np.asarray(bnd, dtype=np.float64)) for name, bnd in selectors.items()
        )
        out = []
        for p in range(self.n_poles):
            w = float(self.omega_nodes_ry[p])
            live_p = bool(self.pole_live[p])
            ev = {}
            for name, bnd in sel_items:
                hit = (
                    live_p
                    and (w > bnd[0]) and (w <= bnd[1])
                    and (0.0 >= bnd[2]) and (0.0 > bnd[3])
                    and (0.0 < bnd[4]) and (0.0 <= bnd[5])
                )
                ev[name] = (w, w, 0.0, 0.0) if hit else None
            out.append((p, ev))
        return tuple(out)

    def _scalar_omega(self, lo: int, hi: int) -> jax.Array:
        """Return 1D replicated ``(hi - lo,)`` float64 pole frequencies at ``P()``."""
        from common.collectives import device_put_process_local

        om_slice = np.ascontiguousarray(self.omega_nodes_ry[lo:hi], dtype=np.float64)
        return device_put_process_local(om_slice, self._rep_sharding)

    def _read_staged_subtile(self, pole_slice, label: str, read_store_fn):
        if not self.host_staged:
            raise RuntimeError(f"SharedPoleSource.{label} called on resident source")
        if self._b_stores is None or self.B is None:
            raise RuntimeError("SharedPoleSource: poles were already released")
        lo, hi = _pole_range(self.ledger, pole_slice, f"SharedPoleSource.{label}")
        b_sub = _stack_staged_p_axis_4d(self.mesh_xy, hi - lo, lambda idx: read_store_fn(self._b_stores[lo + idx]))
        try:
            return self._scalar_omega(lo, hi), b_sub, None
        except BaseException:
            if isinstance(b_sub, jax.Array) and not b_sub.is_deleted():
                b_sub.delete()
            raise

    def read_row_slab(self, slab_start: int, slab_rows: int, *, include_odd: bool = True,
                      consume: bool = False, pole_slice=None):
        """Stage one local-row slab for ``pole_slice`` from staged :class:`QStore`s."""
        del include_odd
        return self._read_staged_subtile(
            pole_slice, "read_row_slab",
            lambda st: st.get_subtile(slab_start, slab_rows, 0, _store_local_cols(st, self.mesh_xy),
                                      self._sharding_4d, consume=bool(consume)),
        )

    def read_subtile_2d(self, rs: int, S_mu: int, cs: int, S_nu: int, *,
                        include_odd: bool = True, consume: bool = False, pole_slice=None):
        """Stage one 2D sub-tile for ``pole_slice`` from staged :class:`QStore`s."""
        del include_odd
        return self._read_staged_subtile(
            pole_slice, "read_subtile_2d",
            lambda st: st.get_subtile(rs, S_mu, cs, S_nu, self._sharding_4d, consume=bool(consume)),
        )

    def read(self, pole_slice=None, *, unfold=False, return_sharded=False,
             to_unit=None, include_odd=False, consume=False):
        del include_odd
        if not return_sharded or to_unit not in (None, "Ry"):
            raise ValueError(
                "SharedPoleSource serves sharded Ry batches only; got "
                f"return_sharded={return_sharded}, to_unit={to_unit!r}"
            )
        if unfold and self.q_wedge is not None:
            raise ValueError(
                "SharedPoleSource: fields are on the q wedge; executor unfolds on load"
            )
        lo, hi = _pole_range(self.ledger, pole_slice, "SharedPoleSource.read")
        if self.host_staged:
            if self.B is None:
                raise RuntimeError("SharedPoleSource: poles were already released")
            px = int(self.mesh_xy.shape["x"])
            local_rows = int(self._mu_shape[0]) // px
            om_sub, b_sub, _ = self.read_row_slab(
                0, local_rows, consume=bool(consume), pole_slice=slice(lo, hi),
            )
            if consume:
                self.release_pole_range(lo, hi)
                if hi >= self.n_poles:
                    self.release()
            return om_sub, b_sub, None
        if self.B is None:
            raise RuntimeError("SharedPoleSource: poles were already released")
        b_sub = self.B if (lo, hi) == (0, self.n_poles) else self.B[lo:hi]
        om_sub = self._scalar_omega(lo, hi)
        return om_sub, b_sub, None

    def release_pole_range(self, lo: int, hi: int) -> None:
        """Progressively free host/disk stores for finished disjoint pole batch ``[lo, hi)``."""
        if not self.host_staged or self._b_stores is None:
            return
        for p in range(max(0, int(lo)), min(len(self._b_stores), int(hi))):
            st = self._b_stores[p]
            if st is not None:
                st.release()
                self._b_stores[p] = None
            if isinstance(self.B, list) and p < len(self.B):
                self.B[p] = None

    def release(self):
        from common import collectives as _coll

        stores = self._b_stores
        self._b_stores = None
        b = self.B
        self.B = None
        if stores is not None:
            for st in stores:
                if st is not None:
                    st.release()
        elif isinstance(b, (list, tuple)):
            for sp in b:
                if sp is not None:
                    _coll.release_host_spill(sp)
        elif b is not None:
            _coll.release_host_spill(b)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


_POLE_SOURCE_TYPES = (MemoryPoleSource, DiskPoleSource, SharedPoleSource)


def _augment_mpa_pole_summaries(slab, Omega, B_res, extra_edges):
    """Attach exact shallow/deep extrema for extra per-piece pole edges (Ry)."""
    if not extra_edges:
        return slab
    augmented = [(int(pole), dict(ev)) for pole, ev in slab]
    keys, pending = [], []
    for edge in extra_edges:
        for key, sel_bounds in pole_edge_selectors(edge):
            keys.append(key)
            pending.append(_stats_all_poles(Omega, B_res, sel_bounds))
    for key, stats in zip(keys, jax.device_get(pending)):
        counts, a_lo, a_hi, g_lo, g_hi = (np.asarray(x) for x in stats)
        for local, (_pole, ev) in enumerate(augmented):
            ev[key] = (
                None if not int(counts[local]) else
                (float(a_lo[local]), float(a_hi[local]),
                 float(g_lo[local]), float(g_hi[local]))
            )
    return tuple(augmented)
